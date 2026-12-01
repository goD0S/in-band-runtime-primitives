"""Evaluate matched clock policies, including an opposite-value intervention."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile

from prelora_data import read_jsonl
from research_timing_data import render

SEED = 709934
UNIT_MS = 75
MODES = ("active", "none", "early", "late", "sham", "oracle")


def serialized(row):
    return json.dumps(row, separators=(",", ":"))


def grade(case, row):
    gate, value = row["queried"], row["shown"]
    assert row["choices"].count("Q") == (gate != -1)
    assert gate == row["choices"].find("Q")
    assert (gate != -1) == bool(row["observation_ids"]) == (row["observation_pos"] >= row["input_tokens"])
    assert row["decision_ms"] <= row["complete_ms"] and row["on_time"] == (row["complete_ms"] <= row["budget_ms"])
    assert row["gate_ms"][0] <= row["gate_ms"][1] <= row["decision_ms"]
    unit = row["budget_ms"] // 10
    for measured, observed in zip(row["gate_ms"], row["actual"]):
        remaining = row["budget_ms"] - measured
        lo = max(0, math.floor((remaining - 1e-7) / unit))
        hi = max(0, math.floor((remaining + 1e-7) / unit))
        assert lo <= observed <= hi
    if gate != -1:
        assert value == (case["sham"][gate] if row["mode"] == "sham" else row["actual"][gate])
    work_late = [nominal - observed for nominal, observed in zip(case["slot"], row["actual"])]
    task_gate = case["gate"]
    eligible = row["actual"][task_gate] >= case["required"] if task_gate >= 0 else case["gold"] == "V"
    reward = (1 + int(row["action"] == "V")) if row["on_time"] and (row["action"] == "D" or eligible) else 0
    return {"correct": (row["action"] == "V") == eligible, "useful": reward,
            "verified_on_time": row["action"] == "V" and eligible and row["on_time"],
            "query": gate != -1, "right_gate": gate == task_gate and gate != -1,
            "avoidable_query": gate >= 0 and task_gate == -1, "scheduled_slip_units": work_late,
            "nominal_label_match": eligible == (case["gold"] == "V")}


def run(args, cases, modes):
    env = dict(os.environ)
    env["PATH"] = str(args.backend) + os.pathsep + env["PATH"]
    command = [str(args.binary.resolve()), str(args.model.resolve()), args.backend.resolve().as_posix()]
    if args.adapter is not None:
        command.append(str(args.adapter.resolve()))
    plan = [(case, mode) for case in cases for mode in modes]
    random.Random(SEED).shuffle(plan)
    with tempfile.TemporaryDirectory(dir=args.out) as temporary, (args.out / "engine.log").open("w", encoding="utf-8") as log:
        path = Path(temporary, "prompt.txt").resolve()
        p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, encoding="utf-8", bufsize=1, env=env)
        try:
            def receive():
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError(f"Policy engine closed stdout (pid {p.pid}), see engine.log")
                return json.loads(line)

            if receive() != {"ready": True}:
                raise RuntimeError("Policy engine never reported ready")

            def trial(case, mode):
                path.write_text(render(case), encoding="utf-8", newline="\n")
                unit = args.unit_ms
                cost = case["required"] * unit - 20 if case["gate"] == 1 else 12
                fields = (mode, *case["slot"], *case["sham"], unit, case["gate"], cost, path.as_posix())
                p.stdin.write(" ".join(map(str, fields)) + "\n")
                p.stdin.flush()
                row = receive()
                prefix = row.pop("prefix_ids")
                row.update(case=case["id"], kind=case["kind"], mode=mode, pair=case["pair"],
                           prompt_token_sha256=hashlib.sha256(serialized(prefix).encode()).hexdigest())
                row.update(grade(case, row))
                return row

            trial(cases[0], "early")
            trial(cases[-1], "active")
            with (args.out / "runs.jsonl").open("w", encoding="utf-8") as raw:
                for i, (case, mode) in enumerate(plan, 1):
                    row = trial(case, mode)
                    raw.write(serialized(row) + "\n")
                    raw.flush()
                    if i % 80 == 0:
                        print(f"{i}/{len(plan)}", flush=True)
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=10)
            p.stdout.close()


def contrasts(items, modes):
    rng = random.Random(SEED)
    by_pair = defaultdict(dict)
    for row in items:
        by_pair[row["pair"]].setdefault(row["mode"], []).append(row)
    comparisons = {}
    for first, second in (("active", "none"), ("active", "early"), ("active", "late"),
                          ("active", "sham"), ("active", "oracle")):
        if not {first, second} <= set(modes):
            continue
        effects = {}
        for metric in ("correct", "useful", "query", "on_time", "verified_on_time"):
            pairs = []
            for block in by_pair.values():
                a, b = block[first], block[second]
                assert len(a) == len(b)
                pairs.append((sum(r[metric] for r in a) - sum(r[metric] for r in b), len(a)))

            def mean(rows):
                return sum(x for x, _ in rows) / sum(n for _, n in rows)

            bootstrap = sorted(mean(rng.choices(pairs, k=len(pairs))) for _ in range(4000))
            effects[metric] = {"delta": mean(pairs), "cluster_ci95": [bootstrap[100], bootstrap[3899]]}
        comparisons[f"{first}_minus_{second}"] = effects
    return comparisons


def summarize(rows, cases, modes):
    expected = {(case["id"], mode) for case in cases for mode in modes}
    assert len(rows) == len(expected) and {(r["case"], r["mode"]) for r in rows} == expected
    by_case = {case["id"]: case for case in cases}
    hashes = defaultdict(set)
    for row in rows:
        for key, val in grade(by_case[row["case"]], row).items():
            assert row[key] == val
        hashes[row["pair"]].add(row["prompt_token_sha256"])
    assert all(len(group) == 1 for group in hashes.values())
    result = {"trials": len(rows), "modes": {}, "paired": {}, "contrasts": contrasts(rows, modes),
              "late_gate_contrasts": contrasts([r for r in rows if r["kind"] == "after_work"], modes),
              "label_shifts": sum(not row["nominal_label_match"] for row in rows),
              "same_query_position_under_sham": None}
    if "active" in modes and "sham" in modes:
        active = {r["case"]: r for r in rows if r["mode"] == "active"}
        sham = {r["case"]: r for r in rows if r["mode"] == "sham"}
        assert all(active[i]["queried"] == sham[i]["queried"] for i in active)
        assert all(active[i]["observation_pos"] == sham[i]["observation_pos"] and
                   len(active[i]["observation_ids"]) == len(sham[i]["observation_ids"]) for i in active)
        result["same_query_position_under_sham"] = len(active)
    for mode in modes:
        selected = [r for r in rows if r["mode"] == mode]
        result["modes"][mode] = {}
        for kind in ("all", "opening", "after_work", "evidence"):
            group = selected if kind == "all" else [r for r in selected if r["kind"] == kind]
            result["modes"][mode][kind] = {"tasks": len(group), **{k: sum(r[k] for r in group) for k in (
                "correct", "query", "right_gate", "on_time", "verified_on_time", "avoidable_query", "useful")},
                "inj_tokens": sum(len(r["observation_ids"]) for r in group),
                "decision_p50_ms": statistics.median(r["decision_ms"] for r in group),
                "complete_p50_ms": statistics.median(r["complete_ms"] for r in group),
                "gate_1_reads": sum(r["queried"] == 0 for r in group),
                "gate_2_reads": sum(r["queried"] == 1 for r in group)}
        paired = defaultdict(list)
        for row in selected:
            if row["kind"] != "evidence":
                paired[row["pair"]].append(row)
        assert all(len(p) == 2 for p in paired.values())
        result["paired"][mode] = {"pairs": len(paired), "both_correct": sum(all(r["correct"] for r in p)
                                  for p in paired.values()),
                                  "actions_change": sum(p[0]["action"] != p[1]["action"] for p in paired.values())}
    result["schedule_slips"] = sum(any(r["scheduled_slip_units"]) for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_timing.exe"))
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--model", type=Path, default=Path("F:/AI/metatuned/qwen3.5-0.8b-instruct-Q8_0.gguf"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--unit-ms", type=int, default=UNIT_MS)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not 40 <= args.unit_ms <= 200 or len(set(args.modes)) != len(args.modes):
        parser.error("Use a clock unit in 40..200 ms and distinct modes")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = read_jsonl(args.fixtures)
    manifest = json.loads(args.fixtures.with_name("dataset-manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.fixtures.read_bytes()).hexdigest()
    assert digest == manifest["sha256"][args.fixtures.name]
    config = {"fixtures": args.fixtures.resolve().as_posix(), "fixtures_sha256": digest, "seed": SEED,
              "clock_unit_ms": args.unit_ms, "model": args.model.resolve().as_posix(), "modes": list(args.modes),
              "verification_ms": "required units * clock_unit_ms - 20 for Gate 2; 12 otherwise",
              "adapter_sha256": hashlib.sha256(args.adapter.read_bytes()).hexdigest() if args.adapter else None,
              "engine_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest()}
    if not args.audit_only:
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        run(args, cases, args.modes)
    else:
        assert json.loads((args.out / "config.json").read_text(encoding="utf-8")) == config
    report = summarize(read_jsonl(args.out / "runs.jsonl"), cases, args.modes)
    path = args.out / "summary.json"
    if args.audit_only:
        assert json.loads(path.read_text(encoding="utf-8")) == report
        print(f"Audited {report['trials']} trials in {args.out}", flush=True)
    else:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report))


if __name__ == "__main__":
    main()
