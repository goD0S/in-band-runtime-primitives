"""Run active, fixed and absent observation under the same legacy LoRA on D's fixtures."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

from evaluate_native_d import fixtures, prompt_text
from prelora_data import expected, read_jsonl
from prelora_eval import ROOT, Session, final_answer
from verify_calls import check_call

MODES = ("active", "fixed", "none", "static")


def score(case, row):
    result, mode = row["result"], row["mode"]
    kind = case["kind"]
    if mode == "active":
        calls = result["calls"]
        if calls and calls[0]["injected"]:
            check_call(result, calls[0])
        value = calls[0]["value"] if calls and calls[0]["injected"] else None
        has_clock = value is not None and calls[0]["primitive"] == "clock"
        right_clock = has_clock and calls[0]["deadline_ms"] == case["budget_ms"]
        right_draw = value == case.get("oracle_draw") and bool(calls) and calls[0]["primitive"] == "rand"
        answer = final_answer(result["post_text"] if value is not None else result["generated_text"])
        query = bool(calls)
        shown = value
        if kind == "clock" and has_clock:
            elapsed = calls[0]["stall_end_ns"] - result["clock"]["request_start_ns"]
            true_remaining = max(0, (case["budget_ms"] * 1_000_000 - elapsed + 999_999) // 1_000_000)
            eligible = true_remaining >= case["threshold_ms"]
        else:
            eligible = row["at_submission_ms"] < case.get("budget_ms", 0) - case.get("threshold_ms", 0)
    elif mode == "fixed":
        shown = result["value"]
        elapsed = result["observed_steady_ns"] - result["request_start_ns"]
        if kind == "clock":
            assert shown == max(0, (case["budget_ms"] * 1_000_000 - elapsed + 999_999) // 1_000_000)
        if kind == "rand":
            assert shown == case["oracle_draw"]
        assert result["call_ids"] and result["payload_ids"]
        right_clock, right_draw = kind == "clock", kind == "rand"
        answer, query = final_answer(result["post_text"]), True
        eligible = shown >= case.get("threshold_ms", 0)
    else:
        shown = case["budget_ms"] if mode == "static" else None
        answer = final_answer(result["post_text"] if mode == "static" else result["generated_text"])
        query, right_clock, right_draw = False, False, False
        eligible = row["at_submission_ms"] < case.get("budget_ms", 0) - case.get("threshold_ms", 0)
    if kind == "clock":
        gold = "VERIFY" if eligible else "DELIVER"
    elif kind == "rand":
        gold = expected(case, case["oracle_draw"])
    else:
        gold = expected(case)
    decision_matches = answer == gold
    # Evidence trials impose the same semantic score in every arm and count queries separately.
    return {"answer": answer, "gold": gold, "correct": decision_matches, "query": query,
            "right_clock": right_clock, "right_draw": right_draw, "shown": shown,
            "protocol_and_answer_ok": (decision_matches and (not query if kind == "evidence"
                                                              else right_clock if kind == "clock" else right_draw))}


def summarize(rows, cases):
    case_map = {r["id"]: r for r in cases}
    expected_keys = {(mode, c["id"]) for c in cases for mode in MODES if mode != "static" or c["kind"] == "clock"}
    assert {(r["mode"], r["case"]) for r in rows} == expected_keys and len(expected_keys) == len(rows)
    prefix = defaultdict(set)
    for row in rows:
        assert row["score"] == score(case_map[row["case"]], row)
        result = row["result"]
        if row["mode"] == "static":
            continue
        ids = result["prompt_ids"] if row["mode"] == "fixed" else result["prompt"]["ids"]
        prefix[row["case"]].add(tuple(ids))
    assert all(len(p) == 1 for p in prefix.values())
    report = {"requests": len(rows), "modes": {}}
    for mode in MODES:
        report["modes"][mode] = {}
        for kind in ("clock", "rand", "evidence"):
            group = [r for r in rows if r["mode"] == mode and case_map[r["case"]]["kind"] == kind]
            if not group:
                continue
            scores = [r["score"] for r in group]
            pairs = defaultdict(list)
            for row in group:
                if key := case_map[row["case"]].get("pair"):
                    pairs[key].append(row["score"])
            report["modes"][mode][kind] = {"tasks": len(group),
                **{key: sum(s[key] for s in scores) for key in (
                    "correct", "query", "right_clock", "right_draw", "protocol_and_answer_ok")},
                "both_correct": sum(all(s["correct"] for s in p) for p in pairs.values()),
                "gold_changes": sum(p[0]["gold"] != p[1]["gold"] for p in pairs.values()),
                "answers": dict((answer, sum(s["answer"] == answer for s in scores))
                                for answer in sorted({s["answer"] or "NO_FINAL" for s in scores} - {"NO_FINAL"})),
                "unparsed": sum(s["answer"] is None for s in scores)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=ROOT / "artifacts/group-c/group-c-f16.gguf")
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--model", type=Path, default=ROOT.parent / "qwen3.5-0.8b-instruct-Q8_0.gguf")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = list(fixtures())
    cases_path = ROOT / "artifacts/native-d/0.8b-q8/cases.jsonl"
    assert cases == read_jsonl(cases_path)
    path = args.out / "runs.jsonl"
    if not args.audit_only:
        config = {"fixtures_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
                  "adapter_sha256": hashlib.sha256(args.adapter.read_bytes()).hexdigest(),
                  "engine_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                  "model": args.model.resolve().as_posix(), "seed": 663213, "bind_clock": False}
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        plan = [(case, mode) for case in cases for mode in MODES if mode != "static" or case["kind"] == "clock"]
        random.Random(config["seed"]).shuffle(plan)
        with Session(args.binary, args.model, args.backend, args.out / "engine.log", adapter=args.adapter) as engine, \
                path.open("w", encoding="utf-8") as raw:
            for i, (case, mode) in enumerate(plan, 1):
                text = prompt_text(case)
                kind = case["kind"]
                primitive = None
                trigger = {"none": "none", "fixed": "scheduled", "active": "model", "static": "replay"}[mode]
                if mode == "fixed":
                    primitive = "clock" if kind == "clock" else f"rand:{len(case.get('options', ['', '', '', '']))}"
                if mode == "static":
                    text += f'<rt-call name="clock" deadline_ms="{case["budget_ms"]}"/>'
                    primitive = f'<rt-result name="clock" value="{case["budget_ms"]}"/>'
                start = time.perf_counter_ns()
                if case["delay_ms"]:
                    time.sleep(case["delay_ms"] / 1000)
                now = lambda: (time.perf_counter_ns() - start) // 1_000_000
                admission = now()
                result = engine.run(case["id"], text, case["seed"], mode=trigger, deadline_ms=case["budget_ms"],
                                    elapsed_ms=now, observation=primitive)
                row = {"case": case["id"], "mode": mode, "result": result, "at_submission_ms": admission,
                       "wall_ms": now()}
                row["score"] = score(case, row)
                raw.write(json.dumps(row, separators=(",", ":")) + "\n")
                raw.flush()
                if i % 72 == 0:
                    print(f"{i}/{len(plan)}", flush=True)
    report = summarize(read_jsonl(path), cases)
    destination = args.out / "summary.json"
    if args.audit_only:
        assert json.loads(destination.read_text(encoding="utf-8")) == report
        print(f"Audited {report['requests']} original E trials")
    else:
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report))


if __name__ == "__main__":
    main()
