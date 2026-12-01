"""Evaluate group C, with a contemporaneous group B reference, on frozen cases."""
import argparse
import collections
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import random

from prelora_data import KINDS, prompt, read_jsonl
from prelora_eval import ROOT, Session, final_answer, grade

CONDITIONS = ("B", "C")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    handle.flush()


def live_summary(rows):
    groups = {}
    paired = collections.defaultdict(dict)
    for row in rows:
        paired[row["id"]][row["group"]] = row["score"]
    for condition in CONDITIONS:
        groups[condition] = {}
        for kind in KINDS:
            subset = [row for row in rows if row["group"] == condition and row["score"]["kind"] == kind]
            groups[condition][kind] = {
                "total": len(subset),
                "correct": sum(row["score"]["end_to_end_correct"] for row in subset),
                "correct_calls": sum(row["score"]["correct_call"] for row in subset),
                "any_calls": sum(bool(row["score"]["calls"]) for row in subset),
                "any_call_marker": sum("<rt-call" in row["native_run"]["generated_text"] for row in subset),
            }
    def outcomes(pairs):
        return {
            "pairs": len(pairs),
            "C_only_correct": sum(p["C"]["end_to_end_correct"] and not p["B"]["end_to_end_correct"] for p in pairs),
            "B_only_correct": sum(p["B"]["end_to_end_correct"] and not p["C"]["end_to_end_correct"] for p in pairs),
        }
    common_clock = [p for p in paired.values() if p["B"]["kind"] == "clock"
                    and p["B"]["expected"] is not None and p["B"]["expected"] == p["C"]["expected"]]
    return {"groups": groups, "paired": outcomes(list(paired.values())),
            "clock_pairs_with_same_observed_target": outcomes(common_clock)}


def replay_summary(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["id"]].append(row)
    for case_rows in grouped.values():
        assert len(case_rows) == 4
        assert len({tuple(row["native_run"]["prompt_ids"]) for row in case_rows}) == 1
        for variant in (0, 1):
            paths = [row for row in case_rows if row["variant"] == variant]
            assert len(paths) == 2
            assert paths[0]["native_run"]["payload_ids"] == paths[1]["native_run"]["payload_ids"]
        by_value = {row["variant"]: row["native_run"]["payload_ids"] for row in case_rows}
        assert by_value[0] != by_value[1]
    result = {}
    for condition in CONDITIONS:
        result[condition] = {}
        for kind in ("clock", "rand"):
            pairs = [[r for r in case_rows if r["group"] == condition]
                     for case_rows in grouped.values() if case_rows[0]["kind"] == kind]
            result[condition][kind] = {
                "pairs": len(pairs),
                "both_answers_correct": sum(all(row["correct"] for row in pair) for pair in pairs),
                "individual_correct": sum(row["correct"] for pair in pairs for row in pair),
                "changed_valid_answer": sum(
                    pair[0]["answer"] is not None and pair[1]["answer"] is not None
                    and pair[0]["answer"] != pair[1]["answer"] for pair in pairs),
            }
    return result


def run_live(engine, condition, case, adapter):
    result = engine.run(
        f"{condition}-{case['id']}", prompt(case, "fewshot"), case["seed"],
        deadline_ms=case["budget_ms"], stall_ms=case["stall_ms"],
    )
    assert bool(result["config"]["lora"]) == (condition == "C")
    if condition == "C":
        assert Path(result["config"]["lora"]).resolve() == adapter.resolve()
    return {"id": case["id"], "group": condition, "score": grade(case, result), "native_run": result}


def run_replay(engine, condition, pair, variant, adapter):
    observation = pair["variants"][variant]
    result = engine.run(f"{condition}-{pair['id']}-{variant}", pair["fixed_prefix"], 1,
                        mode="replay", observation=observation["injection"])
    assert result["observation"] == observation["injection"]
    assert bool(result["lora"]) == (condition == "C")
    if condition == "C":
        assert Path(result["lora"]).resolve() == adapter.resolve()
    answer = final_answer(result["post_text"])
    return {"id": pair["id"], "group": condition, "kind": pair["kind"], "variant": variant,
            "answer": answer, "expected": observation["answer"],
            "correct": answer == observation["answer"], "native_run": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    args = parser.parse_args()
    cases_path = args.data / "heldout-cases.jsonl"
    pairs_path = args.data / "heldout-counterfactuals.jsonl"
    manifest = json.loads((args.data / "dataset-manifest.json").read_text(encoding="utf-8"))
    fingerprints = {path.name: sha256(path) for path in (cases_path, pairs_path)}
    if any(manifest["sha256"][name] != digest for name, digest in fingerprints.items()):
        raise ValueError("Frozen heldout artifacts changed")
    cases = read_jsonl(cases_path)
    pairs = read_jsonl(pairs_path)
    assert len(cases) == manifest["heldout"] and len(pairs) == manifest["counterfactual_pairs"]
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "model": str(args.model.resolve()), "model_sha256": sha256(args.model),
        "adapter": str(args.adapter.resolve()), "adapter_sha256": sha256(args.adapter),
        "binary_sha256": sha256(args.binary), "heldout_sha256": fingerprints,
        "B": "few-shot alone", "C": "same few-shot with group C adapter",
    }
    cfg_path = args.out / "evaluation-config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Cannot combine evaluations from different inputs")
    write_json(cfg_path, config)
    live_path, replay_path = args.out / "live.jsonl", args.out / "counterfactual.jsonl"
    live = read_jsonl(live_path) if live_path.exists() else []
    replay = read_jsonl(replay_path) if replay_path.exists() else []
    live_done = {(r["id"], r["group"]) for r in live}
    replay_done = {(r["id"], r["group"], r["variant"]) for r in replay}
    assert len(live_done) == len(live) and len(replay_done) == len(replay)
    live_expected = {(c["id"], g) for c in cases for g in CONDITIONS}
    replay_expected = {(c["id"], g, v) for c in pairs for g in CONDITIONS for v in (0, 1)}
    assert live_done <= live_expected and replay_done <= replay_expected

    rng = random.Random(110267)
    rng.shuffle(cases)
    rng.shuffle(pairs)
    if live_done != live_expected or replay_done != replay_expected:
        with ExitStack() as stack:
            engines = {condition: stack.enter_context(Session(
                args.binary, args.model, args.backend, args.out / f"engine-{condition}.log",
                adapter=args.adapter if condition == "C" else None))
                for condition in CONDITIONS}
            for condition in CONDITIONS:
                engines[condition].run(f"warmup-{condition}", prompt(cases[0], "fewshot"),
                                       1, mode="none")
            with live_path.open("a", encoding="utf-8") as handle:
                for case in cases:
                    conditions = list(CONDITIONS)
                    rng.shuffle(conditions)
                    for condition in conditions:
                        if (case["id"], condition) in live_done:
                            continue
                        row = run_live(engines[condition], condition, case, args.adapter)
                        save_row(handle, row)
                        live.append(row)
                    if len(live) % 60 == 0:
                        print(f"live {len(live)}/{len(live_expected)} saved", flush=True)
            with replay_path.open("a", encoding="utf-8") as handle:
                for case in pairs:
                    order = [(condition, variant) for condition in CONDITIONS for variant in (0, 1)]
                    rng.shuffle(order)
                    for condition, variant in order:
                        if (case["id"], condition, variant) in replay_done:
                            continue
                        row = run_replay(engines[condition], condition, case, variant, args.adapter)
                        save_row(handle, row)
                        replay.append(row)
                    if len(replay) % 40 == 0:
                        print(f"counterfactual {len(replay)}/{len(replay_expected)} saved", flush=True)
    assert len(live) == len(live_expected) and len(replay) == len(replay_expected)
    result = {"live_runs": len(live), "counterfactual_runs": len(replay),
              "live": live_summary(live), "counterfactual": replay_summary(replay)}
    write_json(args.out / "evaluation-summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

