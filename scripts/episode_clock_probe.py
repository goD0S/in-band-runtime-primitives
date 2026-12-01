"""Independently check that a live clock carries elapsed time across requests."""
import argparse
import json
import time
from pathlib import Path

from prelora_data import prompt, read_jsonl
from prelora_eval import ROOT, Session, grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    args = parser.parse_args()
    heldout = {r["id"]: r for r in read_jsonl(args.root / "data/heldout-cases.jsonl")}
    rows = read_jsonl(args.root / "mixed/mixed-runs.jsonl")
    # This known valid caller is selected only for the clock invariant check.
    source = next(row for row in rows if row["arm"] == "fewshot" and row["score"]["kind"] == "clock"
                  and row["score"]["correct_call"] and row["score"]["end_to_end_correct"]
                  and heldout[row["id"]]["budget_ms"] > 2200)
    case = heldout[source["id"]]
    observations = []
    with Session(args.binary, args.model, args.backend, args.root / "clock-control-engine.log") as engine:
        start = time.perf_counter_ns()
        for index in range(2):
            if index:
                time.sleep(0.5)
            result = engine.run(
                f"clock-invariant-{index}", prompt(case, "fewshot"), case["seed"],
                deadline_ms=case["budget_ms"],
                elapsed_ms=lambda: (time.perf_counter_ns() - start) // 1_000_000)
            score = grade(case, result)
            assert score["correct_call"]
            observations.append({"score": score, "run": result})
    before, after = (r["score"]["observed"] for r in observations)
    assert before - after >= 400
    assert observations[1]["run"]["clock"]["request_start_ns"] < -400_000_000
    report = {
        "case_id": case["id"], "same_episode_budget_ms": case["budget_ms"],
        "remaining_ms": [before, after], "observation_delta_ms": before - after,
        "independent_requests_share_elapsed_time": True,
        "observations": observations,
    }
    (args.root / "clock-control.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "observations"}))


if __name__ == "__main__":
    main()

