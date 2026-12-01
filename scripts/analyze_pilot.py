"""Summarize the 30-triplet synthetic timing pilot without third-party packages."""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path

MODES = ("native", "static", "replay")


def percentile(values, proportion):
    ordered = sorted(values)
    position = (len(ordered) - 1) * proportion
    index = int(position)
    fraction = position - index
    return ordered[index] + fraction * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    triplets = {}
    for row in rows:
        modes = triplets.setdefault(row["pair"], {})
        if row["configuration"] in modes:
            raise ValueError(f"Duplicate condition in trial {row['pair']}")
        modes[row["configuration"]] = row
    if not triplets or any(set(modes) != set(MODES) for modes in triplets.values()):
        raise ValueError("Each trial must contain exactly one row for every condition")

    modes_summary = {}
    for mode in MODES:
        condition = [modes[mode] for modes in triplets.values()]
        timings = {}
        for key in ("prefill_ms", "resume_ms", "total_ms"):
            values = [float(row[key]) for row in condition]
            timings[key] = {"p50": statistics.median(values), "p95": percentile(values, 0.95)}
        modes_summary[mode] = {
            "correct": sum(row["correct"] == "1" for row in condition),
            "on_time": sum(row["on_time"] == "1" for row in condition),
            "correct_and_on_time": sum(
                row["correct"] == row["on_time"] == "1" for row in condition),
            "timing": timings,
        }

    deltas = [
        float(modes["replay"]["resume_ms"]) - float(modes["native"]["resume_ms"])
        for modes in triplets.values()
        if modes["replay"]["tail_tokens"] == modes["native"]["tail_tokens"]
    ]
    if not deltas:
        raise ValueError("No paired native and replay trials have the same tail length")
    rng = random.Random(7981)
    medians = [statistics.median(rng.choices(deltas, k=len(deltas))) for _ in range(20_000)]
    return {
        "triplets": len(triplets),
        "conditions": modes_summary,
        "full_replay_minus_native_resume_ms": {
            "paired_equal_tail_tokens": len(deltas),
            "pairs_faster_native": sum(delta > 0 for delta in deltas),
            "median_ms": statistics.median(deltas),
            "bootstrap_95pct_ms": [percentile(medians, 0.025), percentile(medians, 0.975)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.csv), indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()

