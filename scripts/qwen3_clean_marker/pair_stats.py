"""Exact paired statistics for clean-marker evaluation ledgers.

Reads one or more `runs.jsonl` ledgers produced by `evaluate.py <phase>` and
recomputes, for every requested pair of arms and every case kind:

  * the 2x2 paired table (both correct / only A / only B / both wrong)
  * the exact McNemar binomial two-sided p-value (discordant pairs)
  * the paired median difference of the host-boundary total latency

Nothing here re-generates text: it only re-reads the frozen per-run records, so
the output is a pure function of the ledgers on disk.

Usage:
  python -m qwen3_clean_marker.pair_stats \
      --eval p1-trained=E:/.../p1-eval \
      --eval p1-base=E:/.../p1-base \
      --arm-pair active none --arm-pair active sham \
      --out E:/.../p1-pairing-stats.json
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test against p=0.5 for k of n successes."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def paired_p(only_a: int, only_b: int) -> float:
    """Exact McNemar: two-sided binomial test on the discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return binom_two_sided(max(only_a, only_b), n)


def latency(record: dict) -> float | None:
    score = record.get("score") or {}
    if "total_ms" in score:
        return float(score["total_ms"])
    result = record.get("result") or {}
    for key in ("timings_ms", "timings"):
        block = result.get(key)
        if isinstance(block, dict) and "total_ms" in block:
            return float(block["total_ms"])
    if "total_ms" in result:
        return float(result["total_ms"])
    return None


def compare(records: dict[tuple[str, str], dict], arm_a: str, arm_b: str,
            kinds: list[str]) -> dict:
    out = {}
    for kind in kinds:
        case_ids = sorted({case_id for (case_id, _arm), rec in records.items()
                           if rec.get("kind") == kind})
        table = {"both_correct": 0, "only_a": 0, "only_b": 0, "both_wrong": 0,
                 "pairs": 0, "missing": 0}
        deltas = []
        for case_id in case_ids:
            rec_a = records.get((case_id, arm_a))
            rec_b = records.get((case_id, arm_b))
            if rec_a is None or rec_b is None:
                table["missing"] += 1
                continue
            a = bool((rec_a.get("score") or {}).get("correct"))
            b = bool((rec_b.get("score") or {}).get("correct"))
            table["pairs"] += 1
            if a and b:
                table["both_correct"] += 1
            elif a:
                table["only_a"] += 1
            elif b:
                table["only_b"] += 1
            else:
                table["both_wrong"] += 1
            la, lb = latency(rec_a), latency(rec_b)
            if la is not None and lb is not None:
                deltas.append(la - lb)
        table["mcnemar_p_two_sided"] = float(f"{paired_p(table['only_a'], table['only_b']):.6e}")
        table["accuracy_a"] = round((table["both_correct"] + table["only_a"]) / table["pairs"], 6) if table["pairs"] else None
        table["accuracy_b"] = round((table["both_correct"] + table["only_b"]) / table["pairs"], 6) if table["pairs"] else None
        if deltas:
            table["latency_delta_ms"] = {
                "n": len(deltas),
                "median_a_minus_b": round(statistics.median(deltas), 3),
                "mean_a_minus_b": round(statistics.fmean(deltas), 3),
            }
        out[kind] = table
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", action="append", required=True,
                        metavar="LABEL=DIR", help="runs.jsonl ledger directory")
    parser.add_argument("--arm-pair", action="append", required=True,
                        nargs=2, metavar=("A", "B"))
    parser.add_argument("--kinds", nargs="+", default=["clock", "rand", "evidence"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = {"source": {}, "comparisons": {}}
    for spec_text in args.eval:
        label, _, directory = spec_text.partition("=")
        runs_path = Path(directory) / "runs.jsonl"
        records = read_jsonl(runs_path)
        report["source"][label] = {
            "runs": runs_path.as_posix(),
            "records": len(records),
            "arms": sorted({r["arm"] for r in records}),
            "kinds": sorted({r["kind"] for r in records}),
            "arms_by_kind": {
                kind: sorted({r["arm"] for r in records if r["kind"] == kind})
                for kind in sorted({r["kind"] for r in records})
            },
        }
        keyed = {(r["id"], r["arm"]): r for r in records}
        for arm_a, arm_b in args.arm_pair:
            label_key = f"{label}:{arm_a}-vs-{arm_b}"
            report["comparisons"][label_key] = compare(keyed, arm_a, arm_b, args.kinds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
