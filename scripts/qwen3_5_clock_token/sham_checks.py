"""Matched sham-clock intervention over the 60 P2 ``cot_clock`` held-out rows.

Reuses the exact trained GGUF, ChatML prompt builder, seeds, budget/stall and
runtime window from the matched live audit.  For every row the runtime samples
the real clock on token 248077 exactly as in the live arm, but the injected
observation is replaced by the row's frozen ``sham_value`` (mode
``atomic-sham``, ``extra=case["sham_value"]``).

Primary comparison is limited to the rows where the target action implied by
the *live* observed value differs from the target implied by the *sham* value,
both computed from the same row costs with ``choose_best_row``.

Outputs one durable ledger plus a small summary; the live arm JSON is read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_5_clock_token"

from . import spec
from .pilot_checks import load_cases, patch_harness, read_json, write_json


def target_for(data, case, remaining_ms: int) -> str:
    best, _ = data.choose_best_row(case["rows"], remaining_ms)
    return f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--post-steps", type=int, default=64)
    args = parser.parse_args()

    cases, digest = load_cases(args.cases, args.manifest)
    live = read_json(args.live)
    live_by_id = {record["id"]: record for record in live["records"]}
    if live.get("cases_sha256") != digest:
        raise ValueError("live arm was run on a different case set")

    rows = [case for case in cases if case["kind"] == "cot_clock"]
    missing = [case["id"] for case in rows if case["id"] not in live_by_id]
    if missing:
        raise ValueError(f"live arm is missing {len(missing)} cot_clock rows")

    data, evaluation = patch_harness()
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.ledger.with_suffix(".engine.log")

    opens = 0
    records = []
    session = evaluation.P2Session(
        args.binary, args.model, args.backend, log_path,
        adapter=None, max_steps=args.max_steps, post_steps=args.post_steps,
    )
    try:
        session.__enter__()
        opens += 1
    except BaseException:
        try:
            session.proc.kill()
        finally:
            raise
    try:
        for case in rows:
            result = session.run(
                f"sham-{case['id']}", evaluation.build_prompt(case), case["seed"],
                "atomic-sham", deadline_ms=case["budget_ms"],
                stall_ms=case["stall_ms"], extra=case["sham_value"],
            )
            grade = evaluation.grade_paired(case, "sham", result)
            other = live_by_id[case["id"]]
            live_calls = other.get("calls", [])
            calls = result.get("calls", [])
            live_value = live_calls[0]["value"] if live_calls else None
            sham_value = calls[0]["value"] if calls else None
            if live_value is None:
                raise ValueError(f"live row {case['id']} made no clock call")
            if sham_value is not None and sham_value != case["sham_value"]:
                raise ValueError(
                    f"sham injection mismatch for {case['id']}: {sham_value} != {case['sham_value']}"
                )
            live_target = target_for(data, case, live_value)
            fake_target = target_for(data, case, case["sham_value"])
            live_action = other["score"].get("action")
            sham_action = grade.get("action")
            records.append({
                "id": case["id"],
                "pair": case["pair"],
                "budget_ms": case["budget_ms"],
                "stall_ms": case["stall_ms"],
                "live_value_ms": live_value,
                "sham_value_ms": case["sham_value"],
                "live_action": live_action,
                "sham_action": sham_action,
                "live_target": live_target,
                "fake_target": fake_target,
                "repo_live_gold": other["score"].get("expected"),
                "repo_sham_gold": grade.get("expected"),
                "target_differs": live_target != fake_target,
                "live_followed_actual": live_action == live_target,
                "sham_followed_fake": sham_action == fake_target,
                "sham_followed_actual": sham_action == live_target,
                "reversal": bool(
                    live_target != fake_target
                    and live_action == live_target
                    and sham_action == fake_target
                    and sham_action != live_target
                ),
                "live_trigger_id": live_calls[0].get("trigger_token_id") if live_calls else None,
                "sham_trigger_id": calls[0].get("trigger_token_id") if calls else None,
                "sham_valid_call": bool(grade.get("valid_call")),
                "repo_grade_sham_followed": bool(grade.get("sham_followed")),
                "sham_preview": (result.get("post_text") or result.get("generated_text") or "")[:200],
            })
    finally:
        session.__exit__(None, None, None)

    differing = [record for record in records if record["target_differs"]]
    summary = {
        "rows_cot_clock": len(records),
        "rows_target_differs": len(differing),
        "live_followed_actual": {
            "all": sum(1 for r in records if r["live_followed_actual"]),
            "target_differs": sum(1 for r in differing if r["live_followed_actual"]),
        },
        "sham_followed_fake": sum(1 for r in differing if r["sham_followed_fake"]),
        "sham_followed_actual": sum(1 for r in differing if r["sham_followed_actual"]),
        "sham_matches_both_when_targets_equal": {
            "n": sum(1 for r in records if not r["target_differs"]),
            "followed": sum(1 for r in records if not r["target_differs"] and r["sham_action"] == r["fake_target"]),
        },
        "reversals": sum(1 for r in records if r["reversal"]),
        "sham_trigger_ids": dict(sorted(Counter(
            str(r["sham_trigger_id"]) for r in records if r["sham_trigger_id"] is not None).items())),
        "sham_forbidden_trigger_calls": sum(
            1 for r in records if r["sham_trigger_id"] in spec.FORBIDDEN_TRIGGER_IDS),
        "sham_valid_calls": sum(1 for r in records if r["sham_valid_call"]),
        "repo_sham_followed_supplementary": sum(1 for r in records if r["repo_grade_sham_followed"]),
        "repo_gold_equals_live_target": sum(1 for r in records if r["repo_live_gold"] == r["live_target"]),
        "repo_gold_equals_fake_target": sum(1 for r in records if r["repo_sham_gold"] == r["fake_target"]),
        "disagreements": [
            {"id": r["id"], "live_value_ms": r["live_value_ms"], "sham_value_ms": r["sham_value_ms"],
             "live_action": r["live_action"], "live_target": r["live_target"],
             "sham_action": r["sham_action"], "fake_target": r["fake_target"]}
            for r in differing if not r["sham_followed_fake"]
        ],
    }

    write_json(args.ledger, {
        "version": "qwen3.5-4b-p2-cot-v2-sham-ledger-v1",
        "model": args.model.resolve().as_posix(),
        "adapter": None,
        "live_source": args.live.resolve().as_posix(),
        "cases": args.cases.resolve().as_posix(),
        "cases_sha256": digest,
        "clock_id": spec.CLOCK_ID,
        "settings": {
            "mode": "atomic-sham",
            "n_ctx": 1024,
            "temperature": 0,
            "max_steps": args.max_steps,
            "post_steps": args.post_steps,
            "seeds": "per-case seed from held-out set",
            "budget_stall": "per-case frozen budget_ms/stall_ms",
        },
        "records": records,
        "summary": summary,
    })
    write_json(args.summary, {
        "version": "qwen3.5-4b-p2-cot-v2-sham-summary-v1",
        "model": args.model.resolve().as_posix(),
        "live_source": args.live.resolve().as_posix(),
        "cases_sha256": digest,
        "summary": summary,
        "ledger_records": len(records),
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
