"""Matched capability/trigger checks for the Qwen3.5 clock pilot.

Runs the **same** 80 held-out P2 cases, seeds, budgets, and hidden stalls
against a base GGUF and the trained base+LoRA pair, using the existing
``p2_cot_deadline_eval`` session and scorer with only three constants patched:

  * ``CLOCK_ID`` -> 248077,
  * ``CLOCK_TEXT`` -> ``<|rtp_clock|>``,
  * the system prompt and chat wrapper -> the migrated text-only prompt.

It then reports capability (ACTION correctness), trigger use (valid 248077
calls, false calls on direct-evidence cases), and a per-case matched table.

Subcommands::

    run      evaluate one model/adapter pair
    trigger  one-episode smoke that must sample 248077
    compare  match base and trained JSONs and enforce acceptance gates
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


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def qwen35_chat(system, user, examples=()):
    """ChatML without a thinking block, matching the migrated SFT segments."""
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for question, response in examples:
        text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{response}\n"
    return text + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def patch_harness():
    import p2_cot_deadline_data as data
    import p2_cot_deadline_eval as evaluation

    system = data.SYSTEM.replace("<|box_start|>", spec.CLOCK_SPELLING)
    if "<|box_start|>" in system:
        raise AssertionError("P2 system prompt still contains the legacy clock literal")
    data.chat = qwen35_chat
    data.SYSTEM = system
    data.CLOCK_ID = spec.CLOCK_ID
    data.CLOCK_TEXT = spec.CLOCK_SPELLING
    evaluation.chat = qwen35_chat
    evaluation.SYSTEM = system
    evaluation.CLOCK_ID = spec.CLOCK_ID
    return data, evaluation


def load_cases(path: Path, manifest_path: Path) -> tuple[list[dict], str]:
    cases = read_jsonl(path)
    digest = spec.sha256_file(path)
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        expected = manifest.get("sha256", {}).get(path.name)
        if expected is not None and expected != digest:
            raise ValueError(f"{path} does not match its manifest hash")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate held-out case IDs")
    return cases, digest


def summarize(records: list[dict]) -> dict:
    out = {}
    for kind in ("cot_clock", "direct_evidence"):
        subset = [record for record in records if record["kind"] == kind]
        if not subset:
            continue
        trigger_ids = Counter(
            str(call.get("trigger_token_id"))
            for record in subset for call in record.get("calls", [])
        )
        forbidden = sum(
            1 for record in subset for call in record.get("calls", [])
            if call.get("trigger_token_id") in spec.FORBIDDEN_TRIGGER_IDS
        )
        out[kind] = {
            "total": len(subset),
            "triggered": sum(1 for record in subset if record.get("calls")),
            "valid_triggered": sum(1 for record in subset if record["score"]["valid_call"]),
            "correct": sum(1 for record in subset if record["score"]["correct"]),
            "false_calls": sum(1 for record in subset if record["score"].get("false_call")),
            "forbidden_trigger_calls": forbidden,
            "trigger_ids": dict(sorted(trigger_ids.items())),
        }
    return out


def run_cases(args) -> None:
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")
    cases, digest = load_cases(args.cases, args.manifest)
    if args.limit:
        cases = cases[:args.limit]
    data, evaluation = patch_harness()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".engine.log")

    records = []
    with evaluation.P2Session(
        args.binary, args.model, args.backend, log_path,
        adapter=args.adapter, max_steps=args.max_steps, post_steps=args.post_steps,
    ) as session:
        for case in cases:
            result = session.run(
                f"{args.tag}-{case['id']}", evaluation.build_prompt(case), case["seed"],
                "atomic", deadline_ms=case["budget_ms"], stall_ms=case["stall_ms"],
            )
            score = evaluation.grade_paired(case, "active", result)
            calls = result.get("calls", [])
            text = result.get("post_text") if calls else result.get("generated_text")
            records.append({
                "id": case["id"],
                "pair": case["pair"],
                "kind": case["kind"],
                "quoted": bool(case.get("quoted")),
                "seed": case["seed"],
                "budget_ms": case["budget_ms"],
                "stall_ms": case["stall_ms"],
                "calls": calls,
                "trigger_ids": [call.get("trigger_token_id") for call in calls],
                "score": score,
                "action": score.get("action"),
                "expected": score.get("expected"),
                "preview": (text or "")[:240],
            })

    payload = {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-eval-v1",
        "tag": args.tag,
        "model": args.model.resolve().as_posix(),
        "adapter": args.adapter.resolve().as_posix() if args.adapter else None,
        "cases": args.cases.resolve().as_posix(),
        "cases_sha256": digest,
        "clock_id": spec.CLOCK_ID,
        "clock_spelling": spec.CLOCK_SPELLING,
        "records": records,
        "summary": summarize(records),
    }
    write_json(args.out, payload)
    print(json.dumps({"tag": args.tag, "summary": payload["summary"],
                      "out": args.out.as_posix()}, indent=2))


def run_trigger(args) -> None:
    cases, digest = load_cases(args.cases, args.manifest)
    case = next((item for item in cases if item["kind"] == "cot_clock"), None)
    if case is None:
        raise ValueError("no cot_clock case found")
    _, evaluation = patch_harness()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".engine.log")
    with evaluation.P2Session(args.binary, args.model, args.backend, log_path,
                              adapter=args.adapter) as session:
        result = session.run(f"{args.tag}-{case['id']}", evaluation.build_prompt(case),
                             case["seed"], "atomic",
                             deadline_ms=case["budget_ms"], stall_ms=case["stall_ms"])
    calls = result.get("calls", [])
    if not calls or calls[0].get("trigger_token_id") != spec.CLOCK_ID:
        raise RuntimeError(f"runtime did not sample clock id {spec.CLOCK_ID}: {calls}")
    if calls[0].get("trigger_token_id") in spec.FORBIDDEN_TRIGGER_IDS:
        raise RuntimeError("runtime sampled a forbidden legacy/FIM trigger id")
    payload = {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-trigger-v1",
        "tag": args.tag,
        "case": case["id"],
        "cases_sha256": digest,
        "expected_trigger_token_id": spec.CLOCK_ID,
        "calls": calls,
        "sampled_clock_verified": True,
        "preview": (result.get("post_text") or result.get("generated_text", ""))[:240],
    }
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2))


def _gates(base: dict, trained: dict) -> dict:
    base_cot = base["summary"].get("cot_clock", {})
    trained_cot = trained["summary"].get("cot_clock", {})
    base_direct = base["summary"].get("direct_evidence", {})
    trained_direct = trained["summary"].get("direct_evidence", {})
    trained_trigger_ids = {
        str(call.get("trigger_token_id"))
        for record in trained["records"] for call in record.get("calls", [])
    }
    return {
        "same_case_set": [record["id"] for record in base["records"]]
        == [record["id"] for record in trained["records"]],
        "same_cases_sha256": base["cases_sha256"] == trained["cases_sha256"],
        "trained_clock_row_used": trained_cot.get("valid_triggered", 0) > 0,
        "trained_trigger_ids_only_248077": trained_trigger_ids <= {str(spec.CLOCK_ID)},
        "no_forbidden_trigger_ids": all(
            not (set(record.get("trigger_ids", [])) & set(spec.FORBIDDEN_TRIGGER_IDS))
            for record in trained["records"] + base["records"]),
        "trained_direct_false_calls_zero": trained_direct.get("false_calls", 0) == 0,
        "trained_direct_correct_ge_base": trained_direct.get("correct", 0)
        >= base_direct.get("correct", 0),
        "trained_cot_correct_ge_base": trained_cot.get("correct", 0)
        >= base_cot.get("correct", 0),
        "trained_cot_valid_trigger_ge_base": trained_cot.get("valid_triggered", 0)
        >= base_cot.get("valid_triggered", 0),
    }


def compare(args) -> None:
    base = read_json(args.base)
    trained = read_json(args.trained)
    gates = _gates(base, trained)
    integrity_keys = ("same_case_set", "same_cases_sha256",
                      "trained_trigger_ids_only_248077", "no_forbidden_trigger_ids")
    capability_keys = ("trained_clock_row_used", "trained_direct_false_calls_zero",
                       "trained_direct_correct_ge_base", "trained_cot_correct_ge_base",
                       "trained_cot_valid_trigger_ge_base")
    integrity_ok = all(gates[key] for key in integrity_keys)
    capability_ok = all(gates[key] for key in capability_keys)
    matched = []
    base_by_id = {record["id"]: record for record in base["records"]}
    for record in trained["records"]:
        other = base_by_id.get(record["id"])
        if other is None:
            continue
        matched.append({
            "id": record["id"],
            "kind": record["kind"],
            "base": {"triggered": bool(other.get("calls")),
                     "correct": bool(other["score"].get("correct")),
                     "action": other["score"].get("action")},
            "trained": {"triggered": bool(record.get("calls")),
                        "correct": bool(record["score"].get("correct")),
                        "action": record["score"].get("action")},
        })
    payload = {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-matched-v1",
        "base": base["model"],
        "trained": trained["model"],
        "adapter": trained["adapter"],
        "cases_sha256": trained["cases_sha256"],
        "summary": {"base": base["summary"], "trained": trained["summary"]},
        "gates": gates,
        "integrity_ok": integrity_ok,
        "capability_ok": capability_ok,
        "ok": integrity_ok and (capability_ok if args.strict else True),
        "matched": matched,
    }
    write_json(args.out, payload)
    print(json.dumps({key: payload[key] for key in
                      ("ok", "integrity_ok", "capability_ok", "gates")}, indent=2))
    if not payload["ok"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = {
        "cases": (Path, spec.DEFAULT_OUT / "heldout-cases.jsonl"),
        "manifest": (Path, spec.DEFAULT_OUT / "dataset-manifest.json"),
        "binary": (Path, Path("out/build/Release/rtp_cli.exe")),
        "backend": (Path, Path("F:/llamacpp")),
    }
    run = sub.add_parser("run", help="evaluate one checkpoint")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--tag", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cases", type=Path, default=common["cases"][1])
    run.add_argument("--manifest", type=Path, default=common["manifest"][1])
    run.add_argument("--binary", type=Path, default=common["binary"][1])
    run.add_argument("--backend", type=Path, default=common["backend"][1])
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--max-steps", type=int, default=96)
    run.add_argument("--post-steps", type=int, default=64)
    trigger = sub.add_parser("trigger", help="one-episode sampled-trigger smoke")
    trigger.add_argument("--model", type=Path, required=True)
    trigger.add_argument("--adapter", type=Path)
    trigger.add_argument("--tag", default="trained")
    trigger.add_argument("--out", type=Path, required=True)
    trigger.add_argument("--cases", type=Path, default=common["cases"][1])
    trigger.add_argument("--manifest", type=Path, default=common["manifest"][1])
    trigger.add_argument("--binary", type=Path, default=common["binary"][1])
    trigger.add_argument("--backend", type=Path, default=common["backend"][1])
    cmp = sub.add_parser("compare", help="match base and trained evaluations")
    cmp.add_argument("--base", type=Path, required=True)
    cmp.add_argument("--trained", type=Path, required=True)
    cmp.add_argument("--out", type=Path, required=True)
    cmp.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run_cases(args)
    elif args.command == "trigger":
        run_trigger(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
