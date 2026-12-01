"""R7 precision-only paired pilot: Q4_K_M vs Q8_0, native thinking only.

Reuses R6's ``load_cases``/``run_one``/native SSE transport/strict final
parser unchanged.  The only experimental axis is the quantization of the same
F16 source.  Four fixed R6 development boards, one native-thinking request per
board per precision (8 scored requests total), plus one synthetic smoke per
precision.

The script never launches or stops llama-server; server lifecycle is recorded
separately with real PIDs and the listening port.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_g_qwen35_relative_one_request_r6 as r6  # noqa: E402
from phase_g_qwen35_native_thinking_stage1 import (  # noqa: E402
    HttpSSETransport,
    probe_server,
    stream_chat,
    utc_now_safe,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/qwen35-precision-r7-20261130"
CASE_ORDER = ("g-win-00-03", "g-win-00-04", "g-blo-00-03", "g-blo-00-04")
PRECISIONS = {
    "q8": {
        "label": "Q8_0",
        "model": "/mnt/e/rtp-qwen35-precision-r7/qwen3.5-4b-Q8_0.gguf",
        "windows_path": r"E:\rtp-qwen35-precision-r7\qwen3.5-4b-Q8_0.gguf",
        "file_size": 4610580192,
    },
    "q4": {
        "label": "Q4_K_M",
        "model": "/mnt/e/rtp-qwen35-precision-r7/qwen3.5-4b-Q4_K_M.gguf",
        "windows_path": r"E:\rtp-qwen35-precision-r7\qwen3.5-4b-Q4_K_M.gguf",
        "file_size": 2783446752,
    },
}
ALIAS = "rtp-qwen35-r7"
SERVER = {
    "base_url": "http://127.0.0.1:18080",
    "binary": "/root/build-llama-cuda/bin/llama-server",
    "alias": ALIAS,
    "flags": "-c 16384 --parallel 1 -ngl 99 --jinja --metrics "
             "-ctk q8_0 -ctv q8_0 -fa on --fit off",
}
OLD_R6_SUMMARY = (ROOT / "artifacts/research/phase-g/"
                  "qwen35-relative-one-request-r6-20261130/summary.json")


def ordered_cases() -> list[dict]:
    cases = r6.load_cases()
    by_id = {case["id"]: case for case in cases}
    if set(by_id) != set(CASE_ORDER):
        raise SystemExit(f"unexpected R6 dev set: {sorted(by_id)}")
    return [by_id[cid] for cid in CASE_ORDER]


def gpu_snapshot() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        return {"query": out, "compute_apps": apps}
    except Exception as exc:  # audit only
        return {"error": f"{type(exc).__name__}: {exc}"}


def rows_path(root: Path, precision: str) -> Path:
    return root / f"rows-{precision}.jsonl"


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def cmd_plan(args) -> None:
    root = args.out
    if rows_path(root, "q8").exists() or rows_path(root, "q4").exists():
        raise SystemExit("refusing to plan over existing scored rows")
    cases = ordered_cases()
    geometry = [r6.assert_case_geometry(case) for case in cases]
    plan = {
        "schema": "rtp-qwen35-precision-r7-plan-v1",
        "created_utc": utc_now_safe(),
        "inference_performed_before_plan": False,
        "purpose": ("precision-only paired diagnostic on four reused R6 development "
                    "boards; not independent validation, not a formal pool"),
        "single_axis": "GGUF quantization (Q8_0 vs Q4_K_M) from the same F16 source",
        "source": {
            "path": "F:/AI/metatuned/qwen3.5-4b-F16.gguf",
            "size_bytes": 8665620192,
            "tensors": 441,
            "authoring_sha_scan": "not performed (per scope)",
        },
        "quantization": {
            "tool": "F:/llamacpp/llama-quantize.exe (b9460, de6f727aa)",
            "common_options": "type + 8 CPU threads; no imatrix, no requantize",
            "commands": [
                "llama-quantize.exe F:/AI/metatuned/qwen3.5-4b-F16.gguf "
                "E:/rtp-qwen35-precision-r7/qwen3.5-4b-Q4_K_M.gguf Q4_K_M 8",
                "llama-quantize.exe F:/AI/metatuned/qwen3.5-4b-F16.gguf "
                "E:/rtp-qwen35-precision-r7/qwen3.5-4b-Q8_0.gguf Q8_0 8",
            ],
            "status": {"Q4_K_M": "exit=0, 119.9 s", "Q8_0": "exit=0, 261.6 s"},
        },
        "weights": {key: value for key, value in PRECISIONS.items()},
        "case_order": list(CASE_ORDER),
        "cases": [{"id": c["id"], "kind": c["kind"], "player": c["player"],
                   "target": c["target"], "board_key": c["board_key"]} for c in cases],
        "geometry": geometry,
        "arm": {"name": "thinking", "enable_thinking": True},
        "sampling": dict(r6.SAMPLING),
        "seed": r6.SEED,
        "max_tokens": r6.MAX_TOKENS,
        "cap_policy": "8192 or finish_reason=length is a strict failure; no clock cutoff, no budget, no final inferred from reasoning",
        "final_parser": "phase_g_qwen35_native_thinking_stage1.parse_stage1_move (exact one MOVE: n line)",
        "scored_requests": 8,
        "smoke_requests": 2,
        "server": SERVER,
        "request_alias": ALIAS,
        "shared_server_config": ("identical for both weights: -c 16384 --parallel 1 -ngl 99 "
                                 "--jinja --metrics -ctk q8_0 -ctv q8_0 -fa on --fit off"),
        "server_serialization": "Q8_0 first, stop and verify, then Q4_K_M; same flags",
        "stop_policy": "stop the actual llama-server PID serving 127.0.0.1:18080 and confirm port/GPU release per arm",
        "old_q4_reference": {
            "path": str(OLD_R6_SUMMARY),
            "note": "old F-drive Q4_K_M, different file; reference only, never a substitute for the same-source new Q4",
        },
        "reuse": ("r6.load_cases, r6.run_one, stage1.HttpSSETransport/stream_chat and "
                  "the strict Stage 1 final parser are imported unchanged"),
    }
    root.mkdir(parents=True, exist_ok=True)
    r6.stage1.atomic_write_json(root / "run_plan.json", plan)
    print(f"plan written: {root / 'run_plan.json'}")
    for case in cases:
        print(case["id"], case["kind"], case["target"])


def smoke_payload(alias: str) -> dict:
    return {
        "model": alias,
        "messages": [{"role": "system", "content": r6.SMOKE_SYSTEM},
                     {"role": "user", "content": r6.SMOKE_USER}],
        **r6.SAMPLING,
        "max_tokens": 512,
        "seed": r6.SEED,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }


def cmd_smoke(args) -> None:
    root = args.out
    meta = PRECISIONS[args.precision]
    if not (root / "run_plan.json").is_file():
        raise SystemExit("plan missing; run plan first")
    handshake = probe_server(args.server_url)
    if handshake["model_path"] != meta["model"]:
        raise SystemExit(f"server model {handshake['model_path']} != {meta['model']}")
    transport = HttpSSETransport(args.server_url, args.response_timeout,
                                 model_alias=handshake["model_alias"])
    before = gpu_snapshot()
    payload = smoke_payload(transport.model_alias)
    t0 = time.perf_counter_ns()
    result = stream_chat(transport, payload, 512, t0)
    duration = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
    after = gpu_snapshot()
    reasoning = result["reasoning_content"]
    content = result["content"].strip()
    thinking_ok = len(reasoning) > 0
    final_ok = bool(re.search(r"^ANSWER:\s*42$", content))
    passed = bool(thinking_ok and final_ok and result.get("finish_reason") == "stop")
    record = {
        "schema": "rtp-qwen35-precision-r7-smoke-v1",
        "created_utc": utc_now_safe(),
        "precision": args.precision,
        "weight": meta,
        "base_url": args.server_url,
        "server_handshake": handshake,
        "gpu_before": before,
        "gpu_after": after,
        "task": {"system": r6.SMOKE_SYSTEM, "user": r6.SMOKE_USER, "expected": "ANSWER: 42"},
        "enable_thinking": True,
        "reasoning_chars": len(reasoning),
        "reasoning_excerpt": reasoning[:300],
        "content": content,
        "finish_reason": result.get("finish_reason"),
        "output_tokens": result.get("output_tokens"),
        "usage": result.get("usage"),
        "server_timings": result.get("server_timings"),
        "duration_ms": duration,
        "thinking_channel_nonempty": thinking_ok,
        "final_channel_correct": final_ok,
        "passed": passed,
    }
    r6.stage1.atomic_write_json(root / f"smoke-{args.precision}.json", record)
    print(f"smoke {args.precision} passed={passed} reasoning_chars={len(reasoning)} "
          f"content={content!r} finish={result.get('finish_reason')} "
          f"tokens={result.get('output_tokens')} {duration}ms")
    if not passed:
        raise SystemExit("smoke failed: channel separation or final answer not demonstrated")


def cmd_run(args) -> None:
    root = args.out
    meta = PRECISIONS[args.precision]
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    smoke = json.loads((root / f"smoke-{args.precision}.json").read_text(encoding="utf-8"))
    if not smoke.get("passed"):
        raise SystemExit("smoke did not pass; refusing scored run")
    cases = ordered_cases()
    if [c["id"] for c in cases] != plan["case_order"]:
        raise SystemExit("plan/case order mismatch")
    handshake = probe_server(args.server_url)
    if handshake["model_path"] != meta["model"]:
        raise SystemExit(f"unexpected model path: {handshake['model_path']}")
    if handshake["n_ctx"] != 16384:
        raise SystemExit(f"unexpected n_ctx: {handshake['n_ctx']}")
    if handshake["model_alias"] != ALIAS:
        raise SystemExit(f"unexpected alias: {handshake['model_alias']}")
    transport = HttpSSETransport(args.server_url, args.response_timeout,
                                 model_alias=handshake["model_alias"])
    r6.stage1.atomic_write_json(root / f"server-handshake-{args.precision}.json", handshake)

    path = rows_path(root, args.precision)
    existing = read_rows(path)
    if existing:
        raise SystemExit(f"refusing to append over {len(existing)} existing rows: {path}")
    for index, case in enumerate(cases):
        row = r6.run_one(case, "thinking", "precision-r7", index, 0, transport)
        row["precision"] = args.precision
        row["weight_label"] = meta["label"]
        row["model_path"] = meta["model"]
        row["position_in_run"] = index
        row["request_alias"] = handshake["model_alias"]
        append_row(path, row)
        print(f"{case['id']} {args.precision} {row['status']} parsed={row['parsed_column']} "
              f"tok={row['output_tokens']} finish={row['finish_reason']} "
              f"{row['duration_ms']}ms", flush=True)
    rows = read_rows(path)
    if len(rows) != 4:
        raise SystemExit(f"expected 4 rows, got {len(rows)}")
    summary = summarize(rows, args.precision, plan)
    r6.stage1.atomic_write_json(root / f"summary-{args.precision}.json", summary)
    print(json.dumps(summary["arm"], indent=1))


def summarize(rows: list[dict], precision: str, plan: dict) -> dict:
    n = len(rows)
    return {
        "schema": "rtp-qwen35-precision-r7-summary-v1",
        "created_utc": utc_now_safe(),
        "precision": precision,
        "weight": PRECISIONS[precision],
        "purpose": "precision-only development diagnostic; not independent validation",
        "cases": [row["case_id"] for row in rows],
        "arm": {
            "n": n,
            "correct": sum(1 for r in rows if r["correct"]),
            "legal": sum(1 for r in rows if r["legal"]),
            "capped": sum(1 for r in rows if r["cap_hit"]),
            "missing": sum(1 for r in rows if r["parsed_column"] is None),
            "infra_errors": sum(1 for r in rows if r["infra_error"]),
            "natural_stop": sum(1 for r in rows if r["finish_reason"] == "stop"),
            "mean_output_tokens": round(sum(r["output_tokens"] or 0 for r in rows) / n, 1),
            "mean_duration_ms": round(sum(r["duration_ms"] for r in rows) / n, 1),
            "cap_ordinals": [i + 1 for i, r in enumerate(rows) if r["cap_hit"]],
            "finish_reasons": {fr: sum(1 for r in rows if r["finish_reason"] == fr)
                               for fr in {r["finish_reason"] for r in rows}},
        },
        "sampling": plan["sampling"],
        "max_tokens": plan["max_tokens"],
        "seed": plan["seed"],
        "rows": [{
            "case_id": r["case_id"], "kind": r["kind"], "target": r["target"],
            "position": r["position_in_run"], "status": r["status"],
            "parsed": r["parsed_column"], "correct": r["correct"],
            "cap_hit": r["cap_hit"], "finish": r["finish_reason"],
            "finish_reason": r["finish_reason"],
            "output_tokens": r["output_tokens"],
            "reasoning_chars": r["reasoning_chars"], "content_chars": r["content_chars"],
            "duration_ms": r["duration_ms"],
        } for r in rows],
    }


def cmd_report(args) -> None:
    root = args.out
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    q8 = {r["case_id"]: r for r in read_rows(rows_path(root, "q8"))}
    q4 = {r["case_id"]: r for r in read_rows(rows_path(root, "q4"))}
    if set(q8) != set(CASE_ORDER) or set(q4) != set(CASE_ORDER):
        raise SystemExit("need four rows per precision before reporting")
    old = json.loads(OLD_R6_SUMMARY.read_text(encoding="utf-8"))["arms"]["thinking"]
    pairs = []
    for cid in CASE_ORDER:
        a, b = q8[cid], q4[cid]
        pairs.append({
            "case_id": cid, "kind": a["kind"], "target": a["target"],
            "q8": {"status": a["status"], "parsed": a["parsed_column"],
                   "correct": a["correct"], "cap": a["cap_hit"],
                   "finish": a["finish_reason"], "tokens": a["output_tokens"],
                   "duration_ms": a["duration_ms"]},
            "q4": {"status": b["status"], "parsed": b["parsed_column"],
                   "correct": b["correct"], "cap": b["cap_hit"],
                   "finish": b["finish_reason"], "tokens": b["output_tokens"],
                   "duration_ms": b["duration_ms"]},
            "delta_tokens_q8_minus_q4": (a["output_tokens"] or 0) - (b["output_tokens"] or 0),
            "delta_duration_ms_q8_minus_q4": round(a["duration_ms"] - b["duration_ms"], 3),
            "same_outcome": (a["status"] == b["status"]),
        })
    report = {
        "schema": "rtp-qwen35-precision-r7-report-v1",
        "created_utc": utc_now_safe(),
        "plan": str(root / "run_plan.json"),
        "q8_summary": json.loads((root / "summary-q8.json").read_text(encoding="utf-8")),
        "q4_summary": json.loads((root / "summary-q4.json").read_text(encoding="utf-8")),
        "pairs": pairs,
        "old_r6_q4_thinking": old,
    }
    r6.stage1.atomic_write_json(root / "paired-report.json", report)
    lines = [
        "# R7 precision-only paired pilot: Q4_K_M vs Q8_0 (native thinking)",
        "",
        "Development diagnostic only; the four boards are reused from R6. "
        "Only the GGUF quantization differs. No held-out case was read.",
        "",
        "| case | kind | target | Q8_0 | Q4_K_M | delta tokens | delta ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in pairs:
        def cell(side):
            return (f"{side['status']} ({side['parsed']}, {side['tokens']} tok, "
                    f"{side['duration_ms']} ms)")
        lines.append(f"| {p['case_id']} | {p['kind']} | {p['target']} | "
                     f"{cell(p['q8'])} | {cell(p['q4'])} | "
                     f"{p['delta_tokens_q8_minus_q4']} | {p['delta_duration_ms_q8_minus_q4']} |")
    lines += [
        "",
        "Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0, "
        "presence_penalty 1.5, repeat_penalty 1.0, seed 20261130, cap 8192 "
        "(length = failure, no final inferred from reasoning).",
        "",
        f"Q8_0: {root / 'summary-q8.json'}",
        f"Q4_K_M: {root / 'summary-q4.json'}",
        f"Pairs: {root / 'paired-report.json'}",
    ]
    (root / "output.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report rewritten: {root / 'output.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--server-url", default="http://127.0.0.1:18080")
    parser.add_argument("--response-timeout", type=float, default=1800.0)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan").set_defaults(func=cmd_plan)
    for name, func in (("smoke", cmd_smoke), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("--precision", choices=sorted(PRECISIONS), required=True)
        p.set_defaults(func=func)
    sub.add_parser("report").set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
