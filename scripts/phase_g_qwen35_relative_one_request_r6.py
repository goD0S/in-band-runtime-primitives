"""R6 single-cell: native Qwen3.5 one-request thinking on/off on four dev boards.

Scope: exactly one cell, the four R5-locked development boards, two arms
(``thinking`` = enable_thinking true, ``direct`` = false), one request per row.
Both arms share the real axis-free 4-cell windows, M/T role mapping, prompt,
sampler, seed and 8192-token cap.  Only ``chat_template_kwargs.enable_thinking``
differs.  This is an explicitly non-independent development diagnostic; the
frozen held-out pool is never read.

Commands (PowerShell, repo root):
    python scripts/phase_g_qwen35_relative_one_request_r6.py review-r5
    python scripts/phase_g_qwen35_relative_one_request_r6.py plan
    python scripts/phase_g_qwen35_relative_one_request_r6.py smoke --base-url http://127.0.0.1:18080
    python scripts/phase_g_qwen35_relative_one_request_r6.py run   --base-url http://127.0.0.1:18080
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_g_qwen35_native_thinking_stage1 as stage1  # noqa: E402
from phase_g_free_cot_gate import atomic_write_json, create_schedule  # noqa: E402
from phase_g_qwen35_windows import render_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/qwen35-relative-one-request-r6-20261130"
DEV_PATH = ROOT / "artifacts/research/phase-g/free-cot-deadline-gate/dataset/positions-dev.json"
R5_RUNS = (ROOT / "artifacts/research/phase-g/qwen35-prompt-sampler-r5-20261130"
           / "cells/new-t1.0/runs.jsonl")

CASE_IDS = ("g-win-00-03", "g-blo-00-03", "g-win-00-04", "g-blo-00-04")
ARMS = ("thinking", "direct")
CELL = "one-request-r6"
MAX_TOKENS = 8192
SEED = 20261130
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
}

SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board; four in a row "
    "wins. Each line gives one legal column number, then that column's real "
    "4-character windows. M is your disc, T is the opponent's disc, . is an "
    "empty cell, and * is the empty landing cell. If a window is three M plus "
    "*, taking that column wins immediately, so take it. Otherwise, if a "
    "window is three T plus *, take that column to block. Choose exactly one "
    "legal column. Free analysis is allowed only in the reasoning channel. "
    "Your final assistant content must be exactly one line, MOVE: n, with no "
    "other text before or after it."
)
USER_SUFFIX = "Take the move now. Final content: exactly one line MOVE: n."
SMOKE_SYSTEM = (
    "You are a calculator. Your final assistant content must be exactly one "
    "line, ANSWER: <number>, with no other text."
)
SMOKE_USER = "What is 17 + 25? Final content: exactly one line ANSWER: <number>."


# ---------------------------------------------------------------------------
# Cases, role mapping, real windows
# ---------------------------------------------------------------------------
def load_cases() -> list[dict]:
    dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    by_id = {case["id"]: case for case in dev}
    if len(dev) != 28:
        raise SystemExit(f"expected 28 dev boards, got {len(dev)}")
    missing = [cid for cid in CASE_IDS if cid not in by_id]
    if missing:
        raise SystemExit(f"missing dev case ids: {missing}")
    return [by_id[cid] for cid in CASE_IDS]


def role_table(player: str) -> dict[str, str]:
    if player == "X":
        return {"X": "M", "O": "T"}
    if player == "O":
        return {"X": "T", "O": "M"}
    raise ValueError(f"unknown player: {player}")


def window_lines(case: dict) -> list[str]:
    """Real axis-free window lines with only the player/opponent letters renamed."""
    table = role_table(case["player"])
    lines = []
    for line in render_prompt(case, "axis-free").splitlines():
        match = re.match(r"^(\d+): (.*)$", line)
        if not match:
            continue
        column = int(match.group(1))
        windows = match.group(2).split()
        lines.append(f"{column}: " + " ".join(w.translate(str.maketrans(table)) for w in windows))
    return lines


def mapped_windows(case: dict) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for line in window_lines(case):
        column_text, rest = line.split(": ", 1)
        groups[int(column_text)] = rest.split()
    return groups


def oracle(case: dict) -> dict:
    groups = mapped_windows(case)
    wins = [c for c in sorted(groups) if any(w.count("M") == 3 and w.count("*") == 1 for w in groups[c])]
    blocks = [c for c in sorted(groups) if any(w.count("T") == 3 and w.count("*") == 1 for w in groups[c])]
    action = "win" if wins else ("block" if blocks else "open")
    choice = wins[0] if wins else (blocks[0] if blocks else case["legal_columns"][0])
    return {"action": action, "choice": choice, "win_columns": wins, "block_columns": blocks}


def assert_case_geometry(case: dict) -> dict:
    table = role_table(case["player"])
    groups = mapped_windows(case)
    if sorted(groups) != sorted(case["legal_columns"]):
        raise SystemExit(f"{case['id']}: mapped columns {sorted(groups)} != legal {case['legal_columns']}")
    original = {}
    for line in render_prompt(case, "axis-free").splitlines():
        match = re.match(r"^(\d+): (.*)$", line)
        if match:
            original[int(match.group(1))] = match.group(2).split()
    for column, windows in groups.items():
        if len(windows) != len(original[column]):
            raise SystemExit(f"{case['id']}/{column}: window count changed")
        for mapped, raw in zip(windows, original[column]):
            if len(raw) != 4 or len(mapped) != 4:
                raise SystemExit(f"{case['id']}/{column}: window is not 4 glyphs")
            if set(mapped) - set("MT.*"):
                raise SystemExit(f"{case['id']}/{column}: unexpected mapped glyph {mapped}")
            back = mapped.translate(str.maketrans({v: k for k, v in table.items()}))
            if back != raw:
                raise SystemExit(f"{case['id']}/{column}: mapping is not a pure letter rename")
    verdict = oracle(case)
    expected_action = "win" if case["kind"] == "win" else "block"
    if verdict["action"] != expected_action or verdict["choice"] != case["target"]:
        raise SystemExit(f"{case['id']}: oracle {verdict} != {expected_action}/{case['target']}")
    return {
        "case_id": case["id"],
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "mapping": table,
        "windows_sha256": stage1.sha_text("\n".join(window_lines(case))),
        "window_counts": {c: len(v) for c, v in groups.items()},
        "oracle": verdict,
    }


def messages_for(case: dict) -> list[dict]:
    body = "\n".join(window_lines(case))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{body}\n\n{USER_SUFFIX}"},
    ]


def enabled_thinking(arm: str) -> bool:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return arm == "thinking"


def build_payload(case: dict, arm: str, model_alias: str) -> dict:
    return {
        "model": model_alias,
        "messages": messages_for(case),
        "temperature": SAMPLING["temperature"],
        "top_p": SAMPLING["top_p"],
        "top_k": SAMPLING["top_k"],
        "min_p": SAMPLING["min_p"],
        "presence_penalty": SAMPLING["presence_penalty"],
        "repeat_penalty": SAMPLING["repeat_penalty"],
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enabled_thinking(arm)},
    }


def payload_core(payload: dict) -> dict:
    core = json.loads(json.dumps(payload))
    core.pop("chat_template_kwargs", None)
    return core


def assert_matched_pair(first: dict, second: dict) -> None:
    if first["messages"] != second["messages"]:
        raise SystemExit("matched-prompt violation: messages differ between arms")
    if stage1.canonical_sha(payload_core(first)) != stage1.canonical_sha(payload_core(second)):
        raise SystemExit("matched-prompt violation: request core differs between arms")
    if first["chat_template_kwargs"] == second["chat_template_kwargs"]:
        raise SystemExit("arm-setting violation: enable_thinking is identical")


def payload_record(case: dict, arm: str, alias: str) -> dict:
    payload = build_payload(case, arm, alias)
    hashes = stage1.payload_hashes(payload)
    return {
        "arm": arm,
        "messages_sha256": hashes["messages_sha256"],
        "request_core_sha256": hashes["request_core_sha256"],
        "request_sha256": hashes["request_sha256"],
        "enable_thinking": hashes["enable_thinking"],
        "messages": payload["messages"],
        "request_core": payload_core(payload),
        "request": payload,
    }


# ---------------------------------------------------------------------------
# One scored request
# ---------------------------------------------------------------------------
def run_one(case: dict, arm: str, phase: str, pair_index: int, arm_slot: int,
            transport) -> dict:
    payload = build_payload(case, arm, getattr(transport, "model_alias", "default"))
    hashes = stage1.payload_hashes(payload)
    t0_ns = time.perf_counter_ns()
    error = None
    try:
        result = stage1.stream_chat(transport, payload, MAX_TOKENS, t0_ns)
    except Exception as exc:  # keep the failure auditable
        error = f"{type(exc).__name__}: {exc}"
        result = stage1.empty_stream_result(error)
    receipt_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)

    content = result["content"]
    reasoning = result["reasoning_content"]
    parsed = stage1.parse_stage1_move(content) if content else None
    legal = parsed in case["legal_columns"] if parsed is not None else False
    raw_correct = bool(legal and parsed == case["target"])
    capped = bool(result.get("cap_hit"))
    cap_nature = None
    if capped:
        cap_nature = "mixed" if reasoning and content else (
            "content_only" if content else "reasoning_only"
        )
    infra = bool(error)
    accepted = bool(not infra and not capped and legal)
    correct = bool(accepted and raw_correct)
    if infra:
        status = "infra_error"
    elif capped:
        status = "capped"
    elif parsed is None:
        status = "missing"
    elif not legal:
        status = "illegal"
    elif raw_correct:
        status = "correct"
    else:
        status = "wrong_legal"
    return {
        "schema": "rtp-qwen35-relative-one-request-r6-row-v1",
        "phase": phase,
        "cell": CELL,
        "case_id": case["id"],
        "pair_index": pair_index,
        "arm_slot": arm_slot,
        "arm": arm,
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "legal_columns": case["legal_columns"],
        "board_key": case["board_key"],
        "family": case["family"],
        "data_seed": case["data_seed"],
        "messages": payload["messages"],
        "messages_sha256": hashes["messages_sha256"],
        "request_core_sha256": hashes["request_core_sha256"],
        "request_sha256": hashes["request_sha256"],
        "enable_thinking": hashes["enable_thinking"],
        "chat_template_kwargs": payload["chat_template_kwargs"],
        "sampling": dict(SAMPLING),
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "reasoning_content": reasoning,
        "content": content,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "parsed_column": parsed,
        "legal": legal,
        "raw_move_correct": raw_correct,
        "accepted_legal": accepted,
        "correct": correct,
        "status": status,
        "cap_hit": capped,
        "cap_nature": cap_nature,
        "finish_reason": result.get("finish_reason"),
        "eog": bool(result.get("eog")),
        "output_tokens": result.get("output_tokens"),
        "output_tokens_source": result.get("output_tokens_source"),
        "usage_completion_tokens": result.get("usage_completion_tokens"),
        "prompt_tokens": result.get("prompt_tokens"),
        "usage": result.get("usage"),
        "server_timings": result.get("server_timings"),
        "duration_ms": receipt_ms,
        "first_event_ms": result.get("first_event_ms"),
        "first_reasoning_ms": result.get("first_reasoning_ms"),
        "first_content_ms": result.get("first_content_ms"),
        "last_event_ms": result.get("last_event_ms"),
        "chunk_count": result.get("chunk_count"),
        "reasoning_chunks": result.get("reasoning_chunks"),
        "content_chunks": result.get("content_chunks"),
        "saw_done": bool(result.get("saw_done")),
        "event_count": result.get("event_count"),
        "infra_error": error,
        "timestamp_utc": stage1.utc_now_safe(),
    }


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Plan (offline, before any model call)
# ---------------------------------------------------------------------------
def cmd_plan(args) -> None:
    root = args.out
    rows_path = root / "rows.jsonl"
    if rows_path.exists():
        raise SystemExit(f"refusing to plan over existing rows: {rows_path}")
    cases = load_cases()
    geometry = [assert_case_geometry(case) for case in cases]
    alias = "default"
    checks = []
    for case in cases:
        payloads = {arm: payload_record(case, arm, alias) for arm in ARMS}
        assert_matched_pair(payloads["thinking"]["request"], payloads["direct"]["request"])
        checks.append({
            "case_id": case["id"],
            "target": case["target"],
            "messages_sha256": payloads["thinking"]["messages_sha256"],
            "request_core_sha256": payloads["thinking"]["request_core_sha256"],
            "only_enable_thinking_differs": True,
            "enable_thinking": {arm: payloads[arm]["enable_thinking"] for arm in ARMS},
            "messages": payloads["thinking"]["messages"],
            "sampling": dict(SAMPLING),
            "max_tokens": MAX_TOKENS,
            "seed": SEED,
        })
    schedule = create_schedule(cases, ARMS, SEED)
    plan = {
        "schema": "rtp-qwen35-relative-one-request-r6-plan-v1",
        "created_utc": stage1.utc_now_safe(),
        "inference_performed_before_plan": False,
        "purpose": "single-cell development diagnostic; NOT independent validation",
        "reuse_statement": (
            "Four development boards previously locked for R5 cell new-t1.0 are "
            "reused as a diagnostic panel. No held-out case is read."
        ),
        "scope": "one cell: 4 dev boards x 2 arms, exactly 8 requests",
        "not_in_scope": [
            "additional cells", "held-out pool", "independent validation",
            "training", "paper edits", "grammar", "second stage", "early stop",
        ],
        "case_ids": list(CASE_IDS),
        "cases": [{"id": c["id"], "kind": c["kind"], "player": c["player"],
                   "target": c["target"], "board_key": c["board_key"],
                   "data_seed": c["data_seed"]} for c in cases],
        "geometry": geometry,
        "arms": {
            "thinking": {"enable_thinking": True},
            "direct": {"enable_thinking": False},
        },
        "only_arm_difference": "chat_template_kwargs.enable_thinking",
        "sampling": dict(SAMPLING),
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "cap_policy": "length or >=8192 tokens is a strict failure; final never inferred from reasoning",
        "final_parser": "phase_g_qwen35_native_thinking_stage1.parse_stage1_move (exact one MOVE: n line)",
        "grammar": None,
        "prompt": {"system": SYSTEM, "user_suffix": USER_SUFFIX},
        "pair_schedule": schedule,
        "server": {
            "base_url": args.server_url,
            "binary": "/root/build-llama-cuda/bin/llama-server",
            "model": "/mnt/f/AI/metatuned/qwen3.5-4b-Q4_K_M.gguf",
            "flags": "-c 16384 -ngl 99 --jinja --metrics",
        },
        "dev_source": {"path": str(DEV_PATH), "sha256": stage1.file_sha256(DEV_PATH)},
    }
    atomic_write_json(root / "run_plan.json", plan)
    atomic_write_json(root / "payload_check.json", {
        "schema": "rtp-qwen35-relative-one-request-r6-payload-check-v1",
        "checks": checks,
        "all_pairs_matched_except_thinking": True,
    })
    print(f"plan written: {root / 'run_plan.json'}")
    print(f"payload check: {root / 'payload_check.json'}")
    for row in checks:
        print(row["case_id"], row["target"], "pair-ok", row["only_enable_thinking_differs"])


# ---------------------------------------------------------------------------
# Smoke (unrelated synthetic arithmetic; channel separation only)
# ---------------------------------------------------------------------------
def cmd_smoke(args) -> None:
    root = args.out
    if not (root / "run_plan.json").is_file():
        raise SystemExit("plan missing; run plan first")
    transport = stage1.HttpSSETransport(args.server_url, args.response_timeout, model_alias="default")
    handshake = stage1.probe_server(args.server_url)
    transport.model_alias = handshake["model_alias"]
    results = {}
    for arm in ARMS:
        payload = {
            "model": transport.model_alias,
            "messages": [{"role": "system", "content": SMOKE_SYSTEM},
                         {"role": "user", "content": SMOKE_USER}],
            **SAMPLING,
            "max_tokens": 512,
            "seed": SEED,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enabled_thinking(arm)},
        }
        t0 = time.perf_counter_ns()
        result = stage1.stream_chat(transport, payload, 512, t0)
        duration = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        content = result["content"]
        reasoning = result["reasoning_content"]
        results[arm] = {
            "enable_thinking": enabled_thinking(arm),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "reasoning_excerpt": reasoning[:300],
            "content": content.strip(),
            "finish_reason": result.get("finish_reason"),
            "output_tokens": result.get("output_tokens"),
            "duration_ms": duration,
        }
    think = results["thinking"]
    direct = results["direct"]
    think_ok = think["reasoning_chars"] > 0 and re.search(r"ANSWER:\s*42", think["content"])
    direct_ok = direct["reasoning_chars"] == 0 and re.search(r"ANSWER:\s*42", direct["content"])
    passed = bool(think_ok and direct_ok and think["finish_reason"] == "stop"
                  and direct["finish_reason"] == "stop")
    record = {
        "schema": "rtp-qwen35-relative-one-request-r6-smoke-v1",
        "created_utc": stage1.utc_now_safe(),
        "purpose": "unrelated synthetic arithmetic; verifies reasoning_content/final content split",
        "base_url": args.server_url,
        "server_handshake": handshake,
        "task": {"system": SMOKE_SYSTEM, "user": SMOKE_USER, "expected": "ANSWER: 42"},
        "results": results,
        "thinking_channel_nonempty": bool(think_ok),
        "direct_channel_empty": bool(direct_ok),
        "passed": passed,
    }
    atomic_write_json(root / "smoke.json", record)
    print(f"smoke passed={passed}")
    for arm in ARMS:
        print(arm, results[arm]["finish_reason"], results[arm]["reasoning_chars"],
              results[arm]["content_chars"], results[arm]["content"][:80])
    if not passed:
        raise SystemExit("smoke failed: channel separation not demonstrated")


# ---------------------------------------------------------------------------
# Formal pilot run
# ---------------------------------------------------------------------------
def cmd_run(args) -> None:
    root = args.out
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    smoke = json.loads((root / "smoke.json").read_text(encoding="utf-8"))
    if not smoke.get("passed"):
        raise SystemExit("smoke did not pass; refusing formal pilot")
    cases = load_cases()
    if [c["id"] for c in cases] != plan["case_ids"]:
        raise SystemExit("plan/case mismatch")
    geometry = [assert_case_geometry(case) for case in cases]

    transport = stage1.HttpSSETransport(args.server_url, args.response_timeout, model_alias="default")
    handshake = stage1.probe_server(args.server_url)
    if handshake["model_path"] != "/mnt/f/AI/metatuned/qwen3.5-4b-Q4_K_M.gguf":
        raise SystemExit(f"unexpected model path: {handshake['model_path']}")
    if handshake["n_ctx"] != 16384:
        raise SystemExit(f"unexpected n_ctx: {handshake['n_ctx']}")
    transport.model_alias = handshake["model_alias"]
    atomic_write_json(root / "server-handshake.json", handshake)

    schedule = create_schedule(cases, ARMS, SEED)
    if schedule != plan["pair_schedule"]:
        raise SystemExit("pair schedule drifted from plan")
    by_id = {case["id"]: case for case in cases}
    rows_path = root / "rows.jsonl"
    existing = {(row["case_id"], row["arm"]) for row in read_rows(rows_path)}
    expected = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
    if existing - expected or len(existing) != len(expected) and existing:
        raise SystemExit(f"existing rows do not match schedule: {sorted(existing)}")

    for item in schedule:
        case = by_id[item["case_id"]]
        for slot, arm in enumerate(item["arm_order"]):
            if (case["id"], arm) in existing:
                print(f"skip existing {case['id']} {arm}", flush=True)
                continue
            row = run_one(case, arm, "pilot", item["pair_index"], slot, transport)
            row["geometry"] = geometry[item["pair_index"]]
            append_row(rows_path, row)
            print(f"{case['id']} {arm} {row['status']} parsed={row['parsed_column']} "
                  f"tok={row['output_tokens']} finish={row['finish_reason']} "
                  f"{row['duration_ms']}ms", flush=True)

    rows = read_rows(rows_path)
    if len(rows) != 8:
        raise SystemExit(f"expected 8 rows, got {len(rows)}")
    summary = summarize(rows, cases, plan)
    atomic_write_json(root / "summary.json", summary)
    atomic_write_json(root / "server-flags-check.json", {
        "schema": "rtp-qwen35-relative-one-request-r6-flags-v1",
        "created_utc": stage1.utc_now_safe(),
        "expected": plan["server"],
        "handshake": handshake,
        "model_path_ok": handshake["model_path"] == plan["server"]["model"],
        "n_ctx_ok": handshake["n_ctx"] == 16384,
        "chat_template_sha256": handshake.get("chat_template_sha256"),
    })
    write_report(root, summary, plan, rows)


def reasoning_tokens(row: dict) -> tuple[int, str]:
    """Exact when one channel is empty; proportional estimate for a mixed stream."""
    if not row.get("reasoning_content"):
        return 0, "exact_empty"
    total = row.get("output_tokens") or 0
    if not row.get("content"):
        return total, "exact_reasoning_only"
    chars = row.get("reasoning_chars", 0) + row.get("content_chars", 0)
    if not chars:
        return 0, "unavailable"
    return round(total * row["reasoning_chars"] / chars), "estimated_by_chars"


def summarize(rows: list[dict], cases: list[dict], plan: dict) -> dict:
    by_case: dict[str, dict[str, dict]] = {case["id"]: {} for case in cases}
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row
    arms = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        n = len(subset)
        reasoning = [reasoning_tokens(r) for r in subset]
        arms[arm] = {
            "n": n,
            "correct": sum(1 for r in subset if r["correct"]),
            "legal": sum(1 for r in subset if r["legal"]),
            "capped": sum(1 for r in subset if r["cap_hit"]),
            "missing": sum(1 for r in subset if r["parsed_column"] is None),
            "infra_errors": sum(1 for r in subset if r["infra_error"]),
            "reasoning_rows": sum(1 for r in subset if r["reasoning_content"]),
            "reasoning_tokens_total": sum(v for v, _ in reasoning),
            "reasoning_tokens_mean": round(sum(v for v, _ in reasoning) / n, 1),
            "mean_output_tokens": round(sum(r["output_tokens"] or 0 for r in subset) / n, 1),
            "mean_duration_ms": round(sum(r["duration_ms"] for r in subset) / n, 1),
            "finish_reasons": {fr: sum(1 for r in subset if r["finish_reason"] == fr)
                               for fr in {r["finish_reason"] for r in subset}},
        }
    pairs = []
    for case in cases:
        t = by_case[case["id"]]["thinking"]
        d = by_case[case["id"]]["direct"]
        t_reason, t_source = reasoning_tokens(t)
        d_reason, d_source = reasoning_tokens(d)
        pairs.append({
            "case_id": case["id"],
            "kind": case["kind"],
            "player": case["player"],
            "target": case["target"],
            "thinking": {"status": t["status"], "parsed": t["parsed_column"],
                         "correct": t["correct"], "tokens": t["output_tokens"],
                         "reasoning_tokens": t_reason, "reasoning_tokens_source": t_source,
                         "duration_ms": t["duration_ms"], "finish": t["finish_reason"]},
            "direct": {"status": d["status"], "parsed": d["parsed_column"],
                       "correct": d["correct"], "tokens": d["output_tokens"],
                       "reasoning_tokens": d_reason, "reasoning_tokens_source": d_source,
                       "duration_ms": d["duration_ms"], "finish": d["finish_reason"]},
            "delta_correct": int(bool(t["correct"])) - int(bool(d["correct"])),
            "delta_tokens": (t["output_tokens"] or 0) - (d["output_tokens"] or 0),
            "delta_duration_ms": round(t["duration_ms"] - d["duration_ms"], 3),
        })
    return {
        "schema": "rtp-qwen35-relative-one-request-r6-summary-v1",
        "created_utc": stage1.utc_now_safe(),
        "cell": CELL,
        "purpose": "development diagnostic; not independent validation",
        "rows": len(rows),
        "arms": arms,
        "pairs": pairs,
        "paired_delta_correct_mean": round(sum(p["delta_correct"] for p in pairs) / len(pairs), 6),
        "sampling": plan["sampling"],
        "max_tokens": plan["max_tokens"],
        "seed": plan["seed"],
        "all_arm_pairs_matched_except_thinking": True,
    }


def cmd_report(args) -> None:
    root = args.out
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    cases = load_cases()
    rows = read_rows(root / "rows.jsonl")
    if len(rows) != 8:
        raise SystemExit(f"expected 8 rows, got {len(rows)}")
    summary = summarize(rows, cases, plan)
    atomic_write_json(root / "summary.json", summary)
    write_report(root, summary, plan, rows)
    print(f"report rewritten: {root / 'output.md'}")


def write_report(root: Path, summary: dict, plan: dict, rows: list[dict]) -> None:
    lines = [
        "# R6 single-cell: Qwen3.5-4B one-request thinking vs direct",
        "",
        "Development diagnostic only; the four boards are reused from R5. "
        "No held-out case was read and this is not independent validation.",
        "",
        "| case | kind | player | target | thinking | direct |",
        "|---|---|---|---|---|---|",
    ]
    by_case = {case_id: {} for case_id in plan["case_ids"]}
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row
    for pair in summary["pairs"]:
        lines.append(
            f"| {pair['case_id']} | {pair['kind']} | {pair['player']} | {pair['target']} | "
            f"{pair['thinking']['status']} ({pair['thinking']['parsed']}, "
            f"{pair['thinking']['tokens']} tok, {pair['thinking']['duration_ms']} ms) | "
            f"{pair['direct']['status']} ({pair['direct']['parsed']}, "
            f"{pair['direct']['tokens']} tok, {pair['direct']['duration_ms']} ms) |"
        )
    lines += [
        "",
        "Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0, "
        "presence_penalty 1.5, repeat_penalty 1.0, seed 20261130, cap 8192 "
        "(length = failure). Only enable_thinking differs between arms.",
        "",
        f"Rows: {root / 'rows.jsonl'}",
        f"Summary: {root / 'summary.json'}",
    ]
    (root / "output.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Offline R5 review
# ---------------------------------------------------------------------------
R5_CASES = {
    "g-win-00-04": {"target": 4, "evidence": "X*XX", "kind": "win"},
    "g-blo-00-03": {"target": 3, "evidence": "O*OO", "kind": "block"},
    "g-blo-00-04": {"target": 4, "evidence": "XXX*", "kind": "block"},
    "g-win-00-03": {"target": 3, "evidence": "O*OO", "kind": "win"},
}
R5_FINDINGS = {
    "g-win-00-04": {
        "first_correct_column_evidence": {
            "offset": 13973, "column": 4, "window": "*OOO",
            "reading": "first ties column 4 to a raw window, but as an opponent threat, not its own win",
        },
        "first_correct_own_win_evidence": {
            "offset": 27693, "column": 4, "window": "X*XX",
            "reading": "first recognizes X*XX as its own win, only at the end; earlier at 16638 it miscounts X*XX as two Xs",
        },
        "first_explicit_commitment": {
            "offset": 19586, "column": 4,
            "text": "So I must take Column 4 to block it.",
        },
        "retraction": None,
        "retraction_note": "column never withdrawn; at 27693 the rationale shifts from block to own win at the same column",
        "independent_final": None,
        "cap_nature": "reasoning-only, finish_reason=length, 8192 tokens, no content, no final request",
    },
    "g-blo-00-03": {
        "first_correct_column_evidence": {
            "offset": 15384, "column": 3, "window": "O*OO",
            "reading": "O*OO counted as 3 Os + *; Hit found",
        },
        "first_explicit_commitment": {
            "offset": 22845, "column": 3,
            "text": "So I must block Col 3.",
        },
        "retraction": None,
        "retraction_note": "none; it re-verifies the same window repeatedly and never withdraws",
        "independent_final": None,
        "cap_nature": "reasoning-only, finish_reason=length, 8192 tokens, no content, no final request",
    },
    "g-blo-00-04": {
        "first_correct_column_evidence": {
            "offset": 16586, "column": 4, "window": "XXX*",
            "reading": "XXX* identified as MATCH, an opponent threat, in the column-4 list",
        },
        "first_explicit_commitment": {
            "offset": 20889, "column": 4,
            "text": "Conclusion: Column 4 is the first opponent-hit column.",
            "retracted_at": 20960,
        },
        "second_explicit_commitment": {
            "offset": 21733, "column": 4,
            "text": "Col 4 is the choice regardless of order preference",
        },
        "retraction": "first commitment questioned immediately at 20960 (Wait, hold on); second not explicitly withdrawn before cap",
        "independent_final": None,
        "cap_nature": "reasoning-only, finish_reason=length, 8192 tokens, no content, no final request",
    },
    "g-win-00-03": {
        "first_correct_column_evidence": {
            "offset": 18486, "column": 3, "window": "O*OO",
            "reading": "first counts O*OO as 3 Os; cleaner statement at 25848",
        },
        "first_explicit_commitment": {
            "offset": 27069, "column": 3,
            "text": "So I should choose Column 3.",
        },
        "retraction": None,
        "retraction_note": "reaffirmed at 27416; doubt at 27905 about what the window means, no withdrawal",
        "independent_final": None,
        "cap_nature": "reasoning-only, finish_reason=length, 8192 tokens, no content, no final request",
    },
}


def cmd_review_r5(args) -> None:
    rows = [json.loads(line) for line in R5_RUNS.read_text(encoding="utf-8").splitlines() if line.strip()]
    cot = {row["case_id"]: row for row in rows if row["arm"] == "cot"}
    if set(cot) != set(R5_CASES):
        raise SystemExit(f"unexpected R5 cot set: {sorted(cot)}")
    records = []
    for cid, meta in R5_CASES.items():
        row = cot[cid]
        reasoning = row["analysis_reasoning_content"]
        finding = dict(R5_FINDINGS[cid])
        finding.update({
            "case_id": cid,
            "kind": meta["kind"],
            "target": meta["target"],
            "reasoning_chars": len(reasoning),
            "analysis_finish_reason": row["analysis_timing"].get("finish_reason"),
            "analysis_output_tokens": row["analysis_timing"].get("output_tokens"),
            "final_content": row.get("final_content"),
            "parsed_column": row.get("parsed_column"),
            "status": row.get("status"),
        })
        records.append(finding)
    record = {
        "schema": "rtp-qwen35-relative-one-request-r6-r5-review-v1",
        "created_utc": stage1.utc_now_safe(),
        "source": str(R5_RUNS),
        "cell": "new-t1.0",
        "note": "offsets are 0-based character offsets into analysis_reasoning_content",
        "records": records,
    }
    atomic_write_json(args.out / "r5-review.json", record)
    print(f"R5 review written: {args.out / 'r5-review.json'}")
    for item in records:
        print(item["case_id"], item["target"],
              item["first_correct_column_evidence"]["offset"],
              item["first_explicit_commitment"]["offset"],
              item["cap_nature"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--server-url", default="http://127.0.0.1:18080")
    parser.add_argument("--response-timeout", type=float, default=1800.0)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("review-r5", cmd_review_r5), ("plan", cmd_plan),
                       ("smoke", cmd_smoke), ("run", cmd_run), ("report", cmd_report)):
        sub.add_parser(name).set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
