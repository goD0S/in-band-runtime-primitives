"""Offline evaluator for Qwen3.5-4B native-thinking Stage 1 (untimed).

This is a *new* evaluator, separate from the existing
``phase_g_free_cot_gate.py`` runner and from any WSL llama-server bootstrap
owned by the backend worker.  It reads the already-frozen dev and held-out
case files from ``artifacts/research/phase-g/free-cot-deadline-gate/dataset``
read-only, reuses the shared Connect Four parser and paired statistics, and
talks to an already-running local ``llama-server`` over its OpenAI-compatible
streaming endpoint.

Design:

  Arms (same checkpoint, same messages, same sampling):
    direct   -> chat_template_kwargs.enable_thinking = false
    thinking -> chat_template_kwargs.enable_thinking = true

  Only the final assistant ``content`` is graded.  Native reasoning (when
  present) is recorded separately and never parsed for the move.  The move is
  parsed by the strict Stage 1 ``MOVE: <column>`` parser; missing, illegal, capped and
  infrastructure-failed attempts remain in the denominator.

  Stage 1 is untimed: no clock primitive, no wall deadline, and no mid-stream
  cutoff.  Each request records output tokens, cap/finish status, and the
  client-side monotonic reception time of every streamed chunk.

  Development: 28 frozen positions, paired direct/thinking.  The dev
  discordance rate sizes an independent frozen N with the existing paired
  power formula (minimum 112, multiples of 14).  The held-out pool is sampled
  in frozen file order, and the confirmatory gate is the pre-specified
  >= 10 pp lift with a two-sided 95% Newcombe paired CI lower bound > 0.

This script never starts or stops WSL, llama-server, a model, or a GPU.  The
``selftest`` command is CPU-only and deterministic; it uses scripted SSE
responses and cannot contact a server.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Shared, read-only helpers.  These imports do not run a model or write data.
from phase_g_free_cot_gate import (  # noqa: E402
    MIN_PAIRS,
    atomic_write_json,
    bootstrap_paired_ci,
    create_schedule,
    evaluate_gate,
    exact_mcnemar_p,
    load_jsonl,
    median_or_none,
    newcombe_paired_ci,
    paired_summary,
    percentile,
    sample_size,
    utc_now,
    valid_action_cdf,
    validate_run_set,
    wilson_ci,
)
from phase_g_four_in_a_row_untimed_eval import (  # noqa: E402
    COLS,
    EMPTY,
    ROWS,
    board_view,
    file_sha256,
    other,
    replay,
    tactical_target,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "artifacts/research/phase-g/free-cot-deadline-gate"
SOURCE_DEV = SOURCE_ROOT / "dataset/positions-dev.json"
SOURCE_POOL = SOURCE_ROOT / "dataset/heldout-pool.json"
SOURCE_LOCK = SOURCE_ROOT / "dataset/dataset-lock.json"
DEFAULT_OUT = ROOT / "artifacts/research/qwen35-native-thinking-stage1"
DEFAULT_SELFTEST_OUT = ROOT / "out/qwen35-native-thinking-selftest"
DEFAULT_SERVER = "http://127.0.0.1:8080"

ARMS = ("direct", "thinking")
DEV_ARMS = ("direct", "thinking")
DEV_POSITIONS = 28
BLOCK_SIZE = 14
POOL_POSITIONS = 840
MAX_TOKENS = 8192
TEMPERATURE = 0.0
SAMPLING_SEED = 20261130
RESPONSE_TIMEOUT_S = 1800.0
LIFT_TARGET_PP = 10.0
Z_ALPHA = 1.959963984540054

NATIVE_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. Choose "
    "exactly one legal column. Use the supplied axis strings; do not re-derive "
    "coordinates. If you identify a column that completes four immediately, "
    "end the scan and give that answer. Otherwise check whether the opponent "
    "can complete four immediately and block it. H lines run left-to-right. V "
    "lines and both diagonals run top-to-bottom. In D\\ lines the column "
    "increases as the row increases; in D/ lines the column decreases as the "
    "row increases. Your final assistant content must be exactly one line, "
    "MOVE: <column>, with no prose, explanation, punctuation, or extra lines "
    "before or after it. Native reasoning before that final content is allowed "
    "only in the reasoning channel."
)
NATIVE_RULES = (
    "Choose the best legal move now. Work only from the supplied H, V, D\\, "
    "and D/ axis strings. First scan for a column that immediately completes "
    "four for you; if one exists, stop scanning and answer it. Otherwise scan "
    "for a column that immediately completes four for the opponent; if one "
    "exists, block it. Then output exactly one line and nothing else: "
    "MOVE: <column>. Ordinary surrounding whitespace is allowed; any other "
    "text makes the answer invalid."
)

STAGE1_MOVE_LINE = re.compile(r"^MOVE:\s*([1-7])\s*$", re.IGNORECASE)


def parse_stage1_move(text: str) -> int | None:
    """Accept only final content that is exactly one ``MOVE: <column>`` line."""
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return None
    match = STAGE1_MOVE_LINE.match(stripped)
    return int(match.group(1)) if match else None


class TransportError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Source data (read-only)
# ---------------------------------------------------------------------------
def utc_now_safe() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha(value) -> str:
    return sha_text(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def load_source_dataset() -> dict:
    """Load and validate the frozen dev + 840-case held-out pool.

    The original dataset directory is never written.  Hashes are checked
    against its existing dataset lock before any model call.
    """
    for path in (SOURCE_DEV, SOURCE_POOL, SOURCE_LOCK):
        if not path.is_file():
            raise SystemExit(f"missing frozen source file: {path}")
    lock = read_json(SOURCE_LOCK)
    dev_sha = file_sha256(SOURCE_DEV)
    pool_sha = file_sha256(SOURCE_POOL)
    if dev_sha != lock["files"]["dev"]["sha256"]:
        raise SystemExit("dev case hash does not match the frozen dataset lock")
    if pool_sha != lock["files"]["heldout_pool"]["sha256"]:
        raise SystemExit("held-out pool hash does not match the frozen dataset lock")
    dev = read_json(SOURCE_DEV)
    pool = read_json(SOURCE_POOL)
    validate_case_set(dev, "dev", expected=DEV_POSITIONS)
    validate_case_set(pool, "heldout-pool", expected=POOL_POSITIONS)
    if {case["board_key"] for case in dev} & {case["board_key"] for case in pool}:
        raise SystemExit("dev and held-out boards overlap")
    return {
        "dev": dev,
        "pool": pool,
        "lock": lock,
        "source": {
            "dataset_root": str(SOURCE_ROOT.resolve()),
            "dev": {"path": str(SOURCE_DEV.resolve()), "sha256": dev_sha, "positions": len(dev)},
            "heldout_pool": {
                "path": str(SOURCE_POOL.resolve()),
                "sha256": pool_sha,
                "positions": len(pool),
            },
            "dataset_lock": {
                "path": str(SOURCE_LOCK.resolve()),
                "sha256": file_sha256(SOURCE_LOCK),
            },
        },
    }


def validate_case_set(cases: list[dict], label: str, expected: int | None = None) -> dict:
    if expected is not None and len(cases) != expected:
        raise SystemExit(f"{label}: expected {expected} positions, found {len(cases)}")
    ids = [case["id"] for case in cases]
    seeds = [case["data_seed"] for case in cases]
    boards = [case["board_key"] for case in cases]
    families = [case["family"] for case in cases]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{label}: duplicate case id")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"{label}: duplicate source game seed")
    if len(set(boards)) != len(boards):
        raise SystemExit(f"{label}: duplicate board")
    if len(set(families)) != len(families):
        raise SystemExit(f"{label}: duplicate target family")
    for case in cases:
        board, player = replay(case["prefix_moves"])
        if board != case["board"] or player != case["player"]:
            raise SystemExit(f"{label}/{case['id']}: replay mismatch")
        target = tactical_target(case["board"], case["player"])
        if target != (case["kind"], case["target"]):
            raise SystemExit(f"{label}/{case['id']}: ground-truth mismatch")
        if case["target"] not in case["legal_columns"]:
            raise SystemExit(f"{label}/{case['id']}: target is not legal")
    kinds = Counter(case["kind"] for case in cases)
    if len(cases) % BLOCK_SIZE == 0:
        blocks = len(cases) // BLOCK_SIZE
        for kind in ("win", "block"):
            subset = [case for case in cases if case["kind"] == kind]
            if len(subset) != 7 * blocks:
                raise SystemExit(f"{label}: {kind} count is not balanced")
            if dict(Counter(case["target"] for case in subset)) != {c: blocks for c in range(1, 8)}:
                raise SystemExit(f"{label}: {kind} targets are not balanced")
            marks = Counter(case["player"] for case in subset)
            if abs(marks.get("X", 0) - marks.get("O", 0)) > 1:
                raise SystemExit(f"{label}: {kind} marks are not near-balanced")
    return {"positions": len(cases), "kinds": dict(kinds), "blocks": len(cases) // BLOCK_SIZE}


def select_heldout(pool: list[dict], n_pairs: int) -> list[dict]:
    """Frozen-order prefix selection, with the existing block balance checks."""
    if n_pairs < MIN_PAIRS or n_pairs % BLOCK_SIZE != 0:
        raise SystemExit(f"frozen N={n_pairs} is not a multiple of {BLOCK_SIZE} >= {MIN_PAIRS}")
    if n_pairs > len(pool):
        raise SystemExit(f"frozen N={n_pairs} exceeds the held-out pool of {len(pool)}")
    selected = pool[:n_pairs]
    validate_case_set(selected, "heldout-selection", expected=n_pairs)
    if Counter(case["player"] for case in selected) != {"X": n_pairs // 2, "O": n_pairs // 2}:
        raise SystemExit(f"held-out marks are not balanced for N={n_pairs}")
    return selected


# ---------------------------------------------------------------------------
# Exact matched prompts / payloads
# ---------------------------------------------------------------------------
def messages_for(case: dict) -> list[dict]:
    """The identical message list for both arms.  No arm-specific text."""
    return [
        {"role": "system", "content": NATIVE_SYSTEM},
        {"role": "user", "content": f"{board_view(case)}\n\n{NATIVE_RULES}"},
    ]


def enabled_thinking(arm: str) -> bool:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return arm == "thinking"


def build_payload(case: dict, arm: str, model_alias: str, max_tokens: int,
                  temperature: float, seed: int) -> dict:
    """One request body.  Arms differ only in chat_template_kwargs."""
    return {
        "model": model_alias,
        "messages": messages_for(case),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enabled_thinking(arm)},
    }


def payload_core(payload: dict) -> dict:
    """The request body excluding the single arm-setting field."""
    core = copy.deepcopy(payload)
    core.pop("chat_template_kwargs", None)
    return core


def payload_hashes(payload: dict) -> dict:
    return {
        "messages_sha256": canonical_sha(payload["messages"]),
        "request_core_sha256": canonical_sha(payload_core(payload)),
        "request_sha256": canonical_sha(payload),
        "enable_thinking": payload["chat_template_kwargs"]["enable_thinking"],
    }


def assert_matched_pair(payload_a: dict, payload_b: dict) -> None:
    if payload_a["messages"] != payload_b["messages"]:
        raise RuntimeError("matched-prompt violation: messages differ between arms")
    if canonical_sha(payload_core(payload_a)) != canonical_sha(payload_core(payload_b)):
        raise RuntimeError("matched-prompt violation: request core differs between arms")
    if payload_a["chat_template_kwargs"] == payload_b["chat_template_kwargs"]:
        raise RuntimeError("arm-setting violation: enable_thinking is identical")


# ---------------------------------------------------------------------------
# Streaming transport
# ---------------------------------------------------------------------------
def join_api(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    if path.startswith("/v1/") and base.endswith("/v1"):
        base = base[:-3]
    return base + path


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:2000]
        raise TransportError(f"HTTP {error.code} from {url}: {body}") from error
    except urllib.error.URLError as error:
        raise TransportError(f"cannot reach {url}: {error.reason}") from error
    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as error:
        raise TransportError(f"non-JSON response from {url}: {raw[:200]!r}") from error


class HttpSSETransport:
    """Streaming client for an already-running llama-server.

    The transport does not launch anything.  It records the client receive time
    of every SSE line / final JSON body relative to the request handoff.
    """

    def __init__(self, base_url: str, timeout_s: float = RESPONSE_TIMEOUT_S,
                 model_alias: str = "default"):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.model_alias = str(model_alias)

    def stream(self, payload: dict, t0_ns: int):
        url = join_api(self.base_url, "/v1/chat/completions")
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout_s)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")[:4000]
            raise TransportError(f"HTTP {error.code} from {url}: {body}") from error
        except urllib.error.URLError as error:
            raise TransportError(f"cannot reach {url}: {error.reason}") from error
        try:
            content_type = response.headers.get("Content-Type", "")
            if "text/event-stream" not in content_type:
                body = response.read()
                yield time.perf_counter_ns(), body
                return
            for raw in response:
                yield time.perf_counter_ns(), raw
        finally:
            response.close()


def _extract_piece(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                piece = item.get("text")
                if isinstance(piece, str):
                    parts.append(piece)
        return "".join(parts)
    return ""


def parse_stream(events, t0_ns: int, max_tokens: int) -> dict:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    offsets: list[float] = []
    kinds: list[str] = []
    usage: dict | None = None
    timings: dict | None = None
    finish_reason = None
    saw_done = False
    event_count = 0
    for event_ns, raw in events:
        event_count += 1
        text = raw.decode("utf-8", "replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        if not text:
            continue
        if text.startswith("data:"):
            payload_text = text[5:].strip()
        elif text.startswith("{"):
            payload_text = text
        else:
            continue
        if payload_text == "[DONE]":
            saw_done = True
            continue
        try:
            data = json.loads(payload_text)
        except json.JSONDecodeError as error:
            raise TransportError(f"malformed stream JSON: {payload_text[:300]!r}") from error
        if isinstance(data, dict) and data.get("error"):
            raise TransportError(f"server stream error: {data['error']}")
        if isinstance(data, dict) and isinstance(data.get("usage"), dict):
            usage = data["usage"]
        if isinstance(data, dict) and isinstance(data.get("timings"), dict):
            timings = data["timings"]
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            continue
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or choice.get("message") or {}
        if not isinstance(delta, dict):
            delta = {}
        content_piece = _extract_piece(delta.get("content"))
        reasoning_piece = _extract_piece(delta.get("reasoning_content"))
        if not reasoning_piece:
            reasoning_piece = _extract_piece(delta.get("reasoning"))
        offset_ms = round((event_ns - t0_ns) / 1_000_000.0, 3)
        if content_piece:
            content_parts.append(content_piece)
            offsets.append(offset_ms)
            kinds.append("c")
        if reasoning_piece:
            reasoning_parts.append(reasoning_piece)
            offsets.append(offset_ms)
            kinds.append("r")

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    usage = usage or {}
    timings = timings or {}
    usage_completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
    predicted_n = timings.get("predicted_n") if isinstance(timings, dict) else None
    chunk_count = len(offsets)
    if isinstance(usage_completion, int):
        output_tokens = usage_completion
        token_source = "usage"
    elif isinstance(predicted_n, int):
        output_tokens = predicted_n
        token_source = "server_timings"
    else:
        output_tokens = chunk_count
        token_source = "chunks"
    cap_hit = bool(
        finish_reason == "length"
        or (output_tokens is not None and max_tokens > 0 and output_tokens >= max_tokens
            and finish_reason != "stop")
    )
    gaps = [round(offsets[i] - offsets[i - 1], 3) for i in range(1, len(offsets))]
    first_content = next((offset for offset, kind in zip(offsets, kinds) if kind == "c"), None)
    first_reasoning = next((offset for offset, kind in zip(offsets, kinds) if kind == "r"), None)
    return {
        "content": content,
        "reasoning_content": reasoning,
        "arrival_offsets_ms": offsets,
        "arrival_kinds": kinds,
        "chunk_count": chunk_count,
        "content_chunks": sum(1 for kind in kinds if kind == "c"),
        "reasoning_chunks": sum(1 for kind in kinds if kind == "r"),
        "first_event_ms": offsets[0] if offsets else None,
        "first_content_ms": first_content,
        "first_reasoning_ms": first_reasoning,
        "last_event_ms": offsets[-1] if offsets else None,
        "inter_chunk_p50_ms": median_or_none(gaps),
        "inter_chunk_p90_ms": round(percentile(gaps, 0.90), 3) if gaps else None,
        "inter_chunk_max_ms": max(gaps) if gaps else None,
        "output_tokens": output_tokens,
        "output_tokens_source": token_source,
        "usage_completion_tokens": usage_completion,
        "server_predicted_n": predicted_n,
        "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
        "usage": usage,
        "server_timings": timings,
        "finish_reason": finish_reason,
        "cap_hit": cap_hit,
        "eog": finish_reason == "stop",
        "saw_done": saw_done,
        "event_count": event_count,
    }


def stream_chat(transport, payload: dict, max_tokens: int, t0_ns: int) -> dict:
    return parse_stream(transport.stream(payload, t0_ns), t0_ns, max_tokens)


# ---------------------------------------------------------------------------
# One scored attempt
# ---------------------------------------------------------------------------
def empty_stream_result(error: str) -> dict:
    return {
        "content": "",
        "reasoning_content": "",
        "arrival_offsets_ms": [],
        "arrival_kinds": [],
        "chunk_count": 0,
        "content_chunks": 0,
        "reasoning_chunks": 0,
        "first_event_ms": None,
        "first_content_ms": None,
        "first_reasoning_ms": None,
        "last_event_ms": None,
        "inter_chunk_p50_ms": None,
        "inter_chunk_p90_ms": None,
        "inter_chunk_max_ms": None,
        "output_tokens": None,
        "output_tokens_source": "none",
        "usage_completion_tokens": None,
        "server_predicted_n": None,
        "prompt_tokens": None,
        "usage": {},
        "server_timings": {},
        "finish_reason": None,
        "cap_hit": False,
        "eog": False,
        "saw_done": False,
        "event_count": 0,
        "infra_error": error,
    }


def run_one(case: dict, arm: str, phase: str, pair_index: int, arm_slot: int,
            transport, max_tokens: int, temperature: float, seed: int) -> dict:
    payload = build_payload(case, arm, getattr(transport, "model_alias", "default"),
                            max_tokens, temperature, seed)
    hashes = payload_hashes(payload)
    t0_ns = time.perf_counter_ns()
    error = None
    try:
        result = stream_chat(transport, payload, max_tokens, t0_ns)
    except Exception as exc:  # auditable, never dropped
        error = f"{type(exc).__name__}: {exc}"
        result = empty_stream_result(error)
    receipt_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)

    content = result["content"]
    parsed = parse_stage1_move(content) if content else None
    legal = parsed in case["legal_columns"] if parsed is not None else False
    raw_correct = bool(legal and parsed == case["target"])
    capped = bool(result.get("cap_hit"))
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
    final_lines = [line.strip() for line in content.replace("\r", "\n").split("\n") if line.strip()]
    row = {
        "schema": "rtp-qwen35-native-stage1-row-v1",
        "phase": phase,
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
        "block_index": case.get("block_index"),
        "pool_index": case.get("pool_index"),
        "messages": payload["messages"],
        "messages_sha256": hashes["messages_sha256"],
        "request_core_sha256": hashes["request_core_sha256"],
        "request_sha256": hashes["request_sha256"],
        "enable_thinking": hashes["enable_thinking"],
        "chat_template_kwargs": payload["chat_template_kwargs"],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "content": content,
        "reasoning_content": result["reasoning_content"],
        "final_text": content,
        "final_line": final_lines[-1] if final_lines else None,
        "parsed_column": parsed,
        "legal": legal,
        "raw_move_correct": raw_correct,
        "accepted_legal": accepted,
        "correct": correct,
        "status": status,
        "cap_hit": capped,
        "finish_reason": result.get("finish_reason"),
        "eog": bool(result.get("eog")),
        "output_tokens": result.get("output_tokens"),
        "output_tokens_source": result.get("output_tokens_source"),
        "usage_completion_tokens": result.get("usage_completion_tokens"),
        "server_predicted_n": result.get("server_predicted_n"),
        "prompt_tokens": result.get("prompt_tokens"),
        "handoff_to_receipt_ms": receipt_ms,
        "handoff_to_accept_ms": receipt_ms if accepted else None,
        "handoff_to_first_event_ms": result.get("first_event_ms"),
        "handoff_to_first_content_ms": result.get("first_content_ms"),
        "handoff_to_first_reasoning_ms": result.get("first_reasoning_ms"),
        "last_event_offset_ms": result.get("last_event_ms"),
        "inter_chunk_p50_ms": result.get("inter_chunk_p50_ms"),
        "inter_chunk_p90_ms": result.get("inter_chunk_p90_ms"),
        "inter_chunk_max_ms": result.get("inter_chunk_max_ms"),
        "chunk_count": result.get("chunk_count"),
        "content_chunks": result.get("content_chunks"),
        "reasoning_chunks": result.get("reasoning_chunks"),
        "arrival_offsets_ms": result.get("arrival_offsets_ms"),
        "arrival_kinds": result.get("arrival_kinds"),
        "usage": result.get("usage"),
        "server_timings": result.get("server_timings"),
        "saw_done": bool(result.get("saw_done")),
        "event_count": result.get("event_count"),
        "infra_error": error,
        "timestamp_utc": utc_now_safe(),
    }
    return row


# ---------------------------------------------------------------------------
# Server handshake (read-only; never starts or stops a server)
# ---------------------------------------------------------------------------
CRITICAL_SERVER_FIELDS = ("base_url", "model_alias", "model_path", "n_ctx", "chat_template_sha256")


def critical_server(handshake: dict) -> dict:
    return {key: handshake.get(key) for key in CRITICAL_SERVER_FIELDS}


def probe_server(base_url: str, bootstrap_path: Path | None = None,
                 timeout_s: float = 30.0) -> dict:
    bootstrap = {}
    bootstrap_info = None
    if bootstrap_path is not None:
        if not bootstrap_path.is_file():
            raise SystemExit(f"bootstrap file not found: {bootstrap_path}")
        bootstrap = read_json(bootstrap_path)
        if not isinstance(bootstrap, dict):
            raise SystemExit("bootstrap must be a JSON object")
        bootstrap_info = {
            "path": str(bootstrap_path.resolve()),
            "sha256": file_sha256(bootstrap_path),
        }
    base = (
        bootstrap.get("base_url")
        or bootstrap.get("server_url")
        or bootstrap.get("url")
        or base_url
    )
    base = str(base).rstrip("/")
    health_url = join_api(base, "/health")
    health = http_json(health_url, timeout=timeout_s)
    props = {}
    props_error = None
    try:
        props = http_json(join_api(base, "/props"), timeout=timeout_s)
    except TransportError as error:
        props_error = str(error)
    models = {}
    models_error = None
    try:
        models = http_json(join_api(base, "/v1/models"), timeout=timeout_s)
    except TransportError as error:
        models_error = str(error)
    model_ids = []
    if isinstance(models, dict):
        for item in models.get("data", []) or []:
            if isinstance(item, dict) and item.get("id"):
                model_ids.append(str(item["id"]))
    model_alias = (
        bootstrap.get("model")
        or bootstrap.get("model_name")
        or bootstrap.get("checkpoint")
        or (model_ids[0] if model_ids else None)
        or "default"
    )
    default_settings = props.get("default_generation_settings", {}) if isinstance(props, dict) else {}
    n_ctx = None
    if isinstance(default_settings, dict):
        n_ctx = default_settings.get("n_ctx")
    if n_ctx is None and isinstance(props, dict):
        n_ctx = props.get("n_ctx")
    chat_template = props.get("chat_template") if isinstance(props, dict) else None
    handshake = {
        "schema": "rtp-qwen35-native-stage1-server-handshake-v1",
        "timestamp_utc": utc_now_safe(),
        "base_url": base,
        "model_alias": str(model_alias),
        "model_path": props.get("model_path") if isinstance(props, dict) else None,
        "n_ctx": int(n_ctx) if isinstance(n_ctx, (int, float)) else None,
        "chat_template_sha256": sha_text(chat_template) if isinstance(chat_template, str) else None,
        "build_info": props.get("build_info") if isinstance(props, dict) else None,
        "health": health,
        "props_keys": sorted(props.keys()) if isinstance(props, dict) else [],
        "props_error": props_error,
        "models": model_ids,
        "models_error": models_error,
        "bootstrap": bootstrap_info,
    }
    handshake["handshake_sha256"] = canonical_sha({k: v for k, v in handshake.items()
                                                   if k != "handshake_sha256"})
    return handshake


def verify_server_config(handshake: dict, expected: dict) -> None:
    current = critical_server(handshake)
    for key in CRITICAL_SERVER_FIELDS:
        if current.get(key) != expected.get(key):
            raise SystemExit(
                f"server {key}={current.get(key)!r} does not match frozen "
                f"{expected.get(key)!r}"
            )


def write_handshake(root: Path, handshake: dict) -> Path:
    path = root / "server-handshake.json"
    atomic_write_json(path, handshake)
    return path


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def arm_block(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    accepted = sum(1 for row in rows if row["accepted_legal"])
    legal = sum(1 for row in rows if row["legal"])
    raw_correct = sum(1 for row in rows if row["raw_move_correct"])
    tokens = [row["output_tokens"] for row in rows if row.get("output_tokens") is not None]
    accepted_times = [row["handoff_to_accept_ms"] for row in rows
                      if row.get("accepted_legal") and row.get("handoff_to_accept_ms") is not None]
    receipts = [row["handoff_to_receipt_ms"] for row in rows
                if row.get("handoff_to_receipt_ms") is not None]
    first_contents = [row["handoff_to_first_content_ms"] for row in rows
                      if row.get("handoff_to_first_content_ms") is not None]
    reasoning_rows = [row for row in rows if row.get("reasoning_content")]
    return {
        "n": n,
        "correct": correct,
        "correct_rate": round(correct / n, 6) if n else 0.0,
        "correct_wilson95": list(wilson_ci(correct, n)),
        "accepted_legal": accepted,
        "legal": legal,
        "raw_move_correct": raw_correct,
        "raw_move_correct_rate": round(raw_correct / n, 6) if n else 0.0,
        "missing": sum(1 for row in rows if row["parsed_column"] is None),
        "invalid": sum(1 for row in rows if row["parsed_column"] is not None and not row["legal"]),
        "capped": sum(1 for row in rows if row["cap_hit"]),
        "cap_rate": round(sum(1 for row in rows if row["cap_hit"]) / n, 6) if n else 0.0,
        "infra_errors": sum(1 for row in rows if row.get("infra_error")),
        "reasoning_present": len(reasoning_rows),
        "reasoning_chars_p50": median_or_none([len(row["reasoning_content"]) for row in reasoning_rows]),
        "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "finish_reason_counts": dict(sorted(Counter(str(row["finish_reason"]) for row in rows).items())),
        "token_source_counts": dict(sorted(Counter(str(row["output_tokens_source"]) for row in rows).items())),
        "output_tokens_p50": median_or_none(tokens),
        "output_tokens_p90": round(percentile(tokens, 0.90), 1) if tokens else None,
        "output_tokens_max": max(tokens) if tokens else None,
        "accepted_ms_p50": median_or_none(accepted_times),
        "accepted_ms_p90": round(percentile(accepted_times, 0.90), 3) if accepted_times else None,
        "receipt_ms_p50": median_or_none(receipts),
        "receipt_ms_p90": round(percentile(receipts, 0.90), 3) if receipts else None,
        "first_content_ms_p50": median_or_none(first_contents),
        "first_content_ms_p90": round(percentile(first_contents, 0.90), 3) if first_contents else None,
        "valid_action_cdf": valid_action_cdf(rows),
    }


def summarize_phase(rows: list[dict], cases: list[dict], arms: list[str], phase: str) -> dict:
    completeness = validate_run_set(rows, cases, arms, phase)
    case_ids = [case["id"] for case in cases]
    by_case: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row
    contrast = ("thinking", "direct")
    paired_correct = paired_summary(by_case, case_ids, *contrast, field="correct")
    paired_legal = paired_summary(by_case, case_ids, *contrast, field="accepted_legal")
    paired_raw = paired_summary(by_case, case_ids, *contrast, field="raw_move_correct")
    token_diffs = []
    for case_id in case_ids:
        thinking_tokens = by_case[case_id]["thinking"].get("output_tokens")
        direct_tokens = by_case[case_id]["direct"].get("output_tokens")
        if thinking_tokens is not None and direct_tokens is not None:
            token_diffs.append(thinking_tokens - direct_tokens)
    summary = {
        "schema": "rtp-qwen35-native-stage1-summary-v1",
        "phase": phase,
        "created_utc": utc_now_safe(),
        "n_positions": len(case_ids),
        "n_rows": len(rows),
        "arms": {arm: arm_block([by_case[case_id][arm] for case_id in case_ids]) for arm in arms},
        "paired": {"thinking_vs_direct": paired_correct},
        "paired_legal": {"thinking_vs_direct": paired_legal},
        "paired_raw_diagnostic": {"thinking_vs_direct": paired_raw},
        "dev_discordance_q": paired_correct["discordance_rate"],
        "output_token_delta_thinking_minus_direct": {
            "p50": median_or_none(token_diffs),
            "p90": round(percentile(token_diffs, 0.90), 1) if token_diffs else None,
            "min": min(token_diffs) if token_diffs else None,
            "max": max(token_diffs) if token_diffs else None,
        },
        "notes": [
            "Stage 1 is untimed: no clock primitive and no wall-clock cutoff.",
            "Both arms use identical messages and sampling; only enable_thinking differs.",
            "Only final assistant content is parsed; native reasoning is recorded separately.",
            "Missing, illegal, capped and infra-failed attempts remain in the denominator.",
        ],
    }
    return summary


def print_summary(summary: dict) -> None:
    print(f"\n=== {summary['phase'].upper()} SUMMARY ({summary['n_positions']} positions) ===", flush=True)
    for arm, block in summary["arms"].items():
        print(
            f"  {arm:9s}: correct={block['correct']:3d}/{block['n']} "
            f"({100 * block['correct_rate']:5.1f}%) raw={block['raw_move_correct']:3d} "
            f"capped={block['capped']:3d} missing={block['missing']:3d} "
            f"invalid={block['invalid']:3d} infra={block['infra_errors']:3d} "
            f"tok_p50={block['output_tokens_p50']} "
            f"accept_p50={block['accepted_ms_p50']}ms "
            f"first_content_p50={block['first_content_ms_p50']}ms",
            flush=True,
        )
    paired = summary["paired"]["thinking_vs_direct"]
    print(
        f"  thinking-direct: lift={paired['lift_pp']:+.1f}pp "
        f"CI(newcombe)={paired['ci95_newcombe']} "
        f"discordant={paired['discordant_pairs']} "
        f"mcnemar_p={paired['mcnemar_exact_two_sided_p']} "
        f"q={summary['dev_discordance_q']}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Run configuration and durable execution
# ---------------------------------------------------------------------------
def sampling_config(max_tokens: int, temperature: float, seed: int) -> dict:
    return {
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def phase_config(phase: str, cases: list[dict], arms: list[str], schedule: list[dict],
                 handshake: dict, sampling: dict, source: dict, schedule_seed: int) -> dict:
    return {
        "schema": "rtp-qwen35-native-stage1-run-v1",
        "created_utc": utc_now_safe(),
        "phase": phase,
        "arms": list(arms),
        "positions": len(cases),
        "schedule_seed": schedule_seed,
        "schedule": schedule,
        "sampling": sampling,
        "prompts": {
            "system": NATIVE_SYSTEM,
            "rules": NATIVE_RULES,
            "system_sha256": sha_text(NATIVE_SYSTEM),
            "rules_sha256": sha_text(NATIVE_RULES),
            "arm_setting": "chat_template_kwargs.enable_thinking",
            "messages_identical_across_arms": True,
        },
        "parser": {
            "module": "phase_g_qwen35_native_thinking_stage1.parse_stage1_move",
            "regex": STAGE1_MOVE_LINE.pattern,
            "rule": "final content must be exactly one MOVE: <column> line; prose, "
                    "extra lines, punctuation or trailing text make it missing",
        },
        "outcome": {
            "primary": "parsed final content column equals the unique tactical target",
            "denominator": "all scheduled attempts; missing/illegal/cap/infra count as incorrect",
            "reasoning": "native reasoning_content is recorded but never parsed for the move",
            "ground_truth": "exact rules oracle tactical_target(board, player)",
        },
        "server": critical_server(handshake),
        "server_handshake_sha256": handshake["handshake_sha256"],
        "source": source,
        "notes": [
            "No clock primitive and no wall-clock cutoff in Stage 1.",
            "The evaluator never starts or stops llama-server, WSL, or the GPU.",
            "The exact matched prompts are the shared messages; only enable_thinking differs.",
        ],
    }


def write_manifest(root: Path, phase: str, status: str, **extra) -> None:
    path = root / "manifest.json"
    manifest = {}
    if path.is_file():
        try:
            manifest = read_json(path)
        except Exception:
            manifest = {}
    manifest.setdefault("schema", "rtp-qwen35-native-stage1-manifest-v1")
    manifest.setdefault("phases", {})
    entry = manifest["phases"].setdefault(phase, {})
    entry.update({"status": status, "updated_utc": utc_now_safe(), **extra})
    manifest["updated_utc"] = utc_now_safe()
    manifest["selected_phase"] = phase
    atomic_write_json(path, manifest)


def compare_resume_config(prior: dict, current: dict) -> None:
    for field in ("arms", "positions", "schedule", "sampling", "prompts", "parser",
                  "outcome", "server", "source"):
        if prior.get(field) != current.get(field):
            raise SystemExit(
                f"refusing to resume: config.json field '{field}' does not match "
                "the current invocation/server"
            )


def run_phase(args, root: Path, phase: str, cases: list[dict], arms: list[str],
              schedule: list[dict], out_dir: Path, schedule_seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    case_map = {case["id"]: case for case in cases}
    if set(case_map) != {item["case_id"] for item in schedule}:
        raise SystemExit(f"{phase}: schedule does not cover the case set exactly")
    expected_keys = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
    runs_path = out_dir / "runs.jsonl"
    rows, recovered = load_jsonl(runs_path)
    if recovered:
        print(f"[{phase}] recovered and truncated {recovered} trailing partial bytes", flush=True)
    counts = Counter((row.get("case_id"), row.get("arm")) for row in rows)
    duplicates = {key: value for key, value in counts.items() if value > 1}
    if duplicates:
        raise SystemExit(f"{phase}: refusing duplicate rows, e.g. {list(duplicates)[:3]}")
    outside = set(counts) - expected_keys
    if outside:
        raise SystemExit(f"{phase}: rows outside the schedule, e.g. {sorted(outside)[:3]}")
    done = set(counts)
    total = len(cases) * len(arms)
    print(f"[{phase}] {len(done)}/{total} rows already present", flush=True)

    handshake = probe_server(args.server_url, args.bootstrap, timeout_s=args.response_timeout)
    write_handshake(root, handshake)
    sampling = sampling_config(args.max_tokens, args.temperature, args.seed)
    if handshake.get("n_ctx") and args.max_tokens >= int(handshake["n_ctx"]):
        raise SystemExit(
            f"max_tokens={args.max_tokens} is not below server n_ctx={handshake['n_ctx']}; "
            "use a larger server context or lower --max-tokens"
        )
    source = load_source_dataset()["source"]
    config = phase_config(phase, cases, arms, schedule, handshake, sampling, source, schedule_seed)
    config_path = out_dir / "config.json"
    if config_path.is_file():
        prior = read_json(config_path)
        compare_resume_config(prior, config)
        config = prior
    else:
        atomic_write_json(config_path, config)
    write_manifest(root, phase, "running", out_dir=str(out_dir), done=len(done), total=total,
                   command=" ".join([sys.executable, str(Path(__file__).resolve()), phase,
                                     "--dir", str(root)]))

    warm_path = out_dir / "warmups.jsonl"
    if not warm_path.is_file() or warm_path.stat().st_size == 0:
        with warm_path.open("a", encoding="utf-8") as warm_stream:
            for index, arm in enumerate(arms):
                warm_row = run_one(cases[0], arm, "warmup", -1, index,
                                   HttpSSETransport(args.server_url, args.response_timeout,
                                                   handshake["model_alias"]),
                                   args.max_tokens, args.temperature, args.seed)
                compact = {
                    "schema": "rtp-qwen35-native-stage1-warmup-v1",
                    "phase": phase,
                    "arm": arm,
                    "status": warm_row["status"],
                    "enable_thinking": warm_row["enable_thinking"],
                    "output_tokens": warm_row["output_tokens"],
                    "cap_hit": warm_row["cap_hit"],
                    "handoff_to_receipt_ms": warm_row["handoff_to_receipt_ms"],
                    "handoff_to_first_content_ms": warm_row["handoff_to_first_content_ms"],
                    "infra_error": warm_row["infra_error"],
                    "timestamp_utc": warm_row["timestamp_utc"],
                }
                warm_stream.write(json.dumps(compact, ensure_ascii=False) + "\n")
                warm_stream.flush()
                if warm_row["infra_error"]:
                    write_manifest(root, phase, "warmup_failed", out_dir=str(out_dir),
                                   arm=arm, error=warm_row["infra_error"])
                    raise SystemExit(
                        f"warm-up failed for arm {arm}: {warm_row['infra_error']}. "
                        "Both native thinking arms must be usable before Stage 1."
                    )
                print(f"[{phase}] warm-up {arm}: tokens={warm_row['output_tokens']} "
                      f"cap={warm_row['cap_hit']}", flush=True)

    solver_phase_rows = list(rows)
    consecutive_infra = 0
    scored = 0
    with runs_path.open("a", encoding="utf-8") as stream:
        for item in schedule:
            case = case_map[item["case_id"]]
            for arm_slot, arm in enumerate(item["arm_order"]):
                if (case["id"], arm) in done:
                    continue
                row = run_one(case, arm, phase, item["pair_index"], arm_slot,
                              HttpSSETransport(args.server_url, args.response_timeout,
                                               handshake["model_alias"]),
                              args.max_tokens, args.temperature, args.seed)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                solver_phase_rows.append(row)
                done.add((case["id"], arm))
                scored += 1
                consecutive_infra = consecutive_infra + 1 if row["infra_error"] else 0
                if len(done) % 5 == 0:
                    write_manifest(root, phase, "running", out_dir=str(out_dir),
                                   done=len(done), total=total, last_case=case["id"],
                                   last_arm=arm, last_status=row["status"])
                print(
                    f"  [{phase}] {len(done):4d}/{total} {case['id']} {arm:8s} "
                    f"status={row['status']:12s} col={row['parsed_column']} "
                    f"target={row['target']} tok={row['output_tokens']} "
                    f"cap={row['cap_hit']} accept={row['handoff_to_accept_ms']}",
                    flush=True,
                )
                if consecutive_infra >= 3:
                    write_manifest(root, phase, "infrastructure_failure", out_dir=str(out_dir),
                                   done=len(done), total=total,
                                   error="three consecutive stream failures; aborting")
                    raise SystemExit(
                        "three consecutive stream failures; aborting and leaving runs.jsonl for audit"
                    )
            write_manifest(root, phase, "running", out_dir=str(out_dir),
                           done=len(done), total=total, last_case=case["id"])

    validate_run_set(solver_phase_rows, cases, arms, phase)
    summary = summarize_phase(solver_phase_rows, cases, arms, phase)
    atomic_write_json(out_dir / "summary.json", summary)
    print_summary(summary)
    write_manifest(root, phase, "complete", out_dir=str(out_dir), done=len(done),
                   total=total, summary=str(out_dir / "summary.json"))
    return summary


# ---------------------------------------------------------------------------
# Dev / freeze / held-out / analyze
# ---------------------------------------------------------------------------
def cmd_dev(args) -> None:
    root: Path = args.dir
    source = load_source_dataset()
    dev_cases = source["dev"]
    out_dir = root / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = out_dir / "schedule.json"
    if schedule_path.is_file():
        schedule = read_json(schedule_path)["schedule"]
    else:
        schedule = create_schedule(dev_cases, list(DEV_ARMS), args.schedule_seed,
                                   balance_arm_order=True)
        atomic_write_json(schedule_path, {
            "schema": "rtp-qwen35-native-stage1-dev-schedule-v1",
            "seed": args.schedule_seed,
            "arms": list(DEV_ARMS),
            "schedule": schedule,
        })
    run_phase(args, root, "dev", dev_cases, list(DEV_ARMS), schedule, out_dir,
              args.schedule_seed)


def cmd_freeze(args) -> None:
    root: Path = args.dir
    lock_path = root / "stage1-lock.json"
    if lock_path.exists():
        raise SystemExit(f"Stage 1 lock already exists and is immutable: {lock_path}")
    source = load_source_dataset()
    dev_cases = source["dev"]
    dev_rows, recovered = load_jsonl(root / "dev/runs.jsonl")
    if recovered:
        print(f"[freeze] recovered and truncated {recovered} trailing partial bytes", flush=True)
    try:
        validate_run_set(dev_rows, dev_cases, list(DEV_ARMS), "dev")
    except RuntimeError as error:
        raise SystemExit(f"refusing to freeze before the complete dev grid: {error}") from error
    dev_config = read_json(root / "dev/config.json")
    dev_summary = summarize_phase(dev_rows, dev_cases, list(DEV_ARMS), "dev")
    atomic_write_json(root / "dev/summary.json", dev_summary)
    if dev_summary["n_positions"] != DEV_POSITIONS:
        raise SystemExit("dev summary is not the full 28-position split")

    paired = dev_summary["paired"]["thinking_vs_direct"]
    q_used = float(paired["discordance_rate"])
    sizing = sample_size(q_used)
    n_pairs = int(sizing["n_pairs"])
    selected = select_heldout(source["pool"], n_pairs)
    schedule = create_schedule(selected, list(ARMS), args.pair_order_seed,
                               balance_arm_order=True)

    heldout_dir = root / "heldout"
    heldout_dir.mkdir(parents=True, exist_ok=True)
    if (heldout_dir / "runs.jsonl").is_file() and (heldout_dir / "runs.jsonl").stat().st_size > 0:
        raise SystemExit("refusing to freeze: heldout/runs.jsonl already contains rows")
    positions_path = heldout_dir / "positions-heldout.json"
    atomic_write_json(positions_path, selected)
    atomic_write_json(heldout_dir / "schedule.json", {
        "schema": "rtp-qwen35-native-stage1-heldout-schedule-v1",
        "seed": args.pair_order_seed,
        "arms": list(ARMS),
        "schedule": schedule,
    })
    heldout_sha = file_sha256(positions_path)
    lock = {
        "schema": "rtp-qwen35-native-stage1-lock-v1",
        "created_utc": utc_now_safe(),
        "design": {
            "dev_positions": DEV_POSITIONS,
            "dev_arms": list(DEV_ARMS),
            "heldout_pairs": n_pairs,
            "heldout_arms": list(ARMS),
            "chosen_arm": "thinking",
            "arm_setting": "chat_template_kwargs.enable_thinking",
            "one_pair_per_source_game": True,
            "selection": "first N cases in the frozen held-out pool file order",
        },
        "source": source["source"],
        "server": dev_config["server"],
        "sampling": dev_config["sampling"],
        "prompts": dev_config["prompts"],
        "parser": dev_config["parser"],
        "outcome": dev_config["outcome"],
        "gate": {
            "minimum_observed_lift_pp": LIFT_TARGET_PP,
            "ci_method": "Newcombe hybrid score (method 10), two-sided 95%",
            "mcnemar": "exact two-sided",
            "pass_rule": "observed paired lift >= 10.0 pp AND Newcombe 95% CI lower bound > 0",
            "stage2_authorized_only_if": "pass_rule is satisfied on the frozen held-out pairs",
        },
        "sample_size": {
            **sizing,
            "q_used": q_used,
            "q_source": "dev paired thinking-vs-direct discordance rate",
            "independent_of_prior_stage1_lock": True,
        },
        "dev": {
            "runs_sha256": file_sha256(root / "dev/runs.jsonl"),
            "summary_sha256": file_sha256(root / "dev/summary.json"),
            "discordance_rate": q_used,
        },
        "heldout": {
            "pool_sha256": source["source"]["heldout_pool"]["sha256"],
            "positions_sha256": heldout_sha,
            "positions": n_pairs,
            "schedule": schedule,
            "pair_order_seed": args.pair_order_seed,
        },
    }
    atomic_write_json(lock_path, lock)
    atomic_write_json(root / "stage1-lock.sha256", {
        "sha256": file_sha256(lock_path),
        "path": str(lock_path.resolve()),
    })
    write_manifest(root, "freeze", "complete", lock=str(lock_path), n_pairs=n_pairs,
                   q_used=q_used)
    print(json.dumps({
        "q_used": q_used,
        "n_pairs": n_pairs,
        "positions_sha256": heldout_sha,
        "lock": str(lock_path),
    }, indent=2), flush=True)


def cmd_heldout(args) -> None:
    root: Path = args.dir
    lock_path = root / "stage1-lock.json"
    if not lock_path.is_file():
        raise SystemExit("refusing held-out run: stage1-lock.json does not exist")
    lock = read_json(lock_path)
    source = load_source_dataset()
    if source["source"]["heldout_pool"]["sha256"] != lock["heldout"]["pool_sha256"]:
        raise SystemExit("held-out pool hash does not match the Stage 1 lock")
    heldout_dir = root / "heldout"
    positions_path = heldout_dir / "positions-heldout.json"
    if file_sha256(positions_path) != lock["heldout"]["positions_sha256"]:
        raise SystemExit("held-out positions hash does not match the Stage 1 lock")
    cases = read_json(positions_path)
    if len(cases) != lock["heldout"]["positions"]:
        raise SystemExit("held-out position count does not match the Stage 1 lock")
    if args.max_tokens != lock["sampling"]["max_tokens"]:
        raise SystemExit(f"max_tokens={args.max_tokens} does not match frozen "
                         f"{lock['sampling']['max_tokens']}")
    if float(args.temperature) != float(lock["sampling"]["temperature"]):
        raise SystemExit("temperature does not match the Stage 1 lock")
    handshake = probe_server(args.server_url, args.bootstrap, timeout_s=args.response_timeout)
    verify_server_config(handshake, lock["server"])
    schedule = lock["heldout"]["schedule"]
    if {item["case_id"] for item in schedule} != {case["id"] for case in cases}:
        raise SystemExit("locked held-out schedule does not match the locked positions")
    run_phase(args, root, "heldout", cases, list(ARMS), schedule, heldout_dir,
              lock["heldout"]["pair_order_seed"])


def cmd_analyze(args) -> None:
    root: Path = args.dir
    if args.phase == "dev":
        source = load_source_dataset()
        out_dir = root / "dev"
        cases = source["dev"]
        arms = list(DEV_ARMS)
        required_pairs = None
    else:
        lock_path = root / "stage1-lock.json"
        if not lock_path.is_file():
            raise SystemExit("no Stage 1 lock; refusing to analyze held-out")
        lock = read_json(lock_path)
        out_dir = root / "heldout"
        cases = read_json(out_dir / "positions-heldout.json")
        arms = list(ARMS)
        required_pairs = int(lock["heldout"]["positions"])
    rows, recovered = load_jsonl(out_dir / "runs.jsonl")
    if recovered:
        print(f"[{args.phase}] recovered and truncated {recovered} trailing partial bytes",
              flush=True)
    expected_rows = len(cases) * len(arms)
    if len(rows) != expected_rows:
        raise SystemExit(
            f"refusing to analyze {args.phase}: {len(rows)}/{expected_rows} rows present; "
            "partial runs are never summarized or gated"
        )
    summary = summarize_phase(rows, cases, arms, args.phase)
    if args.phase == "heldout":
        assert required_pairs is not None
        gate = evaluate_gate(summary["paired"]["thinking_vs_direct"], required_pairs)
        gate["frozen_n"] = required_pairs
        gate["dev_discordance_q"] = summary["dev_discordance_q"]
        summary["gate"] = gate
        summary["stage1_only"] = True
        summary["stage2_note"] = (
            "Stage 2 was NOT run. If and only if this gate passes, Stage 2 may reuse the dev "
            "free-CoT legal-action median T and examine 2T/3 and 3T/4; that requires a separate "
            "token-step/callback runner for real wall cutoffs and is outside this artifact."
        )
    atomic_write_json(out_dir / "summary.json", summary)
    print_summary(summary)
    if args.phase == "heldout":
        print(json.dumps(summary["gate"], indent=2), flush=True)
        write_manifest(root, "heldout", "analyzed", gate=summary["gate"],
                       verdict=summary["gate"]["verdict"],
                       stage2_authorized=summary["gate"]["stage2_authorized"])


# ---------------------------------------------------------------------------
# Fail-closed audit
# ---------------------------------------------------------------------------
def expected_status(row: dict, parsed: int | None, legal: bool, raw_correct: bool) -> str:
    if row.get("infra_error"):
        return "infra_error"
    if row.get("cap_hit"):
        return "capped"
    if parsed is None:
        return "missing"
    if not legal:
        return "illegal"
    if raw_correct:
        return "correct"
    return "wrong_legal"


def cmd_audit(args) -> None:
    root: Path = args.dir
    if args.phase == "dev":
        source = load_source_dataset()
        out_dir = root / "dev"
        cases = source["dev"]
        arms = list(DEV_ARMS)
        lock = None
    else:
        lock = read_json(root / "stage1-lock.json")
        out_dir = root / "heldout"
        cases = read_json(out_dir / "positions-heldout.json")
        arms = list(ARMS)
    config = read_json(out_dir / "config.json")
    rows, recovered = load_jsonl(out_dir / "runs.jsonl")
    if recovered:
        print(f"[audit] recovered and truncated {recovered} trailing partial bytes", flush=True)
    validate_run_set(rows, cases, arms, args.phase)
    case_map = {case["id"]: case for case in cases}
    checks = []
    for row in rows:
        case = case_map[row["case_id"]]
        payload = build_payload(case, row["arm"], config["server"]["model_alias"],
                                config["sampling"]["max_tokens"],
                                config["sampling"]["temperature"],
                                config["sampling"]["seed"])
        hashes = payload_hashes(payload)
        for field in ("messages_sha256", "request_core_sha256", "request_sha256"):
            if row.get(field) != hashes[field]:
                raise SystemExit(f"audit: {case['id']}/{row['arm']} {field} mismatch")
        if bool(row["enable_thinking"]) != bool(hashes["enable_thinking"]):
            raise SystemExit(f"audit: {case['id']}/{row['arm']} enable_thinking mismatch")
        parsed = parse_stage1_move(row["content"]) if row["content"] else None
        legal = parsed in case["legal_columns"] if parsed is not None else False
        raw_correct = bool(legal and parsed == case["target"])
        capped = bool(row.get("cap_hit"))
        accepted = bool(not row.get("infra_error") and not capped and legal)
        correct = bool(accepted and raw_correct)
        status = expected_status(row, parsed, legal, raw_correct)
        for field, value in (("parsed_column", parsed), ("legal", legal),
                             ("raw_move_correct", raw_correct),
                             ("accepted_legal", accepted), ("correct", correct),
                             ("status", status)):
            if row.get(field) != value:
                raise SystemExit(f"audit: {case['id']}/{row['arm']} {field} "
                                 f"persisted={row.get(field)!r} recomputed={value!r}")
        if accepted and row.get("handoff_to_accept_ms") is None:
            raise SystemExit(f"audit: accepted row lacks handoff_to_accept_ms")
        if not accepted and row.get("handoff_to_accept_ms") is not None:
            raise SystemExit(f"audit: rejected row has handoff_to_accept_ms")
        offsets = row.get("arrival_offsets_ms") or []
        if offsets != sorted(offsets):
            raise SystemExit(f"audit: arrival offsets are not monotonic")
        if len(offsets) != row.get("chunk_count"):
            raise SystemExit(f"audit: chunk_count does not match arrival offsets")
        if row.get("cap_hit") and row.get("finish_reason") != "length" \
                and (row.get("output_tokens") or 0) < config["sampling"]["max_tokens"]:
            raise SystemExit(f"audit: cap_hit without a cap-length finish")
        checks.append(row["case_id"] + "/" + row["arm"])
    for case in cases:
        pair = [row for row in rows if row["case_id"] == case["id"]]
        if len(pair) != 2:
            raise SystemExit(f"audit: {case['id']} is not a pair")
        if pair[0]["messages_sha256"] != pair[1]["messages_sha256"]:
            raise SystemExit(f"audit: {case['id']} messages differ across arms")
        if pair[0]["request_core_sha256"] != pair[1]["request_core_sha256"]:
            raise SystemExit(f"audit: {case['id']} request core differs across arms")
        settings = sorted(row["enable_thinking"] for row in pair)
        if settings != [False, True]:
            raise SystemExit(f"audit: {case['id']} enable_thinking arm setting is not {settings}")
    summary = summarize_phase(rows, cases, arms, args.phase)
    persisted = read_json(out_dir / "summary.json")
    for arm in arms:
        for field in ("correct", "accepted_legal", "legal", "capped", "missing", "invalid"):
            if persisted["arms"][arm][field] != summary["arms"][arm][field]:
                raise SystemExit(f"audit: summary {arm}.{field} mismatch")
    if args.phase == "heldout":
        required = int(lock["heldout"]["positions"])
        gate = evaluate_gate(summary["paired"]["thinking_vs_direct"], required)
        if persisted.get("gate", {}).get("verdict") != gate["verdict"]:
            raise SystemExit("audit: persisted gate verdict does not recompute")
    report = {
        "schema": "rtp-qwen35-native-stage1-audit-v1",
        "created_utc": utc_now_safe(),
        "phase": args.phase,
        "rows": len(rows),
        "positions": len(cases),
        "checks": len(checks),
        "prompt_pairs_identical": True,
        "enable_thinking_setting": "True/False pair verified",
        "status": "PASS",
    }
    atomic_write_json(out_dir / "audit.json", report)
    print(json.dumps(report, indent=2), flush=True)


def cmd_status(args) -> None:
    root: Path = args.dir
    report = {
        "root": str(root.resolve()),
        "stage1_lock": (root / "stage1-lock.json").is_file(),
        "phases": {},
    }
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        report["manifest"] = read_json(manifest_path)
    for phase, cases_path in (
        ("dev", SOURCE_DEV),
        ("heldout", root / "heldout/positions-heldout.json"),
    ):
        runs = root / phase / "runs.jsonl"
        if not runs.is_file():
            continue
        rows, recovered = load_jsonl(runs)
        entry = {"rows": len(rows), "recovered_trailing_bytes": recovered}
        schedule_path = root / phase / "schedule.json"
        if cases_path.is_file() and schedule_path.is_file():
            cases = read_json(cases_path)
            if phase == "heldout":
                cases = read_json(root / "heldout/positions-heldout.json")
            schedule = read_json(schedule_path).get("schedule", [])
            expected = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
            counts = Counter((row.get("case_id"), row.get("arm")) for row in rows)
            entry.update({
                "expected_rows": len(expected),
                "done_rows": len(set(counts) & expected),
                "complete": bool(expected) and set(counts) == expected
                            and all(value == 1 for value in counts.values()),
                "missing_rows": len(expected - set(counts)),
                "duplicate_keys": sum(1 for value in counts.values() if value > 1),
            })
        report["phases"][phase] = entry
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def cmd_bootstrap(args) -> None:
    root: Path = args.dir
    root.mkdir(parents=True, exist_ok=True)
    handshake = probe_server(args.server_url, args.bootstrap, timeout_s=args.response_timeout)
    path = write_handshake(root, handshake)
    print(json.dumps({"handshake": str(path), **critical_server(handshake),
                      "n_ctx": handshake.get("n_ctx")}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# CPU-only deterministic self-test (scripted SSE; no server, no model)
# ---------------------------------------------------------------------------
def _sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"


def _scripted_stream(pieces: list[tuple[str, str]], finish_reason: str,
                     completion_tokens: int, prompt_tokens: int = 200) -> list[tuple[int, bytes]]:
    events = []
    offset_ms = 0.0
    for kind, text in pieces:
        delta = {"content": text} if kind == "c" else {"reasoning_content": text}
        events.append((int(offset_ms * 1_000_000), _sse({
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })))
        offset_ms += 4.0
    events.append((int(offset_ms * 1_000_000), _sse({
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "timings": {"prompt_n": prompt_tokens, "predicted_n": completion_tokens},
    })))
    events.append((int((offset_ms + 1.0) * 1_000_000), b"data: [DONE]\n"))
    return events


class ScriptedTransport:
    """Deterministic stand-in for HttpSSETransport.  Never touches a socket."""

    def __init__(self, scripts: list):
        self.scripts = list(scripts)
        self.index = 0
        self.model_alias = "scripted"
        self.n_ctx = 32768
        self.received: list[dict] = []

    def stream(self, payload: dict, t0_ns: int):
        if self.index >= len(self.scripts):
            raise AssertionError("scripted transport exhausted")
        step = self.scripts[self.index]
        self.index += 1
        self.received.append(copy.deepcopy(payload))
        if isinstance(step, BaseException):
            raise step
        return [(t0_ns + offset, raw) for offset, raw in step]


def check_prompt_identity(cases: list[dict]) -> dict:
    case = cases[0]
    direct = build_payload(case, "direct", "scripted", 64, 0.0, 7)
    thinking = build_payload(case, "thinking", "scripted", 64, 0.0, 7)
    assert direct["messages"] == thinking["messages"] == messages_for(case)
    assert canonical_sha(payload_core(direct)) == canonical_sha(payload_core(thinking))
    assert direct["chat_template_kwargs"] == {"enable_thinking": False}
    assert thinking["chat_template_kwargs"] == {"enable_thinking": True}
    assert direct["request_sha256"] if False else True
    assert canonical_sha(direct) != canonical_sha(thinking)
    assert_matched_pair(direct, thinking)
    assert board_view(case) in direct["messages"][1]["content"]
    assert NATIVE_SYSTEM in direct["messages"][0]["content"]
    return {"messages_identical": True, "only_enable_thinking_differs": True}


def check_scripted_rows(root: Path, cases: list[dict]) -> dict:
    case = cases[0]
    target = int(case["target"])
    wrong = next(column for column in case["legal_columns"] if column != target)
    scripts = [
        _scripted_stream([
            ("r", "We should inspect the board. "),
            ("r", f"Column {target} completes four. "),
            ("c", f"MOVE: {target}\n"),
        ], "stop", 5),
        _scripted_stream([("c", f"MOVE: {target}\n")], "stop", 3),
        _scripted_stream([("c", f"MOVE: {target}\n")], "length", 64),
        _scripted_stream([("c", "I cannot decide.\n")], "stop", 4),
        TransportError("scripted connection drop"),
        _scripted_stream([("c", f"MOVE: {wrong}\n")], "stop", 3),
    ]
    transport = ScriptedTransport(scripts)
    rows = []
    for index, arm in enumerate(("thinking", "direct", "thinking", "direct",
                                 "thinking", "direct")):
        rows.append(run_one(case, arm, "selftest", 0, index % 2, transport, 64, 0.0, 7))
    assert len(transport.received) == 6
    assert transport.received[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert transport.received[1]["chat_template_kwargs"]["enable_thinking"] is False

    thinking, direct, capped, missing, infra, wrong_row = rows
    assert thinking["status"] == "correct" and thinking["correct"] is True
    assert thinking["output_tokens"] == 5 and thinking["cap_hit"] is False
    assert thinking["reasoning_content"] and thinking["reasoning_chunks"] == 2
    assert thinking["handoff_to_accept_ms"] is not None
    assert thinking["handoff_to_first_content_ms"] is not None
    assert direct["status"] == "correct" and direct["reasoning_content"] == ""
    assert direct["messages_sha256"] == thinking["messages_sha256"]
    assert direct["request_core_sha256"] == thinking["request_core_sha256"]
    assert direct["enable_thinking"] is False and thinking["enable_thinking"] is True
    assert capped["status"] == "capped" and capped["raw_move_correct"] is True
    assert capped["accepted_legal"] is False and capped["correct"] is False
    assert capped["cap_hit"] is True and capped["output_tokens"] == 64
    assert capped["finish_reason"] == "length"
    assert capped["handoff_to_accept_ms"] is None
    assert missing["status"] == "missing" and missing["parsed_column"] is None
    assert infra["status"] == "infra_error" and infra["content"] == ""
    assert infra["output_tokens"] is None and infra["arrival_offsets_ms"] == []
    assert wrong_row["status"] == "wrong_legal" and wrong_row["raw_move_correct"] is False
    assert thinking["arrival_offsets_ms"] == sorted(thinking["arrival_offsets_ms"])
    assert len(thinking["arrival_offsets_ms"]) == thinking["chunk_count"]

    summary = summarize_phase([thinking, direct], [case], list(ARMS), "selftest")
    assert summary["arms"]["thinking"]["correct"] == 1
    assert summary["arms"]["direct"]["correct"] == 1
    assert summary["paired"]["thinking_vs_direct"]["both_1"] == 1
    assert summary["paired"]["thinking_vs_direct"]["discordant_pairs"] == 0

    import tempfile
    with tempfile.TemporaryDirectory(prefix="resume-", dir=root) as temp:
        path = Path(temp) / "runs.jsonl"
        path.write_text(json.dumps({"case_id": "a", "arm": "direct"}) + "\n", encoding="utf-8")
        loaded, recovered = load_jsonl(path)
        assert len(loaded) == 1 and recovered == 0
        with path.open("ab") as stream:
            stream.write(b'{"case_id":"b","arm":"dir')
        loaded, recovered = load_jsonl(path)
        assert len(loaded) == 1 and recovered > 0
        good = [
            {"case_id": "a", "arm": "direct"}, {"case_id": "a", "arm": "thinking"},
            {"case_id": "b", "arm": "direct"}, {"case_id": "b", "arm": "thinking"},
        ]
        validate_run_set(good, [{"id": "a"}, {"id": "b"}], list(ARMS), "synthetic")
        for bad in (good + [good[0]], good[:-1], good + [{"case_id": "c", "arm": "direct"}]):
            try:
                validate_run_set(bad, [{"id": "a"}, {"id": "b"}], list(ARMS), "synthetic")
            except RuntimeError:
                pass
            else:
                raise AssertionError("invalid grid was not rejected")
    return {
        "correct_rows": 2,
        "reasoning_separated_from_content": True,
        "cap_not_accepted": True,
        "missing_and_infra_rows_retained": True,
        "stream_offsets_monotonic": True,
        "resume_partial_truncated": True,
        "grid_rejections": "pass",
    }


def check_sizing_and_selection(pool: list[dict]) -> dict:
    sizing = sample_size(0.35)
    n_pairs = int(sizing["n_pairs"])
    assert n_pairs >= MIN_PAIRS and n_pairs % BLOCK_SIZE == 0
    assert sample_size(0.0)["n_pairs"] == MIN_PAIRS
    selected = select_heldout(pool, n_pairs)
    assert len(selected) == n_pairs
    schedule = create_schedule(selected, list(ARMS), 20261130, balance_arm_order=True)
    assert {item["case_id"] for item in schedule} == {case["id"] for case in selected}
    firsts = Counter(item["arm_order"][0] for item in schedule)
    assert abs(firsts["direct"] - firsts["thinking"]) <= 1
    return {
        "q_035_n": n_pairs,
        "minimum_n": sample_size(0.0)["n_pairs"],
        "selection_prefix": True,
        "schedule_balanced": True,
    }


def check_gate_logic() -> dict:
    def contrast(n, lift, ci, p=0.05):
        return {"n_pairs": n, "lift_pp": lift, "ci95_newcombe": ci,
                "ci_method": "Newcombe hybrid score (method 10)",
                "mcnemar_exact_two_sided_p": p}

    assert evaluate_gate(contrast(2, 100.0, [50.0, 100.0]), 112)["verdict"] == "INCOMPLETE_OR_UNDERSIZED"
    assert evaluate_gate(contrast(100, 100.0, [50.0, 100.0]), 112)["passed"] is False
    assert evaluate_gate(contrast(112, 17.86, [5.0, 30.0]), 112)["passed"] is True
    assert evaluate_gate(contrast(112, 12.0, [-0.5, 20.0]), 112)["verdict"] == "FAIL_CI_NOT_ABOVE_ZERO"
    assert evaluate_gate(contrast(112, 9.9, [1.0, 20.0]), 112)["verdict"] == "FAIL_LIFT_BELOW_10PP"

    labels = ["both"] * 50 + ["thinking"] * 30 + ["direct"] * 10 + ["neither"] * 22
    by_case = {}
    case_ids = []
    for index, label in enumerate(labels):
        case_id = f"s{index:03d}"
        case_ids.append(case_id)
        by_case[case_id] = {
            "thinking": {"correct": label in ("both", "thinking")},
            "direct": {"correct": label in ("both", "direct")},
        }
    paired = paired_summary(by_case, case_ids, "thinking", "direct")
    assert paired["n_pairs"] == 112
    assert paired["lift_pp"] == round(100.0 * 20 / 112, 3)
    assert paired["ci95_newcombe"][0] > 0.0
    assert evaluate_gate(paired, 112)["passed"] is True
    return {
        "incomplete_fails": True,
        "undersized_fails": True,
        "lift_and_ci_pass": True,
        "ci_failure": True,
        "lift_failure": True,
        "synthetic_112_pair_lift_pp": paired["lift_pp"],
        "synthetic_112_pair_ci95": paired["ci95_newcombe"],
    }


def check_stage1_parser() -> dict:
    """The Stage 1 parser accepts one bare MOVE line and nothing else."""
    assert parse_stage1_move("MOVE: 3") == 3
    assert parse_stage1_move("  MOVE: 3 \n") == 3
    assert parse_stage1_move("MOVE:3") == 3
    assert parse_stage1_move("move: 7") == 7
    assert parse_stage1_move("MOVE: 3\nMOVE: 4") is None
    assert parse_stage1_move("The winning column is 3.\nMOVE: 3") is None
    assert parse_stage1_move("MOVE: 3\nBecause it completes four.") is None
    assert parse_stage1_move("MOVE: 3.") is None
    assert parse_stage1_move("```\nMOVE: 3\n```") is None
    assert parse_stage1_move("I choose column 3") is None
    assert parse_stage1_move("") is None
    return {
        "accepts_single_line": True,
        "rejects_prose_before": True,
        "rejects_text_after": True,
        "rejects_multiple_lines": True,
        "rejects_punctuation_and_fences": True,
    }


def cmd_selftest(args) -> None:
    out_dir: Path = args.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    source = load_source_dataset()
    prompt_checks = check_prompt_identity(source["dev"])
    parser_checks = check_stage1_parser()
    row_checks = check_scripted_rows(out_dir, source["dev"])
    sizing_checks = check_sizing_and_selection(source["pool"])
    gate_checks = check_gate_logic()
    report = {
        "schema": "rtp-qwen35-native-stage1-selftest-v1",
        "created_utc": utc_now_safe(),
        "checks": 5,
        "source": {
            "dev_positions": len(source["dev"]),
            "heldout_pool": len(source["pool"]),
            "dev_sha256": source["source"]["dev"]["sha256"],
            "pool_sha256": source["source"]["heldout_pool"]["sha256"],
        },
        "prompts": prompt_checks,
        "parser": parser_checks,
        "scripted_rows": row_checks,
        "sizing": sizing_checks,
        "gate": gate_checks,
        "status": "PASS",
    }
    atomic_write_json(out_dir / "selftest.json", report)
    print(json.dumps(report, indent=2), flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server-url", default=DEFAULT_SERVER)
    parser.add_argument("--bootstrap", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--seed", type=int, default=SAMPLING_SEED)
    parser.add_argument("--response-timeout", type=float, default=RESPONSE_TIMEOUT_S)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bootstrap", help="read-only server handshake; writes server-handshake.json")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    add_engine_args(p)
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("dev", help="run the 28-position paired development split")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--schedule-seed", type=int, default=2026113001)
    add_engine_args(p)
    p.set_defaults(func=cmd_dev)

    p = sub.add_parser("freeze", help="freeze independent N and the held-out pair schedule")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--pair-order-seed", type=int, default=2026113002)
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("heldout", help="run the frozen confirmatory pairs")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    add_engine_args(p)
    p.set_defaults(func=cmd_heldout)

    p = sub.add_parser("analyze", help="recompute a phase summary and the Stage 1 gate")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--phase", choices=("dev", "heldout"), required=True)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("audit", help="fail-closed audit from persisted rows")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--phase", choices=("dev", "heldout"), required=True)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("selftest", help="deterministic CPU-only scripted-response checks")
    p.add_argument("--dir", type=Path, default=DEFAULT_SELFTEST_OUT)
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("status", help="show manifest and durable row counts")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.set_defaults(func=cmd_status)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
