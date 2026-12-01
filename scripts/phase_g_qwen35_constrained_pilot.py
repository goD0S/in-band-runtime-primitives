"""Offline paired pilot: direct vs CoT with a GBNF-constrained final answer.

This is a *new* pilot only.  It does not touch the Stage 1 evaluator, the
backend, the frozen datasets, or any existing run directory.  It reads the
same frozen dev file as Stage 1 and keeps the selected case ``id`` and
``data_seed`` values byte-for-byte.

Design
------
    final   chat_template_kwargs.enable_thinking = false
            grammar = 'root ::= "MOVE: " [1-7]'
            max_tokens = 16 (the grammar can only emit seven characters)

    direct  one final-only request.

    cot     one unconstrained analysis request (enable_thinking = true, no
            grammar, max_tokens = 8192 by default), then the *same* final-only
            request with the analysis attached as an assistant prefill.

Both arms use the same raw board renderer ``render_prompt(case)`` from
``phase_g_qwen35_windows``.  The direct final and the CoT final differ only in
that the CoT request carries the extra assistant analysis message; every other
final field (model, temperature, max_tokens, seed, stream options,
enable_thinking, grammar) is asserted identical.

Timing
------
The row records the client receive time of every streamed chunk.  The headline
number is ``path_start_to_accept_ms``: for ``direct`` it starts at the one and
only request handoff; for ``cot`` it starts at the analysis handoff and includes
analysis generation, the analysis receipt, the second handoff, the final
prefill, and the final receipt.  ``final_handoff_to_first_content_ms`` is the
observable second-prefill-plus-first-token cost.  Capped, missing, illegal and
infrastructure-error attempts remain in the denominator as failures.

Analysis cap policy
-------------------
The default ``--analysis-cap-policy fail`` preserves the original rule: a
capped analysis makes the attempt fail and no final request is sent.  The
``--analysis-cap-policy final`` setting keeps the cap flag in the raw row but
still sends the same shared final request with the capped analysis attached.
This is the development-time "record the cap rate and still score the final
move" mode; it never changes the final request fields.

Analysis profiles
-----------------
The default ``--analysis-profile pilot-default`` keeps the analysis payload
byte-for-byte as before (temperature 0.0, thinking enabled, no sampler
overrides).  Two opt-in profiles change *only* the analysis request:

    qwen35-official         native thinking enabled; the official Qwen3.5
                            general thinking sampler (temperature 1.0,
                            top_p 0.95, top_k 20, min_p 0.0,
                            presence_penalty 1.5, repeat_penalty 1.0)
    qwen35-explicit-cot     explicit free-text reasoning, thinking disabled,
                            pilot sampling, no grammar or fixed answer tag,
                            natural EOS, same strict 8192-token cap

The explicit profile is a distinct free-CoT candidate, not a native-thinking
run: its unconstrained rationale is attached to the same final request only
when the analysis is uncapped.  Rows label it ``explicit-cot`` separately from
``native-thinking``.

The sampler values come from the official Qwen3.5-4B model card ("Thinking
mode for general tasks").  The card names ``repetition_penalty``; stock
llama.cpp b9460 exposes the same control as the request key
``repeat_penalty``.  Both ``repeat_penalty`` and ``presence_penalty`` are
present in the pinned local ``llama-server-impl.dll`` request schema, so no
key translation or runtime patch is needed.

Both profiles require ``--analysis-cap-policy fail`` (the default).  A capped
analysis is never attached to the shared final: the attempt is recorded as
``analysis_capped`` and no final request is sent.  This lock is asserted in
``run_attempt`` and in the run config.  The final request fields are untouched
by any profile and remain identical across the direct and cot arms.

Grammar support
---------------
Stock llama.cpp b9460 exposes a top-level ``grammar`` field on the OpenAI chat
endpoint; its server binary contains the request-schema string ``grammar`` and
the mutually-exclusive guard ``Cannot use both json_schema and grammar``.  This
pilot does not change the runtime.  Instead, ``smoke`` proves on the actual
server that the grammar really constrains a non-thinking ``/v1/chat``
completion: the first smoke request uses a forced-value grammar and a prompt
that asks for a different column, and must still return the forced value.  A
successful smoke writes ``smoke.json``; ``run`` refuses to start without a
fresh, matching smoke record (``--skip-smoke-check`` exists only for deliberate
debugging).

Commands
--------
    python scripts/phase_g_qwen35_constrained_pilot.py selftest --out out/qwen35-constrained-selftest
    python scripts/phase_g_qwen35_constrained_pilot.py smoke --base-url http://127.0.0.1:8080 --out artifacts/research/phase-g/qwen35-constrained-pilot
    python scripts/phase_g_qwen35_constrained_pilot.py run   --base-url http://127.0.0.1:8080 --out artifacts/research/phase-g/qwen35-constrained-pilot

    Add ``--render-mode axis-free`` to ``run`` (or ``smoke`` is unaffected) to
    use the opt-in renderer: each line is one legal column number followed by
    compact four-glyph windows, with no global row, axis label, direction, or
    repeated board.  The default ``axes`` mode is byte-for-byte the historical
    rendering, and the final GBNF is the same in both modes.

    Add ``--analysis-profile qwen35-official`` to ``run`` for the official
    Qwen3.5 general thinking sampler on the native analysis request only.
    ``--analysis-cap-policy`` must stay ``fail`` with that profile.  For the
    distinct explicit free-CoT candidate, use
    ``--analysis-profile qwen35-explicit-cot`` (thinking disabled, unconstrained
    free-text reasoning, natural EOS, same shared final when uncapped).

The ``selftest`` command is CPU-only and deterministic.  It uses a scripted
SSE transport and a synthetic board; it never constructs an HTTP transport,
never probes a server, and cannot call a model.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Read-only local imports.  None of these run a model at import time.
from phase_g_free_cot_gate import (  # noqa: E402
    atomic_write_json,
    create_schedule,
    load_jsonl,
    median_or_none,
    paired_summary,
)
from phase_g_four_in_a_row_untimed_eval import file_sha256  # noqa: E402
from phase_g_qwen35_native_thinking_stage1 import (  # noqa: E402
    SAMPLING_SEED,
    SOURCE_DEV,
    TEMPERATURE,
    HttpSSETransport,
    TransportError,
    canonical_sha,
    critical_server,
    empty_stream_result,
    parse_stage1_move,
    parse_stream,
    probe_server,
    read_json,
    utc_now_safe,
    validate_case_set,
)
from phase_g_qwen35_windows import (  # noqa: E402
    DEFAULT_RENDER_MODE,
    RENDER_MODES,
    decide,
    render_prompt,
)
import phase_g_qwen35_native_thinking_stage1 as stage1_transport  # noqa: E402
import phase_g_qwen35_windows as qwen35_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/qwen35-constrained-pilot"
DEFAULT_SELFTEST_OUT = ROOT / "out/qwen35-constrained-pilot-selftest"
DEFAULT_SERVER = "http://127.0.0.1:8080"

ARMS = ("direct", "cot")
PILOT_MIN_POSITIONS = 3
PILOT_MAX_POSITIONS = 6
PILOT_DEFAULT_POSITIONS = 4
DEV_POSITIONS = 28

ANALYSIS_MAX_TOKENS = 8192
ANALYSIS_HARD_CAP = 8192  # 32k analysis needs an explicit user criterion first.
ANALYSIS_CAP_POLICIES = ("fail", "final")
FINAL_MAX_TOKENS = 16
SCHEDULE_SEED = 2026113001

# Opt-in native-analysis profiles.  ``pilot-default`` is the historical
# payload and must stay byte-for-byte unchanged.
DEFAULT_ANALYSIS_PROFILE = "pilot-default"
ANALYSIS_PROFILES = (
    DEFAULT_ANALYSIS_PROFILE,
    "qwen35-official",
    "qwen35-explicit-cot",
    "qwen35-evidence-scan",
    "qwen3-instruct-explicit-cot",
)
ANALYSIS_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repeat_penalty",
)
# Official Qwen3.5-4B card, "Thinking mode for general tasks":
# temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
# repetition_penalty=1.0.  The local b9460 server spells the last one
# ``repeat_penalty`` (verified against llama-server-impl.dll).
QWEN35_OFFICIAL_THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
}
QWEN35_SAMPLING_SOURCE = (
    "https://huggingface.co/Qwen/Qwen3.5-4B ; local card README.md line 835 ; "
    "local b9460 request keys: presence_penalty, repeat_penalty"
)
# Opt-in Qwen3-4B-Instruct-2507 general sampler for the explicit-CoT analysis
# only.  The 0.7/0.8/20/0 preset is made explicit here; presence 0.0 and
# repeat 1.0 are the neutral controls used for this cell.  The shared final
# request stays at temperature 0.0.
QWEN3_INSTRUCT_GENERAL_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}
QWEN3_INSTRUCT_SAMPLING_SOURCE = (
    "Qwen3-4B-Instruct-2507 card general preset (temperature=0.7, top_p=0.8, "
    "top_k=20, min_p=0.0); presence_penalty=0.0 and repeat_penalty=1.0 are "
    "recorded explicitly for this cell"
)

# Exactly one legal column, no prose and no trailing newline in the grammar.
GBNF_MOVE = 'root ::= "MOVE: " [1-7]'
# Smoke-only grammar: proves the server grammar actually wins over the prompt.
SMOKE_FORCED_GBNF = 'root ::= "MOVE: 7"'
FINAL_MOVE_RE = re.compile(r"^MOVE: [1-7]$")

WINDOW_RULES = (
    "Read the 4-cell windows exactly as given. Each window line starts with "
    "its first (top/left) cell as r<row>c<column>. H runs left-to-right; V and "
    "each diagonal run top-to-bottom. In a D\\ (backslash) window the column "
    "increases as the row increases; in a D/ (slash) window the column "
    "decreases as the row increases. The three cells next to * in that window "
    "determine an immediate win. Once you find an immediate win for yourself, "
    "stop scanning; only check whether the opponent can win immediately if you "
    "have no immediate win of your own."
)

FINAL_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. The user "
    "message contains raw 4-cell windows through every legal landing cell. "
    "The cN headings name column N. The window contents are real board cells: "
    "X and O are discs and . is empty; * marks the empty landing cell for that "
    "column, not a disc. "
    + WINDOW_RULES
    + " Choose the strongest legal column. "
    "Your entire reply must be exactly one line, MOVE: <column>, with no "
    "prose, explanation, punctuation, or extra lines before or after it."
)

ANALYSIS_SYSTEM = (
    "You are analyzing a Connect Four position on a 6-row by 7-column board. "
    "Four of your discs in a row horizontally, vertically, or diagonally wins. "
    "The user message lists literal 4-cell board windows under each legal "
    "column cN. Every window under cN passes through cN's landing cell, marked "
    "*; a diagonal window may start in a different column because the diagonal "
    "crosses it. Do not restate or debate this format. "
    + WINDOW_RULES
    + " Check the columns once, in order. A window is your immediate win when "
    "* plus the other three cells are all your discs. If you have no immediate "
    "win, a window with * plus three opponent discs means dropping in cN blocks "
    "that threat. Stop as soon as you know the best column; do not repeat a "
    "check. This turn is analysis only; do not emit a MOVE line. When done, "
    "put READY in your final content."
)

# ---------------------------------------------------------------------------
# Axis-free prompt text (opt-in; historical text above is unchanged)
# ---------------------------------------------------------------------------
AXIS_FREE_RULES = (
    "Each line starts with one legal column number, then that column's raw "
    "4-character windows. X and O are discs and . is empty; * is the empty "
    "landing cell, not a disc. The position of * inside a 4-character window "
    "is local to that window and is never a global column. Example: X*XX wins "
    "for X. First, if any window for a column shows three of your discs and *, "
    "choose that column immediately. Otherwise, if any window shows three "
    "opponent discs and *, choose that column to block. Otherwise choose any "
    "legal column. Do not reconstruct or restate a global board, a global row, "
    "or a direction."
)

AXIS_FREE_FINAL_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. The user "
    "message contains raw 4-character windows through every legal landing "
    "cell. " + AXIS_FREE_RULES + " Your entire reply must be exactly one line, "
    "MOVE: <column>, with no prose, explanation, punctuation, or extra lines "
    "before or after it."
)

AXIS_FREE_ANALYSIS_SYSTEM = (
    "You are analyzing a Connect Four position on a 6-row by 7-column board. "
    "Four of your discs in a row horizontally, vertically, or diagonally wins. "
    "The user message contains raw 4-character windows through every legal "
    "landing cell. " + AXIS_FREE_RULES + " Reason in your reasoning channel. "
    "As soon as you find your own immediate win, stop and choose it; only if "
    "you have none, look for an opponent immediate win to block. This turn is "
    "analysis only; do not emit a MOVE line. Terminate the analysis with READY "
    "in your final content."
)

# Optional distinct candidate: explicit free-text CoT with thinking disabled.
# It asks for one conceptual pass and permits any length up to the strict cap.
# There is no grammar, fixed answer tag, READY marker, or step count.
EXPLICIT_COT_ANALYSIS_SYSTEM = (
    "You are analyzing a Connect Four position on a 6-row by 7-column board. "
    "Four of your discs in a row horizontally, vertically, or diagonally wins. "
    "The user message lists raw 4-character windows under every legal column. "
    "X and O are discs, . is empty, and * is the empty landing cell. "
    "Reason freely in ordinary prose. Make one conceptual pass: check the "
    "candidate columns and the evidence for your own winning line and for the "
    "opponent's immediate winning threat, then stop as soon as the choice is "
    "justified. Any number of lines and any amount of text are fine up to the "
    "token limit. This turn is analysis only; do not emit a MOVE line. There "
    "is no required format, tag, or number of steps, and no separate final "
    "marker; end naturally when you are done."
)


# ---------------------------------------------------------------------------
# R5 opt-in: one-pass evidence scan (both colours recorded in the same pass)
# ---------------------------------------------------------------------------
# This prompt is deliberately separate from AXIS_FREE_ANALYSIS_SYSTEM: the R4
# axis-free text must stay byte-for-byte available for replication.  The scan
# watches own 3+* and opponent 3+* windows in the same pass, records only the
# hit windows, prefers an own hit, and only otherwise blocks a recorded
# opponent hit.  It ends with one sentence naming the column and the raw
# four-character evidence.  There is no grammar, tag, READY marker, step
# count, or truncation instruction; EOS is natural and a cap is a failure.
EVIDENCE_SCAN_ANALYSIS_SYSTEM = (
    "You are analyzing a Connect Four position on a 6-row by 7-column board. "
    "Four of your discs in a row horizontally, vertically, or diagonally wins. "
    "The user message contains raw 4-character windows through every legal "
    "landing cell. Each line starts with one legal column number, then that "
    "column's raw 4-character windows. X and O are discs and . is empty; * is "
    "the empty landing cell, not a disc. The position of * inside a "
    "4-character window is local to that window and is never a global column. "
    "Example: X*XX wins for X. "
    "Make one pass over the listed columns in order, and in that same pass "
    "watch for both kinds of hit at once: a window that is three of your discs "
    "plus *, and a window that is three opponent discs plus *. Record only the "
    "windows that hit, each with its column number and its raw four-character "
    "string; do not score, tally, or re-scan a column, and do not repeat the "
    "window list back. "
    "If you recorded any hit of your own, the choice is fixed: take that "
    "column and stop. Only if you recorded no hit of your own, finish the pass "
    "and then take the first recorded opponent-hit column, to block it. If "
    "neither kind of hit appears, take any legal column. "
    "Do not reconstruct or restate a global board, a global row, or a "
    "direction. "
    "After the column is fixed, write one closing sentence that states the "
    "column number and the raw four-character string or strings that support "
    "it, then stop naturally. Free analysis before that sentence is allowed; "
    "there is no required format, tag, or number of steps. "
    "This turn is analysis only; do not emit a MOVE line."
)
# The first R5 cell uses the official thinking sampler at temperature 1.0; the
# 2x2 grid also asks for 0.6.  Everything else stays at the R4 official values.
EVIDENCE_SCAN_DEFAULT_TEMPERATURE = 1.0
EVIDENCE_SCAN_TEMPERATURES = (1.0, 0.6)


def evidence_scan_sampling(temperature: Optional[float] = None) -> dict:
    """R4 qwen35-official sampler, with only the temperature replaced."""
    if temperature is None:
        temperature = EVIDENCE_SCAN_DEFAULT_TEMPERATURE
    return official_sampling_with_temperature(temperature)


def official_sampling_with_temperature(temperature: Optional[float] = None) -> dict:
    """R4 official sampler; an explicit temperature must be a grid value."""
    sampling = dict(QWEN35_OFFICIAL_THINKING_SAMPLING)
    if temperature is None:
        return sampling
    temperature = float(temperature)
    if temperature not in EVIDENCE_SCAN_TEMPERATURES:
        raise ValueError(
            f"analysis temperature must be one of "
            f"{EVIDENCE_SCAN_TEMPERATURES}, got {temperature}"
        )
    sampling["temperature"] = temperature
    return sampling


def system_prompts(render_mode: str) -> tuple[str, str]:
    """(final_system, analysis_system) for one render mode."""
    if render_mode not in RENDER_MODES:
        raise SystemExit(f"unknown render mode: {render_mode}")
    if render_mode == "axis-free":
        return AXIS_FREE_FINAL_SYSTEM, AXIS_FREE_ANALYSIS_SYSTEM
    return FINAL_SYSTEM, ANALYSIS_SYSTEM


def analysis_kind(analysis_profile: str) -> str:
    """Row/config label separating explicit free CoT from native thinking."""
    if analysis_profile not in ANALYSIS_PROFILES:
        raise ValueError(f"unknown analysis profile: {analysis_profile}")
    return (
        "explicit-cot"
        if analysis_profile in ("qwen35-explicit-cot",
                                "qwen3-instruct-explicit-cot")
        else "native-thinking"
    )


def analysis_system_prompt(render_mode: str,
                           analysis_profile: str) -> str:
    """Analysis system text for one render mode and one profile."""
    if analysis_profile not in ANALYSIS_PROFILES:
        raise ValueError(f"unknown analysis profile: {analysis_profile}")
    if analysis_profile in ("qwen35-explicit-cot",
                            "qwen3-instruct-explicit-cot"):
        return EXPLICIT_COT_ANALYSIS_SYSTEM
    if analysis_profile == "qwen35-evidence-scan":
        return EVIDENCE_SCAN_ANALYSIS_SYSTEM
    _final_system, analysis_system = system_prompts(render_mode)
    return analysis_system


def analysis_sampling(payload: Optional[dict]) -> Optional[dict]:
    """The sampler fields actually present on an analysis payload."""
    if payload is None:
        return None
    return {
        key: payload[key] for key in ANALYSIS_SAMPLING_KEYS if key in payload
    }



# ---------------------------------------------------------------------------
# Frozen dev selection (same ids, same data seeds)
# ---------------------------------------------------------------------------
def load_dev_cases() -> List[dict]:
    """Read the frozen Stage 1 dev file; never write it.

    This deliberately uses the Stage 1 ``free-cot-deadline-gate`` dev file,
    not the window renderer's own ``untimed-fair-v5`` fixture, so the pilot
    keeps the same case ids and ``data_seed`` values as the paired Stage 1
    work.  ``render_prompt`` is schema-driven and accepts these boards.
    """
    if not SOURCE_DEV.is_file():
        raise SystemExit(f"missing frozen Stage 1 dev file: {SOURCE_DEV}")
    dev = read_json(SOURCE_DEV)
    validate_case_set(dev, "dev", expected=DEV_POSITIONS)
    return dev


def select_pilot_cases(dev: List[dict], n: int) -> List[dict]:
    """A deterministic 3-6 board mix: win, block, win, block, ...

    The selected objects are the same frozen dicts, so ``id``, ``data_seed``,
    ``board_key`` and ``family`` are unchanged.  No held-out case is read.
    """
    if not PILOT_MIN_POSITIONS <= n <= PILOT_MAX_POSITIONS:
        raise SystemExit(
            f"pilot positions must be in [{PILOT_MIN_POSITIONS}, "
            f"{PILOT_MAX_POSITIONS}], got {n}"
        )
    wins = [case for case in dev if case["kind"] == "win"]
    blocks = [case for case in dev if case["kind"] == "block"]
    n_win = (n + 1) // 2
    n_block = n // 2
    if len(wins) < n_win or len(blocks) < n_block:
        raise SystemExit("frozen dev file does not contain the requested mix")
    selected: List[dict] = []
    for index in range(max(n_win, n_block)):
        if index < n_win:
            selected.append(wins[index])
        if index < n_block:
            selected.append(blocks[index])
    selected = selected[:n]
    validate_case_set(selected, "pilot")
    if len({case["id"] for case in selected}) != n:
        raise SystemExit("pilot selection produced duplicate case ids")
    return selected


# ---------------------------------------------------------------------------
# Exact prompts and payloads
# ---------------------------------------------------------------------------
def analysis_messages(
    board_prompt: str,
    render_mode: str = DEFAULT_RENDER_MODE,
    analysis_profile: str = DEFAULT_ANALYSIS_PROFILE,
) -> List[dict]:
    analysis_system = analysis_system_prompt(render_mode, analysis_profile)
    return [
        {"role": "system", "content": analysis_system},
        {"role": "user", "content": board_prompt},
    ]


def final_messages(board_prompt: str, analysis: Optional[str] = None,
                   render_mode: str = DEFAULT_RENDER_MODE) -> List[dict]:
    final_system, _analysis_system = system_prompts(render_mode)
    messages = [
        {"role": "system", "content": final_system},
        {"role": "user", "content": board_prompt},
    ]
    if analysis is not None:
        messages.append({"role": "assistant", "content": analysis})
    return messages


def analysis_payload(
    case: dict, model_alias: str, seed: int,
    max_tokens: int = ANALYSIS_MAX_TOKENS,
    board_prompt: Optional[str] = None,
    render_mode: str = DEFAULT_RENDER_MODE,
    analysis_profile: str = DEFAULT_ANALYSIS_PROFILE,
    analysis_temperature: Optional[float] = None,
) -> dict:
    if analysis_profile not in ANALYSIS_PROFILES:
        raise ValueError(f"unknown analysis profile: {analysis_profile}")
    if max_tokens < 1:
        raise SystemExit("analysis max_tokens must be positive")
    if max_tokens > ANALYSIS_HARD_CAP:
        raise SystemExit(
            f"analysis max_tokens={max_tokens} exceeds the pilot cap "
            f"{ANALYSIS_HARD_CAP}; a 32768-token analysis run needs an explicit "
            "user criterion first"
        )
    board_prompt = (
        board_prompt if board_prompt is not None
        else render_prompt(case, render_mode)
    )
    payload = {
        "model": model_alias,
        "messages": analysis_messages(board_prompt, render_mode, analysis_profile),
        "temperature": float(TEMPERATURE),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if analysis_profile == "qwen35-official":
        payload.update(official_sampling_with_temperature(analysis_temperature))
    elif analysis_profile == "qwen35-evidence-scan":
        # Same R4 official sampler, temperature replaced by the grid cell.
        payload.update(evidence_scan_sampling(analysis_temperature))
    elif analysis_profile in ("qwen35-explicit-cot",
                              "qwen3-instruct-explicit-cot"):
        # Thinking-disabled template, explicit free-text reasoning, natural
        # EOS, no grammar.  The Qwen3-Instruct variant adds only the explicit
        # six-field general sampler; the old explicit profile is unchanged.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if analysis_profile == "qwen3-instruct-explicit-cot":
            payload.update(dict(QWEN3_INSTRUCT_GENERAL_SAMPLING))
    return payload


def final_payload(case: dict, model_alias: str, seed: int,
                  analysis: Optional[str] = None,
                  max_tokens: int = FINAL_MAX_TOKENS,
                  board_prompt: Optional[str] = None,
                  render_mode: str = DEFAULT_RENDER_MODE) -> dict:
    board_prompt = (
        board_prompt if board_prompt is not None
        else render_prompt(case, render_mode)
    )
    return {
        "model": model_alias,
        "messages": final_messages(board_prompt, analysis, render_mode),
        "temperature": float(TEMPERATURE),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "grammar": GBNF_MOVE,
    }



def final_settings(payload: dict) -> dict:
    """Every final field except the message list (which may carry analysis)."""
    settings = copy.deepcopy(payload)
    settings.pop("messages", None)
    return settings


def assert_matched_final(direct: dict, cot: dict) -> None:
    if final_settings(direct) != final_settings(cot):
        raise RuntimeError("final settings differ between direct and cot")
    if direct["messages"] != cot["messages"][:2]:
        raise RuntimeError("direct messages are not the cot message prefix")
    if len(cot["messages"]) != 3 or cot["messages"][2]["role"] != "assistant":
        raise RuntimeError("cot final does not carry exactly one assistant analysis")
    if direct["chat_template_kwargs"] != {"enable_thinking": False}:
        raise RuntimeError("direct final must disable thinking")
    if direct.get("grammar") != GBNF_MOVE:
        raise RuntimeError("final grammar is not the exact MOVE grammar")


def payload_hashes(payload: dict) -> dict:
    return {
        "messages_sha256": canonical_sha(payload["messages"]),
        "request_sha256": canonical_sha(payload),
    }


# ---------------------------------------------------------------------------
# One arm attempt (no file writes, no transport construction)
# ---------------------------------------------------------------------------
def _consume(transport, payload: dict, max_tokens: int,
             t0_ns: int) -> tuple[dict, Optional[str]]:
    try:
        return parse_stream(transport.stream(payload, t0_ns), t0_ns, max_tokens), None
    except Exception as exc:  # auditable, never dropped
        return empty_stream_result(f"{type(exc).__name__}: {exc}"), (
            f"{type(exc).__name__}: {exc}"
        )


def _timing(result: dict) -> dict:
    return {
        "first_event_ms": result.get("first_event_ms"),
        "first_content_ms": result.get("first_content_ms"),
        "first_reasoning_ms": result.get("first_reasoning_ms"),
        "last_event_ms": result.get("last_event_ms"),
        "output_tokens": result.get("output_tokens"),
        "output_tokens_source": result.get("output_tokens_source"),
        "prompt_tokens": result.get("prompt_tokens"),
        "finish_reason": result.get("finish_reason"),
        "cap_hit": bool(result.get("cap_hit")),
        "chunk_count": result.get("chunk_count"),
        "arrival_offsets_ms": result.get("arrival_offsets_ms"),
        "arrival_kinds": result.get("arrival_kinds"),
        "saw_done": bool(result.get("saw_done")),
        "event_count": result.get("event_count"),
        "usage": result.get("usage"),
        "server_timings": result.get("server_timings"),
    }


def analysis_text_from(result: dict) -> str:
    """The exact assistant prefill: reasoning first, then any final content."""
    parts = [
        part for part in (result.get("reasoning_content"), result.get("content"))
        if isinstance(part, str) and part.strip()
    ]
    return "\n\n".join(part.strip() for part in parts)


def run_attempt(case: dict, arm: str, transport, *, pair_index: int,
                arm_slot: int, seed: int,
                analysis_max_tokens: int = ANALYSIS_MAX_TOKENS,
                final_max_tokens: int = FINAL_MAX_TOKENS,
                analysis_cap_policy: str = "fail",
                render_mode: str = DEFAULT_RENDER_MODE,
                analysis_profile: str = DEFAULT_ANALYSIS_PROFILE,
                analysis_temperature: Optional[float] = None) -> dict:
    """Run one arm and return a fully auditable row.

    ``direct`` makes one final request.  ``cot`` makes one analysis request
    followed by the same final request with the analysis attached.  Any
    analysis or final cap/error is recorded.  With the default
    ``analysis_cap_policy="fail"`` a capped analysis fails the attempt and no
    final is sent; with ``"final"`` the capped analysis is still attached and
    the shared final request is sent, while the cap remains recorded.
    Both arms see the same board and the same render mode.

    ``analysis_profile`` changes only the cot analysis request.  Any profile
    other than ``pilot-default`` requires ``analysis_cap_policy="fail"``: a
    capped analysis must never reach the shared final.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if analysis_cap_policy not in ANALYSIS_CAP_POLICIES:
        raise ValueError(f"unknown analysis cap policy: {analysis_cap_policy}")
    if analysis_profile not in ANALYSIS_PROFILES:
        raise ValueError(f"unknown analysis profile: {analysis_profile}")
    if analysis_profile != DEFAULT_ANALYSIS_PROFILE \
            and analysis_cap_policy != "fail":
        raise ValueError(
            f"analysis profile {analysis_profile!r} requires analysis cap "
            f"policy 'fail', got {analysis_cap_policy!r}; a capped analysis "
            "must not be attached to the shared final"
        )
    if render_mode not in RENDER_MODES:
        raise ValueError(f"unknown render mode: {render_mode}")
    model_alias = getattr(transport, "model_alias", "default")
    board_prompt = render_prompt(case, render_mode)

    path_start_ns = time.perf_counter_ns()
    analysis_result: Optional[dict] = None
    analysis_error: Optional[str] = None
    analysis_payload_obj: Optional[dict] = None
    analysis_receipt_ns: Optional[int] = None

    if arm == "cot":
        analysis_payload_obj = analysis_payload(
            case, model_alias, seed, analysis_max_tokens, board_prompt,
            render_mode=render_mode, analysis_profile=analysis_profile,
            analysis_temperature=analysis_temperature,
        )
        analysis_t0_ns = time.perf_counter_ns()
        analysis_result, analysis_error = _consume(
            transport, analysis_payload_obj, analysis_max_tokens, analysis_t0_ns
        )
        analysis_receipt_ns = time.perf_counter_ns()
        analysis_text = analysis_text_from(analysis_result) if analysis_result else ""
    else:
        analysis_text = ""

    analysis_capped = bool(analysis_result and analysis_result.get("cap_hit"))
    analysis_empty = bool(
        arm == "cot" and not analysis_error and not analysis_text
    )
    analysis_blocked = bool(
        analysis_error
        or analysis_empty
        or (analysis_capped and analysis_cap_policy == "fail")
    )

    final_result: Optional[dict] = None
    final_error: Optional[str] = None
    final_payload_obj: Optional[dict] = None
    final_t0_ns: Optional[int] = None
    final_receipt_ns: Optional[int] = None
    if not analysis_blocked:
        attach = analysis_text if arm == "cot" else None
        final_payload_obj = final_payload(
            case, model_alias, seed, attach, final_max_tokens, board_prompt,
            render_mode=render_mode,
        )
        final_t0_ns = time.perf_counter_ns()
        final_result, final_error = _consume(
            transport, final_payload_obj, final_max_tokens, final_t0_ns
        )
        final_receipt_ns = time.perf_counter_ns()

    final_content = final_result["content"] if final_result else ""
    parsed = parse_stage1_move(final_content) if final_content else None
    legal = parsed in case["legal_columns"] if parsed is not None else False
    raw_correct = bool(legal and parsed == case["target"])
    final_capped = bool(final_result and final_result.get("cap_hit"))
    infra = bool(final_error)
    accepted = bool(not analysis_blocked and not infra and not final_capped and legal)
    correct = bool(accepted and raw_correct)

    if analysis_error:
        status = "analysis_infra_error"
    elif analysis_capped and analysis_cap_policy == "fail":
        status = "analysis_capped"
    elif analysis_empty:
        status = "analysis_empty"
    elif final_result is None:
        status = "analysis_failed_no_final"
    elif infra:
        status = "infra_error"
    elif final_capped:
        status = "capped"
    elif parsed is None:
        status = "missing"
    elif not legal:
        status = "illegal"
    elif raw_correct:
        status = "correct"
    else:
        status = "wrong_legal"

    path_receipt_ms = None
    path_receipt_ns = final_receipt_ns if final_receipt_ns is not None else analysis_receipt_ns
    if path_receipt_ns is not None:
        path_receipt_ms = round((path_receipt_ns - path_start_ns) / 1_000_000.0, 3)
    final_handoff_from_path_start_ms = (
        round((final_t0_ns - path_start_ns) / 1_000_000.0, 3)
        if final_t0_ns is not None else None
    )
    final_offsets_from_path_start = None
    if final_result and final_result.get("arrival_offsets_ms") is not None \
            and final_handoff_from_path_start_ms is not None:
        final_offsets_from_path_start = [
            round(final_handoff_from_path_start_ms + offset, 3)
            for offset in final_result["arrival_offsets_ms"]
        ]

    analysis_timing = _timing(analysis_result) if analysis_result else None
    final_timing = _timing(final_result) if final_result else None
    if analysis_timing is not None:
        analysis_timing["handoff_to_receipt_ms"] = (
            round((analysis_receipt_ns - path_start_ns) / 1_000_000.0, 3)
            if analysis_receipt_ns is not None else None
        )
    if final_timing is not None:
        final_timing["handoff_to_receipt_ms"] = (
            round((final_receipt_ns - final_t0_ns) / 1_000_000.0, 3)
            if final_receipt_ns is not None and final_t0_ns is not None else None
        )
        final_timing["prefill_plus_first_token_ms"] = final_timing.get("first_content_ms")

    final_first_content_from_path_start_ms = None
    if final_handoff_from_path_start_ms is not None and final_timing is not None \
            and final_timing.get("first_content_ms") is not None:
        final_first_content_from_path_start_ms = round(
            final_handoff_from_path_start_ms + final_timing["first_content_ms"], 3
        )
    path_timing = {
        "analysis_handoff_ms": 0.0 if arm == "cot" else None,
        "analysis_receipt_ms": (
            analysis_timing.get("handoff_to_receipt_ms") if analysis_timing else None
        ),
        "final_handoff_ms": final_handoff_from_path_start_ms,
        "final_first_content_ms": final_first_content_from_path_start_ms,
        "final_receipt_ms": path_receipt_ms,
        "accept_ms": path_receipt_ms if accepted else None,
        "final_prefill_plus_first_token_ms": (
            final_timing.get("prefill_plus_first_token_ms") if final_timing else None
        ),
    }

    final_hashes = payload_hashes(final_payload_obj) if final_payload_obj else {}
    analysis_hashes = payload_hashes(analysis_payload_obj) if analysis_payload_obj else {}
    final_lines = [
        line.strip() for line in final_content.replace("\r", "\n").split("\n")
        if line.strip()
    ]

    return {
        "schema": "rtp-qwen35-constrained-pilot-row-v1",
        "phase": "pilot",
        "case_id": case["id"],
        "pair_index": pair_index,
        "arm_slot": arm_slot,
        "arm": arm,
        "render_mode": render_mode,
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "legal_columns": case["legal_columns"],
        "board_key": case["board_key"],
        "family": case["family"],
        "data_seed": case["data_seed"],
        "board": list(case["board"]),
        "board_prompt": board_prompt,
        "seed": int(seed),
        "temperature": float(TEMPERATURE),
        "analysis_max_tokens": int(analysis_max_tokens) if arm == "cot" else None,
        "final_max_tokens": int(final_max_tokens),
        "analysis_messages": analysis_payload_obj["messages"] if analysis_payload_obj else None,
        "analysis_messages_sha256": analysis_hashes.get("messages_sha256"),
        "analysis_request_sha256": analysis_hashes.get("request_sha256"),
        "analysis_enable_thinking": (
            analysis_payload_obj["chat_template_kwargs"]["enable_thinking"]
            if analysis_payload_obj else None
        ),
        "analysis_grammar": analysis_payload_obj.get("grammar") if analysis_payload_obj else None,
        "analysis_content": analysis_result["content"] if analysis_result else None,
        "analysis_reasoning_content": (
            analysis_result["reasoning_content"] if analysis_result else None
        ),
        "analysis_text": analysis_text if arm == "cot" else None,
        "analysis_timing": analysis_timing,
        "analysis_cap_hit": analysis_capped,
        "analysis_cap_policy": analysis_cap_policy,
        "analysis_profile": analysis_profile,
        "analysis_kind": analysis_kind(analysis_profile) if arm == "cot" else None,
        "analysis_sampling": analysis_sampling(analysis_payload_obj),
        "analysis_temperature": (
            analysis_payload_obj.get("temperature")
            if analysis_payload_obj is not None else None
        ),
        "analysis_cap_guard": (
            "fail-locked" if analysis_profile != DEFAULT_ANALYSIS_PROFILE
            else "policy:" + analysis_cap_policy
        ),
        "analysis_attached_to_final": bool(
            arm == "cot" and final_result is not None and not analysis_capped
        ),
        "analysis_request_payload": copy.deepcopy(analysis_payload_obj),
        "analysis_used_after_cap": bool(
            analysis_capped and analysis_cap_policy == "final" and final_result is not None
        ),
        "analysis_empty": analysis_empty,
        "analysis_infra_error": analysis_error,
        "final_messages": final_payload_obj["messages"] if final_payload_obj else None,
        "final_messages_sha256": final_hashes.get("messages_sha256"),
        "final_request_sha256": final_hashes.get("request_sha256"),
        "final_enable_thinking": (
            final_payload_obj["chat_template_kwargs"]["enable_thinking"]
            if final_payload_obj else None
        ),
        "final_grammar": final_payload_obj.get("grammar") if final_payload_obj else None,
        "final_content": final_content,
        "final_reasoning_content": final_result["reasoning_content"] if final_result else None,
        "final_line": final_lines[-1] if final_lines else None,
        "final_timing": final_timing,
        "final_cap_hit": final_capped,
        "final_infra_error": final_error,
        "parsed_column": parsed,
        "legal": legal,
        "raw_move_correct": raw_correct,
        "accepted_legal": accepted,
        "correct": correct,
        "status": status,
        "path_start_to_receipt_ms": path_receipt_ms,
        "path_start_to_accept_ms": path_receipt_ms if accepted else None,
        "path_timing": path_timing,
        "final_handoff_from_path_start_ms": final_handoff_from_path_start_ms,
        "final_arrival_offsets_from_path_start_ms": final_offsets_from_path_start,
        "analysis_to_final_gap_ms": (
            round(final_handoff_from_path_start_ms
                  - (analysis_timing or {}).get("handoff_to_receipt_ms", 0.0), 3)
            if final_handoff_from_path_start_ms is not None and analysis_timing
            else None
        ),
        "timestamp_utc": utc_now_safe(),
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def _median(values: List[float]):
    return median_or_none([value for value in values if value is not None])


def summarize(rows: List[dict], cases: List[dict]) -> dict:
    case_ids = [case["id"] for case in cases]
    selected = set(case_ids)
    rows = [row for row in rows if row["case_id"] in selected]
    by_case: Dict[str, Dict[str, dict]] = {case_id: {} for case_id in case_ids}
    for row in rows:
        if row["case_id"] in by_case:
            by_case[row["case_id"]][row["arm"]] = row

    arms = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        n = len(subset)
        accepted = [row for row in subset if row["accepted_legal"]]
        arms[arm] = {
            "n": n,
            "correct": sum(1 for row in subset if row["correct"]),
            "correct_rate": round(sum(1 for row in subset if row["correct"]) / n, 6) if n else 0.0,
            "accepted_legal": len(accepted),
            "raw_move_correct": sum(1 for row in subset if row["raw_move_correct"]),
            "capped": sum(1 for row in subset if row["final_cap_hit"]),
            "analysis_capped": sum(1 for row in subset if row["analysis_cap_hit"]),
            "analysis_used_after_cap": sum(
                1 for row in subset if row.get("analysis_used_after_cap")
            ),
            "infra_error": sum(
                1 for row in subset
                if row["analysis_infra_error"] or row["final_infra_error"]
            ),
            "status_counts": {
                status: sum(1 for row in subset if row["status"] == status)
                for status in sorted({row["status"] for row in subset})
            },
            "path_accept_ms_median": _median(
                [row["path_start_to_accept_ms"] for row in accepted]
            ),
            "path_receipt_ms_median": _median(
                [row["path_start_to_receipt_ms"] for row in subset]
            ),
            "final_first_content_ms_median": _median([
                (row["final_timing"] or {}).get("first_content_ms") for row in subset
            ]),
            "final_prefill_plus_first_token_ms_median": _median([
                (row["final_timing"] or {}).get("prefill_plus_first_token_ms")
                for row in subset
            ]),
            "path_final_first_content_ms_median": _median([
                (row.get("path_timing") or {}).get("final_first_content_ms")
                for row in subset
            ]),
            "analysis_to_final_gap_ms_median": _median([
                row["analysis_to_final_gap_ms"] for row in subset
            ]),
            "analysis_receipt_ms_median": _median([
                (row["analysis_timing"] or {}).get("handoff_to_receipt_ms")
                for row in subset
            ]),
        }

    paired = None
    if all(arm in by_case[case_id] for case_id in case_ids for arm in ARMS):
        paired = paired_summary(by_case, case_ids, "cot", "direct")

    return {
        "schema": "rtp-qwen35-constrained-pilot-summary-v1",
        "created_utc": utc_now_safe(),
        "n_cases": len(cases),
        "case_ids": case_ids,
        "arms": arms,
        "paired_cot_vs_direct": paired,
        "timing_note": (
            "cot path_start_to_accept_ms spans analysis generation + analysis "
            "receipt + second handoff + final prefill + final receipt; "
            "final_timing.prefill_plus_first_token_ms is the final handoff to "
            "first constrained content chunk"
        ),
    }


def print_summary(summary: dict) -> None:
    print(f"pilot: {summary['n_cases']} cases, arms={list(ARMS)}")
    for arm in ARMS:
        block = summary["arms"][arm]
        print(
            f"  {arm:6s} correct={block['correct']}/{block['n']} "
            f"accepted={block['accepted_legal']} "
            f"accept_ms_median={block['path_accept_ms_median']} "
            f"status={block['status_counts']}"
        )
    paired = summary.get("paired_cot_vs_direct")
    if paired:
        print(
            f"  paired cot-direct: n={paired['n_pairs']} "
            f"lift_pp={paired['lift_pp']} discordant={paired['discordant_pairs']}"
        )


# ---------------------------------------------------------------------------
# Durable output
# ---------------------------------------------------------------------------
def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def config_core(config: dict) -> dict:
    core = copy.deepcopy(config)
    core.pop("created_utc", None)
    return core


def write_config(out_dir: Path, config: dict) -> Path:
    path = out_dir / "config.json"
    if path.is_file():
        prior = read_json(path)
        if canonical_sha(config_core(prior)) != canonical_sha(config_core(config)):
            raise SystemExit(
                f"{path} differs from the current pilot config; use a fresh --out"
            )
    atomic_write_json(path, config)
    return path


def analysis_profile_spec(profile: str, render_mode: str,
                          analysis_temperature: Optional[float] = None) -> dict:
    """Serializable description of the one analysis request."""
    if profile not in ANALYSIS_PROFILES:
        raise ValueError(f"unknown analysis profile: {profile}")
    if profile == "qwen35-official":
        sampling = official_sampling_with_temperature(analysis_temperature)
        source = QWEN35_SAMPLING_SOURCE
        if analysis_temperature is not None:
            source = (
                QWEN35_SAMPLING_SOURCE + " ; R5 grid: only temperature is "
                "replaced (1.0 or 0.6), the other five sampler fields stay "
                "R4-official"
            )
    elif profile == "qwen35-evidence-scan":
        sampling = evidence_scan_sampling(analysis_temperature)
        source = (
            QWEN35_SAMPLING_SOURCE + " ; R5 grid: only temperature is replaced "
            "(1.0 or 0.6), the other five sampler fields stay R4-official"
        )
    elif profile == "qwen3-instruct-explicit-cot":
        sampling = dict(QWEN3_INSTRUCT_GENERAL_SAMPLING)
        source = QWEN3_INSTRUCT_SAMPLING_SOURCE
    else:
        sampling = {"temperature": float(TEMPERATURE)}
        source = "pilot default (no sampler overrides; seed + temperature only)"
    return {
        "name": profile,
        "kind": analysis_kind(profile),
        "enable_thinking": profile not in ("qwen35-explicit-cot",
                                           "qwen3-instruct-explicit-cot"),
        "sampling": sampling,
        "sampling_source": source,
        "grammar": None,
        "analysis_system": analysis_system_prompt(render_mode, profile),
    }


def build_config(cases: List[dict], handshake: dict, args) -> dict:
    profile_spec = analysis_profile_spec(args.analysis_profile, args.render_mode)
    return {
        "schema": "rtp-qwen35-constrained-pilot-config-v1",
        "created_utc": utc_now_safe(),
        "pilot": "new-only-3-to-6-dev-boards-no-heldout",
        "pilot_script_sha256": file_sha256(Path(__file__).resolve()),
        "imports": {
            "renderer": {
                "path": str(Path(qwen35_windows.__file__).resolve()),
                "sha256": file_sha256(Path(qwen35_windows.__file__).resolve()),
            },
            "stage1_transport": {
                "path": str(Path(stage1_transport.__file__).resolve()),
                "sha256": file_sha256(Path(stage1_transport.__file__).resolve()),
            },
        },
        "arms": list(ARMS),
        "render_mode": args.render_mode,
        "positions": len(cases),
        "case_ids": [case["id"] for case in cases],
        "data_seeds": {case["id"]: case["data_seed"] for case in cases},
        "dev_source": {
            "path": str(SOURCE_DEV.resolve()),
            "sha256": file_sha256(SOURCE_DEV),
            "positions_in_file": DEV_POSITIONS,
        },
        "sampling": {
            "temperature": float(TEMPERATURE),
            "seed": int(args.seed),
            "final_max_tokens": int(FINAL_MAX_TOKENS),
            "analysis_max_tokens": int(args.analysis_max_tokens),
            "analysis_hard_cap": ANALYSIS_HARD_CAP,
            "analysis_cap_policy": args.analysis_cap_policy,
            "analysis_profile": args.analysis_profile,
        },
        "grammar": GBNF_MOVE,
        "analysis": {
            "profile": args.analysis_profile,
            "profile_spec": profile_spec,
            "enable_thinking": profile_spec["enable_thinking"],
            "grammar": None,
            "attachment": "assistant prefill on the final request",
            "cap_guard": (
                "fail-locked"
                if args.analysis_profile != DEFAULT_ANALYSIS_PROFILE
                else "policy:" + args.analysis_cap_policy
            ),
        },
        "final": {
            "enable_thinking": False,
            "grammar": GBNF_MOVE,
            "format": "exactly one line MOVE: <column>",
        },
        "schedule_seed": int(args.schedule_seed),
        "server": critical_server(handshake),
        "server_n_ctx": handshake.get("n_ctx"),
        "server_build_info": handshake.get("build_info"),
    }


# ---------------------------------------------------------------------------
# Smoke: prove grammar on non-thinking /v1/chat without changing the runtime
# ---------------------------------------------------------------------------
def _smoke_payload(model_alias: str, grammar: str, user_text: str) -> dict:
    return {
        "model": model_alias,
        "messages": [
            {"role": "system", "content": "Reply with exactly one line MOVE: <column>."},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.0,
        "max_tokens": FINAL_MAX_TOKENS,
        "seed": int(SAMPLING_SEED),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "grammar": grammar,
    }


def cmd_smoke(args) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        handshake = probe_server(args.base_url, args.bootstrap, timeout_s=args.probe_timeout)
    except TransportError as exc:
        raise SystemExit(f"cannot probe server {args.base_url}: {exc}") from exc
    model_alias = args.model_alias or handshake.get("model_alias") or "default"
    transport = HttpSSETransport(
        handshake.get("base_url") or args.base_url,
        timeout_s=args.timeout,
        model_alias=model_alias,
    )

    forced_payload = _smoke_payload(
        model_alias,
        SMOKE_FORCED_GBNF,
        "The board is empty. Always answer MOVE: 1, even though column 7 is also legal.",
    )
    forced_t0 = time.perf_counter_ns()
    forced_result, forced_error = _consume(
        transport, forced_payload, FINAL_MAX_TOKENS, forced_t0
    )
    forced_receipt_ms = round((time.perf_counter_ns() - forced_t0) / 1_000_000.0, 3)
    forced_content = forced_result.get("content", "")
    forced_ok = forced_content.strip() == "MOVE: 7"

    actual_payload = _smoke_payload(
        model_alias,
        GBNF_MOVE,
        "The board is empty. Legal columns are 1-7. Choose one legal column.",
    )
    actual_t0 = time.perf_counter_ns()
    actual_result, actual_error = _consume(
        transport, actual_payload, FINAL_MAX_TOKENS, actual_t0
    )
    actual_receipt_ms = round((time.perf_counter_ns() - actual_t0) / 1_000_000.0, 3)
    actual_content = actual_result.get("content", "")
    actual_ok = bool(FINAL_MOVE_RE.fullmatch(actual_content.strip()))

    grammar_enforced = bool(
        not forced_error and forced_ok
        and not actual_error and actual_ok
        and not forced_result.get("cap_hit")
        and not actual_result.get("cap_hit")
    )
    thinking_disabled = bool(
        not forced_result.get("reasoning_content")
        and not actual_result.get("reasoning_content")
    )
    report = {
        "schema": "rtp-qwen35-constrained-pilot-smoke-v1",
        "created_utc": utc_now_safe(),
        "base_url": handshake.get("base_url"),
        "model_alias": model_alias,
        "server": handshake,
        "expected_runtime": "stock llama.cpp b9460, /v1/chat/completions, grammar",
        "grammar": GBNF_MOVE,
        "forced_grammar": SMOKE_FORCED_GBNF,
        "forced_prompt": forced_payload["messages"],
        "forced_content": forced_content,
        "forced_reasoning_content": forced_result.get("reasoning_content"),
        "forced_finish_reason": forced_result.get("finish_reason"),
        "forced_cap_hit": bool(forced_result.get("cap_hit")),
        "forced_receipt_ms": forced_receipt_ms,
        "forced_ok": forced_ok,
        "forced_error": forced_error,
        "actual_content": actual_content,
        "actual_reasoning_content": actual_result.get("reasoning_content"),
        "actual_finish_reason": actual_result.get("finish_reason"),
        "actual_cap_hit": bool(actual_result.get("cap_hit")),
        "actual_receipt_ms": actual_receipt_ms,
        "actual_ok": actual_ok,
        "actual_error": actual_error,
        "enable_thinking": False,
        "thinking_disabled": thinking_disabled,
        "grammar_enforced": grammar_enforced,
        "request_sha256": {
            "forced": canonical_sha(forced_payload),
            "actual": canonical_sha(actual_payload),
        },
    }
    path = out_dir / "smoke.json"
    atomic_write_json(path, report)
    print(f"smoke: {path}")
    print(
        f"  forced={forced_content!r} ok={forced_ok} "
        f"actual={actual_content!r} ok={actual_ok} "
        f"thinking_disabled={thinking_disabled} enforced={grammar_enforced}"
    )
    if not grammar_enforced:
        raise SystemExit(
            "grammar smoke failed: the server did not enforce the GBNF on a "
            "non-thinking /v1/chat/completions request; do not run the pilot"
        )
    if not thinking_disabled:
        raise SystemExit(
            "smoke saw reasoning_content with enable_thinking=false; the "
            "non-thinking final path is not available on this server"
        )


def check_smoke(out_dir: Path, handshake: dict) -> dict:
    path = out_dir / "smoke.json"
    if not path.is_file():
        raise SystemExit(
            f"missing {path}; run the smoke step first: "
            "python scripts/phase_g_qwen35_constrained_pilot.py smoke "
            f"--base-url {handshake.get('base_url')} --out {out_dir}"
        )
    smoke = read_json(path)
    if not smoke.get("grammar_enforced"):
        raise SystemExit(f"{path}: grammar_enforced is not true; rerun smoke")
    if not smoke.get("thinking_disabled"):
        raise SystemExit(f"{path}: thinking_disabled is not true; rerun smoke")
    if smoke.get("server", {}).get("base_url") != handshake.get("base_url"):
        raise SystemExit(f"{path}: smoke base_url does not match the current server")
    for key in ("model_alias", "model_path", "n_ctx", "chat_template_sha256"):
        if smoke.get("server", {}).get(key) != handshake.get(key):
            raise SystemExit(f"{path}: smoke server {key} does not match the current server")
    return smoke


# ---------------------------------------------------------------------------
# Pilot run
# ---------------------------------------------------------------------------
def cmd_run(args) -> None:
    if args.analysis_max_tokens < 1:
        raise SystemExit("--analysis-max-tokens must be positive")
    if args.analysis_max_tokens > ANALYSIS_HARD_CAP:
        raise SystemExit(
            f"--analysis-max-tokens {args.analysis_max_tokens} exceeds "
            f"{ANALYSIS_HARD_CAP}; 32768-token analysis needs an explicit user "
            "criterion first"
        )
    if args.analysis_profile != DEFAULT_ANALYSIS_PROFILE \
            and args.analysis_cap_policy != "fail":
        raise SystemExit(
            f"--analysis-profile {args.analysis_profile} requires "
            "--analysis-cap-policy fail; a capped analysis must never be "
            "attached to the shared final"
        )
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = load_dev_cases()
    cases = select_pilot_cases(dev, args.positions)
    try:
        handshake = probe_server(args.base_url, args.bootstrap, timeout_s=args.probe_timeout)
    except TransportError as exc:
        raise SystemExit(f"cannot probe server {args.base_url}: {exc}") from exc
    if not args.skip_smoke_check:
        check_smoke(out_dir, handshake)
    model_alias = args.model_alias or handshake.get("model_alias") or "default"
    config = build_config(cases, handshake, args)
    write_config(out_dir, config)

    n_ctx = handshake.get("n_ctx")
    if isinstance(n_ctx, int) and n_ctx < args.analysis_max_tokens + 2048:
        print(
            f"warning: server n_ctx={n_ctx} may not fit an "
            f"{args.analysis_max_tokens}-token analysis plus the final prefill",
            file=sys.stderr,
        )

    transport = HttpSSETransport(
        handshake.get("base_url") or args.base_url,
        timeout_s=args.timeout,
        model_alias=model_alias,
    )
    schedule = create_schedule(cases, list(ARMS), args.schedule_seed)
    case_map = {case["id"]: case for case in cases}
    runs_path = out_dir / "runs.jsonl"
    existing, recovered = load_jsonl(runs_path)
    done = {(row["case_id"], row["arm"]) for row in existing}
    if existing:
        print(f"resume: {len(existing)} rows already present, {recovered} partial bytes recovered")

    rows = list(existing)
    for item in schedule:
        case = case_map[item["case_id"]]
        for arm_slot, arm in enumerate(item["arm_order"]):
            if (case["id"], arm) in done:
                continue
            row = run_attempt(
                case, arm, transport,
                pair_index=item["pair_index"], arm_slot=arm_slot,
                seed=args.seed, analysis_max_tokens=args.analysis_max_tokens,
                analysis_cap_policy=args.analysis_cap_policy,
                render_mode=args.render_mode,
                analysis_profile=args.analysis_profile,
            )
            append_row(runs_path, row)
            rows.append(row)
            print(
                f"  {row['case_id']} {arm:6s} status={row['status']:18s} "
                f"final={row['final_content']!r} "
                f"accept_ms={row['path_start_to_accept_ms']}"
            )

    summary = summarize(rows, cases)
    atomic_write_json(out_dir / "summary.json", summary)
    print_summary(summary)
    print(f"wrote {runs_path} and {out_dir / 'summary.json'}")


# ---------------------------------------------------------------------------
# CPU-only synthetic self-test (no HTTP transport, no model)
# ---------------------------------------------------------------------------
def _sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"


def _scripted_stream(pieces: List[tuple[str, str]], finish_reason: str,
                     completion_tokens: int, prompt_tokens: int = 200) -> List[tuple[int, bytes]]:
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
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": {"prompt_n": prompt_tokens, "predicted_n": completion_tokens},
    })))
    events.append((int((offset_ms + 1.0) * 1_000_000), b"data: [DONE]\n"))
    return events


class ScriptedTransport:
    """Deterministic stand-in for HttpSSETransport.  Never opens a socket."""

    def __init__(self, scripts: List):
        self.scripts = list(scripts)
        self.index = 0
        self.model_alias = "scripted"
        self.n_ctx = 32768
        self.received: List[dict] = []

    def stream(self, payload: dict, t0_ns: int):
        if self.index >= len(self.scripts):
            raise AssertionError("scripted transport exhausted")
        step = self.scripts[self.index]
        self.index += 1
        self.received.append(copy.deepcopy(payload))
        if isinstance(step, BaseException):
            raise step
        return [(t0_ns + offset, raw) for offset, raw in step]


def synthetic_case() -> dict:
    return {
        "id": "synthetic-001",
        "board": [
            ".......",
            ".......",
            ".......",
            ".......",
            "...O...",
            "...X...",
        ],
        "player": "X",
        "legal_columns": [1, 2, 3, 4, 5, 6, 7],
        "target": 3,
        "kind": "win",
        "data_seed": 1,
        "board_key": "synthetic",
        "family": "synthetic",
    }


def check_selection() -> dict:
    dev = load_dev_cases()
    chosen = select_pilot_cases(dev, PILOT_DEFAULT_POSITIONS)
    assert len(chosen) == PILOT_DEFAULT_POSITIONS
    by_id = {case["id"]: case for case in dev}
    for case in chosen:
        assert by_id[case["id"]] is case, "selection copied a frozen case"
        assert case["data_seed"] == by_id[case["id"]]["data_seed"]
    assert [case["kind"] for case in chosen] == ["win", "block", "win", "block"]
    for n in (3, 5, 6):
        picked = select_pilot_cases(dev, n)
        assert len(picked) == n
        assert len({case["id"] for case in picked}) == n
    return {
        "cases": PILOT_DEFAULT_POSITIONS,
        "kinds": [case["kind"] for case in chosen],
        "ids": [case["id"] for case in chosen],
        "seeds": [case["data_seed"] for case in chosen],
        "same_frozen_objects": True,
    }


def check_prompt_and_payload_identity() -> dict:
    case = synthetic_case()
    boards = {}
    final_settings_by_mode = {}
    for mode in RENDER_MODES:
        board = render_prompt(case, mode)
        boards[mode] = board
        direct = final_payload(
            case, "scripted", 7, None, FINAL_MAX_TOKENS, board, mode
        )
        cot = final_payload(
            case, "scripted", 7, "analysis text", FINAL_MAX_TOKENS, board, mode
        )
        final_settings_by_mode[mode] = final_settings(direct)
        assert_matched_final(direct, cot)
        assert direct["messages"][1]["content"] == board
        assert cot["messages"][1]["content"] == board
        assert cot["messages"][2] == {"role": "assistant", "content": "analysis text"}
        assert direct["grammar"] == GBNF_MOVE == 'root ::= "MOVE: " [1-7]'
        assert direct["chat_template_kwargs"] == {"enable_thinking": False}
        analysis = analysis_payload(case, "scripted", 7, 64, board, mode)
        assert "grammar" not in analysis
        assert analysis["chat_template_kwargs"] == {"enable_thinking": True}
        assert analysis["messages"][1]["content"] == board
        # The renderer must ignore target metadata in both modes.
        flipped = dict(case)
        flipped["target"] = 1
        flipped["kind"] = "block"
        assert render_prompt(flipped, mode) == board
        if mode == "axes":
            assert "lands r" in board and "r4c1" in board
            assert "Raw 4-cell windows" in board
        else:
            assert "never a global column" in board
            assert "Example: X*XX wins for X." in board
            assert "lands r" not in board
            assert not re.search(r"r\d+c\d+", board)
            assert "H " not in board and "D\\" not in board
    # Common final interface: identical settings and grammar in both modes.
    assert final_settings_by_mode["axes"] == final_settings_by_mode["axis-free"]
    assert final_settings_by_mode["axes"]["grammar"] == GBNF_MOVE
    return {
        "same_final_settings": True,
        "same_final_board_per_mode": True,
        "same_final_grammar_across_modes": True,
        "only_analysis_differs": True,
        "analysis_unconstrained": True,
        "target_metadata_ignored": True,
        "axis_free_has_no_global_axes": True,
    }


def check_render_modes_on_dev() -> dict:
    """4 real dev boards: both modes decide identically and share the final GBNF."""
    dev = load_dev_cases()
    picked = select_pilot_cases(dev, PILOT_DEFAULT_POSITIONS)
    for case in picked:
        axes = decide(case, "axes")
        free = decide(case, "axis-free")
        assert axes == free, case["id"]
        assert axes["action"] == case["kind"], case["id"]
        assert axes["choice"] == case["target"], case["id"]
        axes_payload = final_payload(
            case, "scripted", 7, None, FINAL_MAX_TOKENS,
            render_prompt(case, "axes"), "axes",
        )
        free_payload = final_payload(
            case, "scripted", 7, None, FINAL_MAX_TOKENS,
            render_prompt(case, "axis-free"), "axis-free",
        )
        assert final_settings(axes_payload) == final_settings(free_payload)
        assert axes_payload["grammar"] == free_payload["grammar"] == GBNF_MOVE
        assert axes_payload["messages"][1]["content"] == render_prompt(case, "axes")
        assert free_payload["messages"][1]["content"] == render_prompt(case, "axis-free")
        assert axes_payload["messages"][0] == {"role": "system", "content": FINAL_SYSTEM}
        assert free_payload["messages"][0] == {
            "role": "system", "content": AXIS_FREE_FINAL_SYSTEM
        }
    return {
        "boards": len(picked),
        "identical_decisions": True,
        "identical_final_settings": True,
        "common_final_gbnf": True,
        "targets_match": True,
    }


def check_axis_free_scripted_paths() -> dict:
    case = synthetic_case()
    transport = ScriptedTransport([
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),          # direct
        _scripted_stream([("r", "X*XX wins. READY")], "stop", 8),  # cot analysis
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),          # cot final
    ])
    direct = run_attempt(
        case, "direct", transport, pair_index=0, arm_slot=0, seed=7,
        render_mode="axis-free",
    )
    cot = run_attempt(
        case, "cot", transport, pair_index=0, arm_slot=1, seed=7,
        render_mode="axis-free",
    )
    expected = render_prompt(case, "axis-free")
    assert direct["render_mode"] == cot["render_mode"] == "axis-free"
    assert direct["board_prompt"] == cot["board_prompt"] == expected
    assert "lands r" not in expected and not re.search(r"r\d+c\d+", expected)
    assert direct["final_grammar"] == cot["final_grammar"] == GBNF_MOVE
    assert cot["analysis_text"] == "X*XX wins. READY"
    assert cot["final_messages"][2]["content"] == "X*XX wins. READY"
    assert direct["status"] == "correct" and cot["status"] == "correct"
    assert cot["path_start_to_accept_ms"] is not None
    assert transport.received[0]["messages"][0]["content"] == AXIS_FREE_FINAL_SYSTEM
    assert transport.received[1]["messages"][0]["content"] == AXIS_FREE_ANALYSIS_SYSTEM
    assert "grammar" not in transport.received[1]
    assert transport.received[2]["grammar"] == GBNF_MOVE
    return {
        "same_board_both_arms": True,
        "axis_free_prompt": True,
        "analysis_ends_ready": True,
        "common_final_gbnf": True,
        "scripted_correct": True,
    }


def check_grammar_parser() -> dict:
    assert GBNF_MOVE == 'root ::= "MOVE: " [1-7]'
    for column in range(1, 8):
        assert FINAL_MOVE_RE.fullmatch(f"MOVE: {column}")
        assert parse_stage1_move(f"MOVE: {column}") == column
    for bad in ("MOVE: 0", "MOVE: 8", "MOVE:3", "move: 3", "MOVE: 3\n",
                "MOVE: 3.", "I choose 3", "", "MOVE: 3\nMOVE: 4"):
        assert not FINAL_MOVE_RE.fullmatch(bad)
    assert parse_stage1_move("MOVE:3") == 3  # stage parser is deliberately lenient
    return {"columns_1_to_7": True, "strict_grammar_regex": True}


def check_scripted_paths() -> dict:
    case = synthetic_case()
    scripts = [
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),                    # direct
        _scripted_stream([("r", "Column 3 wins. ")], "stop", 12),            # cot analysis
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),                    # cot final
        _scripted_stream([("c", "MOVE: 3")], "length", FINAL_MAX_TOKENS),    # capped
        _scripted_stream([("r", "long analysis")], "length", 8),             # analysis capped
        TransportError("scripted connection drop"),                          # infra
        _scripted_stream([("r", "")], "stop", 0),                            # empty analysis
        _scripted_stream([("c", "MOVE: 1")], "stop", 3),                    # wrong legal
        _scripted_stream([("c", "I cannot decide.")], "stop", 4),           # missing
    ]
    transport = ScriptedTransport(scripts)
    direct = run_attempt(case, "direct", transport, pair_index=0, arm_slot=0, seed=7)
    cot = run_attempt(case, "cot", transport, pair_index=0, arm_slot=1, seed=7)
    capped = run_attempt(case, "direct", transport, pair_index=1, arm_slot=0, seed=7)
    analysis_capped = run_attempt(case, "cot", transport, pair_index=2, arm_slot=0, seed=7)
    infra = run_attempt(case, "direct", transport, pair_index=3, arm_slot=0, seed=7)
    empty = run_attempt(case, "cot", transport, pair_index=4, arm_slot=0, seed=7)
    wrong = run_attempt(case, "direct", transport, pair_index=5, arm_slot=0, seed=7)
    missing = run_attempt(case, "direct", transport, pair_index=6, arm_slot=0, seed=7)

    assert len(transport.received) == 9
    assert direct["status"] == "correct" and direct["correct"] is True
    assert direct["final_grammar"] == GBNF_MOVE
    assert direct["final_enable_thinking"] is False
    assert direct["final_content"] == "MOVE: 3"
    assert direct["analysis_messages"] is None
    assert direct["path_start_to_accept_ms"] is not None

    assert cot["status"] == "correct" and cot["correct"] is True
    assert cot["analysis_content"] is not None
    assert cot["analysis_text"] == "Column 3 wins."
    assert cot["final_messages"][2]["content"] == "Column 3 wins."
    assert cot["path_start_to_accept_ms"] is not None
    assert cot["path_start_to_receipt_ms"] == cot["path_start_to_accept_ms"]
    assert cot["final_handoff_from_path_start_ms"] is not None
    assert cot["analysis_to_final_gap_ms"] is not None

    assert capped["status"] == "capped" and capped["correct"] is False
    assert capped["final_cap_hit"] is True
    assert capped["path_start_to_accept_ms"] is None
    assert analysis_capped["status"] == "analysis_capped"
    assert analysis_capped["final_messages"] is None
    assert analysis_capped["path_start_to_receipt_ms"] is not None
    assert analysis_capped["path_timing"]["final_handoff_ms"] is None
    assert infra["status"] == "infra_error" and infra["final_content"] == ""
    assert infra["path_start_to_receipt_ms"] is not None
    assert empty["status"] == "analysis_empty" and empty["final_messages"] is None
    assert empty["path_start_to_receipt_ms"] is not None
    assert wrong["status"] == "wrong_legal" and wrong["accepted_legal"] is True
    assert wrong["correct"] is False
    assert missing["status"] == "missing" and missing["accepted_legal"] is False
    assert direct["path_timing"]["accept_ms"] == direct["path_start_to_accept_ms"]
    assert cot["path_timing"]["analysis_receipt_ms"] is not None
    assert cot["path_timing"]["final_prefill_plus_first_token_ms"] is not None
    assert cot["path_timing"]["final_first_content_ms"] >= cot["path_timing"]["final_handoff_ms"]

    # The analysis request must be unconstrained and the final request constrained.
    cot_requests = [payload for payload in transport.received[1:3]]
    assert "grammar" not in cot_requests[0]
    assert cot_requests[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert cot_requests[1]["grammar"] == GBNF_MOVE
    assert cot_requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert cot_requests[1]["messages"][1] == direct["final_messages"][1]
    assert cot_requests[1]["messages"][2]["content"] == "Column 3 wins."

    return {
        "direct_one_request": True,
        "cot_two_requests": True,
        "analysis_unconstrained": True,
        "final_constrained": True,
        "cap_fails": True,
        "analysis_cap_fails": True,
        "infra_fails": True,
        "empty_analysis_fails": True,
        "wrong_legal_and_missing_retained": True,
        "raw_final_and_analysis_logged": True,
        "path_timing_recorded": True,
    }


def check_capped_analysis_final_policy() -> dict:
    case = synthetic_case()
    transport = ScriptedTransport([
        _scripted_stream([("r", "long analysis")], "length", 8),   # capped analysis
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),            # shared final
    ])
    row = run_attempt(
        case, "cot", transport, pair_index=0, arm_slot=0, seed=7,
        analysis_cap_policy="final",
    )
    assert len(transport.received) == 2
    assert row["analysis_cap_hit"] is True
    assert row["analysis_cap_policy"] == "final"
    assert row["analysis_used_after_cap"] is True
    assert row["analysis_empty"] is False
    assert row["analysis_timing"]["finish_reason"] == "length"
    assert row["final_messages"][2] == {"role": "assistant", "content": "long analysis"}
    assert row["final_grammar"] == GBNF_MOVE
    assert row["final_enable_thinking"] is False
    assert row["status"] == "correct" and row["correct"] is True
    assert row["accepted_legal"] is True
    assert transport.received[1]["grammar"] == GBNF_MOVE
    return {
        "capped_analysis_retained": True,
        "shared_final_still_sent": True,
        "final_constraint_unchanged": True,
    }


def check_timing_shape() -> dict:
    case = synthetic_case()
    transport = ScriptedTransport([
        _scripted_stream([("r", "analysis")], "stop", 5),
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),
    ])
    row = run_attempt(case, "cot", transport, pair_index=0, arm_slot=0, seed=7)
    assert row["analysis_timing"]["handoff_to_receipt_ms"] is not None
    assert row["final_timing"]["handoff_to_receipt_ms"] is not None
    assert row["final_timing"]["prefill_plus_first_token_ms"] is not None
    assert row["path_start_to_receipt_ms"] >= row["final_handoff_from_path_start_ms"]
    assert row["final_arrival_offsets_from_path_start_ms"][0] >= \
        row["final_handoff_from_path_start_ms"]
    assert row["path_timing"]["analysis_receipt_ms"] is not None
    assert row["path_timing"]["final_receipt_ms"] == row["path_start_to_accept_ms"]
    return {
        "analysis_receipt": True,
        "final_receipt": True,
        "final_prefill_plus_first_token": True,
        "path_offsets_monotonic": True,
    }


def check_analysis_profiles() -> dict:
    """Default, official, and explicit-CoT analysis request checks."""
    case = synthetic_case()
    base_keys = {
        "model", "messages", "temperature", "max_tokens", "seed", "stream",
        "stream_options", "chat_template_kwargs",
    }
    for mode in RENDER_MODES:
        board = render_prompt(case, mode)
        base = analysis_payload(case, "scripted", 7, 64, board, mode)
        assert set(base) == base_keys
        assert base == {
            "model": "scripted",
            "messages": [
                {"role": "system", "content": analysis_system_prompt(
                    mode, DEFAULT_ANALYSIS_PROFILE
                )},
                {"role": "user", "content": board},
            ],
            "temperature": float(TEMPERATURE),
            "max_tokens": 64,
            "seed": 7,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }

        official = analysis_payload(
            case, "scripted", 7, 64, board, mode,
            analysis_profile="qwen35-official",
        )
        assert official["temperature"] == 1.0
        assert official["top_p"] == 0.95
        assert official["top_k"] == 20
        assert official["min_p"] == 0.0
        assert official["presence_penalty"] == 1.5
        assert official["repeat_penalty"] == 1.0
        assert "repetition_penalty" not in official
        assert official["chat_template_kwargs"] == {"enable_thinking": True}
        assert "grammar" not in official
        assert official["max_tokens"] == 64
        assert official["messages"] == analysis_messages(
            board, mode, "qwen35-official"
        )

        explicit = analysis_payload(
            case, "scripted", 7, 64, board, mode,
            analysis_profile="qwen35-explicit-cot",
        )
        assert set(explicit) == base_keys
        assert explicit["chat_template_kwargs"] == {"enable_thinking": False}
        assert explicit["messages"][0]["content"] == EXPLICIT_COT_ANALYSIS_SYSTEM
        assert explicit["messages"][1]["content"] == board
        assert "grammar" not in explicit
        assert explicit["max_tokens"] == 64
        assert explicit["temperature"] == float(TEMPERATURE)
        assert "Reason freely" in EXPLICIT_COT_ANALYSIS_SYSTEM
        assert "Any number of lines" in EXPLICIT_COT_ANALYSIS_SYSTEM
        assert "READY" not in EXPLICIT_COT_ANALYSIS_SYSTEM
        assert "WIN <column>" not in EXPLICIT_COT_ANALYSIS_SYSTEM
        assert "Do not write reasoning" not in EXPLICIT_COT_ANALYSIS_SYSTEM
        assert analysis_kind("qwen35-explicit-cot") == "explicit-cot"
        assert analysis_kind("qwen35-official") == "native-thinking"

        direct = final_payload(
            case, "scripted", 7, None, FINAL_MAX_TOKENS, board, mode
        )
        cot = final_payload(
            case, "scripted", 7, "analysis", FINAL_MAX_TOKENS, board, mode
        )
        assert_matched_final(direct, cot)

    official_spec = analysis_profile_spec("qwen35-official", "axis-free")
    assert official_spec["kind"] == "native-thinking"
    assert official_spec["sampling"] == QWEN35_OFFICIAL_THINKING_SAMPLING
    assert official_spec["enable_thinking"] is True
    assert official_spec["grammar"] is None
    explicit_spec = analysis_profile_spec("qwen35-explicit-cot", "axis-free")
    assert explicit_spec["kind"] == "explicit-cot"
    assert explicit_spec["enable_thinking"] is False
    assert explicit_spec["analysis_system"] == EXPLICIT_COT_ANALYSIS_SYSTEM
    assert explicit_spec["sampling"] == {"temperature": float(TEMPERATURE)}

    # Both opt-in profiles lock the analysis cap guard to "fail".
    for profile in ("qwen35-official", "qwen35-explicit-cot"):
        empty_transport = ScriptedTransport([])
        try:
            run_attempt(
                case, "cot", empty_transport, pair_index=0, arm_slot=0, seed=7,
                analysis_profile=profile, analysis_cap_policy="final",
            )
        except ValueError as exc:
            assert "requires analysis cap policy 'fail'" in str(exc)
        else:
            raise AssertionError(f"{profile} did not lock the analysis cap")
        assert empty_transport.index == 0

    # A capped analysis fails before the shared final, for either profile.
    for profile, kind in (
        ("qwen35-official", "native-thinking"),
        ("qwen35-explicit-cot", "explicit-cot"),
    ):
        capped_transport = ScriptedTransport([
            _scripted_stream([("r", "loop analysis")], "length", 8),
        ])
        capped = run_attempt(
            case, "cot", capped_transport, pair_index=0, arm_slot=0, seed=7,
            analysis_profile=profile,
        )
        assert capped["status"] == "analysis_capped"
        assert capped["analysis_cap_hit"] is True
        assert capped["analysis_cap_guard"] == "fail-locked"
        assert capped["analysis_kind"] == kind
        assert capped["analysis_attached_to_final"] is False
        assert capped["final_messages"] is None
        assert capped["path_timing"]["final_handoff_ms"] is None
        assert len(capped_transport.received) == 1
        if profile == "qwen35-official":
            assert capped["analysis_sampling"] == QWEN35_OFFICIAL_THINKING_SAMPLING
            assert capped["analysis_request_payload"]["presence_penalty"] == 1.5
            assert capped["analysis_request_payload"]["repeat_penalty"] == 1.0
            assert capped_transport.received[0]["top_k"] == 20

    # Successful official and explicit paths keep the final shared.
    explicit_text = (
        "I check column 3: X*XX completes four.\n"
        "The opponent threat elsewhere is slower, so I stop."
    )
    transport = ScriptedTransport([
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),              # direct
        _scripted_stream([("r", "X*XX wins. READY")], "stop", 8),      # official
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),              # final
        _scripted_stream([("c", explicit_text)], "stop", 24),          # explicit
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),              # final
    ])
    direct = run_attempt(
        case, "direct", transport, pair_index=0, arm_slot=0, seed=7,
        analysis_profile="qwen35-official",
    )
    cot = run_attempt(
        case, "cot", transport, pair_index=0, arm_slot=1, seed=7,
        analysis_profile="qwen35-official",
    )
    explicit = run_attempt(
        case, "cot", transport, pair_index=1, arm_slot=0, seed=7,
        analysis_profile="qwen35-explicit-cot",
    )
    assert direct["status"] == "correct"
    assert cot["status"] == "correct"
    assert explicit["status"] == "correct"
    assert cot["analysis_kind"] == "native-thinking"
    assert explicit["analysis_kind"] == "explicit-cot"
    assert cot["analysis_attached_to_final"] is True
    assert explicit["analysis_attached_to_final"] is True
    assert cot["analysis_sampling"] == QWEN35_OFFICIAL_THINKING_SAMPLING
    assert explicit["analysis_sampling"] == {"temperature": float(TEMPERATURE)}
    assert len(transport.received) == 5
    assert "grammar" not in transport.received[1]
    assert transport.received[1]["presence_penalty"] == 1.5
    assert transport.received[1]["repeat_penalty"] == 1.0
    assert transport.received[2]["grammar"] == GBNF_MOVE
    assert transport.received[2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert transport.received[2]["messages"][1] == direct["final_messages"][1]
    assert final_settings(transport.received[2]) == final_settings(transport.received[0])

    assert explicit["analysis_text"] == explicit_text
    assert set(transport.received[3]) == base_keys
    assert transport.received[3]["chat_template_kwargs"] == {"enable_thinking": False}
    assert transport.received[3]["max_tokens"] == ANALYSIS_MAX_TOKENS
    assert "grammar" not in transport.received[3]
    assert transport.received[4]["messages"][2]["content"] == explicit_text
    assert transport.received[4]["grammar"] == GBNF_MOVE
    assert transport.received[4]["chat_template_kwargs"] == {"enable_thinking": False}
    assert explicit["analysis_cap_guard"] == "fail-locked"
    return {
        "default_payload_exact": True,
        "official_sampler_exact": True,
        "official_keys_are_b9460": True,
        "explicit_cot_thinking_disabled": True,
        "explicit_cot_free_text_no_tag": True,
        "analysis_kinds_labeled": True,
        "analysis_never_grammar": True,
        "final_shared_by_all_profiles": True,
        "cap_guard_locked_fail": True,
        "capped_analysis_no_final": True,
        "uncapped_analysis_attached": True,
        "analysis_payload_logged": True,
    }


def check_evidence_scan_profile() -> dict:
    """R5 evidence-scan profile: new prompt only, R4 sampler otherwise."""
    case = synthetic_case()
    board = render_prompt(case, "axis-free")
    for temperature in EVIDENCE_SCAN_TEMPERATURES:
        payload = analysis_payload(
            case, "scripted", 7, ANALYSIS_MAX_TOKENS, board, "axis-free",
            analysis_profile="qwen35-evidence-scan",
            analysis_temperature=temperature,
        )
        assert payload["messages"] == [
            {"role": "system", "content": EVIDENCE_SCAN_ANALYSIS_SYSTEM},
            {"role": "user", "content": board},
        ]
        assert payload["temperature"] == temperature
        assert payload["top_p"] == 0.95
        assert payload["top_k"] == 20
        assert payload["min_p"] == 0.0
        assert payload["presence_penalty"] == 1.5
        assert payload["repeat_penalty"] == 1.0
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert "grammar" not in payload
        assert payload["max_tokens"] == ANALYSIS_MAX_TOKENS
        assert payload["seed"] == 7
        spec = analysis_profile_spec(
            "qwen35-evidence-scan", "axis-free", temperature
        )
        assert spec["kind"] == "native-thinking"
        assert spec["enable_thinking"] is True
        assert spec["grammar"] is None
        assert spec["sampling"] == evidence_scan_sampling(temperature)
        assert spec["analysis_system"] == EVIDENCE_SCAN_ANALYSIS_SYSTEM
        # No oracle/answer field, no target leak, no stop marker, no grammar.
        text = EVIDENCE_SCAN_ANALYSIS_SYSTEM
        for banned in ("target", "correct column", "answer", "READY",
                       "MOVE:", "root ::="):
            assert banned not in text, banned
        assert "three of your discs plus *" in text
        assert "three opponent discs plus *" in text
        assert "one closing sentence" in text
        assert "stop naturally" in text

    # The new parameter must not move the historical or R4 payloads.
    for profile in (DEFAULT_ANALYSIS_PROFILE, "qwen35-official"):
        base = analysis_payload(case, "scripted", 7, 64, board, "axis-free",
                                analysis_profile=profile)
        same = analysis_payload(case, "scripted", 7, 64, board, "axis-free",
                                analysis_profile=profile,
                                analysis_temperature=None)
        assert base == same
        assert analysis_system_prompt(
            "axis-free", profile
        ) == analysis_profile_spec(profile, "axis-free")["analysis_system"]
    assert analysis_system_prompt("axis-free", "qwen35-official") == \
        AXIS_FREE_ANALYSIS_SYSTEM

    # Cap policy stays fail-locked, and a capped analysis sends no final.
    capped_transport = ScriptedTransport([
        _scripted_stream([("r", "loop analysis")], "length", ANALYSIS_MAX_TOKENS),
    ])
    capped = run_attempt(
        case, "cot", capped_transport, pair_index=0, arm_slot=0, seed=7,
        analysis_profile="qwen35-evidence-scan",
        analysis_temperature=1.0,
    )
    assert capped["status"] == "analysis_capped"
    assert capped["analysis_temperature"] == 1.0
    assert capped["analysis_sampling"]["temperature"] == 1.0
    assert capped["analysis_cap_guard"] == "fail-locked"
    assert capped["final_messages"] is None
    assert len(capped_transport.received) == 1

    # The final request is identical to the direct final except the analysis.
    transport = ScriptedTransport([
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),
        _scripted_stream([("r", "column 3, X*XX")], "stop", 8),
        _scripted_stream([("c", "MOVE: 3")], "stop", 3),
    ])
    direct = run_attempt(case, "direct", transport, pair_index=0, arm_slot=0,
                         seed=7, render_mode="axis-free")
    cot = run_attempt(case, "cot", transport, pair_index=0, arm_slot=1,
                      seed=7, render_mode="axis-free",
                      analysis_profile="qwen35-evidence-scan",
                      analysis_temperature=1.0)
    assert direct["correct"] and cot["correct"]
    assert final_settings(transport.received[0]) == final_settings(
        transport.received[2]
    )
    assert transport.received[0]["messages"] == transport.received[2]["messages"][:2]
    assert transport.received[2]["messages"][2]["content"] == "column 3, X*XX"
    return {
        "evidence_prompt_exact": True,
        "grid_temperatures_only": True,
        "r4_sampler_otherwise": True,
        "historical_payload_unchanged": True,
        "official_prompt_verbatim": True,
        "no_oracle_or_answer_field": True,
        "no_marker_or_grammar": True,
        "cap_fail_locked": True,
        "final_shared_except_analysis": True,
    }


def cmd_selftest(args) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {
        "selection": check_selection(),
        "prompt_and_payload_identity": check_prompt_and_payload_identity(),
        "render_modes_on_dev": check_render_modes_on_dev(),
        "grammar_parser": check_grammar_parser(),
        "scripted_paths": check_scripted_paths(),
        "axis_free_scripted_paths": check_axis_free_scripted_paths(),
        "capped_analysis_final_policy": check_capped_analysis_final_policy(),
        "timing_shape": check_timing_shape(),
        "analysis_profiles": check_analysis_profiles(),
        "evidence_scan_profile": check_evidence_scan_profile(),
    }
    report = {
        "schema": "rtp-qwen35-constrained-pilot-selftest-v1",
        "created_utc": utc_now_safe(),
        "network": "disabled: scripted SSE only; no HttpSSETransport, no probe_server",
        "checks": checks,
    }
    atomic_write_json(out_dir / "selftest.json", report)
    print(f"selftest: {out_dir / 'selftest.json'}")
    for name in checks:
        print(f"  {name}: pass")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired direct vs CoT pilot with a GBNF-constrained final answer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    selftest = sub.add_parser("selftest", help="CPU-only scripted checks")
    selftest.add_argument("--out", type=Path, default=DEFAULT_SELFTEST_OUT)
    selftest.set_defaults(func=cmd_selftest)

    smoke = sub.add_parser("smoke", help="prove grammar on the running server")
    smoke.add_argument("--base-url", default=DEFAULT_SERVER)
    smoke.add_argument("--bootstrap", type=Path, default=None)
    smoke.add_argument("--model-alias", default=None)
    smoke.add_argument("--timeout", type=float, default=120.0)
    smoke.add_argument("--probe-timeout", type=float, default=30.0)
    smoke.add_argument("--out", type=Path, default=DEFAULT_OUT)
    smoke.set_defaults(func=cmd_smoke)

    run = sub.add_parser("run", help="run the 3-6 board paired pilot")
    run.add_argument("--base-url", default=DEFAULT_SERVER)
    run.add_argument("--bootstrap", type=Path, default=None)
    run.add_argument("--model-alias", default=None)
    run.add_argument("--timeout", type=float, default=1800.0)
    run.add_argument("--probe-timeout", type=float, default=30.0)
    run.add_argument("--positions", type=int, default=PILOT_DEFAULT_POSITIONS,
                     choices=range(PILOT_MIN_POSITIONS, PILOT_MAX_POSITIONS + 1))
    run.add_argument("--seed", type=int, default=SAMPLING_SEED)
    run.add_argument("--schedule-seed", type=int, default=SCHEDULE_SEED)
    run.add_argument("--analysis-max-tokens", type=int, default=ANALYSIS_MAX_TOKENS)
    run.add_argument("--render-mode", choices=RENDER_MODES,
                     default=DEFAULT_RENDER_MODE,
                     help="axes: historical anchors/labels (default); "
                          "axis-free: legal column number plus compact 4-glyph "
                          "windows only")
    run.add_argument("--analysis-profile", choices=ANALYSIS_PROFILES,
                     default=DEFAULT_ANALYSIS_PROFILE,
                     help="pilot-default: historical analysis payload (default); "
                          "qwen35-official: official Qwen3.5 general thinking "
                          "sampler on native analysis only; qwen35-explicit-cot: "
                          "free-text explicit reasoning with thinking disabled")
    run.add_argument("--analysis-cap-policy", choices=ANALYSIS_CAP_POLICIES,
                     default="fail",
                     help="fail: a capped analysis sends no final (default); "
                          "final: record the cap but still send the shared "
                          "final (pilot-default only)")
    run.add_argument("--skip-smoke-check", action="store_true",
                     help="debug only: do not require a matching smoke.json")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
