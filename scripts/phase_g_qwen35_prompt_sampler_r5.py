"""R5 four-board 2x2 screening: analysis prompt x analysis temperature.

Scope (confirmed by the operator, this board set only)
------------------------------------------------------
* Four Connect Four boards from the frozen 28-board dev file: two ``win`` and
  two ``block`` boards.  The four R4-debugged boards are excluded
  (``g-win-00-01``, ``g-win-00-02``, ``g-blo-00-01``, ``g-blo-00-02``), so no
  R4 analysis is reused or mixed into the new rows.
* A strict 2x2 over the *analysis* request only:

      prompt:      old  = the verbatim R4 ``axis-free`` analysis system text
                          (``AXIS_FREE_ANALYSIS_SYSTEM`` from the pilot)
                   new  = ``qwen35-evidence-scan`` single-pass evidence prompt
      temperature: 1.0 or 0.6

  Every other sampler field is pinned to R4 ``qwen35-official``: top_p 0.95,
  top_k 20, min_p 0.0, presence_penalty 1.5, repeat_penalty 1.0.
* Both arms (``direct`` and ``cot``) keep the original R4 final request:
  enable_thinking=false, grammar ``root ::= "MOVE: " [1-7]``, max_tokens 16,
  temperature 0.0, the same seed, and the same axis-free raw window prompt.
  The only difference between a direct final and the paired CoT final is the
  attached assistant analysis.
* The analysis is unconstrained: no grammar, no forced truncation, no special
  end marker, natural EOS allowed.  A capped analysis (8192 tokens,
  finish_reason=length) is a strict failure and the final request is not sent.
  There is no experiment wall-clock deadline; --timeout is transport only.
* R4 saved rows are read only for two pre-run payload comparisons; they are
  never part of the new result rows.

Commands
--------
    python scripts/phase_g_qwen35_prompt_sampler_r5.py selftest --out <root>
    python scripts/phase_g_qwen35_prompt_sampler_r5.py plan     --out <root>
    python scripts/phase_g_qwen35_prompt_sampler_r5.py run      --base-url ... --out <root>

``selftest`` is CPU-only and deterministic.  ``plan`` writes ``run_plan.json``
and ``payload_check.json`` and asserts that no inference has happened yet.
``run`` refuses to start without an existing plan and a matching smoke record.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_g_qwen35_constrained_pilot as pilot  # noqa: E402
from phase_g_free_cot_gate import (  # noqa: E402
    atomic_write_json,
    create_schedule,
    load_jsonl,
    median_or_none,
    paired_summary,
)
from phase_g_four_in_a_row_untimed_eval import file_sha256  # noqa: E402
from phase_g_qwen35_native_thinking_stage1 import (  # noqa: E402
    HttpSSETransport,
    TransportError,
    canonical_sha,
    probe_server,
    read_json,
    utc_now_safe,
)
from phase_g_qwen35_windows import render_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    ROOT / "artifacts/research/phase-g/qwen35-prompt-sampler-r5-20261130"
)
DEV_PATH = (
    ROOT
    / "artifacts/research/phase-g/free-cot-deadline-gate/dataset/positions-dev.json"
)
R4_DIR = (
    ROOT
    / "artifacts/research/phase-g/qwen35-constrained-pilot-r4-official-20261130"
)
ARMS = ("direct", "cot")
RENDER_MODE = "axis-free"
ANALYSIS_MAX_TOKENS = pilot.ANALYSIS_MAX_TOKENS  # 8192, fail on cap
FINAL_MAX_TOKENS = pilot.FINAL_MAX_TOKENS
SEED = pilot.SAMPLING_SEED
SCHEDULE_SEED = pilot.SCHEDULE_SEED
N_WIN = 2
N_BLOCK = 2
R4_DEBUGGED_IDS = (
    "g-win-00-01",
    "g-win-00-02",
    "g-blo-00-01",
    "g-blo-00-02",
)

# Execution order: the operator's priority cell first, then the same-prompt /
# same-temperature comparison partner, then the remaining two.
CELLS = (
    {"name": "new-t1.0", "prompt": "evidence-scan", "temperature": 1.0},
    {"name": "old-t1.0", "prompt": "official", "temperature": 1.0},
    {"name": "new-t0.6", "prompt": "evidence-scan", "temperature": 0.6},
    {"name": "old-t0.6", "prompt": "official", "temperature": 0.6},
)


# ---------------------------------------------------------------------------
# Deterministic board lock
# ---------------------------------------------------------------------------
def load_dev_cases() -> List[dict]:
    dev = read_json(DEV_PATH)
    if len(dev) != pilot.DEV_POSITIONS:
        raise SystemExit(f"expected 28 dev boards, got {len(dev)}")
    return dev


def select_r5_cases(dev: List[dict]) -> List[dict]:
    """First two non-R4 win boards and first two non-R4 block boards.

    File order is the only input, so the choice is deterministic.  The
    interleave is win, block, win, block in R4's schedule style; the board
    objects themselves are the frozen dicts (id, data_seed, board untouched).
    """
    by_kind = {}
    for kind in ("win", "block"):
        picks = [
            case for case in dev
            if case["kind"] == kind and case["id"] not in R4_DEBUGGED_IDS
        ]
        need = N_WIN if kind == "win" else N_BLOCK
        if len(picks) < need:
            raise SystemExit(f"dev file has fewer than {need} unused {kind} boards")
        by_kind[kind] = picks[:need]
    selected = []
    for index in range(max(N_WIN, N_BLOCK)):
        if index < len(by_kind["win"]):
            selected.append(by_kind["win"][index])
        if index < len(by_kind["block"]):
            selected.append(by_kind["block"][index])
    ids = [case["id"] for case in selected]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate case id in R5 selection")
    for case in selected:
        if case["id"] in R4_DEBUGGED_IDS:
            raise SystemExit(f"R4-debugged board selected: {case['id']}")
    return selected


def cell_profile(cell: dict) -> str:
    return (
        "qwen35-evidence-scan"
        if cell["prompt"] == "evidence-scan"
        else "qwen35-official"
    )


def cell_dir(out_dir: Path, cell: dict) -> Path:
    return out_dir / "cells" / cell["name"]


def analysis_prompt_text(cell: dict) -> str:
    return pilot.analysis_system_prompt(RENDER_MODE, cell_profile(cell))


# ---------------------------------------------------------------------------
# Payload construction (only these two functions touch request fields)
# ---------------------------------------------------------------------------
def build_analysis_payload(case: dict, cell: dict, model_alias: str,
                           board_prompt: Optional[str] = None) -> dict:
    return pilot.analysis_payload(
        case, model_alias, SEED, ANALYSIS_MAX_TOKENS, board_prompt,
        render_mode=RENDER_MODE,
        analysis_profile=cell_profile(cell),
        analysis_temperature=cell["temperature"],
    )


def build_final_payload(case: dict, model_alias: str,
                        analysis: Optional[str] = None,
                        board_prompt: Optional[str] = None) -> dict:
    return pilot.final_payload(
        case, model_alias, SEED, analysis, FINAL_MAX_TOKENS, board_prompt,
        render_mode=RENDER_MODE,
    )


def payload_core(payload: dict) -> dict:
    """Everything that must match across cells for the shared final."""
    return pilot.final_settings(payload)


# ---------------------------------------------------------------------------
# Pre-run payload invariance checks
# ---------------------------------------------------------------------------
def compare_cell_analysis_payloads(cases: List[dict], alias: str) -> dict:
    """Across the 2x2, only the analysis prompt and temperature may differ."""
    per_cell = {}
    for cell in CELLS:
        per_cell[cell["name"]] = [
            build_analysis_payload(case, cell, alias) for case in cases
        ]
    names = [cell["name"] for cell in CELLS]
    base = per_cell[names[0]]
    pairwise_checks = 0
    for name in names[1:]:
        for index, (left, right) in enumerate(zip(base, per_cell[name])):
            pairwise_checks += 1
            left_keys = set(left)
            right_keys = set(right)
            if left_keys != right_keys:
                raise SystemExit(
                    f"analysis payload keys differ at board {index} "
                    f"{names[0]} vs {name}"
                )
            diff = sorted(
                key for key in left
                if canonical_sha(left[key]) != canonical_sha(right[key])
            )
            if diff and not set(diff) <= {"messages", "temperature"}:
                raise SystemExit(
                    f"analysis payload differs beyond prompt/temperature at "
                    f"board {index}: {diff}"
                )
    # Every cell must use the R4 sampler except temperature.
    for cell in CELLS:
        for index, payload in enumerate(per_cell[cell["name"]]):
            expected = dict(pilot.QWEN35_OFFICIAL_THINKING_SAMPLING)
            expected["temperature"] = cell["temperature"]
            for key in pilot.ANALYSIS_SAMPLING_KEYS:
                if payload[key] != expected[key]:
                    raise SystemExit(
                        f"{cell['name']} board {index} sampler {key}="
                        f"{payload[key]} != {expected[key]}"
                    )
            if "grammar" in payload:
                raise SystemExit(f"{cell['name']} analysis payload has grammar")
            if payload["chat_template_kwargs"] != {"enable_thinking": True}:
                raise SystemExit(f"{cell['name']} analysis thinking not enabled")
            if payload["max_tokens"] != ANALYSIS_MAX_TOKENS:
                raise SystemExit(f"{cell['name']} analysis max_tokens drift")
            if payload["seed"] != SEED:
                raise SystemExit(f"{cell['name']} analysis seed drift")
    # Old prompt must be the R4 axis-free text verbatim; new prompt distinct.
    old_prompt = analysis_prompt_text(CELLS[1])
    new_prompt = analysis_prompt_text(CELLS[0])
    if old_prompt != pilot.AXIS_FREE_ANALYSIS_SYSTEM:
        raise SystemExit("old cell prompt is not the R4 axis-free text")
    if new_prompt == old_prompt:
        raise SystemExit("new and old analysis prompts are identical")
    for banned in ("READY", "MOVE:", "target", "legal_columns"):
        if banned in new_prompt:
            raise SystemExit(f"new prompt leaks {banned!r}")
    return {
        "cells": names,
        "boards": len(cases),
        "only_prompt_and_temperature_differ": True,
        "difference_keys": ["messages", "temperature"],
        "pairwise_diff_checks": pairwise_checks,
        "old_prompt_is_r4_axis_free": True,
        "new_prompt_distinct": True,
        "sampler_r4_official_except_temperature": True,
        "analysis_has_no_grammar": True,
        "analysis_thinking_enabled": True,
        "analysis_max_tokens": ANALYSIS_MAX_TOKENS,
        "analysis_cap_policy": "fail",
        "seed": SEED,
    }


def compare_final_payloads(cases: List[dict], alias: str) -> dict:
    """The shared final is byte-identical in all cells; only attachment differs."""
    reference = None
    per_board = []
    for case in cases:
        board = render_prompt(case, RENDER_MODE)
        direct = build_final_payload(case, alias, None, board)
        cot = build_final_payload(case, alias, "ANALYSIS", board)
        settings = payload_core(direct)
        if payload_core(cot) != settings:
            raise SystemExit(f"final settings differ for {case['id']}")
        if direct["messages"] != cot["messages"][:2]:
            raise SystemExit(f"final message prefix drift for {case['id']}")
        if direct["messages"][1]["content"] != board:
            raise SystemExit(f"final board prompt drift for {case['id']}")
        if direct["grammar"] != pilot.GBNF_MOVE:
            raise SystemExit("final grammar drift")
        if direct["chat_template_kwargs"] != {"enable_thinking": False}:
            raise SystemExit("final thinking flag drift")
        if direct["temperature"] != float(pilot.TEMPERATURE):
            raise SystemExit("final temperature drift")
        if direct["seed"] != SEED or direct["max_tokens"] != FINAL_MAX_TOKENS:
            raise SystemExit("final seed/max_tokens drift")
        if reference is None:
            reference = settings
        elif canonical_sha(settings) != canonical_sha(reference):
            raise SystemExit("final settings differ between boards")
        per_board.append(canonical_sha(direct))
    return {
        "boards": len(cases),
        "final_settings_identical_across_cells_and_boards": True,
        "final_grammar": pilot.GBNF_MOVE,
        "final_enable_thinking": False,
        "final_temperature": float(pilot.TEMPERATURE),
        "final_max_tokens": FINAL_MAX_TOKENS,
        "direct_vs_cot_differ_only_by_analysis_attachment": True,
        "direct_request_hashes": per_board,
    }


def compare_against_r4_alias(cases: List[dict]) -> dict:
    """Rebuild R4 analysis and final requests from saved rows.

    This reads the historical artifact only; nothing is written there and no
    model is called.  It proves the old profile still produces the exact R4
    request and that the shared final interface did not move.
    """
    if not R4_DIR.is_dir():
        return {"available": False}
    config = read_json(R4_DIR / "config.json")
    alias = config["server"]["model_alias"]
    dev_by_id = {case["id"]: case for case in load_dev_cases()}
    rows, _recovered = load_jsonl(R4_DIR / "runs.jsonl")
    analysis_checks = []
    final_checks = []
    for row in rows:
        case = dev_by_id.get(row["case_id"])
        if case is None:
            continue
        if row["arm"] == "cot":
            rebuilt = build_analysis_payload(
                case, CELLS[1], alias, row["board_prompt"]
            )
            sha = canonical_sha(rebuilt)
            logged = row.get("analysis_request_payload")
            analysis_checks.append({
                "case_id": row["case_id"],
                "rebuilt_sha256": sha,
                "r4_sha256": row.get("analysis_request_sha256"),
                "matches_r4_sha256": sha == row.get("analysis_request_sha256"),
                "matches_r4_logged_payload": (
                    logged is not None and canonical_sha(logged) == sha
                ),
            })
        if row.get("final_messages") is not None:
            rebuilt = build_final_payload(
                case, alias, row["analysis_text"], row["board_prompt"]
            )
            final_checks.append({
                "case_id": row["case_id"],
                "rebuilt_sha256": canonical_sha(rebuilt),
                "r4_sha256": row.get("final_request_sha256"),
                "matches_r4": canonical_sha(rebuilt)
                == row.get("final_request_sha256"),
            })
    return {
        "available": True,
        "new_boards_are_disjoint_from_r4": not (
            {case["id"] for case in cases}
            & {row["case_id"] for row in rows}
        ),
        "analysis_payload_checks": analysis_checks,
        "final_payload_checks": final_checks,
        "r4_server_alias": alias,
        "r4_config_profile": config["analysis"]["profile"],
    }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def build_plan(cases: List[dict], aliases: dict) -> dict:
    dev = load_dev_cases()
    cells = []
    for cell in CELLS:
        prompt = analysis_prompt_text(cell)
        profile = cell_profile(cell)
        spec = pilot.analysis_profile_spec(
            profile, RENDER_MODE,
            cell["temperature"],
        )
        cells.append({
            "name": cell["name"],
            "prompt_arm": cell["prompt"],
            "analysis_profile": profile,
            "analysis_temperature": cell["temperature"],
            "analysis_system_sha256": canonical_sha(prompt),
            "analysis_system": prompt,
            "sampler": spec["sampling"],
            "analysis_max_tokens": ANALYSIS_MAX_TOKENS,
            "analysis_cap_policy": "fail",
            "analysis_grammar": None,
            "final": {
                "enable_thinking": False,
                "grammar": pilot.GBNF_MOVE,
                "max_tokens": FINAL_MAX_TOKENS,
                "temperature": float(pilot.TEMPERATURE),
                "seed": SEED,
            },
            "out_dir": str(cell_dir(DEFAULT_OUT, cell)),
        })
    return {
        "schema": "rtp-qwen35-prompt-sampler-r5-plan-v1",
        "created_utc": utc_now_safe(),
        "inference_performed_before_plan": False,
        "scope": "four-board 2x2 prompt x analysis-temperature screening only",
        "not_in_scope": [
            "held-out pool",
            "Qwen3/P1 training",
            "paper, C++ or historical artifact edits",
            "32768-token analysis",
        ],
        "dev_source": {
            "path": str(DEV_PATH),
            "sha256": file_sha256(DEV_PATH),
            "positions_in_file": pilot.DEV_POSITIONS,
        },
        "selection_rule": (
            "file order; first 2 win and first 2 block boards whose ids are "
            "not the four R4-debugged ids; interleaved win, block, win, block"
        ),
        "excluded_r4_debugged_ids": list(R4_DEBUGGED_IDS),
        "selected_case_ids": [case["id"] for case in cases],
        "selected_cases": [
            {
                "id": case["id"],
                "kind": case["kind"],
                "player": case["player"],
                "target": case["target"],
                "data_seed": case["data_seed"],
                "board_key": case["board_key"],
                "family": case["family"],
            }
            for case in cases
        ],
        "dev_inventory": [
            {
                "id": case["id"],
                "kind": case["kind"],
                "selected": case["id"] in {c["id"] for c in cases},
                "excluded_r4_debugged": case["id"] in R4_DEBUGGED_IDS,
            }
            for case in dev
        ],
        "cells": cells,
        "execution_order": [cell["name"] for cell in CELLS],
        "priority_cell": CELLS[0]["name"],
        "arms": list(ARMS),
        "render_mode": RENDER_MODE,
        "shared_sampling": {
            "seed": SEED,
            "schedule_seed": SCHEDULE_SEED,
            "analysis_max_tokens": ANALYSIS_MAX_TOKENS,
            "analysis_hard_cap": pilot.ANALYSIS_HARD_CAP,
            "no_32768": True,
            "no_wall_clock_deadline": True,
            "transport_timeout_is_not_an_experiment_deadline": True,
            "r4_sampler_except_temperature": dict(
                pilot.QWEN35_OFFICIAL_THINKING_SAMPLING
            ),
        },
        "raw_logging": [
            "analysis_request_payload (full sampler + messages)",
            "analysis_content",
            "analysis_reasoning_content",
            "analysis_timing (tokens, finish_reason, cap, clock offsets)",
            "final_request_payload",
            "final_content and final_timing",
            "per-row timestamp_utc",
        ],
        "metrics": [
            "per-cell Direct vs CoT paired correctness",
            "strict correct/N and natural EOS/N per arm",
            "stratified by case kind (win/block)",
            "legal-move latency (path_start_to_accept_ms)",
            "analysis tokens and analysis wall time",
            "cap tail attribution for any length-capped analysis",
        ],
        "payload_checks": aliases,
        "server_expectation": {
            "base_url": "http://127.0.0.1:18080",
            "binary": "/root/build-llama-cuda/bin/llama-server",
            "model_path": "/mnt/f/AI/metatuned/qwen3.5-4b-Q4_K_M.gguf",
            "flags": "-c 16384 -ngl 99 --jinja --metrics",
        },
        "historical_reference": {
            "r4_dir": str(R4_DIR),
            "mixed_into_new_rows": False,
        },
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "pilot_script_sha256": file_sha256(
            Path(pilot.__file__).resolve()
        ),
    }


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def _median(values):
    return median_or_none([value for value in values if value is not None])


def cap_tail_attribution(row: dict) -> Optional[dict]:
    if not row.get("analysis_cap_hit"):
        return None
    text = row.get("analysis_text") or ""
    tail = text[-600:]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    unique_ratio = (len(set(lines)) / len(lines)) if lines else 0.0
    if unique_ratio < 0.5:
        attribution = "repetition_loop"
    elif "READY" in text:
        attribution = "continued_after_marker"
    else:
        attribution = "no_eos_continuation"
    return {
        "attribution": attribution,
        "tail_chars": len(tail),
        "tail": tail,
        "line_count": len(lines),
        "unique_line_ratio": round(unique_ratio, 4),
        "contains_ready": "READY" in text,
        "finish_reason": (row.get("analysis_timing") or {}).get("finish_reason"),
        "output_tokens": (row.get("analysis_timing") or {}).get("output_tokens"),
    }


def arm_block(rows: List[dict], arm: str) -> dict:
    subset = [row for row in rows if row["arm"] == arm]
    n = len(subset)
    accepted = [row for row in subset if row["accepted_legal"]]
    analysis_rows = [row for row in subset if arm == "cot"]
    eos = [
        row for row in analysis_rows
        if (row.get("analysis_timing") or {}).get("finish_reason") == "stop"
    ]
    by_kind = {}
    for kind in ("win", "block"):
        kind_rows = [row for row in subset if row["kind"] == kind]
        by_kind[kind] = {
            "n": len(kind_rows),
            "correct": sum(1 for row in kind_rows if row["correct"]),
            "natural_eos": sum(
                1 for row in kind_rows
                if (row.get("analysis_timing") or {}).get("finish_reason") == "stop"
            ),
            "analysis_capped": sum(
                1 for row in kind_rows if row["analysis_cap_hit"]
            ),
        }
    return {
        "n": n,
        "correct": sum(1 for row in subset if row["correct"]),
        "strict_correct_rate": (
            round(sum(1 for row in subset if row["correct"]) / n, 6) if n else 0.0
        ),
        "accepted_legal": len(accepted),
        "natural_eos": len(eos),
        "natural_eos_rate": round(len(eos) / n, 6) if n and arm == "cot" else None,
        "analysis_capped": sum(1 for row in subset if row["analysis_cap_hit"]),
        "final_capped": sum(1 for row in subset if row["final_cap_hit"]),
        "infra_error": sum(
            1 for row in subset
            if row["analysis_infra_error"] or row["final_infra_error"]
        ),
        "status_counts": {
            status: sum(1 for row in subset if row["status"] == status)
            for status in sorted({row["status"] for row in subset})
        },
        "by_kind": by_kind,
        "analysis_tokens_median": _median([
            (row.get("analysis_timing") or {}).get("output_tokens")
            for row in analysis_rows
        ]),
        "analysis_ms_median": _median([
            (row.get("analysis_timing") or {}).get("handoff_to_receipt_ms")
            for row in analysis_rows
        ]),
        "accept_ms_median": _median([
            row["path_start_to_accept_ms"] for row in accepted
        ]),
        "final_prefill_plus_first_token_ms_median": _median([
            (row.get("final_timing") or {}).get("prefill_plus_first_token_ms")
            for row in subset
        ]),
    }


def summarize_cell(rows: List[dict], cases: List[dict], cell: dict) -> dict:
    case_ids = [case["id"] for case in cases]
    rows = [row for row in rows if row["case_id"] in set(case_ids)]
    by_case: Dict[str, Dict[str, dict]] = {case_id: {} for case_id in case_ids}
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row
    paired = None
    if all(arm in by_case[case_id] for case_id in case_ids for arm in ARMS):
        paired = paired_summary(by_case, case_ids, "cot", "direct")
    return {
        "schema": "rtp-qwen35-prompt-sampler-r5-cell-summary-v1",
        "created_utc": utc_now_safe(),
        "cell": cell["name"],
        "prompt_arm": cell["prompt"],
        "analysis_profile": cell_profile(cell),
        "analysis_temperature": cell["temperature"],
        "sampler": pilot.analysis_profile_spec(
            cell_profile(cell), RENDER_MODE,
            cell["temperature"] if cell["prompt"] == "evidence-scan" else None,
        )["sampling"],
        "n_cases": len(cases),
        "case_ids": case_ids,
        "arms": {arm: arm_block(rows, arm) for arm in ARMS},
        "paired_cot_vs_direct": paired,
        "rows": [
            {
                "case_id": row["case_id"],
                "kind": row["kind"],
                "arm": row["arm"],
                "status": row["status"],
                "parsed_column": row["parsed_column"],
                "target": row["target"],
                "final_content": row["final_content"],
                "analysis_tokens": (
                    (row.get("analysis_timing") or {}).get("output_tokens")
                ),
                "analysis_ms": (
                    (row.get("analysis_timing") or {}).get("handoff_to_receipt_ms")
                ),
                "finish_reason": (
                    (row.get("analysis_timing") or {}).get("finish_reason")
                ),
                "cap_tail": cap_tail_attribution(row),
            }
            for row in rows
        ],
        "timing_note": (
            "cot path_start_to_accept_ms includes analysis generation, receipt, "
            "the second handoff, final prefill and final receipt; direct is the "
            "single final request"
        ),
    }


def summarize_all(case_summaries: List[dict]) -> dict:
    table = {}
    for summary in case_summaries:
        cot = summary["arms"]["cot"]
        table[summary["cell"]] = {
            "prompt_arm": summary["prompt_arm"],
            "analysis_temperature": summary["analysis_temperature"],
            "cot_correct": cot["correct"],
            "cot_n": cot["n"],
            "cot_natural_eos": cot["natural_eos"],
            "cot_analysis_capped": cot["analysis_capped"],
            "cot_analysis_tokens_median": cot["analysis_tokens_median"],
            "cot_analysis_ms_median": cot["analysis_ms_median"],
            "cot_accept_ms_median": cot["accept_ms_median"],
            "cot_by_kind": cot["by_kind"],
            "direct_correct": summary["arms"]["direct"]["correct"],
            "direct_n": summary["arms"]["direct"]["n"],
            "direct_accept_ms_median": summary["arms"]["direct"]["accept_ms_median"],
            "paired": summary["paired_cot_vs_direct"],
        }
    return {
        "schema": "rtp-qwen35-prompt-sampler-r5-comparison-v1",
        "created_utc": utc_now_safe(),
        "cells": table,
        "note": (
            "each cell re-ran both arms; direct is the shared final baseline "
            "and is invariant by construction (difference is checked in "
            "payload_check.json)"
        ),
    }


# ---------------------------------------------------------------------------
# selftest / plan commands
# ---------------------------------------------------------------------------
def cmd_selftest(args) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = load_dev_cases()
    cases = select_r5_cases(dev)
    cells = {cell["name"] for cell in CELLS}
    assert len(cells) == 4
    result = {
        "schema": "rtp-qwen35-prompt-sampler-r5-selftest-v1",
        "created_utc": utc_now_safe(),
        "network": "disabled: no transport, no probe, no model",
        "selection": {
            "ids": [case["id"] for case in cases],
            "kinds": [case["kind"] for case in cases],
            "seeds": [case["data_seed"] for case in cases],
            "excluded": list(R4_DEBUGGED_IDS),
            "no_r4_board": not ({c["id"] for c in cases} & set(R4_DEBUGGED_IDS)),
            "two_win_two_block": (
                sum(1 for c in cases if c["kind"] == "win") == N_WIN
                and sum(1 for c in cases if c["kind"] == "block") == N_BLOCK
            ),
        },
        "analysis_payload": compare_cell_analysis_payloads(cases, "scripted"),
        "final_payload": compare_final_payloads(cases, "scripted"),
        "r4_compatibility": compare_against_r4_alias(cases),
    }
    r4 = result["r4_compatibility"]
    if r4.get("available"):
        for item in r4["analysis_payload_checks"]:
            if not (item["matches_r4_sha256"]
                    and item["matches_r4_logged_payload"]):
                raise SystemExit(
                    f"old profile no longer matches R4: {item['case_id']}"
                )
        for item in r4["final_payload_checks"]:
            if not item["matches_r4"]:
                raise SystemExit(
                    f"final interface no longer matches R4: {item['case_id']}"
                )
        result["r4_compatibility"]["all_match"] = True
    atomic_write_json(out_dir / "payload_check_selftest.json", result)
    print(f"selftest: {out_dir / 'payload_check_selftest.json'}")
    print(f"  boards: {[case['id'] for case in cases]}")
    print("  analysis: only prompt+temperature differ: pass")
    print("  final: invariant and shared: pass")
    print("  old profile vs R4 saved requests: pass")


def cmd_plan(args) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = list(out_dir.glob("cells/*/runs.jsonl"))
    for path in runs:
        if path.stat().st_size > 0:
            raise SystemExit(
                f"{path} already has rows; a plan cannot be written after "
                "real inference"
            )
    if (out_dir / "run_plan.json").is_file():
        raise SystemExit(f"{out_dir / 'run_plan.json'} already exists")
    dev = load_dev_cases()
    cases = select_r5_cases(dev)
    analysis_check = compare_cell_analysis_payloads(cases, "scripted")
    final_check = compare_final_payloads(cases, "scripted")
    r4_check = compare_against_r4_alias(cases)
    if r4_check.get("available"):
        for item in r4_check["analysis_payload_checks"]:
            if not (item["matches_r4_sha256"]
                    and item["matches_r4_logged_payload"]):
                raise SystemExit(f"R4 analysis mismatch: {item['case_id']}")
        for item in r4_check["final_payload_checks"]:
            if not item["matches_r4"]:
                raise SystemExit(f"R4 final mismatch: {item['case_id']}")
        r4_check["all_match"] = True
    payloads = {
        "schema": "rtp-qwen35-prompt-sampler-r5-payload-check-v1",
        "created_utc": utc_now_safe(),
        "analysis": analysis_check,
        "final": final_check,
        "r4": r4_check,
    }
    atomic_write_json(out_dir / "payload_check.json", payloads)
    plan = build_plan(cases, payloads)
    atomic_write_json(out_dir / "run_plan.json", plan)
    print(f"plan: {out_dir / 'run_plan.json'}")
    print(f"  boards: {[case['id'] for case in cases]}")
    print(f"  cells: {[cell['name'] for cell in CELLS]}")
    print("  payloads: prompt+temperature only: pass; final shared: pass")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def cmd_run(args) -> None:
    if args.analysis_max_tokens != ANALYSIS_MAX_TOKENS:
        raise SystemExit(
            f"R5 fixes the analysis cap at {ANALYSIS_MAX_TOKENS} (no 32768)"
        )
    out_dir: Path = args.out
    plan_path = out_dir / "run_plan.json"
    if not plan_path.is_file():
        raise SystemExit(f"missing {plan_path}; run the plan step first")
    if not (out_dir / "payload_check.json").is_file():
        raise SystemExit("missing payload_check.json; rerun the plan step")
    plan = read_json(plan_path)
    dev = load_dev_cases()
    cases = select_r5_cases(dev)
    if [case["id"] for case in cases] != plan["selected_case_ids"]:
        raise SystemExit("plan case ids no longer match the deterministic lock")
    try:
        handshake = probe_server(args.base_url, args.bootstrap,
                                 timeout_s=args.probe_timeout)
    except TransportError as exc:
        raise SystemExit(f"cannot probe {args.base_url}: {exc}") from exc
    if not args.skip_smoke_check:
        pilot.check_smoke(out_dir, handshake)
    model_alias = args.model_alias or handshake.get("model_alias") or "default"
    transport = HttpSSETransport(
        handshake.get("base_url") or args.base_url,
        timeout_s=args.timeout,
        model_alias=model_alias,
    )
    cell_filter = set(args.cells) if args.cells else None
    case_map = {case["id"]: case for case in cases}
    schedule = create_schedule(cases, list(ARMS), SCHEDULE_SEED)

    for cell in CELLS:
        if cell_filter and cell["name"] not in cell_filter:
            continue
        directory = cell_dir(out_dir, cell)
        directory.mkdir(parents=True, exist_ok=True)
        cell_cfg = {
            "schema": "rtp-qwen35-prompt-sampler-r5-cell-config-v1",
            "created_utc": utc_now_safe(),
            "cell": cell["name"],
            "prompt_arm": cell["prompt"],
            "analysis_profile": cell_profile(cell),
            "analysis_temperature": cell["temperature"],
            "analysis_system_sha256": canonical_sha(analysis_prompt_text(cell)),
            "sampler": pilot.analysis_profile_spec(
                cell_profile(cell), RENDER_MODE,
                cell["temperature"],
            )["sampling"],
            "analysis_max_tokens": ANALYSIS_MAX_TOKENS,
            "analysis_cap_policy": "fail",
            "final": {
                "enable_thinking": False,
                "grammar": pilot.GBNF_MOVE,
                "max_tokens": FINAL_MAX_TOKENS,
                "temperature": float(pilot.TEMPERATURE),
                "seed": SEED,
            },
            "seed": SEED,
            "schedule_seed": SCHEDULE_SEED,
            "render_mode": RENDER_MODE,
            "case_ids": [case["id"] for case in cases],
            "server": pilot.critical_server(handshake),
            "run_plan_sha256": canonical_sha(plan),
        }
        pilot.write_config(directory, cell_cfg)
        runs_path = directory / "runs.jsonl"
        existing, recovered = load_jsonl(runs_path)
        done = {(row["case_id"], row["arm"]) for row in existing}
        if existing:
            print(f"[{cell['name']}] resume: {len(existing)} rows, "
                  f"{recovered} partial bytes recovered")
        rows = list(existing)
        for item in schedule:
            case = case_map[item["case_id"]]
            for arm_slot, arm in enumerate(item["arm_order"]):
                if (case["id"], arm) in done:
                    continue
                row = pilot.run_attempt(
                    case, arm, transport,
                    pair_index=item["pair_index"], arm_slot=arm_slot,
                    seed=SEED,
                    analysis_max_tokens=ANALYSIS_MAX_TOKENS,
                    analysis_cap_policy="fail",
                    render_mode=RENDER_MODE,
                    analysis_profile=cell_profile(cell),
                    analysis_temperature=cell["temperature"],
                )
                row["cell"] = cell["name"]
                row["prompt_arm"] = cell["prompt"]
                pilot.append_row(runs_path, row)
                rows.append(row)
                print(
                    f"[{cell['name']}] {row['case_id']} {arm:6s} "
                    f"status={row['status']:18s} final={row['final_content']!r} "
                    f"atokens={(row.get('analysis_timing') or {}).get('output_tokens')} "
                    f"finish={(row.get('analysis_timing') or {}).get('finish_reason')} "
                    f"accept_ms={row['path_start_to_accept_ms']}"
                )
        summary = summarize_cell(rows, cases, cell)
        atomic_write_json(directory / "summary.json", summary)
        cot = summary["arms"]["cot"]
        print(
            f"[{cell['name']}] cot correct={cot['correct']}/{cot['n']} "
            f"eos={cot['natural_eos']} capped={cot['analysis_capped']} "
            f"tokens_med={cot['analysis_tokens_median']} "
            f"ms_med={cot['analysis_ms_median']}"
        )

    summaries = []
    for cell in CELLS:
        path = cell_dir(out_dir, cell) / "summary.json"
        if path.is_file():
            summaries.append(read_json(path))
    if len(summaries) == len(CELLS):
        comparison = summarize_all(summaries)
        comparison["created_utc"] = utc_now_safe()
        atomic_write_json(out_dir / "comparison.json", comparison)
        print(f"wrote {out_dir / 'comparison.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="R5 four-board 2x2 prompt x analysis-temperature screening"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    selftest = sub.add_parser("selftest", help="CPU-only payload checks")
    selftest.add_argument("--out", type=Path, default=DEFAULT_OUT)
    selftest.set_defaults(func=cmd_selftest)

    plan = sub.add_parser("plan", help="lock boards and write the run plan")
    plan.add_argument("--out", type=Path, default=DEFAULT_OUT)
    plan.set_defaults(func=cmd_plan)

    run = sub.add_parser("run", help="run the four cells")
    run.add_argument("--base-url", default="http://127.0.0.1:18080")
    run.add_argument("--bootstrap", type=Path, default=None)
    run.add_argument("--model-alias", default=None)
    run.add_argument("--timeout", type=float, default=1800.0)
    run.add_argument("--probe-timeout", type=float, default=30.0)
    run.add_argument("--analysis-max-tokens", type=int,
                     default=ANALYSIS_MAX_TOKENS)
    run.add_argument("--cells", nargs="*", default=None,
                     help="optional subset of cell names (default: all four)")
    run.add_argument("--skip-smoke-check", action="store_true")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
