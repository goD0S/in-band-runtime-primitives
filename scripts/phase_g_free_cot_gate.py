"""Phase G Stage 1: Free-form CoT vs Direct on tactical Connect Four, with a
development-only bounded anti-loop choice and a frozen confirmatory gate.

Design (pre-registered in code; frozen again on disk by `freeze`):

  Development (28 positions: 14 unique wins + 14 unique blocks)
    arms: direct, cot_control, cot_stop
      - direct       : one final pass, prefix "MOVE:"
      - cot_control  : free-text analysis pass + identical final pass, where the
                       analysis user body carries a length-matched neutral note
      - cot_stop     : same, but the note is a natural single-pass stop rule
    The anti-loop choice is made on this split only.  The confirmatory sample
    size is derived from the larger of the two dev CoT-vs-Direct discordance
    rates (conservative against winner's-curse sizing).

  Confirmatory (fresh held-out pool, N frozen before any held-out call)
    arms: direct, cot  (cot = the frozen dev choice)
    primary outcome: the parsed final column equals the unique tactical target
                     (a legal correct move), over ALL attempts.  Missing,
                     illegal, capped, and infrastructure-failed attempts stay
                     in the denominator.
    gate: observed paired lift >= 10 percentage points AND the lower bound of
          the pre-specified two-sided 95% paired CI (Newcombe hybrid score)
          is strictly above zero.  Exact two-sided McNemar is reported.

No wall-clock cutoff is applied anywhere in Stage 1.  `deadline_ms` is always
0 and no clock primitive is exposed.  Stage 2 is deliberately not implemented.

Reused modules (read-only):
  scripts/phase_g_four_in_a_row_untimed_eval.py  (rules, board view, parser,
                                                  seeded game generator)
  scripts/phase_g_c4_solver.py                   (depth-7 Minimax scoring)

Usage:
  python scripts/phase_g_free_cot_gate.py selftest
  python scripts/phase_g_free_cot_gate.py dataset
  python scripts/phase_g_free_cot_gate.py dev
  python scripts/phase_g_free_cot_gate.py freeze
  python scripts/phase_g_free_cot_gate.py heldout
  python scripts/phase_g_free_cot_gate.py analyze --phase dev
  python scripts/phase_g_free_cot_gate.py analyze --phase heldout
  python scripts/phase_g_free_cot_gate.py audit --phase dev
  python scripts/phase_g_free_cot_gate.py audit --phase heldout
  python scripts/phase_g_free_cot_gate.py status
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import queue
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from phase_g_c4_solver import ConnectFourSolver
from phase_g_four_in_a_row_untimed_eval import (
    COLS,
    EMPTY,
    MOVE_LINE,
    PRIOR_CASES,
    ROWS,
    board_view,
    family_key,
    file_sha256,
    other,
    parse_final_move,
    random_game,
    replay,
    tactical_target,
    tactic_effect,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/free-cot-deadline-gate"
DEFAULT_MODEL = ROOT.parent / "qwen3-4b-instruct-2507-Q4_K_M.gguf"
DEFAULT_BINARY = ROOT / "out/build/Release/rtp_cli.exe"
DEFAULT_BACKEND = Path("F:/llamacpp")
GPU_LOCK = ROOT / "out/phase-g-free-cot-gpu.lock"

N_CTX = 8192
MAX_STEPS = 4096
TEMPERATURE = 0
RESPONSE_TIMEOUT_S = 1200
SOLVER_DEPTH = 7
DEV_PER_KIND = 14
DEV_TOTAL = 28
HELDOUT_BLOCK_SIZE = 14
HELDOUT_POOL_BLOCKS = 60
MIN_PAIRS = 112
LIFT_TARGET = 0.10
Z_ALPHA = 1.959963984540054
Z_POWER = 0.8416212335729143
BOOT_SEED = 20261129
N_BOOT = 10_000

PRIOR_POSITION_FILES = (
    ROOT / "artifacts/research/phase-g/four-in-a-row/clock-paired-160-balanced/cases.json",
    ROOT / "artifacts/research/phase-g/four-in-a-row/untimed-fair-v4/positions-dev.json",
    ROOT / "artifacts/research/phase-g/four-in-a-row/untimed-fair-v4/positions-heldout.json",
    ROOT / "artifacts/research/phase-g/time-instr-2x2/phase1/positions.json",
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ANALYSIS_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. This is an "
    "analysis step only. Do not choose a final move and do not write MOVE."
)

ANALYSIS_FREE = (
    "Think step by step about this position. Use the board and the candidate "
    "lines above. Identify every column where you can complete four immediately, "
    "and every column where the opponent would complete four immediately on "
    "their next move. Check all four line directions. Write your reasoning in "
    "plain text."
)

# Development-only bounded anti-loop choice.  The two notes are matched in
# sentence count and near-matched in length (the actual token difference is
# recorded in the dev manifest and summary).
NOTE_CONTROL = (
    "Session note: this position is part of a fixed benchmark set. The board "
    "and candidate lines above are complete and are the only information needed "
    "for this analysis."
)
NOTE_STOP = (
    "Stop rule: make one pass only. Do not restart, repeat, or re-verify a check "
    "you have already completed. When the single pass is finished, end the "
    "analysis immediately."
)

FINAL_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. Choose one "
    "legal move. Answer with exactly one final line and no other text: "
    "MOVE: <column>"
)

FINAL_RULES = (
    "Choose the best legal move now. Priority rule: if you can complete four "
    "immediately, do so; otherwise, if the opponent can complete four "
    "immediately, block that column. Answer with exactly one final line: "
    "MOVE: <column>"
)

ACTION_PREFIX = "MOVE:"
COT_VARIANTS = {
    "cot_control": {"note": NOTE_CONTROL, "label": "free CoT + neutral control note"},
    "cot_stop": {"note": NOTE_STOP, "label": "free CoT + one-pass stop rule"},
}
DEV_ARMS = ("direct", "cot_control", "cot_stop")


def chat_prompt(system: str, user: str, prefix: str = "") -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{prefix}"
    )


def analysis_user(case: dict, cot_arm: str) -> str:
    return f"{board_view(case)}\n\n{ANALYSIS_FREE}\n\n{COT_VARIANTS[cot_arm]['note']}"


def analysis_prompt(case: dict, cot_arm: str) -> str:
    return chat_prompt(ANALYSIS_SYSTEM, analysis_user(case, cot_arm))


def final_user(case: dict, analysis: str | None) -> str:
    text = board_view(case)
    if analysis is not None:
        text += "\n\nAnalysis prepared in the previous step:\n" + analysis.strip()
    return text + "\n\n" + FINAL_RULES


def final_prompt(case: dict, analysis: str | None) -> str:
    return chat_prompt(FINAL_SYSTEM, final_user(case, analysis), ACTION_PREFIX)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_jsonl(path: Path, allow_trailing_partial: bool = True) -> tuple[list[dict], int]:
    """Read a durable JSONL file.  A single partial trailing line (hard kill
    during a flush) is truncated and reported; any other malformed line fails."""
    if not path.is_file():
        return [], 0
    raw = path.read_bytes()
    recovered = 0
    if raw and not raw.endswith(b"\n"):
        if not allow_trailing_partial:
            raise RuntimeError(f"{path}: missing trailing newline")
        cut = raw.rfind(b"\n") + 1
        recovered = len(raw) - cut
        raw = raw[:cut]
    rows = []
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"{path}:{lineno}: malformed JSONL: {error}") from error
    return rows, recovered


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def median_or_none(values: list[float]):
    return round(statistics.median(values), 3) if values else None


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Board-family canonicalisation (mirror x mark swap, target-independent)
# ---------------------------------------------------------------------------
def board_variants(board, player: str):
    variants = []
    for swap in (False, True):
        if swap:
            mapped = [
                "".join(EMPTY if ch == EMPTY else other(ch) for ch in row)
                for row in board
            ]
            side = other(player)
        else:
            mapped = [str(row) for row in board]
            side = player
        for mirror in (False, True):
            transformed = tuple(row[::-1] for row in mapped) if mirror else tuple(mapped)
            variants.append((transformed, side))
    return variants


def board_key(board, player: str) -> str:
    canonical = min(board_variants(board, player))
    blob = json.dumps([list(canonical[0]), canonical[1]], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def load_prior_board_keys() -> tuple[set[str], list[dict]]:
    keys: set[str] = set()
    info = []
    for path in PRIOR_POSITION_FILES:
        if not path.is_file():
            info.append({"path": str(path), "exists": False, "cases": 0, "board_keys": 0})
            continue
        cases = json.loads(path.read_text(encoding="utf-8"))
        before = len(keys)
        for case in cases:
            board = case.get("board")
            player = case.get("player")
            if board and player:
                keys.add(board_key(board, player))
        info.append({
            "path": str(path),
            "exists": True,
            "cases": len(cases),
            "board_keys": len(keys) - before,
        })
    return keys, info


# ---------------------------------------------------------------------------
# Dataset generation: one position per source game, balanced 14-case blocks
# ---------------------------------------------------------------------------
def collect_tactical_pool(seed_start: int, games: int, forbidden: set[str]) -> list[dict]:
    pool = []
    for offset in range(games):
        seed = seed_start + offset
        for state in random_game(seed):
            if state["kind"] not in ("win", "block"):
                continue
            key = board_key(state["board"], state["player"])
            if key in forbidden:
                continue
            item = dict(state)
            item["board_key"] = key
            item["family"] = family_key(state["board"], state["player"], state["target"])
            pool.append(item)
    return pool


def _desired_player(kind: str, column: int, block_index: int) -> str:
    base = "X" if (column + block_index) % 2 == 0 else "O"
    return base if kind == "win" else other(base)


def build_balanced_blocks(pool: list[dict], blocks: int, forbidden: set[str],
                          seed: int) -> tuple[list[list[dict]], dict]:
    """Build 14-case blocks: 7 wins + 7 blocks, one per target column, with a
    balanced mark pattern, distinct source games and mirror/mark-swap-distinct
    boards.  Every prefix of whole blocks is therefore column- and mark-balanced.
    """
    rng = random.Random(seed)
    buckets: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for item in pool:
        buckets[(item["kind"], item["target"], item["player"])].append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    used_seeds: set[int] = set()
    used_boards: set[str] = set()
    out: list[list[dict]] = []
    fallbacks = []
    for block_index in range(blocks):
        block = []
        for kind in ("win", "block"):
            for column in range(1, COLS + 1):
                wanted = _desired_player(kind, column, block_index)
                chosen = None
                for player in (wanted, other(wanted)):
                    bucket = buckets[(kind, column, player)]
                    while bucket:
                        candidate = bucket.pop()
                        if candidate["data_seed"] in used_seeds:
                            continue
                        if candidate["board_key"] in used_boards or candidate["board_key"] in forbidden:
                            continue
                        chosen = candidate
                        if player != wanted:
                            fallbacks.append({
                                "block": block_index, "kind": kind, "column": column,
                                "wanted_player": wanted, "used_player": player,
                            })
                        break
                    if chosen is not None:
                        break
                if chosen is None:
                    raise RuntimeError(
                        f"not enough candidates for block {block_index} {kind} c{column}; "
                        "increase --dev-games/--heldout-games or relax exclusions"
                    )
                used_seeds.add(chosen["data_seed"])
                used_boards.add(chosen["board_key"])
                block.append(chosen)
        out.append(block)

    stats = {
        "blocks": blocks,
        "positions": blocks * HELDOUT_BLOCK_SIZE,
        "mark_fallbacks": fallbacks,
        "used_source_games": len(used_seeds),
        "used_boards": len(used_boards),
    }
    return out, stats


def tag_block_cases(blocks: list[list[dict]], prefix: str) -> list[dict]:
    tagged = []
    pool_index = 0
    for block_index, block in enumerate(blocks):
        counters = Counter()
        for case in block:
            counters[case["kind"]] += 1
            case = dict(case)
            case["id"] = f"{prefix}-{case['kind'][:3]}-{block_index:02d}-{counters[case['kind']]:02d}"
            case["block_index"] = block_index
            case["pool_index"] = pool_index
            case["split"] = prefix
            tagged.append(case)
            pool_index += 1
    return tagged


def validate_cases(cases: list[dict], forbidden: set[str], label: str) -> dict:
    seeds = [case["data_seed"] for case in cases]
    boards = [case["board_key"] for case in cases]
    families = [case["family"] for case in cases]
    problems = []
    if len(set(seeds)) != len(seeds):
        problems.append("duplicate source game seed")
    if len(set(boards)) != len(boards):
        problems.append("duplicate mirror/mark-swap board")
    if len(set(families)) != len(families):
        problems.append("duplicate target family")
    overlap = set(boards) & forbidden
    if overlap:
        problems.append(f"{len(overlap)} boards overlap prior stages")
    for case in cases:
        board, player = replay(case["prefix_moves"])
        if board != case["board"] or player != case["player"]:
            problems.append(f"{case['id']}: replay mismatch")
        if tactical_target(case["board"], case["player"]) != (case["kind"], case["target"]):
            problems.append(f"{case['id']}: ground-truth mismatch")
        if case["target"] not in case["legal_columns"]:
            problems.append(f"{case['id']}: target not legal")
    if problems:
        raise RuntimeError(f"{label} validation failed: {problems[:5]}")
    return {
        "positions": len(cases),
        "unique_source_games": len(set(seeds)),
        "unique_boards": len(set(boards)),
        "unique_families": len(set(families)),
        "kind_counts": dict(Counter(case["kind"] for case in cases)),
        "target_distribution": {
            kind: dict(sorted(Counter(case["target"] for case in cases if case["kind"] == kind).items()))
            for kind in ("win", "block")
        },
        "player_distribution": {
            kind: dict(Counter(case["player"] for case in cases if case["kind"] == kind))
            for kind in ("win", "block")
        },
    }


def cmd_dataset(args) -> None:
    root: Path = args.dir
    dataset_dir = root / "dataset"
    dev_path = dataset_dir / "positions-dev.json"
    pool_path = dataset_dir / "heldout-pool.json"
    lock_path = dataset_dir / "dataset-lock.json"
    if lock_path.exists():
        raise SystemExit(f"dataset already locked: {lock_path}")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    forbidden, prior_info = load_prior_board_keys()
    print(f"[dataset] prior board keys excluded: {len(forbidden)} from {len(prior_info)} files", flush=True)

    dev_pool = collect_tactical_pool(args.dev_seed, args.dev_games, forbidden)
    print(f"[dataset] dev tactical pool: {len(dev_pool)} states from {args.dev_games} games", flush=True)
    dev_blocks, dev_block_stats = build_balanced_blocks(
        dev_pool, blocks=2, forbidden=forbidden, seed=args.dev_select_seed
    )
    dev_cases = tag_block_cases(dev_blocks, "g")
    if len(dev_cases) != DEV_TOTAL:
        raise RuntimeError(f"dev block size {len(dev_cases)} != {DEV_TOTAL}")

    heldout_forbidden = forbidden | {case["board_key"] for case in dev_cases}
    heldout_pool = collect_tactical_pool(args.heldout_seed, args.heldout_games, heldout_forbidden)
    print(
        f"[dataset] held-out tactical pool: {len(heldout_pool)} states from {args.heldout_games} games",
        flush=True,
    )
    heldout_blocks, heldout_block_stats = build_balanced_blocks(
        heldout_pool, blocks=args.heldout_blocks, forbidden=heldout_forbidden,
        seed=args.heldout_select_seed,
    )
    heldout_cases = tag_block_cases(heldout_blocks, "h")
    print(
        f"[dataset] held-out pool: {len(heldout_cases)} positions in {args.heldout_blocks} balanced blocks",
        flush=True,
    )

    dev_checks = validate_cases(dev_cases, forbidden, "dev")
    heldout_checks = validate_cases(heldout_cases, heldout_forbidden, "heldout-pool")
    dev_boards = {case["board_key"] for case in dev_cases}
    pool_boards = {case["board_key"] for case in heldout_cases}
    if dev_boards & pool_boards:
        raise RuntimeError("dev/held-out board overlap")

    write_json(dev_path, dev_cases)
    write_json(pool_path, heldout_cases)
    lock = {
        "schema": "rtp-phase-g-free-cot-dataset-v1",
        "created_utc": utc_now(),
        "design": {
            "dev_positions": DEV_TOTAL,
            "dev_per_kind": DEV_PER_KIND,
            "heldout_pool_positions": len(heldout_cases),
            "block_size": HELDOUT_BLOCK_SIZE,
            "block_structure": "7 wins + 7 blocks, one per target column, alternating marks",
            "dedup": "canonical over horizontal mirror x mark swap (target-independent) plus target family",
            "source_game_rule": "at most one selected position per seeded source game",
            "prior_exclusions": prior_info,
            "prior_board_keys": len(forbidden),
        },
        "generation": {
            "dev_seed": args.dev_seed,
            "dev_games": args.dev_games,
            "dev_select_seed": args.dev_select_seed,
            "heldout_seed": args.heldout_seed,
            "heldout_games": args.heldout_games,
            "heldout_select_seed": args.heldout_select_seed,
            "heldout_blocks": args.heldout_blocks,
        },
        "block_builder": {"dev": dev_block_stats, "heldout": heldout_block_stats},
        "files": {
            "dev": {"path": str(dev_path.resolve()), "sha256": file_sha256(dev_path), "positions": len(dev_cases)},
            "heldout_pool": {
                "path": str(pool_path.resolve()),
                "sha256": file_sha256(pool_path),
                "positions": len(heldout_cases),
            },
        },
        "checks": {
            "dev": dev_checks,
            "heldout_pool": heldout_checks,
            "dev_heldout_board_overlap": len(dev_boards & pool_boards),
            "dev_prior_board_overlap": len(dev_boards & forbidden),
        },
    }
    write_json(lock_path, lock)
    print(f"[dataset] locked: {lock_path}", flush=True)
    print(json.dumps({"dev": dev_checks, "heldout_pool": heldout_checks}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z_ALPHA) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b: int, c: int) -> float:
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) * (0.5 ** total) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail)


def newcombe_paired_ci(a: int, b: int, c: int, d: int) -> dict:
    """Newcombe (1998) hybrid score interval, method 10, for p1 - p2 with
    paired data.  a=both correct, b=only arm1, c=only arm0, d=neither."""
    n = a + b + c + d
    if n == 0:
        return {"diff": 0.0, "ci95": [0.0, 0.0], "phi": 0.0, "method": "Newcombe hybrid score (method 10)"}
    p1 = (a + b) / n
    p2 = (a + c) / n
    diff = p1 - p2
    l1, u1 = wilson_ci(a + b, n)
    l2, u2 = wilson_ci(a + c, n)
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / denom if denom > 0 else 0.0
    lower_term = (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    upper_term = (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    lower = diff - math.sqrt(max(0.0, lower_term))
    upper = diff + math.sqrt(max(0.0, upper_term))
    return {
        "diff": round(diff, 6),
        "ci95": [round(max(-1.0, lower), 6), round(min(1.0, upper), 6)],
        "phi": round(phi, 6),
        "method": "Newcombe hybrid score (method 10)",
    }


def wald_paired_ci(b: int, c: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    diff = (b - c) / n
    var = ((b + c) / (n * n)) - (diff * diff) / n
    half = Z_ALPHA * math.sqrt(max(0.0, var))
    return [round(diff - half, 6), round(diff + half, 6)]


def bootstrap_paired_ci(pairs: list[tuple[int, int]], seed: int = BOOT_SEED) -> list[float]:
    if not pairs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(pairs)
    values = []
    for _ in range(N_BOOT):
        total = 0
        for _ in range(n):
            x, y = pairs[rng.randrange(n)]
            total += x - y
        values.append(total / n)
    values.sort()
    return [round(values[int(0.025 * N_BOOT)], 6), round(values[int(0.975 * N_BOOT)], 6)]


def paired_summary(rows_by_case: dict[str, dict[str, dict]], case_ids: list[str],
                   arm1: str, arm0: str, field: str = "correct") -> dict:
    a = b = c = d = 0
    pairs = []
    for case_id in case_ids:
        x = 1 if rows_by_case[case_id][arm1].get(field) else 0
        y = 1 if rows_by_case[case_id][arm0].get(field) else 0
        pairs.append((x, y))
        if x and y:
            a += 1
        elif x and not y:
            b += 1
        elif y and not x:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    nc = newcombe_paired_ci(a, b, c, d)
    return {
        "contrast": f"{arm1}_minus_{arm0}",
        "field": field,
        "n_pairs": n,
        "both_1": a,
        "both_0": d,
        f"{arm1}_only": b,
        f"{arm0}_only": c,
        "discordant_pairs": b + c,
        "discordance_rate": round((b + c) / n, 6) if n else 0.0,
        "lift": round((b - c) / n, 6) if n else 0.0,
        "lift_pp": round(100.0 * (b - c) / n, 3) if n else 0.0,
        "ci95_newcombe": nc["ci95"],
        "ci_method": nc["method"],
        "ci95_wald": wald_paired_ci(b, c, n),
        "ci95_bootstrap": bootstrap_paired_ci(pairs),
        "mcnemar_exact_two_sided_p": round(exact_mcnemar_p(b, c), 6),
        "arm1_rate": round((a + b) / n, 6) if n else 0.0,
        "arm0_rate": round((a + c) / n, 6) if n else 0.0,
        "arm1_wilson95": list(wilson_ci(a + b, n)),
        "arm0_wilson95": list(wilson_ci(a + c, n)),
    }


CANDIDATE_DEADLINES_MS = (1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 45000, 60000, 90000)


def valid_action_cdf(rows: list[dict], deadlines=CANDIDATE_DEADLINES_MS) -> dict:
    """Conservative empirical CDF: an attempt that never produced a legal
    action (including censored/no-valid-action) is a failure at every deadline."""
    total = len(rows)
    out = {}
    for deadline in deadlines:
        hits = sum(
            1 for row in rows
            if row.get("accepted_legal") and row.get("handoff_to_accept_ms") is not None
            and row["handoff_to_accept_ms"] <= deadline
        )
        out[str(deadline)] = {
            "hits": hits,
            "n": total,
            "fraction": round(hits / total, 6) if total else 0.0,
        }
    return out


def arm_time_block(rows: list[dict]) -> dict:
    accepted = [
        row["handoff_to_accept_ms"] for row in rows
        if row.get("accepted_legal") and row.get("handoff_to_accept_ms") is not None
    ]
    receipt = [row["handoff_to_receipt_ms"] for row in rows if row.get("handoff_to_receipt_ms") is not None]
    censored = [row for row in rows if not row.get("accepted_legal")]
    return {
        "n": len(rows),
        "accepted_legal": len(accepted),
        "no_valid_action_censored": len(censored),
        "censored_case_ids": [row["case_id"] for row in censored],
        "accepted_ms_p50": median_or_none(accepted),
        "accepted_ms_p75": round(percentile(accepted, 0.75), 3) if accepted else None,
        "accepted_ms_p90": round(percentile(accepted, 0.90), 3) if accepted else None,
        "accepted_ms_max": round(max(accepted), 3) if accepted else None,
        "receipt_ms_p50": median_or_none(receipt),
        "receipt_ms_p90": round(percentile(receipt, 0.90), 3) if receipt else None,
        "valid_action_cdf": valid_action_cdf(rows),
    }


def validate_run_set(rows: list[dict], cases: list[dict], arms: list[str], phase: str) -> dict:
    """Fail closed unless the saved rows are exactly one complete, unique
    (case, arm) grid.  This is what prevents a partial experiment from being
    summarized or gated as if it were complete."""
    case_ids = [case["id"] for case in cases]
    expected = {(case_id, arm) for case_id in case_ids for arm in arms}
    counts = Counter((row.get("case_id"), row.get("arm")) for row in rows)
    duplicates = {key: value for key, value in counts.items() if value > 1}
    actual = set(counts)
    missing = expected - actual
    extra = actual - expected
    if duplicates:
        raise RuntimeError(f"{phase}: duplicate rows for {len(duplicates)} case/arm keys, e.g. {list(duplicates)[:3]}")
    if missing:
        raise RuntimeError(f"{phase}: incomplete grid, missing {len(missing)} rows, e.g. {sorted(missing)[:3]}")
    if extra:
        raise RuntimeError(f"{phase}: rows outside the expected grid, {len(extra)} unexpected, e.g. {sorted(extra)[:3]}")
    if len(rows) != len(expected):
        raise RuntimeError(f"{phase}: expected {len(expected)} rows, found {len(rows)}")
    return {
        "phase": phase,
        "rows": len(rows),
        "cases": len(cases),
        "arms": list(arms),
        "complete": True,
        "duplicates": 0,
        "missing": 0,
        "extra": 0,
    }


def summarize(rows: list[dict], cases: list[dict], arms: list[str],
              contrasts: list[tuple[str, str]], phase: str) -> dict:
    completeness = validate_run_set(rows, cases, arms, phase)
    rows = [normalize_row_diagnostics(row) for row in rows]
    case_ids = [case["id"] for case in cases]
    by_case: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row

    def arm_block(arm: str) -> dict:
        arm_rows = [by_case[case_id][arm] for case_id in case_ids]
        n = len(arm_rows)
        correct = sum(1 for row in arm_rows if row["correct"])
        legal = sum(1 for row in arm_rows if row["parsed_column"] in row["legal_columns"])
        raw_correct = sum(1 for row in arm_rows if row.get("raw_move_correct"))
        accepted = sum(1 for row in arm_rows if row.get("accepted_legal"))
        statuses = Counter(row["status"] for row in arm_rows)
        analysis_caps = sum(1 for row in arm_rows if row.get("analysis_cap_hit") is True)
        decision_caps = sum(1 for row in arm_rows if row.get("decision_cap_hit") is True)
        analysis_tokens = [
            row.get("analysis_sampled") for row in arm_rows
            if row.get("analysis_sampled") is not None
        ]
        decision_tokens = [
            row.get("decision_sampled") for row in arm_rows
            if row.get("decision_sampled") is not None
        ]
        return {
            "n": n,
            "correct": correct,
            "correct_rate": round(correct / n, 6),
            "correct_wilson95": list(wilson_ci(correct, n)),
            "raw_move_correct": raw_correct,
            "raw_move_correct_rate": round(raw_correct / n, 6),
            "accepted_legal": accepted,
            "legal": legal,
            "legal_rate": round(legal / n, 6),
            "missing": sum(1 for row in arm_rows if row["parsed_column"] is None),
            "invalid": sum(1 for row in arm_rows if row["parsed_column"] is not None
                           and row["parsed_column"] not in row["legal_columns"]),
            "capped": sum(1 for row in arm_rows
                          if row.get("analysis_cap_hit") is True or row.get("decision_cap_hit") is True),
            "status_counts": dict(sorted(statuses.items())),
            "analysis_cap_hits": analysis_caps,
            "decision_cap_hits": decision_caps,
            "analysis_sampled_p50": median_or_none(analysis_tokens),
            "analysis_sampled_p90": round(percentile(analysis_tokens, 0.90), 1) if analysis_tokens else None,
            "analysis_sampled_max": max(analysis_tokens) if analysis_tokens else None,
            "decision_sampled_p50": median_or_none(decision_tokens),
            "time": arm_time_block(arm_rows),
            "analysis_eog": sum(1 for row in arm_rows if row.get("analysis_eog") is True),
            "decision_eog": sum(1 for row in arm_rows if row.get("decision_eog") is True),
            "infra_errors": sum(1 for row in arm_rows if row.get("infra_error")),
            "analysis_stage_calls": sum(
                1 for row in arm_rows
                if row.get("analysis_attempted", row.get("analysis_prompt") is not None)
            ),
            "decision_stage_calls": sum(
                1 for row in arm_rows
                if row.get("decision_attempted", row.get("decision_prompt") is not None)
            ),
        }

    result = {
        "schema": "rtp-phase-g-free-cot-stage1-summary-v1",
        "phase": phase,
        "created_utc": utc_now(),
        "n_positions": len(case_ids),
        "n_rows": len(rows),
        "completeness": completeness,
        "arms": {arm: arm_block(arm) for arm in arms},
        "paired": {
            f"{arm1}_vs_{arm0}": paired_summary(by_case, case_ids, arm1, arm0)
            for arm1, arm0 in contrasts
        },
        "paired_legal": {
            f"{arm1}_vs_{arm0}": paired_summary(by_case, case_ids, arm1, arm0, field="accepted_legal")
            for arm1, arm0 in contrasts
        },
        "paired_raw_diagnostic": {
            f"{arm1}_vs_{arm0}": paired_summary(by_case, case_ids, arm1, arm0, field="raw_move_correct")
            for arm1, arm0 in contrasts
        },
        "mark_fallbacks": None,
        "notes": [
            "No wall-clock deadline was passed to the engine; deadline_ms=0.",
            "No clock primitive is exposed in either arm.",
            "Missing, illegal, capped and infrastructure-failed attempts stay in the denominator.",
            "A raw MOVE in a capped or invariant-failed response is reparsed for diagnostics only; it is not accepted.",
            "The conservative valid-action CDF treats censored/no-valid-action attempts as failures.",
        ],
    }
    return result


def print_summary(summary: dict) -> None:
    print(f"\n=== {summary['phase'].upper()} SUMMARY ({summary['n_positions']} positions) ===", flush=True)
    for arm, block in summary["arms"].items():
        time_block = block["time"]
        print(
            f"  {arm:12s}: correct={block['correct']:3d}/{block['n']} "
            f"({100 * block['correct_rate']:5.1f}%) raw_correct={block['raw_move_correct']:3d} "
            f"legal={block['legal']:3d} missing={block['missing']:3d} invalid={block['invalid']:3d} "
            f"capped={block['capped']:3d} analysis_caps={block['analysis_cap_hits']:3d} "
            f"decision_caps={block['decision_cap_hits']:3d} "
            f"analysis_tok_p50={block['analysis_sampled_p50']} "
            f"accept_p50={time_block['accepted_ms_p50']}ms "
            f"censored={time_block['no_valid_action_censored']}",
            flush=True,
        )
    for name, paired in summary["paired"].items():
        print(
            f"  {name}: lift={paired['lift_pp']:+.1f}pp "
            f"CI(newcombe)={paired['ci95_newcombe']} "
            f"discordant={paired['discordant_pairs']} "
            f"mcnemar_p={paired['mcnemar_exact_two_sided_p']}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Engine (one resident model process, no deadline, no clock primitive)
# ---------------------------------------------------------------------------
class EngineError(RuntimeError):
    pass


class GpuLock:
    """Cross-process single-GPU guard.  Uses an exclusive-create lock file and
    checks whether the recorded PID is still alive before declaring it stale."""

    def __init__(self, path: Path):
        self.path = path
        self.acquired = False
        self.pid = os.getpid()

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not process:
                return False
            ctypes.windll.kernel32.CloseHandle(process)
            return True
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, json.dumps({"pid": self.pid, "started_utc": utc_now()}).encode("utf-8"))
                os.close(fd)
                self.acquired = True
                return self
            except FileExistsError:
                try:
                    holder = json.loads(self.path.read_text(encoding="utf-8"))
                except Exception:
                    holder = {}
                pid = int(holder.get("pid", -1))
                if self._pid_alive(pid):
                    raise SystemExit(
                        f"another Phase G GPU worker is alive (pid {pid}); "
                        f"lock: {self.path}. Refusing to run two model processes."
                    )
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
        raise SystemExit(f"could not acquire GPU lock: {self.path}")

    def __exit__(self, *_):
        if self.acquired:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


class Engine:
    def __init__(self, binary: Path, model: Path, backend: Path, out_dir: Path,
                 n_ctx: int = N_CTX, max_steps: int = MAX_STEPS,
                 timeout_s: float = RESPONSE_TIMEOUT_S):
        environment = dict(os.environ)
        environment["PATH"] = str(backend) + os.pathsep + environment.get("PATH", "")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = out_dir / "engine.log"
        self.log = self.log_path.open("a", encoding="utf-8")
        self.command = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", str(n_ctx),
            "--max-steps", str(max_steps),
            "--post-steps", "0",
            "--temperature", str(TEMPERATURE),
        ]
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=environment,
        )
        self.responses: queue.Queue = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.directory = tempfile.TemporaryDirectory(prefix="prompt-", dir=out_dir)
        self.prompt_path = Path(self.directory.name, "prompt.txt")
        self.timeout_s = timeout_s
        self.max_steps = max_steps

    def _read(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def receive(self, timeout: float):
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty as error:
            raise EngineError(f"engine response timeout after {timeout}s (pid {self.process.pid})") from error
        if line is None:
            raise EngineError(f"engine closed stdout (exit {self.process.poll()})")
        return json.loads(line)

    def __enter__(self):
        try:
            if self.receive(240) != {"ready": True}:
                raise EngineError("engine did not report readiness")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=20)
        finally:
            self.reader.join(timeout=2)
            self.process.stdout.close()
            self.log.close()
            self.directory.cleanup()

    def run(self, identifier: str, prompt: str, seed: int) -> dict:
        self.prompt_path.write_text(prompt, encoding="utf-8", newline="\n")
        fields = [identifier, self.prompt_path.as_posix(), "none", str(seed), "0", "0", "0", "-"]
        self.process.stdin.write("\t".join(fields) + "\n")
        self.process.stdin.flush()
        response = self.receive(self.timeout_s)
        if response.get("id") != identifier:
            raise EngineError(f"unexpected engine reply id: {response.get('id')}")
        if "error" in response:
            raise EngineError(str(response["error"]))
        result = response["result"]
        prompt_ids = result["prompt"]["ids"]
        canonical = result["canonical_ids"]
        generated = canonical[len(prompt_ids):]
        if len(generated) != int(result["counts"]["sampled"]):
            raise EngineError(
                f"decoded-token/count mismatch: {len(generated)} != {result['counts']['sampled']}"
            )
        result["_generated_ids"] = generated
        return result


def result_block(result: dict, cap_steps: int = MAX_STEPS) -> dict:
    sampled = int(result["counts"]["sampled"])
    eog = bool(result["flags"]["eog"])
    return {
        "prompt_text": result["prompt"]["text"],
        "prompt_ids": result["prompt"]["ids"],
        "prompt_n_tokens": int(result["prompt"]["n_tokens"]),
        "prompt_hash": result["prompt"]["hash"],
        "generated_text": result["generated_text"],
        "generated_ids": result["_generated_ids"],
        "sampled": sampled,
        "eog": eog,
        "cap_hit": bool(sampled >= cap_steps and not eog),
        "prefill_ms": round(float(result["timings_ms"]["prefill"]), 3),
        "generate_ms": round(float(result["timings_ms"]["generate"]), 3),
        "total_ms": round(float(result["timings_ms"]["total"]), 3),
        "invariants_ok": bool(result["invariants"]["ok"]),
        "invariant_error": result["invariants"].get("error", ""),
    }


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def row_raw_move_correct(row: dict) -> bool:
    if "raw_move_correct" in row:
        return bool(row["raw_move_correct"])
    raw = row.get("parsed_column")
    legal = raw in row["legal_columns"] if raw is not None else False
    return bool(legal and raw == row["target"])


def normalize_row_diagnostics(row: dict) -> dict:
    """Backward-compatible diagnostics for rows written before the acceptance
    split.  Persisted rows are never mutated; summaries use a shallow copy."""
    normalized = dict(row)
    normalized["raw_move_correct"] = row_raw_move_correct(row)
    if "analysis_attempted" not in normalized:
        normalized["analysis_attempted"] = normalized.get("analysis_prompt") is not None
    if "decision_attempted" not in normalized:
        normalized["decision_attempted"] = normalized.get("decision_prompt") is not None
    return normalized


def score_row(case: dict, row: dict, solver: ConnectFourSolver) -> dict:
    """Attach ground-truth and solver diagnostics.  Ground truth is the unique
    tactical target; the solver is used only to score, never to prompt.

    Raw diagnostic parsing is kept separate from acceptance.  A raw MOVE that
    arrives in a capped or invariant-failed response is still reparsed and
    scored for diagnostics, but it is not accepted for the primary outcome.
    """
    col = row.get("parsed_column")
    legal = col in case["legal_columns"] if col is not None else False
    raw_correct = bool(legal and col == case["target"])
    infra = bool(row.get("infra_error"))
    capped = bool(row.get("analysis_cap_hit")) or bool(row.get("decision_cap_hit"))
    decision_attempted = bool(row.get("decision_attempted"))
    accepted = bool(decision_attempted and not infra and not capped and legal)
    row["legal"] = legal
    row["raw_move_correct"] = raw_correct
    row["accepted_legal"] = accepted
    row["correct"] = bool(accepted and raw_correct)
    if infra:
        row["status"] = "infra_error"
    elif capped:
        row["status"] = "capped"
    elif col is None:
        row["status"] = "missing"
    elif not legal:
        row["status"] = "illegal"
    elif raw_correct:
        row["status"] = "correct"
    else:
        row["status"] = "wrong_legal"
    analysis = solver.analyze_position(case["board"], case["player"], depth=SOLVER_DEPTH)
    if legal:
        info = analysis["columns"][str(col)]
        row["solver"] = {
            "utility": float(info["utility"]),
            "utility_regret": float(info["utility_regret"]),
            "is_optimal": bool(info["is_optimal"]),
            "allows_opp_win1": bool(info["allows_opp_win1"]),
            "optimal_columns": analysis["optimal_columns"],
        }
    else:
        row["solver"] = {
            "utility": -1.0,
            "utility_regret": round(float(analysis["best_utility"]) + 1.0, 4),
            "is_optimal": False,
            "allows_opp_win1": True,
            "optimal_columns": analysis["optimal_columns"],
        }
    return row


def _stage_fields(prefix: str, block: dict | None) -> dict:
    if block is None:
        return {
            f"{prefix}_sampled": None,
            f"{prefix}_prompt_tokens": None,
            f"{prefix}_eog": None,
            f"{prefix}_cap_hit": None,
            f"{prefix}_prefill_ms": None,
            f"{prefix}_generate_ms": None,
            f"{prefix}_total_ms": None,
            f"{prefix}_invariants_ok": None,
            f"{prefix}_invariant_error": None,
        }
    return {
        f"{prefix}_sampled": block["sampled"],
        f"{prefix}_prompt_tokens": block["prompt_n_tokens"],
        f"{prefix}_eog": block["eog"],
        f"{prefix}_cap_hit": block["cap_hit"],
        f"{prefix}_prefill_ms": block["prefill_ms"],
        f"{prefix}_generate_ms": block["generate_ms"],
        f"{prefix}_total_ms": block["total_ms"],
        f"{prefix}_invariants_ok": block["invariants_ok"],
        f"{prefix}_invariant_error": block["invariant_error"],
    }


def make_row(phase: str, case: dict, arm: str, pair_index: int, arm_slot: int,
             analysis_attempted: bool, analysis_prompt_text: str | None,
             analysis_block: dict | None, analysis_error: str | None,
             decision_attempted: bool, decision_prompt_text: str | None,
             decision_block: dict | None, decision_error: str | None,
             handoff_to_receipt_ms: float, infra_error: str | None,
             solver: ConnectFourSolver) -> dict:
    # Both arms use the shared "MOVE:" prefix, so the parser sees the same
    # completed action line.  A failed stage leaves its raw fields absent rather
    # than inventing an empty successful result.
    final_text = (
        ACTION_PREFIX + decision_block["generated_text"]
        if decision_block is not None else None
    )
    parsed = parse_final_move(final_text) if final_text is not None else None
    row = {
        "phase": phase,
        "case_id": case["id"],
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "target_column": case["target"],
        "legal_columns": case["legal_columns"],
        "board_key": case["board_key"],
        "family": case["family"],
        "data_seed": case["data_seed"],
        "block_index": case.get("block_index"),
        "pool_index": case.get("pool_index"),
        "arm": arm,
        "pair_index": pair_index,
        "arm_slot": arm_slot,
        "analysis_attempted": bool(analysis_attempted),
        "decision_attempted": bool(decision_attempted),
        "analysis_note": (
            COT_VARIANTS[arm]["note"]
            if analysis_attempted and arm != "direct" else None
        ),
        "analysis_prompt": analysis_prompt_text,
        "decision_prompt": decision_prompt_text,
        "analysis_text": None if analysis_block is None else analysis_block["generated_text"],
        "final_text": final_text,
        "parsed_column": parsed,
        "format_ok": parsed is not None,
        "handoff_to_receipt_ms": round(handoff_to_receipt_ms, 3),
        "handoff_to_accept_ms": None,
        "analysis_error": analysis_error,
        "decision_error": decision_error,
        "infra_error": infra_error,
        "timestamp_utc": utc_now(),
    }
    row.update(_stage_fields("analysis", analysis_block))
    row.update(_stage_fields("decision", decision_block))
    row["prompt_tokens"] = sum(
        int(block["prompt_n_tokens"])
        for block in (analysis_block, decision_block)
        if block is not None
    )
    row["stage_calls"] = int(bool(analysis_attempted)) + int(bool(decision_attempted))
    if analysis_block is not None:
        row["analysis_generated_ids"] = analysis_block["generated_ids"]
        row["analysis_prompt_ids"] = analysis_block["prompt_ids"]
        row["analysis_prompt_hash"] = analysis_block["prompt_hash"]
    if decision_block is not None:
        row["decision_generated_ids"] = decision_block["generated_ids"]
        row["decision_prompt_ids"] = decision_block["prompt_ids"]
        row["decision_prompt_hash"] = decision_block["prompt_hash"]
    row = score_row(case, row, solver)
    if row["accepted_legal"]:
        row["handoff_to_accept_ms"] = round(handoff_to_receipt_ms, 3)
    return row


def run_one(case: dict, arm: str, phase: str, pair_index: int, arm_slot: int,
            engine: Engine, solver: ConnectFourSolver) -> dict:
    analysis_attempted = arm != "direct"
    analysis_prompt_text = None
    analysis_block = None
    analysis_error = None
    analysis_text = None
    decision_attempted = False
    decision_prompt_text = None
    decision_block = None
    decision_error = None
    infra_errors = []
    t_handoff = time.perf_counter()

    if analysis_attempted:
        analysis_prompt_text = analysis_prompt(case, arm)
        try:
            result = engine.run(
                f"{phase}-{case['id']}-{arm}-analysis", analysis_prompt_text, case["data_seed"]
            )
            analysis_block = result_block(result, engine.max_steps)
            analysis_text = analysis_block["generated_text"]
            if not analysis_block["invariants_ok"]:
                analysis_error = "invariant failure: " + analysis_block["invariant_error"]
        except Exception as error:  # auditable, never dropped
            analysis_error = f"{type(error).__name__}: {error}"
        if analysis_error:
            infra_errors.append("analysis: " + analysis_error)

    if not analysis_error:
        decision_attempted = True
        decision_prompt_text = final_prompt(case, analysis_text)
        try:
            result = engine.run(
                f"{phase}-{case['id']}-{arm}-decision", decision_prompt_text, case["data_seed"]
            )
            decision_block = result_block(result, engine.max_steps)
            if not decision_block["invariants_ok"]:
                decision_error = "invariant failure: " + decision_block["invariant_error"]
        except Exception as error:  # auditable, never dropped
            decision_error = f"{type(error).__name__}: {error}"
        if decision_error:
            infra_errors.append("decision: " + decision_error)

    receipt_ms = (time.perf_counter() - t_handoff) * 1000.0
    infra_error = " | ".join(infra_errors) if infra_errors else None
    return make_row(
        phase, case, arm, pair_index, arm_slot,
        analysis_attempted, analysis_prompt_text, analysis_block, analysis_error,
        decision_attempted, decision_prompt_text, decision_block, decision_error,
        receipt_ms, infra_error, solver,
    )


def engine_config(args) -> dict:
    return {
        "model": str(args.model.resolve()),
        "binary": str(args.binary.resolve()),
        "backend": str(args.backend.resolve()),
        "n_ctx": args.n_ctx,
        "max_steps": args.max_steps,
        "temperature": TEMPERATURE,
        "post_steps": 0,
        "trigger": "none",
        "deadline_ms": 0,
        "clock_primitive_exposed": False,
        "response_timeout_s": args.response_timeout,
        "sampling": "greedy",
    }


def write_manifest(root: Path, phase: str, status: str, **extra) -> None:
    path = root / "manifest.json"
    manifest = {}
    if path.is_file():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.setdefault("schema", "rtp-phase-g-free-cot-manifest-v1")
    manifest.setdefault("phases", {})
    entry = manifest["phases"].setdefault(phase, {})
    entry.update({"status": status, "updated_utc": utc_now(), **extra})
    manifest["updated_utc"] = utc_now()
    manifest["selected_phase"] = phase
    atomic_write_json(path, manifest)


def create_schedule(cases: list[dict], arms: list[str], seed: int,
                    balance_arm_order: bool = True) -> list[dict]:
    rng = random.Random(seed)
    pair_order = list(cases)
    rng.shuffle(pair_order)
    schedule = []
    if balance_arm_order and len(arms) == 2:
        firsts = [arms[0]] * (len(pair_order) // 2) + [arms[1]] * (len(pair_order) - len(pair_order) // 2)
        rng.shuffle(firsts)
        for index, case in enumerate(pair_order):
            order = [firsts[index], [arm for arm in arms if arm != firsts[index]][0]]
            schedule.append({"pair_index": index, "case_id": case["id"], "arm_order": order})
        return schedule
    permutations = list(itertools.permutations(arms))
    rng.shuffle(permutations)
    for index, case in enumerate(pair_order):
        order = list(permutations[index % len(permutations)])
        schedule.append({"pair_index": index, "case_id": case["id"], "arm_order": order})
    return schedule


def run_phase(args, root: Path, phase: str, cases: list[dict], arms: list[str],
              schedule: list[dict], out_dir: Path, schedule_seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    case_map = {case["id"]: case for case in cases}
    if set(case_map) != {item["case_id"] for item in schedule}:
        raise RuntimeError(f"{phase}: schedule does not cover the case set exactly")
    for item in schedule:
        if list(item["arm_order"]) != list(arms) and set(item["arm_order"]) != set(arms):
            raise RuntimeError(f"{phase}: schedule arm order {item['arm_order']} does not match {arms}")

    runs_path = out_dir / "runs.jsonl"
    rows, recovered = load_jsonl(runs_path)
    if recovered:
        print(f"[{phase}] recovered and truncated {recovered} trailing partial bytes", flush=True)
    expected_keys = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
    row_counts = Counter((row.get("case_id"), row.get("arm")) for row in rows)
    duplicates = {key: value for key, value in row_counts.items() if value > 1}
    if duplicates:
        raise RuntimeError(f"{phase}: refusing to resume over duplicate rows, e.g. {list(duplicates)[:3]}")
    outside = set(row_counts) - expected_keys
    if outside:
        raise RuntimeError(f"{phase}: refusing to resume with rows outside the schedule, e.g. {sorted(outside)[:3]}")
    done = set(row_counts)
    total = len(cases) * len(arms)
    print(f"[{phase}] {len(done)}/{total} rows already present; resuming", flush=True)

    model_sha = file_sha256(args.model)
    binary_sha = file_sha256(args.binary)
    config = {
        "schema": "rtp-phase-g-free-cot-run-v1",
        "created_utc": utc_now(),
        "phase": phase,
        "arms": arms,
        "positions": len(cases),
        "schedule_seed": schedule_seed,
        "schedule": schedule,
        "engine": engine_config(args),
        "model_sha256": model_sha,
        "model_bytes": args.model.stat().st_size,
        "binary_sha256": binary_sha,
        "prompts": {
            "analysis_system": ANALYSIS_SYSTEM,
            "analysis_free": ANALYSIS_FREE,
            "note_control": NOTE_CONTROL,
            "note_stop": NOTE_STOP,
            "final_system": FINAL_SYSTEM,
            "final_rules": FINAL_RULES,
            "action_prefix": ACTION_PREFIX,
        },
        "parser": {
            "module": "phase_g_four_in_a_row_untimed_eval.parse_final_move",
            "regex": MOVE_LINE.pattern,
            "rule": "last non-empty line must be a MOVE line; otherwise missing",
        },
        "outcome": {
            "primary": "parsed final column equals the unique tactical target (a legal correct move)",
            "denominator": "all scheduled attempts; missing/illegal/cap/infra errors count as incorrect",
            "ground_truth": "exact rules oracle tactical_target(board, player); solver only scores",
        },
        "notes": [
            "deadline_ms=0 and no clock primitive; Stage 1 has no wall-clock cutoff.",
            "Both arms use the same board view, final system/user rules, prefix and parser.",
            "The CoT final decision inserts only its own freely generated analysis text.",
            "Warm-up calls are written separately to warmups.jsonl and never scored.",
        ],
    }
    config_path = out_dir / "config.json"
    if config_path.is_file():
        prior_config = json.loads(config_path.read_text(encoding="utf-8"))
        for field in ("arms", "positions", "schedule", "model_sha256", "binary_sha256",
                      "engine", "prompts", "parser", "outcome"):
            if prior_config.get(field) != config.get(field):
                raise RuntimeError(
                    f"{phase}: refusing to resume because config.json field '{field}' "
                    "does not match the current invocation"
                )
        config = prior_config
    else:
        write_json(config_path, config)
    write_manifest(root, phase, "running", out_dir=str(out_dir), done=len(done), total=total,
                   command=" ".join([sys.executable, str(Path(__file__).resolve()), phase, "--dir", str(root)]))

    solver = ConnectFourSolver(depth=SOLVER_DEPTH)
    consecutive_infra = 0
    with GpuLock(GPU_LOCK), Engine(
        args.binary, args.model, args.backend, out_dir,
        n_ctx=args.n_ctx, max_steps=args.max_steps, timeout_s=args.response_timeout,
    ) as engine:
        # Two discarded warm-ups, kept separate from the scored rows.
        warm_path = out_dir / "warmups.jsonl"
        with warm_path.open("a", encoding="utf-8") as warm_stream:
            for warm_index in range(2):
                warm_case = cases[warm_index % len(cases)]
                warm_prompt = final_prompt(warm_case, None)
                t0 = time.perf_counter()
                try:
                    result = engine.run(f"{phase}-warmup-{warm_index}", warm_prompt, 990000 + warm_index)
                    block = result_block(result)
                    warm_row = {
                        "phase": phase, "warmup": warm_index, "discarded": True,
                        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "sampled": block["sampled"], "eog": block["eog"],
                        "prompt_n_tokens": block["prompt_n_tokens"],
                        "invariants_ok": block["invariants_ok"],
                        "timestamp_utc": utc_now(),
                    }
                except Exception as error:
                    warm_row = {
                        "phase": phase, "warmup": warm_index, "discarded": True,
                        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "infra_error": f"{type(error).__name__}: {error}",
                        "timestamp_utc": utc_now(),
                    }
                warm_stream.write(json.dumps(warm_row, ensure_ascii=False) + "\n")
                warm_stream.flush()
        print(f"[{phase}] warm-ups complete; starting scored work", flush=True)

        scored = 0
        with runs_path.open("a", encoding="utf-8") as stream:
            for item in schedule:
                case = case_map[item["case_id"]]
                for arm_slot, arm in enumerate(item["arm_order"]):
                    if (case["id"], arm) in done:
                        continue
                    row = run_one(
                        case, arm, phase, item["pair_index"], arm_slot, engine, solver,
                    )
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    rows.append(row)
                    done.add((case["id"], arm))
                    scored += 1
                    if row["infra_error"]:
                        consecutive_infra += 1
                    else:
                        consecutive_infra = 0
                    if len(done) % 5 == 0:
                        write_manifest(
                            root, phase, "running", out_dir=str(out_dir),
                            done=len(done), total=total,
                            last_case=case["id"], last_arm=arm,
                            last_status=row["status"],
                        )
                    print(
                        f"  [{phase}] {len(done):4d}/{total} {case['id']} {arm:11s} "
                        f"status={row['status']:11s} col={row['parsed_column']} "
                        f"target={row['target']} tok={row['analysis_sampled']}+{row['decision_sampled']} "
                        f"cap={row['analysis_cap_hit']}/{row['decision_cap_hit']} "
                        f"accept={row['handoff_to_accept_ms']}",
                        flush=True,
                    )
                    if consecutive_infra >= 3:
                        write_manifest(root, phase, "infrastructure_failure", out_dir=str(out_dir),
                                       done=len(done), total=total,
                                       error="three consecutive engine failures; aborting")
                        raise SystemExit(
                            "three consecutive engine failures; aborting and leaving runs.jsonl for audit"
                        )
                write_manifest(root, phase, "running", out_dir=str(out_dir),
                               done=len(done), total=total, last_case=case["id"])

    summary = summarize(rows, cases, arms, contrasts_for(phase, arms), phase)
    if phase == "dev":
        summary["dev_diagnostics"] = dev_diagnostics(rows, cases)
    write_json(out_dir / "summary.json", summary)
    write_manifest(root, phase, "complete", out_dir=str(out_dir), done=len(done), total=total,
                   summary=str(out_dir / "summary.json"))
    print_summary(summary)
    if phase != "smoke":
        try:
            audit_phase(root, phase)
        except BaseException as error:
            write_manifest(root, phase, "audit_failed", out_dir=str(out_dir), error=str(error))
            raise
        write_manifest(root, phase, "complete_audited", out_dir=str(out_dir), done=len(done), total=total,
                       summary=str(out_dir / "summary.json"))


def contrasts_for(phase: str, arms: list[str]) -> list[tuple[str, str]]:
    if phase == "dev":
        return [("cot_stop", "direct"), ("cot_control", "direct"), ("cot_stop", "cot_control")]
    return [(arm, "direct") for arm in arms if arm != "direct"]


def dev_diagnostics(rows: list[dict], cases: list[dict]) -> dict:
    by_case: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["arm"]] = row
    case_ids = [case["id"] for case in cases]
    prompt_diffs = {}
    missing_prompt_pairs = 0
    for cot_arm in ("cot_stop", "cot_control"):
        diffs = []
        for case_id in case_ids:
            direct = by_case[case_id]["direct"]
            cot = by_case[case_id][cot_arm]
            direct_tokens = direct.get("decision_prompt_tokens")
            cot_tokens = cot.get("decision_prompt_tokens")
            if direct_tokens is None or cot_tokens is None:
                missing_prompt_pairs += 1
                continue
            diffs.append(cot_tokens - direct_tokens)
        prompt_diffs[cot_arm] = {
            "decision_minus_direct_tokens_min": min(diffs) if diffs else None,
            "decision_minus_direct_tokens_max": max(diffs) if diffs else None,
            "decision_minus_direct_tokens_median": statistics.median(diffs) if diffs else None,
            "pairs_with_missing_prompt_tokens": len(case_ids) - len(diffs),
        }
    analysis_diffs = []
    for case_id in case_ids:
        stop_tokens = by_case[case_id]["cot_stop"].get("analysis_prompt_tokens")
        control_tokens = by_case[case_id]["cot_control"].get("analysis_prompt_tokens")
        if stop_tokens is not None and control_tokens is not None:
            analysis_diffs.append(stop_tokens - control_tokens)
    return {
        "decision_prompt_token_deltas_vs_direct": prompt_diffs,
        "analysis_prompt_token_delta_stop_minus_control": (
            analysis_diffs[0] if analysis_diffs else None
        ),
        "analysis_prompt_token_diff_stop_minus_control": analysis_diffs,
        "pairs_with_missing_prompt_tokens": missing_prompt_pairs,
    }


def cmd_dev(args) -> None:
    root: Path = args.dir
    dataset = root / "dataset"
    lock = json.loads((dataset / "dataset-lock.json").read_text(encoding="utf-8"))
    dev_path = dataset / "positions-dev.json"
    if file_sha256(dev_path) != lock["files"]["dev"]["sha256"]:
        raise SystemExit("dev dataset hash does not match dataset lock")
    cases = json.loads(dev_path.read_text(encoding="utf-8"))
    if len(cases) != DEV_TOTAL:
        raise SystemExit(f"expected {DEV_TOTAL} dev positions, found {len(cases)}")

    out_dir = root / "dev"
    schedule_path = out_dir / "schedule.json"
    if schedule_path.is_file():
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))["schedule"]
    else:
        schedule = create_schedule(cases, list(DEV_ARMS), args.schedule_seed, balance_arm_order=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(schedule_path, {
            "schema": "rtp-phase-g-free-cot-dev-schedule-v1",
            "seed": args.schedule_seed,
            "arms": list(DEV_ARMS),
            "schedule": schedule,
        })
    run_phase(args, root, "dev", cases, list(DEV_ARMS), schedule, out_dir, args.schedule_seed)


# ---------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------
def choose_cot_variant(dev_summary: dict) -> dict:
    arms = dev_summary["arms"]
    stop = arms["cot_stop"]
    control = arms["cot_control"]
    if stop["correct"] != control["correct"]:
        chosen = "cot_stop" if stop["correct"] > control["correct"] else "cot_control"
        reason = "higher dev correct-legal count"
    elif stop["analysis_cap_hits"] != control["analysis_cap_hits"]:
        chosen = "cot_stop" if stop["analysis_cap_hits"] < control["analysis_cap_hits"] else "cot_control"
        reason = "tied correctness; fewer analysis cap hits"
    else:
        stop_time = stop["time"]["accepted_ms_p50"] or float("inf")
        control_time = control["time"]["accepted_ms_p50"] or float("inf")
        if stop_time != control_time:
            chosen = "cot_stop" if stop_time < control_time else "cot_control"
            reason = "tied correctness and caps; shorter median accepted-action time"
        else:
            chosen = "cot_control"
            reason = "exact tie; conservatively keep the neutral control note"
    return {"chosen": chosen, "reason": reason}


def sample_size(q: float) -> dict:
    raw = ((Z_ALPHA + Z_POWER) ** 2) * q / (LIFT_TARGET ** 2)
    rounded = max(MIN_PAIRS, HELDOUT_BLOCK_SIZE * math.ceil(raw / HELDOUT_BLOCK_SIZE))
    return {
        "formula": "n = ceil((z_(1-alpha/2)+z_(1-beta))^2 * q / delta^2), rounded up to a multiple of 14, minimum 112",
        "alpha": 0.05,
        "power": 0.80,
        "delta_lift": LIFT_TARGET,
        "q_used": round(q, 6),
        "n_raw": round(raw, 3),
        "n_pairs": rounded,
        "assumptions": [
            "two-sided alpha=0.05, power=0.80, normal approximation for a paired binary difference",
            "q is the dev discordance rate p01+p10; it is estimated from 28 pairs and is coarse",
            "q_used is the larger of the two dev CoT-vs-Direct discordance rates to avoid winner's-curse under-sizing",
            "the minimum of 112 is applied even when the formula is smaller",
        ],
    }


def cmd_freeze(args) -> None:
    root: Path = args.dir
    lock_path = root / "stage1-lock.json"
    if lock_path.exists():
        raise SystemExit(f"Stage 1 lock already exists and is immutable: {lock_path}")
    dataset_lock = json.loads((root / "dataset/dataset-lock.json").read_text(encoding="utf-8"))
    dev_cases = json.loads((root / "dataset/positions-dev.json").read_text(encoding="utf-8"))
    dev_rows, recovered = load_jsonl(root / "dev/runs.jsonl")
    if recovered:
        print(f"[freeze] recovered and truncated {recovered} trailing partial bytes", flush=True)
    try:
        validate_run_set(dev_rows, dev_cases, list(DEV_ARMS), "dev")
    except RuntimeError as error:
        raise SystemExit(f"refusing to freeze before the complete dev grid: {error}") from error
    dev_summary = json.loads((root / "dev/summary.json").read_text(encoding="utf-8"))
    dev_config = json.loads((root / "dev/config.json").read_text(encoding="utf-8"))
    if dev_summary["n_positions"] != DEV_TOTAL:
        raise SystemExit("dev summary is not the full 28-position split")
    if not dev_summary.get("completeness", {}).get("complete"):
        raise SystemExit("dev summary is not marked complete")

    choice = choose_cot_variant(dev_summary)
    chosen = choice["chosen"]
    q_stop = dev_summary["paired"]["cot_stop_vs_direct"]["discordance_rate"]
    q_control = dev_summary["paired"]["cot_control_vs_direct"]["discordance_rate"]
    q_used = max(q_stop, q_control)
    sizing = sample_size(q_used)

    pool_path = root / "dataset/heldout-pool.json"
    pool_sha = file_sha256(pool_path)
    if pool_sha != dataset_lock["files"]["heldout_pool"]["sha256"]:
        raise SystemExit("held-out pool hash does not match dataset lock")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    n_pairs = sizing["n_pairs"]
    if n_pairs > len(pool):
        raise SystemExit(f"required N={n_pairs} exceeds frozen pool of {len(pool)}; regenerate a larger pool")
    selected = pool[:n_pairs]
    if len({case["data_seed"] for case in selected}) != n_pairs:
        raise SystemExit("held-out selection contains duplicate source games")
    if len({case["board_key"] for case in selected}) != n_pairs:
        raise SystemExit("held-out selection contains duplicate boards")
    blocks = n_pairs // HELDOUT_BLOCK_SIZE
    if Counter(case["player"] for case in selected) != Counter({"X": n_pairs // 2, "O": n_pairs // 2}):
        raise SystemExit(f"held-out overall marks are not balanced for N={n_pairs}")
    for kind in ("win", "block"):
        subset = [case for case in selected if case["kind"] == kind]
        if len(subset) != 7 * blocks:
            raise SystemExit(f"held-out {kind} count is not balanced for N={n_pairs}")
        if dict(Counter(case["target"] for case in subset)) != {column: blocks for column in range(1, 8)}:
            raise SystemExit(f"held-out {kind} target columns are not balanced for N={n_pairs}")
        marks = Counter(case["player"] for case in subset)
        if abs(marks.get("X", 0) - marks.get("O", 0)) > 1:
            raise SystemExit(f"held-out {kind} marks are not near-balanced for N={n_pairs}")
    heldout_dir = root / "heldout"
    heldout_dir.mkdir(parents=True, exist_ok=True)
    heldout_path = heldout_dir / "positions-heldout.json"
    write_json(heldout_path, selected)
    heldout_sha = file_sha256(heldout_path)

    rng = random.Random(args.pair_order_seed)
    pair_order = list(selected)
    rng.shuffle(pair_order)
    arm_first = ["direct"] * (n_pairs // 2) + [chosen] * (n_pairs - n_pairs // 2)
    rng.shuffle(arm_first)
    schedule = []
    for index, case in enumerate(pair_order):
        order = [arm_first[index], chosen if arm_first[index] == "direct" else "direct"]
        schedule.append({"pair_index": index, "case_id": case["id"], "arm_order": order})
    write_json(heldout_dir / "schedule.json", {
        "schema": "rtp-phase-g-free-cot-heldout-schedule-v1",
        "seed": args.pair_order_seed,
        "arms": ["direct", chosen],
        "schedule": schedule,
    })

    dev_time = dev_summary["arms"]
    def _time_median(block: dict) -> float:
        return float(
            block["time"]["accepted_ms_p50"]
            or block["time"]["receipt_ms_p50"]
            or 0.0
        )
    pair_seconds = (
        _time_median(dev_time["direct"]) + _time_median(dev_time[chosen])
    ) / 1000.0
    runtime_hours = n_pairs * pair_seconds / 3600.0
    lock = {
        "schema": "rtp-phase-g-free-cot-stage1-lock-v1",
        "created_utc": utc_now(),
        "design": {
            "dev_positions": DEV_TOTAL,
            "dev_arms": list(DEV_ARMS),
            "heldout_pairs": n_pairs,
            "heldout_arms": ["direct", chosen],
            "chosen_cot_variant": chosen,
            "choice": choice,
            "choice_rule": "higher dev correct count; then fewer analysis caps; then shorter median accepted time; then control",
            "one_pair_per_source_game": True,
        },
        "model": {
            "path": dev_config["engine"]["model"],
            "sha256": dev_config["model_sha256"],
            "bytes": dev_config["model_bytes"],
        },
        "binary": {
            "path": dev_config["engine"]["binary"],
            "sha256": dev_config["binary_sha256"],
        },
        "backend": dev_config["engine"]["backend"],
        "engine": dev_config["engine"],
        "prompts": dev_config["prompts"],
        "parser": dev_config["parser"],
        "outcome": dev_config["outcome"],
        "gate": {
            "minimum_observed_lift_pp": 10.0,
            "ci_method": "Newcombe hybrid score (method 10), two-sided 95%",
            "mcnemar": "exact two-sided",
            "pass_rule": "observed paired lift >= 10.0 pp AND Newcombe 95% CI lower bound > 0",
            "stage2_authorized_only_if": "pass_rule is satisfied on the frozen held-out pairs",
        },
        "sample_size": sizing,
        "dev": {
            "positions_sha256": dataset_lock["files"]["dev"]["sha256"],
            "runs_sha256": file_sha256(root / "dev/runs.jsonl"),
            "summary_sha256": file_sha256(root / "dev/summary.json"),
            "q_stop_vs_direct": q_stop,
            "q_control_vs_direct": q_control,
        },
        "heldout": {
            "pool_sha256": pool_sha,
            "positions_sha256": heldout_sha,
            "positions": n_pairs,
            "schedule": schedule,
            "pair_order_seed": args.pair_order_seed,
        },
        "practical": {
            "estimated_pair_seconds_from_dev_medians": round(pair_seconds, 3),
            "estimated_gpu_hours_from_dev_medians": round(runtime_hours, 3),
            "note": "Estimate only; the frozen N and the gate are not reduced to fit this estimate.",
        },
        "statistics": {
            "bootstrap_seed": BOOT_SEED,
            "bootstrap_resamples": N_BOOT,
            "solver_depth": SOLVER_DEPTH,
        },
    }
    write_json(lock_path, lock)
    write_json(root / "stage1-lock.sha256", {"sha256": file_sha256(lock_path), "path": str(lock_path.resolve())})
    write_manifest(root, "freeze", "complete", lock=str(lock_path), n_pairs=n_pairs,
                   chosen_cot_variant=chosen, estimated_gpu_hours=round(runtime_hours, 3))
    print(json.dumps({
        "chosen_cot_variant": chosen,
        "reason": choice["reason"],
        "q_stop": q_stop,
        "q_control": q_control,
        "q_used": q_used,
        "n_pairs": n_pairs,
        "estimated_gpu_hours": round(runtime_hours, 3),
        "lock": str(lock_path),
    }, indent=2), flush=True)


def cmd_heldout(args) -> None:
    root: Path = args.dir
    lock_path = root / "stage1-lock.json"
    if not lock_path.is_file():
        raise SystemExit("refusing held-out run: stage1-lock.json does not exist")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if file_sha256(args.model) != lock["model"]["sha256"]:
        raise SystemExit("model SHA-256 does not match the Stage 1 lock")
    if file_sha256(args.binary) != lock["binary"]["sha256"]:
        raise SystemExit("binary SHA-256 does not match the Stage 1 lock")
    heldout_dir = root / "heldout"
    positions_path = heldout_dir / "positions-heldout.json"
    if file_sha256(positions_path) != lock["heldout"]["positions_sha256"]:
        raise SystemExit("held-out positions hash does not match the Stage 1 lock")
    cases = json.loads(positions_path.read_text(encoding="utf-8"))
    if len(cases) != lock["heldout"]["positions"]:
        raise SystemExit("held-out position count does not match the Stage 1 lock")
    schedule = lock["heldout"]["schedule"]
    chosen = lock["design"]["chosen_cot_variant"]
    expected_arms = ["direct", chosen]
    # Enforce the frozen engine configuration unless explicitly auditing a
    # mismatch (which would invalidate the confirmatory claim).
    for key, value in (
        ("n_ctx", lock["engine"]["n_ctx"]),
        ("max_steps", lock["engine"]["max_steps"]),
        ("response_timeout", lock["engine"]["response_timeout_s"]),
    ):
        if getattr(args, key) != value:
            raise SystemExit(f"{key}={getattr(args, key)} does not match frozen value {value}")
    run_phase(args, root, "heldout", cases, expected_arms, schedule, heldout_dir,
              lock["heldout"]["pair_order_seed"])


# ---------------------------------------------------------------------------
# Stage 1 gate
# ---------------------------------------------------------------------------
def evaluate_gate(contrast: dict, required_pairs: int) -> dict:
    """Pre-specified Stage 1 gate.  A partial or undersized run can never pass."""
    complete = bool(
        required_pairs >= MIN_PAIRS
        and contrast.get("n_pairs") == required_pairs
    )
    ci_low = contrast["ci95_newcombe"][0]
    lift_ok = contrast["lift_pp"] >= 10.0
    ci_ok = ci_low > 0.0
    gate = {
        "observed_lift_pp": contrast["lift_pp"],
        "minimum_lift_pp": 10.0,
        "ci_method": contrast.get("ci_method", "Newcombe hybrid score (method 10)"),
        "ci95": contrast["ci95_newcombe"],
        "ci_lower": ci_low,
        "mcnemar_exact_two_sided_p": contrast["mcnemar_exact_two_sided_p"],
        "n_pairs": contrast.get("n_pairs"),
        "required_pairs": required_pairs,
        "complete_pairs": complete,
        "lift_ok": bool(lift_ok),
        "ci_ok": bool(ci_ok),
    }
    gate["passed"] = bool(complete and lift_ok and ci_ok)
    gate["stage2_authorized"] = gate["passed"]
    if not complete:
        gate["verdict"] = "INCOMPLETE_OR_UNDERSIZED"
    elif gate["passed"]:
        gate["verdict"] = "PASS"
    elif lift_ok:
        gate["verdict"] = "FAIL_CI_NOT_ABOVE_ZERO"
    else:
        gate["verdict"] = "FAIL_LIFT_BELOW_10PP"
    return gate


def cmd_analyze(args) -> None:
    root: Path = args.dir
    if args.phase == "dev":
        out_dir = root / "dev"
        cases = json.loads((root / "dataset/positions-dev.json").read_text(encoding="utf-8"))
        arms = list(DEV_ARMS)
        required_pairs = None
    else:
        lock_path = root / "stage1-lock.json"
        if not lock_path.is_file():
            raise SystemExit("no Stage 1 lock; refusing to analyze held-out")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        out_dir = root / "heldout"
        cases = json.loads((out_dir / "positions-heldout.json").read_text(encoding="utf-8"))
        arms = ["direct", lock["design"]["chosen_cot_variant"]]
        required_pairs = int(lock["heldout"]["positions"])
    rows, recovered = load_jsonl(out_dir / "runs.jsonl")
    if recovered:
        print(f"[{args.phase}] recovered and truncated {recovered} trailing partial bytes", flush=True)
    expected_rows = len(cases) * len(arms)
    if len(rows) != expected_rows:
        raise SystemExit(
            f"refusing to analyze {args.phase}: {len(rows)}/{expected_rows} rows present; "
            "partial runs are never summarized or gated"
        )
    summary = summarize(rows, cases, arms, contrasts_for(args.phase, arms), args.phase)
    write_json(out_dir / "summary.json", summary)
    if args.phase == "dev":
        summary["dev_diagnostics"] = dev_diagnostics(rows, cases)
        write_json(out_dir / "summary.json", summary)
    print_summary(summary)

    if args.phase == "heldout":
        assert required_pairs is not None
        contrast = summary["paired"][f"{arms[1]}_vs_direct"]
        gate = evaluate_gate(contrast, required_pairs)
        summary["gate"] = gate
        summary["stage1_only"] = True
        summary["stage2_note"] = (
            "Stage 2 was NOT run. If and only if this gate passes, Stage 2 may reuse the dev "
            "free-CoT legal-action median T and examine 2T/3 and 3T/4; that requires a separate "
            "token-step/callback runner for real wall cutoffs and is outside this artifact."
        )
        write_json(out_dir / "summary.json", summary)
        print(json.dumps(gate, indent=2), flush=True)
        write_manifest(root, "heldout", "analyzed", gate=gate,
                       verdict=gate["verdict"], stage2_authorized=gate["stage2_authorized"])


# ---------------------------------------------------------------------------
# Fail-closed audit
# ---------------------------------------------------------------------------
def _row_attempted(row: dict, stage: str) -> bool:
    key = f"{stage}_attempted"
    if key in row:
        return bool(row[key])
    return row.get(f"{stage}_prompt") is not None


def _expected_status(row: dict, raw: int | None, legal: bool, raw_correct: bool) -> str:
    if row.get("infra_error"):
        return "infra_error"
    if row.get("analysis_cap_hit") is True or row.get("decision_cap_hit") is True:
        return "capped"
    if raw is None:
        return "missing"
    if not legal:
        return "illegal"
    if raw_correct:
        return "correct"
    return "wrong_legal"


def audit_rows(out_dir: Path, cases: list[dict], arms: list[str],
               config: dict, phase: str) -> None:
    """Recompute prompts, parsing, acceptance, caps and summary from raw files.

    Raw diagnostic parsing is intentionally separate from acceptance: a raw
    MOVE inside an invariant-failed or capped response must remain visible and
    reparsable, but it is not an accepted legal action.  A stage that was never
    attempted has no fabricated prompt or completion.
    """
    case_map = {case["id"]: case for case in cases}
    rows, _ = load_jsonl(out_dir / "runs.jsonl")
    if len(rows) != len(cases) * len(arms):
        raise SystemExit(f"audit: expected {len(cases) * len(arms)} rows, found {len(rows)}")
    seen = set()
    for row in rows:
        key = (row["case_id"], row["arm"])
        if key in seen:
            raise SystemExit(f"audit: duplicate row {key}")
        seen.add(key)
        case = case_map[row["case_id"]]
        if row["target"] != case["target"] or row["board_key"] != case["board_key"]:
            raise SystemExit(f"audit: ground-truth mismatch {key}")

        analysis_attempted = _row_attempted(row, "analysis")
        decision_attempted = _row_attempted(row, "decision")
        if row["arm"] == "direct":
            if analysis_attempted:
                raise SystemExit(f"audit: direct arm attempted analysis {key}")
            if row.get("analysis_prompt") is not None or row.get("analysis_text") is not None:
                raise SystemExit(f"audit: direct arm carries analysis {key}")
            if row.get("analysis_note") is not None:
                raise SystemExit(f"audit: direct arm carries analysis note {key}")
        else:
            if not analysis_attempted:
                raise SystemExit(f"audit: CoT arm did not attempt analysis {key}")
            expected_analysis = analysis_prompt(case, row["arm"])
            if row.get("analysis_prompt") != expected_analysis:
                raise SystemExit(f"audit: analysis prompt mismatch {key}")
            if row.get("analysis_note") != COT_VARIANTS[row["arm"]]["note"]:
                raise SystemExit(f"audit: analysis note mismatch {key}")

        # An analysis failure must stop before the decision stage.
        if analysis_attempted and row.get("analysis_error") and decision_attempted:
            raise SystemExit(f"audit: decision attempted after analysis failure {key}")

        if decision_attempted:
            if row.get("decision_prompt") is None:
                raise SystemExit(f"audit: decision attempted without prompt {key}")
            if row["arm"] == "direct":
                rebuilt_decision = final_prompt(case, None)
            else:
                if row.get("analysis_text") is None:
                    raise SystemExit(f"audit: decision attempted without analysis text {key}")
                rebuilt_decision = final_prompt(case, row["analysis_text"])
            if row.get("decision_prompt") != rebuilt_decision:
                raise SystemExit(f"audit: decision prompt mismatch {key}")
        else:
            if row.get("decision_prompt") is not None:
                raise SystemExit(f"audit: un-attempted decision carries a prompt {key}")
            if row.get("final_text") is not None or row.get("parsed_column") is not None:
                raise SystemExit(f"audit: un-attempted decision carries a raw action {key}")
            if row.get("decision_generated_ids") not in (None, []):
                raise SystemExit(f"audit: un-attempted decision carries tokens {key}")
            if not row.get("infra_error"):
                raise SystemExit(f"audit: no decision attempted without an infrastructure error {key}")

        # Stage token/cap/invariant consistency.  A failed stage may have no
        # block; a stage that did return a block must match its raw counts.
        for stage, attempted in (("analysis", analysis_attempted),
                                 ("decision", decision_attempted)):
            ids = row.get(f"{stage}_generated_ids")
            sampled = row.get(f"{stage}_sampled")
            block_present = ids is not None or sampled is not None
            if not attempted:
                if block_present:
                    raise SystemExit(f"audit: un-attempted {stage} carries a block {key}")
                continue
            if not block_present:
                if not row.get(f"{stage}_error"):
                    raise SystemExit(f"audit: {stage} has neither a block nor an error {key}")
                if stage == "analysis" and row.get("analysis_text") is not None:
                    raise SystemExit(f"audit: failed analysis carries text {key}")
                if stage == "decision" and (
                    row.get("final_text") is not None or row.get("parsed_column") is not None
                ):
                    raise SystemExit(f"audit: failed decision carries a raw action {key}")
                continue
            if ids is None or sampled is None:
                raise SystemExit(f"audit: {stage} block is incomplete {key}")
            if len(ids) != sampled:
                raise SystemExit(f"audit: {stage} token/count mismatch {key}")
            cap = bool(sampled >= config["engine"]["max_steps"] and not row.get(f"{stage}_eog"))
            if cap != bool(row.get(f"{stage}_cap_hit")):
                raise SystemExit(f"audit: {stage} cap flag mismatch {key}")
            if row.get(f"{stage}_invariants_ok") is False and not row.get("infra_error"):
                raise SystemExit(f"audit: {stage} invariant failure lacks infra_error {key}")

        raw = parse_final_move(row["final_text"]) if row.get("final_text") is not None else None
        if raw != row.get("parsed_column"):
            raise SystemExit(f"audit: parser mismatch {key}: {raw} != {row.get('parsed_column')}")
        if bool(row.get("format_ok")) != (raw is not None):
            raise SystemExit(f"audit: format flag mismatch {key}")

        legal = raw in case["legal_columns"] if raw is not None else False
        raw_correct = bool(legal and raw == case["target"])
        infra = bool(row.get("infra_error"))
        capped = bool(row.get("analysis_cap_hit")) or bool(row.get("decision_cap_hit"))
        accepted = bool(decision_attempted and not infra and not capped and legal)
        if bool(row.get("accepted_legal")) != accepted:
            raise SystemExit(f"audit: acceptance mismatch {key}")
        if "raw_move_correct" in row and bool(row["raw_move_correct"]) != raw_correct:
            raise SystemExit(f"audit: raw diagnostic correctness mismatch {key}")
        if bool(row.get("correct")) != bool(accepted and raw_correct):
            raise SystemExit(f"audit: correctness mismatch {key}")
        if row.get("status") != _expected_status(row, raw, legal, raw_correct):
            raise SystemExit(f"audit: status mismatch {key}: {row.get('status')}")
        if accepted and row.get("handoff_to_accept_ms") is None:
            raise SystemExit(f"audit: accepted action lacks accept time {key}")
        if not accepted and row.get("handoff_to_accept_ms") is not None:
            raise SystemExit(f"audit: unaccepted action carries accept time {key}")

    # Recompute summary and compare the primary counts.
    summary = summarize(rows, cases, arms, contrasts_for(phase, arms), phase)
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    for arm in arms:
        for field in ("n", "correct", "raw_move_correct", "accepted_legal", "legal",
                      "missing", "invalid", "capped",
                      "analysis_cap_hits", "decision_cap_hits"):
            if field not in saved["arms"][arm]:
                continue
            if summary["arms"][arm][field] != saved["arms"][arm][field]:
                raise SystemExit(f"audit: summary mismatch {arm}.{field}")
    for name in summary["paired"]:
        for field in ("lift", "discordant_pairs", "mcnemar_exact_two_sided_p"):
            if abs(float(summary["paired"][name][field]) - float(saved["paired"][name][field])) > 1e-9:
                raise SystemExit(f"audit: paired summary mismatch {name}.{field}")
    print(
        f"AUDIT PASSED: {phase}: {len(rows)} rows across {len(cases)} locked positions, "
        f"prompts/parsers/tokens/caps/acceptance/summary recomputed from raw files.",
        flush=True,
    )


def audit_phase(root: Path, phase: str) -> None:
    if phase == "dev":
        out_dir = root / "dev"
        cases_path = root / "dataset/positions-dev.json"
        arms = list(DEV_ARMS)
    else:
        lock = json.loads((root / "stage1-lock.json").read_text(encoding="utf-8"))
        out_dir = root / "heldout"
        cases_path = out_dir / "positions-heldout.json"
        arms = ["direct", lock["design"]["chosen_cot_variant"]]
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    audit_rows(out_dir, cases, arms, config, phase)


def cmd_audit(args) -> None:
    audit_phase(args.dir, args.phase)


# ---------------------------------------------------------------------------
# Smoke and selftest
# ---------------------------------------------------------------------------
def cmd_smoke(args) -> None:
    root: Path = args.dir
    dataset = ROOT / "artifacts/research/phase-g/free-cot-deadline-gate/dataset"
    dev_path = dataset / "positions-dev.json"
    if not dev_path.is_file():
        raise SystemExit("smoke requires the locked dev dataset; run `dataset` first")
    dev_cases = json.loads(dev_path.read_text(encoding="utf-8"))
    win = next(case for case in dev_cases if case["kind"] == "win")
    block = next(case for case in dev_cases if case["kind"] == "block")
    cases = [win, block][: args.limit_cases]
    out_dir = root
    arms = ["direct", "cot_stop"]
    schedule = []
    for index, case in enumerate(cases):
        order = ["direct", "cot_stop"] if index % 2 == 0 else ["cot_stop", "direct"]
        schedule.append({"pair_index": index, "case_id": case["id"], "arm_order": order})
    write_json(out_dir / "schedule.json", {
        "schema": "rtp-phase-g-free-cot-smoke-schedule-v1",
        "arms": arms,
        "schedule": schedule,
    })
    print(f"[smoke] {len(cases)} positions x {len(arms)} arms; n_ctx={args.n_ctx} max_steps={args.max_steps}", flush=True)
    run_phase(args, root, "smoke", cases, arms, schedule, out_dir, 0)


# ---------------------------------------------------------------------------
# OFF-LINE Stage 2 specification arithmetic (no model, no runner)
# ---------------------------------------------------------------------------
# These helpers only make the pre-registered boundary rules executable for
# synthetic tests.  They do not open a model, a session, or a GPU and they are
# not used by any Stage 1 command.
def stage2_deadline_accept(receipt_ns: int, deadline_ns: int) -> bool:
    """Pre-specified inclusive boundary: a legal action received at exactly the
    wall deadline is accepted; one nanosecond later is rejected."""
    return int(receipt_ns) <= int(deadline_ns)


def stage2_candidate_cutoffs(median_valid_ms: float) -> dict:
    t = float(median_valid_ms)
    return {
        "T_ms": round(t, 3),
        "2T_over_3_ms": round(2.0 * t / 3.0, 3),
        "3T_over_4_ms": round(3.0 * t / 4.0, 3),
    }


def stage2_switch_to_final(now_ms: float, budget_ms: float, reserve_ms: float) -> bool:
    """Budget minus reserve is the switch threshold for the final action, not an
    acceptance cutoff.  Reaching it means stop analysis and produce the final
    action; the resulting legal action is accepted only by the inclusive wall
    deadline in `stage2_deadline_accept`."""
    return bool(now_ms >= budget_ms - reserve_ms)


def check_locked_dataset(root: Path) -> dict:
    dataset = root / "dataset"
    lock_path = dataset / "dataset-lock.json"
    if not lock_path.is_file():
        return {"available": False}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    dev_path = dataset / "positions-dev.json"
    pool_path = dataset / "heldout-pool.json"
    assert file_sha256(dev_path) == lock["files"]["dev"]["sha256"]
    assert file_sha256(pool_path) == lock["files"]["heldout_pool"]["sha256"]
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert len(dev) == 28
    for kind in ("win", "block"):
        subset = [case for case in dev if case["kind"] == kind]
        assert len(subset) == 14
        assert dict(Counter(case["target"] for case in subset)) == {column: 2 for column in range(1, 8)}
        assert dict(Counter(case["player"] for case in subset)) == {"X": 7, "O": 7}
    assert len({case["data_seed"] for case in dev}) == 28
    assert len({case["board_key"] for case in dev}) == 28
    assert len({case["family"] for case in dev}) == 28
    assert len(pool) == 840
    for kind in ("win", "block"):
        subset = [case for case in pool if case["kind"] == kind]
        assert len(subset) == 420
        assert dict(Counter(case["target"] for case in subset)) == {column: 60 for column in range(1, 8)}
        assert dict(Counter(case["player"] for case in subset)) == {"X": 210, "O": 210}
    assert len({case["data_seed"] for case in pool}) == 840
    assert len({case["board_key"] for case in pool}) == 840
    assert not ({case["board_key"] for case in dev} & {case["board_key"] for case in pool})
    first_798 = pool[:798]
    assert len(first_798) == 798
    assert Counter(case["kind"] for case in first_798) == {"win": 399, "block": 399}
    assert Counter(case["player"] for case in first_798) == {"X": 399, "O": 399}
    for kind in ("win", "block"):
        subset = [case for case in first_798 if case["kind"] == kind]
        assert dict(Counter(case["target"] for case in subset)) == {column: 57 for column in range(1, 8)}
    for n in (112, 140, 280):
        prefix = pool[:n]
        blocks = n // 14
        assert Counter(case["kind"] for case in prefix) == {"win": n // 2, "block": n // 2}
        assert Counter(case["player"] for case in prefix) == {"X": n // 2, "O": n // 2}
        for kind in ("win", "block"):
            subset = [case for case in prefix if case["kind"] == kind]
            assert dict(Counter(case["target"] for case in subset)) == {column: blocks for column in range(1, 8)}
            marks = Counter(case["player"] for case in subset)
            assert abs(marks["X"] - marks["O"]) <= 1

    partial = None
    runs = root / "dev/runs.jsonl"
    schedule_path = root / "dev/schedule.json"
    if runs.is_file() and schedule_path.is_file():
        rows, recovered = load_jsonl(runs)
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))["schedule"]
        expected = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
        keys = Counter((row.get("case_id"), row.get("arm")) for row in rows)
        partial = {
            "rows": len(rows),
            "recovered_trailing_bytes": recovered,
            "expected_rows": len(expected),
            "duplicate_keys": sum(1 for value in keys.values() if value > 1),
            "outside_schedule": len(set(keys) - expected),
            "missing_rows": len(expected - set(keys)),
            "subset_of_schedule": set(keys) <= expected,
        }
        assert partial["duplicate_keys"] == 0
        assert partial["outside_schedule"] == 0
        assert partial["subset_of_schedule"]
    return {
        "available": True,
        "dev_positions": len(dev),
        "heldout_pool": len(pool),
        "dev_rows_partial": partial,
        "checks": [
            "dev 14 win + 14 block", "2 per target column per kind", "7X/7O per kind",
            "28 unique seeds/boards/families", "840-position pool with 60 per column per kind",
            "first 798 (maximum N) balanced", "dev/pool board overlap zero",
            "saved dev rows are a duplicate-free subset of the frozen schedule",
        ],
    }


def check_oracle_and_prompts(cases: list[dict]) -> dict:
    solver = ConnectFourSolver(depth=SOLVER_DEPTH)
    for case in cases:
        board, player = replay(case["prefix_moves"])
        assert board == case["board"] and player == case["player"]
        assert tactical_target(case["board"], case["player"]) == (case["kind"], case["target"])
        assert tactic_effect(case["board"], case["player"], case["target"], case["kind"])
        analysis = solver.analyze_position(case["board"], case["player"], depth=SOLVER_DEPTH)
        target_info = analysis["columns"][str(case["target"])]
        if case["kind"] == "win":
            assert target_info["immediate_win"] is True
            assert target_info["is_optimal"] is True
        else:
            assert target_info["allows_opp_win1"] is False
            for column, info in analysis["columns"].items():
                if int(column) != case["target"]:
                    assert info["allows_opp_win1"] is True
        direct = final_prompt(case, None)
        inserted = "SYNTHETIC-ANALYSIS-SENTINEL"
        cot = final_prompt(case, inserted)
        assert cot.replace("\n\nAnalysis prepared in the previous step:\n" + inserted, "") == direct
        assert board_view(case) in direct and board_view(case) in cot
        for forbidden in ("minimax", "solver", "optimal column", "target column"):
            assert forbidden not in direct.lower()
            assert forbidden not in cot.lower()
        stop = analysis_prompt(case, "cot_stop")
        control = analysis_prompt(case, "cot_control")
        assert stop.replace(NOTE_STOP, "") == control.replace(NOTE_CONTROL, "")
    return {
        "positions": len(cases),
        "oracle_replay_and_tactical_target": "pass",
        "solver_scoring": "pass",
        "final_prompt_identity_without_analysis": "pass",
        "analysis_note_only_difference": "pass",
    }


def check_resume_and_grid(out_dir: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="resume-check-", dir=out_dir) as temp:
        path = Path(temp) / "runs.jsonl"
        path.write_text(
            json.dumps({"case_id": "a", "arm": "direct"}) + "\n"
            + json.dumps({"case_id": "b", "arm": "direct"}) + "\n",
            encoding="utf-8",
        )
        rows, recovered = load_jsonl(path)
        assert len(rows) == 2 and recovered == 0
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"case_id": "a", "arm": "cot"}) + "\n")
        rows, recovered = load_jsonl(path)
        assert len(rows) == 3 and recovered == 0
        with path.open("ab") as stream:
            stream.write(b'{"case_id":"b","arm":"co')
        rows, recovered = load_jsonl(path)
        assert len(rows) == 3 and recovered > 0

    cases = [{"id": "a"}, {"id": "b"}]
    good = [{"case_id": "a", "arm": "direct"}, {"case_id": "a", "arm": "cot"},
            {"case_id": "b", "arm": "direct"}, {"case_id": "b", "arm": "cot"}]
    validate_run_set(good, cases, ["direct", "cot"], "synthetic")
    for bad, label in (
        (good + [good[0]], "duplicate"),
        (good[:-1], "missing"),
        (good + [{"case_id": "c", "arm": "direct"}], "extra"),
    ):
        try:
            validate_run_set(bad, cases, ["direct", "cot"], "synthetic")
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"{label} grid was not rejected")
    return {
        "append_and_recover": "pass",
        "complete_grid_accepted": "pass",
        "duplicate_grid_rejected": "pass",
        "missing_grid_rejected": "pass",
        "extra_grid_rejected": "pass",
    }


def check_gate_logic() -> dict:
    def contrast(n, lift, ci, p=0.05):
        return {
            "n_pairs": n,
            "lift_pp": lift,
            "ci95_newcombe": ci,
            "ci_method": "Newcombe hybrid score (method 10)",
            "mcnemar_exact_two_sided_p": p,
        }

    incomplete = evaluate_gate(contrast(2, 100.0, [50.0, 100.0]), 112)
    assert incomplete["passed"] is False and incomplete["verdict"] == "INCOMPLETE_OR_UNDERSIZED"
    undersized = evaluate_gate(contrast(100, 100.0, [50.0, 100.0]), 112)
    assert undersized["passed"] is False
    passed = evaluate_gate(contrast(112, 17.86, [5.0, 30.0]), 112)
    assert passed["passed"] is True and passed["stage2_authorized"] is True
    ci_fail = evaluate_gate(contrast(112, 12.0, [-0.5, 20.0]), 112)
    assert ci_fail["passed"] is False and ci_fail["verdict"] == "FAIL_CI_NOT_ABOVE_ZERO"
    lift_fail = evaluate_gate(contrast(112, 9.9, [1.0, 20.0]), 112)
    assert lift_fail["passed"] is False and lift_fail["verdict"] == "FAIL_LIFT_BELOW_10PP"

    # End-to-end synthetic paired table: a=50, b=30, c=10, d=22 (n=112).
    synthetic_cases = []
    by_case = {}
    labels = ["both"] * 50 + ["cot"] * 30 + ["direct"] * 10 + ["neither"] * 22
    for index, label in enumerate(labels):
        case_id = f"s{index:03d}"
        synthetic_cases.append(case_id)
        by_case[case_id] = {
            "cot": {"correct": label in ("both", "cot")},
            "direct": {"correct": label in ("both", "direct")},
        }
    synthetic_paired = paired_summary(by_case, synthetic_cases, "cot", "direct")
    assert synthetic_paired["n_pairs"] == 112
    assert abs(synthetic_paired["lift_pp"] - round(100.0 * 20 / 112, 3)) < 1e-9
    assert synthetic_paired["ci95_newcombe"][0] > 0.0
    assert synthetic_paired["mcnemar_exact_two_sided_p"] < 0.01
    computed_pass = evaluate_gate(synthetic_paired, 112)
    assert computed_pass["passed"] is True

    # Stage 2 spec arithmetic, also purely synthetic.
    assert stage2_deadline_accept(999, 1000) is True
    assert stage2_deadline_accept(1000, 1000) is True
    assert stage2_deadline_accept(1001, 1000) is False
    cutoffs = stage2_candidate_cutoffs(1000.0)
    assert cutoffs["2T_over_3_ms"] == 666.667 and cutoffs["3T_over_4_ms"] == 750.0
    assert stage2_switch_to_final(799.999, 1000.0, 200.0) is False
    assert stage2_switch_to_final(800.0, 1000.0, 200.0) is True
    # The reserve is for switching to the final action; it does not reject an
    # action received after the switch but before the inclusive wall deadline.
    assert stage2_deadline_accept(900, 1000) is True
    assert stage2_deadline_accept(1001, 1000) is False
    return {
        "partial_gate_never_passes": "pass",
        "undersized_gate_never_passes": "pass",
        "complete_gate_pass_case": "pass",
        "ci_failure_case": "pass",
        "lift_failure_case": "pass",
        "stage2_boundary_inclusive_at_deadline": "pass",
        "stage2_cutoff_arithmetic": cutoffs,
        "stage2_switch_boundary": "pass",
        "stage2_acceptance_not_reduced_by_reserve": "pass",
    }


def _synthetic_engine_result(prompt_text: str, generated_text: str, sampled: int = 2,
                             eog: bool = True, invariants_ok: bool = True,
                             prompt_tokens: int = 20) -> dict:
    prompt_ids = [1] * prompt_tokens
    return {
        "prompt": {"text": prompt_text, "n_tokens": prompt_tokens,
                   "ids": prompt_ids, "hash": "synthetic"},
        "counts": {"sampled": sampled, "injected": 0, "committed": sampled,
                   "calls": 0, "capacity_rejections": 0, "malformed_calls": 0,
                   "steps": sampled},
        "flags": {"fired": False, "eog": eog, "no_call": False},
        "invariants": {"ok": invariants_ok,
                       "error": "" if invariants_ok else "synthetic invariant failure"},
        "timings_ms": {"prefill": 1.0, "generate": 2.0, "total": 3.0,
                       "reference_full": 0.0, "reference_sep": 0.0},
        "generated_text": generated_text,
        "canonical_ids": prompt_ids + [0] * sampled,
        "_generated_ids": [0] * sampled,
    }


class _ScriptedEngine:
    """Minimal engine stand-in so the real `run_one` failure paths are used
    without loading a model.  Each script item is an exception or a callable
    that receives the exact prompt and returns a result envelope."""

    def __init__(self, script):
        self.script = list(script)
        self.index = 0
        self.max_steps = MAX_STEPS

    def run(self, identifier: str, prompt: str, seed: int):
        if self.index >= len(self.script):
            raise AssertionError("scripted engine exhausted")
        step = self.script[self.index]
        self.index += 1
        if isinstance(step, BaseException):
            raise step
        return step(prompt)


def check_scoring_and_audit_paths(out_dir: Path) -> dict:
    """Exercise the real run_one/result_block/scorer/summarizer/audit path with
    normal and failure rows: an invariant-failure response containing a raw
    MOVE, a capped response containing a correct raw MOVE, and an analysis-stage
    failure where the decision stage was never attempted."""
    dev_path = DEFAULT_OUT / "dataset/positions-dev.json"
    cases = json.loads(dev_path.read_text(encoding="utf-8"))[:3]
    arms = ["direct", "cot_stop"]
    solver = ConnectFourSolver(depth=SOLVER_DEPTH)
    rows = []

    for index, case in enumerate(cases):
        target = case["target"]
        wrong = next(column for column in case["legal_columns"] if column != target)
        direct_column = target if index == 0 else wrong
        direct_engine = _ScriptedEngine([
            lambda prompt, column=direct_column: _synthetic_engine_result(
                prompt, f" {column}\n"
            )
        ])
        rows.append(run_one(
            case, "direct", "synthetic-audit", index, 0, direct_engine, solver
        ))

        analysis_text = f"synthetic analysis for {case['id']}"
        if index == 0:
            # Invariant failure, but the raw completion still contains MOVE:target.
            script = [
                lambda prompt, text=analysis_text: _synthetic_engine_result(
                    prompt, text, sampled=3
                ),
                lambda prompt, column=target: _synthetic_engine_result(
                    prompt, f" {column}\n", invariants_ok=False
                ),
            ]
        elif index == 1:
            # Analysis cap with EOG false, but the final decision is raw-correct.
            script = [
                lambda prompt: _synthetic_engine_result(
                    prompt, "capped analysis", sampled=MAX_STEPS, eog=False
                ),
                lambda prompt, column=target: _synthetic_engine_result(
                    prompt, f" {column}\n"
                ),
            ]
        else:
            # Analysis-stage failure: no analysis block, no decision attempt.
            script = [EngineError("synthetic analysis failure")]
        rows.append(run_one(
            case, "cot_stop", "synthetic-audit", index, 1,
            _ScriptedEngine(script), solver,
        ))

    assert rows[0]["correct"] is True and rows[0]["accepted_legal"] is True
    invariant_row = rows[1]
    assert invariant_row["parsed_column"] == cases[0]["target"]
    assert invariant_row["raw_move_correct"] is True
    assert invariant_row["accepted_legal"] is False and invariant_row["correct"] is False
    assert invariant_row["status"] == "infra_error"
    assert invariant_row["handoff_to_accept_ms"] is None
    assert "invariant failure" in invariant_row["infra_error"]
    assert invariant_row["decision_prompt"] is not None
    assert len(invariant_row["decision_generated_ids"]) == invariant_row["decision_sampled"]

    capped_row = rows[3]
    assert capped_row["analysis_cap_hit"] is True
    assert capped_row["parsed_column"] == cases[1]["target"]
    assert capped_row["raw_move_correct"] is True
    assert capped_row["accepted_legal"] is False and capped_row["correct"] is False
    assert capped_row["status"] == "capped"
    assert capped_row["handoff_to_accept_ms"] is None

    analysis_failure_row = rows[5]
    assert analysis_failure_row["analysis_attempted"] is True
    assert analysis_failure_row["analysis_prompt"] == analysis_prompt(cases[2], "cot_stop")
    assert analysis_failure_row["analysis_error"]
    assert analysis_failure_row["decision_attempted"] is False
    assert analysis_failure_row["decision_prompt"] is None
    assert analysis_failure_row["final_text"] is None
    assert analysis_failure_row["parsed_column"] is None
    assert analysis_failure_row["status"] == "infra_error"
    assert analysis_failure_row["handoff_to_accept_ms"] is None

    contrast = [("cot_stop", "direct")]
    summary = summarize(rows, cases, arms, contrast, "synthetic-audit")
    assert summary["arms"]["cot_stop"]["capped"] == 1
    assert summary["arms"]["cot_stop"]["infra_errors"] == 2
    assert summary["arms"]["cot_stop"]["correct"] == 0
    assert summary["arms"]["cot_stop"]["raw_move_correct"] == 2
    assert summary["arms"]["cot_stop"]["analysis_stage_calls"] == 3
    assert summary["arms"]["cot_stop"]["decision_stage_calls"] == 2

    with tempfile.TemporaryDirectory(prefix="audit-synthetic-", dir=out_dir) as temp:
        audit_dir = Path(temp)
        with (audit_dir / "runs.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(audit_dir / "summary.json", summary)
        audit_rows(
            audit_dir, cases, arms,
            {"engine": {"max_steps": MAX_STEPS}}, "synthetic-audit",
        )
    return {
        "normal_correct_row": "pass",
        "invariant_failure_preserves_raw_move": "pass",
        "invariant_failure_not_accepted": "pass",
        "capped_correct_move_not_accepted": "pass",
        "analysis_failure_no_decision_attempt": "pass",
        "audit_recomputed_failure_rows": "pass",
    }


def check_persisted_rows_audit(out_dir: Path) -> dict:
    """Audit the actual preserved partial dev rows through the same real path,
    without touching the original files.  This checks backward compatibility
    for rows written before the acceptance/diagnostic split."""
    runs = DEFAULT_OUT / "dev/runs.jsonl"
    if not runs.is_file():
        return {"available": False}
    rows, _ = load_jsonl(runs)
    if not rows:
        return {"available": False}
    cases = json.loads((DEFAULT_OUT / "dataset/positions-dev.json").read_text(encoding="utf-8"))
    case_map = {case["id"]: case for case in cases}
    by_key = {(row.get("case_id"), row.get("arm")): row for row in rows}
    selected_case = None
    selected_rows = None
    for case in cases:
        group = [by_key.get((case["id"], arm)) for arm in DEV_ARMS]
        if all(group):
            selected_case = case
            selected_rows = group
            break
    if selected_case is None:
        return {"available": True, "auditable_complete_case": False, "rows": len(rows)}
    summary = summarize(
        selected_rows, [selected_case], list(DEV_ARMS),
        [("cot_stop", "direct"), ("cot_control", "direct"), ("cot_stop", "cot_control")],
        "persisted-partial-audit",
    )
    with tempfile.TemporaryDirectory(prefix="persisted-audit-", dir=out_dir) as temp:
        audit_dir = Path(temp)
        with (audit_dir / "runs.jsonl").open("w", encoding="utf-8") as stream:
            for row in selected_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(audit_dir / "summary.json", summary)
        audit_rows(
            audit_dir, [selected_case], list(DEV_ARMS),
            {"engine": {"max_steps": MAX_STEPS}}, "persisted-partial-audit",
        )
    return {
        "available": True,
        "auditable_complete_case": True,
        "case_id": selected_case["id"],
        "rows": len(selected_rows),
        "original_runs_untouched": True,
        "audit": "pass",
    }


def cmd_selftest(args) -> None:
    out_dir: Path = args.dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rule/oracle checks on a small generated sample.
    prior, _ = load_prior_board_keys()
    pool = collect_tactical_pool(424242, 60, set())
    assert pool, "no tactical states generated"
    for item in pool[:80]:
        board, player = replay(item["prefix_moves"])
        assert board == item["board"] and player == item["player"]
        assert tactical_target(item["board"], item["player"]) == (item["kind"], item["target"])

    # 2. Block builder balance and one-position-per-game rule.
    blocks, stats = build_balanced_blocks(pool, blocks=1, forbidden=set(), seed=12345)
    assert len(blocks) == 1 and len(blocks[0]) == 14
    for kind in ("win", "block"):
        subset = [case for case in blocks[0] if case["kind"] == kind]
        assert len(subset) == 7
        assert sorted(case["target"] for case in subset) == list(range(1, 8))
        assert len({case["player"] for case in subset}) == 2
    seeds = [case["data_seed"] for case in blocks[0]]
    assert len(seeds) == len(set(seeds)), "one position per source game violated"
    keys = [case["board_key"] for case in blocks[0]]
    assert len(keys) == len(set(keys)), "board dedup violated"

    # 3. Mirror + mark swap canonicalisation.
    board = [".......", ".......", "...O...", "..XOX..", ".XO.OX.", "XOXO.X."]
    assert board_key(board, "X") == board_key([row[::-1] for row in board], "X")
    swapped = ["".join("." if ch == "." else ("O" if ch == "X" else "X") for ch in row) for row in board]
    assert board_key(board, "X") == board_key(swapped, "O")

    # 4. Prompt invariants: direct and CoT decisions differ only by the
    #    inserted analysis text; the analysis note is the only dev difference.
    case = blocks[0][0]
    direct_prompt = final_prompt(case, None)
    assert direct_prompt.endswith(ACTION_PREFIX)
    assert FINAL_SYSTEM in direct_prompt and FINAL_RULES in direct_prompt
    synthetic = "reasoning text"
    cot_prompt = final_prompt(case, synthetic)
    assert cot_prompt.replace("\n\nAnalysis prepared in the previous step:\n" + synthetic, "") == direct_prompt
    stop_prompt = analysis_prompt(case, "cot_stop")
    control_prompt = analysis_prompt(case, "cot_control")
    assert stop_prompt.replace(NOTE_STOP, "") == control_prompt.replace(NOTE_CONTROL, "")

    # 5. Parser behaviour.
    assert parse_final_move("MOVE: 4") == 4
    assert parse_final_move("MOVE: 4\n") == 4
    assert parse_final_move("MOVE: 4\nMOVE: 5") == 5
    assert parse_final_move("MOVE: 4\ntrailing") is None
    assert parse_final_move("no action") is None

    # 6. Statistics: known paired table.
    #    a=10, b=8, c=2, d=20  => lift = 6/40 = 0.15.
    nc = newcombe_paired_ci(10, 8, 2, 20)
    assert abs(nc["diff"] - 0.15) < 1e-9
    assert nc["ci95"][0] < 0.15 < nc["ci95"][1]
    assert abs(exact_mcnemar_p(8, 2) - 0.109375) < 1e-9
    assert abs(exact_mcnemar_p(0, 0) - 1.0) < 1e-9

    # 7. Sample-size formula.
    sizing = sample_size(0.35)
    assert sizing["n_pairs"] % 14 == 0 and sizing["n_pairs"] >= 112
    assert sample_size(0.0)["n_pairs"] == 112
    assert sample_size(1.0)["n_pairs"] == 798

    # 8. CDF treats censored attempts as failures.
    probe_rows = [
        {"accepted_legal": True, "handoff_to_accept_ms": 900},
        {"accepted_legal": True, "handoff_to_accept_ms": 4000},
        {"accepted_legal": False, "handoff_to_accept_ms": None},
    ]
    cdf = valid_action_cdf(probe_rows, deadlines=(1000, 5000))
    assert cdf["1000"]["fraction"] == round(1 / 3, 6)
    assert cdf["5000"]["fraction"] == round(2 / 3, 6)

    # 9. Engine config accepts the Stage 1 caps on paper (the real smoke is the
    #    binary-level validation).
    assert N_CTX == 8192 and MAX_STEPS == 4096

    # 10. Locked dataset invariants (read-only; no model).
    locked = check_locked_dataset(DEFAULT_OUT)

    # 11. Exact oracle/scoring and prompt identity on every locked dev position.
    dev_path = DEFAULT_OUT / "dataset/positions-dev.json"
    oracle_prompts = (
        check_oracle_and_prompts(json.loads(dev_path.read_text(encoding="utf-8")))
        if dev_path.is_file() else {"available": False}
    )

    # 12. Append/resume I/O and duplicate/missing/extra grid rejection.
    resume_grid = check_resume_and_grid(out_dir)

    # 13. Gate and Stage 2 boundary arithmetic on synthetic inputs.
    gate_logic = check_gate_logic()

    # 14. Real row-builder/scorer/summarizer/audit paths on synthetic normal
    #     and failure rows: invariant-failure MOVE, capped correct MOVE, and an
    #     analysis-stage failure with no decision attempt.
    scoring_audit = check_scoring_and_audit_paths(out_dir)
    persisted_audit = check_persisted_rows_audit(out_dir)

    report = {
        "schema": "rtp-phase-g-free-cot-selftest-v1",
        "created_utc": utc_now(),
        "checks": 14,
        "tactical_states": len(pool),
        "block_stats": stats,
        "sample_size_q035": sizing,
        "locked_dataset": locked,
        "oracle_and_prompts": oracle_prompts,
        "resume_and_grid": resume_grid,
        "gate_logic": gate_logic,
        "scoring_and_audit": scoring_audit,
        "persisted_rows_audit": persisted_audit,
        "status": "PASS",
    }
    write_json(out_dir / "selftest.json", report)
    print(json.dumps(report, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def cmd_status(args) -> None:
    root: Path = args.dir
    report = {
        "root": str(root.resolve()),
        "stage1_lock": (root / "stage1-lock.json").is_file(),
        "phases": {},
    }
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        report["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for phase, cases_path, schedule_path in (
        ("dev", root / "dataset/positions-dev.json", root / "dev/schedule.json"),
        ("heldout", root / "heldout/positions-heldout.json", root / "heldout/schedule.json"),
        ("smoke", root / "dataset/positions-dev.json", root / "schedule.json"),
    ):
        runs = root / phase / "runs.jsonl"
        if not runs.is_file():
            continue
        rows, recovered = load_jsonl(runs)
        entry = {"rows": len(rows), "recovered_trailing_bytes": recovered}
        if cases_path.is_file() and schedule_path.is_file():
            cases = json.loads(cases_path.read_text(encoding="utf-8"))
            schedule = json.loads(schedule_path.read_text(encoding="utf-8")).get("schedule", [])
            if phase == "smoke":
                case_map = {case["id"]: case for case in cases}
                cases = [case_map[item["case_id"]] for item in schedule if item["case_id"] in case_map]
            expected = {(item["case_id"], arm) for item in schedule for arm in item["arm_order"]}
            counts = Counter((row.get("case_id"), row.get("arm")) for row in rows)
            entry.update({
                "expected_rows": len(expected),
                "done_rows": len(set(counts) & expected),
                "complete": bool(expected) and set(counts) == expected and all(v == 1 for v in counts.values()),
                "missing_rows": len(expected - set(counts)),
                "duplicate_keys": sum(1 for value in counts.values() if value > 1),
                "extra_rows": len(set(counts) - expected),
            })
        report["phases"][phase] = entry
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    parser.add_argument("--n-ctx", type=int, default=N_CTX)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--response-timeout", type=float, default=RESPONSE_TIMEOUT_S)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("dataset", help="generate and lock dev + fresh held-out pool")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--dev-seed", type=int, default=1_240_000)
    p.add_argument("--dev-games", type=int, default=3_000)
    p.add_argument("--dev-select-seed", type=int, default=2026112901)
    p.add_argument("--heldout-seed", type=int, default=1_260_000)
    p.add_argument("--heldout-games", type=int, default=6_000)
    p.add_argument("--heldout-select-seed", type=int, default=2026112902)
    p.add_argument("--heldout-blocks", type=int, default=HELDOUT_POOL_BLOCKS)
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("dev", help="run the 28-position development split")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--schedule-seed", type=int, default=2026112903)
    add_engine_args(p)
    p.set_defaults(func=cmd_dev)

    p = sub.add_parser("freeze", help="choose the dev variant and freeze N/schedule")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--pair-order-seed", type=int, default=2026112904)
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("heldout", help="run the frozen confirmatory pairs")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    add_engine_args(p)
    p.set_defaults(func=cmd_heldout)

    p = sub.add_parser("analyze", help="recompute a phase summary (and the Stage 1 gate)")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--phase", choices=("dev", "heldout"), required=True)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("audit", help="fail-closed audit from raw prompts, tokens and text")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--phase", choices=("dev", "heldout"), required=True)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("smoke", help="short real-model pipeline smoke on 1-2 dev positions")
    p.add_argument("--dir", type=Path, default=ROOT / "out/phase-g-free-cot-smoke")
    p.add_argument("--limit-cases", type=int, default=2)
    add_engine_args(p)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("selftest", help="CPU-only checks of oracle, dataset, prompts, parser, stats")
    p.add_argument("--dir", type=Path, default=ROOT / "out/phase-g-free-cot-selftest")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("status", help="show manifest and durable run counts")
    p.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    p.set_defaults(func=cmd_status)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
