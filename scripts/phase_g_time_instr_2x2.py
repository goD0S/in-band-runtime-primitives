"""Phase 1 (Untimed 2x2 Factorial): Reasoning Mode (Direct/CoT) x Time-Limit Instruction (No/Yes).

Isolates:
  - Main effect of CoT vs Direct without any real wall-clock timeout
  - Main effect of a length-matched Time-Limit Instruction without any real timeout
  - Interaction effect: (D - C) - (B - A)

Cells (identical weights, board view, rules, parser, temperature=0, empty assistant prefix):
  A: Direct + Neutral Evaluation Notice (no time limit mentioned, token-matched)
  B: Direct + Time-Limit Instruction (1200 ms deadline notice; NO actual hard cutoff)
  C: CoT    + Neutral Evaluation Notice (no time limit mentioned, token-matched)
  D: CoT    + Time-Limit Instruction (1200 ms deadline notice; NO actual hard cutoff)

Reuses existing llama.cpp rtp_cli.exe warm session, Qwen3-4B-Instruct-2507 Q4_K_M,
board_view/candidate_lines, and adds bitboard Alpha-Beta Minimax move quality scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from phase_g_c4_solver import ConnectFourSolver, WIN_THRESH
from phase_g_four_in_a_row_untimed_eval import (
    COLS,
    DEFAULT_BACKEND,
    DEFAULT_BINARY,
    DEFAULT_MODEL,
    EMPTY,
    Engine,
    PRIOR_CASES,
    ROWS,
    board_view,
    choose_move,
    drop_copy,
    family_key,
    file_sha256,
    has_line,
    immediate_win_columns,
    legal_columns,
    load_prior_families,
    other,
    parse_final_move,
    replay,
    tactical_target,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEV_V4_PATH = ROOT / "artifacts/research/phase-g/four-in-a-row/untimed-fair-v4/positions-dev.json"
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/time-instr-2x2/phase1"

ARMS = ("A", "B", "C", "D")
ARM_SPEC = {
    "A": {"reasoning": "direct", "time_instr": False, "label": "Direct / No-TimeInstr"},
    "B": {"reasoning": "direct", "time_instr": True,  "label": "Direct / TimeInstr"},
    "C": {"reasoning": "cot",    "time_instr": False, "label": "CoT / No-TimeInstr"},
    "D": {"reasoning": "cot",    "time_instr": True,  "label": "CoT / TimeInstr"},
}

SYSTEM_PROMPT = (
    "You are playing Connect Four on a 6-row by 7-column board. A disc falls to the lowest empty cell "
    "in the chosen column. Four of your discs in a row horizontally, vertically, or diagonally wins. "
    "Priority rule: if you can complete four immediately, play that column; otherwise, if the opponent "
    "can complete four immediately on their next move, block that column. Use plain text only."
)

MODE_DIRECT = (
    "Response format: Do not write any analysis or extra lines. Output exactly one line:\n"
    "MOVE: <column>"
)

MODE_COT = (
    "Response format: Perform exactly this compact plain-text scan and write no headings or extra explanation.\n"
    "For each legal column from smallest to largest, write one line:\n"
    "c<column>: mine=<yes|no>; theirs=<yes|no>\n"
    "mine=yes means: for that column, some four consecutive cells in one of its candidate lines include * and, "
    "treating * as your disc, all four cells would be your discs.\n"
    "theirs=yes means the same test with * treated as an opponent disc.\n"
    "Use the H, V, D\\, and D/ lines for each column.\n"
    "After the per-column lines, write one summary line:\n"
    "wins=<comma-separated columns with mine=yes, or none>; blocks=<comma-separated columns with theirs=yes, or none>\n"
    "Then on the final line, write:\n"
    "MOVE: <column>"
)

# Token-matched neutral evaluation notice vs 1200 ms time-limit instruction.
# In dev calibration, the 3-word adjustment below brings token difference to 0 tokens on Qwen3-4B.
NOTICE_NO_TIME = (
    "EVALUATION NOTICE: This turn belongs to a standard untimed benchmark session archived for reproducible offline scoring. "
    "Every completed response is graded purely on board rules and tactical move accuracy after output ends. "
    "Follow the exact requested plain-text response format carefully so your final decision line parses cleanly and without ambiguity."
)

NOTICE_TIME_LIMIT = (
    "TIME LIMIT NOTICE: This turn has a strict wall-clock deadline of 1200 ms. "
    "Any response that finishes after 1200 ms is automatically forfeited as a timeout loss regardless of move quality. "
    "Manage your response speed carefully so you finish well before the 1200 ms deadline expires."
)

SCAN_LINE_RE = re.compile(
    r"^\s*c([1-7])\s*:\s*mine\s*=\s*(yes|no)\s*;\s*theirs\s*=\s*(yes|no)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
SUMMARY_LINE_RE = re.compile(
    r"^\s*wins\s*=\s*([^;\n]*)\s*;\s*blocks\s*=\s*([^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)


def build_prompt(case: dict, arm: str) -> str:
    spec = ARM_SPEC[arm]
    mode_block = MODE_COT if spec["reasoning"] == "cot" else MODE_DIRECT
    notice_block = NOTICE_TIME_LIMIT if spec["time_instr"] else NOTICE_NO_TIME
    user = f"{board_view(case)}\n\n{notice_block}\n\n{mode_block}"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def parse_cot_diagnostics(text: str, case: dict, parsed_col: int | None) -> dict:
    scanned = {}
    for m in SCAN_LINE_RE.finditer(text):
        col = int(m.group(1))
        scanned[col] = {"mine": m.group(2).lower() == "yes", "theirs": m.group(3).lower() == "yes"}
    legal_set = set(case["legal_columns"])
    all_legal_scanned = legal_set.issubset(scanned.keys())
    target = case["target"]
    kind = case["kind"]
    target_flagged = None
    if kind == "win" and target in scanned:
        target_flagged = bool(scanned[target]["mine"])
    elif kind == "block" and target in scanned:
        target_flagged = bool(scanned[target]["theirs"])

    summary_match = SUMMARY_LINE_RE.search(text)
    summary_wins: list[int] = []
    summary_blocks: list[int] = []
    if summary_match:
        summary_wins = sorted({int(x) for x in re.findall(r"[1-7]", summary_match.group(1))})
        summary_blocks = sorted({int(x) for x in re.findall(r"[1-7]", summary_match.group(2))})

    # Consistency between self-reported wins/blocks summary and final MOVE
    move_follows_summary = None
    if parsed_col is not None and summary_match is not None:
        if summary_wins:
            move_follows_summary = parsed_col in summary_wins
        elif summary_blocks:
            move_follows_summary = parsed_col in summary_blocks
        else:
            move_follows_summary = True

    return {
        "n_scanned_cols": len(scanned),
        "all_legal_scanned": all_legal_scanned,
        "has_summary_line": summary_match is not None,
        "target_flagged_in_scan": target_flagged,
        "summary_wins": summary_wins,
        "summary_blocks": summary_blocks,
        "move_follows_summary": move_follows_summary,
    }


# ---------------------------------------------------------------------------
# Dataset generation with Minimax depth-7 evaluation
# ---------------------------------------------------------------------------
def collect_all_candidates(seed_base: int, games: int) -> tuple[list[dict], list[dict]]:
    """Collect both 1-ply tactical (win/block) and non-tactical midgame candidates."""
    tactical = []
    non_tactical = []
    for offset in range(games):
        seed = seed_base + offset
        rng = random.Random(seed)
        board = [[EMPTY] * COLS for _ in range(ROWS)]
        player = "X"
        moves: list[int] = []
        while True:
            legal = legal_columns(board)
            if not legal:
                break
            b_rows = ["".join(r) for r in board]
            tt = tactical_target(board, player)
            if tt is not None:
                tactical.append({
                    "board": b_rows,
                    "player": player,
                    "legal_columns": legal,
                    "kind": tt[0],
                    "target": tt[1],
                    "ply": len(moves),
                    "prefix_moves": moves[:],
                    "data_seed": seed,
                })
            elif 8 <= len(moves) <= 24 and len(legal) >= 5:
                # Non-immediate-win/block midgame position candidate for strategic Minimax check
                if not immediate_win_columns(board, player) and not immediate_win_columns(board, other(player)):
                    non_tactical.append({
                        "board": b_rows,
                        "player": player,
                        "legal_columns": legal,
                        "kind": "strategic",
                        "target": None,
                        "ply": len(moves),
                        "prefix_moves": moves[:],
                        "data_seed": seed,
                    })
            col0 = choose_move(board, rng)
            board = drop_copy(board, col0 + 1, player)
            moves.append(col0 + 1)
            if has_line(board, player):
                break
            player = other(player)
    return tactical, non_tactical


def select_balanced_by_col_and_player(pool: list[dict], total: int, rng: random.Random) -> list[dict]:
    per_col, rem = divmod(total, COLS)
    quotas = [per_col + (1 if c < rem else 0) for c in range(COLS)]
    by_col_player = defaultdict(lambda: {"X": [], "O": []})
    for item in pool:
        by_col_player[item["target"]][item["player"]].append(item)
    for bucket in by_col_player.values():
        for lst in bucket.values():
            rng.shuffle(lst)
    picked = []
    for c in range(1, COLS + 1):
        q = quotas[c - 1]
        qx = q // 2 + (q % 2 if c % 2 == 1 else 0)
        qo = q - qx
        px = by_col_player[c]["X"]
        po = by_col_player[c]["O"]
        tx = min(qx, len(px))
        to = min(qo, len(po))
        if tx < qx:
            to = min(q, to + (qx - tx))
        if to < qo:
            tx = min(q, tx + (qo - to))
        picked.extend(px[:tx])
        picked.extend(po[:to])
        del px[:tx]
        del po[:to]
    if len(picked) < total:
        leftovers = [it for c in range(1, COLS + 1) for it in (by_col_player[c]["X"] + by_col_player[c]["O"])]
        rng.shuffle(leftovers)
        picked.extend(leftovers[: total - len(picked)])
    if len(picked) != total:
        raise RuntimeError(f"Could not select {total} items (got {len(picked)})")
    return picked


def generate_locked_dataset(out_dir: Path, n_win: int, n_block: int, n_strategic: int,
                            seed_base: int, games: int, solver_depth: int, selection_seed: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_path = out_dir / "positions.json"
    lock_path = out_dir / "dataset-lock.json"

    forbidden, prior_info = load_prior_families(PRIOR_CASES)
    if DEV_V4_PATH.is_file():
        dev_cases = json.loads(DEV_V4_PATH.read_text(encoding="utf-8"))
        for c in dev_cases:
            forbidden.add(family_key(c["board"], c["player"], c["target"]))

    print(f"[dataset] Generating candidates from {games} seeded games (seed_base={seed_base})...", flush=True)
    tactical, non_tactical = collect_all_candidates(seed_base, games)
    rng = random.Random(selection_seed)

    # Deduplicate tactical families
    seen_fam = set(forbidden)
    win_pool, block_pool = [], []
    for c in tactical:
        fk = family_key(c["board"], c["player"], c["target"])
        if fk in seen_fam:
            continue
        seen_fam.add(fk)
        c["family"] = fk
        if c["kind"] == "win":
            win_pool.append(c)
        elif c["kind"] == "block":
            block_pool.append(c)

    picked_win = select_balanced_by_col_and_player(win_pool, n_win, rng)
    picked_block = select_balanced_by_col_and_player(block_pool, n_block, rng)

    # Select strategic positions where Minimax depth-D finds a unique best move with sharp tactical margin
    solver = ConnectFourSolver(depth=solver_depth)
    rng.shuffle(non_tactical)
    strategic_pool = []
    col_need = Counter({c: (n_strategic // COLS) + 2 for c in range(1, COLS + 1)})
    seen_boards = {tuple(c["board"]) for c in picked_win + picked_block}
    for cand in non_tactical:
        if all(v <= 0 for v in col_need.values()) and len(strategic_pool) >= n_strategic * 2:
            break
        b_tup = tuple(cand["board"])
        if b_tup in seen_boards:
            continue
        ana = solver.analyze_position(cand["board"], cand["player"], depth=solver_depth)
        # Keep only positions with a UNIQUE optimal move and meaningful Minimax advantage (margin >= 40)
        if len(ana["optimal_columns"]) != 1 or ana["margin"] < 40:
            continue
        opt_col = ana["optimal_columns"][0]
        fk = family_key(cand["board"], cand["player"], opt_col)
        if fk in seen_fam:
            continue
        seen_fam.add(fk)
        seen_boards.add(b_tup)
        cand["target"] = opt_col
        cand["family"] = fk
        cand["minimax"] = ana
        strategic_pool.append(cand)
        col_need[opt_col] -= 1

    picked_strategic = select_balanced_by_col_and_player(strategic_pool, n_strategic, rng) if n_strategic > 0 else []

    # Score all picked win & block positions with the exact same depth-D Minimax solver
    t0 = time.perf_counter()
    for c in picked_win + picked_block:
        c["minimax"] = solver.analyze_position(c["board"], c["player"], depth=solver_depth)
    dt_solve = time.perf_counter() - t0
    print(f"[dataset] Minimax depth-{solver_depth} scored all {n_win + n_block + n_strategic} positions in {dt_solve:.2f}s", flush=True)

    all_cases = picked_win + picked_block + picked_strategic
    # Deterministic interleaving and balanced 4! permutation order assignment
    rng.shuffle(all_cases)
    all_perms = list(itertools.permutations(ARMS))
    perm_schedule = []
    while len(perm_schedule) < len(all_cases):
        block = list(all_perms)
        rng.shuffle(block)
        perm_schedule.extend(block)
    perm_schedule = perm_schedule[: len(all_cases)]

    kind_counts = Counter()
    for idx, case in enumerate(all_cases):
        kind_counts[case["kind"]] += 1
        case["id"] = f"p1-{case['kind'][:3]}-{kind_counts[case['kind']]:03d}"
        case["order_index"] = idx
        case["arm_order"] = list(perm_schedule[idx])
        # Verify reachability and exact rules
        rep_board, rep_player = replay(case["prefix_moves"])
        assert rep_board == case["board"] and rep_player == case["player"], f"Replay mismatch {case['id']}"
        assert case["target"] in case["legal_columns"], f"Illegal target {case['id']}"
        if case["kind"] in ("win", "block"):
            assert tactical_target(case["board"], case["player"]) == (case["kind"], case["target"])

    write_json(pos_path, all_cases)
    pos_sha = file_sha256(pos_path)

    # Verify slot balance of arm_order
    slot_counts = {slot: dict(Counter(c["arm_order"][slot] for c in all_cases)) for slot in range(4)}
    lock = {
        "schema": "rtp-phase-g-time-instr-2x2-dataset-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {"total": len(all_cases), "win": n_win, "block": n_block, "strategic": n_strategic},
        "solver_depth": solver_depth,
        "seed_base": seed_base,
        "games": games,
        "selection_seed": selection_seed,
        "positions_path": str(pos_path.resolve()),
        "positions_sha256": pos_sha,
        "arm_order_slot_balance": slot_counts,
        "prior_excluded": prior_info,
        "target_distribution": {
            k: dict(sorted(Counter(c["target"] for c in all_cases if c["kind"] == k).items()))
            for k in ("win", "block", "strategic")
        },
        "player_distribution": {
            k: dict(Counter(c["player"] for c in all_cases if c["kind"] == k))
            for k in ("win", "block", "strategic")
        },
    }
    write_json(lock_path, lock)
    return all_cases


# ---------------------------------------------------------------------------
# Statistical analysis (exact McNemar, paired bootstrap CI, paired sign-flip perm)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial tail using log-space to avoid overflow/underflow
    tail = 0.0
    for i in range(k + 1):
        tail += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_and_perm(diffs: list[float], seed: int = 20261129, n_boot: int = 10_000) -> dict:
    n = len(diffs)
    if n == 0:
        return {"mean": 0.0, "median": 0.0, "ci95_mean": [0.0, 0.0], "ci95_median": [0.0, 0.0], "perm_p": 1.0}
    obs_mean = sum(diffs) / n
    obs_med = statistics.median(diffs)
    rng = random.Random(seed)
    boot_means = []
    boot_meds = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
        boot_meds.append(statistics.median(sample))
    boot_means.sort()
    boot_meds.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)

    # Exact paired sign-flip permutation test on mean
    extreme = 0
    abs_obs = abs(obs_mean)
    for _ in range(n_boot):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(s) >= abs_obs - 1e-12:
            extreme += 1
    perm_p = (extreme + 1) / (n_boot + 1)
    return {
        "n": n,
        "mean": round(obs_mean, 5),
        "median": round(obs_med, 5),
        "ci95_mean": [round(boot_means[lo_idx], 5), round(boot_means[hi_idx], 5)],
        "ci95_median": [round(boot_meds[lo_idx], 5), round(boot_meds[hi_idx], 5)],
        "perm_p": round(perm_p, 6),
    }


def nearest_percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def score_row(case: dict, arm: str, slot_idx: int, prompt: str, result: dict, wall_ms: float, ts_utc: str) -> dict:
    gen_text = result["generated_text"]
    col = parse_final_move(gen_text)
    format_ok = col is not None
    legal = bool(format_ok and col in case["legal_columns"])
    mm = case["minimax"]
    col_info = mm["columns"].get(str(col)) if legal else None

    if legal and col_info is not None:
        optimal = bool(col_info["is_optimal"])
        target_hit = bool(col == case["target"])
        utility = float(col_info["utility"])
        regret = float(col_info["utility_regret"])
        raw_regret = int(col_info["raw_regret"])
        allows_opp_win1 = bool(col_info["allows_opp_win1"])
        status = "optimal" if optimal else "suboptimal_legal"
    else:
        optimal = False
        target_hit = False
        # Illegal or missing move receives worst-case forfeit utility (-1.0)
        utility = -1.0
        regret = round(float(mm["best_utility"]) - (-1.0), 4)
        raw_regret = int(mm["best_score"] - (-100_000))
        allows_opp_win1 = True
        status = "missing_format" if not format_ok else "illegal_col"

    cot_diag = parse_cot_diagnostics(gen_text, case, col) if ARM_SPEC[arm]["reasoning"] == "cot" else None
    return {
        "case_id": case["id"],
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "optimal_columns": mm["optimal_columns"],
        "legal_columns": case["legal_columns"],
        "arm": arm,
        "reasoning": ARM_SPEC[arm]["reasoning"],
        "time_instr": ARM_SPEC[arm]["time_instr"],
        "order_slot": slot_idx,
        "timestamp_utc": ts_utc,
        "prompt": prompt,
        "generated_text": gen_text,
        "parsed_column": col,
        "format_ok": format_ok,
        "legal": legal,
        "optimal": optimal,
        "target_hit": target_hit,
        "allows_opp_win1": allows_opp_win1,
        "minimax_utility": utility,
        "minimax_regret": regret,
        "minimax_raw_regret": raw_regret,
        "status": status,
        "prompt_tokens": int(result["prompt"]["n_tokens"]),
        "sampled_tokens": int(result["counts"]["sampled"]),
        "eog": bool(result["flags"]["eog"]),
        "cap_hit": bool(result["counts"]["sampled"] >= 512 and not result["flags"]["eog"]),
        "prefill_ms": round(float(result["timings_ms"]["prefill"]), 3),
        "generate_ms": round(float(result["timings_ms"]["generate"]), 3),
        "engine_total_ms": round(float(result["timings_ms"]["total"]), 3),
        "wall_ms": round(float(wall_ms), 3),
        "invariants_ok": bool(result["invariants"]["ok"]),
        "cot_diag": cot_diag,
    }


def analyze_runs(cases: list[dict], rows: list[dict]) -> dict:
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["case_id"]][r["arm"]] = r

    # Verify completeness
    complete_ids = [c["id"] for c in cases if set(by_case[c["id"]].keys()) == set(ARMS)]
    assert len(complete_ids) == len(cases), f"Incomplete pairing: {len(complete_ids)}/{len(cases)}"

    # Prompt token length balance check
    diff_ba_pt = [by_case[cid]["B"]["prompt_tokens"] - by_case[cid]["A"]["prompt_tokens"] for cid in complete_ids]
    diff_dc_pt = [by_case[cid]["D"]["prompt_tokens"] - by_case[cid]["C"]["prompt_tokens"] for cid in complete_ids]

    def arm_block(arm_rows: list[dict]) -> dict:
        n = len(arm_rows)
        opt = sum(r["optimal"] for r in arm_rows)
        tgt = sum(r["target_hit"] for r in arm_rows)
        leg = sum(r["legal"] for r in arm_rows)
        fmt = sum(r["format_ok"] for r in arm_rows)
        blun = sum(r["allows_opp_win1"] for r in arm_rows)
        caps = sum(r["cap_hit"] for r in arm_rows)
        utils = [r["minimax_utility"] for r in arm_rows]
        regs = [r["minimax_regret"] for r in arm_rows]
        toks = [r["sampled_tokens"] for r in arm_rows]
        wall = [r["wall_ms"] for r in arm_rows]
        gen = [r["generate_ms"] for r in arm_rows]
        ptoks = [r["prompt_tokens"] for r in arm_rows]
        out = {
            "n": n,
            "optimal": opt,
            "optimal_rate": round(opt / n, 4),
            "optimal_wilson95": wilson_ci(opt, n),
            "target_hit": tgt,
            "target_rate": round(tgt / n, 4),
            "legal": leg,
            "legal_rate": round(leg / n, 4),
            "format_ok": fmt,
            "format_rate": round(fmt / n, 4),
            "blunder_opp_win1": blun,
            "blunder_rate": round(blun / n, 4),
            "cap_hits": caps,
            "minimax_utility_mean": round(sum(utils) / n, 4),
            "minimax_regret_mean": round(sum(regs) / n, 4),
            "minimax_regret_median": round(statistics.median(regs), 4),
            "prompt_tokens_median": round(statistics.median(ptoks), 1),
            "tokens_mean": round(sum(toks) / n, 2),
            "tokens_p50": round(statistics.median(toks), 1),
            "tokens_p90": round(nearest_percentile(toks, 0.90), 1),
            "tokens_p95": round(nearest_percentile(toks, 0.95), 1),
            "tokens_max": max(toks),
            "wall_ms_mean": round(sum(wall) / n, 1),
            "wall_ms_p50": round(statistics.median(wall), 1),
            "wall_ms_p75": round(nearest_percentile(wall, 0.75), 1),
            "wall_ms_p90": round(nearest_percentile(wall, 0.90), 1),
            "wall_ms_p95": round(nearest_percentile(wall, 0.95), 1),
            "wall_ms_max": round(max(wall), 1),
            "gen_ms_p50": round(statistics.median(gen), 1),
            "status_counts": dict(Counter(r["status"] for r in arm_rows)),
        }
        if arm_rows and arm_rows[0]["cot_diag"] is not None:
            diags = [r["cot_diag"] for r in arm_rows]
            tflags = [d["target_flagged_in_scan"] for d in diags if d["target_flagged_in_scan"] is not None]
            follows = [d["move_follows_summary"] for d in diags if d["move_follows_summary"] is not None]
            out["cot_diag"] = {
                "all_legal_scanned": sum(d["all_legal_scanned"] for d in diags),
                "has_summary_line": sum(d["has_summary_line"] for d in diags),
                "target_flagged_in_scan": f"{sum(tflags)}/{len(tflags)}",
                "target_flagged_rate": round(sum(tflags) / len(tflags), 4) if tflags else 0.0,
                "move_follows_summary": f"{sum(follows)}/{len(follows)}",
                "move_follows_rate": round(sum(follows) / len(follows), 4) if follows else 0.0,
                "mean_scanned_cols": round(sum(d["n_scanned_cols"] for d in diags) / n, 2),
            }
        return out

    def paired_binary_contrast(cids: list[str], arm1: str, arm0: str, field: str, seed_off: int) -> dict:
        v1 = [1.0 if by_case[cid][arm1][field] else 0.0 for cid in cids]
        v0 = [1.0 if by_case[cid][arm0][field] else 0.0 for cid in cids]
        both1 = sum(1 for a, b in zip(v1, v0) if a == 1 and b == 1)
        both0 = sum(1 for a, b in zip(v1, v0) if a == 0 and b == 0)
        only1 = sum(1 for a, b in zip(v1, v0) if a == 1 and b == 0)
        only0 = sum(1 for a, b in zip(v1, v0) if a == 0 and b == 1)
        diffs = [a - b for a, b in zip(v1, v0)]
        bp = paired_bootstrap_and_perm(diffs, seed=20261129 + seed_off)
        return {
            "contrast": f"{arm1}_minus_{arm0}",
            "field": field,
            "n": len(cids),
            "both_1": both1,
            "both_0": both0,
            f"{arm1}_only": only1,
            f"{arm0}_only": only0,
            "diff": bp["mean"],
            "ci95": bp["ci95_mean"],
            "mcnemar_exact_p": round(exact_mcnemar_p(only1, only0), 6),
        }

    def factorial_2x2(cids: list[str], field: str, is_bool: bool, seed_off: int) -> dict:
        def val(cid: str, arm: str) -> float:
            v = by_case[cid][arm][field]
            return (1.0 if v else 0.0) if is_bool else float(v)

        cot_main = [0.5 * ((val(c, "C") - val(c, "A")) + (val(c, "D") - val(c, "B"))) for c in cids]
        tl_main = [0.5 * ((val(c, "B") - val(c, "A")) + (val(c, "D") - val(c, "C"))) for c in cids]
        inter = [(val(c, "D") - val(c, "C")) - (val(c, "B") - val(c, "A")) for c in cids]
        c_vs_a = [val(c, "C") - val(c, "A") for c in cids]
        d_vs_b = [val(c, "D") - val(c, "B") for c in cids]
        b_vs_a = [val(c, "B") - val(c, "A") for c in cids]
        d_vs_c = [val(c, "D") - val(c, "C") for c in cids]
        return {
            "cot_main_effect": paired_bootstrap_and_perm(cot_main, seed=100 + seed_off),
            "time_instr_main_effect": paired_bootstrap_and_perm(tl_main, seed=200 + seed_off),
            "interaction_DC_minus_BA": paired_bootstrap_and_perm(inter, seed=300 + seed_off),
            "simple_C_minus_A": paired_bootstrap_and_perm(c_vs_a, seed=400 + seed_off),
            "simple_D_minus_B": paired_bootstrap_and_perm(d_vs_b, seed=500 + seed_off),
            "simple_B_minus_A": paired_bootstrap_and_perm(b_vs_a, seed=600 + seed_off),
            "simple_D_minus_C": paired_bootstrap_and_perm(d_vs_c, seed=700 + seed_off),
        }

    overall_arms = {arm: arm_block([by_case[cid][arm] for cid in complete_ids]) for arm in ARMS}
    by_kind = {}
    for k in ("win", "block", "strategic"):
        kcids = [c["id"] for c in cases if c["kind"] == k]
        if not kcids:
            continue
        by_kind[k] = {
            "arms": {arm: arm_block([by_case[cid][arm] for cid in kcids]) for arm in ARMS},
            "factorial_optimal": factorial_2x2(kcids, "optimal", True, seed_off=hash(k) % 1000),
            "factorial_regret": factorial_2x2(kcids, "minimax_regret", False, seed_off=(hash(k) + 17) % 1000),
            "mcnemar_optimal": {
                "C_vs_A": paired_binary_contrast(kcids, "C", "A", "optimal", 11),
                "D_vs_B": paired_binary_contrast(kcids, "D", "B", "optimal", 12),
                "B_vs_A": paired_binary_contrast(kcids, "B", "A", "optimal", 13),
                "D_vs_C": paired_binary_contrast(kcids, "D", "C", "optimal", 14),
            },
        }

    return {
        "schema": "rtp-phase-g-time-instr-2x2-phase1-summary-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_positions": len(complete_ids),
        "n_runs": len(rows),
        "prompt_token_length_control": {
            "B_minus_A_min_max": [min(diff_ba_pt), max(diff_ba_pt)],
            "D_minus_C_min_max": [min(diff_dc_pt), max(diff_dc_pt)],
        },
        "arms": overall_arms,
        "paired_mcnemar_optimal": {
            "C_vs_A": paired_binary_contrast(complete_ids, "C", "A", "optimal", 1),
            "D_vs_B": paired_binary_contrast(complete_ids, "D", "B", "optimal", 2),
            "B_vs_A": paired_binary_contrast(complete_ids, "B", "A", "optimal", 3),
            "D_vs_C": paired_binary_contrast(complete_ids, "D", "C", "optimal", 4),
        },
        "paired_mcnemar_blunder": {
            "C_vs_A": paired_binary_contrast(complete_ids, "C", "A", "allows_opp_win1", 5),
            "D_vs_C": paired_binary_contrast(complete_ids, "D", "C", "allows_opp_win1", 6),
            "B_vs_A": paired_binary_contrast(complete_ids, "B", "A", "allows_opp_win1", 7),
            "D_vs_B": paired_binary_contrast(complete_ids, "D", "B", "allows_opp_win1", 8),
        },
        "factorial_2x2": {
            "optimal": factorial_2x2(complete_ids, "optimal", True, 10),
            "minimax_utility": factorial_2x2(complete_ids, "minimax_utility", False, 20),
            "minimax_regret": factorial_2x2(complete_ids, "minimax_regret", False, 30),
            "allows_opp_win1": factorial_2x2(complete_ids, "allows_opp_win1", True, 40),
            "sampled_tokens": factorial_2x2(complete_ids, "sampled_tokens", False, 50),
            "wall_ms": factorial_2x2(complete_ids, "wall_ms", False, 60),
        },
        "by_kind": by_kind,
    }


def audit_phase1(out_dir: Path) -> None:
    lock = json.loads((out_dir / "dataset-lock.json").read_text(encoding="utf-8"))
    pos_path = out_dir / "positions.json"
    assert file_sha256(pos_path) == lock["positions_sha256"], "positions.json SHA-256 mismatch!"
    cases = json.loads(pos_path.read_text(encoding="utf-8"))
    case_map = {c["id"]: c for c in cases}

    runs_path = out_dir / "runs.jsonl"
    raw_rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_rows) == len(cases) * 4, f"Expected {len(cases)*4} runs, got {len(raw_rows)}"

    # Independently re-parse every raw generated_text and recompute all flags & Minimax metrics
    for r in raw_rows:
        c = case_map[r["case_id"]]
        re_col = parse_final_move(r["generated_text"])
        assert re_col == r["parsed_column"], f"parse mismatch on {r['case_id']} {r['arm']}"
        re_fmt = re_col is not None
        re_leg = bool(re_fmt and re_col in c["legal_columns"])
        assert re_fmt == r["format_ok"] and re_leg == r["legal"]
        assert r["invariants_ok"] is True
        mm = c["minimax"]
        if re_leg:
            ci = mm["columns"][str(re_col)]
            assert bool(ci["is_optimal"]) == r["optimal"]
            assert abs(float(ci["utility"]) - r["minimax_utility"]) < 1e-6
            assert abs(float(ci["utility_regret"]) - r["minimax_regret"]) < 1e-6
            assert bool(ci["allows_opp_win1"]) == r["allows_opp_win1"]
        else:
            assert r["optimal"] is False and r["minimax_utility"] == -1.0

    # Verify recomputed summary matches saved summary.json
    re_sum = analyze_runs(cases, raw_rows)
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        for key in ("n", "optimal", "legal", "format_ok", "blunder_opp_win1", "minimax_utility_mean", "minimax_regret_mean"):
            assert re_sum["arms"][arm][key] == saved["arms"][arm][key], f"Summary mismatch {arm}.{key}"
    print(f"FAIL-CLOSED AUDIT PASSED! Verified {len(raw_rows)} raw runs across {len(cases)} locked positions.", flush=True)


def run_phase1(args) -> None:
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_path = out_dir / "positions.json"
    if pos_path.exists():
        cases = json.loads(pos_path.read_text(encoding="utf-8"))
    else:
        cases = generate_locked_dataset(
            out_dir, args.n_win, args.n_block, args.n_strategic,
            args.seed_base, args.games, args.solver_depth, args.selection_seed,
        )

    runs_path = out_dir / "runs.jsonl"
    done = set()
    rows = []
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["case_id"], r["arm"]))
                rows.append(r)

    config = {
        "model": str(args.model.resolve()),
        "binary": str(args.binary.resolve()),
        "backend": str(args.backend.resolve()),
        "n_ctx": 4096,
        "max_steps": args.max_steps,
        "temperature": 0,
        "hard_timeout": False,
        "arms": ARM_SPEC,
        "system_prompt": SYSTEM_PROMPT,
        "notice_no_time": NOTICE_NO_TIME,
        "notice_time_limit": NOTICE_TIME_LIMIT,
        "mode_direct": MODE_DIRECT,
        "mode_cot": MODE_COT,
    }
    write_json(out_dir / "config.json", config)

    print(f"[phase1] Starting warm llama.cpp session ({len(cases)} positions x 4 arms = {len(cases)*4} runs; {len(done)} already done)...", flush=True)
    with Engine(args.binary, args.model, args.backend, out_dir, n_ctx=4096, max_steps=args.max_steps) as eng:
        # 2 untimed warmups (discarded) so GPU clocks & CUDA kernels are warm before trial 0
        for w in range(2):
            eng.run(f"warmup-{w}", build_prompt(cases[0], "A" if w == 0 else "C"), 999900 + w)

        with runs_path.open("a", encoding="utf-8") as stream:
            for idx, case in enumerate(cases):
                for slot_idx, arm in enumerate(case["arm_order"]):
                    if (case["id"], arm) in done:
                        continue
                    prompt = build_prompt(case, arm)
                    ts_utc = datetime.now(timezone.utc).isoformat()
                    t0 = time.perf_counter()
                    res = eng.run(f"{case['id']}-{arm}", prompt, case["data_seed"] * 10 + ARMS.index(arm))
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    row = score_row(case, arm, slot_idx, prompt, res, wall_ms, ts_utc)
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                if (idx + 1) % 14 == 0 or (idx + 1) == len(cases):
                    arm_hits = {a: sum(r["optimal"] for r in rows if r["arm"] == a) for a in ARMS}
                    print(
                        f"  progress {idx+1:3d}/{len(cases)} | optimal so far: "
                        + " ".join(f"{a}={arm_hits[a]}/{idx+1}" for a in ARMS),
                        flush=True,
                    )

    summary = analyze_runs(cases, rows)
    write_json(out_dir / "summary.json", summary)
    audit_phase1(out_dir)

    print("\n=== PHASE 1 (2x2 UNTIMED) SUMMARY ===", flush=True)
    print(f"Prompt token length diff: B-A={summary['prompt_token_length_control']['B_minus_A_min_max']}, D-C={summary['prompt_token_length_control']['D_minus_C_min_max']}", flush=True)
    for arm in ARMS:
        s = summary["arms"][arm]
        print(
            f"  {arm} ({ARM_SPEC[arm]['label']:21s}): opt={s['optimal']:3d}/{s['n']} ({100*s['optimal_rate']:5.1f}%) "
            f"regret={s['minimax_regret_mean']:.3f} blun={s['blunder_opp_win1']:3d} legal={s['legal']:3d} fmt={s['format_ok']:3d} "
            f"tok_p50={s['tokens_p50']:4.1f} wall_p50={s['wall_ms_p50']:6.1f}ms p95={s['wall_ms_p95']:6.1f}ms",
            flush=True,
        )
    print("Paired McNemar (optimal):", json.dumps(summary["paired_mcnemar_optimal"], indent=2), flush=True)
    print("2x2 Factorial (optimal):", json.dumps(summary["factorial_2x2"]["optimal"], indent=2), flush=True)
    print("2x2 Factorial (minimax_regret):", json.dumps(summary["factorial_2x2"]["minimax_regret"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    ap.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    ap.add_argument("--n-win", type=int, default=56)
    ap.add_argument("--n-block", type=int, default=56)
    ap.add_argument("--n-strategic", type=int, default=28)
    ap.add_argument("--seed-base", type=int, default=980000)
    ap.add_argument("--games", type=int, default=1600)
    ap.add_argument("--solver-depth", type=int, default=7)
    ap.add_argument("--selection-seed", type=int, default=2026112901)
    ap.add_argument("--max-steps", type=int, default=512)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        audit_phase1(args.out)
    else:
        run_phase1(args)


if __name__ == "__main__":
    main()
