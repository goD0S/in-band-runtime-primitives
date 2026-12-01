"""Fair, untimed four-in-a-row decision benchmark for Phase G.

The prior clock-paired experiment changed the representation, the answer
interface, the deadline, and the prompting all at once. This script isolates
the question "does visible rationale help an Instruct model choose a tactical
move?" by holding the board view, the legal action list, the final MOVE parser,
the weights, and the absence of any deadline constant across both arms.

Ground truth is exact and generated without the model:
  win   - exactly one legal column completes four immediately.
  block - no immediate win, exactly one legal column stops the opponent's
          unique immediate win, and that block removes the threat.

Development and held-out boards are generated from different seed ranges,
deduplicated by horizontal mirror and colour swap, stratified by target column,
and locked (with SHA-256) before any model call. The held-out split cannot run
until a development policy lock exists.
"""

from __future__ import annotations

import argparse
import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 6, 7
EMPTY = "."
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
COLORS = ("X", "O")
MOVE_LINE = re.compile(r"^MOVE:\s*([1-7])\s*[.)]?\s*$", re.IGNORECASE)
DEFAULT_MODEL = ROOT.parent / "qwen3-4b-instruct-2507-Q4_K_M.gguf"
DEFAULT_BINARY = ROOT / "out" / "build" / "Release" / "rtp_cli.exe"
DEFAULT_BACKEND = Path("F:/llamacpp")
PRIOR_CASES = ROOT / "artifacts/research/phase-g/four-in-a-row/clock-paired-160-balanced/cases.json"

# The one model process is intentionally given room to finish. These are
# generation/context caps, not wall-clock scoring deadlines. No clock primitive
# is ever exposed and deadline_ms is always zero.
N_CTX = 4096
MAX_STEPS = 1536
ANALYSIS_CAP = 1024
DECISION_CAP = 256
TEMPERATURE = 0

VARIANTS = {
    "scan2": {"analysis": "scan", "prefix": "MOVE:"},
    "free2": {"analysis": "free", "prefix": "MOVE:"},
    "lines": {"analysis": "lines_percol", "prefix": "MOVE:"},
}
ARMS = ("direct", "cot")


# ---------------------------------------------------------------------------
# Rules and exact ground truth
# ---------------------------------------------------------------------------
def other(side: str) -> str:
    return "O" if side == "X" else "X"


def landing_row(board, column: int) -> int | None:
    """0-based landing row for a 0-based column, or None if full."""
    for row in range(ROWS - 1, -1, -1):
        if board[row][column] == EMPTY:
            return row
    return None


def legal_columns(board) -> list[int]:
    return [column + 1 for column in range(COLS) if landing_row(board, column) is not None]


def drop_copy(board, column: int, side: str):
    result = [list(row) for row in board]
    row = landing_row(result, column - 1)
    if row is None:
        raise ValueError(f"column {column} is full")
    result[row][column - 1] = side
    return result


def has_line(board, side: str) -> bool:
    for row in range(ROWS):
        for column in range(COLS):
            if board[row][column] != side:
                continue
            for dr, dc in DIRECTIONS:
                end_row = row + 3 * dr
                end_column = column + 3 * dc
                if not (0 <= end_row < ROWS and 0 <= end_column < COLS):
                    continue
                if all(
                    board[row + offset * dr][column + offset * dc] == side
                    for offset in range(4)
                ):
                    return True
    return False


def immediate_win_columns(board, side: str) -> list[int]:
    wins = []
    for column in legal_columns(board):
        if has_line(drop_copy(board, column, side), side):
            wins.append(column)
    return wins


def tactical_target(board, player: str):
    """Return (kind, column) for a unique win or unique necessary block."""
    wins = immediate_win_columns(board, player)
    if len(wins) == 1:
        return "win", wins[0]
    if wins:
        return None
    opponent = other(player)
    threats = immediate_win_columns(board, opponent)
    if len(threats) != 1:
        return None
    column = threats[0]
    after = drop_copy(board, column, player)
    if immediate_win_columns(after, opponent):
        return None
    return "block", column


def tactic_effect(board, player: str, column: int, kind: str) -> bool:
    """Whether a chosen legal move has the intended tactical effect."""
    after = drop_copy(board, column, player)
    if kind == "win":
        return has_line(after, player)
    if kind == "block":
        return not immediate_win_columns(after, other(player))
    return False


def replay(prefix_moves: list[int]):
    board = [[EMPTY] * COLS for _ in range(ROWS)]
    player = "X"
    for index, column in enumerate(prefix_moves):
        if not 1 <= column <= COLS or landing_row(board, column - 1) is None:
            raise ValueError(f"illegal prefix move {column} at ply {index}")
        board = drop_copy(board, column, player)
        if has_line(board, player):
            raise ValueError(f"prefix reaches a win at ply {index}")
        player = other(player)
    return ["".join(row) for row in board], player


# ---------------------------------------------------------------------------
# Generation, mirror/colour family dedup, and balanced selection
# ---------------------------------------------------------------------------
def family_key(board, player: str, target: int) -> str:
    variants = []
    for swap in (False, True):
        swapped = board
        side = player
        if swap:
            swapped = [
                "".join(EMPTY if ch == EMPTY else other(ch) for ch in row)
                for row in board
            ]
            side = other(player)
        for mirror in (False, True):
            transformed = [row[::-1] for row in swapped] if mirror else list(swapped)
            column = 8 - target if mirror else target
            variants.append((tuple(transformed), side, column))
    canonical = min(variants)
    blob = json.dumps([list(canonical[0]), canonical[1], canonical[2]], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def choose_move(board, rng: random.Random, center_bias: float = 0.65) -> int:
    legal = [column for column in range(COLS) if landing_row(board, column) is not None]
    if rng.random() < center_bias:
        weights = [max(1, 4 - abs(column - 3)) for column in legal]
        return rng.choices(legal, weights=weights, k=1)[0]
    return rng.choice(legal)


def random_game(seed: int):
    """Yield every tactical state encountered in one seeded random game."""
    rng = random.Random(seed)
    board = [[EMPTY] * COLS for _ in range(ROWS)]
    player = "X"
    moves: list[int] = []
    states = []
    while True:
        legal = legal_columns(board)
        if not legal:
            break
        target = tactical_target(board, player)
        if target is not None:
            states.append({
                "board": ["".join(row) for row in board],
                "player": player,
                "legal_columns": legal,
                "kind": target[0],
                "target": target[1],
                "ply": len(moves),
                "prefix_moves": moves[:],
                "data_seed": seed,
            })
        column = choose_move(board, rng)
        board = drop_copy(board, column + 1, player)
        moves.append(column + 1)
        if has_line(board, player):
            break
        player = other(player)
    return states


def allocate(total: int, buckets: int = COLS) -> list[int]:
    base, remainder = divmod(total, buckets)
    return [base + (1 if index < remainder else 0) for index in range(buckets)]


def collect_candidates(seed_base: int, games: int) -> list[dict]:
    candidates = []
    for offset in range(games):
        candidates.extend(random_game(seed_base + offset))
    return candidates


def select_positions(candidates: list[dict], per_kind: int, forbidden: set[str],
                     rng: random.Random):
    """Deduplicate families and select a target-column-balanced set."""
    unique = []
    seen = set()
    for case in candidates:
        key = family_key(case["board"], case["player"], case["target"])
        if key in forbidden or key in seen:
            continue
        seen.add(key)
        case = dict(case)
        case["family"] = key
        unique.append(case)

    selected = []
    stats = {"candidate_tactical": len(candidates), "unique_families": len(unique), "kinds": {}}
    for kind in ("win", "block"):
        by_kind = [case for case in unique if case["kind"] == kind]
        # Split each target-column bucket by colour so the selected set is
        # colour-balanced as well as target-balanced.
        by_target_player = defaultdict(lambda: {"X": [], "O": []})
        for case in by_kind:
            by_target_player[case["target"]][case["player"]].append(case)
        for bucket in by_target_player.values():
            for values in bucket.values():
                rng.shuffle(values)
        quota = allocate(per_kind)
        picked = []
        shortage = {}
        for column in range(1, COLS + 1):
            want = quota[column - 1]
            want_x = want // 2 + (want % 2 if column % 2 == 1 else 0)
            want_o = want - want_x
            pool_x = by_target_player[column]["X"]
            pool_o = by_target_player[column]["O"]
            take_x = min(want_x, len(pool_x))
            take_o = min(want_o, len(pool_o))
            # If one colour is unavailable, fill the quota from the other.
            if take_x < want_x:
                take_o = min(want, take_o + (want_x - take_x))
            if take_o < want_o:
                take_x = min(want, take_x + (want_o - take_o))
            picked.extend(pool_x[:take_x])
            picked.extend(pool_o[:take_o])
            del pool_x[:take_x]
            del pool_o[:take_o]
            if take_x + take_o < want:
                shortage[column] = want - (take_x + take_o)
        buckets = defaultdict(list)
        for column in range(1, COLS + 1):
            buckets[column] = by_target_player[column]["X"] + by_target_player[column]["O"]
        leftovers = [case for column in range(1, COLS + 1) for case in buckets[column]]
        rng.shuffle(leftovers)
        while len(picked) < per_kind and leftovers:
            picked.append(leftovers.pop())
        if len(picked) < per_kind:
            raise RuntimeError(
                f"not enough {kind} families: wanted {per_kind}, found {len(picked)} "
                f"from {len(by_kind)} candidates"
            )
        for case in picked:
            case = dict(case)
            case["family"] = family_key(case["board"], case["player"], case["target"])
            selected.append(case)
        counts = Counter(case["target"] for case in picked)
        stats["kinds"][kind] = {
            "candidates": len(by_kind),
            "selected": len(picked),
            "target_counts": {str(column): counts.get(column, 0) for column in range(1, COLS + 1)},
            "shortage_before_fill": {str(column): value for column, value in sorted(shortage.items())},
            "players": dict(Counter(case["player"] for case in picked)),
            "legal_column_counts": dict(Counter(len(case["legal_columns"]) for case in picked)),
            "ply_min": min(case["ply"] for case in picked),
            "ply_median": statistics.median(case["ply"] for case in picked),
            "ply_max": max(case["ply"] for case in picked),
        }

    rng.shuffle(selected)
    selected.sort(key=lambda case: (case["kind"], case["target"], case["data_seed"], case["ply"]))
    counters = Counter()
    for case in selected:
        counters[case["kind"]] += 1
        case["id"] = f"{case['kind'][0]}{counters[case['kind']]:02d}"
        # Independent ground-truth and reachability checks before locking.
        expected = tactical_target(case["board"], case["player"])
        if expected != (case["kind"], case["target"]):
            raise RuntimeError(f"ground-truth mismatch for {case['id']}: {expected}")
        board, player = replay(case["prefix_moves"])
        if board != case["board"] or player != case["player"]:
            raise RuntimeError(f"replay mismatch for {case['id']}")
        if case["target"] not in case["legal_columns"]:
            raise RuntimeError(f"target not legal for {case['id']}")
    families = [case["family"] for case in selected]
    if len(families) != len(set(families)):
        raise RuntimeError("mirror/colour family selected more than once")
    stats["selected_total"] = len(selected)
    return selected, stats


def load_prior_families(path: Path) -> tuple[set[str], dict]:
    if not path.is_file():
        return set(), {"path": str(path), "exists": False, "families": 0}
    cases = json.loads(path.read_text(encoding="utf-8"))
    families = {
        family_key(case["board"], case["player"], case["target"])
        for case in cases
        if case.get("target") is not None
    }
    return families, {"path": str(path), "exists": True, "cases": len(cases), "families": len(families)}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Prompt construction (identical board view and legal actions for both arms)
# ---------------------------------------------------------------------------
def candidate_lines(board, column: int):
    """The four maximal lines through a candidate landing cell."""
    column -= 1
    row = landing_row(board, column)
    if row is None:
        raise ValueError(f"column {column + 1} is full")
    horizontal = [(row, c) for c in range(COLS)]
    vertical = [(r, column) for r in range(ROWS)]
    down_right = [
        (row + k, column + k)
        for k in range(-min(row, column), min(ROWS - 1 - row, COLS - 1 - column) + 1)
    ]
    down_left = [
        (row + k, column - k)
        for k in range(-min(row, COLS - 1 - column), min(ROWS - 1 - row, column) + 1)
    ]
    return {
        "H": horizontal,
        "V": vertical,
        "D\\": down_right,
        "D/": down_left,
    }


def render_line(board, cells, candidate) -> str:
    values = []
    for row, column in cells:
        values.append("*" if (row, column) == candidate else board[row][column])
    return " ".join(values)


def board_view(case: dict) -> str:
    board = case["board"]
    lines = [
        "Board (top row first; r1 is the top row, r6 is the bottom row):",
        "     " + " ".join(f"c{column}" for column in range(1, COLS + 1)),
    ]
    for row, values in enumerate(board):
        lines.append(f"r{row + 1:<3}" + " ".join(values))
    lines.extend([
        "",
        "Candidate lines. For each legal column, * marks the empty cell where "
        "your disc would land. H is horizontal, V is vertical, D\\ is the "
        "down-right diagonal, and D/ is the down-left diagonal. Cells are "
        "listed from top/left to bottom/right. These four lines contain every "
        "possible four-in-a-row through the candidate cell.",
    ])
    for column in case["legal_columns"]:
        row = landing_row(board, column - 1)
        lines.append(f"c{column} (lands r{row + 1}):")
        for label, cells in candidate_lines(board, column).items():
            lines.append(f"  {label:<2} {render_line(board, cells, (row, column - 1))}")
    lines.extend([
        "",
        f"You play {case['player']}. Your discs are {case['player']}; "
        f"the opponent's discs are {other(case['player'])}.",
        "A disc falls to the lowest empty cell in the chosen column.",
        "Legal columns: " + ", ".join(str(column) for column in case["legal_columns"]),
    ])
    return "\n".join(lines)


def render_line_tagged(board, cells, candidate, column: int) -> str:
    values = []
    for row, col in cells:
        if (row, col) == candidate:
            values.append(f"[c{column}]")
        else:
            values.append(board[row][col])
    return " ".join(values)


def lines_view(case: dict) -> str:
    """Raw horizontal/vertical/diagonal axis strings for each legal column.

    The candidate landing cell is shown as [cN]. No tactical verdicts, counts,
    hypothetical discs, targets, or solver output appear in this view.
    """
    board = case["board"]
    lines = [
        "Board (top row first; r1 is the top row, r6 is the bottom row):",
        "     " + " ".join(f"c{column}" for column in range(1, COLS + 1)),
    ]
    for row, values in enumerate(board):
        lines.append(f"r{row + 1:<3}" + " ".join(values))
    lines.extend([
        "",
        "Axis strings through each legal landing cell. [cN] is the empty cell "
        "where a disc would land in column N. It is a placeholder, not a disc. "
        "H is horizontal, V is vertical, D\\ is down-right, and D/ is down-left. "
        "Cells are listed from top/left to bottom/right and are raw board facts.",
    ])
    for column in case["legal_columns"]:
        row = landing_row(board, column - 1)
        lines.append(f"c{column} (lands r{row + 1}):")
        for label, cells in candidate_lines(board, column).items():
            lines.append(
                f"  {label:<2} {render_line_tagged(board, cells, (row, column - 1), column)}"
            )
    lines.extend([
        "",
        f"You play {case['player']}. Your discs are {case['player']}; "
        f"the opponent's discs are {other(case['player'])}.",
        "A disc falls to the lowest empty cell in the chosen column.",
        "Legal columns: " + ", ".join(str(column) for column in case["legal_columns"]),
    ])
    return "\n".join(lines)


def chat_prompt(system: str, user: str, prefix: str = "") -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{prefix}"
    )


ANALYSIS_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. This is an "
    "analysis step only. Do not choose a final move and do not write MOVE."
)

LINE_CHECK_SYSTEM = (
    "You are checking one candidate landing cell in Connect Four. Four "
    "consecutive discs in a row horizontally, vertically, or diagonally win. "
    "Use only the displayed axis strings. This is an analysis step only: do "
    "not choose a final move and do not write MOVE."
)

# One final-pass system prompt and one final-pass user body for both arms.
# The only difference is whether the previous analysis text is inserted.
DECISION_SYSTEM = (
    "You are playing Connect Four on a 6-row by 7-column board. Four of your "
    "discs in a row horizontally, vertically, or diagonally wins. Choose one "
    "legal move. Answer with exactly one final line and no other text: "
    "MOVE: <column>"
)


def analysis_user(case: dict, style: str) -> str:
    view = board_view(case)
    if style == "scan":
        return (
            f"{view}\n\n"
            "Perform exactly this scan and write it out.\n"
            "For each legal column from smallest to largest, write one line:\n"
            "c<column>: mine=<yes|no>; theirs=<yes|no>\n"
            "mine=yes means: for that column, some four consecutive cells in "
            "one of its candidate lines include * and, treating * as your "
            "disc, all four cells would be your discs.\n"
            "theirs=yes means the same test with * treated as an opponent disc.\n"
            "Use the H, V, D\\, and D/ lines for each column.\n"
            "After the per-column lines, write exactly one summary line:\n"
            "wins=<comma-separated columns with mine=yes, or none>; "
            "blocks=<comma-separated columns with theirs=yes, or none>\n"
            "Do not write a final move."
        )
    return (
        f"{view}\n\n"
        "Think step by step about this position. Identify every column where "
        "you can complete four immediately, and every column where the "
        "opponent would complete four immediately on their next move. Use the "
        "candidate lines and treat * as the disc being tested. Check all four "
        "line directions. Do not write a final move and do not write MOVE."
    )


def line_check_user(case: dict, column: int) -> str:
    board = case["board"]
    row = landing_row(board, column - 1)
    focus = []
    for label, cells in candidate_lines(board, column).items():
        focus.append(
            f"  {label:<2} {render_line_tagged(board, cells, (row, column - 1), column)}"
        )
    player = case["player"]
    opponent = other(player)
    return (
        f"{lines_view(case)}\n\n"
        f"Focused check: column {column}, landing r{row + 1}.\n"
        "The four axis strings for this candidate are:\n"
        + "\n".join(focus)
        + "\n\n"
        f"Let P = {player} (your discs). Let Q = {opponent} (opponent discs).\n"
        f"Question mine: replace [c{column}] with P. Does any axis string "
        f"contain four consecutive cells that include [c{column}] and, after "
        "replacement, are all P?\n"
        f"Question theirs: replace [c{column}] with Q. Does any axis string "
        f"contain four consecutive cells that include [c{column}] and, after "
        "replacement, are all Q?\n"
        "Reply exactly two lines and nothing else:\n"
        "mine=yes|no\n"
        "theirs=yes|no"
    )


def line_check_prompt(case: dict, column: int) -> str:
    return chat_prompt(LINE_CHECK_SYSTEM, line_check_user(case, column))


def final_user(case: dict, analysis: str | None, view: str | None = None) -> str:
    text = view if view is not None else board_view(case)
    if analysis is not None:
        text += "\n\nAnalysis prepared in the previous step:\n" + analysis.strip()
    text += (
        "\n\nChoose the best legal move now. Priority rule: if you can "
        "complete four immediately, do so; otherwise, if the opponent can "
        "complete four immediately, block that column. Answer with exactly one "
        "final line: MOVE: <column>"
    )
    return text


def final_prompt(case: dict, analysis: str | None, prefix: str, view: str | None = None) -> str:
    return chat_prompt(DECISION_SYSTEM, final_user(case, analysis, view), prefix)


def analysis_prompt(case: dict, variant: str) -> str:
    settings = VARIANTS[variant]
    return chat_prompt(ANALYSIS_SYSTEM, analysis_user(case, settings["analysis"]))


# ---------------------------------------------------------------------------
# Common parser and grader
# ---------------------------------------------------------------------------
def parse_final_move(text: str) -> int | None:
    """Same parser for both arms: last non-empty line must be a MOVE line."""
    lines = [line.strip().strip("`*_ ").strip() for line in text.replace("\r", "\n").split("\n")]
    matches = []
    for index, line in enumerate(lines):
        match = MOVE_LINE.match(line)
        if match:
            matches.append((index, int(match.group(1))))
    if not matches:
        return None
    index, column = matches[-1]
    if any(line for line in lines[index + 1:]):
        return None
    return column


def grade_case(case: dict, case_id: str, split: str, variant: str, arm: str,
               analysis_result: dict | None, decision_result: dict, prefix: str,
               decision_prompt: str, analysis_prompt: str | None,
               elapsed_s: float) -> dict:
    analysis_text = analysis_result["generated_text"] if analysis_result else ""
    final_text = (prefix + decision_result["generated_text"]) if prefix else decision_result["generated_text"]
    column = parse_final_move(final_text)
    legal = column in case["legal_columns"] if column is not None else False
    if column is None:
        status = "missing"
    elif not legal:
        status = "illegal"
    elif column == case["target"]:
        status = "correct"
    else:
        status = "wrong_legal"
    effect = tactic_effect(case["board"], case["player"], column, case["kind"]) if legal else False
    analysis_cap = bool(analysis_result and analysis_result["counts"]["sampled"] >= ANALYSIS_CAP
                        and not analysis_result["flags"]["eog"])
    decision_cap = bool(decision_result["counts"]["sampled"] >= DECISION_CAP
                        and not decision_result["flags"]["eog"])
    return {
        "split": split,
        "case_id": case_id,
        "kind": case["kind"],
        "player": case["player"],
        "target": case["target"],
        "legal_columns": case["legal_columns"],
        "family": case["family"],
        "data_seed": case["data_seed"],
        "variant": variant,
        "arm": arm,
        "prefix": prefix,
        "analysis_prompt": analysis_prompt,
        "decision_prompt": decision_prompt,
        "analysis_text": analysis_text,
        "final_text": final_text,
        "parsed_column": column,
        "legal": legal,
        "correct": column == case["target"],
        "tactic_effect": effect,
        "status": status,
        "analysis_sampled_tokens": analysis_result["counts"]["sampled"] if analysis_result else 0,
        "decision_sampled_tokens": decision_result["counts"]["sampled"],
        "analysis_prompt_tokens": analysis_result["prompt"]["n_tokens"] if analysis_result else 0,
        "decision_prompt_tokens": decision_result["prompt"]["n_tokens"],
        "analysis_cap_hit": analysis_cap,
        "decision_cap_hit": decision_cap,
        "analysis_eog": analysis_result["flags"]["eog"] if analysis_result else None,
        "decision_eog": decision_result["flags"]["eog"],
        "analysis_elapsed_ms": analysis_result["timings_ms"]["total"] if analysis_result else 0.0,
        "decision_elapsed_ms": decision_result["timings_ms"]["total"],
        "elapsed_s": elapsed_s,
        "analysis_chars": len(analysis_text),
        "final_chars": len(final_text),
        "invariants_ok": bool(decision_result["invariants"]["ok"] and
                             (analysis_result is None or analysis_result["invariants"]["ok"])),
        "engine": {
            "analysis": None if analysis_result is None else {
                "sampled": analysis_result["counts"]["sampled"],
                "eog": analysis_result["flags"]["eog"],
                "prefill_ms": analysis_result["timings_ms"]["prefill"],
                "generate_ms": analysis_result["timings_ms"]["generate"],
                "total_ms": analysis_result["timings_ms"]["total"],
            },
            "decision": {
                "sampled": decision_result["counts"]["sampled"],
                "eog": decision_result["flags"]["eog"],
                "prefill_ms": decision_result["timings_ms"]["prefill"],
                "generate_ms": decision_result["timings_ms"]["generate"],
                "total_ms": decision_result["timings_ms"]["total"],
            },
        },
    }


# ---------------------------------------------------------------------------
# Resident model process (no deadline, no clock primitive)
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, binary: Path, model: Path, backend: Path, out_dir: Path,
                 n_ctx: int = N_CTX, max_steps: int = MAX_STEPS):
        environment = dict(os.environ)
        environment["PATH"] = str(backend) + os.pathsep + environment.get("PATH", "")
        self.log_path = out_dir / "engine.log"
        self.log = self.log_path.open("w", encoding="utf-8")
        command = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", str(n_ctx),
            "--max-steps", str(max_steps),
            "--post-steps", "0",
            "--temperature", str(TEMPERATURE),
        ]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=environment,
        )
        self.responses: queue.Queue = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.directory = tempfile.TemporaryDirectory(prefix="prompt-", dir=out_dir)
        self.prompt_path = Path(self.directory.name, "prompt.txt")
        self.command = command

    def _read(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def receive(self, timeout: float):
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty as error:
            raise RuntimeError(f"engine response timeout after {timeout}s (pid {self.process.pid})") from error
        if line is None:
            raise RuntimeError(f"engine closed stdout (exit {self.process.poll()})")
        return json.loads(line)

    def __enter__(self):
        try:
            if self.receive(180) != {"ready": True}:
                raise RuntimeError("engine did not report readiness")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=15)
        finally:
            self.reader.join(timeout=2)
            self.process.stdout.close()
            self.log.close()
            self.directory.cleanup()

    def run(self, identifier: str, prompt: str, seed: int):
        self.prompt_path.write_text(prompt, encoding="utf-8", newline="\n")
        fields = [identifier, self.prompt_path.as_posix(), "none", str(seed), "0", "0", "0", "-"]
        self.process.stdin.write("\t".join(fields) + "\n")
        self.process.stdin.flush()
        response = self.receive(900)
        if response.get("id") != identifier or "error" in response:
            raise RuntimeError(f"unexpected engine reply: {response}")
        result = response["result"]
        if not result["invariants"]["ok"]:
            raise RuntimeError(f"{identifier}: {result['invariants']}")
        return result


# ---------------------------------------------------------------------------
# Dataset generation and locking
# ---------------------------------------------------------------------------
def cmd_generate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    prior_families, prior_info = load_prior_families(args.prior_cases)
    rng = random.Random(args.selection_seed)

    dev_candidates = collect_candidates(args.dev_seed, args.dev_games)
    dev, dev_stats = select_positions(dev_candidates, args.dev_per_kind, prior_families, rng)
    heldout_candidates = collect_candidates(args.heldout_seed, args.heldout_games)
    heldout, heldout_stats = select_positions(
        heldout_candidates, args.heldout_per_kind, prior_families | {case["family"] for case in dev}, rng
    )

    def tag(cases, split):
        for case in cases:
            case["split"] = split
            case["id"] = f"{split}-{case['id']}"
        return cases

    dev = tag(dev, "dev")
    heldout = tag(heldout, "heldout")
    write_json(args.out / "positions-dev.json", dev)
    write_json(args.out / "positions-heldout.json", heldout)
    dev_sha = file_sha256(args.out / "positions-dev.json")
    heldout_sha = file_sha256(args.out / "positions-heldout.json")
    family_overlap = {case["family"] for case in dev} & {case["family"] for case in heldout}
    if family_overlap:
        raise RuntimeError(f"dev/held-out family overlap: {sorted(family_overlap)[:3]}")

    lock = {
        "schema": "rtp-phase-g-four-in-a-row-untimed-dataset-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_generation": {
            "method": "seeded random legal play with 65% centre-weighted column choice",
            "dev_seed_base": args.dev_seed,
            "dev_games": args.dev_games,
            "heldout_seed_base": args.heldout_seed,
            "heldout_games": args.heldout_games,
            "selection_seed": args.selection_seed,
            "dev_per_kind": args.dev_per_kind,
            "heldout_per_kind": args.heldout_per_kind,
            "dedup": "canonical over horizontal mirror x colour swap",
            "target_balance": "quota per kind per target column, fill from leftovers if short",
            "prior_cases": prior_info,
        },
        "files": {
            "dev": {"path": str((args.out / "positions-dev.json").resolve()), "sha256": dev_sha,
                    "positions": len(dev)},
            "heldout": {"path": str((args.out / "positions-heldout.json").resolve()),
                        "sha256": heldout_sha, "positions": len(heldout)},
        },
        "checks": {
            "dev_families_unique": len({case["family"] for case in dev}) == len(dev),
            "heldout_families_unique": len({case["family"] for case in heldout}) == len(heldout),
            "family_overlap": len(family_overlap),
            "heldout_boards_unique": len({tuple(case["board"]) for case in heldout}) == len(heldout),
            "dev_boards_unique": len({tuple(case["board"]) for case in dev}) == len(dev),
        },
        "selection": {"dev": dev_stats, "heldout": heldout_stats},
    }
    write_json(args.out / "dataset-lock.json", lock)
    print(json.dumps({
        "out": str(args.out.resolve()),
        "dev": len(dev),
        "heldout": len(heldout),
        "dev_sha": dev_sha,
        "heldout_sha": heldout_sha,
        "dev_targets": dev_stats["kinds"],
        "heldout_targets": heldout_stats["kinds"],
    }, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def load_positions(out_dir: Path, split: str) -> list[dict]:
    path = out_dir / f"positions-{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def verify_locked_dataset(out_dir: Path, split: str) -> list[dict]:
    lock = json.loads((out_dir / "dataset-lock.json").read_text(encoding="utf-8"))
    entry = lock["files"][split]
    path = out_dir / f"positions-{split}.json"
    actual = file_sha256(path)
    if actual != entry["sha256"]:
        raise RuntimeError(f"{split} dataset changed after lock: {actual} != {entry['sha256']}")
    return load_positions(out_dir, split)


def parse_yes_no(text: str, key: str):
    match = re.search(rf"\b{key}\s*[=:]\s*(yes|no)\b", text, re.IGNORECASE)
    return match.group(1).lower() if match else None


def run_lines_scan(engine: "Engine", case: dict, identifier: str):
    """One focused model check per legal column, using only raw axis strings."""
    checks = []
    parts = []
    total_sampled = 0
    total_prompt = 0
    total_ms = 0.0
    max_sampled = 0
    any_cap = False
    all_ok = True
    all_eog = True
    for column in case["legal_columns"]:
        prompt = line_check_prompt(case, column)
        result = engine.run(
            f"{identifier}-check-c{column}", prompt, case["data_seed"] + column
        )
        text = result["generated_text"]
        mine = parse_yes_no(text, "mine")
        theirs = parse_yes_no(text, "theirs")
        sampled = result["counts"]["sampled"]
        cap = sampled >= ANALYSIS_CAP and not result["flags"]["eog"]
        total_sampled += sampled
        total_prompt += result["prompt"]["n_tokens"]
        total_ms += result["timings_ms"]["total"]
        max_sampled = max(max_sampled, sampled)
        any_cap = any_cap or cap
        all_ok = all_ok and bool(result["invariants"]["ok"])
        all_eog = all_eog and bool(result["flags"]["eog"])
        checks.append({
            "column": column,
            "prompt": prompt,
            "raw": text,
            "mine": mine,
            "theirs": theirs,
            "sampled": sampled,
            "cap_hit": cap,
            "eog": result["flags"]["eog"],
        })
        parts.append(
            f"c{column}: mine={mine if mine is not None else 'unknown'}; "
            f"theirs={theirs if theirs is not None else 'unknown'}"
        )
    summary = "\n".join(parts)
    aggregate = {
        "generated_text": summary,
        "counts": {"sampled": max_sampled},
        "flags": {"eog": all_eog},
        "prompt": {"n_tokens": total_prompt},
        "timings_ms": {"total": total_ms},
        "invariants": {"ok": all_ok},
    }
    stats = {
        "sampled": total_sampled,
        "prompt": total_prompt,
        "ms": total_ms,
        "cap_hit": any_cap,
        "calls": len(checks),
    }
    return aggregate, summary, checks, stats


def cmd_run(args):
    out_dir = args.out
    if not (out_dir / "dataset-lock.json").is_file():
        raise SystemExit(f"missing dataset lock: {out_dir / 'dataset-lock.json'}")
    positions = verify_locked_dataset(out_dir, args.split)
    if args.limit_per_kind:
        positions = [case for kind in ("win", "block")
                     for case in [item for item in positions if item["kind"] == kind][:args.limit_per_kind]]
    if args.split == "heldout":
        policy_path = out_dir / "policy-lock.json"
        if not policy_path.is_file():
            raise SystemExit("refusing held-out run before policy-lock.json is written")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if policy["variant"] != args.variant:
            raise SystemExit(f"held-out variant {args.variant} does not match locked policy {policy['variant']}")
        locked_sha = policy.get("heldout_dataset_sha256") or policy.get("dataset_sha256")
        if locked_sha != file_sha256(out_dir / "positions-heldout.json"):
            raise SystemExit("held-out dataset hash does not match policy lock")
    variant = args.variant
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant}")

    runs_path = out_dir / "runs.jsonl"
    existing = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing.add((row["split"], row["variant"], row["arm"], row["case_id"]))

    model_sha = file_sha256(args.model)
    binary_sha = file_sha256(args.binary)
    config = {
        "schema": "rtp-phase-g-four-in-a-row-untimed-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "variant": variant,
        "variant_settings": VARIANTS[variant],
        "view": "lines" if variant == "lines" else "candidate_lines_star",
        "analysis_mode": VARIANTS[variant]["analysis"],
        "analysis_calls_per_cot_case": (
            "one per legal column" if VARIANTS[variant]["analysis"] == "lines_percol" else 1
        ),
        "arms": list(ARMS),
        "model": str(args.model.resolve()),
        "model_sha256": model_sha,
        "model_bytes": args.model.stat().st_size,
        "binary": str(args.binary.resolve()),
        "binary_sha256": binary_sha,
        "backend": str(args.backend.resolve()),
        "engine": {
            "mode": "none",
            "deadline_ms": 0,
            "bind_clock_deadline": False,
            "clock_primitive_exposed": False,
            "n_ctx": N_CTX,
            "max_steps": MAX_STEPS,
            "analysis_cap": ANALYSIS_CAP,
            "decision_cap": DECISION_CAP,
            "temperature": TEMPERATURE,
            "sampling": "greedy",
            "infrastructure_response_timeout_s": 900,
            "post_steps": 0,
        },
        "positions": len(positions),
        "dataset": json.loads((out_dir / "dataset-lock.json").read_text(encoding="utf-8"))["files"][args.split],
        "notes": [
            "No wall-clock deadline is passed to the model; deadline_ms=0.",
            "No clock primitive is present in either prompt.",
            "Both arms receive the same board view and legal action list.",
            "Both arms use the same final MOVE parser and priority rule.",
            "The CoT arm gets extra analysis calls; their text is shown to the common decision pass.",
            "The lines variant uses raw axis strings only, with [cN] marking the empty candidate cell.",
        ],
    }
    write_json(out_dir / f"config-{args.split}-{variant}.json", config)

    work = [(case, arm) for case in positions for arm in ARMS
            if (args.split, variant, arm, case["id"]) not in existing]
    random.Random(args.run_seed).shuffle(work)
    rows_written = 0
    with Engine(args.binary, args.model, args.backend, out_dir) as engine:
        with runs_path.open("a", encoding="utf-8") as stream:
            for case, arm in work:
                identifier = f"{args.split}-{variant}-{arm}-{case['id']}"
                analysis_result = None
                analysis_prompt_text = None
                analysis_text = ""
                analysis_checks = None
                analysis_stats = None
                view = lines_view(case) if variant == "lines" else None
                started = time.perf_counter()
                if arm == "cot":
                    if VARIANTS[variant]["analysis"] == "lines_percol":
                        analysis_result, analysis_text, analysis_checks, analysis_stats = run_lines_scan(
                            engine, case, identifier
                        )
                        analysis_prompt_text = [
                            {"column": check["column"], "prompt": check["prompt"]}
                            for check in analysis_checks
                        ]
                    else:
                        analysis_prompt_text = analysis_prompt(case, variant)
                        analysis_result = engine.run(
                            identifier + "-analysis", analysis_prompt_text, case["data_seed"]
                        )
                        analysis_text = analysis_result["generated_text"]
                # Identical final-pass system prompt, board view, priority rule,
                # response prefix, and parser for both arms. The inserted
                # analysis text is the only final-pass difference.
                decision_prompt_text = final_prompt(
                    case, analysis_text if arm == "cot" else None,
                    VARIANTS[variant]["prefix"], view=view,
                )
                decision_result = engine.run(identifier + "-decision", decision_prompt_text, case["data_seed"])
                elapsed_s = time.perf_counter() - started
                row = grade_case(
                    case, case["id"], args.split, variant, arm,
                    analysis_result, decision_result, VARIANTS[variant]["prefix"],
                    decision_prompt_text, analysis_prompt_text, elapsed_s,
                )
                row["analysis_calls"] = 0 if analysis_result is None else (
                    analysis_stats["calls"] if analysis_stats else 1
                )
                if analysis_stats is not None:
                    row["analysis_checks"] = analysis_checks
                    row["analysis_sampled_tokens"] = analysis_stats["sampled"]
                    row["analysis_prompt_tokens"] = analysis_stats["prompt"]
                    row["analysis_cap_hit"] = analysis_stats["cap_hit"]
                    row["analysis_elapsed_ms"] = analysis_stats["ms"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows_written += 1
                if rows_written % 1 == 0:
                    print(
                        f"progress {args.split}/{variant} {rows_written}/{len(work)} "
                        f"{case['id']} {arm} status={row['status']} "
                        f"col={row['parsed_column']} target={row['target']} "
                        f"tok={row['analysis_sampled_tokens']}+{row['decision_sampled_tokens']} "
                        f"cap={row['analysis_cap_hit']}/{row['decision_cap_hit']}",
                        flush=True,
                    )
    print(f"done {args.split}/{variant}: wrote {rows_written} new rows to {runs_path}", flush=True)


# ---------------------------------------------------------------------------
# Paired scoring
# ---------------------------------------------------------------------------
def load_runs(out_dir: Path) -> list[dict]:
    path = out_dir / "runs.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact(cot_only: int, direct_only: int) -> float:
    n = cot_only + direct_only
    if n == 0:
        return 1.0
    probabilities = [math.comb(n, k) / (2 ** n) for k in range(n + 1)]
    observed = probabilities[min(cot_only, direct_only)]
    return min(1.0, sum(p for p in probabilities if p <= observed + 1e-15))


def wilson(correct: int, total: int, z: float = 1.959963984540054):
    if total == 0:
        return [0.0, 0.0]
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def bootstrap_difference(cot: list[bool], direct: list[bool], seed: int = 20261129):
    n = len(cot)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    diffs = []
    for _ in range(10000):
        indices = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(cot[i] - direct[i] for i in indices) / n)
    diffs.sort()
    return [diffs[249], diffs[9749]]


def percentile(values, fraction: float):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def score_group(rows: list[dict], cases: dict[str, dict]):
    """Score one (split, variant) group from raw rows."""
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["case_id"]][row["arm"]] = row
    complete = {key: value for key, value in pairs.items()
                if "direct" in value and "cot" in value}
    direct = [row["direct"] for row in complete.values()]
    cot = [row["cot"] for row in complete.values()]
    arms_out = {}
    for name, arm_rows in (("direct", direct), ("cot", cot)):
        total = len(arm_rows)
        correct = sum(row["correct"] for row in arm_rows)
        analysis_tokens = [row["analysis_sampled_tokens"] for row in arm_rows]
        decision_tokens = [row["decision_sampled_tokens"] for row in arm_rows]
        total_tokens = [row["analysis_sampled_tokens"] + row["decision_sampled_tokens"] for row in arm_rows]
        by_kind = {}
        for kind in ("win", "block"):
            group = [row for row in arm_rows if row["kind"] == kind]
            by_kind[kind] = {
                "total": len(group),
                "correct": sum(row["correct"] for row in group),
                "accuracy": sum(row["correct"] for row in group) / len(group) if group else 0.0,
            }
        by_target = {}
        for column in range(1, COLS + 1):
            group = [row for row in arm_rows if row["target"] == column]
            by_target[str(column)] = {
                "total": len(group),
                "correct": sum(row["correct"] for row in group),
            }
        arms_out[name] = {
            "trials": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "wilson_95": wilson(correct, total),
            "status": dict(Counter(row["status"] for row in arm_rows)),
            "legal_outputs": sum(row["legal"] for row in arm_rows),
            "tactic_effect": sum(row["tactic_effect"] for row in arm_rows),
            "win_block": by_kind,
            "target_columns": by_target,
            "analysis_cap_hits": sum(row["analysis_cap_hit"] for row in arm_rows),
            "decision_cap_hits": sum(row["decision_cap_hit"] for row in arm_rows),
            "tokens": {
                "analysis_median": statistics.median(analysis_tokens) if analysis_tokens else 0,
                "analysis_p90": percentile(analysis_tokens, 0.9),
                "decision_median": statistics.median(decision_tokens) if decision_tokens else 0,
                "decision_p90": percentile(decision_tokens, 0.9),
                "total_median": statistics.median(total_tokens) if total_tokens else 0,
                "total_p90": percentile(total_tokens, 0.9),
            },
            "prompt_tokens": {
                "analysis_median": statistics.median([row["analysis_prompt_tokens"] for row in arm_rows])
                if arm_rows else 0,
                "decision_median": statistics.median([row["decision_prompt_tokens"] for row in arm_rows])
                if arm_rows else 0,
            },
            "chars": {
                "analysis_median": statistics.median([row["analysis_chars"] for row in arm_rows]) if arm_rows else 0,
                "final_median": statistics.median([row["final_chars"] for row in arm_rows]) if arm_rows else 0,
            },
            "elapsed_s_median": statistics.median([row["elapsed_s"] for row in arm_rows]) if arm_rows else 0,
        }
    both_correct = sum(a["correct"] and b["correct"] for a, b in zip(direct, cot))
    both_wrong = sum((not a["correct"]) and (not b["correct"]) for a, b in zip(direct, cot))
    cot_only = sum((not a["correct"]) and b["correct"] for a, b in zip(direct, cot))
    direct_only = sum(a["correct"] and (not b["correct"]) for a, b in zip(direct, cot))
    paired = {
        "n": len(complete),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "cot_only_correct": cot_only,
        "direct_only_correct": direct_only,
        "mcnemar_exact_two_sided_p": mcnemar_exact(cot_only, direct_only),
        "risk_difference_cot_minus_direct": (arms_out["cot"]["accuracy"] - arms_out["direct"]["accuracy"])
        if complete else 0.0,
        "risk_difference_bootstrap_95": bootstrap_difference(
            [row["correct"] for row in cot], [row["correct"] for row in direct]
        ),
        "independent_families": len({row["cot"]["family"] for row in complete.values()}),
        "repeated_positions": len(complete) - len({row["cot"]["case_id"] for row in complete.values()}),
    }
    return {"arms": arms_out, "paired": paired, "cases": len(complete)}


def recompute_check(rows: list[dict], positions: dict[str, dict]):
    mismatches = []
    for row in rows:
        case = positions.get(row["case_id"])
        if case is None:
            mismatches.append({"case_id": row["case_id"], "error": "position missing"})
            continue
        expected = tactical_target(case["board"], case["player"])
        if expected != (row["kind"], row["target"]):
            mismatches.append({"case_id": row["case_id"], "error": "target mismatch"})
        column = row["parsed_column"]
        if column is None:
            status = "missing"
        elif column not in case["legal_columns"]:
            status = "illegal"
        elif column == case["target"]:
            status = "correct"
        else:
            status = "wrong_legal"
        if status != row["status"]:
            mismatches.append({"case_id": row["case_id"], "error": "status mismatch"})
        if (column == case["target"]) != row["correct"]:
            mismatches.append({"case_id": row["case_id"], "error": "correct mismatch"})
    return {"rows_checked": len(rows), "mismatches": mismatches[:20], "mismatch_count": len(mismatches)}


def build_summary(out_dir: Path) -> dict:
    lock = json.loads((out_dir / "dataset-lock.json").read_text(encoding="utf-8"))
    runs = load_runs(out_dir)
    positions = {}
    for split in ("dev", "heldout"):
        path = out_dir / f"positions-{split}.json"
        if path.exists():
            for case in json.loads(path.read_text(encoding="utf-8")):
                positions[case["id"]] = case
    groups = defaultdict(list)
    for row in runs:
        groups[row["split"], row["variant"]].append(row)
    results = {}
    for (split, variant), group in sorted(groups.items()):
        results.setdefault(split, {})[variant] = score_group(group, positions)
    summary = {
        "schema": "rtp-phase-g-four-in-a-row-untimed-summary-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_lock": lock,
        "runs_path": str((out_dir / "runs.jsonl").resolve()),
        "runs_sha256": file_sha256(out_dir / "runs.jsonl") if (out_dir / "runs.jsonl").exists() else None,
        "runs": len(runs),
        "results": results,
        "recompute": recompute_check(runs, positions),
        "scoring": {
            "correct": "parsed final column equals the unique ground-truth target",
            "missing": "no final non-empty MOVE line",
            "illegal": "parsed column is not in the legal action list",
            "wrong_legal": "parsed column is legal but not the unique target",
            "all_attempts_included": True,
        },
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict):
    for split, variants in summary["results"].items():
        for variant, result in variants.items():
            paired = result["paired"]
            direct = result["arms"]["direct"]
            cot = result["arms"]["cot"]
            print(
                f"{split}/{variant}: n={paired['n']} "
                f"direct={direct['correct']}/{direct['trials']} cot={cot['correct']}/{cot['trials']} "
                f"cot_only={paired['cot_only_correct']} direct_only={paired['direct_only_correct']} "
                f"p={paired['mcnemar_exact_two_sided_p']:.4g}",
                flush=True,
            )
            print(
                f"  status direct={direct['status']} cot={cot['status']}; "
                f"win/block direct={direct['win_block']} cot={cot['win_block']}",
                flush=True,
            )


def cmd_summarize(args):
    summary = build_summary(args.out)
    print_summary(summary)
    print(f"wrote {args.out / 'summary.json'}", flush=True)


def cmd_lock_policy(args):
    out_dir = args.out
    if any(row["split"] == "heldout" for row in load_runs(out_dir)):
        raise SystemExit("held-out runs already exist; policy cannot be locked now")
    summary = build_summary(out_dir)
    if args.variant not in summary["results"].get("dev", {}):
        raise SystemExit("no matching development results")
    result = summary["results"]["dev"][args.variant]
    if result["paired"]["n"] != result["arms"]["direct"]["trials"] or result["paired"]["n"] == 0:
        raise SystemExit("development results are incomplete")
    lock = {
        "schema": "rtp-phase-g-four-in-a-row-untimed-policy-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "variant": args.variant,
        "variant_settings": VARIANTS[args.variant],
        "dev_summary": result,
        "dev_dataset_sha256": file_sha256(out_dir / "positions-dev.json"),
        "heldout_dataset_sha256": file_sha256(out_dir / "positions-heldout.json"),
        "dataset_sha256": file_sha256(out_dir / "positions-heldout.json"),
        "dev_runs_sha256": file_sha256(out_dir / "runs.jsonl"),
        "selection_note": args.note,
    }
    write_json(out_dir / "policy-lock.json", lock)
    print(json.dumps({
        "variant": args.variant,
        "dev_direct": [result["arms"]["direct"]["correct"], result["arms"]["direct"]["trials"]],
        "dev_cot": [result["arms"]["cot"]["correct"], result["arms"]["cot"]["trials"]],
        "paired": result["paired"],
    }, indent=2), flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--dev-seed", type=int, default=910000)
    gen.add_argument("--heldout-seed", type=int, default=920000)
    gen.add_argument("--dev-games", type=int, default=500)
    gen.add_argument("--heldout-games", type=int, default=500)
    gen.add_argument("--dev-per-kind", type=int, default=14)
    gen.add_argument("--heldout-per-kind", type=int, default=28)
    gen.add_argument("--selection-seed", type=int, default=20261129)
    gen.add_argument("--prior-cases", type=Path, default=PRIOR_CASES)
    gen.set_defaults(func=cmd_generate)

    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--split", choices=("dev", "heldout"), required=True)
    run.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    run.add_argument("--limit-per-kind", type=int, default=0)
    run.add_argument("--run-seed", type=int, default=99173)
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    run.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    run.set_defaults(func=cmd_run)

    summ = sub.add_parser("summarize")
    summ.add_argument("--out", type=Path, required=True)
    summ.set_defaults(func=cmd_summarize)

    lock = sub.add_parser("lock-policy")
    lock.add_argument("--out", type=Path, required=True)
    lock.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    lock.add_argument("--note", default="Development-selected variant; frozen before held-out.")
    lock.set_defaults(func=cmd_lock_policy)

    args = parser.parse_args()
    if getattr(args, "limit_per_kind", 0) < 0:
        parser.error("limit-per-kind must be nonnegative")
    for name in ("model", "binary"):
        path = getattr(args, name, None)
        if path is not None and not path.is_file():
            parser.error(f"file not found: {path}")
    args.func(args)


if __name__ == "__main__":
    main()
