"""Raw 4-cell windows through each legal landing square (Connect Four).

Two render modes share one window enumeration:

* ``axes`` (default, historical) carries the 1-based ``r<row>c<column>``
  coordinate of each window's first cell plus ``H``/``V``/``D\\``/``D/`` axis
  labels.
* ``axis-free`` (opt-in) emits only the legal column number and the compact
  four-glyph window strings.  It has no global row, no axis/direction label,
  no repeated board, and no target field.  The position of ``*`` inside a
  four-character string is local to that window, never a global column.

Window contents come straight from `case["board"]`: real ``X``/``O`` discs and
``.`` empties, with ``*`` substituted only at the landing cell.  The purpose is
to expose every contiguous four-cell slice that a real drop could complete,
without scores, moves, solver output, or any target/label field.

Everything about board geometry is delegated to the existing evaluator:
`candidate_lines` returns the true cell coordinates of the four axes through a
column, and `landing_row` returns the 0-based landing row.  No window is ever
dropped: for an axis of length n with the landing at index i, every
``start`` in ``[i-3, i]`` that keeps ``start+4 <= n`` is rendered once.

Public surface is `render_prompt(case, render_mode="axes")` plus
`decide(case, render_mode)` and `decide_from_windows(...)`, which expose the
same decision interface for both modes.  Run this file to execute the
deterministic tests (CPU only, no model, no network).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

try:  # `python -m scripts.phase_g_qwen35_windows`
    from scripts.phase_g_four_in_a_row_untimed_eval import (
        candidate_lines,
        has_line,
        immediate_win_columns,
        landing_row,
        drop_copy,
    )
except ModuleNotFoundError:  # `python scripts/phase_g_qwen35_windows.py`
    from phase_g_four_in_a_row_untimed_eval import (  # type: ignore[no-redef]
        candidate_lines,
        has_line,
        immediate_win_columns,
        landing_row,
        drop_copy,
    )

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = (
    ROOT
    / "artifacts/research/phase-g/four-in-a-row/untimed-fair-v5/positions-dev.json"
)
PILOT_DEV_PATH = (
    ROOT
    / "artifacts/research/phase-g/free-cot-deadline-gate/dataset/positions-dev.json"
)
WINDOW = 4
RENDER_MODES = ("axes", "axis-free")
DEFAULT_RENDER_MODE = "axes"

# Frozen SHA-256 of the historical `axes` prompts for the 28 v5 dev boards,
# captured before the opt-in renderer was added.  Any default-mode drift fails.
AXES_FIXTURE_SHA256 = (
    "5675bd144881a8e52c767fc19e2b19ae7b7e7fb030fcf675d608bcf4deacb2f9"
)

# Tiny, non-evaluated teaching example for the axis-free prompt.
AXIS_FREE_EXAMPLE = "X*XX"


def _slices(cells: Sequence[Tuple[int, int]], landing: Tuple[int, int]):
    """Every contiguous 4-cell slice of `cells` that contains `landing`."""
    index = cells.index(landing)
    first = max(0, index - (WINDOW - 1))
    last = min(index, len(cells) - WINDOW)
    return [list(cells[start : start + WINDOW]) for start in range(first, last + 1)]


def _line_values(board, window, landing) -> List[str]:
    return ["*" if (row, col) == landing else board[row][col] for row, col in window]


def _window_records(case: dict) -> List[dict]:
    """One record per retained window: column, axis label, cells, glyphs."""
    board = case["board"]
    records: List[dict] = []
    for column in case["legal_columns"]:
        row = landing_row(board, column - 1)
        if row is None:
            raise ValueError(f"legal column {column} is full")
        landing = (row, column - 1)
        for label, cells in candidate_lines(board, column).items():
            for window in _slices(cells, landing):
                records.append({
                    "column": column,
                    "label": label,
                    "cells": window,
                    "landing": landing,
                    "values": _line_values(board, window, landing),
                })
    return records


def _axis_free_header(case: dict) -> List[str]:
    player = case["player"]
    opponent = "O" if player == "X" else "X"
    return [
        f"You play {player}. Your discs are {player}; the opponent's are {opponent}.",
        "Each line starts with one legal column number, then that column's raw "
        "4-character windows. X and O are discs and . is empty; * is the empty "
        "landing cell, not a disc. The position of * inside a 4-character "
        "window is local to that window and is never a global column. All "
        "windows are listed; none are summarised. Example: "
        f"{AXIS_FREE_EXAMPLE} wins for X.",
    ]


def _render_axes_prompt(case: dict, records: Sequence[dict]) -> str:
    """Historical rendering: axis labels plus r<row>c<column> anchors."""
    board = case["board"]
    player = case["player"]
    opponent = "O" if player == "X" else "X"
    lines = [
        f"You play {player}. Your discs are {player}; the opponent's are {opponent}.",
        "Raw 4-cell windows through each legal landing cell; * is the empty "
        "landing cell, not a disc. H is horizontal, V is vertical, D\\ is "
        "down-right, D/ is down-left. Each window line starts with its first "
        "(top/left) cell as r<row>c<column>, then lists the four cells in "
        "left-to-right or top-to-bottom order.",
    ]
    current_column = None
    for record in records:
        column = record["column"]
        if column != current_column:
            current_column = column
            row = landing_row(board, column - 1)
            lines.append(f"c{column} (lands r{row + 1}):")
        first_row, first_col = record["cells"][0]
        values = " ".join(record["values"])
        lines.append(
            f"  {record['label']:<2} r{first_row + 1}c{first_col + 1} {values}"
        )
    return "\n".join(lines)


def _render_axis_free_prompt(case: dict, records: Sequence[dict]) -> str:
    """Opt-in rendering: legal column number plus compact window glyphs only."""
    grouped: Dict[int, List[str]] = {column: [] for column in case["legal_columns"]}
    for record in records:
        grouped[record["column"]].append("".join(record["values"]))
    lines = _axis_free_header(case)
    for column in case["legal_columns"]:
        lines.append(f"{column}: " + " ".join(grouped[column]))
    return "\n".join(lines)


def render_prompt(case: dict, render_mode: str = DEFAULT_RENDER_MODE) -> str:
    """Render one case in ``axes`` (default) or ``axis-free`` mode.

    Only ``board``, ``player`` and ``legal_columns`` are read.  Target, kind,
    ply and every other metadata field are ignored by construction.
    """
    if render_mode not in RENDER_MODES:
        raise ValueError(f"unknown render mode: {render_mode}")
    records = _window_records(case)
    if render_mode == "axis-free":
        return _render_axis_free_prompt(case, records)
    return _render_axes_prompt(case, records)


# ---------------------------------------------------------------------------
# One decision interface for both render modes
# ---------------------------------------------------------------------------
def _parse_rendered_windows(prompt: str, render_mode: str) -> Dict[int, List[str]]:
    """Recover ``column -> compact window strings`` from a rendered prompt."""
    if render_mode not in RENDER_MODES:
        raise ValueError(f"unknown render mode: {render_mode}")
    groups: Dict[int, List[str]] = {}
    current = None
    if render_mode == "axis-free":
        pattern = re.compile(r"^(\d+): (.*)$")
        for line in prompt.splitlines():
            match = pattern.match(line)
            if match:
                current = int(match.group(1))
                groups[current] = match.group(2).split()
        return groups
    anchor_re = re.compile(r"^  \S+\s+r\d+c\d+\s+(.*)$")
    header_re = re.compile(r"^c(\d+) \(lands r\d+\):$")
    for line in prompt.splitlines():
        header = header_re.match(line)
        if header:
            current = int(header.group(1))
            groups[current] = []
            continue
        anchor = anchor_re.match(line)
        if anchor and current is not None:
            groups[current].append("".join(anchor.group(1).split()))
    return groups


def decide_from_windows(windows_by_column: Dict[int, List[str]], player: str,
                        legal_columns: Sequence[int]) -> dict:
    """Immediate-win-then-block decision from compact window strings.

    A window is a winning window for ``mark`` when its three non-``*`` glyphs
    are all ``mark``.  The ``*`` position is interpreted only inside its own
    four-character string; no global coordinate is reconstructed.
    """
    opponent = "O" if player == "X" else "X"
    order = list(legal_columns)

    def wins(mark: str) -> List[int]:
        return [
            column for column in order
            if any(
                len(window) == WINDOW
                and window.count("*") == 1
                and window.count(mark) == WINDOW - 1
                for window in windows_by_column.get(column, [])
            )
        ]

    win_columns = wins(player)
    block_columns = wins(opponent)
    if win_columns:
        action, choice = "win", win_columns[0]
    elif block_columns:
        action, choice = "block", block_columns[0]
    else:
        action, choice = "open", (order[0] if order else None)
    return {
        "player": player,
        "action": action,
        "choice": choice,
        "win_columns": win_columns,
        "block_columns": block_columns,
    }


def decide(case: dict, render_mode: str = DEFAULT_RENDER_MODE) -> dict:
    """Parse the rendered prompt, then apply the shared decision interface."""
    prompt = render_prompt(case, render_mode)
    grouped = _parse_rendered_windows(prompt, render_mode)
    return decide_from_windows(grouped, case["player"], case["legal_columns"])



# ---------------------------------------------------------------------------
# Deterministic tests
# ---------------------------------------------------------------------------
def _load_cases() -> List[dict]:
    cases = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 28, f"expected 28 dev boards, found {len(cases)}"
    assert len({tuple(case["board"]) for case in cases}) == 28
    return cases


def _load_pilot_cases() -> List[dict]:
    """The pilot's own frozen 28-board dev file (same schema, other ids)."""
    cases = json.loads(PILOT_DEV_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 28, f"expected 28 pilot boards, found {len(cases)}"
    assert len({tuple(case["board"]) for case in cases}) == 28
    return cases


def _all_real_cases() -> List[dict]:
    return _load_cases() + _load_pilot_cases()


def _rendered_windows(case: dict):
    """(column, label, window) for every rendered slice, mirroring render."""
    board = case["board"]
    out = []
    for column in case["legal_columns"]:
        row = landing_row(board, column - 1)
        landing = (row, column - 1)
        for label, cells in candidate_lines(board, column).items():
            for window in _slices(cells, landing):
                out.append((column, label, window, landing))
    return out


def _expected_slice_count(case: dict) -> int:
    """Independent recount: sum of eligible starts per axis."""
    total = 0
    for column in case["legal_columns"]:
        landing = (landing_row(case["board"], column - 1), column - 1)
        for cells in candidate_lines(case["board"], column).values():
            index = cells.index(landing)
            total += sum(
                1
                for start in range(len(cells) - WINDOW + 1)
                if start <= index < start + WINDOW
            )
    return total


def test_real_dataset_windows_are_raw_board_facts() -> None:
    cases = _load_cases()
    seen_winning = seen_quiet = 0
    for case in cases:
        board = case["board"]
        prompt = render_prompt(case)
        # One landing header per legal column, in the case's own order.
        assert prompt.count("(lands r") == len(case["legal_columns"])
        # Every rendered slice appears exactly once, none dropped.
        windows = _rendered_windows(case)
        assert len(windows) == _expected_slice_count(case)
        assert len({(c, lab, tuple(map(tuple, w))) for c, lab, w, _ in windows}) == len(windows)
        # Every line carries the true first-cell anchor of its window.
        anchor_lines = [
            line for line in prompt.splitlines()
            if line.startswith("  ") and " r" in line
        ]
        assert len(anchor_lines) == len(windows), case["id"]
        for line, (column, label, window, landing) in zip(anchor_lines, windows):
            parts = line.split()
            assert parts[0] == label
            assert parts[1] == f"r{window[0][0] + 1}c{window[0][1] + 1}"
            assert parts[2:] == _line_values(board, window, landing), case["id"]
        # Colours are real board characters; '*' only at the landing cell.
        for _column, _label, window, landing in windows:
            values = _line_values(board, window, landing)
            assert values.count("*") == 1
            for (row, col), value in zip(window, values):
                if (row, col) == landing:
                    assert value == "*" and board[row][col] == "."
                else:
                    assert value == board[row][col] and value in "XO."
        # Player mention matches the case, not a default.
        assert f"You play {case['player']}." in prompt
        if "X" in "".join(board) and "O" in "".join(board):
            assert f"opponent's are {'O' if case['player'] == 'X' else 'X'}" in prompt
        if immediate_win_columns(board, case["player"]):
            seen_winning += 1
        else:
            seen_quiet += 1
    assert seen_winning > 0 and seen_quiet > 0, (seen_winning, seen_quiet)


def test_oracle_equivalence_on_all_28_boards() -> None:
    """Winning raw slices must equal the evaluator's has_line oracle."""
    cases = _load_cases()
    win_columns_total = 0
    for case in cases:
        board, player = case["board"], case["player"]
        rendered = _rendered_windows(case)
        by_column: Dict[int, bool] = {column: False for column in case["legal_columns"]}
        for column, _label, window, landing in rendered:
            others = [cell for cell in window if cell != landing]
            if all(board[row][col] == player for row, col in others):
                by_column[column] = True
        for column in case["legal_columns"]:
            oracle_win = has_line(drop_copy(board, column, player), player)
            assert by_column[column] == oracle_win, (case["id"], column)
        assert sorted(c for c, win in by_column.items() if win) == sorted(
            immediate_win_columns(board, player)
        ), case["id"]
        win_columns_total += sum(by_column.values())
    assert win_columns_total > 0


def test_axis_free_render_is_axis_free() -> None:
    """Opt-in mode: column numbers and compact four-glyph windows only."""
    cases = _all_real_cases()
    for case in cases:
        prompt = render_prompt(case, "axis-free")
        # No global anchors, no axis/direction labels, no repeated board.
        assert not re.search(r"r\d+c\d+", prompt), case["id"]
        assert "lands r" not in prompt
        assert " H " not in prompt and " V " not in prompt
        assert "D\\" not in prompt and "D/" not in prompt
        assert "Board" not in prompt and "board" not in prompt.splitlines()[0]
        # The local-star statement and the tiny non-eval example are explicit.
        assert "never a global column" in prompt
        assert AXIS_FREE_EXAMPLE in prompt
        # One line per legal column, in the case's own order.
        data_lines = [
            line for line in prompt.splitlines()
            if re.match(r"^\d+: ", line)
        ]
        assert [int(line.split(":")[0]) for line in data_lines] == case["legal_columns"]
        expected = _expected_slice_count(case)
        parsed = _parse_rendered_windows(prompt, "axis-free")
        windows = [window for column in case["legal_columns"]
                   for window in parsed[column]]
        assert len(windows) == expected, case["id"]
        # Every window is exactly four real glyphs with exactly one landing *.
        for window in windows:
            assert len(window) == WINDOW
            assert set(window) <= set("XO.*")
            assert window.count("*") == 1
        # No target or label value leaks into the prompt.
        if case.get("target") is not None:
            assert f"target {case['target']}" not in prompt
        assert case["id"] not in prompt
        assert case["family"] not in prompt


def test_render_independence_on_all_28_boards() -> None:
    """Both modes expose the same ordered window strings per column."""
    cases = _all_real_cases()
    for case in cases:
        axes = _parse_rendered_windows(render_prompt(case, "axes"), "axes")
        free = _parse_rendered_windows(render_prompt(case, "axis-free"), "axis-free")
        assert list(axes) == case["legal_columns"] == list(free), case["id"]
        assert axes == free, case["id"]
        # No window is dropped or duplicated relative to the independent count.
        assert sum(len(v) for v in free.values()) == _expected_slice_count(case)


def test_axis_free_oracle_equivalence_on_all_28_boards() -> None:
    """Axis-free windows reproduce the evaluator's win/block oracle exactly."""
    cases = _all_real_cases()
    win_total = block_total = 0
    for case in cases:
        board, player = case["board"], case["player"]
        opponent = "O" if player == "X" else "X"
        grouped = _parse_rendered_windows(
            render_prompt(case, "axis-free"), "axis-free"
        )
        result = decide_from_windows(grouped, player, case["legal_columns"])
        assert result["win_columns"] == immediate_win_columns(board, player), case["id"]
        assert result["block_columns"] == immediate_win_columns(board, opponent), case["id"]
        if result["win_columns"]:
            assert result["action"] == "win"
        elif result["block_columns"]:
            assert result["action"] == "block"
        else:
            assert result["action"] == "open"
        win_total += len(result["win_columns"])
        block_total += len(result["block_columns"])
    assert win_total > 0 and block_total > 0, (win_total, block_total)


def test_decision_interface_identical_across_modes() -> None:
    """Same parser, keys, and decision for every real board in both modes."""
    cases = _all_real_cases()
    for case in cases:
        axes = decide(case, "axes")
        free = decide(case, "axis-free")
        assert axes == free, case["id"]
        assert set(axes) == {
            "player", "action", "choice", "win_columns", "block_columns"
        }
        if case.get("target") is not None:
            # Frozen dev boards are win/block positions with a unique target.
            assert axes["action"] == case["kind"], case["id"]
            assert axes["choice"] == case["target"], case["id"]


def test_axis_free_synthetic_example_is_non_eval() -> None:
    """A tiny hand-built board where X*XX wins for X; no model is involved."""
    case = {
        "id": "synthetic-axis-free",
        "board": [
            ".......",
            ".......",
            ".......",
            ".......",
            ".......",
            "X.XX...",
        ],
        "player": "X",
        "legal_columns": [1, 2, 3, 4, 5, 6, 7],
        "target": 2,
        "kind": "win",
        "data_seed": 1,
        "board_key": "synthetic",
        "family": "synthetic",
    }
    prompt = render_prompt(case, "axis-free")
    assert "Example: X*XX wins for X." in prompt
    line = next(line for line in prompt.splitlines() if line.startswith("2: "))
    assert "X*XX" in line.split()
    result = decide(case, "axis-free")
    assert result["action"] == "win"
    assert result["choice"] == 2
    assert result["win_columns"] == [2]
    assert decide(case, "axes") == result


def test_target_metadata_independence() -> None:
    cases = _load_cases()
    for case in cases:
        for mode in RENDER_MODES:
            base = render_prompt(case, mode)
            flipped = dict(case)
            flipped["target"] = 0 if case.get("target") else 1
            flipped["kind"] = "win" if case.get("kind") != "win" else "block"
            flipped["label"] = "swapped"
            flipped["score"] = -123.5
            assert render_prompt(flipped, mode) == base, (case["id"], mode)
            assert render_prompt(case, mode) == base  # deterministic


def test_historical_axes_prompt_is_frozen() -> None:
    """The default mode keeps the pre-change byte stream for the 28 v5 boards."""
    blob = "\n\0\n".join(render_prompt(case) for case in _load_cases())
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == AXES_FIXTURE_SHA256


def _self_test() -> None:
    test_real_dataset_windows_are_raw_board_facts()
    test_historical_axes_prompt_is_frozen()
    test_axis_free_render_is_axis_free()
    test_render_independence_on_all_28_boards()
    test_oracle_equivalence_on_all_28_boards()
    test_axis_free_oracle_equivalence_on_all_28_boards()
    test_decision_interface_identical_across_modes()
    test_axis_free_synthetic_example_is_non_eval()
    test_target_metadata_independence()



if __name__ == "__main__":
    _self_test()
    print("phase_g_qwen35_windows: 28+28 real dev boards, both render modes passed")
