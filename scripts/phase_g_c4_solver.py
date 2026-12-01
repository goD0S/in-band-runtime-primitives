"""Fast bitboard Alpha-Beta Minimax solver for 6x7 Connect Four.

Provides exact terminal/forced-mate detection up to configurable depth (default 8 ply)
plus heuristic evaluation for non-terminal leaf nodes, returning per-column values
and regret relative to the optimal legal move.

Bitboard layout (standard Pascal Pons 7x7 column-major encoding):
  Column c (0..6) occupies bits [7*c .. 7*c + 5], bottom row = bit 7*c, top row = 7*c + 5.
  Bit 7*c + 6 is an always-zero sentinel bit preventing wrap-around across columns.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

ROWS = 6
COLS = 7
COL_ORDER = (3, 2, 4, 1, 5, 0, 6)  # center-first for maximum alpha-beta pruning
MATE_SCORE = 100_000
WIN_THRESH = 50_000

# Precompute all 69 four-in-a-row bitmasks and column masks
_ALL_WINDOWS: List[int] = []
for _c in range(COLS):
    for _r in range(ROWS):
        for _dc, _dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
            _ec = _c + 3 * _dc
            _er = _r + 3 * _dr
            if 0 <= _ec < COLS and 0 <= _er < ROWS:
                _m = 0
                for _k in range(4):
                    _m |= 1 << (7 * (_c + _k * _dc) + (_r + _k * _dr))
                _ALL_WINDOWS.append(_m)

_BOTTOM_MASK = sum(1 << (7 * c) for c in range(COLS))
_COL_TOP_MASK = [1 << (7 * c + 5) for c in range(COLS)]
_COL_BOTTOM_MASK = [1 << (7 * c) for c in range(COLS)]
_CENTER_COL_MASK = sum(1 << (7 * 3 + r) for r in range(ROWS))
_NEAR_CENTER_MASK = sum(1 << (7 * c + r) for c in (2, 4) for r in range(ROWS))


def has_won_bitboard(bb: int) -> bool:
    """O(1) bitwise 4-in-a-row check across all 4 directions."""
    # Horizontal (stride 7)
    m = bb & (bb >> 7)
    if m & (m >> 14):
        return True
    # Diagonal \ (stride 6)
    m = bb & (bb >> 6)
    if m & (m >> 12):
        return True
    # Diagonal / (stride 8)
    m = bb & (bb >> 8)
    if m & (m >> 16):
        return True
    # Vertical (stride 1)
    m = bb & (bb >> 1)
    if m & (m >> 2):
        return True
    return False


def board_to_bitboards(board: List[str], player: str) -> Tuple[int, int, int]:
    """Convert 6x7 top-first string board to (player_bb, mask_bb, num_stones)."""
    pos = 0
    mask = 0
    stones = 0
    for r_top in range(ROWS):
        r_bot = ROWS - 1 - r_top
        row = board[r_top]
        for c in range(COLS):
            ch = row[c]
            if ch != ".":
                bit = 1 << (7 * c + r_bot)
                mask |= bit
                stones += 1
                if ch == player:
                    pos |= bit
    return pos, mask, stones


def can_play(mask: int, col0: int) -> bool:
    return (mask & _COL_TOP_MASK[col0]) == 0


def play_bit(mask: int, col0: int) -> int:
    """Return the single bit where a disc lands in 0-based column col0."""
    return (mask + _COL_BOTTOM_MASK[col0]) & (~mask)


def heuristic_eval(pos: int, mask: int) -> int:
    """Fast static evaluation from current player's perspective (bounded << WIN_THRESH)."""
    opp = mask ^ pos
    score = 0
    score += 4 * (pos & _CENTER_COL_MASK).bit_count()
    score -= 4 * (opp & _CENTER_COL_MASK).bit_count()
    score += 2 * (pos & _NEAR_CENTER_MASK).bit_count()
    score -= 2 * (opp & _NEAR_CENTER_MASK).bit_count()
    for w in _ALL_WINDOWS:
        p_in = pos & w
        o_in = opp & w
        if p_in and o_in:
            continue
        if p_in:
            cnt = p_in.bit_count()
            if cnt == 3:
                score += 45
            elif cnt == 2:
                score += 9
        elif o_in:
            cnt = o_in.bit_count()
            if cnt == 3:
                score -= 55
            elif cnt == 2:
                score -= 9
    return score


class ConnectFourSolver:
    """Alpha-beta Negamax solver with transposition table."""

    def __init__(self, depth: int = 8):
        self.depth = depth
        self.tt: Dict[Tuple[int, int, int], Tuple[int, int]] = {}  # (key, depth) -> (flag, val)
        self.nodes = 0

    def _negamax(self, pos: int, mask: int, depth: int, alpha: int, beta: int, stones: int) -> int:
        self.nodes += 1
        if stones == ROWS * COLS:
            return 0

        # Check if current player has an immediate winning move (1-ply win)
        for c in COL_ORDER:
            if can_play(mask, c):
                bit = play_bit(mask, c)
                if has_won_bitboard(pos | bit):
                    return MATE_SCORE - stones

        if depth == 0:
            return heuristic_eval(pos, mask)

        key = pos + mask  # unique canonical key for (pos, mask)
        tt_entry = self.tt.get((key, depth))
        if tt_entry is not None:
            flag, val = tt_entry
            if flag == 0:
                return val
            elif flag == 1 and val >= beta:
                return val
            elif flag == -1 and val <= alpha:
                return val

        orig_alpha = alpha
        best = -MATE_SCORE - 100
        opp = mask ^ pos
        for c in COL_ORDER:
            if not can_play(mask, c):
                continue
            bit = play_bit(mask, c)
            new_mask = mask | bit
            val = -self._negamax(opp, new_mask, depth - 1, -beta, -alpha, stones + 1)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break

        if best <= orig_alpha:
            flag = -1
        elif best >= beta:
            flag = 1
        else:
            flag = 0
        if len(self.tt) < 400_000:
            self.tt[(key, depth)] = (flag, best)
        return best

    def evaluate_columns(self, board: List[str], player: str, depth: int | None = None) -> Dict[int, dict]:
        """Score every legal 1-based column from player's perspective."""
        d = self.depth if depth is None else depth
        pos, mask, stones = board_to_bitboards(board, player)
        opp = mask ^ pos
        scores: Dict[int, dict] = {}
        for c0 in range(COLS):
            if not can_play(mask, c0):
                continue
            bit = play_bit(mask, c0)
            new_pos = pos | bit
            new_mask = mask | bit
            if has_won_bitboard(new_pos):
                val = MATE_SCORE - stones
                immediate_win = True
                allows_opp_win1 = False
            elif stones + 1 == ROWS * COLS:
                val = 0
                immediate_win = False
                allows_opp_win1 = False
            else:
                immediate_win = False
                allows_opp_win1 = False
                for oc in range(COLS):
                    if can_play(new_mask, oc):
                        obit = play_bit(new_mask, oc)
                        if has_won_bitboard(opp | obit):
                            allows_opp_win1 = True
                            break
                if allows_opp_win1:
                    val = -(MATE_SCORE - (stones + 1))
                else:
                    val = -self._negamax(opp, new_mask, d - 1, -MATE_SCORE - 100, MATE_SCORE + 100, stones + 1)
            scores[c0 + 1] = {
                "score": int(val),
                "immediate_win": immediate_win,
                "allows_opp_win1": allows_opp_win1,
                "outcome_band": (
                    "forced_win" if val >= WIN_THRESH else
                    "forced_loss" if val <= -WIN_THRESH else
                    "heuristic"
                ),
            }
        return scores

    def analyze_position(self, board: List[str], player: str, depth: int | None = None) -> dict:
        col_scores = self.evaluate_columns(board, player, depth=depth)
        best_val = max(v["score"] for v in col_scores.values())
        worst_val = min(v["score"] for v in col_scores.values())
        optimal_cols = sorted(c for c, v in col_scores.items() if v["score"] == best_val)
        sorted_vals = sorted((v["score"] for v in col_scores.values()), reverse=True)
        second_best = sorted_vals[1] if len(sorted_vals) > 1 else best_val
        # Normalized move quality in [0, 1] per column using clipped scale so forced wins/losses are clean
        # Map raw score -> bounded utility u in [-1, +1]: forced_win=+1, forced_loss=-1, heuristic=clip(val/300, -0.8, 0.8)
        def to_utility(raw: int) -> float:
            if raw >= WIN_THRESH:
                return 1.0
            if raw <= -WIN_THRESH:
                return -1.0
            return max(-0.8, min(0.8, raw / 300.0))

        best_u = to_utility(best_val)
        for c, info in col_scores.items():
            u = to_utility(info["score"])
            info["utility"] = round(u, 4)
            info["utility_regret"] = round(best_u - u, 4)
            info["raw_regret"] = int(best_val - info["score"])
            info["is_optimal"] = (c in optimal_cols)
        return {
            "depth": self.depth if depth is None else depth,
            "best_score": int(best_val),
            "second_best_score": int(second_best),
            "margin": int(best_val - second_best),
            "best_utility": round(best_u, 4),
            "worst_score": int(worst_val),
            "optimal_columns": optimal_cols,
            "columns": {str(c): col_scores[c] for c in sorted(col_scores)},
        }


if __name__ == "__main__":
    import time
    from phase_g_four_in_a_row_untimed_eval import tactical_target, immediate_win_columns, random_game

    solver = ConnectFourSolver(depth=7)
    t0 = time.perf_counter()
    checked = 0
    for s in range(970000, 970020):
        for st in random_game(s):
            ana = solver.analyze_position(st["board"], st["player"])
            tt = tactical_target(st["board"], st["player"])
            if tt is not None:
                kind, tgt = tt
                if kind == "win":
                    assert ana["optimal_columns"] == [tgt], (kind, tgt, ana)
                    assert ana["columns"][str(tgt)]["immediate_win"] is True
                elif kind == "block":
                    assert tgt in ana["optimal_columns"] or ana["columns"][str(tgt)]["allows_opp_win1"] is False
                    for c_str, info in ana["columns"].items():
                        if int(c_str) != tgt:
                            assert info["allows_opp_win1"] is True
            checked += 1
    dt = (time.perf_counter() - t0) * 1000
    print(f"Solver selftest OK! checked={checked} positions in {dt:.1f} ms ({dt/max(1,checked):.2f} ms/pos)")
