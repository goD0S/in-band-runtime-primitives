"""Exact Game of 24 (1..13) solver, difficulty grader, and expression verifier.

Uses exact rational arithmetic (fractions.Fraction) so division like 8 / (3 - 8/3) = 24
is verified with zero floating-point error.
"""
from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import itertools
import json
from pathlib import Path
import re
from typing import List, Optional, Tuple


TARGET = Fraction(24, 1)


def _solve_recursive(items: List[Tuple[Fraction, str]], need_all_first: bool = False) -> Optional[str]:
    if len(items) == 1:
        return items[0][1] if items[0][0] == TARGET else None
    n = len(items)
    seen_pairs = set()
    for i in range(n):
        for j in range(i + 1, n):
            a_val, a_expr = items[i]
            b_val, b_expr = items[j]
            key = (min(a_val, b_val), max(a_val, b_val))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            rest = [items[k] for k in range(n) if k != i and k != j]
            candidates = [
                (a_val + b_val, f"({a_expr} + {b_expr})"),
                (a_val * b_val, f"({a_expr} * {b_expr})"),
                (a_val - b_val, f"({a_expr} - {b_expr})"),
                (b_val - a_val, f"({b_expr} - {a_expr})"),
            ]
            if b_val != 0:
                candidates.append((a_val / b_val, f"({a_expr} / {b_expr})"))
            if a_val != 0:
                candidates.append((b_val / a_val, f"({b_expr} / {a_expr})"))
            for val, expr in candidates:
                res = _solve_recursive(rest + [(val, expr)])
                if res is not None:
                    return res
    return None


def analyze_puzzle(nums: Tuple[int, int, int, int]) -> dict:
    """Return exact solvability, solution count proxy, and whether integer-only solution exists."""
    sol_count = 0
    int_only_sol = None
    any_sol = None
    seen_canonical = set()

    def dfs(items: List[Tuple[Fraction, str]], used_non_int: bool):
        nonlocal sol_count, int_only_sol, any_sol
        if len(items) == 1:
            if items[0][0] == TARGET:
                sol_count += 1
                if any_sol is None:
                    any_sol = items[0][1]
                if not used_non_int and int_only_sol is None:
                    int_only_sol = items[0][1]
            return
        n = len(items)
        local_seen = set()
        for i in range(n):
            for j in range(i + 1, n):
                av, ae = items[i]
                bv, be = items[j]
                pk = (min(av, bv), max(av, bv))
                if pk in local_seen:
                    continue
                local_seen.add(pk)
                rest = [items[k] for k in range(n) if k != i and k != j]
                cands = [
                    (av + bv, f"({ae}+{be})"),
                    (av * bv, f"({ae}*{be})"),
                    (av - bv, f"({ae}-{be})"),
                    (bv - av, f"({be}-{ae})"),
                ]
                if bv != 0:
                    cands.append((av / bv, f"({ae}/{be})"))
                if av != 0:
                    cands.append((bv / av, f"({be}/{ae})"))
                for v, e in cands:
                    dfs(rest + [(v, e)], used_non_int or (v.denominator != 1))

    dfs([(Fraction(x, 1), str(x)) for x in nums], False)
    if sol_count == 0:
        tier = "unsolvable"
    elif int_only_sol is None:
        tier = "hard_fraction"
    elif sol_count <= 4:
        tier = "hard_int"
    elif sol_count <= 18:
        tier = "medium"
    else:
        tier = "easy"
    return {
        "nums": list(nums),
        "solvable": sol_count > 0,
        "solution_paths": sol_count,
        "requires_fraction": (sol_count > 0 and int_only_sol is None),
        "tier": tier,
        "example_solution": int_only_sol or any_sol,
    }


EXPR_LINE_RE = re.compile(r"^\s*(?:ANSWER|EXPR|EXPRESSION)\s*:\s*(.+?)\s*$", re.IGNORECASE)


def parse_expression(text: str) -> Optional[str]:
    """Extract the final `ANSWER: <expr>` line cleanly."""
    if not text:
        return None
    # Strip any trailing = 24
    lines = [ln.strip().strip("`*_ ").strip() for ln in text.replace("\r", "\n").split("\n")]
    matches = []
    for idx, ln in enumerate(lines):
        m = EXPR_LINE_RE.match(ln)
        if m:
            matches.append((idx, m.group(1).strip()))
    if not matches:
        return None
    idx, expr = matches[-1]
    if any(ln for ln in lines[idx + 1 :]):
        return None
    # Allow optional trailing `= 24`
    if "=" in expr:
        parts = [p.strip() for p in expr.split("=")]
        if len(parts) == 2 and parts[1] == "24":
            expr = parts[0]
        else:
            return None
    # Normalize unicode multiply/divide/minus
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    return expr


def verify_expression(expr: Optional[str], nums: List[int]) -> dict:
    """Safely evaluate arithmetic expression via AST with exact Fraction math."""
    if not expr:
        return {"format_ok": False, "syntax_ok": False, "nums_ok": False, "value": None, "correct": False, "error": "missing_format"}
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        return {"format_ok": True, "syntax_ok": False, "nums_ok": False, "value": None, "correct": False, "error": "illegal_chars"}
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return {"format_ok": True, "syntax_ok": False, "nums_ok": False, "value": None, "correct": False, "error": "syntax_error"}

    used_nums: List[int] = []

    def eval_node(node) -> Fraction:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used_nums.append(int(node.value))
            return Fraction(int(node.value), 1)
        if isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("div_by_zero")
                return left / right
            raise ValueError("unsupported_op")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return eval_node(node.operand)
        raise ValueError("unsupported_node")

    try:
        val = eval_node(tree)
    except ZeroDivisionError:
        return {"format_ok": True, "syntax_ok": False, "nums_ok": False, "value": None, "correct": False, "error": "div_by_zero"}
    except ValueError as e:
        return {"format_ok": True, "syntax_ok": False, "nums_ok": False, "value": None, "correct": False, "error": str(e)}

    nums_ok = Counter(used_nums) == Counter(nums)
    correct = bool(nums_ok and val == TARGET)
    val_float = float(val) if abs(val) < 1e9 else None
    err_abs = abs(float(val - TARGET)) if val_float is not None else None
    return {
        "format_ok": True,
        "syntax_ok": True,
        "nums_ok": nums_ok,
        "used_nums": used_nums,
        "value_str": str(val),
        "abs_error": round(err_abs, 4) if err_abs is not None else None,
        "correct": correct,
        "error": None if correct else ("wrong_nums" if not nums_ok else "wrong_value"),
    }


def enumerate_all_puzzles() -> List[dict]:
    puzzles = []
    for combo in itertools.combinations_with_replacement(range(1, 14), 4):
        puzzles.append(analyze_puzzle(combo))
    return puzzles


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    all_p = enumerate_all_puzzles()
    dt = time.perf_counter() - t0
    tiers = Counter(p["tier"] for p in all_p)
    print(f"Enumerated {len(all_p)} 4-card puzzles (1..13) in {dt:.2f}s: {dict(tiers)}")
    # Verify verifier on classic tricky fraction & integer cases
    assert verify_expression("8 / (3 - 8 / 3)", [3, 3, 8, 8])["correct"] is True
    assert verify_expression("(5 - 1 / 5) * 5", [1, 5, 5, 5])["correct"] is True
    assert verify_expression("4 * 6", [4, 6, 8, 9])["correct"] is False
    assert verify_expression("8 * 3", [3, 3, 8, 8])["nums_ok"] is False
    assert parse_expression("ANSWER: (8 - 4) * 6 = 24") == "(8 - 4) * 6"
    print("Verifier selftest OK!")
