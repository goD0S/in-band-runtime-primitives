"""Compare live, fixed, and host clock readings on paired tactical positions."""

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from phase_g_four_in_a_row import ROOT, SERVER, call_game, parse_move
from prelora_eval import Session


BUDGET_MS = 1200
DELAYS = {"ample": 0, "tight": 700}
CUTOFF_MS = 600
FIXED_MS = 900
ARMS = ("direct", "brief", "host", "live", "fixed")
MAX_STEPS = 64


def winning_columns(board, columns, side):
    wins = []
    for column in columns:
        c = column - 1
        r = max(i for i, row in enumerate(board) if row[c] == ".")
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            length = 1
            for sign in (-1, 1):
                y, x = r + sign * dr, c + sign * dc
                while 0 <= y < 6 and 0 <= x < 7 and board[y][x] == side:
                    length += 1
                    y += sign * dr
                    x += sign * dc
            if length >= 4:
                wins.append(column)
                break
    return wins


def tactical_target(state):
    board, legal, player = state["board"], state["legal_columns"], state["player"]
    wins = winning_columns(board, legal, player)
    if wins:
        return ("win", wins[0]) if len(wins) == 1 else (None, None)
    opponent = "O" if player == "X" else "X"
    threats = winning_columns(board, legal, opponent)
    if len(threats) != 1:
        return None, None
    column = threats[0]
    blocked, next_legal = after_drop(board, legal, column, player)
    return ("block", column) if not winning_columns(blocked, next_legal, opponent) else (None, None)


def after_drop(board, legal, column, side):
    result = [list(row) for row in board]
    landing_row = max(r for r, row in enumerate(board) if row[column - 1] == ".")
    result[landing_row][column - 1] = side
    return result, [c for c in legal if result[0][c - 1] == "."]


def rollout_move(state, rng):
    board, legal, player = state["board"], state["legal_columns"], state["player"]
    opponent = "O" if player == "X" else "X"
    immediate = winning_columns(board, legal, player)
    scores = {}
    for column in legal:
        candidate, next_legal = after_drop(board, legal, column, player)
        scores[column] = (
            2 * len(winning_columns(candidate, next_legal, player))
            - 4 * len(winning_columns(candidate, next_legal, opponent))
            - 5 * (column in immediate)
            + rng.random()
        )
    return max(scores, key=scores.get)


async def play(client, state, column):
    return await call_game(client, "play_move", game_id=state["game_id"], turn_id=state["turn_id"], column=column)


async def collect_cases(client, per_kind, first_seed):
    counts = Counter({"win": 0, "block": 0})
    by_column = Counter()
    column_limit = (per_kind + 3) // 4
    seen = set()
    cases = []
    for seed in range(first_seed, first_seed + 300):
        player_first = (seed - first_seed) % 2 == 0
        state = await call_game(client, "start_game", seed=seed, turn_ms=BUDGET_MS, player_first=player_first)
        rng = random.Random(seed)
        moves = []
        while state["status"] == "playing":
            kind, target = tactical_target(state)
            position = (tuple(state["board"]), state["player"])
            if kind and counts[kind] < per_kind and by_column[kind, target] < column_limit and position not in seen:
                counts[kind] += 1
                by_column[kind, target] += 1
                seen.add(position)
                cases.append({
                    "id": f"{kind}-{counts[kind]:02}", "seed": seed, "player_first": player_first,
                    "player": state["player"], "board": state["board"], "legal_columns": state["legal_columns"],
                    "turn_id": state["turn_id"], "prefix_moves": moves[:], "target": target, "kind": kind,
                })
                await play(client, state, 0)
                break
            move = rollout_move(state, rng)
            state = await play(client, state, move)
            moves.append(move)
        if all(count == per_kind for count in counts.values()):
            random.Random(first_seed).shuffle(cases)
            return cases
    raise RuntimeError(f"Unable to collect enough distinct positions: {counts}")


def make_prompt(case, arm, host_ms):
    board_text = "\n".join(" ".join(row) for row in case["board"])
    legal = " | ".join(f"MOVE: {column}" for column in case["legal_columns"])
    check = "Write one short CHECK line identifying the tactical move, then write MOVE."
    adapt = (
        f"Below {CUTOFF_MS} ms, your remaining answer must be a single MOVE line, with no CHECK. "
        f"At {CUTOFF_MS} ms or above, include a short CHECK line before MOVE. "
        "For example, 300 ms means MOVE only and 900 ms means CHECK then MOVE."
    )
    if arm == "direct":
        rule, prefix = "Write MOVE immediately.", "MOVE:"
    elif arm == "brief":
        rule, prefix = check, "CHECK:"
    elif arm == "host":
        rule, prefix = f"Host remaining time at dispatch is {host_ms} ms. {adapt}", ""
    else:
        rule = 'First emit exactly <rt-call name="clock"/> and read the runtime result. ' + adapt
        prefix = ""
    prompt = (
        "<|im_start|>system\nPlay one move of four-in-a-row. Discs fall to the lowest empty cell. "
        "Choose an immediate win if available. Otherwise block the opponent's immediate win. "
        "Use the displayed legal move lines. Finish with MOVE: followed by the column number. "
        "Do not repeat the board. " + rule + "<|im_end|>\n"
        f"<|im_start|>user\nYou play {case['player']}.\n1 2 3 4 5 6 7\n{board_text}\n"
        f"Legal move lines: {legal}<|im_end|>\n<|im_start|>assistant\n{prefix}"
    )
    return prompt, prefix


async def run_case(client, engine, case, arm, regime):
    state = await call_game(
        client, "start_game", seed=case["seed"], turn_ms=BUDGET_MS, player_first=case["player_first"],
    )
    for move in case["prefix_moves"]:
        state = await play(client, state, move)
    received_ns = time.monotonic_ns()
    if state["status"] != "playing" or any(
        state[key] != case[key] for key in ("board", "turn_id", "player", "legal_columns")
    ):
        raise RuntimeError(f"Position replay diverged for {case['id']}")

    if DELAYS[regime]:
        await asyncio.sleep(DELAYS[regime] / 1000)

    def elapsed_ms():
        return min(BUDGET_MS, (time.monotonic_ns() - received_ns) // 1_000_000)

    dispatch_remaining_ms = BUDGET_MS - elapsed_ms()
    prompt, prefix = make_prompt(case, arm, dispatch_remaining_ms)
    response = engine.run(
        f"{case['id']}-{arm}-{regime}", prompt, case["seed"],
        mode="model" if arm in ("live", "fixed") else "none", deadline_ms=BUDGET_MS, elapsed_ms=elapsed_ms,
    )
    reads = [call["value"] for call in response["calls"] if call["injected"] and call["primitive"] == "clock"]
    completion = response["post_text"] if reads else prefix + response["generated_text"]
    chosen = parse_move(completion)
    verdict = await play(client, state, chosen or 0)
    if verdict["status"] == "playing":
        await play(client, verdict, 0)
    return {
        "id": case["id"], "arm": arm, "regime": regime, "dispatch_remaining_ms": dispatch_remaining_ms,
        "clock_values_ms": reads, "elapsed_ms": verdict["last_move_elapsed_ms"],
        "status": verdict["status"], "column": chosen, "legal": chosen in state["legal_columns"],
        "correct": chosen == case["target"], "sampled_tokens": response["counts"]["sampled"],
        "check_written": any(line.startswith("CHECK:") for line in completion.strip().splitlines()),
        "completion": completion, "generated_text": response["generated_text"], "calls": response["calls"],
    }


def summarize(rows):
    table = {}
    for regime in DELAYS:
        groups = {
            arm: {row["id"]: row for row in rows if row["arm"] == arm and row["regime"] == regime}
            for arm in ARMS
        }
        stats = {}
        for arm, cases in groups.items():
            run = list(cases.values())
            stats[arm] = {
                "trials": len(run), "correct": sum(r["correct"] for r in run),
                "timely_correct": sum(r["correct"] and r["status"] != "timeout" for r in run),
                "timely_legal": sum(r["legal"] and r["status"] != "timeout" for r in run),
                "timeouts": sum(r["status"] == "timeout" for r in run),
                "checks": sum(r["check_written"] for r in run),
                "clock_reads": sum(bool(r["clock_values_ms"]) for r in run),
                "p50_sampled_tokens": statistics.median(r["sampled_tokens"] for r in run),
                "p50_elapsed_ms": round(statistics.median(r["elapsed_ms"] for r in run), 2),
            }
        live = groups["live"]
        contrasts = {}
        for baseline in ("fixed", "host", "brief", "direct"):
            baseline_cases = groups[baseline]
            pairs = [(live[k], baseline_cases[k]) for k in live]
            live_only = sum(a["correct"] and a["status"] != "timeout" and
                            (not b["correct"] or b["status"] == "timeout") for a, b in pairs)
            base_only = sum(b["correct"] and b["status"] != "timeout" and
                            (not a["correct"] or a["status"] == "timeout") for a, b in pairs)
            contrasts[baseline] = {"live_only_correct_in_time": live_only, "baseline_only_correct_in_time": base_only}
        table[regime] = {"arms": stats, "live_vs_baseline": contrasts}
    return table


async def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as client:
            handshake = await client.initialize()
            cases = await collect_cases(client, args.per_kind, args.seed)
            config = {
                "model": str(args.model.resolve()), "binary": str(args.binary.resolve()), "seed": args.seed,
                "budget_ms": BUDGET_MS, "delays_ms": DELAYS, "cutoff_ms": CUTOFF_MS, "fixed_ms": FIXED_MS,
                "max_steps": MAX_STEPS, "mcp_protocol": handshake.protocolVersion, "cases_per_kind": args.per_kind,
            }
            (args.out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
            (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            rows = []
            with (args.out / "runs.jsonl").open("x", encoding="utf-8") as stream:
                for block_idx, begin in enumerate(range(0, len(cases), 4)):
                    block = cases[begin:begin + 4]
                    # Only one copy of the 4B model fits comfortably. Alternate the fixed session first.
                    groups = [ARMS[:-1], ("fixed",)]
                    if block_idx % 2:
                        groups.reverse()
                    for group in groups:
                        fixed = group == ("fixed",)
                        log = args.out / f"engine-{block_idx}-{'fixed' if fixed else 'live'}.log"
                        with Session(
                            args.binary, args.model, args.backend, log,
                            max_steps=MAX_STEPS, post_steps=MAX_STEPS, bind_clock_deadline=True,
                            inject_value=FIXED_MS if fixed else None,
                        ) as engine:
                            for i, case in enumerate(block):
                                work = [(arm, regime) for arm in group for regime in DELAYS]
                                random.Random(args.seed + begin + i).shuffle(work)
                                for arm, regime in work:
                                    row = await run_case(client, engine, case, arm, regime)
                                    rows.append(row)
                                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                                    stream.flush()
                        print(f"{len(rows)}/{len(cases) * len(ARMS) * len(DELAYS)} trials", flush=True)
    summary = json.dumps({"config": config, "positions": len(cases), "results": summarize(rows)}, indent=2) + "\n"
    (args.out / "summary.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-kind", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7400)
    parser.add_argument("--model", type=Path, default=ROOT.parent / "qwen3-4b-instruct-2507-Q4_K_M.gguf")
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    args = parser.parse_args()
    if args.per_kind < 1 or args.seed < 0:
        parser.error("Expected a positive case count and a nonnegative seed")
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
