"""Run paired, wall-clock-limited four-in-a-row games through MCP."""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from prelora_eval import Session


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "tools" / "four_in_a_row" / "server.py"
ARMS = {
    "direct": "Complete the MOVE line with one legal column number and stop.",
    "brief": "Complete CHECK with one short phrase for an immediate win or block, then give the move.",
    "clock": (
        "Complete CHECK with one short phrase for an immediate win or block, then give the move. "
        'Before the move, you may output <rt-call name="clock"/> on its own line once to read '
        "the remaining milliseconds."
    ),
}
RESPONSE_PREFIX = {"direct": "MOVE:", "brief": "CHECK:", "clock": "CHECK:"}
MOVE = re.compile(r"MOVE:[ \t]+([1-7])")


async def call_game(client, tool, **arguments):
    result = await client.call_tool(tool, arguments)
    if result.isError or not isinstance(result.structuredContent, dict):
        raise RuntimeError(f"MCP {tool} failed: {result.content}")
    return result.structuredContent


def make_prompt(state, arm):
    board = "\n".join(" ".join(row) for row in state["board"])
    legal = " | ".join(f"MOVE: {column}" for column in state["legal_columns"])
    instructions = (
        "Play four-in-a-row. A disc falls to the lowest free cell in the chosen column. "
        "Four of your discs horizontally, vertically, or diagonally wins. "
        "Finish with the exact line MOVE: <column number>. Use plain text. " + ARMS[arm]
    )
    return (
        f"<|im_start|>system\n{instructions}<|im_end|>\n"
        f"<|im_start|>user\nYou play {state['player']}. Empty cells are dots.\n"
        f"1 2 3 4 5 6 7\n{board}\nLegal move lines: {legal}\n"
        f"Per-turn budget: {state['turn_ms']} ms.<|im_end|>\n<|im_start|>assistant\n{RESPONSE_PREFIX[arm]}"
    )


def parse_move(text):
    lines = text.strip().splitlines()
    match = MOVE.fullmatch(lines[-1].strip()) if lines else None
    return int(match[1]) if match else None


async def play_game(client, engine, arm, seed, player_first, turn_ms):
    state = await call_game(client, "start_game", seed=seed, player_first=player_first, turn_ms=turn_ms)
    received_ns = time.monotonic_ns()
    turns = []
    while state["status"] == "playing":
        turn_id = state["turn_id"]
        elapsed_reported_ms = max(0, turn_ms - state["remaining_ms"])

        def elapsed_ms():
            local_ms = (time.monotonic_ns() - received_ns) // 1_000_000
            return min(turn_ms, elapsed_reported_ms + local_ms)

        result = engine.run(
            f"{arm}-{seed}-{turn_id}", make_prompt(state, arm), seed + turn_id,
            mode="model" if arm == "clock" else "none", deadline_ms=turn_ms, elapsed_ms=elapsed_ms,
        )
        injected = any(call["injected"] for call in result["calls"])
        completion = result["post_text"] if injected else RESPONSE_PREFIX[arm] + result["generated_text"]
        move = parse_move(completion)
        before_submit = time.monotonic_ns()
        next_state = await call_game(
            client, "play_move", game_id=state["game_id"], turn_id=turn_id, column=move or 0,
        )
        received_ns = time.monotonic_ns()
        turns.append({
            "turn_id": turn_id, "board": state["board"], "legal_columns": state["legal_columns"],
            "column": move, "legal_output": move in state["legal_columns"],
            "status_after": next_state["status"], "elapsed_ms": next_state["last_move_elapsed_ms"],
            "mcp_submit_roundtrip_ms": (received_ns - before_submit) / 1_000_000,
            "engine_ms": result["timings_ms"]["total"], "sampled_tokens": result["counts"]["sampled"],
            "text": result["generated_text"], "calls": result["calls"],
            "post_text": result["post_text"],
        })
        state = next_state

    return {
        "arm": arm, "seed": seed, "player_first": player_first, "player": state["player"],
        "status": state["status"], "history": state["history"], "turns": turns,
    }


def summarize(games, arms):
    by_arm = {}
    for arm in arms:
        group = [game for game in games if game["arm"] == arm]
        turns = [turn for game in group for turn in game["turns"]]
        by_arm[arm] = {
            "games": len(group), "outcomes": dict(Counter(game["status"] for game in group)),
            "submissions": len(turns), "legal_outputs": sum(turn["legal_output"] for turn in turns),
            "timely_legal_outputs": sum(
                turn["legal_output"] and turn["status_after"] != "timeout" for turn in turns
            ),
            "elapsed_p50_ms": statistics.median(turn["elapsed_ms"] for turn in turns),
            "mcp_submit_roundtrip_p50_ms": statistics.median(turn["mcp_submit_roundtrip_ms"] for turn in turns),
            "sampled_tokens_p50": statistics.median(turn["sampled_tokens"] for turn in turns),
            "clock_injections": sum(
                call["primitive"] == "clock" and call["injected"]
                for turn in turns for call in turn["calls"]
            ),
        }
    return {"arms": by_arm}


async def run_pilot(args):
    args.out.mkdir(parents=True, exist_ok=True)
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    with (args.out / "runs.jsonl").open("x", encoding="utf-8") as runs:
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=15)) as client:
                handshake = await client.initialize()
                available = {tool.name for tool in (await client.list_tools()).tools}
                if not {"start_game", "get_state", "play_move"} <= available:
                    raise RuntimeError(f"Unexpected four-in-a-row MCP tools: {sorted(available)}")
                config = {
                    "model": str(args.model.resolve()), "binary": str(args.binary.resolve()),
                    "backend": str(args.backend.resolve()), "arms": args.arms, "turn_ms": args.turn_ms,
                    "max_steps": args.max_steps, "pairs": args.pairs, "first_seed": args.seed,
                    "response_prefixes": {arm: RESPONSE_PREFIX[arm] for arm in args.arms},
                    "mcp_sdk": version("mcp"), "mcp_protocol": handshake.protocolVersion,
                    "server": handshake.serverInfo.name,
                }
                (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                games = []
                with Session(
                    args.binary, args.model, args.backend, args.out / "engine.log",
                    max_steps=args.max_steps, post_steps=args.max_steps, bind_clock_deadline=True,
                ) as engine:
                    for i in range(args.pairs):
                        offset = i % len(args.arms)
                        order = args.arms[offset:] + args.arms[:offset]
                        for arm in order:
                            game = await play_game(client, engine, arm, args.seed + i, i % 2 == 0, args.turn_ms)
                            games.append(game)
                            runs.write(json.dumps(game, ensure_ascii=False) + "\n")
                            runs.flush()
                            print(f"{i + 1}/{args.pairs} {arm}: {game['status']} ({len(game['turns'])} turns)", flush=True)
    summary = {"config": config, **summarize(games, args.arms)}
    summary_text = json.dumps(summary, indent=2) + "\n"
    (args.out / "summary.json").write_text(summary_text, encoding="utf-8")
    print(summary_text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT.parent / "qwen3-4b-instruct-2507-Q4_K_M.gguf")
    parser.add_argument("--binary", type=Path, default=ROOT / "out" / "build" / "Release" / "rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--turn-ms", type=int, default=1500)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--pairs", type=int, default=4, help="Matched seeds played once in each arm")
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["direct", "brief"])
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "phase-g-four-in-a-row")
    args = parser.parse_args()
    if not 1 <= args.turn_ms <= 60_000 or not 1 <= args.max_steps <= 512:
        parser.error("Expected 1..60000 ms and 1..512 max steps")
    if args.pairs < 1 or not 0 <= args.seed <= (1 << 63) - 1 - args.pairs - 42:
        parser.error("Expected a positive pair count and a nonnegative seed range")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Each arm can be selected once")
    for path in (args.binary, args.model, SERVER):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not args.backend.is_dir():
        parser.error(f"llama.cpp backend directory not found: {args.backend}")
    if (args.out / "runs.jsonl").exists():
        parser.error("This output directory already contains a pilot. Select a new --out path.")
    asyncio.run(run_pilot(args))


if __name__ == "__main__":
    main()
