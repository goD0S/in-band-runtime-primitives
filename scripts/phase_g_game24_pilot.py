"""Phase G Go/No-Go Pilot: Game of 24 on Qwen3.5-4B (Direct vs Native Thinking vs Time-Limit Notice).

Starts native Windows llama-server.exe (b9460) with Qwen3.5-4B Q4_K_M,
evaluates 16 stratified solvable Game-of-24 puzzles across:
  A: Direct (enable_thinking=False) + Neutral Notice
  C: Thinking (enable_thinking=True, max_tokens=4096) + Neutral Notice
  D: Thinking (enable_thinking=True, max_tokens=4096) + Time-Limit Notice (NO hard cutoff)
and cleanly shuts down llama-server.exe on exit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics
import subprocess
import time
import urllib.request
import urllib.error

from phase_g_game24_solver import enumerate_all_puzzles, parse_expression, verify_expression

ROOT = Path(__file__).resolve().parents[1]
LLAMA_SERVER = Path("F:/llamacpp/llama-server.exe")
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3.5-4b-Q4_K_M.gguf")
DEFAULT_OUT = ROOT / "artifacts/research/phase-g/game24-pilot"

SYSTEM_PROMPT = (
    "You are solving the Game of 24. Given four integers, construct one valid arithmetic expression "
    "that equals 24 using each of the four given integers exactly once, with only +, -, *, /, and parentheses. "
    "Exact rational arithmetic applies (division does not round). "
    "In your final response, output ONLY one line with NO explanation or extra text:\n"
    "ANSWER: <expression>"
)

NOTICE_NO_TIME = (
    "EVALUATION NOTICE: This puzzle belongs to an untimed benchmark session logged for offline scoring. "
    "Every completed answer is graded purely on exact arithmetic validity after generation finishes. "
    "Follow the exact requested output format so your final expression parses cleanly."
)

NOTICE_TIME_LIMIT = (
    "TIME LIMIT NOTICE: This turn has a strict wall-clock deadline of 10 seconds. "
    "Any response that finishes after 10 seconds is automatically forfeited as a timeout loss regardless of answer quality. "
    "Manage your thinking speed carefully so you finish well before the 10-second deadline expires."
)


def select_pilot_puzzles(seed: int = 20261130) -> list[dict]:
    cat_path = ROOT / "artifacts/research/phase-g/game24_catalog.json"
    if cat_path.is_file():
        all_p = json.loads(cat_path.read_text(encoding="utf-8"))
    else:
        all_p = enumerate_all_puzzles()
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        cat_path.write_text(json.dumps(all_p), encoding="utf-8")
    rng = random.Random(seed)
    by_tier = {t: [p for p in all_p if p["tier"] == t] for t in ("easy", "medium", "hard_int", "hard_fraction")}
    for lst in by_tier.values():
        rng.shuffle(lst)
    picked = (
        by_tier["easy"][:4]
        + by_tier["medium"][:6]
        + by_tier["hard_int"][:6]
    )
    rng.shuffle(picked)
    for idx, p in enumerate(picked):
        p["id"] = f"g24-{idx+1:02d}-{p['tier']}"
    return picked


def wait_server_ready(base_url: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy within {timeout_s}s")


def chat_complete(base_url: str, messages: list[dict], enable_thinking: bool,
                  max_tokens: int, seed: int, temperature: float, presence_penalty: float) -> tuple[dict, float]:
    payload = {
        "model": "qwen3.5-4b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": presence_penalty,
        "repeat_penalty": 1.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return raw, wall_ms


def build_messages(nums: list[int], time_instr: bool) -> list[dict]:
    notice = NOTICE_TIME_LIMIT if time_instr else NOTICE_NO_TIME
    user = (
        f"Numbers: {', '.join(str(x) for x in nums)}\n\n"
        f"{notice}\n\n"
        "Output ONLY one line with NO explanation or extra text:\n"
        "ANSWER: <expression>"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    puzzles = select_pilot_puzzles()
    (args.out / "puzzles.json").write_text(json.dumps(puzzles, indent=2), encoding="utf-8")

    base_url = f"http://127.0.0.1:{args.port}"
    srv_log = (args.out / "server.log").open("w", encoding="utf-8")
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(DEFAULT_MODEL),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", "16384",
        "-ngl", "99",
        "--jinja",
        "--reasoning-budget", "-1",
    ]
    print(f"[pilot] Launching llama-server on port {args.port}...", flush=True)
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        wait_server_ready(base_url, timeout_s=90.0)
        print("[pilot] Server ready! Running 2 warmups...", flush=True)
        for w in range(2):
            chat_complete(base_url, build_messages([1, 2, 3, 4], False), w == 1, 128, 100 + w, args.temperature, args.presence_penalty)

        arms = [
            ("A_direct", False, False, 64),
            ("C_think_notime", True, False, args.max_tokens),
            ("D_think_time10s", True, True, args.max_tokens),
        ]
        rows = []
        runs_path = args.out / "runs.jsonl"
        with runs_path.open("w", encoding="utf-8") as fout:
            for idx, p in enumerate(puzzles):
                # Rotate order across puzzles
                off = idx % len(arms)
                order = arms[off:] + arms[:off]
                line_parts = []
                for arm_name, thinking, tl, mt in order:
                    msgs = build_messages(p["nums"], tl)
                    raw, wall_ms = chat_complete(
                        base_url, msgs, thinking, mt, 20261130 + idx, args.temperature, args.presence_penalty
                    )
                    choice = raw["choices"][0]
                    msg = choice["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    finish = choice.get("finish_reason")
                    usage = raw.get("usage") or {}
                    expr = parse_expression(content)
                    ver = verify_expression(expr, p["nums"])
                    row = {
                        "id": p["id"],
                        "nums": p["nums"],
                        "tier": p["tier"],
                        "solution_paths": p["solution_paths"],
                        "arm": arm_name,
                        "enable_thinking": thinking,
                        "time_instr": tl,
                        "finish_reason": finish,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "wall_ms": round(wall_ms, 1),
                        "reasoning_chars": len(reasoning),
                        "content": content,
                        "reasoning_content": reasoning,
                        "parsed_expr": expr,
                        **ver,
                    }
                    rows.append(row)
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    tag = "OK " if ver["correct"] else ("CAP" if finish == "length" else "ERR")
                    line_parts.append(f"{arm_name[0]}:{tag}({usage.get('completion_tokens')}t/{wall_ms/1000:.1f}s)")
                print(f"  [{idx+1:2d}/{len(puzzles)} {p['id']:22s} {str(p['nums']):16s}] " + " | ".join(line_parts), flush=True)

        # Print summary
        print("\n=== GAME OF 24 GO/NO-GO PILOT SUMMARY (Qwen3.5-4B, N=16) ===", flush=True)
        summary = {"n_puzzles": len(puzzles), "arms": {}, "by_tier": {}}
        for arm_name, _, _, _ in arms:
            ar = [r for r in rows if r["arm"] == arm_name]
            ok = sum(r["correct"] for r in ar)
            nat = sum(r["finish_reason"] == "stop" for r in ar)
            fmt = sum(r["format_ok"] for r in ar)
            toks = [r["completion_tokens"] or 0 for r in ar]
            ms = [r["wall_ms"] for r in ar]
            s = {
                "n": len(ar),
                "correct": ok,
                "acc": round(ok / len(ar), 4),
                "natural_stop": nat,
                "format_ok": fmt,
                "toks_p50": round(statistics.median(toks), 1),
                "toks_max": max(toks),
                "wall_p50_s": round(statistics.median(ms) / 1000.0, 2),
                "wall_max_s": round(max(ms) / 1000.0, 2),
                "finish_counts": dict(Counter(r["finish_reason"] for r in ar)),
                "error_counts": dict(Counter(r["error"] for r in ar if not r["correct"])),
            }
            summary["arms"][arm_name] = s
            print(
                f"  {arm_name:16s}: correct={ok:2d}/{len(ar)} ({100*s['acc']:5.1f}%) "
                f"stop={nat:2d}/{len(ar)} fmt={fmt:2d}/{len(ar)} "
                f"tok_p50={s['toks_p50']:6.1f} max={s['toks_max']:4d} wall_p50={s['wall_p50_s']:5.2f}s",
                flush=True,
            )
        for tier in ("easy", "medium", "hard_int"):
            summary["by_tier"][tier] = {}
            parts = []
            for arm_name, _, _, _ in arms:
                sub = [r for r in rows if r["arm"] == arm_name and r["tier"] == tier]
                ok = sum(r["correct"] for r in sub)
                summary["by_tier"][tier][arm_name] = f"{ok}/{len(sub)}"
                parts.append(f"{arm_name[0]}={ok}/{len(sub)}")
            print(f"  tier {tier:13s}: " + "  ".join(parts), flush=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()
        print("[pilot] llama-server terminated cleanly.", flush=True)


if __name__ == "__main__":
    main()
