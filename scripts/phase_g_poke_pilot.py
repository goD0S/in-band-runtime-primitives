"""Phase G Go/No-Go Pilot: Real Pokemon Showdown Gen 9 3v3 Battles with Qwen3.5-4B.

Tests whether native CoT (<think>) genuinely improves win rate over Direct (No-CoT)
against a deterministic Gen 9 SmartHeuristicBot on exact paired PRNG battle seeds,
and measures real per-turn token/latency distributions on RTX 3070 via rtp_cli.exe.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
BRIDGE = ROOT / "tools" / "poke_arena" / "battle_bridge.js"
DEFAULT_BINARY = ROOT / "out" / "build-q4-2a" / "Release" / "rtp_cli.exe"
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf")
DEFAULT_BACKEND = Path("F:/llamacpp")

SYSTEM_PROMPT_DIRECT = (
    "You are a competitive Gen 9 Pokemon battle player.\n"
    "Choose the single best legal action from LEGAL ACTIONS.\n"
    "Output ONLY one line with no explanation:\n"
    "ACTION: <exact legal command>"
)

SYSTEM_PROMPT_COT = (
    "You are a competitive Gen 9 Pokemon battle player.\n"
    "Reason concisely in 4 to 6 short lines: compare type effectiveness, abilities/immunities, "
    "speed order, KO range, and whether switching or Terastallizing is better.\n"
    "End with a single final line in exact format:\n"
    "ACTION: <exact legal command>"
)


class RtpSession:
    def __init__(self, binary, model, backend, log_path, n_ctx=4096, max_steps=768, post_steps=512, max_calls=2):
        env = dict(os.environ)
        env["PATH"] = str(backend) + os.pathsep + env.get("PATH", "")
        self.log = log_path.open("w", encoding="utf-8")
        cmd = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", str(n_ctx),
            "--max-steps", str(max_steps),
            "--post-steps", str(post_steps),
            "--max-calls", str(max_calls),
            "--temperature", "0",
            "--bind-clock-deadline",
            "--compact-result",
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.tmp = tempfile.TemporaryDirectory(prefix="poke-", dir=log_path.parent)
        self.prompt_path = Path(self.tmp.name, "prompt.txt")

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def _recv(self, timeout=180):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError(f"rtp_cli closed stdout (exit {self.proc.poll()})")
        return json.loads(line)

    def __enter__(self):
        if self._recv(120) != {"ready": True}:
            raise RuntimeError("rtp_cli never reported ready")
        return self

    def __exit__(self, *_):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        finally:
            self.reader.join(timeout=2)
            self.proc.stdout.close()
            self.log.close()
            self.tmp.cleanup()

    def run(self, req_id, prompt_text, seed, mode="none", deadline_ms=10000, elapsed_ms=0):
        self.prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")
        fields = [req_id, self.prompt_path.as_posix(), mode, str(seed),
                  str(deadline_ms), "0", str(elapsed_ms), "-"]
        self.proc.stdin.write("\t".join(fields) + "\n")
        self.proc.stdin.flush()
        resp = self._recv(180)
        if resp.get("id") != req_id or "error" in resp:
            raise RuntimeError(f"engine error for {req_id}: {resp}")
        return resp["result"]


class BattleClient:
    def __init__(self):
        self.proc = subprocess.Popen(
            ["node", str(BRIDGE)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            cwd=str(BRIDGE.parent),
        )
        ready = json.loads(self.proc.stdout.readline())
        assert ready.get("ready") is True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.send({"op": "quit"})
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.terminate()

    def send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("battle_bridge closed unexpectedly: " + self.proc.stderr.read())
        return json.loads(line)


def format_observation(obs):
    lines = [f"=== TURN {obs['turn']} {'(FORCED SWITCH)' if obs['force_switch'] else ''} ==="]
    f = obs["field"]
    field_bits = []
    if f["weather"] != "none":
        field_bits.append(f"Weather={f['weather']}")
    if f["terrain"] != "none":
        field_bits.append(f"Terrain={f['terrain']}")
    if f["trick_room"]:
        field_bits.append("TrickRoom=ON")
    if obs["my_hazards"]:
        field_bits.append(f"MyHazards={','.join(obs['my_hazards'])}")
    if obs["opp_hazards"]:
        field_bits.append(f"OppHazards={','.join(obs['opp_hazards'])}")
    if field_bits:
        lines.append("Field: " + " | ".join(field_bits))

    oa = obs["opp_active"]
    if oa:
        bs = oa["base_stats"]
        boosts = " ".join(f"{k}:{v:+d}" for k, v in oa["boosts"].items() if v != 0)
        lines.append(
            f"OPPONENT ACTIVE: {oa['species']} [{'/'.join(oa['types'])}] HP={oa['hp_pct']}% Status={oa['status']}"
            + (f" Boosts=({boosts})" if boosts else "")
            + f" BaseStats(Atk={bs.get('atk')},Def={bs.get('def')},SpA={bs.get('spa')},SpD={bs.get('spd')},Spe={bs.get('spe')})"
        )
        if oa["known_moves"] or oa["known_ability"] or oa["known_item"]:
            lines.append(
                f"  Opp Known: moves={oa['known_moves']} ability={oa['known_ability']} item={oa['known_item']}"
            )
    opp_bench = [m for m in obs["opp_revealed"] if not oa or m["species"] != oa["species"]]
    if opp_bench or obs["opp_unrevealed_count"] > 0:
        bstr = ", ".join(f"{m['species']}({'/'.join(m['types'])},{m['hp_pct']}%)" for m in opp_bench)
        lines.append(f"OPP BENCH: {bstr or 'none'} (+{obs['opp_unrevealed_count']} unrevealed)")

    my_active = next((m for m in obs["my_team"] if m["active"]), None)
    if my_active:
        st = my_active["stats"]
        boosts = " ".join(f"{k}:{v:+d}" for k, v in obs["my_boosts"].items() if v != 0)
        lines.append(
            f"YOUR ACTIVE: {my_active['species']} [{'/'.join(my_active['types'])}] HP={my_active['hp_pct']}% ({my_active['hp_raw']}) "
            f"Status={my_active['status']} Ability={my_active['ability']} Item={my_active['item']}"
            + (f" Boosts=({boosts})" if boosts else "")
            + f" Stats(Atk={st.get('atk')},Def={st.get('def')},SpA={st.get('spa')},SpD={st.get('spd')},Spe={st.get('spe')})"
        )
    my_bench = [m for m in obs["my_team"] if not m["active"]]
    if my_bench:
        bparts = []
        for m in my_bench:
            if m["fainted"]:
                bparts.append(f"slot {m['slot']}: {m['species']} FAINTED")
            else:
                bparts.append(
                    f"slot {m['slot']}: {m['species']} [{'/'.join(m['types'])}] HP={m['hp_pct']}% "
                    f"Status={m['status']} Abil={m['ability']} Item={m['item']} Moves={m['moves']}"
                )
        lines.append("YOUR BENCH:\n  " + "\n  ".join(bparts))

    if obs["recent_log"]:
        lines.append("RECENT LOG:\n  " + "\n  ".join(obs["recent_log"][-6:]))

    lines.append("LEGAL ACTIONS:")
    for a in obs["legal_actions"]:
        if a["kind"] == "move":
            prio = f", Prio {a['priority']:+d}" if a["priority"] else ""
            stab_tag = ", STAB" if a.get("stab") else ""
            eff = a.get("eff")
            eff_tag = "" if eff is None else (f", vsOpp={eff:g}x" + (" IMMUNE" if eff == 0 else ""))
            lines.append(
                f"  - {a['cmd']}: {a['name']} ({a['type']}, {a['category']}, BP {a['basePower']}, Acc {a['accuracy']}{prio}{stab_tag}{eff_tag}) -- {a['shortDesc']}"
            )
        elif a["kind"] == "move_tera":
            lines.append(f"  - {a['cmd']}: {a['name']} + Terastallize({a['teraType']})")
        elif a["kind"] == "switch":
            lines.append(f"  - {a['cmd']}: switch to {a['species']} ({a['condition']})")

    return "\n".join(lines)


def build_prompt(obs_text, direct=False):
    sys_p = SYSTEM_PROMPT_DIRECT if direct else SYSTEM_PROMPT_COT
    prompt = (
        f"<|im_start|>system\n{sys_p}<|im_end|>\n"
        f"<|im_start|>user\n{obs_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt


def parse_action(text, legal_actions, direct=False):
    valid = [a["cmd"] for a in legal_actions]
    valid_set = set(valid)
    check_text = text
    if "</think>" in check_text:
        tail = check_text.split("</think>")[-1]
    else:
        tail = check_text
    matches = re.findall(r"ACTION:\s*(move\s+[1-4](?:\s+terastallize)?|switch\s+[1-6])", tail, flags=re.I)
    if matches:
        cand = re.sub(r"\s+", " ", matches[-1].strip().lower())
        if cand in valid_set:
            return cand, True
    last_lines = "\n".join(tail.strip().splitlines()[-3:]).lower()
    for cmd in sorted(valid, key=len, reverse=True):
        if re.search(r"\b" + re.escape(cmd) + r"\b", last_lines):
            return cmd, True
    return (valid[0] if valid else "default"), False


def run_pilot(n_games, opp_strength, max_steps_cot, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with BattleClient() as bc:
        for arm in ("direct", "full_cot"):
            max_st = 24 if arm == "direct" else max_steps_cot
            print(f"\n=== Running arm={arm} (max_steps={max_st}, games={n_games}, opp={opp_strength}) ===", flush=True)
            with RtpSession(DEFAULT_BINARY, DEFAULT_MODEL, DEFAULT_BACKEND,
                            out_dir / f"engine_{arm}.log", n_ctx=4096, max_steps=max_st, post_steps=128) as sess:
                arm_wins = 0
                arm_turn_ms = []
                arm_turn_toks = []
                arm_legal = 0
                arm_decisions = 0
                arm_unclosed = 0
                for g in range(n_games):
                    seed = [7000 + g * 13, 8100 + g * 29, 9200 + g * 43, 10300 + g * 59]
                    st = bc.send({"op": "start", "seed": seed, "team_size": 3, "opp_strength": opp_strength})
                    turn_records = []
                    step_idx = 0
                    while st["status"] == "decision" and step_idx < 25:
                        obs = st["obs"]
                        legal = obs["legal_actions"]
                        if len(legal) <= 1:
                            cmd = legal[0]["cmd"] if legal else "default"
                            st = bc.send({"op": "act", "cmd": cmd})
                            continue
                        obs_text = format_observation(obs)
                        prompt = build_prompt(obs_text, direct=(arm == "direct"))
                        t0 = time.perf_counter()
                        res = sess.run(f"{arm}-g{g}-t{step_idx}", prompt, seed=seed[0] + step_idx, mode="none")
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        gen = res["generated_text"]
                        cmd, parsed_ok = parse_action(gen, legal, direct=(arm == "direct"))
                        unclosed = (arm == "full_cot" and "</think>" not in gen)
                        if unclosed:
                            arm_unclosed += 1
                        arm_decisions += 1
                        if parsed_ok:
                            arm_legal += 1
                        arm_turn_ms.append(wall_ms)
                        arm_turn_toks.append(res["counts"]["sampled"])
                        turn_records.append({
                            "turn": obs["turn"],
                            "wall_ms": round(wall_ms, 1),
                            "sampled": res["counts"]["sampled"],
                            "cmd": cmd,
                            "parsed_ok": parsed_ok,
                            "unclosed_think": unclosed,
                        })
                        st = bc.send({"op": "act", "cmd": cmd})
                        step_idx += 1
                    won = (st.get("winner") == "LLM")
                    if won:
                        arm_wins += 1
                    rec = {
                        "arm": arm, "game_idx": g, "seed": seed,
                        "winner": st.get("winner"), "won": won,
                        "turns": st.get("turns", step_idx),
                        "decisions": len(turn_records),
                        "p1_alive": st.get("p1_alive"), "p2_alive": st.get("p2_alive"),
                        "turn_records": turn_records,
                    }
                    results.append(rec)
                    med_ms = statistics.median([t["wall_ms"] for t in turn_records]) if turn_records else 0
                    med_tok = statistics.median([t["sampled"] for t in turn_records]) if turn_records else 0
                    print(
                        f"  [{arm}] game {g+1:02d}/{n_games}: {'WIN ' if won else 'LOSS'} "
                        f"turns={rec['turns']} dec={len(turn_records)} med_ms={med_ms:.0f} med_tok={med_tok:.0f}",
                        flush=True,
                    )
                p50_ms = statistics.median(arm_turn_ms) if arm_turn_ms else 0
                p90_ms = sorted(arm_turn_ms)[int(0.9 * (len(arm_turn_ms) - 1))] if arm_turn_ms else 0
                p50_tok = statistics.median(arm_turn_toks) if arm_turn_toks else 0
                print(
                    f"==> SUMMARY {arm}: wins={arm_wins}/{n_games} ({100*arm_wins/n_games:.1f}%), "
                    f"legal={arm_legal}/{arm_decisions}, unclosed={arm_unclosed}/{arm_decisions}, "
                    f"turn_ms p50={p50_ms:.0f} p90={p90_ms:.0f}, tok p50={p50_tok:.0f}",
                    flush=True,
                )
    (out_dir / "pilot_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--opp", choices=["smart", "damage"], default="damage")
    ap.add_argument("--max-steps-cot", type=int, default=768)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "research" / "phase-g" / "pilot")
    args = ap.parse_args()
    run_pilot(args.games, args.opp, args.max_steps_cot, args.out)
