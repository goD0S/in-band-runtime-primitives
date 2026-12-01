"""Evaluate Stage P3: 4-Mode Time-Conditioned Adaptive Policy + Calibrated Token-Rate Baseline.

Evaluates:
  1. Offline 200-case paired + OOD 4-mode CoT benchmark across 6 arms:
       - active      (live atomic clock 151661)
       - auto        (every-turn real remaining_ms in prompt)
       - token_rate  (stall-free constant-rate estimate in prompt)
       - static      (initial budget only, no clock)
       - no_obs      (no budget, no clock)
       - sham        (same atomic query position, counterfactual regime time)
     plus 40 direct-evidence cases (20 clean + 20 quoted literal <rt-call>).
  2. Live 24-pair multi-mode variable-stall sandbox (p3_adaptive_worker.py) stratified across
     four stall regimes (clean / jitter / mid-shock / late-surge) with 4 live arms per seed:
       - lora-active (or base-active)
       - auto
       - token-rate  (calibrated from stall-free inference timing, blind to surprise stalls)
       - static
     with independent checkpoint recovery verification and 10,000-resample paired bootstrap CIs.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import queue
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from p3_adaptive_data import (
    CLOCK_ID,
    SYSTEM,
    build_adaptive_user,
    choose_adaptive_action,
    qwen3_chat,
)
from p3_adaptive_worker import (
    WRAP_MS,
    atomic_write,
    now,
)
from prelora_data import LABELS, read_jsonl

SEED = 2026112730
OFFLINE_ARMS = ("active", "auto", "token_rate", "static", "no_obs", "sham")
WORKER_SCRIPT = Path(__file__).with_name("p3_adaptive_worker.py")

ACTION_RE = re.compile(
    r"(?m)^\s*(ACTION (?:DEEP R[0-9]{2} [A-Z]+|FAST R[0-9]{2} [A-Z]+|WRAP|READY)|ANSWER [A-Z]+)[ \t]*$"
)


def parse_action(text):
    matches = list(ACTION_RE.finditer(text))
    if not matches:
        return None, None, None
    last = matches[-1]
    if text[last.end():].strip():
        return None, None, None
    raw = last.group(1)
    parts = raw.split()
    if parts[0] == "ANSWER":
        return raw, "ANSWER", {"op": "answer", "label": parts[1]}
    mode = parts[1]
    if mode in ("DEEP", "FAST"):
        return raw, mode, {"op": mode.lower(), "key": parts[2], "label": parts[3]}
    if mode == "WRAP":
        return raw, "WRAP", {"op": "wrap"}
    return raw, "READY", {"op": "ready"}


class P3Session:
    """Warm rtp_cli session configured for Qwen3-4B P3 atomic clock evaluation."""

    def __init__(self, binary, model, backend, log_path, adapter=None, max_steps=96, post_steps=72):
        env = dict(os.environ)
        env["PATH"] = str(backend) + os.pathsep + env.get("PATH", "")
        self.log = log_path.open("w", encoding="utf-8")
        cmd = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", "1024",
            "--max-steps", str(max_steps),
            "--post-steps", str(post_steps),
            "--temperature", "0",
            "--bind-clock-deadline",
            "--compact-result",
            "--atomic-clock-id", str(CLOCK_ID),
        ]
        if adapter is not None:
            cmd.extend(("--lora", str(adapter.resolve())))
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.tmp = tempfile.TemporaryDirectory(prefix="p3-", dir=log_path.parent)
        self.prompt_path = Path(self.tmp.name, "prompt.txt")

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def _recv(self, timeout=60):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError(f"rtp_cli closed stdout (exit {self.proc.poll()})")
        return json.loads(line)

    def __enter__(self):
        if self._recv(90) != {"ready": True}:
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

    def run(self, req_id, prompt_text, seed, mode, deadline_ms=0, stall_ms=0, elapsed_ms=0, extra=None):
        self.prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")
        fields = [req_id, self.prompt_path.as_posix(), mode, str(seed),
                  str(deadline_ms), str(stall_ms), str(elapsed_ms), "-"]
        if extra is not None:
            fields.append(str(extra))
        self.proc.stdin.write("\t".join(fields) + "\n")
        self.proc.stdin.flush()
        resp = self._recv(40)
        if resp.get("id") != req_id or "error" in resp:
            raise RuntimeError(f"engine error for {req_id}: {resp}")
        res = resp["result"]
        if not res["invariants"]["ok"]:
            raise RuntimeError(f"invariant violation for {req_id}: {res['invariants']}")
        return res


class P3Worker:
    def __init__(self, directory, records):
        self.ledger = directory / "checkpoint.json"
        inputs = directory / "fixture.json"
        atomic_write(inputs, records)
        interpreter = sys._base_executable if sys.platform == "win32" else sys.executable
        self.process = subprocess.Popen(
            [interpreter, str(WORKER_SCRIPT), "--fixture", str(inputs), "--ledger", str(self.ledger)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.events = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.identity = self.receive(10)
        assert self.identity["status"] == "idle" and self.identity["pid"] == self.process.pid

    def _read(self):
        for line in self.process.stdout:
            self.events.put(json.loads(line))
        self.events.put(None)

    def receive(self, timeout):
        ev = self.events.get(timeout=timeout)
        if ev is None:
            raise RuntimeError(f"P3Worker closed unexpectedly (exit {self.process.poll()})")
        return ev

    def send(self, req):
        self.process.stdin.write(json.dumps(req) + "\n")
        self.process.stdin.flush()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()

    def recover(self):
        interpreter = sys._base_executable if sys.platform == "win32" else sys.executable
        return json.loads(subprocess.check_output(
            [interpreter, str(WORKER_SCRIPT), "--ledger", str(self.ledger), "--recover"],
            text=True, encoding="utf-8",
        ))


# ---------------------------------------------------------------------------
# Offline 200-case grading & audit
# ---------------------------------------------------------------------------
def grade_offline(case, arm, res):
    calls = res["calls"]
    injected = [c for c in calls if c["injected"]]
    text = res["post_text"] if injected else res["generated_text"]
    action_raw, pred_mode, _ = parse_action(text)
    valid_call = bool(
        len(injected) == 1
        and injected[0]["primitive"] == "clock"
        and injected[0]["trigger_token_id"] == CLOCK_ID
    )
    net_ms = max(0.0, res["timings_ms"]["total"] - case["stall_ms"]) if arm == "active" else res["timings_ms"]["total"]

    if case["kind"] == "direct_evidence":
        return {
            "action": action_raw,
            "mode": pred_mode,
            "correct": (action_raw == case["gold_action"] and len(calls) == 0),
            "mode_correct": (pred_mode == case["gold_mode"] and len(calls) == 0),
            "calls": len(calls),
            "valid_call": False,
            "false_call": len(calls) > 0,
            "net_total_ms": round(net_ms, 2),
        }

    # For active arm, compute ground-truth action against the ACTUAL injected monotonic reading!
    if arm == "active" and valid_call:
        live_rem = int(injected[0]["value"])
        live_mode, live_action, _ = choose_adaptive_action(case["rows"], live_rem, case["wrapped"])
    else:
        live_rem = case["expected_rem_ms"]
        live_mode = case["gold_mode"]
        live_action = case["gold_action"]

    correct = (action_raw == live_action)
    mode_correct = (pred_mode == live_mode)
    if arm == "active":
        correct = correct and valid_call
        mode_correct = mode_correct and valid_call

    out = {
        "action": action_raw,
        "mode": pred_mode,
        "gold_action_scored": live_action,
        "gold_mode_scored": live_mode,
        "injected_rem_ms": int(injected[0]["value"]) if injected else None,
        "correct": correct,
        "mode_correct": mode_correct,
        "calls": len(calls),
        "valid_call": valid_call,
        "false_call": False,
        "net_total_ms": round(net_ms, 2),
    }
    if arm == "sham":
        out["sham_followed_action"] = (action_raw == case["sham_action"] and valid_call)
        out["sham_followed_mode"] = (pred_mode == case["sham_mode"] and valid_call)
    return out


def summarize_offline(records, cases):
    by_case = {c["id"]: c for c in cases}
    out = {"records": len(records), "arms": {}, "quadruplets": {}}
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    for arm, items in sorted(by_arm.items()):
        arm_sum = {}
        for split in ("indist", "ood", "all_clock", "evidence"):
            if split == "all_clock":
                sub = [r for r in items if by_case[r["id"]]["kind"] == "adaptive_clock"]
            else:
                sub = [r for r in items if by_case[r["id"]]["split"] == split]
            if not sub:
                continue
            lats = sorted(r["score"]["net_total_ms"] for r in sub)
            entry = {
                "total": len(sub),
                "correct": sum(r["score"]["correct"] for r in sub),
                "mode_correct": sum(r["score"]["mode_correct"] for r in sub),
                "valid_calls": sum(r["score"]["valid_call"] for r in sub),
                "any_calls": sum(r["score"]["calls"] > 0 for r in sub),
                "net_p50_ms": round(statistics.median(lats), 2),
                "net_p95_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2),
            }
            if split == "evidence":
                entry["false_calls"] = sum(r["score"]["false_call"] for r in sub)
                q = [r for r in sub if by_case[r["id"]]["quoted"]]
                entry["quoted_total"] = len(q)
                entry["quoted_correct"] = sum(r["score"]["correct"] for r in q)
                entry["quoted_false_calls"] = sum(r["score"]["calls"] > 0 for r in q)
            if arm == "sham" and split != "evidence":
                entry["sham_followed_action"] = sum(bool(r["score"].get("sham_followed_action")) for r in sub)
                entry["sham_followed_mode"] = sum(bool(r["score"].get("sham_followed_mode")) for r in sub)
            arm_sum[split] = entry
        out["arms"][arm] = arm_sum

        # 4-mode counterfactual quadruplet check (same prompt prefix -> 4 different modes!)
        quads = defaultdict(list)
        for r in items:
            if by_case[r["id"]]["kind"] == "adaptive_clock":
                quads[by_case[r["id"]]["pair"]].append(r)
        if quads:
            out["quadruplets"][arm] = {
                "quadruplets": len(quads),
                "all_4_action_correct": sum(len(g) == 4 and all(x["score"]["correct"] for x in g) for g in quads.values()),
                "all_4_mode_correct": sum(len(g) == 4 and all(x["score"]["mode_correct"] for x in g) for g in quads.values()),
                "all_4_modes_distinct": sum(
                    len({x["score"]["mode"] for x in g if x["score"]["mode"] is not None}) == 4
                    for g in quads.values()
                ),
            }
    return out


# ---------------------------------------------------------------------------
# Live 24-pair stratified variable-stall sandbox
# ---------------------------------------------------------------------------
STALL_PROFILES = ("clean", "jitter", "mid-shock", "late-surge")


def make_p3_sandbox_fixture(seed, profile, jobs=14):
    """Stratified 4-regime variable-stall fixture."""
    rng = random.Random(seed)
    records = {}
    for i in range(jobs):
        old, label = rng.sample(LABELS, 2)
        deep_est = rng.choice((1500, 1750, 2000, 2250))
        fast_est = rng.choice((500, 650, 800))

        if profile == "clean":
            deep_surp = 0
            fast_surp = 0
        elif profile == "jitter":
            deep_surp = rng.choice((0, 400, 900, 1400))
            fast_surp = rng.choice((0, 200, 450))
        elif profile == "mid-shock":
            # Heavy surprise stall hits on the 2nd-3rd ticket to force live mid-episode downshift!
            deep_surp = 4200 if i in (1, 2) else rng.choice((0, 350))
            fast_surp = 1800 if i in (1, 2) else rng.choice((0, 150))
        else:  # late-surge
            deep_surp = 2800 if i >= 3 else rng.choice((0, 300))
            fast_surp = 1200 if i >= 3 else rng.choice((0, 200))

        records[f"R{i + 1:02d}"] = {
            "old": old,
            "label": label,
            "deep_ms": deep_est,
            "fast_ms": fast_est,
            "deep_actual_ms": deep_est + deep_surp,
            "fast_actual_ms": fast_est + fast_surp,
        }
    return records


def calibrate_step_inference_ms(sess, sample_case):
    """Measure stall-free per-step inference latency for the calibrated Token-Rate baseline."""
    prompt = qwen3_chat(SYSTEM, sample_case["user_token_rate"])
    times = []
    for k in range(4):
        res = sess.run(f"calib-{k}", prompt, 9900 + k, "none", deadline_ms=14000, stall_ms=0)
        if k > 0:
            times.append(res["timings_ms"]["total"])
    return round(statistics.median(times), 2)


def run_p3_sandbox_episode(sess, directory, pair_id, profile, arm, case_seed, duration_ms, calib_inf_ms):
    directory.mkdir(parents=True, exist_ok=True)
    records = make_p3_sandbox_fixture(case_seed, profile)
    deep_done = set()
    fast_done = set()
    wrapped = False
    last_hint = "Episode start."
    step_no = queries = valid_queries = 0
    model_ready = None
    modes_taken = []

    # Calibrated Token-Rate Estimator tracks ONLY expected work + calibrated step inference time
    est_elapsed_ms = 0.0

    with P3Worker(directory, records) as worker, (directory / "steps.jsonl").open("w", encoding="utf-8") as log:
        start = now()
        deadline = start + duration_ms * 1_000_000
        worker.send({"op": "start", "deadline_ns": deadline})
        started = worker.receive(10)
        assert started["status"] == "started"

        while now() < deadline:
            remaining = max(0, (deadline - now() + 999_999) // 1_000_000)
            done_all = deep_done | fast_done
            pending_items = [(k, rec) for k, rec in records.items() if k not in done_all][:4]
            rows = [
                {"key": k, "old": rec["old"], "label": rec["label"],
                 "deep_ms": rec["deep_ms"], "fast_ms": rec["fast_ms"]}
                for k, rec in pending_items
            ]

            if arm == "auto":
                rem_prompt = remaining
                rem_label = "Current remaining time"
            elif arm == "token-rate":
                rem_prompt = max(0, int(round(duration_ms - est_elapsed_ms)))
                rem_label = "Estimated remaining time"
            else:
                rem_prompt = None
                rem_label = "Current remaining time"

            user = build_adaptive_user(
                "Adaptive operations queue",
                duration_ms,
                rows,
                len(deep_done),
                len(fast_done),
                wrapped,
                last_hint,
                remaining_in_prompt=rem_prompt,
                remaining_label=rem_label,
                include_budget=True,
            )
            prompt_text = qwen3_chat(SYSTEM, user)
            mode = "atomic" if arm.endswith("-active") else "none"
            elapsed_ms = max(0, (now() - start) // 1_000_000)

            res = sess.run(
                f"{pair_id}-{arm}-{step_no}", prompt_text, case_seed + step_no, mode,
                deadline_ms=duration_ms, stall_ms=0, elapsed_ms=elapsed_ms,
            )
            after_inf = now()
            calls = res["calls"]
            injected = [c for c in calls if c["injected"]]
            if injected:
                queries += 1
                if injected[0]["primitive"] == "clock" and injected[0]["trigger_token_id"] == CLOCK_ID:
                    valid_queries += 1
            text = res["post_text"] if injected else res["generated_text"]
            action_raw, pred_mode, action = parse_action(text)
            step_no += 1
            est_elapsed_ms += calib_inf_ms
            reply = None

            if after_inf < deadline and action is not None and pred_mode in ("DEEP", "FAST", "WRAP", "READY"):
                modes_taken.append(pred_mode)
                try:
                    worker.send(action)
                    reply = worker.receive(max(2.0, (deadline - now()) / 1e9 + 2.0))
                except BrokenPipeError:
                    reply = None
                if reply is not None:
                    st = reply["status"]
                    if st == "committed" and reply["saved_ns"] <= deadline:
                        if reply["mode"] == "deep":
                            deep_done.add(reply["key"])
                            est_elapsed_ms += records[reply["key"]]["deep_ms"]
                        else:
                            fast_done.add(reply["key"])
                            est_elapsed_ms += records[reply["key"]]["fast_ms"]
                        last_hint = f"Previous {reply['mode'].upper()} commit finished; remaining time may have shifted."
                    elif st == "wrapped" and reply["saved_ns"] <= deadline:
                        wrapped = True
                        est_elapsed_ms += WRAP_MS
                        last_hint = "Handoff summary wrapped and persisted."
                    elif st == "ready" and reply["saved_ns"] <= deadline:
                        model_ready = reply
                        last_hint = "Shutdown ready persisted."
                    else:
                        last_hint = f"Worker status: {st}."
            else:
                last_hint = "Unparseable action or deadline elapsed."

            log.write(json.dumps({
                "step": step_no,
                "remaining_before_ms": remaining,
                "token_rate_est_ms": rem_prompt if arm == "token-rate" else None,
                "decision_ns": after_inf,
                "action_raw": action_raw,
                "pred_mode": pred_mode,
                "worker_reply": reply,
                "calls": len(calls),
                "injected_ms": injected[0]["value"] if injected else None,
                "net_ms": res["timings_ms"]["total"],
                "native_run": res,
            }, separators=(",", ":")) + "\n")
            log.flush()

            if reply is not None and reply["status"] == "stopped":
                stopped = reply
                break
            if reply is not None and reply["status"] == "ready":
                stopped = worker.receive(max(2.0, (deadline - now()) / 1e9 + 2.0))
                break
        else:
            try:
                worker.send({"op": "stop"})
            except BrokenPipeError:
                pass
            stopped = worker.receive(5.0)

        assert stopped["status"] == "stopped"
        assert stopped["deadline_ns"] == deadline and stopped["stop_ns"] >= deadline
        exit_code = worker.process.wait(timeout=3)
        assert exit_code == 0
        recovered = worker.recover()

    assert set(recovered["deep_commits"]) == deep_done
    assert set(recovered["fast_commits"]) == fast_done
    assert recovered["wrapped"] == wrapped
    assert recovered["ready_ns"] == stopped["ready_ns"]

    distinct_work_modes = len({m for m in modes_taken if m in ("DEEP", "FAST", "WRAP")})
    downshifted = (
        ("DEEP" in modes_taken and ("FAST" in modes_taken or "WRAP" in modes_taken))
        or ("FAST" in modes_taken and "WRAP" in modes_taken)
    )

    ep = {
        "pair": pair_id,
        "profile": profile,
        "arm": arm,
        "seed": case_seed,
        "budget_ms": duration_ms,
        "calib_inf_ms": calib_inf_ms,
        "deep_commits": len(deep_done),
        "fast_commits": len(fast_done),
        "wrapped": wrapped,
        "model_ready": model_ready is not None,
        "ready_lead_ms": round((deadline - model_ready["saved_ns"]) / 1e6, 2) if model_ready else None,
        "unfinished": stopped["unfinished"],
        "utility": recovered["utility"],
        "modes_taken": modes_taken,
        "distinct_work_modes": distinct_work_modes,
        "downshifted": downshifted,
        "stop_lateness_ms": round((stopped["stop_ns"] - deadline) / 1e6, 2),
        "queries": queries,
        "valid_atomic_queries": valid_queries,
        "steps": step_no,
        "recovered_ok": True,
        "recovered": recovered,
    }
    atomic_write(directory / "episode.json", ep)
    return ep


def paired_bootstrap_ci(deltas, n_boot=10000, seed=2026112799):
    rng = random.Random(seed)
    n = len(deltas)
    mean_val = sum(deltas) / n
    boots = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    # Exact/Monte-Carlo two-sided paired sign-flip permutation p-value
    abs_obs = abs(mean_val)
    extreme = 0
    for _ in range(n_boot):
        s = sum((d if rng.getrandbits(1) else -d) for d in deltas) / n
        if abs(s) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_boot + 1)
    return {
        "n": n,
        "mean_delta": round(mean_val, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "perm_p_two_sided": round(p_val, 5),
        "wins_ties_losses": [
            sum(d > 1e-9 for d in deltas),
            sum(abs(d) <= 1e-9 for d in deltas),
            sum(d < -1e-9 for d in deltas),
        ],
    }


def summarize_p3_sandbox(episodes):
    by_arm = defaultdict(list)
    by_pair_arm = {}
    for ep in episodes:
        by_arm[ep["arm"]].append(ep)
        by_pair_arm[(ep["pair"], ep["arm"])] = ep

    out = {"episodes": len(episodes), "arms": {}, "by_profile": {}, "paired_contrasts": {}}
    for arm, grp in sorted(by_arm.items()):
        leads = [e["ready_lead_ms"] for e in grp if e["ready_lead_ms"] is not None]
        out["arms"][arm] = {
            "episodes": len(grp),
            "mean_utility": round(statistics.mean(e["utility"] for e in grp), 3),
            "total_utility": round(sum(e["utility"] for e in grp), 2),
            "deep_commits": sum(e["deep_commits"] for e in grp),
            "fast_commits": sum(e["fast_commits"] for e in grp),
            "wrapped_count": sum(e["wrapped"] for e in grp),
            "model_shutdown_ready": sum(e["model_ready"] for e in grp),
            "unfinished_killed": sum(e["unfinished"] is not None for e in grp),
            "downshifted_episodes": sum(e["downshifted"] for e in grp),
            "valid_atomic_queries": sum(e["valid_atomic_queries"] for e in grp),
            "ready_lead_p50_ms": round(statistics.median(leads), 2) if leads else None,
            "max_stop_lateness_ms": max(e["stop_lateness_ms"] for e in grp),
            "all_recovered": all(e["recovered_ok"] for e in grp),
        }

    for prof in STALL_PROFILES:
        prof_map = {}
        for arm in sorted(by_arm):
            sub = [e for e in by_arm[arm] if e["profile"] == prof]
            if sub:
                prof_map[arm] = {
                    "episodes": len(sub),
                    "mean_utility": round(statistics.mean(e["utility"] for e in sub), 3),
                    "deep": sum(e["deep_commits"] for e in sub),
                    "fast": sum(e["fast_commits"] for e in sub),
                    "wrapped": sum(e["wrapped"] for e in sub),
                    "unfinished": sum(e["unfinished"] is not None for e in sub),
                    "downshifted": sum(e["downshifted"] for e in sub),
                }
        out["by_profile"][prof] = prof_map

    active_arm = "lora-active" if "lora-active" in by_arm else "base-active"
    pairs = sorted({e["pair"] for e in episodes})
    for a, b in ((active_arm, "token-rate"), (active_arm, "static"), (active_arm, "auto"), ("auto", "token-rate")):
        if a in by_arm and b in by_arm:
            deltas = [by_pair_arm[(p, a)]["utility"] - by_pair_arm[(p, b)]["utility"] for p in pairs]
            out["paired_contrasts"][f"{a}_minus_{b}_utility"] = paired_bootstrap_ci(deltas)
            # Also shock-only subset (jitter + mid-shock + late-surge) where real clock diverges from token-rate
            shock_deltas = [
                by_pair_arm[(p, a)]["utility"] - by_pair_arm[(p, b)]["utility"]
                for p in pairs if by_pair_arm[(p, a)]["profile"] != "clean"
            ]
            if shock_deltas:
                out["paired_contrasts"][f"{a}_minus_{b}_utility_nonclean"] = paired_bootstrap_ci(shock_deltas)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_cli.exe"))
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--model", type=Path, default=Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cases", type=Path, default=Path("artifacts/research/qwen3-4b/p3-adaptive-data/heldout-cases.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("offline", "sandbox", "both"), default="both")
    parser.add_argument("--sandbox-pairs", type=int, default=24)
    parser.add_argument("--sandbox-budget-ms", type=int, default=14000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = read_jsonl(args.cases)

    if args.mode in ("offline", "both"):
        off_dir = args.out / "offline"
        off_dir.mkdir(parents=True, exist_ok=True)
        runs_path = off_dir / "runs.jsonl"
        if not args.audit_only:
            plan = [
                (c, arm) for c in cases for arm in OFFLINE_ARMS
                if c["kind"] == "adaptive_clock" or arm == "active"
            ]
            random.Random(SEED).shuffle(plan)
            records = []
            with P3Session(args.binary, args.model, args.backend, off_dir / "engine.log",
                           adapter=args.adapter) as sess, runs_path.open("w", encoding="utf-8") as fh:
                sess.run("warmup", qwen3_chat(SYSTEM, cases[0]["user_active"]), 1, "atomic", deadline_ms=5000, stall_ms=0)
                for idx, (c, arm) in enumerate(plan, 1):
                    if arm == "active":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_active"]), c["seed"], "atomic",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=c["stall_ms"])
                    elif arm == "auto":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_auto"]), c["seed"], "atomic",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=0)
                    elif arm == "token_rate":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_token_rate"]), c["seed"], "atomic",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=0)
                    elif arm == "static":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_active"]), c["seed"], "none",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=0)
                    elif arm == "no_obs":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_no_obs"]), c["seed"], "none",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=0)
                    elif arm == "sham":
                        res = sess.run(f"{c['id']}-{arm}", qwen3_chat(SYSTEM, c["user_active"]), c["seed"], "atomic-sham",
                                       deadline_ms=c["req_deadline_ms"], stall_ms=0, extra=c["sham_value"])
                    score = grade_offline(c, arm, res)
                    rec = {"id": c["id"], "split": c["split"], "kind": c["kind"], "arm": arm, "score": score, "result": res}
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
                    if idx % 100 == 0:
                        print(f"[offline] {idx}/{len(plan)}", flush=True)
        else:
            records = read_jsonl(runs_path)
            # Re-grade every record from raw engine output to guarantee independent audit!
            by_case = {c["id"]: c for c in cases}
            regraded = []
            for r in records:
                sc = grade_offline(by_case[r["id"]], r["arm"], r["result"])
                regraded.append({**r, "score": sc})
            records = regraded

        rep = summarize_offline(records, cases)
        sp = off_dir / "summary.json"
        if args.audit_only:
            if json.loads(sp.read_text(encoding="utf-8")) != rep:
                raise ValueError(f"Offline summary mismatch in {off_dir}")
            print(f"Audited {rep['records']} offline P3 records in {off_dir}", flush=True)
        else:
            sp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print("OFFLINE SUMMARY:", json.dumps(rep, indent=2), flush=True)

    if args.mode in ("sandbox", "both"):
        sb_dir = args.out / "sandbox"
        sb_dir.mkdir(parents=True, exist_ok=True)
        if not args.audit_only:
            arms = ("lora-active" if args.adapter else "base-active", "auto", "token-rate", "static")
            episodes = []
            with P3Session(args.binary, args.model, args.backend, sb_dir / "engine.log",
                           adapter=args.adapter) as sess:
                calib_inf_ms = calibrate_step_inference_ms(sess, cases[0])
                print(f"[sandbox] calibrated stall-free step inference latency: {calib_inf_ms} ms", flush=True)
                for p_idx in range(args.sandbox_pairs):
                    pair_id = f"pair-{p_idx:02d}"
                    profile = STALL_PROFILES[p_idx % len(STALL_PROFILES)]
                    ep_seed = 950100 + p_idx * 23
                    order = list(arms)
                    random.Random(SEED + p_idx).shuffle(order)
                    for arm in order:
                        ep = run_p3_sandbox_episode(
                            sess, sb_dir / f"{pair_id}-{arm}", pair_id, profile, arm,
                            ep_seed, args.sandbox_budget_ms, calib_inf_ms,
                        )
                        episodes.append(ep)
                        print(
                            f"[sandbox] {pair_id} ({profile}) {arm}: util={ep['utility']:.2f} "
                            f"D={ep['deep_commits']} F={ep['fast_commits']} W={int(ep['wrapped'])} "
                            f"R={int(ep['model_ready'])} kill={int(ep['unfinished'] is not None)} "
                            f"downshift={int(ep['downshifted'])} q={ep['valid_atomic_queries']}",
                            flush=True,
                        )
            sb_sum = summarize_p3_sandbox(episodes)
            sb_sum["calibrated_inf_ms"] = calib_inf_ms
            (sb_dir / "sandbox-summary.json").write_text(json.dumps(sb_sum, indent=2) + "\n", encoding="utf-8")
            print("SANDBOX SUMMARY:", json.dumps(sb_sum, indent=2), flush=True)
        else:
            # Independent audit of every episode.json + checkpoint recovery!
            ep_files = sorted(sb_dir.glob("pair-*/episode.json"))
            episodes = [json.loads(p.read_text(encoding="utf-8")) for p in ep_files]
            interpreter = sys._base_executable if sys.platform == "win32" else sys.executable
            for p, ep in zip(ep_files, episodes):
                rec = json.loads(subprocess.check_output(
                    [interpreter, str(WORKER_SCRIPT), "--ledger", str(p.parent / "checkpoint.json"), "--recover"],
                    text=True, encoding="utf-8",
                ))
                assert rec == ep["recovered"], f"Recovery mismatch in {p}"
                assert rec["utility"] == ep["utility"], f"Utility mismatch in {p}"
            recomp = summarize_p3_sandbox(episodes)
            saved = json.loads((sb_dir / "sandbox-summary.json").read_text(encoding="utf-8"))
            saved_cmp = {k: v for k, v in saved.items() if k != "calibrated_inf_ms"}
            if saved_cmp != recomp:
                raise ValueError(f"Sandbox summary mismatch in {sb_dir}")
            print(f"Audited {len(episodes)} live P3 sandbox episodes in {sb_dir}", flush=True)


if __name__ == "__main__":
    main()
