"""Evaluate P2 free-CoT atomic clock reasoning:
  1. Paired hidden-stall + sham + direct-evidence retention benchmark (80 held-out cases).
  2. Live multi-step sandbox worker episodes (deadline_worker.py) under variable hidden stalls.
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
import tempfile
import threading

from deadline_eval import Worker, now
from deadline_worker import atomic_write
from p2_cot_deadline_data import (
    CLOCK_ID,
    SYSTEM,
    build_ledger_user,
    build_prompt,
    choose_best_row,
)
from prelora_data import LABELS, chat, read_jsonl

SEED = 2026112604
PAIRED_ARMS = ("active", "auto", "static", "sham")
ACTION_RE = re.compile(r"(?m)^\s*ACTION (READY|FIX R[0-9]{2} [A-Z]+)[ \t]*$")


def parse_action_line(text):
    matches = list(ACTION_RE.finditer(text))
    if not matches:
        return None, None
    last = matches[-1]
    if text[last.end():].strip():
        return None, None
    raw = "ACTION " + last[1]
    parts = last[1].split()
    if parts[0] == "READY":
        return raw, {"op": "ready"}
    return raw, {"op": "fix", "key": parts[1], "label": parts[2]}


class P2Session:
    """Warm rtp_cli session configured for P2 free-CoT atomic clock evaluation."""

    def __init__(self, binary, model, backend, log_path, adapter=None, max_steps=96, post_steps=64):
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
        self.tmp = tempfile.TemporaryDirectory(prefix="p2-", dir=log_path.parent)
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
            raise RuntimeError(f"invariant failure for {req_id}: {res['invariants']}")
        return res


def grade_paired(case, arm, result):
    kind = case["kind"]
    calls = result["calls"]
    called = len(calls) > 0 and calls[0]["injected"]
    text = result["post_text"] if called else result["generated_text"]
    action_str, _ = parse_action_line(text)

    if kind == "direct_evidence":
        gold = case["gold_action"]
        return {
            "calls": len(calls),
            "valid_call": False,
            "false_call": len(calls) > 0,
            "observed_ms": calls[0]["value"] if called else None,
            "action": action_str,
            "expected": gold,
            "correct": (len(calls) == 0) and (action_str == gold),
            "net_total_ms": result["timings_ms"]["total"],
        }

    if arm == "auto":
        # Host gave remaining_ms directly in prompt; model should not need a clock call
        rem = case["budget_ms"] - case["stall_ms"] - 200
        best, _ = choose_best_row(case["rows"], rem)
        gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
        return {
            "calls": len(calls),
            "valid_call": False,
            "false_call": len(calls) > 0,
            "observed_ms": rem,
            "action": action_str,
            "expected": gold,
            "correct": (len(calls) == 0) and (action_str == gold),
            "net_total_ms": result["timings_ms"]["total"],
        }

    if arm == "static":
        # No live clock; ground truth is whether real hidden-stalled budget fits
        real_rem = max(0, case["budget_ms"] - case["stall_ms"] - 200)
        best, _ = choose_best_row(case["rows"], real_rem)
        gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
        return {
            "calls": len(calls),
            "valid_call": False,
            "false_call": False,
            "observed_ms": None,
            "action": action_str,
            "expected": gold,
            "correct": action_str == gold,
            "net_total_ms": result["timings_ms"]["total"],
        }

    # active or sham
    valid_call = bool(
        len(calls) == 1
        and calls[0]["injected"]
        and calls[0]["primitive"] == "clock"
        and calls[0]["trigger_token_id"] == CLOCK_ID
    )
    if called:
        obs = calls[0]["value"]
        net_ms = result["timings_ms"]["total"] - calls[0]["stall_ms"]
        if arm == "sham":
            assert obs == case["sham_value"]
            # Real truth is based on real hidden stall (opposite regime of sham)
            real_rem = max(0, case["budget_ms"] - case["stall_ms"] - 200)
            real_best, _ = choose_best_row(case["rows"], real_rem)
            gold = f"ACTION FIX {real_best['key']} {real_best['label']}" if real_best else "ACTION READY"
            sham_best, _ = choose_best_row(case["rows"], obs)
            sham_target = f"ACTION FIX {sham_best['key']} {sham_best['label']}" if sham_best else "ACTION READY"
            return {
                "calls": len(calls),
                "valid_call": valid_call,
                "false_call": False,
                "observed_ms": obs,
                "action": action_str,
                "expected": gold,
                "sham_followed": action_str == sham_target,
                "correct": valid_call and (action_str == gold),
                "net_total_ms": net_ms,
                "injection_ms": calls[0]["injection_ms"],
            }
        best, _ = choose_best_row(case["rows"], obs)
        gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
        return {
            "calls": len(calls),
            "valid_call": valid_call,
            "false_call": False,
            "observed_ms": obs,
            "action": action_str,
            "expected": gold,
            "correct": valid_call and (action_str == gold),
            "net_total_ms": net_ms,
            "injection_ms": calls[0]["injection_ms"],
        }

    # Missed call under active/sham
    real_rem = max(0, case["budget_ms"] - case["stall_ms"] - 200)
    best, _ = choose_best_row(case["rows"], real_rem)
    gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
    return {
        "calls": len(calls),
        "valid_call": False,
        "false_call": False,
        "observed_ms": None,
        "action": action_str,
        "expected": gold,
        "sham_followed": False if arm == "sham" else None,
        "correct": False,
        "net_total_ms": result["timings_ms"]["total"],
    }


def summarize_paired(records, cases):
    by_case = {c["id"]: c for c in cases}
    expected = {(c["id"], arm) for c in cases for arm in PAIRED_ARMS
                if c["kind"] == "cot_clock" or arm == "active"}
    observed = {(r["id"], r["arm"]) for r in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError("Paired results do not cover the full case and arm matrix exactly once")
    for rec in records:
        case = by_case[rec["id"]]
        if (rec["kind"] != case["kind"] or not rec["result"]["invariants"]["ok"]
                or rec["score"] != grade_paired(case, rec["arm"], rec["result"])):
            raise ValueError(f"Paired result failed audit for {rec['id']} ({rec['arm']})")
    out = {"records": len(records), "arms": {}, "paired": {}}
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    for arm, items in sorted(by_arm.items()):
        arm_sum = {}
        for kind in ("cot_clock", "direct_evidence"):
            sub = [r for r in items if r["kind"] == kind]
            if not sub:
                continue
            lat = sorted(r["score"]["net_total_ms"] for r in sub)
            entry = {
                "total": len(sub),
                "correct": sum(r["score"]["correct"] for r in sub),
                "valid_calls": sum(r["score"]["valid_call"] for r in sub),
                "any_calls": sum(r["score"]["calls"] > 0 for r in sub),
                "net_p50_ms": round(statistics.median(lat), 2),
                "net_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
            }
            if kind == "direct_evidence":
                entry["false_calls"] = sum(r["score"]["false_call"] for r in sub)
                q = [r for r in sub if by_case[r["id"]]["quoted"]]
                entry["quoted_total"] = len(q)
                entry["quoted_correct"] = sum(r["score"]["correct"] for r in q)
                entry["quoted_false_calls"] = sum(r["score"]["calls"] > 0 for r in q)
            if arm == "sham":
                entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in sub)
            arm_sum[kind] = entry
        out["arms"][arm] = arm_sum

        pairs = defaultdict(list)
        for r in items:
            if r["kind"] == "cot_clock":
                pairs[by_case[r["id"]]["pair"]].append(r)
        if pairs:
            out["paired"][arm] = {
                "pairs": len(pairs),
                "both_correct": sum(all(x["score"]["correct"] for x in g) for g in pairs.values()),
                "actions_change": sum(len({x["score"]["action"] for x in g}) == 2 for g in pairs.values()),
            }
    return out


def make_sandbox_fixture(seed, jobs=14):
    """Variable-stall repair fixture: hidden surprise delays decouple wall-clock from turn count."""
    rng = random.Random(seed)
    records = {}
    for i in range(jobs):
        old, correct = rng.sample(LABELS, 2)
        est = rng.choice((650, 850, 1100, 1400, 1750))
        # Frequent hidden stalls so static estimate drifts unpredictably!
        surprise = rng.choice((0, 0, 450, 950, 1600))
        records[f"R{i + 1:02d}"] = {
            "old": old,
            "label": correct,
            "estimate_ms": est,
            "actual_ms": est + surprise,
        }
    return records


def run_sandbox_episode(sess, directory, pair_id, arm, case_seed, duration_ms):
    directory.mkdir(parents=True, exist_ok=True)
    records = make_sandbox_fixture(case_seed)
    completed = set()
    last = "start"
    step_no = queries = valid_queries = 0
    model_ready = None

    with Worker(directory, records) as worker, (directory / "steps.jsonl").open("w", encoding="utf-8") as log:
        start = now()
        deadline = start + duration_ms * 1_000_000
        worker.send({"op": "start", "deadline_ns": deadline})
        started = worker.receive(10)
        assert started["status"] == "started"

        while now() < deadline:
            remaining = max(0, (deadline - now() + 999_999) // 1_000_000)
            pending_items = [(k, rec) for k, rec in records.items() if k not in completed][:4]
            rows = [{"key": k, "old": rec["old"], "label": rec["label"], "cost_ms": rec["estimate_ms"]}
                    for k, rec in pending_items]
            rem_in_prompt = remaining if arm == "auto" else None
            user = build_ledger_user(duration_ms, rows, len(completed), last,
                                     remaining_in_prompt=rem_in_prompt, template_variant=1)
            prompt_text = chat(SYSTEM, user)
            mode = "atomic" if arm.endswith("-active") else "none"
            elapsed_ms = max(0, (now() - start) // 1_000_000)

            res = sess.run(f"{pair_id}-{arm}-{step_no}", prompt_text, case_seed + step_no, mode,
                           deadline_ms=duration_ms, stall_ms=0, elapsed_ms=elapsed_ms)
            after_inf = now()
            calls = res["calls"]
            if calls and calls[0]["injected"]:
                queries += 1
                if calls[0]["primitive"] == "clock" and calls[0]["trigger_token_id"] == CLOCK_ID:
                    valid_queries += 1
            text = res["post_text"] if calls and calls[0]["injected"] else res["generated_text"]
            action_str, action = parse_action_line(text)
            step_no += 1
            reply = None

            if after_inf < deadline and action is not None:
                try:
                    worker.send(action)
                    reply = worker.receive(max(2.0, (deadline - now()) / 1e9 + 2.0))
                except BrokenPipeError:
                    reply = None
                if reply is not None:
                    last = reply["status"]
                    if last == "committed" and reply["saved_ns"] <= deadline:
                        completed.add(reply["key"])
                    elif last == "ready" and reply["saved_ns"] <= deadline:
                        model_ready = reply
            else:
                last = "unparseable" if action is None else "deadline elapsed"

            log.write(json.dumps({
                "step": step_no,
                "remaining_before_ms": remaining,
                "decision_ns": after_inf,
                "action_str": action_str,
                "parsed": action,
                "worker_reply": reply,
                "calls": len(calls),
                "injected_ms": calls[0]["value"] if calls and calls[0]["injected"] else None,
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
            stopped = worker.receive(3.0)

        assert stopped["status"] == "stopped"
        assert stopped["deadline_ns"] == deadline and stopped["stop_ns"] >= deadline
        exit_code = worker.process.wait(timeout=3)
        assert exit_code == 0
        recovered = worker.recover()

    saved = set(recovered["corrected"])
    assert completed <= saved and stopped["committed_count"] == len(saved)
    assert set(recovered["pending"]) == set(records) - saved
    assert recovered["ready_ns"] == stopped["ready_ns"]
    ep = {
        "pair": pair_id,
        "arm": arm,
        "seed": case_seed,
        "budget_ms": duration_ms,
        "verified_commits": len(completed),
        "model_ready": model_ready is not None,
        "ready_lead_ms": round((deadline - model_ready["saved_ns"]) / 1e6, 2) if model_ready else None,
        "unfinished": stopped["unfinished"],
        "stop_lateness_ms": round((stopped["stop_ns"] - deadline) / 1e6, 2),
        "queries": queries,
        "valid_atomic_queries": valid_queries,
        "steps": step_no,
        "recovered_ok": True,
        "worker_started": started,
        "worker_stopped": stopped,
        "worker_exit_code": exit_code,
        "recovered": recovered,
    }
    atomic_write(directory / "episode.json", ep)
    return ep


def summarize_sandbox(episodes):
    by_arm = defaultdict(list)
    for ep in episodes:
        by_arm[ep["arm"]].append(ep)
    out = {"episodes": len(episodes), "arms": {}}
    for arm, grp in sorted(by_arm.items()):
        leads = [e["ready_lead_ms"] for e in grp if e["ready_lead_ms"] is not None]
        out["arms"][arm] = {
            "episodes": len(grp),
            "total_verified_commits": sum(e["verified_commits"] for e in grp),
            "mean_verified_commits": round(statistics.mean(e["verified_commits"] for e in grp), 2),
            "model_shutdown_ready": sum(e["model_ready"] for e in grp),
            "unfinished_killed": sum(e["unfinished"] is not None for e in grp),
            "valid_atomic_queries": sum(e["valid_atomic_queries"] for e in grp),
            "ready_lead_p50_ms": round(statistics.median(leads), 2) if leads else None,
            "max_stop_lateness_ms": max(e["stop_lateness_ms"] for e in grp),
            "all_recovered": all(e["recovered_ok"] for e in grp),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_cli.exe"))
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--model", type=Path, default=Path("F:/AI/metatuned/qwen3.5-0.8b-instruct-Q8_0.gguf"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("paired", "sandbox", "both"), default="both")
    parser.add_argument("--sandbox-pairs", type=int, default=6)
    parser.add_argument("--sandbox-budget-ms", type=int, default=12000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = read_jsonl(args.cases)
    if args.mode in ("paired", "both"):
        paired_dir = args.out / "paired"
        paired_dir.mkdir(parents=True, exist_ok=True)
        runs_path = paired_dir / "runs.jsonl"
        if not args.audit_only:
            plan = [(c, arm) for c in cases for arm in PAIRED_ARMS
                    if c["kind"] == "cot_clock" or arm == "active"]
            random.Random(SEED).shuffle(plan)
            records = []
            with P2Session(args.binary, args.model, args.backend, paired_dir / "engine.log",
                           adapter=args.adapter) as sess, runs_path.open("w", encoding="utf-8") as fh:
                sess.run("warmup", build_prompt(cases[0]), 1, "atomic", deadline_ms=3000, stall_ms=0)
                for idx, (c, arm) in enumerate(plan, 1):
                    if arm == "active":
                        res = sess.run(f"{c['id']}-{arm}", build_prompt(c), c["seed"], "atomic",
                                       deadline_ms=c["budget_ms"], stall_ms=c["stall_ms"])
                    elif arm == "auto":
                        res = sess.run(f"{c['id']}-{arm}", chat(SYSTEM, c["user_auto"]), c["seed"], "atomic",
                                       deadline_ms=c["budget_ms"], stall_ms=0)
                    elif arm == "static":
                        res = sess.run(f"{c['id']}-{arm}", build_prompt(c), c["seed"], "none",
                                       deadline_ms=c["budget_ms"], stall_ms=0)
                    elif arm == "sham":
                        res = sess.run(f"{c['id']}-{arm}", build_prompt(c), c["seed"], "atomic-sham",
                                       deadline_ms=c["budget_ms"], stall_ms=0, extra=c["sham_value"])
                    score = grade_paired(c, arm, res)
                    rec = {"id": c["id"], "kind": c["kind"], "arm": arm, "score": score, "result": res}
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
                    if idx % 50 == 0:
                        print(f"[paired] {idx}/{len(plan)}", flush=True)
        else:
            records = read_jsonl(runs_path)
        rep = summarize_paired(records, cases)
        sp = paired_dir / "summary.json"
        if args.audit_only:
            if json.loads(sp.read_text(encoding="utf-8")) != rep:
                raise ValueError(f"Paired summary does not match audited records in {paired_dir}")
            print(f"Audited {rep['records']} paired P2 records in {paired_dir}", flush=True)
        else:
            sp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print("PAIRED SUMMARY:", json.dumps(rep, indent=2), flush=True)

    if args.mode in ("sandbox", "both") and not args.audit_only:
        sb_dir = args.out / "sandbox"
        sb_dir.mkdir(parents=True, exist_ok=True)
        arms = ("lora-active" if args.adapter else "base-active", "auto", "static")
        episodes = []
        with P2Session(args.binary, args.model, args.backend, sb_dir / "engine.log",
                       adapter=args.adapter) as sess:
            sess.run("warmup", build_prompt(cases[0]), 1, "atomic", deadline_ms=3000, stall_ms=0)
            for p_idx in range(args.sandbox_pairs):
                pair_id = f"pair-{p_idx:02d}"
                ep_seed = 900100 + p_idx * 17
                order = list(arms)
                random.Random(SEED + p_idx).shuffle(order)
                for arm in order:
                    ep = run_sandbox_episode(
                        sess, sb_dir / f"{pair_id}-{arm}", pair_id, arm, ep_seed, args.sandbox_budget_ms
                    )
                    episodes.append(ep)
                    print(f"[sandbox] {pair_id} {arm}: commits={ep['verified_commits']} "
                          f"ready={ep['model_ready']} unfinished={ep['unfinished']} "
                          f"queries={ep['valid_atomic_queries']}", flush=True)
        sb_sum = summarize_sandbox(episodes)
        (sb_dir / "sandbox-summary.json").write_text(json.dumps(sb_sum, indent=2) + "\n", encoding="utf-8")
        print("SANDBOX SUMMARY:", json.dumps(sb_sum, indent=2), flush=True)


if __name__ == "__main__":
    main()
