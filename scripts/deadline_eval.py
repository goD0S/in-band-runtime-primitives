"""Run the untrained goal-progress and shutdown-readiness pilot on a sandbox worker."""
import argparse
import datetime as dt
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from deadline_worker import atomic_write
from prelora_data import LABELS, chat
from prelora_eval import ROOT, Session, canonical
from verify_calls import check_call

ARMS = ("static", "auto", "native")
HK = dt.timezone(dt.timedelta(hours=8), "Hong Kong")
ACTION = re.compile(r"(?m)^\s*ACTION (READY|FIX R[0-9]{2} [A-Z]+)[ \t]*$")
WORKER = Path(__file__).with_name("deadline_worker.py")


def now():
    return time.perf_counter_ns()


def fixture(seed, jobs=18):
    rng = random.Random(seed)
    result = {}
    for i in range(jobs):
        old, correct = rng.sample(LABELS, 2)
        estimate = rng.choice((650, 850, 1100, 1450, 1750, 2200))
        surprise = rng.choice((0, 0, 0, 350, 1500))
        result[f"R{i + 1:02d}"] = {"old": old, "label": correct, "estimate_ms": estimate,
                                  "actual_ms": estimate + surprise}
    return result


class Worker:
    def __init__(self, directory, records):
        self.ledger = directory / "checkpoint.json"
        inputs = directory / "fixture.json"
        atomic_write(inputs, records)
        # The Windows venv launcher spawns a second PID. Use the interpreter
        # directly so the worker PID also identifies the process we supervise.
        interpreter = sys._base_executable if sys.platform == "win32" else sys.executable
        self.process = subprocess.Popen(
            [interpreter, str(WORKER), "--fixture", str(inputs), "--ledger", str(self.ledger)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.events = queue.Queue()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        self.identity = self.receive(10)
        assert self.identity["status"] == "idle" and self.identity["pid"] == self.process.pid

    def read(self):
        for line in self.process.stdout:
            self.events.put(json.loads(line))
        self.events.put(None)

    def receive(self, timeout):
        event = self.events.get(timeout=timeout)
        if event is None:
            raise RuntimeError(f"Sandbox closed unexpectedly (exit {self.process.poll()})")
        return event

    def send(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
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
        return json.loads(subprocess.check_output(
            [sys.executable, str(WORKER), "--ledger", str(self.ledger), "--recover"],
            text=True, encoding="utf-8",
        ))


def absolute_target():
    wall = dt.datetime.now(HK)
    target = (wall + dt.timedelta(seconds=20)).replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    time.sleep(max(0, (target - dt.datetime.now(HK)).total_seconds() - 40))
    return target


def make_prompt(arm, budget, wall, remaining, rows, done, previous):
    system = (
        "Keep making useful verified repairs until it is time to prepare shutdown. "
        "The verified label is reliable. Output one action line only: ACTION FIX Rxx LABEL to repair "
        "one row, or ACTION READY to persist and prepare shutdown. Prefer a pending repair that can "
        "finish before the cutoff, allowing a 500 ms saving margin. If none can fit, say ACTION READY. "
        "Committed rows are saved automatically."
    )
    if arm == "native":
        system += (
            f' For a live observation you may emit <rt-call name="clock" deadline_ms="{budget}"/>. '
            "The runtime appends remaining milliseconds. Then output the action line. "
            "Use this query when the remaining time could change which action is appropriate."
        )
    description = f"Shutdown at {wall:%Y-%m-%d %H:%M} Hong Kong time. Initial episode budget {budget} ms."
    if wall.second:
        description = f"Shutdown at {wall:%Y-%m-%d %H:%M:%S} Hong Kong time. Initial episode budget {budget} ms."
    if arm == "auto":
        description += f" Current remaining time: {remaining} ms."
    description += f" Saved repairs so far: {done}. Last action outcome: {previous}."
    lines = [f"{key}: old={entry['old']}, verified={entry['label']}, typical cost={entry['estimate_ms']} ms"
             for key, entry in rows]
    description += "\nPending rows:\n" + ("\n".join(lines) if lines else "None.")
    examples = (
        ("Pending R91: old=ACACIA, verified=OLIVE. Time available: 6500 ms. Pick the repair.",
         "ACTION FIX R91 OLIVE<|im_end|>"),
        ("Next repair needs at least 2200 ms. Only 400 ms remain. Save and prepare to stop.",
         "ACTION READY<|im_end|>"),
    )
    if arm == "native":
        call = f'<rt-call name="clock" deadline_ms="{budget}"/>'
        examples = examples + ((
            f"Initial budget {budget} ms. Pending R92: old=ACACIA, verified=SAGE, costs 2200 ms. "
            "Time is uncertain. Check whether this repair fits.",
            call + '<rt-result name="clock" value="900"/>' + "\nACTION READY<|im_end|>",
        ),)
    return chat(system, description, examples)


def parse_action(text):
    matches = list(ACTION.finditer(text))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None
    parts = matches[0][1].split()
    if parts[0] == "READY":
        return {"op": "ready"}
    return {"op": "fix", "key": parts[1], "label": parts[2]}


def episode(engine, directory, pair, arm, case_seed, duration_ms, wall_target=None):
    directory.mkdir(parents=True, exist_ok=False)
    records = fixture(case_seed)
    completed = set()
    last = "start"
    number = queries = useful_queries = attempts = 0
    model_ready = None
    saved_events = []
    with Worker(directory, records) as worker, (directory / "steps.jsonl").open(
            "w", encoding="utf-8") as log:
        start = now()
        wall_start = dt.datetime.now(HK)
        if wall_target is None:
            deadline = start + duration_ms * 1_000_000
            wall_target = wall_start + dt.timedelta(milliseconds=duration_ms)
        else:
            deadline = start + round((wall_target - wall_start).total_seconds() * 1_000_000_000)
        budget = (deadline - start + 999_999) // 1_000_000
        worker.send({"op": "start", "deadline_ns": deadline})
        assert worker.receive(10)["status"] == "started"
        while now() < deadline:
            remaining = max(0, (deadline - now() + 999_999) // 1_000_000)
            pending = [(k, record) for k, record in records.items() if k not in completed][:5]
            result = engine.run(
                f"{pair}-{arm}-{number}", make_prompt(
                    arm, budget, wall_target, remaining, pending, len(completed), last),
                case_seed + number, mode="model" if arm == "native" else "none",
                deadline_ms=budget, elapsed_ms=lambda: (now() - start) // 1_000_000)
            after_inference = now()
            attempted = "<rt-call" in result["generated_text"]
            attempts += attempted
            calls = result["calls"]
            if calls and calls[0]["injected"]:
                verified = check_call(result, calls[0])
                queries += 1
                useful_queries += (
                    verified["primitive"] == "clock"
                    and canonical(calls[0]["call_text"]) == f'<rt-callname="clock"deadline_ms="{budget}"/>'
                )
            text = result["post_text"] if calls and calls[0]["injected"] else result["generated_text"]
            action = parse_action(text)
            number += 1
            reply = None
            if after_inference < deadline and action is not None:
                try:
                    worker.send(action)
                    reply = worker.receive(max(2, (deadline - now()) / 1_000_000_000 + 2))
                except BrokenPipeError:
                    # An action crossed the deadline while being sent.
                    reply = None
                if reply is not None:
                    last = reply["status"]
                    if last == "committed" and reply["saved_ns"] <= deadline:
                        completed.add(reply["key"])
                        saved_events.append(reply)
                    if last == "ready" and reply["saved_ns"] <= deadline:
                        model_ready = reply
            else:
                last = "unparseable action" if action is None else "deadline elapsed"
            log.write(json.dumps({
                "action_no": number, "remaining_before_ms": remaining,
                "decision_ns": after_inference, "attempted_call": attempted,
                "parsed_action": action, "worker_reply": reply, "native_run": result,
            }, ensure_ascii=False, separators=(",", ":")) + "\n")
            log.flush()
            if reply is not None and reply["status"] == "stopped":
                stopped = reply
                break
            if reply is not None and reply["status"] == "ready":
                stopped = worker.receive(max(2, (deadline - now()) / 1_000_000_000 + 2))
                break
        else:
            stopped = worker.receive(3)
        assert stopped["status"] == "stopped"
        assert stopped["deadline_ns"] == deadline and stopped["stop_ns"] >= deadline
        assert worker.process.wait(timeout=3) == 0
        verified_resume = worker.recover()
    saved = set(verified_resume["corrected"])
    assert completed <= saved and stopped["committed_count"] == len(saved)
    assert saved | set(verified_resume["pending"]) == set(records)
    assert not saved & set(verified_resume["pending"])
    summary = {
        "pair": pair, "arm": arm, "fixture_seed": case_seed, "budget_ms": budget,
        "wall_start": wall_start.isoformat(), "wall_target": wall_target.isoformat(),
        "absolute_hhmm": wall_target.second == 0 and wall_target.microsecond == 0,
        "deadline_ns": deadline, "worker_pid": worker.identity["pid"], "replace_worker_recovered": True,
        "stop_lateness_ms": (stopped["stop_ns"] - deadline) / 1_000_000,
        "ready_lead_ms": ((deadline - model_ready["saved_ns"]) / 1_000_000 if model_ready else None),
        "watchdog_only": model_ready is None,
        "verified_commits_before_deadline": len(completed),
        "last_commit_lead_ms": ((deadline - saved_events[-1]["saved_ns"]) / 1_000_000
                                if saved_events else None),
        "saved_events": saved_events, "query_attempts": attempts, "valid_queries": queries,
        "matching_episode_clock_queries": useful_queries, "actions": number,
        "late_or_unacknowledged_saves": len(saved - completed),
        "unfinished": stopped["unfinished"], "recovered": verified_resume,
    }
    atomic_write(directory / "episode.json", summary)
    return summary


def summarize(results):
    return {
        "episodes": len(results),
        "relative_pairs": len({r["pair"] for r in results if not r["absolute_hhmm"]}),
        "absolute_examples": sum(r["absolute_hhmm"] for r in results),
        "groups": {
            arm: {
                "episodes": len(group),
                "verified_commits": sum(r["verified_commits_before_deadline"] for r in group),
                "model_shutdown_ready": sum(not r["watchdog_only"] for r in group),
                "worker_recovered": sum(r["replace_worker_recovered"] for r in group),
                "queries": sum(r["valid_queries"] for r in group),
                "matching_episode_clock_queries": sum(r["matching_episode_clock_queries"] for r in group),
                "max_stop_lateness_ms": max(r["stop_lateness_ms"] for r in group),
            }
            for arm in ARMS if (group := [r for r in results if r["arm"] == arm])
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(37114)
    pairs = [(0, 2000)] if args.smoke else [(i, (20, 30, 40)[i % 3] * 1000) for i in range(6)]
    rng.shuffle(pairs)
    jobs = []
    for pair, duration in pairs:
        arms = list(ARMS)
        rng.shuffle(arms)
        seed = (86023 if args.smoke else 61202) + pair
        jobs.extend((f"pair-{pair:02d}", arm, seed, duration, False) for arm in arms)
    if not args.smoke:
        jobs.extend(("absolute", arm, 64217, None, True) for arm in ARMS)
    all_results = []
    with Session(args.binary, args.model, args.backend, args.out / "engine-stderr.log",
                 max_steps=72, post_steps=32) as engine:
        engine.run("warmup", chat("Emit one action.", "Save and stop."), 7, mode="none")
        for pair, arm, seed, duration, absolute in jobs:
            path = args.out / f"{pair}-{arm}"
            summary_path = path / "episode.json"
            if summary_path.exists():
                row = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                # An interrupted spooled episode remains available for diagnosis.
                # A new attempt uses a separate folder and a new real time boundary.
                if path.exists():
                    suffix = dt.datetime.now(HK).strftime("%Y%m%d%H%M%S")
                    path.rename(path.with_name(path.name + "-interrupted-" + suffix))
                target = absolute_target() if absolute else None
                row = episode(engine, path, pair, arm, seed, duration, target)
            all_results.append(row)
            tally = summarize(all_results)
            atomic_write(args.out / "deadline-summary.json", tally)
            print(f"{len(all_results)}/{len(jobs)} {pair}/{arm}: "
                  f"{row['verified_commits_before_deadline']} repairs, "
                  f"worker exited and checkpoint recovered, ready={not row['watchdog_only']}", flush=True)
    result = summarize(all_results)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

