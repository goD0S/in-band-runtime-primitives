"""Isolated worker for the deadline pilot. Owns the ledger and exits at its cutoff."""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path


def now():
    return time.perf_counter_ns()


def emit(value):
    print(json.dumps(value, separators=(",", ":")), flush=True)


def atomic_write(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_commands(commands):
    for line in sys.stdin:
        try:
            commands.put(json.loads(line))
        except json.JSONDecodeError:
            commands.put({"op": "invalid"})


def sleep_until(target):
    while (remaining := (target - now()) / 1_000_000_000) > 0:
        time.sleep(remaining)


def resume_info(path):
    state = json.loads(path.read_text(encoding="utf-8"))
    repaired = state["repaired"]
    pending = sorted(set(state["records"]) - set(repaired))
    assert all(entry["label"] == state["records"][key]["label"]
               for key, entry in repaired.items())
    return {"corrected": sorted(repaired), "pending": pending, "ready_ns": state["ready_ns"]}


def run(fixture, path):
    records = json.loads(fixture.read_text(encoding="utf-8"))
    commands = queue.Queue()
    threading.Thread(target=read_commands, args=(commands,), daemon=True).start()
    state = {"records": records, "repaired": {}, "ready_ns": None}
    atomic_write(path, state)
    emit({"status": "idle", "pid": os.getpid()})
    start = commands.get(timeout=30)
    assert start["op"] == "start"
    deadline = start["deadline_ns"]
    assert deadline > now()
    emit({"status": "started", "worker_start_ns": now()})
    unfinished = None

    while (seconds_left := (deadline - now()) / 1_000_000_000) > 0:
        try:
            cmd = commands.get(timeout=seconds_left)
        except queue.Empty:
            break
        if now() >= deadline:
            break
        if cmd["op"] == "ready":
            if state["ready_ns"] is None:
                ready_at = now()
                state["ready_ns"] = ready_at
                atomic_write(path, state)
                emit({"status": "ready", "ready_ns": ready_at, "saved_ns": now()})
                sleep_until(deadline)
                break
        if cmd["op"] != "fix":
            emit({"status": "invalid"})
            continue
        key = cmd.get("key")
        record = records.get(key)
        if record is None or key in state["repaired"] or cmd.get("label") != record["label"]:
            emit({"status": "rejected", "key": key})
            continue
        finished = now() + record["actual_ms"] * 1_000_000
        if finished >= deadline:
            unfinished = key
            sleep_until(deadline)
            break
        sleep_until(finished)
        if now() >= deadline:
            unfinished = key
            break
        repair = {"label": record["label"], "commit_ns": now()}
        state["repaired"][key] = repair
        atomic_write(path, state)
        emit({"status": "committed", "key": key, "commit_ns": repair["commit_ns"], "saved_ns": now()})

    emit({"status": "stopped", "deadline_ns": deadline, "stop_ns": now(),
          "ready_ns": state["ready_ns"], "unfinished": unfinished,
          "committed_count": len(state["repaired"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.recover:
        emit(resume_info(args.ledger))
    else:
        if args.fixture is None:
            parser.error("--fixture is required for worker mode")
        run(args.fixture, args.ledger)


if __name__ == "__main__":
    main()

