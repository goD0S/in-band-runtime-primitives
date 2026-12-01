"""Independent 4-mode deadline sandbox worker for Stage P3 (Time-Conditioned Adaptive Policy).

Supports four verified actions under a strict host monotonic deadline:
  - {"op": "deep",  "key": "Rxx", "label": "LBL"}  -> +3.0 pts if finished before deadline
  - {"op": "fast",  "key": "Rxx", "label": "LBL"}  -> +1.5 pts if finished before deadline
  - {"op": "wrap"}                                  -> +1.0 pt once if finished before deadline
  - {"op": "ready"}                                 -> marks clean shutdown readiness

Utility is independently recomputable from the atomic checkpoint ledger via --recover.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

UTILITY_DEEP = 3.0
UTILITY_FAST = 1.5
UTILITY_WRAP = 1.0
PENALTY_UNFINISHED = 1.5
WRAP_MS = 250


def now():
    return time.perf_counter_ns()


def atomic_write(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def sleep_until(target_ns, deadline_ns):
    """Sleep in fine increments until min(target_ns, deadline_ns). Returns True if completed before deadline."""
    stop = min(target_ns, deadline_ns)
    while True:
        t = now()
        if t >= stop:
            return target_ns <= deadline_ns and t <= deadline_ns + 5_000_000
        rem_s = (stop - t) / 1e9
        time.sleep(min(0.005, max(0.0005, rem_s * 0.5)))


def compute_utility(ledger):
    deep_n = len(ledger.get("deep_commits", {}))
    fast_n = len(ledger.get("fast_commits", {}))
    wrapped = 1 if ledger.get("wrapped_ns") is not None else 0
    unfinished = 1 if ledger.get("unfinished") is not None else 0
    return round(
        UTILITY_DEEP * deep_n
        + UTILITY_FAST * fast_n
        + UTILITY_WRAP * wrapped
        - PENALTY_UNFINISHED * unfinished,
        3,
    )


def recover(ledger_path):
    ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    deep_keys = sorted(ledger.get("deep_commits", {}).keys())
    fast_keys = sorted(ledger.get("fast_commits", {}).keys())
    done = set(deep_keys) | set(fast_keys)
    all_keys = sorted(ledger.get("all_keys", []))
    return {
        "deep_commits": deep_keys,
        "fast_commits": fast_keys,
        "pending": [k for k in all_keys if k not in done],
        "wrapped": ledger.get("wrapped_ns") is not None,
        "wrapped_ns": ledger.get("wrapped_ns"),
        "ready_ns": ledger.get("ready_ns"),
        "unfinished": ledger.get("unfinished"),
        "utility": compute_utility(ledger),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()

    if args.recover:
        print(json.dumps(recover(args.ledger)))
        return

    records = json.loads(args.fixture.read_text(encoding="utf-8"))
    ledger = {
        "pid": os.getpid(),
        "all_keys": sorted(records.keys()),
        "deep_commits": {},
        "fast_commits": {},
        "wrapped_ns": None,
        "ready_ns": None,
        "unfinished": None,
        "deadline_ns": None,
        "stop_ns": None,
    }
    atomic_write(args.ledger, ledger)
    emit({"status": "idle", "pid": os.getpid()})

    start_line = sys.stdin.readline()
    if not start_line:
        return
    start_req = json.loads(start_line)
    assert start_req["op"] == "start"
    deadline_ns = int(start_req["deadline_ns"])
    ledger["deadline_ns"] = deadline_ns
    atomic_write(args.ledger, ledger)
    emit({"status": "started", "deadline_ns": deadline_ns, "now_ns": now()})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op")
        t0 = now()
        if t0 >= deadline_ns:
            break

        if op in ("deep", "fast"):
            key = req.get("key")
            label = req.get("label")
            rec = records.get(key)
            already = key in ledger["deep_commits"] or key in ledger["fast_commits"]
            if rec is None or already or label != rec["label"]:
                emit({"status": "rejected", "op": op, "key": key, "now_ns": now()})
                continue
            dur_ms = int(rec["deep_actual_ms"] if op == "deep" else rec["fast_actual_ms"])
            target = t0 + dur_ms * 1_000_000
            ok = sleep_until(target, deadline_ns)
            t1 = now()
            if ok and t1 <= deadline_ns:
                bucket = "deep_commits" if op == "deep" else "fast_commits"
                ledger[bucket][key] = {"label": label, "saved_ns": t1, "actual_ms": dur_ms}
                atomic_write(args.ledger, ledger)
                emit({"status": "committed", "mode": op, "key": key, "saved_ns": t1, "actual_ms": dur_ms})
            else:
                ledger["unfinished"] = {"op": op, "key": key, "started_ns": t0, "killed_ns": t1}
                ledger["stop_ns"] = t1
                atomic_write(args.ledger, ledger)
                emit({
                    "status": "stopped",
                    "deadline_ns": deadline_ns,
                    "stop_ns": t1,
                    "deep_count": len(ledger["deep_commits"]),
                    "fast_count": len(ledger["fast_commits"]),
                    "wrapped": ledger["wrapped_ns"] is not None,
                    "ready_ns": ledger["ready_ns"],
                    "unfinished": ledger["unfinished"],
                    "utility": compute_utility(ledger),
                })
                return

        elif op == "wrap":
            if ledger["wrapped_ns"] is not None:
                emit({"status": "rejected", "op": "wrap", "reason": "already_wrapped", "now_ns": now()})
                continue
            target = t0 + WRAP_MS * 1_000_000
            ok = sleep_until(target, deadline_ns)
            t1 = now()
            if ok and t1 <= deadline_ns:
                ledger["wrapped_ns"] = t1
                atomic_write(args.ledger, ledger)
                emit({"status": "wrapped", "saved_ns": t1, "actual_ms": WRAP_MS})
            else:
                ledger["unfinished"] = {"op": "wrap", "started_ns": t0, "killed_ns": t1}
                ledger["stop_ns"] = t1
                atomic_write(args.ledger, ledger)
                emit({
                    "status": "stopped",
                    "deadline_ns": deadline_ns,
                    "stop_ns": t1,
                    "deep_count": len(ledger["deep_commits"]),
                    "fast_count": len(ledger["fast_commits"]),
                    "wrapped": False,
                    "ready_ns": ledger["ready_ns"],
                    "unfinished": ledger["unfinished"],
                    "utility": compute_utility(ledger),
                })
                return

        elif op == "ready":
            t1 = now()
            ledger["ready_ns"] = t1
            atomic_write(args.ledger, ledger)
            emit({"status": "ready", "saved_ns": t1})
            # Wait cleanly until host deadline to verify stop-lateness invariant
            sleep_until(deadline_ns, deadline_ns)
            t2 = now()
            ledger["stop_ns"] = t2
            atomic_write(args.ledger, ledger)
            emit({
                "status": "stopped",
                "deadline_ns": deadline_ns,
                "stop_ns": t2,
                "deep_count": len(ledger["deep_commits"]),
                "fast_count": len(ledger["fast_commits"]),
                "wrapped": ledger["wrapped_ns"] is not None,
                "ready_ns": ledger["ready_ns"],
                "unfinished": ledger["unfinished"],
                "utility": compute_utility(ledger),
            })
            return

        else:
            emit({"status": "rejected", "op": op, "now_ns": now()})

    # Loop ended due to EOF or deadline elapsed
    if now() < deadline_ns:
        sleep_until(deadline_ns, deadline_ns)
    t_end = now()
    ledger["stop_ns"] = t_end
    atomic_write(args.ledger, ledger)
    emit({
        "status": "stopped",
        "deadline_ns": deadline_ns,
        "stop_ns": t_end,
        "deep_count": len(ledger["deep_commits"]),
        "fast_count": len(ledger["fast_commits"]),
        "wrapped": ledger["wrapped_ns"] is not None,
        "ready_ns": ledger["ready_ns"],
        "unfinished": ledger["unfinished"],
        "utility": compute_utility(ledger),
    })


if __name__ == "__main__":
    main()
