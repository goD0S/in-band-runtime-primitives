"""Independent statistical audit for Phase B1 (160-task 4-domain OOD transfer) and Phase B2 (24-pair sandbox)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

WORKER_SCRIPT = Path(__file__).with_name("deadline_worker.py")


def paired_stats(deltas, n_boot=10000, seed=2026112788):
    rng = random.Random(seed)
    n = len(deltas)
    mean_v = sum(deltas) / n
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    abs_obs = abs(mean_v)
    ext = 0
    for _ in range(n_boot):
        s = sum((d if rng.getrandbits(1) else -d) for d in deltas) / n
        if abs(s) >= abs_obs - 1e-12:
            ext += 1
    p_val = (ext + 1) / (n_boot + 1)
    return {
        "n": n,
        "mean_delta": round(mean_v, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "perm_p_two_sided": round(p_val, 5),
        "wins_ties_losses": [
            sum(d > 1e-9 for d in deltas),
            sum(abs(d) <= 1e-9 for d in deltas),
            sum(d < -1e-9 for d in deltas),
        ],
    }


def audit_b2(qlora_dir, base_dir, out_path):
    interp = sys._base_executable if sys.platform == "win32" else sys.executable

    def load_and_verify(root_dir):
        sb = Path(root_dir) / "sandbox"
        ep_files = sorted(sb.glob("pair-*/episode.json"))
        eps = []
        for p in ep_files:
            ep = json.loads(p.read_text(encoding="utf-8"))
            ledger_path = p.parent / "checkpoint.json"
            rec = json.loads(subprocess.check_output(
                [interp, str(WORKER_SCRIPT), "--ledger", str(ledger_path), "--recover"],
                text=True, encoding="utf-8",
            ))
            assert rec == ep["recovered"], f"Recovery mismatch in {p}"
            assert ep["recovered_ok"] is True and ep["worker_exit_code"] == 0
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            stopped = ep["worker_stopped"]
            deadline_ns = stopped["deadline_ns"]
            assert stopped["status"] == "stopped" and stopped["stop_ns"] >= deadline_ns
            assert stopped["committed_count"] == len(rec["corrected"]), f"Checkpoint count mismatch in {p}"
            steps = [json.loads(line) for line in (p.parent / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(steps) == ep["steps"], f"Steps mismatch in {p}"
            acknowledgements = {}
            for st in steps:
                assert st["native_run"]["invariants"]["ok"] is True, f"Invariant failure in {p}"
                reply = st["worker_reply"]
                if reply is None or reply["status"] != "committed":
                    continue
                key = reply["key"]
                assert key not in acknowledgements and key in ledger["repaired"], f"Unexpected commit in {p}"
                assert ledger["repaired"][key]["commit_ns"] == reply["commit_ns"] <= reply["saved_ns"], (
                    f"Commit acknowledgement mismatch in {p}"
                )
                acknowledgements[key] = reply["saved_ns"]
            assert set(acknowledgements) == set(rec["corrected"]), f"Incomplete acknowledgement history in {p}"
            # A repair can be recovered even when its durable write finished after the cutoff.
            verified = sum(saved_ns <= deadline_ns for saved_ns in acknowledgements.values())
            assert verified == ep["verified_commits"], f"Verified commit count mismatch in {p}"
            eps.append(ep)
        return eps

    q_eps = load_and_verify(qlora_dir)
    b_eps = load_and_verify(base_dir)
    assert len(q_eps) == 72 and len(b_eps) == 72, f"Expected 72+72 episodes, got {len(q_eps)}+{len(b_eps)}"

    q_map = {(e["pair"], e["arm"]): e for e in q_eps}
    b_map = {(e["pair"], e["arm"]): e for e in b_eps}
    pairs = sorted({e["pair"] for e in q_eps})
    assert len(pairs) == 24

    def summarize(eps):
        by_arm = defaultdict(list)
        for e in eps:
            by_arm[e["arm"]].append(e)
        res = {}
        for arm, grp in sorted(by_arm.items()):
            leads = [e["ready_lead_ms"] for e in grp if e["ready_lead_ms"] is not None]
            res[arm] = {
                "episodes": len(grp),
                "total_verified_commits": sum(e["verified_commits"] for e in grp),
                "mean_verified_commits": round(statistics.mean(e["verified_commits"] for e in grp), 3),
                "std_verified_commits": round(statistics.stdev(e["verified_commits"] for e in grp), 3),
                "model_shutdown_ready": sum(e["model_ready"] for e in grp),
                "unfinished_killed": sum(e["unfinished"] is not None for e in grp),
                "valid_atomic_queries": sum(e["valid_atomic_queries"] for e in grp),
                "ready_lead_p50_ms": round(statistics.median(leads), 2) if leads else None,
                "max_stop_lateness_ms": max(e["stop_lateness_ms"] for e in grp),
                "all_recovered": all(e["recovered_ok"] for e in grp),
            }
        return res

    contrasts = {
        "qlora_active_minus_static": paired_stats([q_map[(p, "lora-active")]["verified_commits"] - q_map[(p, "static")]["verified_commits"] for p in pairs]),
        "qlora_active_minus_auto": paired_stats([q_map[(p, "lora-active")]["verified_commits"] - q_map[(p, "auto")]["verified_commits"] for p in pairs]),
        "qlora_auto_minus_static": paired_stats([q_map[(p, "auto")]["verified_commits"] - q_map[(p, "static")]["verified_commits"] for p in pairs]),
        "qlora_active_minus_base_active": paired_stats([q_map[(p, "lora-active")]["verified_commits"] - b_map[(p, "base-active")]["verified_commits"] for p in pairs]),
    }

    report = {
        "verified_episodes": len(q_eps) + len(b_eps),
        "all_invariants_ok": True,
        "all_recovered_ok": True,
        "recovered_after_cutoff": sum(len(e["recovered"]["corrected"]) - e["verified_commits"]
                                      for e in q_eps + b_eps),
        "qlora": summarize(q_eps),
        "base": summarize(b_eps),
        "paired_contrasts_commits": contrasts,
    }
    Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def audit_b1(fixture_path, qlora_dir, base_dir, out_path):
    fixtures = {json.loads(l)["id"]: json.loads(l) for l in Path(fixture_path).read_text(encoding="utf-8").splitlines() if l.strip()}

    def domain_of(tmpl_key):
        return tmpl_key.rsplit("-", 1)[0]

    def per_domain(eval_dir):
        runs = [json.loads(l) for l in (Path(eval_dir) / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        summary = json.loads((Path(eval_dir) / "summary.json").read_text(encoding="utf-8"))
        doms = defaultdict(lambda: defaultdict(lambda: {"tasks": 0, "correct": 0, "query": 0, "on_time": 0, "avoidable_query": 0}))
        for r in runs:
            if r["mode"] != "active":
                continue
            fx = fixtures[r["case"]]
            d = domain_of(fx["template_key"])
            for scope in ("all", fx["kind"]):
                cell = doms[d][scope]
                cell["tasks"] += 1
                cell["correct"] += int(r["correct"])
                cell["query"] += int(r["query"])
                cell["on_time"] += int(r["on_time"])
                cell["avoidable_query"] += int(r["avoidable_query"])
        return {
            "trials": summary["trials"],
            "modes_all": {m: summary["modes"][m]["all"] for m in ("active", "none", "early", "late", "sham", "oracle")},
            "active_by_kind": {k: summary["modes"]["active"][k] for k in ("opening", "after_work", "evidence")},
            "contrasts": summary["contrasts"],
            "active_by_domain": {d: dict(v) for d, v in sorted(doms.items())},
            "schedule_slips": summary.get("schedule_slips"),
            "label_shifts": summary.get("label_shifts"),
            "same_query_position_under_sham": summary.get("same_query_position_under_sham"),
        }

    report = {
        "tasks": len(fixtures),
        "qlora": per_domain(qlora_dir),
        "base": per_domain(base_dir),
    }
    Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p2 = sub.add_parser("b2")
    p2.add_argument("--qlora", required=True)
    p2.add_argument("--base", required=True)
    p2.add_argument("--out", required=True)

    p1 = sub.add_parser("b1")
    p1.add_argument("--fixtures", required=True)
    p1.add_argument("--qlora", required=True)
    p1.add_argument("--base", required=True)
    p1.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "b2":
        audit_b2(args.qlora, args.base, args.out)
    else:
        audit_b1(args.fixtures, args.qlora, args.base, args.out)


if __name__ == "__main__":
    main()
