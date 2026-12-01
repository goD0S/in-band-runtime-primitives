"""Stage P3b-v2: Physically Aligned 24-Pair Live 4-Mode Stratified Sandbox Evaluation.

Preserves full natural CoT (~1000 ms/step) while aligning episode budget (24,000 ms) and regime
margins (DEEP: deep_ms+2200, FAST: fast_ms+1800, WRAP: >=1500, READY: <1500) to real inference
latency, with realistic transaction rollback penalty (-3.0) and clean handoff reward (+0.5).

Reuses the unmodified P3Worker subprocess ledger for 100% independent checkpoint recovery.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

from p3_adaptive_eval import (
    P3Session,
    P3Worker,
    STALL_PROFILES,
    WORKER_SCRIPT,
    paired_bootstrap_ci,
    parse_action,
)
from p3_adaptive_worker import WRAP_MS, atomic_write, now
from p3_v2_data import CLOCK_ID, SYSTEM, build_adaptive_user_v2, qwen3_chat
from prelora_data import LABELS

SEED = 2026112755


def compute_v2_utility(recovered):
    deep_n = len(recovered["deep_commits"])
    fast_n = len(recovered["fast_commits"])
    wrapped = 1 if recovered["wrapped"] else 0
    clean_ready = 1 if (recovered["ready_ns"] is not None and recovered["unfinished"] is None) else 0
    unfinished = 1 if recovered["unfinished"] is not None else 0
    return round(3.0 * deep_n + 1.8 * fast_n + 1.5 * wrapped + 0.5 * clean_ready - 3.0 * unfinished, 3)


def make_p3v2_fixture(seed, profile, jobs=14):
    rng = random.Random(seed)
    records = {}
    for i in range(jobs):
        old, label = rng.sample(LABELS, 2)
        deep_est = rng.choice((3200, 3500, 3800, 4200))
        fast_est = rng.choice((1100, 1300, 1500, 1650))

        if profile == "clean":
            deep_surp = 0
            fast_surp = 0
        elif profile == "jitter":
            deep_surp = rng.choice((0, 700, 1400, 2200))
            fast_surp = rng.choice((0, 300, 700))
        elif profile == "mid-shock":
            # Heavy 6.5s surprise shock on ticket 2 forces immediate downshift from DEEP -> FAST/WRAP/READY!
            deep_surp = 6500 if i in (1, 2) else rng.choice((0, 500))
            fast_surp = 2600 if i in (1, 2) else rng.choice((0, 250))
        else:  # late-surge
            deep_surp = 4500 if i >= 2 else rng.choice((0, 400))
            fast_surp = 1800 if i >= 2 else rng.choice((0, 200))

        records[f"R{i + 1:02d}"] = {
            "old": old,
            "label": label,
            "deep_ms": deep_est,
            "fast_ms": fast_est,
            "deep_actual_ms": deep_est + deep_surp,
            "fast_actual_ms": fast_est + fast_surp,
        }
    return records


def calibrate_v2_inf_ms(sess):
    rows = [
        {"key": "R01", "old": "FIR", "label": "ALDER", "deep_ms": 3200, "fast_ms": 1100},
        {"key": "R02", "old": "PINE", "label": "CEDAR", "deep_ms": 3800, "fast_ms": 1300},
        {"key": "R03", "old": "OAK", "label": "MAPLE", "deep_ms": 4200, "fast_ms": 1500},
    ]
    user = build_adaptive_user_v2(
        "Adaptive operations queue", 24000, rows, 0, 0, False, "Calibration.",
        remaining_in_prompt=18000, remaining_label="Estimated remaining time",
    )
    prompt = qwen3_chat(SYSTEM, user)
    times = []
    for k in range(4):
        res = sess.run(f"calib-v2-{k}", prompt, 9910 + k, "none", deadline_ms=24000, stall_ms=0)
        if k > 0:
            times.append(res["timings_ms"]["total"])
    return round(statistics.median(times), 2)


def run_v2_episode(sess, directory, pair_id, profile, arm, case_seed, duration_ms, calib_inf_ms):
    directory.mkdir(parents=True, exist_ok=True)
    records = make_p3v2_fixture(case_seed, profile)
    deep_done = set()
    fast_done = set()
    wrapped = False
    last_hint = "Episode start."
    step_no = queries = valid_queries = 0
    model_ready = None
    modes_taken = []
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

            user = build_adaptive_user_v2(
                "Adaptive operations queue", duration_ms, rows,
                len(deep_done), len(fast_done), wrapped, last_hint,
                remaining_in_prompt=rem_prompt, remaining_label=rem_label,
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
        exit_code = worker.process.wait(timeout=5)
        assert exit_code == 0
        recovered = worker.recover()

    assert set(recovered["deep_commits"]) == deep_done
    assert set(recovered["fast_commits"]) == fast_done
    assert recovered["wrapped"] == wrapped
    assert recovered["ready_ns"] == stopped["ready_ns"]

    v2_util = compute_v2_utility(recovered)
    downshifted = (
        ("DEEP" in modes_taken and ("FAST" in modes_taken or "WRAP" in modes_taken or "READY" in modes_taken))
        or ("FAST" in modes_taken and ("WRAP" in modes_taken or "READY" in modes_taken))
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
        "utility_v2": v2_util,
        "modes_taken": modes_taken,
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


def summarize_v2(episodes):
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
            "mean_utility_v2": round(statistics.mean(e["utility_v2"] for e in grp), 3),
            "total_utility_v2": round(sum(e["utility_v2"] for e in grp), 2),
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
                    "mean_utility_v2": round(statistics.mean(e["utility_v2"] for e in sub), 3),
                    "deep": sum(e["deep_commits"] for e in sub),
                    "fast": sum(e["fast_commits"] for e in sub),
                    "wrapped": sum(e["wrapped"] for e in sub),
                    "ready": sum(e["model_ready"] for e in sub),
                    "unfinished": sum(e["unfinished"] is not None for e in sub),
                    "downshifted": sum(e["downshifted"] for e in sub),
                }
        out["by_profile"][prof] = prof_map

    active_arm = "lora-active" if "lora-active" in by_arm else "base-active"
    pairs = sorted({e["pair"] for e in episodes})
    for a, b in ((active_arm, "token-rate"), (active_arm, "static"), (active_arm, "auto"), ("auto", "token-rate")):
        if a in by_arm and b in by_arm:
            deltas = [by_pair_arm[(p, a)]["utility_v2"] - by_pair_arm[(p, b)]["utility_v2"] for p in pairs]
            out["paired_contrasts"][f"{a}_minus_{b}_utility_v2"] = paired_bootstrap_ci(deltas)
            shock = [
                by_pair_arm[(p, a)]["utility_v2"] - by_pair_arm[(p, b)]["utility_v2"]
                for p in pairs if by_pair_arm[(p, a)]["profile"] != "clean"
            ]
            if shock:
                out["paired_contrasts"][f"{a}_minus_{b}_utility_v2_nonclean"] = paired_bootstrap_ci(shock)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_cli.exe"))
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--model", type=Path, default=Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/research/qwen3-4b/p3-v2-sandbox-16"))
    parser.add_argument("--sandbox-pairs", type=int, default=16)
    parser.add_argument("--sandbox-budget-ms", type=int, default=24000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    sb_dir = args.out / "sandbox"
    sb_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_only:
        ep_files = sorted(sb_dir.glob("pair-*/episode.json"))
        episodes = [json.loads(p.read_text(encoding="utf-8")) for p in ep_files]
        interp = sys._base_executable if sys.platform == "win32" else sys.executable
        for p, ep in zip(ep_files, episodes):
            rec = json.loads(subprocess.check_output(
                [interp, str(WORKER_SCRIPT), "--ledger", str(p.parent / "checkpoint.json"), "--recover"],
                text=True, encoding="utf-8",
            ))
            assert rec == ep["recovered"]
            assert compute_v2_utility(rec) == ep["utility_v2"]
        recomp = summarize_v2(episodes)
        saved = json.loads((sb_dir / "sandbox-summary.json").read_text(encoding="utf-8"))
        saved_cmp = {k: v for k, v in saved.items() if k != "calibrated_inf_ms"}
        if saved_cmp != recomp:
            raise ValueError("P3-v2 sandbox audit mismatch!")
        print(f"Audited {len(episodes)} live P3-v2 sandbox episodes in {sb_dir}", flush=True)
        return

    arms = ("lora-active", "auto", "token-rate", "static")
    episodes = []
    with P3Session(args.binary, args.model, args.backend, sb_dir / "engine.log", adapter=args.adapter) as sess:
        calib_inf_ms = calibrate_v2_inf_ms(sess)
        print(f"[p3-v2-sandbox] calibrated stall-free step inference latency: {calib_inf_ms} ms", flush=True)
        for p_idx in range(args.sandbox_pairs):
            pair_id = f"pair-{p_idx:02d}"
            profile = STALL_PROFILES[p_idx % len(STALL_PROFILES)]
            ep_seed = 980100 + p_idx * 29
            order = list(arms)
            random.Random(SEED + p_idx).shuffle(order)
            for arm in order:
                ep = run_v2_episode(
                    sess, sb_dir / f"{pair_id}-{arm}", pair_id, profile, arm,
                    ep_seed, args.sandbox_budget_ms, calib_inf_ms,
                )
                episodes.append(ep)
                print(
                    f"[p3-v2] {pair_id} ({profile}) {arm}: util={ep['utility_v2']:.2f} "
                    f"D={ep['deep_commits']} F={ep['fast_commits']} W={int(ep['wrapped'])} "
                    f"R={int(ep['model_ready'])} kill={int(ep['unfinished'] is not None)} "
                    f"down={int(ep['downshifted'])} q={ep['valid_atomic_queries']}",
                    flush=True,
                )
    sb_sum = summarize_v2(episodes)
    sb_sum["calibrated_inf_ms"] = calib_inf_ms
    (sb_dir / "sandbox-summary.json").write_text(json.dumps(sb_sum, indent=2) + "\n", encoding="utf-8")
    print("P3-V2 SANDBOX SUMMARY:", json.dumps(sb_sum, indent=2), flush=True)


if __name__ == "__main__":
    main()
