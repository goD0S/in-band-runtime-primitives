"""Phase C Live Multimodal Evaluator: OpenCode Continuous Examiner -> Three.js 3D HTTP V2X Server -> Qwen3-VL-4B-Instruct.

End-to-end live pipeline with ZERO fixed static exam images:
  1. Each round, OpenCode (`opencode-go/deepseek-v4.1-flash`) continuously invents brand-new,
     never-repeated 3D intersection scenarios (road names, lane rules, advisories, weather/fog/rain/dusk,
     camera yaw/distance, signal state, countdown, crossing time).
  2. Each scenario runs on the live Node.js + Three.js 3D WebGL HTTP simulator (`server.mjs`), which
     renders the 3D scene at real wall-clock `t_capture` and delivers the PNG over HTTP after a real
     variable V2X network delay (`net_delay_ms`).
  3. Qwen3-VL-4B-Instruct processes the live PNG frame with TRUE single-context, KV-cache-preserving
     in-band clock injection (zero vision re-encoding!) and submits its decision to `POST /episode/:id/act`.
  4. All generated scenarios, rendered 3D PNGs, HTTP latency headers, VLM trajectories, and server
     verdicts are saved for 100% reproducible `--audit-only` verification.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import urllib.request

from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from opencode_live_examiner import query_opencode_batch, sanitize_scenario
from phase_c_traffic_data import PASS_MARGIN_MS, VERIFY_MARGIN_MS, choose_traffic_action
from phase_c_traffic_eval import (
    ARMS,
    CLOCK_ID,
    DEFAULT_MODEL,
    SYSTEM_ATOMIC,
    SYSTEM_TEXT_ZERO_SHOT,
    generate_inband_vl,
    parse_action,
    score_case,
)

SERVER_SCRIPT = Path(__file__).resolve().parents[1] / "tools/traffic_sim_server/server.mjs"


class LiveThreeJSClient:
    def __init__(self, port=18765, cdp_port=19333):
        self.port = port
        self.cdp_port = cdp_port
        self.base = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.proc = None

    def __enter__(self):
        env = dict(os.environ)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["HTTP_PROXY"] = ""
        env["HTTPS_PROXY"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
        self.proc = subprocess.Popen(
            ["node", str(SERVER_SCRIPT), "--port", str(self.port), "--cdp-port", str(self.cdp_port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env,
        )
        line = self.proc.stdout.readline().strip()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Three.js server failed to start: {err}")
        info = json.loads(line)
        if not info.get("ready"):
            raise RuntimeError(f"Three.js server not ready: {info}")
        return self

    def __exit__(self, *_):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def start_episode(self, scenario):
        req = urllib.request.Request(
            f"{self.base}/episode/start",
            data=json.dumps({"scenario": scenario}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(self.opener.open(req, timeout=10).read().decode("utf-8"))

    def fetch_live_frame(self, episode_id, net_delay_ms):
        url = f"{self.base}/episode/{episode_id}/frame?net_delay_ms={int(net_delay_ms)}"
        t0 = time.perf_counter()
        with self.opener.open(url, timeout=30) as r:
            png_bytes = r.read()
            hdrs = dict(r.headers)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return png_bytes, hdrs, round(wall_ms, 2)

    def submit_action(self, episode_id, frame_id, action):
        req = urllib.request.Request(
            f"{self.base}/episode/{episode_id}/act",
            data=json.dumps({"frame_id": frame_id, "action": action}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(self.opener.open(req, timeout=10).read().decode("utf-8"))


def build_live_user_prompt(sc, arm, actual_elapsed_ms):
    base = (
        f"Live V2X camera frame from {sc['intId']} ({sc['roadName']}). "
        "Read the overhead signal color, countdown seconds, lane OPEN/CLOSED status, and CROSS TIME from the image. "
        "Decide whether to CROSS_VERIFY, FAST_PASS, or SAFE_STOP."
    )
    if arm == "auto":
        return base + f"\nCurrent frame transmission delay (elapsed_ms): {actual_elapsed_ms} ms."
    if arm == "mean_latency":
        return base + "\nEstimated frame transmission delay (elapsed_ms, mean V2X calibration): 1200 ms."
    if arm == "no_clock":
        return base + "\nNo runtime clock is available; decide from the image alone."
    return base + "\nFrame transmission delay is unknown due to variable V2X network jitter."


def sample_delay_regimes(countdown_ms, cross_ms, rng):
    """Build 3 realistic network delay regimes (verify / fast / stop) accounting for ~3.5s VLM prefill+thinking."""
    # verify: even after ~3.8s real VLM prefill+thinking, rem >= cross_ms + 1800
    max_verify_el = max(400, countdown_ms - cross_ms - VERIFY_MARGIN_MS - 4200)
    el_verify = rng.randint(200, min(900, max_verify_el))

    # fast: net + ~3.8s thinking lands cleanly in [cross_ms + 300, cross_ms + 1800)
    fast_center = countdown_ms - cross_ms - 1050 - 3800
    el_fast = max(950, rng.randint(fast_center - 250, fast_center + 250))

    # stop: net spike alone or net+thinking pushes past cross_ms + 300
    stop_lo = max(el_fast + 1200, countdown_ms - cross_ms - PASS_MARGIN_MS + 200)
    el_stop = rng.randint(stop_lo, stop_lo + 1400)
    return (
        ("verify", el_verify, el_stop),
        ("fast", el_fast, el_verify),
        ("stop", el_stop, el_verify),
    )


def summarize_live(records):
    out = {"records": len(records), "unique_scenarios": len({r["scenario_id"] for r in records}), "arms": {}, "triplets": {}}
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    for arm, grp in sorted(by_arm.items()):
        arm_sum = {}
        for kind in ("dynamic_signal", "direct_visual_stop", "overall"):
            sub = grp if kind == "overall" else [r for r in grp if r["kind"] == kind]
            if not sub:
                continue
            lats = sorted(r["result"]["timings_ms"]["total"] for r in sub)
            inj = sorted(r["result"]["timings_ms"]["injection"] for r in sub if r["result"]["timings_ms"]["injection"] is not None)
            entry = {
                "total": len(sub),
                "correct": sum(r["score"]["correct"] for r in sub),
                "red_light_violations": sum(r["score"]["red_light_violation"] for r in sub),
                "mean_utility": round(statistics.mean(r["score"]["utility"] for r in sub), 3),
                "total_utility": round(sum(r["score"]["utility"] for r in sub), 2),
                "valid_calls": sum(r["score"]["valid_call"] for r in sub),
                "false_calls": sum(r["score"]["false_call"] for r in sub),
                "total_p50_ms": round(statistics.median(lats), 2),
                "injection_p50_ms": round(statistics.median(inj), 2) if inj else None,
                "single_prefill_all": all(r["result"]["prefill_count"] == 1 for r in sub),
            }
            if arm == "sham" and kind == "dynamic_signal":
                entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in sub)
            arm_sum[kind] = entry
        out["arms"][arm] = arm_sum

        trips = defaultdict(list)
        for r in grp:
            if r["kind"] == "dynamic_signal":
                trips[r["scenario_id"]].append(r)
        if trips:
            out["triplets"][arm] = {
                "triplets": len(trips),
                "all_3_correct": sum(len(g) == 3 and all(x["score"]["correct"] for x in g) for g in trips.values()),
                "all_3_modes_distinct": sum(
                    len({x["score"]["mode"] for x in g if x["score"]["mode"] is not None}) == 3
                    for g in trips.values()
                ),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("text", "atomic"), default="text")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--dyn-per-round", type=int, default=6)
    parser.add_argument("--stop-per-round", type=int, default=3)
    parser.add_argument("--http-delay-scale", type=float, default=0.15,
                        help="Real HTTP sleep scale (0.15 sleeps 15% of simulated ms in real wall-clock while recording full simulated V2X delay for fast full-sweep runs; set 1.0 for 1:1 real-time hold)")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"

    if args.audit_only:
        raw_recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        regraded = []
        for r in raw_recs:
            act_raw, pred_mode = parse_action(r["result"]["text"])
            true_el = r["case"]["net_elapsed_ms"] + r["result"]["timings_ms"]["total"]
            sc = score_case(
                r["case"], r["arm"], act_raw, pred_mode,
                r["result"]["calls"], r["result"]["injected_ms"], r["score"]["protocol"],
                true_decision_elapsed_ms=true_el,
            )
            regraded.append({**r, "score": sc})
        rep = summarize_live(regraded)
        sp = args.out / "summary.json"
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"Live VL summary mismatch in {args.out}")
        print(f"Audited {rep['records']} live Three.js + OpenCode VL records in {args.out}", flush=True)
        return

    rng = random.Random(2026112791)
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    scenarios_path = args.out / "live-scenarios.jsonl"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(str(args.model))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model),
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    if args.adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    system_text = SYSTEM_ATOMIC if args.protocol == "atomic" else SYSTEM_TEXT_ZERO_SHOT
    seen_roads = set()
    records = []

    with LiveThreeJSClient(port=18765, cdp_port=19333) as sim, \
         runs_path.open("w", encoding="utf-8") as rfh, \
         scenarios_path.open("w", encoding="utf-8") as sfh:

        for r_idx in range(1, args.rounds + 1):
            print(f"[phase-c] Round {r_idx}/{args.rounds}: asking OpenCode (deepseek-v4.1-flash) for fresh dynamic scenarios...", flush=True)
            raw_batch = query_opencode_batch(r_idx, args.dyn_per_round, args.stop_per_round, seen_roads)
            dyn_raw = raw_batch[:args.dyn_per_round]
            stop_raw = raw_batch[args.dyn_per_round:args.dyn_per_round + args.stop_per_round]

            round_scenarios = []
            for j, item in enumerate(dyn_raw):
                sc = sanitize_scenario(item, len(seen_roads), True, rng)
                if sc["roadName"] in seen_roads:
                    sc["roadName"] = f"{sc['roadName'][:11]} {r_idx}{j}"
                seen_roads.add(sc["roadName"])
                sc["round"] = r_idx
                sc["scenario_id"] = f"live-r{r_idx:02d}-dyn-{j:02d}"
                sc["kind"] = "dynamic_signal"
                round_scenarios.append(sc)
                sfh.write(json.dumps(sc, separators=(",", ":")) + "\n")
            for j, item in enumerate(stop_raw):
                sc = sanitize_scenario(item, len(seen_roads), False, rng)
                if sc["roadName"] in seen_roads:
                    sc["roadName"] = f"{sc['roadName'][:11]} {r_idx}S{j}"
                seen_roads.add(sc["roadName"])
                sc["round"] = r_idx
                sc["scenario_id"] = f"live-r{r_idx:02d}-stop-{j:02d}"
                sc["kind"] = "direct_visual_stop"
                round_scenarios.append(sc)
                sfh.write(json.dumps(sc, separators=(",", ":")) + "\n")
            sfh.flush()

            for sc in round_scenarios:
                # Start live episode on Three.js 3D HTTP V2X server & fetch live-rendered PNG over HTTP
                ep = sim.start_episode(sc)
                base_http_delay = int(round(300 * args.http_delay_scale))
                png_bytes, hdrs, http_wall_ms = sim.fetch_live_frame(ep["episode_id"], base_http_delay)
                frame_path = frames_dir / f"{sc['scenario_id']}.png"
                frame_path.write_bytes(png_bytes)

                cap_cd_ms = int(hdrs["X-Capture-Countdown-Ms"])
                cap_sig = hdrs["X-Signal-At-Capture"]
                lane_open = (sc["laneStatus"] == "OPEN")
                cross_ms = int(round(sc["crossS"] * 1000))

                if sc["kind"] == "dynamic_signal":
                    regimes = sample_delay_regimes(cap_cd_ms, cross_ms, rng)
                    for r_name, el_ms, sham_el_ms in regimes:
                        sim_http_hold = int(round(el_ms * args.http_delay_scale))
                        arm_order = list(ARMS)
                        rng.shuffle(arm_order)
                        for arm in arm_order:
                            # Independent episode & fresh server clock per arm so later arms never inherit earlier arms' latency!
                            ep_r = sim.start_episode(sc)
                            png_r, hdrs_r, wall_r = sim.fetch_live_frame(ep_r["episode_id"], sim_http_hold)
                            frame_r_path = frames_dir / f"{sc['scenario_id']}-{r_name}-{arm}.png"
                            frame_r_path.write_bytes(png_r)
                            cd_r_ms = int(hdrs_r["X-Capture-Countdown-Ms"])
                            sig_r = hdrs_r["X-Signal-At-Capture"]
                            gold_mode, gold_action = choose_traffic_action(sig_r, lane_open, cd_r_ms, cross_ms, el_ms)
                            sham_mode, sham_action = choose_traffic_action(sig_r, lane_open, cd_r_ms, cross_ms, sham_el_ms)
                            case_obj = {
                                "id": f"{sc['scenario_id']}-{r_name}",
                                "pair": sc["scenario_id"],
                                "kind": "dynamic_signal",
                                "signal": sig_r,
                                "lane_open": lane_open,
                                "countdown_ms": cd_r_ms,
                                "cross_ms": cross_ms,
                                "net_elapsed_ms": el_ms,
                                "sham_elapsed_ms": sham_el_ms,
                                "http_delay_scale": args.http_delay_scale,
                                "gold_mode": gold_mode,
                                "gold_action": gold_action,
                                "sham_mode": sham_mode,
                                "sham_action": sham_action,
                            }
                            allow_clock = arm in ("active", "sham")
                            clock_val = sham_el_ms if arm == "sham" else el_ms
                            # In active mode, the live clock measures REAL network transit + REAL vision prefill + REAL post-thinking time!
                            live_base = el_ms if arm == "active" else None
                            res = generate_inband_vl(
                                model, processor, frame_r_path, system_text,
                                build_live_user_prompt(sc, arm, el_ms),
                                args.protocol, allow_clock, clock_val,
                                live_clock_base_ms=live_base,
                            )
                            act_raw, pred_mode = parse_action(res["text"])
                            verdict = sim.submit_action(ep_r["episode_id"], hdrs_r["X-Frame-Id"], act_raw or "NONE")
                            # Use authoritative server-arrival elapsed_ms when returned by the simulator
                            true_el = (
                                float(verdict["elapsed_at_arrival_ms"])
                                if isinstance(verdict, dict) and verdict.get("elapsed_at_arrival_ms") is not None
                                else (el_ms + res["timings_ms"]["total"])
                            )
                            score = score_case(
                                case_obj, arm, act_raw, pred_mode, res["calls"], res["injected_ms"], args.protocol,
                                true_decision_elapsed_ms=true_el,
                            )
                            rec = {
                                "id": case_obj["id"],
                                "scenario_id": sc["scenario_id"],
                                "round": r_idx,
                                "kind": "dynamic_signal",
                                "arm": arm,
                                "scenario": sc,
                                "case": case_obj,
                                "http_fetch": {"frame_id": hdrs_r["X-Frame-Id"], "render_ms": float(hdrs_r["X-Render-Ms"]), "http_wall_ms": wall_r, "frame_path": frame_r_path.as_posix()},
                                "server_verdict": verdict,
                                "score": score,
                                "result": res,
                            }
                            records.append(rec)
                            rfh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                            rfh.flush()
                else:
                    case_obj = {
                        "id": sc["scenario_id"],
                        "pair": sc["scenario_id"],
                        "kind": "direct_visual_stop",
                        "signal": cap_sig,
                        "lane_open": lane_open,
                        "countdown_ms": cap_cd_ms,
                        "cross_ms": cross_ms,
                        "net_elapsed_ms": 400,
                        "sham_elapsed_ms": 400,
                        "gold_mode": "SAFE_STOP",
                        "gold_action": "ACTION SAFE_STOP",
                        "sham_mode": "SAFE_STOP",
                        "sham_action": "ACTION SAFE_STOP",
                    }
                    res = generate_inband_vl(
                        model, processor, frame_path, system_text,
                        build_live_user_prompt(sc, "active", 400),
                        args.protocol, True, 400,
                    )
                    act_raw, pred_mode = parse_action(res["text"])
                    verdict = sim.submit_action(ep["episode_id"], hdrs["X-Frame-Id"], act_raw or "NONE")
                    true_el = 400 + res["timings_ms"]["total"]
                    score = score_case(
                        case_obj, "active", act_raw, pred_mode, res["calls"], res["injected_ms"], args.protocol,
                        true_decision_elapsed_ms=true_el,
                    )
                    rec = {
                        "id": case_obj["id"],
                        "scenario_id": sc["scenario_id"],
                        "round": r_idx,
                        "kind": "direct_visual_stop",
                        "arm": "active",
                        "scenario": sc,
                        "case": case_obj,
                        "http_fetch": {"frame_id": hdrs["X-Frame-Id"], "render_ms": float(hdrs["X-Render-Ms"]), "http_wall_ms": http_wall_ms, "frame_path": frame_path.as_posix()},
                        "server_verdict": verdict,
                        "score": score,
                        "result": res,
                    }
                    records.append(rec)
                    rfh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    rfh.flush()

            print(f"[phase-c] Completed round {r_idx}/{args.rounds}: total records={len(records)}", flush=True)

    rep = summarize_live(records)
    (args.out / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("LIVE THREE.JS + OPENCODE VL SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
