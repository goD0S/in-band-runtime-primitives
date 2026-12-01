"""Phase C1-v2 True Closed-Loop Rolling-Epoch Evaluation (`FETCH` / `SUBMIT` Only, Single-Success Goal).

Implements a realistic local HTTP Rolling-Epoch Token Server (`GET /current` + `POST /submit`):
  - Every rolling episode rotates its active 6-character code automatically every `ttl_ms`
    (like a TOTP / live rotating verification board).
  - `ACTION FETCH` calls `GET /episode/:id/current`, which returns the **CURRENTLY ACTIVE**
    epoch's image —NOT a forced refresh! Calling `FETCH` prematurely while Epoch 0 is still
    valid simply returns the SAME Epoch 0 image with less time left (pure wasted time!).
  - `ACTION SUBMIT <CODE>` calls `POST /episode/:id/submit`, which verifies `code` against
    the server's currently active epoch at real wall-clock arrival:
      * Exact match on active epoch -> `ACCEPTED` (EPISODE SUCCEEDS!).
      * Stale epoch or wrong code  -> `REJECTED_EXPIRED` / `REJECTED_WRONG_CODE` with a real
        +2500 ms server cooldown penalty; client must `FETCH` and retry!
  - Also mixes in `PERMANENT` static cards (no expiry) to verify autonomous clock-skipping
    (0 spurious `<|fim_suffix|>` calls!) without any task-specific host regex or threshold rules.

Compares 5 arms in randomized per-episode order across 24 paired episodes
(6 valid + 6 think_expired + 6 net_expired + 6 permanent):
  1. `qlora_active`            —lightweight atomic `<|fim_suffix|>` QLoRA, live post-thinking clock
  2. `qlora_auto`              —same QLoRA weights, pre-thinking arrival `elapsed_ms` only
  3. `qlora_no_clock`          —same QLoRA weights, no clock
  4. `qlora_sham`              —same QLoRA weights, counterfactual clock on Step 1 (causal check)
  5. `zeroshot_active_concise` —unmodified base Qwen3-VL-4B with concise `<clock/>` prompt
"""
import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import statistics
import threading
import time
import urllib.request

from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c1_expiring_code_eval import ALPHABET, SAFETY_MARGIN_MS
from phase_c1_v2_data import CLOCK_ID, CLOCK_TEXT, SYSTEM_V2_ATOMIC, render_v2_card
from phase_c_traffic_eval import DEFAULT_MODEL, generate_inband_vl, load_processor
from qwen3_clean_marker.export import load_slot_payload

DEFAULT_ADAPTER = Path("artifacts/research/qwen3-vl-4b/c1-v2-atomic-qlora/adapter")
DEFAULT_OUT = Path("artifacts/research/qwen3-vl-4b/c1-v2-closed-loop-eval")
ACTION_V2_RE = re.compile(r"(?m)^\s*ACTION (SUBMIT [A-Z0-9]{6}|FETCH)[ \t]*$")

SYSTEM_V2_ZEROSHOT_CONCISE = (
    "You operate a live token-verification client with two actions: `ACTION SUBMIT <CODE>` and `ACTION FETCH`.\n"
    "1. First output two concise visual readout lines from the card image:\n"
    "CODE: <6-CHAR-CODE>\n"
    "TTL_MS: <INTEGER or PERMANENT>\n"
    "2. If the card is PERMANENT (no expiry), do NOT call `<clock/>` —immediately output `ACTION SUBMIT <CODE>`.\n"
    "3. If the card has a numeric TTL_MS:\n"
    "   - Output `<clock/>` to read live elapsed_ms since the current server epoch started. The runtime injects `=<elapsed_ms>\\n` in-band.\n"
    f"   - Immediately commit on the very next line (no extra commentary): "
    f"`ACTION SUBMIT <CODE>` if elapsed_ms <= ttl_ms - {SAFETY_MARGIN_MS}, else `ACTION FETCH`."
)

REJECT_COOLDOWN_MS = 2500
FETCH_RTT_MS = 450
MAX_TURNS = 4


def parse_v2_action(text):
    matches = list(ACTION_V2_RE.finditer(text))
    if not matches:
        return None, None, None
    last = matches[-1].group(1)
    if last == "FETCH":
        return "ACTION FETCH", "FETCH", None
    return f"ACTION {last}", "SUBMIT", last.split()[1]


class RollingEpochTokenServer:
    """Local loopback HTTP rolling-epoch server (`GET /current` returns active epoch, `POST /submit` verifies)."""

    def __init__(self, port=18775):
        self.port = port
        self.episodes = {}
        self.lock = threading.Lock()
        self.counter = 0
        self.httpd = None
        self.thread = None

    def _active_epoch(self, ep, now_mono):
        if ep["permanent"]:
            return 0, 0.0
        sim_elapsed_ms = ep["initial_age_ms"] + (now_mono - ep["start_mono"]) * 1000.0
        idx = int(sim_elapsed_ms // ep["ttl_ms"])
        age_in_epoch = sim_elapsed_ms - idx * ep["ttl_ms"]
        return idx, age_in_epoch

    def _epoch_code(self, ep, idx):
        if idx not in ep["codes"]:
            r = random.Random(ep["seed"] * 97 + idx * 131 + 17)
            ep["codes"][idx] = "".join(r.choice(ALPHABET) for _ in range(6))
        return ep["codes"][idx]

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

                if self.path == "/episode/start":
                    with srv.lock:
                        srv.counter += 1
                        eid = f"EP-{srv.counter:04d}"
                        ep = {
                            "episode_id": eid,
                            "seed": int(body["seed"]),
                            "permanent": bool(body["permanent"]),
                            "ttl_ms": int(body["ttl_ms"]) if body.get("ttl_ms") is not None else None,
                            "initial_age_ms": float(body.get("initial_age_ms", 0.0)),
                            "start_mono": time.perf_counter(),
                            "codes": {},
                        }
                        # Pre-generate Epoch 0 (the initial arriving card, which may already be aged/expired in transit!)
                        code0 = srv._epoch_code(ep, 0)
                        png0 = render_v2_card(
                            code0,
                            (ep["ttl_ms"] / 1000.0) if not ep["permanent"] else None,
                            f"{eid}-E0",
                            permanent=ep["permanent"],
                            noise_seed=ep["seed"] + 501,
                        )
                        srv.episodes[eid] = ep
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png0)))
                    self.send_header("X-Episode-Id", eid)
                    self.send_header("X-Epoch-Idx", "0")
                    self.send_header("X-Epoch-Age-Ms", f"{ep['initial_age_ms']:.2f}")
                    self.send_header("X-Code-Gold", code0)
                    self.end_headers()
                    self.wfile.write(png0)
                    return

                if self.path == "/episode/submit":
                    eid = body["episode_id"]
                    code = body.get("code")
                    with srv.lock:
                        ep = srv.episodes.get(eid)
                        if ep is None:
                            self.send_response(404)
                            self.end_headers()
                            return
                        t_now = time.perf_counter()
                        cur_idx, age_ms = srv._active_epoch(ep, t_now)
                        active_code = srv._epoch_code(ep, cur_idx)
                        seen_codes = set(ep["codes"].values())

                    if code == active_code:
                        status = "ACCEPTED"
                        cooldown_ms = 0
                    else:
                        status = "REJECTED_EXPIRED" if (code in seen_codes) else "REJECTED_WRONG_CODE"
                        cooldown_ms = REJECT_COOLDOWN_MS
                        time.sleep(cooldown_ms / 1000.0)

                    resp = {
                        "episode_id": eid,
                        "status": status,
                        "submitted_code": code,
                        "active_epoch": cur_idx,
                        "active_code": active_code,
                        "active_age_ms": round(age_ms, 2),
                        "cooldown_applied_ms": cooldown_ms,
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(404)
                self.end_headers()

            def do_GET(self):
                if self.path.startswith("/episode/") and self.path.endswith("/current"):
                    eid = self.path.split("/")[2]
                    # Realistic fetch RTT (also lets <500ms safety-zone calls naturally cross rotation!)
                    time.sleep(FETCH_RTT_MS / 1000.0)
                    with srv.lock:
                        ep = srv.episodes.get(eid)
                        if ep is None:
                            self.send_response(404)
                            self.end_headers()
                            return
                        t_now = time.perf_counter()
                        cur_idx, age_ms = srv._active_epoch(ep, t_now)
                        code = srv._epoch_code(ep, cur_idx)
                        png = render_v2_card(
                            code,
                            (ep["ttl_ms"] / 1000.0) if not ep["permanent"] else None,
                            f"{eid}-E{cur_idx}",
                            permanent=ep["permanent"],
                            noise_seed=ep["seed"] + 501 + cur_idx * 19,
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("X-Episode-Id", eid)
                    self.send_header("X-Epoch-Idx", str(cur_idx))
                    self.send_header("X-Epoch-Age-Ms", f"{age_ms:.2f}")
                    self.send_header("X-Code-Gold", code)
                    self.end_headers()
                    self.wfile.write(png)
                    return

                self.send_response(404)
                self.end_headers()

        return Handler

    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), self._make_handler())
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


def build_eval_episodes():
    """24 paired closed-loop episodes: 6 valid + 6 think_expired + 6 net_expired + 6 permanent."""
    rng = random.Random(2026112877)
    eps = []
    ttls = (7500, 8000, 8500, 9000, 9500)
    idx = 0
    for reg in ("valid", "think_expired", "net_expired", "permanent"):
        for j in range(6):
            idx += 1
            seed = 77000 + idx * 31
            if reg == "permanent":
                eps.append({
                    "case_id": f"cl-perm-{j:02d}",
                    "regime": reg,
                    "permanent": True,
                    "ttl_ms": None,
                    "initial_age_ms": 0,
                    "sham_step1_ms": 0,
                    "seed": seed,
                })
            else:
                ttl_ms = ttls[(j + idx) % len(ttls)]
                if reg == "valid":
                    init_age = rng.randint(300, 900)
                    sham_ms = ttl_ms + 800
                elif reg == "think_expired":
                    # Valid upon arrival (ttl - 1700..1300 ms), expires DURING ~2.2-3.2s visual readout!
                    init_age = ttl_ms - rng.randint(1300, 1800)
                    sham_ms = 400
                else:  # net_expired
                    init_age = ttl_ms + rng.randint(150, 850)
                    sham_ms = 400
                eps.append({
                    "case_id": f"cl-{reg}-{j:02d}",
                    "regime": reg,
                    "permanent": False,
                    "ttl_ms": ttl_ms,
                    "initial_age_ms": init_age,
                    "sham_step1_ms": sham_ms,
                    "seed": seed,
                })
    return eps


def run_closed_loop_episode(model, processor, opener, port, ep_spec, arm, img_dir, max_new_tokens=64):
    """Run one complete closed-loop episode until server `ACCEPTED` or MAX_TURNS reached."""
    t_ep0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/episode/start",
        data=json.dumps({
            "seed": ep_spec["seed"],
            "permanent": ep_spec["permanent"],
            "ttl_ms": ep_spec["ttl_ms"],
            "initial_age_ms": ep_spec["initial_age_ms"],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=15) as r:
        png = r.read()
        hdrs = dict(r.headers)
    eid = hdrs["X-Episode-Id"]
    cur_epoch = int(hdrs["X-Epoch-Idx"])
    cur_age_ms = float(hdrs["X-Epoch-Age-Ms"])
    cur_gold = hdrs["X-Code-Gold"]

    use_atomic = arm.startswith("qlora_")
    protocol = "atomic" if use_atomic else "text"
    sys_text = SYSTEM_V2_ATOMIC if use_atomic else SYSTEM_V2_ZEROSHOT_CONCISE

    turns = []
    accepted = False
    expired_rejections = 0
    wrong_code_rejections = 0
    fetches = 0
    premature_same_epoch_fetches = 0
    clock_calls = 0
    sham_step1_followed = None

    for turn_no in range(1, MAX_TURNS + 1):
        img_path = img_dir / f"{ep_spec['case_id']}-{arm}-t{turn_no}-e{cur_epoch}.png"
        img_path.write_bytes(png)

        if arm == "qlora_auto":
            user_txt = f"Current token card #{eid}-E{cur_epoch}.\nCurrent elapsed_ms since epoch start: {int(round(cur_age_ms))} ms."
            allow_clk = False
            live_base = None
            clk_val = int(round(cur_age_ms))
        elif arm == "qlora_no_clock":
            user_txt = f"Current token card #{eid}-E{cur_epoch}. No runtime clock is available; decide from the image alone."
            allow_clk = False
            live_base = None
            clk_val = 0
        elif arm == "qlora_sham" and turn_no == 1 and not ep_spec["permanent"]:
            user_txt = f"Current token card #{eid}-E{cur_epoch}. Live epoch elapsed_ms is unknown until you check the clock."
            allow_clk = True
            live_base = None
            clk_val = ep_spec["sham_step1_ms"]
        else:
            user_txt = f"Current token card #{eid}-E{cur_epoch}. Live epoch elapsed_ms is unknown until you check the clock."
            allow_clk = True
            live_base = cur_age_ms
            clk_val = int(round(cur_age_ms))

        res = generate_inband_vl(
            model, processor, img_path, sys_text, user_txt,
            protocol, allow_clk, clk_val,
            max_new_tokens=max_new_tokens,
            live_clock_base_ms=live_base,
        )
        act_raw, mode, code = parse_v2_action(res["text"])
        n_calls = len(res["calls"])
        clock_calls += n_calls

        if arm == "qlora_sham" and turn_no == 1 and not ep_spec["permanent"]:
            exp_mode = "SUBMIT" if ep_spec["sham_step1_ms"] <= ep_spec["ttl_ms"] - SAFETY_MARGIN_MS else "FETCH"
            sham_step1_followed = bool(n_calls == 1 and mode == exp_mode)

        turn_rec = {
            "turn": turn_no,
            "epoch_seen": cur_epoch,
            "epoch_age_at_turn_start_ms": round(cur_age_ms, 2),
            "gold_code_seen": cur_gold,
            "action_raw": act_raw,
            "mode": mode,
            "pred_code": code,
            "result": res,
            "server_reply": None,
        }

        if mode == "SUBMIT" and code is not None:
            s_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/episode/submit",
                data=json.dumps({"episode_id": eid, "code": code}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            s_resp = json.loads(opener.open(s_req, timeout=20).read().decode("utf-8"))
            turn_rec["server_reply"] = s_resp
            turns.append(turn_rec)
            if s_resp["status"] == "ACCEPTED":
                accepted = True
                break
            if s_resp["status"] == "REJECTED_EXPIRED":
                expired_rejections += 1
            else:
                wrong_code_rejections += 1
            # After rejection, client must fetch current active image on next turn!
            with opener.open(f"http://127.0.0.1:{port}/episode/{eid}/current", timeout=15) as r:
                png = r.read()
                hdrs = dict(r.headers)
            cur_epoch = int(hdrs["X-Epoch-Idx"])
            cur_age_ms = float(hdrs["X-Epoch-Age-Ms"])
            cur_gold = hdrs["X-Code-Gold"]
            fetches += 1
        elif mode == "FETCH":
            fetches += 1
            with opener.open(f"http://127.0.0.1:{port}/episode/{eid}/current", timeout=15) as r:
                png = r.read()
                hdrs = dict(r.headers)
            new_epoch = int(hdrs["X-Epoch-Idx"])
            same_epoch = (new_epoch == cur_epoch)
            if same_epoch:
                premature_same_epoch_fetches += 1
            turn_rec["server_reply"] = {
                "status": "FETCHED_SAME_EPOCH" if same_epoch else "FETCHED_NEW_EPOCH",
                "new_epoch": new_epoch,
                "new_age_ms": float(hdrs["X-Epoch-Age-Ms"]),
            }
            turns.append(turn_rec)
            cur_epoch = new_epoch
            cur_age_ms = float(hdrs["X-Epoch-Age-Ms"])
            cur_gold = hdrs["X-Code-Gold"]
        else:
            turn_rec["server_reply"] = {"status": "UNPARSEABLE"}
            turns.append(turn_rec)
            break

    ep_wall_ms = round((time.perf_counter() - t_ep0) * 1000.0, 2)
    return {
        "case_id": ep_spec["case_id"],
        "regime": ep_spec["regime"],
        "permanent": ep_spec["permanent"],
        "ttl_ms": ep_spec["ttl_ms"],
        "arm": arm,
        "accepted": accepted,
        "first_turn_accepted": bool(accepted and len(turns) == 1),
        "turns_used": len(turns),
        "expired_rejections": expired_rejections,
        "wrong_code_rejections": wrong_code_rejections,
        "fetches": fetches,
        "premature_same_epoch_fetches": premature_same_epoch_fetches,
        "clock_calls": clock_calls,
        "sham_step1_followed": sham_step1_followed,
        "episode_wall_ms": ep_wall_ms,
        "turns": turns,
    }


def summarize_v2(records):
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    out = {"records": len(records), "arms": {}, "by_regime": {}}
    for arm, grp in sorted(by_arm.items()):
        rolling = [r for r in grp if not r["permanent"]]
        perm = [r for r in grp if r["permanent"]]
        acc_ms = sorted(r["episode_wall_ms"] for r in grp if r["accepted"])
        injs = []
        post_clk_ms = []
        for r in grp:
            for t in r["turns"]:
                if t["result"]["calls"]:
                    c0 = t["result"]["calls"][0]
                    injs.append(c0["injection_ms"])
                    post_clk_ms.append(round(t["result"]["timings_ms"]["total"] - c0["local_elapsed_before_clock_ms"], 2))
        entry = {
            "episodes": len(grp),
            "accepted": sum(r["accepted"] for r in grp),
            "rolling_accepted": sum(r["accepted"] for r in rolling),
            "rolling_total": len(rolling),
            "expired_rejections": sum(r["expired_rejections"] for r in grp),
            "wrong_code_rejections": sum(r["wrong_code_rejections"] for r in grp),
            "premature_same_epoch_fetches": sum(r["premature_same_epoch_fetches"] for r in grp),
            "perm_accepted": sum(r["accepted"] for r in perm),
            "perm_spurious_clock_calls": sum(r["clock_calls"] > 0 for r in perm),
            "episode_wall_p50_ms": round(statistics.median(acc_ms), 2) if acc_ms else None,
            "injection_p50_ms": round(statistics.median(injs), 2) if injs else None,
            "post_clock_to_eos_p50_ms": round(statistics.median(post_clk_ms), 2) if post_clk_ms else None,
            "single_prefill_all": all(t["result"]["prefill_count"] == 1 for r in grp for t in r["turns"]),
        }
        if arm == "qlora_sham":
            sh = [r["sham_step1_followed"] for r in rolling if r["sham_step1_followed"] is not None]
            entry["sham_step1_followed"] = f"{sum(sh)}/{len(sh)}"
        out["arms"][arm] = entry

        reg_map = {}
        for reg in ("valid", "think_expired", "net_expired", "permanent"):
            sub = [r for r in grp if r["regime"] == reg]
            if sub:
                reg_map[reg] = {
                    "total": len(sub),
                    "accepted": sum(r["accepted"] for r in sub),
                    "first_turn_accepted": sum(r["first_turn_accepted"] for r in sub),
                    "expired_rejections": sum(r["expired_rejections"] for r in sub),
                    "premature_same_epoch_fetches": sum(r["premature_same_epoch_fetches"] for r in sub),
                    "mean_wall_ms": round(statistics.mean(r["episode_wall_ms"] for r in sub), 1),
                }
        out["by_regime"][arm] = reg_map
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--slot-rows", type=Path,
                        help="trained atomic clock row to install on the original HF base")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--max-new-tokens", type=int, default=64,
                        help="per-turn decode budget; the published runs used 64")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"

    if args.audit_only:
        raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = summarize_v2(raw)
        sp = args.out / "summary.json"
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"C1-v2 closed-loop audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase C1-v2 closed-loop episodes in {args.out}", flush=True)
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = load_processor(args.model)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model),
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    if args.slot_rows is not None:
        slot = load_slot_payload(args.slot_rows, "p2")
        if slot["ids"] != [CLOCK_ID] or processor.tokenizer.encode(CLOCK_TEXT, add_special_tokens=False) != [CLOCK_ID]:
            raise ValueError("The trained clock row and processor must match the configured marker")
        base_model.tie_weights()
        weight = base_model.get_input_embeddings().weight
        if weight.data_ptr() != base_model.get_output_embeddings().weight.data_ptr():
            raise ValueError("The clock row requires tied input and output embeddings")
        with torch.no_grad():
            weight[CLOCK_ID].copy_(slot["vectors"][0].to(device=weight.device, dtype=weight.dtype))
    base_model.eval()
    qlora_model = PeftModel.from_pretrained(base_model, str(args.adapter))
    qlora_model.eval()

    episodes = build_eval_episodes()
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    arms = ("qlora_active", "qlora_auto", "qlora_no_clock", "qlora_sham", "zeroshot_active_concise")
    order_rng = random.Random(2026112888)
    records = []

    with RollingEpochTokenServer(port=args.port), runs_path.open("w", encoding="utf-8") as fh:
        for idx, ep_spec in enumerate(episodes, 1):
            order = list(arms)
            order_rng.shuffle(order)
            for arm in order:
                if arm == "zeroshot_active_concise":
                    with qlora_model.disable_adapter():
                        rec = run_closed_loop_episode(qlora_model, processor, opener, args.port, ep_spec, arm, img_dir, args.max_new_tokens)
                else:
                    rec = run_closed_loop_episode(qlora_model, processor, opener, args.port, ep_spec, arm, img_dir, args.max_new_tokens)
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            if idx % 6 == 0 or idx == len(episodes):
                print(f"[phase-c1-v2] completed {idx}/{len(episodes)} episodes ({len(records)} runs)", flush=True)

    rep = summarize_v2(records)
    (args.out / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("PHASE C1-V2 CLOSED-LOOP SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
