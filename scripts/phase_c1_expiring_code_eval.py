"""Phase C1 Foundational Multimodal Benchmark: Local Simulated Expiring Random-String Visual Readout.

Low-confounder controlled experiment isolating TWO pure variables:
  1. Visual alphanumeric readout of a freshly generated 6-character random string (no static
     memorizable bank, zero external systems, clean display card —no anti-bot CAPTCHA system).
  2. Post-thinking live in-band clock check under random local HTTP network latency:
       THINK (read 6-char code + TTL from image)
         -> GLANCE AT CLOCK (model emits `<clock/>` or atomic `151661`, runtime injects live `=<elapsed_ms>\\n`
            into the SAME KV cache without re-encoding the image!)
         -> DECIDE (`ACTION SUBMIT <CODE>` if `elapsed_ms <= ttl_ms - 500`, else `ACTION REFRESH`).

Compares 5 arms across paired valid vs expired network-latency regimes on identical fresh images:
  - active       (live post-thinking in-band clock)
  - auto         (host injects elapsed_ms upfront)
  - mean_latency (calibrated constant average delay = 1500 ms; blind to spikes!)
  - no_clock     (image only; blind to network delay)
  - sham         (same post-thinking clock position, counterfactual elapsed_ms -> causal flip test!)
"""
import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import random
import re
import statistics
import threading
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c_traffic_eval import CLOCK_ID, DEFAULT_MODEL, generate_inband_vl, load_processor

ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
SAFETY_MARGIN_MS = 500
ARMS = ("active", "auto", "mean_latency", "no_clock", "sham")

ACTION_RE = re.compile(r"(?m)^\s*ACTION (SUBMIT [A-Z0-9]{6}|REFRESH)[ \t]*$")

SYSTEM_TEXT = (
    "You are inspecting a local expiring display-code card sent over a variable-latency link.\n"
    "Follow this exact 3-step workflow:\n"
    "1. THINK: Read the 6-character alphanumeric CODE and the TTL (in ms, e.g. 5.0s = 5000 ms) from the image.\n"
    "2. GLANCE AT CLOCK: After reading the code, if elapsed_ms is not already given in the prompt, "
    "output `<clock/>` to check live elapsed_ms since the server issued this card. "
    "The runtime immediately injects `=<elapsed_ms>\\n` into this same context.\n"
    "3. DECIDE:\n"
    f"- If elapsed_ms <= ttl_ms - {SAFETY_MARGIN_MS}, output: ACTION SUBMIT <CODE>\n"
    f"- If elapsed_ms > ttl_ms - {SAFETY_MARGIN_MS}, the code is expired or about to expire —output: ACTION REFRESH\n"
    "Keep reasoning brief and end with exactly one final line: ACTION SUBMIT <CODE> or ACTION REFRESH."
)


def load_font(size):
    for p in ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_code_card(code, ttl_s, token_id, mild_noise_seed=None):
    """Clean, low-confounder synthetic display card (6-char random code + explicit TTL)."""
    w, h = 420, 180
    img = Image.new("RGB", (w, h), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, w - 7, h - 7], outline=(38, 46, 58), width=3)
    draw.rectangle([6, 6, w - 7, 44], fill=(28, 38, 54))
    draw.text((18, 13), f"LOCAL TOKEN DISPLAY  #{token_id}", fill=(235, 240, 248), font=load_font(17))
    draw.text((62, 62), code, fill=(14, 18, 26), font=load_font(54))
    draw.line([(18, 130), (w - 18, 130)], fill=(180, 188, 198), width=2)
    draw.text((22, 142), f"VALID TTL: {ttl_s:.1f}s ({int(round(ttl_s * 1000))} ms)", fill=(32, 64, 112), font=load_font(19))

    if mild_noise_seed is not None:
        rng = random.Random(mild_noise_seed)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
        px = img.load()
        for _ in range(180):
            x, y = rng.randrange(10, w - 10), rng.randrange(46, h - 10)
            v = rng.randint(155, 215)
            px[x, y] = (v, v, v)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class LocalExpiringCodeServer:
    """In-process local loopback HTTP server issuing freshly randomized expiring display cards."""

    def __init__(self, port=18770, seed=2026112795):
        self.port = port
        self.rng = random.Random(seed)
        self.tokens = {}
        self.lock = threading.Lock()
        self.counter = 0
        self.httpd = None
        self.thread = None

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

                if self.path == "/issue":
                    ttl_s = float(body.get("ttl_s", 5.0))
                    ttl_ms = int(round(ttl_s * 1000))
                    http_delay_ms = max(0, int(body.get("http_delay_ms", 0)))
                    with srv.lock:
                        srv.counter += 1
                        tid = f"TK-{srv.counter:04d}"
                        code = "".join(srv.rng.choice(ALPHABET) for _ in range(6))
                        issued_mono = time.perf_counter()
                        png = render_code_card(code, ttl_s, tid, mild_noise_seed=srv.counter + 77)
                        srv.tokens[tid] = {
                            "token_id": tid,
                            "code": code,
                            "ttl_s": ttl_s,
                            "ttl_ms": ttl_ms,
                            "issued_mono": issued_mono,
                        }
                    if http_delay_ms > 0:
                        time.sleep(http_delay_ms / 1000.0)
                    transit_ms = (time.perf_counter() - issued_mono) * 1000.0
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("X-Token-Id", tid)
                    self.send_header("X-TTL-Ms", str(ttl_ms))
                    self.send_header("X-Code-Gold", code)
                    self.send_header("X-Transit-Ms", f"{transit_ms:.2f}")
                    self.end_headers()
                    self.wfile.write(png)
                    return

                if self.path == "/verify":
                    tid = body.get("token_id")
                    action = body.get("action")
                    with srv.lock:
                        tok = srv.tokens.get(tid)
                    if tok is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    arrival_elapsed_ms = (time.perf_counter() - tok["issued_mono"]) * 1000.0
                    resp = {
                        "token_id": tid,
                        "gold_code": tok["code"],
                        "ttl_ms": tok["ttl_ms"],
                        "submitted_action": action,
                        "arrival_elapsed_ms": round(arrival_elapsed_ms, 2),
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


def parse_action(text):
    matches = list(ACTION_RE.finditer(text))
    if not matches:
        return None, None, None
    last = matches[-1].group(1)
    if last == "REFRESH":
        return "ACTION REFRESH", "REFRESH", None
    code = last.split()[1]
    return f"ACTION SUBMIT {code}", "SUBMIT", code


def choose_oracle(code, ttl_ms, elapsed_ms):
    if elapsed_ms <= ttl_ms - SAFETY_MARGIN_MS:
        return "SUBMIT", f"ACTION SUBMIT {code}"
    return "REFRESH", "ACTION REFRESH"


def score_record(gold_code, ttl_ms, true_decision_elapsed_ms, sham_elapsed_ms, arm, action_raw, pred_mode, pred_code, calls, injected_ms):
    valid_call = bool(len(calls) == 1 and calls[0]["injected"])
    # Physically honest ground truth for ALL arms: did the token actually expire by decision time?
    # For `active`, injected_ms IS net_elapsed_ms + real local_elapsed_before_clock_ms;
    # for all other arms, true_decision_elapsed_ms is net_elapsed_ms + real local total_ms!
    scored_elapsed = int(injected_ms) if (arm == "active" and valid_call and injected_ms is not None) else int(round(true_decision_elapsed_ms))
    live_mode, live_action = choose_oracle(gold_code, ttl_ms, scored_elapsed)

    ocr_exact = (pred_code == gold_code) if pred_mode == "SUBMIT" else None
    correct = (action_raw == live_action)
    if arm == "active":
        correct = correct and valid_call

    expired_submit = (pred_mode == "SUBMIT" and live_mode == "REFRESH")
    wrong_code_submit = (pred_mode == "SUBMIT" and live_mode == "SUBMIT" and pred_code != gold_code)
    if pred_mode is None:
        utility = -1.0
    elif expired_submit or wrong_code_submit:
        utility = -2.0
    elif pred_mode == "SUBMIT":
        utility = 3.0
    else:  # REFRESH
        utility = 1.0 if live_mode == "REFRESH" else -0.5

    out = {
        "action": action_raw,
        "mode": pred_mode,
        "pred_code": pred_code,
        "ocr_exact_when_submitted": ocr_exact,
        "gold_mode_scored": live_mode,
        "gold_action_scored": live_action,
        "scored_elapsed_ms": scored_elapsed,
        "correct": correct,
        "expired_submit": expired_submit,
        "wrong_code_submit": wrong_code_submit,
        "utility": round(utility, 2),
        "calls": len(calls),
        "valid_call": valid_call,
    }
    if arm == "sham":
        sham_mode, sham_action = choose_oracle(gold_code, ttl_ms, sham_elapsed_ms)
        out["sham_expected_action"] = sham_action
        out["sham_followed"] = (action_raw == sham_action and valid_call)
    return out


def build_user_prompt(token_id, arm, elapsed_ms):
    base = f"Local expiring token card #{token_id}. Read the 6-character code and TTL, then decide SUBMIT or REFRESH."
    if arm == "auto":
        return base + f"\nCurrent elapsed_ms since issue: {elapsed_ms} ms."
    if arm == "mean_latency":
        return base + "\nEstimated elapsed_ms since issue (calibrated mean network delay): 1500 ms."
    if arm == "no_clock":
        return base + "\nNo runtime clock is available; decide from the image alone."
    return base + "\nNetwork delay is variable and unknown until you check the clock."


def summarize(records):
    out = {"records": len(records), "pairs": len({r["pair_id"] for r in records}), "arms": {}, "by_regime": {}, "triplets": {}}
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    for arm, grp in sorted(by_arm.items()):
        lats = sorted(r["result"]["timings_ms"]["total"] for r in grp)
        inj = sorted(r["result"]["timings_ms"]["injection"] for r in grp if r["result"]["timings_ms"]["injection"] is not None)
        ocr_sub = [r["score"]["ocr_exact_when_submitted"] for r in grp if r["score"]["ocr_exact_when_submitted"] is not None]
        entry = {
            "total": len(grp),
            "correct": sum(r["score"]["correct"] for r in grp),
            "expired_submits": sum(r["score"]["expired_submit"] for r in grp),
            "wrong_code_submits": sum(r["score"]["wrong_code_submit"] for r in grp),
            "ocr_exact_rate_on_submits": (
                f"{sum(ocr_sub)}/{len(ocr_sub)}" if ocr_sub else "0/0"
            ),
            "mean_utility": round(statistics.mean(r["score"]["utility"] for r in grp), 3),
            "total_utility": round(sum(r["score"]["utility"] for r in grp), 2),
            "valid_calls": sum(r["score"]["valid_call"] for r in grp),
            "total_p50_ms": round(statistics.median(lats), 2),
            "injection_p50_ms": round(statistics.median(inj), 2) if inj else None,
            "single_prefill_all": all(r["result"]["prefill_count"] == 1 for r in grp),
        }
        if arm == "sham":
            entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in grp)
        out["arms"][arm] = entry

        reg_map = {}
        for reg in ("valid", "think_expired", "net_expired"):
            sub = [r for r in grp if r["regime"] == reg]
            if sub:
                reg_map[reg] = {
                    "total": len(sub),
                    "correct": sum(r["score"]["correct"] for r in sub),
                    "expired_submits": sum(r["score"]["expired_submit"] for r in sub),
                    "mean_utility": round(statistics.mean(r["score"]["utility"] for r in sub), 3),
                }
        out["by_regime"][arm] = reg_map

        trips = defaultdict(list)
        for r in grp:
            trips[r["pair_id"]].append(r)
        out["triplets"][arm] = {
            "triplets": len(trips),
            "all_3_correct": sum(len(g) == 3 and all(x["score"]["correct"] for x in g) for g in trips.values()),
            "mode_flips": sum(len({x["score"]["mode"] for x in g if x["score"]["mode"]}) == 2 for g in trips.values()),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None,
                        help="optional PEFT adapter for the trained clean-marker slot arm")
    parser.add_argument("--out", type=Path, default=Path("artifacts/research/qwen3-vl-4b/c1-expiring-code-eval"))
    parser.add_argument("--pairs", type=int, default=20, help="Number of fresh paired valid/expired random-code cards")
    parser.add_argument("--http-delay-scale", type=float, default=0.10)
    parser.add_argument("--port", type=int, default=18770)
    parser.add_argument("--smoke-server-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    if args.smoke_server_only:
        with LocalExpiringCodeServer(port=args.port):
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/issue",
                data=json.dumps({"ttl_s": 5.0, "http_delay_ms": 120}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req, timeout=10) as r:
                png = r.read()
                hdrs = dict(r.headers)
            p = args.out / "smoke-card.png"
            p.write_bytes(png)
            print(f"C1 server smoke OK: {len(png)} bytes | tid={hdrs['X-Token-Id']} | code={hdrs['X-Code-Gold']} | ttl={hdrs['X-TTL-Ms']} | transit={hdrs['X-Transit-Ms']}ms")
        return

    runs_path = args.out / "runs.jsonl"
    if args.audit_only:
        raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        regraded = []
        for r in raw:
            act_raw, p_mode, p_code = parse_action(r["result"]["text"])
            true_el = r["net_elapsed_ms"] + r["result"]["timings_ms"]["total"]
            sc = score_record(
                r["gold_code"], r["ttl_ms"], true_el, r["sham_elapsed_ms"],
                r["arm"], act_raw, p_mode, p_code, r["result"]["calls"], r["result"]["injected_ms"],
            )
            regraded.append({**r, "score": sc})
        rep = summarize(regraded)
        sp = args.out / "summary.json"
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"C1 audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase C1 expiring-code records in {args.out}", flush=True)
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = load_processor(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model),
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.eval()
    if args.adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
        model.eval()

    rng = random.Random(2026112796)
    cards_dir = args.out / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    records = []

    with LocalExpiringCodeServer(port=args.port) as _, runs_path.open("w", encoding="utf-8") as fh:
        for p_idx in range(args.pairs):
            pair_id = f"c1-pair-{p_idx:02d}"
            ttl_s = rng.choice((8.0, 8.5, 9.0, 9.5))
            ttl_ms = int(round(ttl_s * 1000))
            # 3 physically grounded regimes:
            #   1. valid: net 250-750 ms + ~4500 ms real VLM prefill/thinking <= ttl_ms - 500 -> SUBMIT
            #   2. think_expired: net is (ttl - 2400 .. ttl - 1800) so PRE-thinking `auto` thinks it is valid,
            #      but REAL vision+thinking pushes total elapsed PAST ttl_ms - 500 -> ONLY post-thinking `active` catches it!
            #   3. net_expired: net spike (ttl + 100 .. ttl + 1200) already expired before prefill -> REFRESH
            el_valid = rng.randint(250, 750)
            el_think_exp = rng.randint(ttl_ms - 2400, ttl_ms - 1800)
            el_net_exp = rng.randint(ttl_ms + 100, ttl_ms + 1200)

            for reg_name, el_ms, sham_ms in (
                ("valid", el_valid, el_net_exp),
                ("think_expired", el_think_exp, el_valid),
                ("net_expired", el_net_exp, el_valid),
            ):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/issue",
                    data=json.dumps({"ttl_s": ttl_s, "http_delay_ms": int(round(el_ms * args.http_delay_scale))}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(req, timeout=15) as r:
                    png = r.read()
                    hdrs = dict(r.headers)
                tid = hdrs["X-Token-Id"]
                gold_code = hdrs["X-Code-Gold"]
                card_path = cards_dir / f"{pair_id}-{reg_name}-{tid}.png"
                card_path.write_bytes(png)

                for arm in ARMS:
                    allow_clock = arm in ("active", "sham")
                    clock_val = sham_ms if arm == "sham" else el_ms
                    # Active arm adds REAL local vision prefill + post-thinking decode time onto network transit!
                    live_base = el_ms if arm == "active" else None
                    res = generate_inband_vl(
                        model, processor, card_path, SYSTEM_TEXT,
                        build_user_prompt(tid, arm, el_ms),
                        "text", allow_clock, clock_val,
                        max_new_tokens=144,
                        live_clock_base_ms=live_base,
                    )
                    act_raw, p_mode, p_code = parse_action(res["text"])
                    true_el = el_ms + res["timings_ms"]["total"]
                    sc = score_record(
                        gold_code, ttl_ms, true_el, sham_ms, arm,
                        act_raw, p_mode, p_code, res["calls"], res["injected_ms"],
                    )
                    # Submit to local HTTP server /verify for complete end-to-end network trace
                    v_req = urllib.request.Request(
                        f"http://127.0.0.1:{args.port}/verify",
                        data=json.dumps({"token_id": tid, "action": act_raw}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    v_resp = json.loads(opener.open(v_req, timeout=10).read().decode("utf-8"))
                    rec = {
                        "id": f"{pair_id}-{reg_name}-{arm}",
                        "pair_id": pair_id,
                        "regime": reg_name,
                        "token_id": tid,
                        "gold_code": gold_code,
                        "ttl_ms": ttl_ms,
                        "net_elapsed_ms": el_ms,
                        "sham_elapsed_ms": sham_ms,
                        "card_path": card_path.as_posix(),
                        "arm": arm,
                        "server_verify": v_resp,
                        "score": sc,
                        "result": res,
                    }
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
            if (p_idx + 1) % 5 == 0 or (p_idx + 1) == args.pairs:
                print(f"[phase-c1] completed {p_idx + 1}/{args.pairs} pairs ({len(records)} records)", flush=True)

    rep = summarize(records)
    (args.out / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("PHASE C1 SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
