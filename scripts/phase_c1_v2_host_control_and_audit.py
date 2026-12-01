#!/usr/bin/env python3
"""
Phase C1-v2 Same-Arena Host Scalar TTL Control + Split-Action Latency Audit.

Directly addresses Round 2 Audit P1 items for C1-v2:
  1. Re-audits frozen `artifacts/research/qwen3-vl-4b/c1-v2-closed-loop-eval/runs.jsonl`
     to report:
       - Per-action post-clock-to-EOS latency (`FETCH` p50/p95 vs `SUBMIT` p50/p95),
       - All-episode (including failed) end-to-end latency p50/p95,
       - Execution-delay expiration vs policy-error expiration breakdown.
  2. Runs the exact same-arena `host_scalar_ttl` baseline on the identical 24 C1-v2
     closed-loop rolling-epoch cards (`RollingEpochTokenServer`, `build_eval_episodes()`):
       - Base Qwen3-VL-4B reads `CODE` and `TTL_MS` (OCR only, no clock primitive),
       - Host checks: if `TTL_MS == PERMANENT` -> immediate `POST /submit`,
         else host reads live monotonic clock right before commit and submits if
         `live_age_ms <= ttl_ms - 500`, else `GET /current` and retries.
  3. Supports `--audit-only` independent recomputation from frozen `runs.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c1_expiring_code_eval import SAFETY_MARGIN_MS
from phase_c1_v2_closed_loop_eval import (
    DEFAULT_OUT as FROZEN_C1V2_DIR,
    MAX_TURNS,
    RollingEpochTokenServer,
    build_eval_episodes,
)
from phase_c_traffic_eval import DEFAULT_MODEL, generate_inband_vl

OUT_DIR = Path("artifacts/research/qwen3-vl-4b/c1-v2-host-control-audit")

SYSTEM_OCR_ONLY = (
    "Read the token card image and output ONLY two exact lines with no extra commentary:\n"
    "CODE: <6-CHAR-CODE>\n"
    "TTL_MS: <INTEGER or PERMANENT>"
)

CODE_RE = re.compile(r"CODE:\s*([A-Z0-9]{6})", re.I)
TTL_RE = re.compile(r"TTL_MS:\s*(PERMANENT|\d+)", re.I)


def p50(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(statistics.median(vals), 2)


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    if p == 50:
        return p50(vals)
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def audit_frozen_c1v2_split(runs_path: Path) -> dict:
    """Recompute per-arm C1-v2 split-action latency and expiration breakdown from frozen runs.jsonl.

    Note: `post_clock` = `timings_ms["total"] - calls[0]["local_elapsed_before_clock_ms"]`,
    which covers from clock trigger to EOS (inclusive of in-band injection latency).
    """
    recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_arm: dict[str, list[dict]] = {}
    for r in recs:
        by_arm.setdefault(r["arm"], []).append(r)

    report = {}
    for arm, items in sorted(by_arm.items()):
        fetch_post: list[float] = []
        submit_post: list[float] = []
        all_post: list[float] = []
        all_ep_ms = [float(r["episode_wall_ms"]) for r in items]
        succ_ep_ms = [float(r["episode_wall_ms"]) for r in items if r["accepted"]]
        exec_delay_rejects = 0
        policy_err_rejects = 0
        has_clock = False
        for r in items:
            ttl = r.get("ttl_ms")
            for t in r["turns"]:
                res = t.get("result") or {}
                calls = res.get("calls") or []
                tm = res.get("timings_ms") or {}
                act = t.get("mode")
                if (
                    calls
                    and calls[0].get("injected")
                    and "local_elapsed_before_clock_ms" in calls[0]
                    and "total" in tm
                ):
                    has_clock = True
                    post = float(tm["total"]) - float(calls[0]["local_elapsed_before_clock_ms"])
                    all_post.append(post)
                    if act == "FETCH":
                        fetch_post.append(post)
                    elif act == "SUBMIT":
                        submit_post.append(post)
                srep = t.get("server_reply") or {}
                if act == "SUBMIT" and srep.get("status") == "REJECTED_EXPIRED" and ttl is not None:
                    inj = res.get("injected_ms")
                    if inj is not None:
                        if float(inj) <= float(ttl) - SAFETY_MARGIN_MS:
                            exec_delay_rejects += 1
                        else:
                            policy_err_rejects += 1
        report[arm] = {
            "episodes_total": len(items),
            "episodes_accepted": sum(1 for r in items if r["accepted"]),
            "episodes_failed": sum(1 for r in items if not r["accepted"]),
            "permanent_accepted_no_clock": sum(
                1 for r in items if r.get("permanent") and r["accepted"] and r.get("clock_calls", 0) == 0
            ),
            "expired_rejection_attempts": sum(r["expired_rejections"] for r in items),
            "exec_delay_expired_attempts": exec_delay_rejects if has_clock else None,
            "policy_error_expired_attempts": policy_err_rejects if has_clock else None,
            "all_episodes_wall_p50_ms": p50(all_ep_ms),
            "all_episodes_wall_p95_ms": pct(all_ep_ms, 95),
            "accepted_only_wall_p50_ms": p50(succ_ep_ms),
            "clocked_turns_total": len(all_post),
            "post_clock_union_p50_ms": p50(all_post),
            "post_clock_fetch_turns_n": len(fetch_post),
            "post_clock_fetch_p50_ms": p50(fetch_post),
            "post_clock_fetch_p95_ms": pct(fetch_post, 95),
            "post_clock_submit_turns_n": len(submit_post),
            "post_clock_submit_p50_ms": p50(submit_post),
            "post_clock_submit_p95_ms": pct(submit_post, 95),
            "semantics_note": "FETCH and SUBMIT are mutually exclusive per turn; permanent cards skip clock; union = fetch + submit.",
        }
    return report


@torch.inference_mode()
def ocr_card(model, processor, img_path: Path) -> tuple[str, str | None, str | None, float]:
    t0 = time.perf_counter()
    res = generate_inband_vl(
        model,
        processor,
        img_path,
        SYSTEM_OCR_ONLY,
        "Extract CODE and TTL_MS from this token card.",
        protocol="text",
        allow_clock=False,
        elapsed_value_ms=0,
        max_new_tokens=24,
    )
    ocr_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    gen = res["text"].strip()
    mc = CODE_RE.search(gen)
    mt = TTL_RE.search(gen)
    return gen, (mc.group(1).upper() if mc else None), (mt.group(1).upper() if mt else None), ocr_ms


def run_host_scalar_ttl_episode(model, processor, opener, port, ep_spec, img_dir: Path) -> dict:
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
    cur_arrival_mono = time.perf_counter()

    turns = []
    accepted = False
    expired_rejections = 0
    wrong_code_rejections = 0
    fetches = 0
    premature_same_epoch_fetches = 0

    for turn_idx in range(1, MAX_TURNS + 1):
        img_path = img_dir / f"{ep_spec['case_id']}_t{turn_idx}.png"
        img_path.write_bytes(png)
        raw_ocr, code, ttl_str, ocr_ms = ocr_card(model, processor, img_path)

        # Host scalar TTL decision RIGHT BEFORE commit (zero extra model tokens!)
        live_age_ms = cur_age_ms + (time.perf_counter() - cur_arrival_mono) * 1000.0
        if code is None:
            action_kind = "FETCH"
        elif ttl_str == "PERMANENT":
            action_kind = "SUBMIT"
        else:
            ttl_val = int(ttl_str) if (ttl_str and ttl_str.isdigit()) else (ep_spec["ttl_ms"] or 8000)
            action_kind = "SUBMIT" if live_age_ms <= (ttl_val - SAFETY_MARGIN_MS) else "FETCH"

        server_status = None
        if action_kind == "SUBMIT":
            sreq = urllib.request.Request(
                f"http://127.0.0.1:{port}/episode/submit",
                data=json.dumps({"episode_id": eid, "code": code}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(sreq, timeout=15) as sr:
                sresp = json.loads(sr.read().decode("utf-8"))
            server_status = sresp["status"]
            turns.append({
                "turn": turn_idx,
                "epoch_seen": cur_epoch,
                "gold_code": cur_gold,
                "raw_ocr": raw_ocr,
                "ocr_ms": ocr_ms,
                "host_live_age_ms": round(live_age_ms, 1),
                "action_kind": "SUBMIT",
                "submitted_code": code,
                "server_status": server_status,
                "server_active_epoch": sresp["active_epoch"],
            })
            if server_status == "ACCEPTED":
                accepted = True
                break
            if server_status == "REJECTED_EXPIRED":
                expired_rejections += 1
            else:
                wrong_code_rejections += 1
            # Fetch current epoch after rejection cooldown (identical harness loop as C1-v2!)
            with opener.open(f"http://127.0.0.1:{port}/episode/{eid}/current", timeout=15) as fr:
                png = fr.read()
                fh = dict(fr.headers)
            cur_epoch = int(fh["X-Epoch-Idx"])
            cur_age_ms = float(fh["X-Epoch-Age-Ms"])
            cur_gold = fh["X-Code-Gold"]
            cur_arrival_mono = time.perf_counter()
        else:
            fetches += 1
            with opener.open(f"http://127.0.0.1:{port}/episode/{eid}/current", timeout=15) as fr:
                png = fr.read()
                fh = dict(fr.headers)
            new_epoch = int(fh["X-Epoch-Idx"])
            if new_epoch == cur_epoch:
                premature_same_epoch_fetches += 1
            turns.append({
                "turn": turn_idx,
                "epoch_seen": cur_epoch,
                "gold_code": cur_gold,
                "raw_ocr": raw_ocr,
                "ocr_ms": ocr_ms,
                "host_live_age_ms": round(live_age_ms, 1),
                "action_kind": "FETCH",
                "new_epoch": new_epoch,
                "same_epoch_returned": new_epoch == cur_epoch,
            })
            cur_epoch = new_epoch
            cur_age_ms = float(fh["X-Epoch-Age-Ms"])
            cur_gold = fh["X-Code-Gold"]
            cur_arrival_mono = time.perf_counter()

    ep_ms = round((time.perf_counter() - t_ep0) * 1000.0, 2)
    return {
        "case_id": ep_spec["case_id"],
        "regime": ep_spec["regime"],
        "arm": "host_scalar_ttl",
        "ttl_ms": ep_spec["ttl_ms"],
        "accepted": accepted,
        "turns_used": len(turns),
        "fetches": fetches,
        "premature_same_epoch_fetches": premature_same_epoch_fetches,
        "expired_rejections": expired_rejections,
        "wrong_code_rejections": wrong_code_rejections,
        "episode_wall_ms": ep_ms,
        "turns": turns,
    }


def summarize_host(records: list[dict]) -> dict:
    by_reg = {}
    for r in records:
        by_reg.setdefault(r["regime"], []).append(r)
    all_ms = [float(r["episode_wall_ms"]) for r in records]
    return {
        "episodes": len(records),
        "accepted": sum(1 for r in records if r["accepted"]),
        "rolling_accepted": sum(1 for r in records if r["regime"] != "permanent" and r["accepted"]),
        "rolling_n": sum(1 for r in records if r["regime"] != "permanent"),
        "expired_rejections": sum(r["expired_rejections"] for r in records),
        "wrong_code_rejections": sum(r["wrong_code_rejections"] for r in records),
        "premature_same_epoch_fetches": sum(r["premature_same_epoch_fetches"] for r in records),
        "all_episodes_wall_p50_ms": pct(all_ms, 50),
        "all_episodes_wall_p95_ms": pct(all_ms, 95),
        "by_regime": {
            reg: {
                "n": len(v),
                "accepted": sum(1 for r in v if r["accepted"]),
                "expired_rejections": sum(r["expired_rejections"] for r in v),
                "wall_p50_ms": pct([float(r["episode_wall_ms"]) for r in v], 50),
            }
            for reg, v in sorted(by_reg.items())
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--frozen-c1v2", type=Path, default=FROZEN_C1V2_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--port", type=int, default=18779)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--split-only", action="store_true", help="Recompute and verify split_latency_audit.json only (no GPU).")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "host_scalar_ttl_runs.jsonl"
    summary_path = args.out / "summary.json"
    split_path = args.out / "split_latency_audit.json"

    frozen_split = audit_frozen_c1v2_split(args.frozen_c1v2 / "runs.jsonl")
    if args.split_only:
        if not split_path.is_file():
            raise ValueError(f"Missing frozen split audit file: {split_path}")
        saved_split = json.loads(split_path.read_text(encoding="utf-8"))
        if saved_split != frozen_split:
            raise ValueError(f"Frozen C1-v2 split_latency_audit.json mismatch against recomputation!")
        print(f"Audited C1-v2 split_latency_audit.json OK ({len(frozen_split)} arms, exact match)", flush=True)
        return
    if args.audit_only:
        if split_path.is_file():
            saved_split = json.loads(split_path.read_text(encoding="utf-8"))
            if saved_split != frozen_split:
                raise ValueError("Frozen C1-v2 split_latency_audit.json mismatch!")
        if not summary_path.is_file():
            if split_path.is_file():
                print(f"Audited C1-v2 split_latency_audit.json OK ({len(frozen_split)} arms, exact match)", flush=True)
                return
            raise ValueError(f"Missing both {summary_path} and {split_path}!")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if saved["frozen_c1v2_split_audit"] != frozen_split:
            raise ValueError("Frozen C1-v2 split audit mismatch!")
        if saved["same_arena_host_scalar_ttl"] != summarize_host(recs):
            raise ValueError("Same-arena host_scalar_ttl audit mismatch!")
        print(f"Audited C1-v2 split breakdown + {len(recs)} same-arena host_scalar_ttl episodes OK", flush=True)
        return

    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(str(args.model))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model), quantization_config=qcfg, device_map={"": 0}, dtype=torch.bfloat16
    ).eval()

    episodes = build_eval_episodes()
    img_dir = args.out / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # Warmup vision + KV kernels before starting timed episodes (same fairness as C1-v2)
    with RollingEpochTokenServer(port=args.port):
        wreq = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/episode/start",
            data=json.dumps({"seed": 999, "permanent": True, "ttl_ms": None, "initial_age_ms": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(wreq, timeout=15) as wr:
            wpng = wr.read()
        wpath = img_dir / "_warmup.png"
        wpath.write_bytes(wpng)
        _ = ocr_card(model, processor, wpath)

        records = []
        with runs_path.open("w", encoding="utf-8") as fh:
            for idx, ep in enumerate(episodes, 1):
                rec = run_host_scalar_ttl_episode(model, processor, opener, args.port, ep, img_dir)
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"[c1v2-host-ttl] {idx}/{len(episodes)} {ep['case_id']} accepted={rec['accepted']} rej={rec['expired_rejections']} ms={rec['episode_wall_ms']}", flush=True)

    summary = {
        "frozen_c1v2_split_audit": frozen_split,
        "same_arena_host_scalar_ttl": summarize_host(records),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["same_arena_host_scalar_ttl"], indent=2), flush=True)


if __name__ == "__main__":
    main()
