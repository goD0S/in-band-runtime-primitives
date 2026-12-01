#!/usr/bin/env python3
"""
Phase F-3: Strictly Controlled 2x2 Mechanism Microbenchmark (Same Weights, Same Prefix, Same Payload).

Directly isolates the two mechanism factors conflated between A5 and A4-1Tok-Host:
  Factor A (Forward Count):   1-forward fused vs 2-forward separate (trigger token then payload)
  Factor B (Payload Framing): Compact in-band (`=<payload>\n`) vs 14-token `<tool_response>` turn framing

Uses IDENTICAL weights (`v6 a5_rpi` adapter + slot `125033`), IDENTICAL multimodal prefill prefix,
IDENTICAL trigger token (`125033`), IDENTICAL live payload text, and IDENTICAL forced 5-token
post-injection decode (`ACTION HOLD TARGET`) across all 4 cells!
Runs 12 Showdown II traces x 3 independent sessions (rotated 4-cell Latin square) = 144 scored runs.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor, DynamicCache

from phase_d_omni_hardened_audit import MODEL_DIR, RESERVED_SLOT_ID
from phase_e_paired_gpu_showdown import SYS_E2_A5_RPI, format_live_payload_e2, format_narration
from phase_e_v6_blind_suite import BLIND_MANIFEST_PATH, V6_ARMS_DIR
from phase_e_world_and_a3plus import DynamicBoardWorld, RowState, WorldEvent
from phase_f_time_sensitivity_showdown import _build_base_conv, bootstrap_median_ci, nearest_p95

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "research" / "phase-f" / "fusion-2x2-microbench"

CELLS = [
    ("C1_1fwd_inband", 1, "inband"),
    ("C2_2fwd_inband", 2, "inband"),
    ("C3_1fwd_framing", 1, "framing"),
    ("C4_2fwd_framing", 2, "framing"),
]


@torch.inference_mode()
def run_one_cell(base_omni, processor, inputs: dict, payload_inband: str, payload_framing: str, forced_out_ids: list[int], n_fwd: int, framing_mode: str) -> dict:
    tok = processor.tokenizer
    embed_tokens = base_omni.get_input_embeddings()
    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=base_omni.device).unsqueeze(0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = base_omni.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        position_ids=pos_ids,
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
        input_features=inputs.get("input_features"),
        feature_attention_mask=inputs.get("feature_attention_mask"),
        use_cache=True,
        past_key_values=cache,
    )
    _ = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
    torch.cuda.synchronize()
    t_after_prefill = time.perf_counter()
    prefill_ms = (t_after_prefill - t0) * 1000.0
    cache = out.past_key_values
    cur_pos = seq_len

    pay_str = payload_inband if framing_mode == "inband" else payload_framing
    pay_ids = tok.encode(pay_str, add_special_tokens=False)

    # Controlled injection block
    torch.cuda.synchronize()
    t_inj0 = time.perf_counter()
    if n_fwd == 1:
        step_ids = torch.tensor([[RESERVED_SLOT_ID] + pay_ids], dtype=torch.long, device=base_omni.device)
        n_new = step_ids.shape[1]
        p_ids = torch.arange(cur_pos, cur_pos + n_new, device=base_omni.device).unsqueeze(0)
        out = base_omni.model(inputs_embeds=embed_tokens(step_ids), position_ids=p_ids, use_cache=True, past_key_values=cache)
        _ = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        cache = out.past_key_values
        cur_pos += n_new
    else:
        # 2 separate forward passes: first trigger token [125033], then payload tokens
        t_tok = torch.tensor([[RESERVED_SLOT_ID]], dtype=torch.long, device=base_omni.device)
        out = base_omni.model(inputs_embeds=embed_tokens(t_tok), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=base_omni.device), use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += 1
        p_t = torch.tensor([pay_ids], dtype=torch.long, device=base_omni.device)
        n_p = p_t.shape[1]
        p_ids = torch.arange(cur_pos, cur_pos + n_p, device=base_omni.device).unsqueeze(0)
        out = base_omni.model(inputs_embeds=embed_tokens(p_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        _ = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        cache = out.past_key_values
        cur_pos += n_p
    torch.cuda.synchronize()
    t_inj1 = time.perf_counter()
    inject_ms = (t_inj1 - t_inj0) * 1000.0

    # Fixed identical output token trajectory (teacher-forced token steps, exact same length across all 4 cells!)
    for tid in forced_out_ids:
        t_tok = torch.tensor([[tid]], dtype=torch.long, device=base_omni.device)
        out = base_omni.model(inputs_embeds=embed_tokens(t_tok), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=base_omni.device), use_cache=True, past_key_values=cache)
        _ = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        cache = out.past_key_values
        cur_pos += 1
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    decode_ms = (t_end - t_inj1) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    del cache, out

    return {
        "n_fwd": n_fwd,
        "framing_mode": framing_mode,
        "payload_tokens": len(pay_ids),
        "forced_decode_tokens": len(forced_out_ids),
        "prefill_ms": round(prefill_ms, 3),
        "inject_ms": round(inject_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "total_ms": round(total_ms, 3),
    }


def summarize_2x2(runs: list[dict]) -> dict:
    scored = [r for r in runs if not r.get("is_warmup")]
    by_cell = {c[0]: [r for r in scored if r["cell"] == c[0]] for c in CELLS}
    cell_stats = {}
    for cname, nf, fm in CELLS:
        rs = by_cell[cname]
        cell_stats[cname] = {
            "n": len(rs),
            "n_fwd": nf,
            "framing_mode": fm,
            "payload_tokens_mean": round(statistics.mean(r["payload_tokens"] for r in rs), 2),
            "prefill_p50_ms": round(statistics.median(r["prefill_ms"] for r in rs), 3),
            "inject_p50_ms": round(statistics.median(r["inject_ms"] for r in rs), 3),
            "inject_p95_ms": nearest_p95([r["inject_ms"] for r in rs]),
            "decode_p50_ms": round(statistics.median(r["decode_ms"] for r in rs), 3),
            "total_p50_ms": round(statistics.median(r["total_ms"] for r in rs), 3),
            "total_p95_ms": nearest_p95([r["total_ms"] for r in rs]),
        }

    # Paired factorial contrasts matched by (session, trial_id)
    keyed = {cname: {(r["session"], r["trial_id"]): r for r in by_cell[cname]} for cname, _, _ in CELLS}
    keys = sorted(keyed["C1_1fwd_inband"].keys())

    def _contrast(a: str, b: str) -> dict:
        inj_d = [keyed[a][k]["inject_ms"] - keyed[b][k]["inject_ms"] for k in keys]
        tot_d = [keyed[a][k]["total_ms"] - keyed[b][k]["total_ms"] for k in keys]
        tok_d = [keyed[a][k]["payload_tokens"] - keyed[b][k]["payload_tokens"] for k in keys]
        return {
            "n_pairs": len(keys),
            "payload_token_diff_exact": int(statistics.median(tok_d)),
            "inject_diff_p50_ms": round(float(statistics.median(inj_d)), 3),
            "inject_diff_ci95_ms": bootstrap_median_ci(inj_d),
            "total_diff_p50_ms": round(float(statistics.median(tot_d)), 3),
            "total_diff_ci95_ms": bootstrap_median_ci(tot_d),
        }

    contrasts = {
        "extra_forward_cost_inband (C2 - C1)": _contrast("C2_2fwd_inband", "C1_1fwd_inband"),
        "extra_forward_cost_framing (C4 - C3)": _contrast("C4_2fwd_framing", "C3_1fwd_framing"),
        "turn_framing_cost_1fwd (C3 - C1)": _contrast("C3_1fwd_framing", "C1_1fwd_inband"),
        "turn_framing_cost_2fwd (C4 - C2)": _contrast("C4_2fwd_framing", "C2_2fwd_inband"),
        "total_2fwd_framing_minus_1fwd_inband (C4 - C1)": _contrast("C4_2fwd_framing", "C1_1fwd_inband"),
    }
    return {"suite": "phase_f_fusion_2x2_controlled", "n_scored_runs": len(scored), "cells": cell_stats, "contrasts": contrasts}


def audit_2x2() -> None:
    runs = [json.loads(l) for l in (OUT_DIR / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scored = [r for r in runs if not r.get("is_warmup")]
    assert len(scored) == 144, f"Expected 144 runs, got {len(scored)}"
    for r in scored:
        gap = r["total_ms"] - (r["prefill_ms"] + r["inject_ms"] + r["decode_ms"])
        assert -0.05 <= gap < 10.0, f"Unexpected tokenize gap: {gap}"
    recomp = summarize_2x2(runs)
    saved = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    assert recomp["cells"] == saved["cells"] and recomp["contrasts"] == saved["contrasts"]
    print("[2x2-audit] ALL 144 CONTROLLED RUNS & CONTRASTS PASSED FAIL-CLOSED AUDIT!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        audit_2x2()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    trials = manifest["trials"][:12]  # 12 diverse Showdown II traces x 3 sessions = 36 blocks x 4 cells = 144 runs!

    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, str(V6_ARMS_DIR / "a5_rpi" / "adapter"))
    model.eval()
    base_omni = model.base_model.model
    tied_w = base_omni.get_input_embeddings().weight
    slot_vec = torch.load(V6_ARMS_DIR / "a5_rpi" / "reserved_slot_125033.pt", map_location="cuda:0", weights_only=True)["vector"]
    with torch.no_grad():
        tied_w[RESERVED_SLOT_ID].copy_(slot_vec.to(tied_w.dtype))

    # Pre-build exact identical inputs & payloads per trial (keep on CPU to avoid 8 GB VRAM paging!)
    prepared = []
    for tm in trials:
        img = Image.open(ROOT / tm["frame_t0_png"]).convert("RGB")
        user_wav = ROOT / tm["user_captured_wav"]
        conv = _build_base_conv(SYS_E2_A5_RPI, img, format_narration(tm["initial_rows"]), user_wav)
        inp = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        world = DynamicBoardWorld(tm["trial_id"], [RowState(**r) for r in tm["initial_rows"]], [WorldEvent(**e) for e in tm["events"]])
        snap = world.snapshot_at(300.0)
        p_inband = format_live_payload_e2(tm, snap)
        p_clean = p_inband.lstrip("=").strip()
        p_framing = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{p_clean}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        forced_str = f"ACTION HOLD {tm['gold_target_entity']}"
        forced_ids = processor.tokenizer.encode(forced_str, add_special_tokens=False)
        prepared.append((tm["trial_id"], inp, p_inband, p_framing, forced_ids))

    runs = []
    # Warmup all 4 cells
    tid0, inp0_cpu, p_in0, p_fr0, fids0 = prepared[0]
    inp0 = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inp0_cpu.items()}
    for cname, nf, fm in CELLS:
        r = run_one_cell(base_omni, processor, inp0, p_in0, p_fr0, fids0, nf, fm)
        r.update({"session": 0, "trial_id": tid0, "cell": cname, "is_warmup": True})
        runs.append(r)
    del inp0
    torch.cuda.empty_cache()

    t_all = time.perf_counter()
    for sess in range(1, 4):
        for idx, (tid, inp_cpu, p_in, p_fr, fids) in enumerate(prepared):
            shift = (sess + idx) % 4
            order = CELLS[shift:] + CELLS[:shift]
            inp = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in inp_cpu.items()}
            for cname, nf, fm in order:
                r = run_one_cell(base_omni, processor, inp, p_in, p_fr, fids, nf, fm)
                r.update({"session": sess, "trial_id": tid, "cell": cname, "is_warmup": False, "cell_order": [c[0] for c in order]})
                runs.append(r)
            del inp
        torch.cuda.empty_cache()
        print(f"[2x2] Session {sess}/3 complete (t={time.perf_counter()-t_all:.1f}s)", flush=True)

    with (OUT_DIR / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r) + "\n")
    summary = summarize_2x2(runs)
    summary["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    audit_2x2()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
