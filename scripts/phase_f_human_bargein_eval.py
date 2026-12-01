#!/usr/bin/env python3
"""
Phase F-2: Real-Human Physical Microphone End-to-End 5-Arm Barge-In Evaluation.

Evaluates all 5 equal-budget arms (`a2_autopush`, `a5_inband_rpi`, `a4_1tok_host`,
`a4_compact`, `a4_native`) ZERO-SHOT on the 12 real-human microphone WAV recordings
captured via `phase_f_human_bargein_server.py`.

Measures BOTH:
  1. `gpu_commit_ms`: GPU prefill-to-commit (directly comparable to Showdowns II-III).
  2. `e2e_vad_end_to_commit_ms`: Real image/WAV load + processor feature extraction + GPU commit.
  3. `e2e_speech_end_to_commit_ms`: True end-to-end `speech_end -> VAD hangover -> prep/feature -> GPU commit`.

Supports `--audit-only` fail-closed CPU recomputation from `runs.jsonl`.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import DynamicCache

from phase_d_omni_hardened_audit import RESERVED_SLOT_ID
from phase_e_paired_gpu_showdown import (
    LIVE_OPS_TOOL,
    SYS_E2_A4_TOOL,
    SYS_E2_A5_RPI,
    format_live_payload_e2,
    format_narration,
    parse_e_action,
)
from phase_e_world_and_a3plus import (
    DynamicBoardWorld,
    RowState,
    WorldEvent,
    e2_gold_action_at_commit,
)
from phase_f_time_sensitivity_showdown import (
    ARMS_5,
    COMPACT_CALL_EXPECTED_IDS,
    COMPACT_CALL_STR,
    COMPACT_OPS_TOOL,
    SYS_E2_A2_AUTOPUSH,
    SYS_E2_A4_1TOK_HOST,
    SYS_E2_A4_COMPACT,
    _build_base_conv,
    activate_arm,
    bootstrap_median_ci,
    exact_mcnemar_p,
    load_5arm_model,
    nearest_p95,
)

ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = ROOT / "artifacts" / "research" / "phase-f" / "human-bargein"
TRACES_DIR = HUMAN_DIR / "traces"
OUT_DIR = HUMAN_DIR / "eval-5arm-e2e"


def load_human_metas() -> list[dict]:
    metas = []
    for mp in sorted(TRACES_DIR.glob("*/meta.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        spec = m.get("trial_spec") or {}
        for k in ("initial_rows", "events", "frame_t0_png", "step_texts", "step_wavs", "suggested_prompt"):
            if k not in m and k in spec:
                m[k] = spec[k]
        vad = m["silero_vad_metrics"]
        assert vad["vad_speech_detected"], f"No speech in {m['trial_id']}"
        assert (ROOT / m["user_captured_wav"]).is_file(), f"Missing wav for {m['trial_id']}"
        metas.append(m)
    assert len(metas) == 12, f"Expected 12 human traces, got {len(metas)}"
    return metas


@torch.inference_mode()
def run_one_human_arm(model, processor, arm: str, tm: dict, base_slot_row, slot_vecs) -> dict:
    """Measure TRUE end-to-end (prep + feature extract + GPU prefill-to-commit) on a single monotonic clock."""
    activate_arm(model, arm, base_slot_row, slot_vecs)
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    world = DynamicBoardWorld(
        tm["trial_id"],
        [RowState(**r) for r in tm["initial_rows"]],
        [WorldEvent(**e) for e in tm["events"]],
    )

    # ---- SINGLE MONOTONIC CLOCK START AT VAD_END (real disk load + feature extraction included!) ----
    torch.cuda.synchronize()
    t_vad_end = time.perf_counter()

    img = Image.open(ROOT / tm["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / tm["user_captured_wav"]
    narration = format_narration(tm["initial_rows"])

    if arm == "a2_autopush":
        conv = _build_base_conv(SYS_E2_A2_AUTOPUSH, img, narration, user_wav)
        inputs = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    elif arm == "a5_inband_rpi":
        conv = _build_base_conv(SYS_E2_A5_RPI, img, narration, user_wav)
        inputs = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    elif arm == "a4_1tok_host":
        conv = _build_base_conv(SYS_E2_A4_1TOK_HOST, img, narration, user_wav)
        inputs = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    elif arm == "a4_compact":
        conv = _build_base_conv(SYS_E2_A4_COMPACT, img, narration, user_wav)
        inputs = processor.apply_chat_template(conv, tools=[COMPACT_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    elif arm == "a4_native":
        conv = _build_base_conv(SYS_E2_A4_TOOL, img, narration, user_wav)
        inputs = processor.apply_chat_template(conv, tools=[LIVE_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    else:
        raise ValueError(arm)

    torch.cuda.synchronize()
    t_prefill_start = time.perf_counter()
    prep_feature_ms = (t_prefill_start - t_vad_end) * 1000.0

    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    embed_tokens = base_omni.get_input_embeddings()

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
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0
    cache = out.past_key_values
    cur_pos = seq_len

    triggered_or_called = False
    trigger_ms = None
    inject_or_tool_ms = None
    injected_tokens = 0
    payload_str = None
    sampled_snap = None
    raw_text = ""
    turn1_token_ids: list[int] = []
    gen_token_ids: list[int] = []

    if arm == "a2_autopush":
        triggered_or_called = True
        t_push = time.perf_counter()
        trigger_ms = (t_push - t_prefill_start) * 1000.0
        sampled_snap = world.snapshot_at(trigger_ms)
        payload_str = format_live_payload_e2(tm, sampled_snap).lstrip("=").strip()
        push_str = f"[HOST_UPDATE] {payload_str}\n"
        push_ids = tok.encode(push_str, add_special_tokens=False)
        injected_tokens = len(push_ids)
        push_t = torch.tensor([push_ids], dtype=torch.long, device=model.device)
        p_ids = torch.arange(cur_pos, cur_pos + injected_tokens, device=model.device).unsqueeze(0)
        out = base_omni.model(inputs_embeds=embed_tokens(push_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += injected_tokens
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        torch.cuda.synchronize()
        inject_or_tool_ms = (time.perf_counter() - t_push) * 1000.0

        for _ in range(24):
            if next_tok in eos_ids:
                break
            gen_token_ids.append(next_tok)
            out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        raw_text = tok.decode(gen_token_ids, skip_special_tokens=False)

    elif arm == "a5_inband_rpi":
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        for _ in range(32):
            if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
                break
            gen_token_ids.append(next_tok)
            if (not triggered_or_called) and next_tok == RESERVED_SLOT_ID:
                triggered_or_called = True
                raw_text += "<|rt_duplex|>"
                torch.cuda.synchronize()
                t_trig = time.perf_counter()
                trigger_ms = (t_trig - t_prefill_start) * 1000.0
                sampled_snap = world.snapshot_at(trigger_ms)
                payload_str = format_live_payload_e2(tm, sampled_snap)
                pay_ids = tok.encode(payload_str, add_special_tokens=False)
                injected_tokens = len(pay_ids)
                step_ids = torch.tensor([[RESERVED_SLOT_ID] + pay_ids], dtype=torch.long, device=model.device)
                n_new = step_ids.shape[1]
                p_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)
                out = base_omni.model(inputs_embeds=embed_tokens(step_ids), position_ids=p_ids, use_cache=True, past_key_values=cache)
                next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
                torch.cuda.synchronize()
                inject_or_tool_ms = (time.perf_counter() - t_trig) * 1000.0
                cache = out.past_key_values
                cur_pos += n_new
                raw_text += payload_str
                continue
            raw_text += tok.decode([next_tok], skip_special_tokens=False)
            out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    elif arm == "a4_1tok_host":
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        for _ in range(32):
            if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
                break
            gen_token_ids.append(next_tok)
            if (not triggered_or_called) and next_tok == RESERVED_SLOT_ID:
                triggered_or_called = True
                raw_text += "<|rt_duplex|>"
                torch.cuda.synchronize()
                t_trig = time.perf_counter()
                trigger_ms = (t_trig - t_prefill_start) * 1000.0
                sampled_snap = world.snapshot_at(trigger_ms)
                payload_str = format_live_payload_e2(tm, sampled_snap).lstrip("=").strip()
                out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[RESERVED_SLOT_ID]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
                cache = out.past_key_values
                cur_pos += 1
                tool_turn_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{payload_str}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
                cont_ids = tok.encode(tool_turn_str, add_special_tokens=False)
                injected_tokens = len(cont_ids)
                p_ids2 = torch.arange(cur_pos, cur_pos + injected_tokens, device=model.device).unsqueeze(0)
                out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([cont_ids], dtype=torch.long, device=model.device)), position_ids=p_ids2, use_cache=True, past_key_values=cache)
                cache = out.past_key_values
                cur_pos += injected_tokens
                next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
                torch.cuda.synchronize()
                inject_or_tool_ms = (time.perf_counter() - t_trig) * 1000.0
                raw_text += tool_turn_str
                continue
            raw_text += tok.decode([next_tok], skip_special_tokens=False)
            out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    else:  # a4_compact or a4_native
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        for _ in range(32):
            if next_tok in eos_ids:
                break
            turn1_token_ids.append(next_tok)
            out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        t1_txt = tok.decode(turn1_token_ids, skip_special_tokens=False)
        if arm == "a4_compact":
            triggered_or_called = (t1_txt.strip() == COMPACT_CALL_STR)
        else:
            triggered_or_called = ("get_live_ops_state" in t1_txt and "<tool_call>" in t1_txt)

        if triggered_or_called:
            torch.cuda.synchronize()
            t_trig = time.perf_counter()
            trigger_ms = (t_trig - t_prefill_start) * 1000.0
            sampled_snap = world.snapshot_at(trigger_ms)
            payload_str = format_live_payload_e2(tm, sampled_snap).lstrip("=").strip()
            tool_turn_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{payload_str}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
            cont_ids = tok.encode(tool_turn_str, add_special_tokens=False)
            injected_tokens = len(cont_ids)
            p_ids2 = torch.arange(cur_pos, cur_pos + injected_tokens, device=model.device).unsqueeze(0)
            out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([cont_ids], dtype=torch.long, device=model.device)), position_ids=p_ids2, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += injected_tokens
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
            torch.cuda.synchronize()
            inject_or_tool_ms = (time.perf_counter() - t_trig) * 1000.0
            for _ in range(24):
                if next_tok in eos_ids:
                    break
                gen_token_ids.append(next_tok)
                out = base_omni.model(inputs_embeds=embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=model.device)), position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=model.device), use_cache=True, past_key_values=cache)
                cache = out.past_key_values
                cur_pos += 1
                next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
            raw_text = tok.decode(gen_token_ids, skip_special_tokens=False)
        else:
            raw_text = t1_txt

    torch.cuda.synchronize()
    t_commit = time.perf_counter()
    gpu_commit_ms = (t_commit - t_prefill_start) * 1000.0
    e2e_vad_end_ms = (t_commit - t_vad_end) * 1000.0

    vad = tm["silero_vad_metrics"]
    vad_tail_ms = float(vad["duration_ms"]) - float(vad["vad_speech_end_ms"])
    e2e_speech_end_ms = vad_tail_ms + e2e_vad_end_ms

    del cache, out, inputs
    commit_snap = world.snapshot_at(gpu_commit_ms)
    gold = e2_gold_action_at_commit(commit_snap, tm["gold_target_entity"])
    pred = parse_e_action(raw_text)
    act_ok = bool(pred["action"] == gold["action"])
    ent_ok = bool(pred["entity"] == gold["entity"])
    exact_ok = bool(act_ok and ent_ok)

    by_gpu_dl = {f"D{d}ms": bool(exact_ok and gpu_commit_ms <= d) for d in (700, 900, 1200, 1500, 3500)}
    by_e2e_dl = {f"E2E_{d}ms": bool(exact_ok and e2e_speech_end_ms <= d) for d in (1500, 1800, 2000, 2500, 4000)}

    return {
        "trial_id": tm["trial_id"],
        "regime": tm["regime"],
        "arm": arm,
        "gold_target_step": tm["gold_target_step"],
        "gold_target_entity": tm["gold_target_entity"],
        "gold_action_at_commit": gold,
        "pred_action": pred,
        "action_correct": act_ok,
        "entity_correct": ent_ok,
        "correct_any_time": exact_ok,
        "correct_within_gpu_deadline": by_gpu_dl,
        "correct_within_e2e_deadline": by_e2e_dl,
        "triggered_or_called": triggered_or_called,
        "vad_tail_ms": round(vad_tail_ms, 2),
        "prep_feature_ms": round(prep_feature_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "trigger_ms": round(trigger_ms, 2) if trigger_ms is not None else None,
        "inject_or_tool_ms": round(inject_or_tool_ms, 2) if inject_or_tool_ms is not None else None,
        "gpu_commit_ms": round(gpu_commit_ms, 2),
        "e2e_vad_end_to_commit_ms": round(e2e_vad_end_ms, 2),
        "e2e_speech_end_to_commit_ms": round(e2e_speech_end_ms, 2),
        "injected_tokens": int(injected_tokens),
        "raw_text": raw_text,
        "turn1_token_ids": [int(x) for x in turn1_token_ids],
        "gen_token_ids": [int(x) for x in gen_token_ids],
    }


def summarize_human_runs(runs: list[dict]) -> dict:
    scored = [r for r in runs if not r.get("is_warmup")]
    by_arm = {a: [r for r in scored if r["arm"] == a] for a in ARMS_5}
    arm_stats = {}
    for arm in ARMS_5:
        rs = by_arm[arm]
        n = len(rs)
        arm_stats[arm] = {
            "n": n,
            "triggered_or_called": sum(r["triggered_or_called"] for r in rs),
            "action_correct": sum(r["action_correct"] for r in rs),
            "entity_correct": sum(r["entity_correct"] for r in rs),
            "exact_any_time": sum(r["correct_any_time"] for r in rs),
            "vad_tail_p50_ms": round(statistics.median(r["vad_tail_ms"] for r in rs), 2),
            "prep_feature_p50_ms": round(statistics.median(r["prep_feature_ms"] for r in rs), 2),
            "prefill_p50_ms": round(statistics.median(r["prefill_ms"] for r in rs), 2),
            "trigger_p50_ms": round(statistics.median(r["trigger_ms"] for r in rs if r["trigger_ms"] is not None), 2) if any(r["trigger_ms"] is not None for r in rs) else None,
            "inject_p50_ms": round(statistics.median(r["inject_or_tool_ms"] for r in rs if r["inject_or_tool_ms"] is not None), 2) if any(r["inject_or_tool_ms"] is not None for r in rs) else None,
            "gpu_commit_p50_ms": round(statistics.median(r["gpu_commit_ms"] for r in rs), 2),
            "gpu_commit_p95_ms": nearest_p95([r["gpu_commit_ms"] for r in rs]),
            "e2e_vad_end_p50_ms": round(statistics.median(r["e2e_vad_end_to_commit_ms"] for r in rs), 2),
            "e2e_speech_end_p50_ms": round(statistics.median(r["e2e_speech_end_to_commit_ms"] for r in rs), 2),
            "e2e_speech_end_p95_ms": nearest_p95([r["e2e_speech_end_to_commit_ms"] for r in rs]),
            "gpu_deadlines": {f"D{d}ms": sum(r["correct_within_gpu_deadline"][f"D{d}ms"] for r in rs) for d in (700, 900, 1200, 1500, 3500)},
            "e2e_deadlines": {f"E2E_{d}ms": sum(r["correct_within_e2e_deadline"][f"E2E_{d}ms"] for r in rs) for d in (1500, 1800, 2000, 2500, 4000)},
        }

    paired = {}
    for a, b in [
        ("a5_inband_rpi", "a4_native"),
        ("a5_inband_rpi", "a4_compact"),
        ("a5_inband_rpi", "a4_1tok_host"),
        ("a5_inband_rpi", "a2_autopush"),
        ("a4_compact", "a4_native"),
    ]:
        ma = {r["trial_id"]: r for r in by_arm[a]}
        mb = {r["trial_id"]: r for r in by_arm[b]}
        tids = sorted(set(ma) & set(mb))
        g_diffs = [ma[t]["gpu_commit_ms"] - mb[t]["gpu_commit_ms"] for t in tids]
        g_ratios = [mb[t]["gpu_commit_ms"] / ma[t]["gpu_commit_ms"] for t in tids]
        e_diffs = [ma[t]["e2e_speech_end_to_commit_ms"] - mb[t]["e2e_speech_end_to_commit_ms"] for t in tids]
        e_ratios = [mb[t]["e2e_speech_end_to_commit_ms"] / ma[t]["e2e_speech_end_to_commit_ms"] for t in tids]
        g_dl = {}
        for d in (700, 900, 1200):
            k = f"D{d}ms"
            aw = sum(1 for t in tids if ma[t]["correct_within_gpu_deadline"][k] and not mb[t]["correct_within_gpu_deadline"][k])
            bw = sum(1 for t in tids if mb[t]["correct_within_gpu_deadline"][k] and not ma[t]["correct_within_gpu_deadline"][k])
            g_dl[k] = {"a_wins": aw, "b_wins": bw, "mcnemar_p": exact_mcnemar_p(aw, bw)}
        e_dl = {}
        for d in (1500, 1800, 2000):
            k = f"E2E_{d}ms"
            aw = sum(1 for t in tids if ma[t]["correct_within_e2e_deadline"][k] and not mb[t]["correct_within_e2e_deadline"][k])
            bw = sum(1 for t in tids if mb[t]["correct_within_e2e_deadline"][k] and not ma[t]["correct_within_e2e_deadline"][k])
            e_dl[k] = {"a_wins": aw, "b_wins": bw, "mcnemar_p": exact_mcnemar_p(aw, bw)}
        paired[f"{a}_vs_{b}"] = {
            "n_pairs": len(tids),
            "gpu_diff_p50_ms": round(float(statistics.median(g_diffs)), 2),
            "gpu_diff_ci95": bootstrap_median_ci(g_diffs),
            "gpu_ratio_p50": round(float(statistics.median(g_ratios)), 3),
            "e2e_diff_p50_ms": round(float(statistics.median(e_diffs)), 2),
            "e2e_diff_ci95": bootstrap_median_ci(e_diffs),
            "e2e_ratio_p50": round(float(statistics.median(e_ratios)), 3),
            "gpu_deadlines": g_dl,
            "e2e_deadlines": e_dl,
        }
    return {"suite": "phase_f_real_human_5arm_e2e", "n_scored_runs": len(scored), "arms": arm_stats, "paired_comparisons": paired}


def audit_human_eval() -> None:
    metas = {m["trial_id"]: m for m in load_human_metas()}
    runs = [json.loads(l) for l in (OUT_DIR / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scored = [r for r in runs if not r.get("is_warmup")]
    assert len(scored) == 60
    for r in scored:
        tm = metas[r["trial_id"]]
        world = DynamicBoardWorld(tm["trial_id"], [RowState(**x) for x in tm["initial_rows"]], [WorldEvent(**e) for e in tm["events"]])
        gold = e2_gold_action_at_commit(world.snapshot_at(float(r["gpu_commit_ms"])), tm["gold_target_entity"])
        assert gold == r["gold_action_at_commit"]
        assert parse_e_action(r["raw_text"]) == r["pred_action"]
        if r["arm"] == "a4_compact" and r["triggered_or_called"]:
            assert r["turn1_token_ids"] == COMPACT_CALL_EXPECTED_IDS
        # Verify single-clock additivity within rounding tolerance
        assert abs((r["vad_tail_ms"] + r["e2e_vad_end_to_commit_ms"]) - r["e2e_speech_end_to_commit_ms"]) < 0.05
        assert abs((r["prep_feature_ms"] + r["gpu_commit_ms"]) - r["e2e_vad_end_to_commit_ms"]) < 0.05
    recomp = summarize_human_runs(runs)
    saved = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    assert recomp["arms"] == saved["arms"]
    print("[human-audit] ALL 60 REAL-HUMAN END-TO-END RUNS PASSED FAIL-CLOSED AUDIT!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        audit_human_eval()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metas = load_human_metas()
    model, processor, base_slot_row, slot_vecs = load_5arm_model()

    runs = []
    # 5 warmups
    for arm in ARMS_5:
        w = run_one_human_arm(model, processor, arm, metas[0], base_slot_row, slot_vecs)
        w["is_warmup"] = True
        runs.append(w)

    t0 = time.perf_counter()
    for idx, tm in enumerate(metas):
        shift = idx % len(ARMS_5)
        order = ARMS_5[shift:] + ARMS_5[:shift]
        parts = []
        for arm in order:
            rec = run_one_human_arm(model, processor, arm, tm, base_slot_row, slot_vecs)
            rec["is_warmup"] = False
            rec["arm_order"] = order
            runs.append(rec)
            tag = "OK" if rec["correct_any_time"] else "ERR"
            parts.append(f"{arm.split('_')[0]}:{rec['gpu_commit_ms']:.0f}/{rec['e2e_speech_end_to_commit_ms']:.0f}ms({tag})")
        print(f"[human-e2e] {idx+1:2d}/12 {tm['trial_id']:<34s} | " + "  ".join(parts), flush=True)

    with (OUT_DIR / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize_human_runs(runs)
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    audit_human_eval()
    print("\n=== REAL-HUMAN 5-ARM END-TO-END SUMMARY ===", flush=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)
    print("\n=== PAIRED COMPARISONS ===", flush=True)
    print(json.dumps(summary["paired_comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
