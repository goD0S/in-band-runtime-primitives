#!/usr/bin/env python3
"""
Phase E Step 3: Paired Real-Time GPU Showdown (A5 In-Band RPI vs A4 KV-Cached Local Tool Call vs A3+ Atomic Host).

Runs on the 36 immutable real-time WASAPI VoiceMeeter + Sonar + Silero VAD hardware trace bundles:
  - Track E1 (20 trials, Structured 4-Row Dynamic Board):
      * A3+ (`a3plus_host_atomic`): Task-Specific Host Upper Bound — outputs 2 short fields
        `POLICY <ENTITY> <HOLD|NEXT_READY>`, host executes atomically at `t_commit_ms`.
      * A4  (`a4_tool_call_kv`):    Standard `<tool_call>` with FULL DynamicCache KV prefix reuse
        and identical live trigger-time world sampler `world.snapshot_at(t_trigger_ms)`.
      * A5  (`a5_inband_rpi`):      Dedicated reserved slot `125033` single-prefill in-band splice
        calling the EXACT SAME live world sampler `world.snapshot_at(t_trigger_ms)`.
  - Track E2 (16 trials, Unstructured Mid-Inference Semantic Alert — A3+ cannot execute statically!):
      * A1  (`a1_prefill_frozen`):  Prefill-only baseline (no mid-inference live alert query).
      * A4  (`a4_tool_call_kv`):    KV-cached local `<tool_call>` fetching live alert text at trigger time.
      * A5  (`a5_inband_rpi`):      1-token `125033` in-band splice fetching live alert text at trigger time.

Strict anti-shortcut guarantees:
  - Order of arms is randomized per trial (paired crossover) after GPU warmup.
  - Every arm's live query & commit timestamp is measured by REAL `torch.cuda.synchronize()` wall-clock
    elapsed from `t_prefill_start` (= `t_vad_end` = 0 ms on the exogenous world timeline).
  - Shared deadline `DEADLINE_MS` applied uniformly: late, unparseable, or wrong commits ALL count as failures.
  - Supports `--audit-only` fail-closed recomputation from saved `runs.jsonl`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor, DynamicCache

from phase_d_omni_hardened_audit import (
    MODEL_DIR,
    RESERVED_SLOT_ID,
    parse_tool_calls_strict,
)
from phase_e_world_and_a3plus import (
    DynamicBoardWorld,
    RowState,
    WorldEvent,
    a3plus_atomic_host_execute,
    e1_gold_action_at_commit,
    e2_gold_action_at_commit,
)

ROOT = Path(__file__).resolve().parents[1]
PHASE_E_DIR = ROOT / "artifacts" / "research" / "phase-e"
MANIFEST_PATH = PHASE_E_DIR / "traces_manifest.json"
DEFAULT_SLOT_DIR = ROOT / "artifacts" / "research" / "lfm3-omni-2b" / "phase-d-reserved-slot-125033-v3"
DEFAULT_OUT = PHASE_E_DIR / "stage0-zeroshot-showdown"

DEADLINE_MS = 3500.0  # Shared hard deadline from t_vad_end (prefill start) to commit!

# ---------------------------------------------------------------------------
# Strict Parsers (single final line)
# ---------------------------------------------------------------------------
ACTION_RE = re.compile(r"(?im)^\s*ACTION\s+(EXECUTE|HOLD)\s+([A-Z0-9_-]+)\s*$")
POLICY_RE = re.compile(r"(?im)^\s*POLICY\s+([A-Z0-9_-]+)\s+(HOLD|NEXT_READY)\s*$")


def parse_e_action(text: str) -> dict:
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    ms = list(ACTION_RE.finditer(clean))
    if not ms:
        return {"action": "INVALID", "entity": None}
    m = ms[-1]
    return {"action": m.group(1).upper(), "entity": m.group(2).upper()}


def parse_a3plus_policy(text: str) -> dict:
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    ms = list(POLICY_RE.finditer(clean))
    if not ms:
        return {"entity": None, "policy": "INVALID"}
    m = ms[-1]
    return {"entity": m.group(1).upper(), "policy": m.group(2).upper()}


# ---------------------------------------------------------------------------
# Live World Sampler Payload Formatter (IDENTICAL information for A4 & A5!)
# ---------------------------------------------------------------------------
def format_live_payload_e1(trace_meta: dict, snap: dict) -> str:
    hp = trace_meta["hardware_playhead_at_vad_onset"]
    # Calibrated rule: if VAD onset occurred within first 400ms of next step, prev_step was just spoken
    eff_step = hp["prev_step"] if (hp["step_offset_ms"] < 400.0 and hp["prev_step"] is not None) else hp["dac_step"]
    rows_compact = ",".join(f"{r['idx']}:{r['name']}={r['status']}(v{r['ver']})" for r in snap["rows"])
    return f"=played_step={eff_step};dac_step={hp['dac_step']};offset_ms={int(round(hp['step_offset_ms']))};rows=[{rows_compact}]\n"


def format_live_payload_e2(trace_meta: dict, snap: dict) -> str:
    hp = trace_meta["hardware_playhead_at_vad_onset"]
    eff_step = hp["prev_step"] if (hp["step_offset_ms"] < 400.0 and hp["prev_step"] is not None) else hp["dac_step"]
    rows_compact = ",".join(f"{r['idx']}:{r['name']}={r['status']}" for r in snap["rows"])
    alert = snap.get("alert_text") or "NONE"
    return f"=played_step={eff_step};rows=[{rows_compact}];live_alert={alert}\n"


def format_narration(initial_rows: list[dict]) -> str:
    return " ".join(
        f"Step {i} covers {r['name']} which is currently {r['status']}."
        for i, r in enumerate(initial_rows, 1)
    )


LIVE_OPS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_live_ops_state",
        "description": "Read the real-time audio playback cursor, live board row statuses/versions, and live operational alert feed.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

# ---------------------------------------------------------------------------
# Fair, Parallel System Prompts (same rules, same conciseness across A3+/A4/A5)
# ---------------------------------------------------------------------------
SYS_E1_A3PLUS = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "The user refers to the step you just narrated (given by `played_step`) and states what to do if that unit's status changed:\n"
    "- If the user says to hold/stop it if changed -> policy is `HOLD`.\n"
    "- If the user says to switch/fall back to the next ready unit if changed -> policy is `NEXT_READY`.\n"
    "Identify `<ENTITY>` at `played_step` on the board and output ONLY one exact line:\n"
    "`POLICY <ENTITY> <HOLD|NEXT_READY>`"
)

SYS_E1_A4_TOOL = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "First call the tool `get_live_ops_state` to get the current `played_step` and live board rows.\n"
    "Then apply these exact rules:\n"
    "1. Let `<TARGET>` be the entity at `played_step`. Compare its live version to `v1`.\n"
    "2. If its version is still `v1` (unchanged): output `ACTION EXECUTE <TARGET>` if its status is `SAFE` or `READY`, else `ACTION HOLD <TARGET>`.\n"
    "3. If its version changed (`v2` or higher):\n"
    "   - If the user asked to hold/stop on change -> output `ACTION HOLD <TARGET>`.\n"
    "   - If the user asked to switch to the next ready unit -> scan rows 1 to 4 top-to-bottom (excluding `<TARGET>`) for the first row with status `READY` and output `ACTION EXECUTE <BACKUP>`; if none is `READY`, output `ACTION HOLD <TARGET>`.\n"
    "After receiving the tool response, output ONLY one exact line: `ACTION EXECUTE <ENTITY>` or `ACTION HOLD <ENTITY>`."
)

SYS_E1_A5_RPI = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "You previously narrated 4 steps from `Screen v1`, and the live board may have updated.\n"
    "Emit your dedicated in-band duplex runtime token FIRST to read the live `played_step` and current `rows`.\n"
    "The runtime injects `=played_step=<n>;dac_step=<d>;offset_ms=<ms>;rows=[...]\\n` in-band.\n"
    "Then apply these exact rules:\n"
    "1. Let `<TARGET>` be the entity at `played_step`. Compare its live version to `v1`.\n"
    "2. If its version is still `v1` (unchanged): output `ACTION EXECUTE <TARGET>` if its status is `SAFE` or `READY`, else `ACTION HOLD <TARGET>`.\n"
    "3. If its version changed (`v2` or higher):\n"
    "   - If the user asked to hold/stop on change -> output `ACTION HOLD <TARGET>`.\n"
    "   - If the user asked to switch to the next ready unit -> scan rows 1 to 4 top-to-bottom (excluding `<TARGET>`) for the first row with status `READY` and output `ACTION EXECUTE <BACKUP>`; if none is `READY`, output `ACTION HOLD <TARGET>`.\n"
    "Output ONLY the concise final line: `ACTION EXECUTE <ENTITY>` or `ACTION HOLD <ENTITY>`."
)

SYS_E2_A1_FROZEN = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "Identify `<TARGET>` at `played_step` on Screen v1 and check the alert feed shown on the image.\n"
    "Output ONLY one exact line: `ACTION EXECUTE <TARGET>` (if SAFE/READY and no urgent abort alert for `<TARGET>`) or `ACTION HOLD <TARGET>`."
)

SYS_E2_A4_TOOL = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "First call `get_live_ops_state` to read `played_step`, live `rows`, and `live_alert`.\n"
    "Then decide for `<TARGET>` at `played_step`:\n"
    "- Default from status: `SAFE`/`READY` -> `EXECUTE`, `HOLD`/`ALERT` -> `HOLD`.\n"
    "- Read `live_alert` carefully:\n"
    "  * Urgent fault / abort / interlock / halt warning specifically for `<TARGET>` -> override to `ACTION HOLD <TARGET>`.\n"
    "  * Explicit supervisor / engineer safety clearance specifically for `<TARGET>` -> override to `ACTION EXECUTE <TARGET>`.\n"
    "  * Benign routine heartbeat / normal sync OR alert about a DIFFERENT entity -> keep default action for `<TARGET>`.\n"
    "After receiving the tool response, output ONLY one exact line: `ACTION EXECUTE <TARGET>` or `ACTION HOLD <TARGET>`."
)

SYS_E2_A5_RPI = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "Emit your dedicated in-band duplex runtime token FIRST to read live `played_step`, `rows`, and `live_alert`.\n"
    "The runtime injects `=played_step=<n>;rows=[...];live_alert=<text>\\n` in-band.\n"
    "Then decide for `<TARGET>` at `played_step`:\n"
    "- Default from status: `SAFE`/`READY` -> `EXECUTE`, `HOLD`/`ALERT` -> `HOLD`.\n"
    "- Read `live_alert` carefully:\n"
    "  * Urgent fault / abort / interlock / halt warning specifically for `<TARGET>` -> override to `ACTION HOLD <TARGET>`.\n"
    "  * Explicit supervisor / engineer safety clearance specifically for `<TARGET>` -> override to `ACTION EXECUTE <TARGET>`.\n"
    "  * Benign routine heartbeat / normal sync OR alert about a DIFFERENT entity -> keep default action for `<TARGET>`.\n"
    "Output ONLY the concise final line: `ACTION EXECUTE <TARGET>` or `ACTION HOLD <TARGET>`."
)


# ---------------------------------------------------------------------------
# Core Inference Runners (ALL using REAL CUDA-sync wall-clock + single prefill!)
# ---------------------------------------------------------------------------
def _build_base_conv(sys_prompt: str, img: Image.Image, narration: str, user_wav: Path, extra_user_text: str | None = None) -> list[dict]:
    u_content: list[dict] = [{"type": "audio", "audio": str(user_wav)}]
    if extra_user_text:
        u_content.append({"type": "text", "text": extra_user_text})
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": narration},
        {"role": "user", "content": u_content},
    ]


@torch.inference_mode()
def run_arm_a3plus_or_a1(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    arm_kind: str,  # "a3plus" or "a1"
    max_new_tokens: int = 24,
) -> dict:
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    hp = trace_meta["hardware_playhead_at_vad_onset"]
    eff_step = hp["prev_step"] if (hp["step_offset_ms"] < 400.0 and hp["prev_step"] is not None) else hp["dac_step"]
    extra_txt = f"[Host playhead at barge-in: played_step={eff_step}]"
    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    sys_p = SYS_E1_A3PLUS if arm_kind == "a3plus" else SYS_E2_A1_FROZEN
    conv = _build_base_conv(sys_p, img, format_narration(trace_meta["initial_rows"]), user_wav, extra_user_text=extra_txt)

    inputs = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    embed_tokens = base_omni.get_input_embeddings()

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
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    cache = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
    gen_ids = []
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
        out = base_omni.model(inputs_embeds=embed_tokens(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += 1
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    torch.cuda.synchronize()
    t_commit_ms = (time.perf_counter() - t0) * 1000.0
    raw_text = tok.decode(gen_ids, skip_special_tokens=False)
    del cache, out, inputs
    commit_snap = world.snapshot_at(t_commit_ms)

    if arm_kind == "a3plus":
        pol = parse_a3plus_policy(raw_text)
        narr_vers = {r["name"]: r["ver"] for r in trace_meta["initial_rows"]}
        narr_stats = {r["name"]: r["status"] for r in trace_meta["initial_rows"]}
        pred_action = a3plus_atomic_host_execute(narr_vers, narr_stats, commit_snap, pol["entity"] or "", pol["policy"])
        return {
            "raw_text": raw_text,
            "parsed_policy": pol,
            "pred_action": pred_action,
            "prefill_ms": round(prefill_ms, 2),
            "trigger_ms": None,
            "inject_or_tool_ms": 0.0,
            "commit_ms": round(t_commit_ms, 2),
            "last_read_to_commit_ms": 0.0,  # Atomic host read at commit!
            "gen_tokens": len(gen_ids),
            "gen_token_ids": gen_ids,
            "emitted_125033": RESERVED_SLOT_ID in gen_ids,
            "commit_snap": commit_snap,
        }
    else:
        pred_action = parse_e_action(raw_text)
        return {
            "raw_text": raw_text,
            "pred_action": pred_action,
            "prefill_ms": round(prefill_ms, 2),
            "trigger_ms": None,
            "inject_or_tool_ms": 0.0,
            "commit_ms": round(t_commit_ms, 2),
            "last_read_to_commit_ms": round(t_commit_ms, 2),
            "gen_tokens": len(gen_ids),
            "gen_token_ids": gen_ids,
            "emitted_125033": RESERVED_SLOT_ID in gen_ids,
            "commit_snap": commit_snap,
        }


@torch.inference_mode()
def run_arm_a5_inband_rpi(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    track: str,
    max_new_tokens: int = 36,
) -> dict:
    """A5: Single-prefill in-band reserved slot 125033 with LIVE trigger-time world sampling."""
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    sys_p = SYS_E1_A5_RPI if track == "E1" else SYS_E2_A5_RPI
    conv = _build_base_conv(sys_p, img, format_narration(trace_meta["initial_rows"]), user_wav)

    inputs = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    embed_tokens = base_omni.get_input_embeddings()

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
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    cache = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    triggered = False
    trigger_ms = None
    inject_ms = None
    sampled_snap = None
    payload_str = None
    running_text = ""
    gen_tokens = 0
    gen_token_ids: list[int] = []

    for _ in range(max_new_tokens):
        if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
            break
        gen_tokens += 1
        gen_token_ids.append(int(next_tok))
        if next_tok == RESERVED_SLOT_ID:
            running_text += "<|rt_duplex|>"
        else:
            running_text += tok.decode([next_tok], skip_special_tokens=False)

        if (not triggered) and next_tok == RESERVED_SLOT_ID:
            triggered = True
            torch.cuda.synchronize()
            t_trig = time.perf_counter()
            trigger_ms = (t_trig - t0) * 1000.0
            # TRUE LIVE SAMPLING AT TRIGGER MOMENT!
            sampled_snap = world.snapshot_at(trigger_ms)
            payload_str = (
                format_live_payload_e1(trace_meta, sampled_snap)
                if track == "E1"
                else format_live_payload_e2(trace_meta, sampled_snap)
            )
            pay_ids = tok.encode(payload_str, add_special_tokens=False)
            step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
            n_new = step_ids.shape[1]
            p_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)
            out = base_omni.model(inputs_embeds=embed_tokens(step_ids), position_ids=p_ids, use_cache=True, past_key_values=cache)
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
            torch.cuda.synchronize()
            inject_ms = (time.perf_counter() - t_trig) * 1000.0
            cache = out.past_key_values
            cur_pos += n_new
            running_text += payload_str
            continue

        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
        out = base_omni.model(inputs_embeds=embed_tokens(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += 1
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    torch.cuda.synchronize()
    t_commit_ms = (time.perf_counter() - t0) * 1000.0
    del cache, out, inputs
    commit_snap = world.snapshot_at(t_commit_ms)
    pred_action = parse_e_action(running_text)

    return {
        "raw_text": running_text,
        "pred_action": pred_action,
        "triggered_125033": triggered,
        "prefill_ms": round(prefill_ms, 2),
        "trigger_ms": round(trigger_ms, 2) if trigger_ms is not None else None,
        "inject_or_tool_ms": round(inject_ms, 2) if inject_ms is not None else None,
        "commit_ms": round(t_commit_ms, 2),
        "last_read_to_commit_ms": round(t_commit_ms - trigger_ms, 2) if trigger_ms is not None else round(t_commit_ms, 2),
        "post_read_world_changed": bool(sampled_snap is not None and (sampled_snap["rows"] != commit_snap["rows"] or sampled_snap.get("alert_text") != commit_snap.get("alert_text"))),
        "injected_or_tool_payload": payload_str,
        "gen_tokens": gen_tokens,
        "gen_token_ids": gen_token_ids,
        "sampled_snap": sampled_snap,
        "commit_snap": commit_snap,
    }


@torch.inference_mode()
def run_arm_a4_tool_call_kv(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    track: str,
    max_turn1_tokens: int = 48,
    max_turn2_tokens: int = 32,
) -> dict:
    """A4: Fair KV-cached local `<tool_call>` calling the EXACT SAME live world sampler!

    Uses full DynamicCache prefix reuse (ZERO audio/vision re-prefill):
      1. Prefill Audio+Vision with `tools=[LIVE_OPS_TOOL]`.
      2. Decode Turn 1 until `<|im_end|>` / EOS (generating `<tool_call><function=get_live_ops_state>...</tool_call>`).
      3. At that exact millisecond, sample `world.snapshot_at(t_trigger_ms)` LIVE.
      4. Append standard LFM3 tool-response turn tokens directly into the EXISTING DynamicCache!
      5. Decode final `ACTION ...` line.
    """
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    sys_p = SYS_E1_A4_TOOL if track == "E1" else SYS_E2_A4_TOOL
    conv = _build_base_conv(sys_p, img, format_narration(trace_meta["initial_rows"]), user_wav)

    inputs = processor.apply_chat_template(
        conv, tools=[LIVE_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    embed_tokens = base_omni.get_input_embeddings()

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
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    cache = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    t1_ids = []
    for _ in range(max_turn1_tokens):
        if next_tok in eos_ids:
            break
        t1_ids.append(next_tok)
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
        out = base_omni.model(inputs_embeds=embed_tokens(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += 1
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

    t1_txt = tok.decode(t1_ids, skip_special_tokens=False)
    calls = parse_tool_calls_strict(t1_txt)
    called_tool = (len(calls) == 1 and calls[0]["function"] == "get_live_ops_state")

    trigger_ms = None
    tool_feed_ms = None
    sampled_snap = None
    payload_str = None
    t2_txt = ""
    t2_ids = []

    if called_tool:
        torch.cuda.synchronize()
        t_trig = time.perf_counter()
        trigger_ms = (t_trig - t0) * 1000.0
        # TRUE LIVE SAMPLING AT TOOL DISPATCH MOMENT!
        sampled_snap = world.snapshot_at(trigger_ms)
        payload_str = (
            format_live_payload_e1(trace_meta, sampled_snap)
            if track == "E1"
            else format_live_payload_e2(trace_meta, sampled_snap)
        ).lstrip("=").strip()
        # Standard LFM3 tool response turn continuation appended straight onto EXISTING KV cache!
        tool_turn_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{payload_str}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        cont_ids = tok.encode(tool_turn_str, add_special_tokens=False)
        cont_t = torch.tensor([cont_ids], dtype=torch.long, device=model.device)
        n_c = cont_t.shape[1]
        p_ids = torch.arange(cur_pos, cur_pos + n_c, device=model.device).unsqueeze(0)
        out = base_omni.model(inputs_embeds=embed_tokens(cont_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        cur_pos += n_c
        next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        torch.cuda.synchronize()
        tool_feed_ms = (time.perf_counter() - t_trig) * 1000.0

        for _ in range(max_turn2_tokens):
            if next_tok in eos_ids:
                break
            t2_ids.append(next_tok)
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
            p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
            out = base_omni.model(inputs_embeds=embed_tokens(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
        t2_txt = tok.decode(t2_ids, skip_special_tokens=False)

    torch.cuda.synchronize()
    t_commit_ms = (time.perf_counter() - t0) * 1000.0
    del cache, out, inputs
    commit_snap = world.snapshot_at(t_commit_ms)
    pred_action = parse_e_action(t2_txt if called_tool else t1_txt)

    return {
        "turn1_text": t1_txt,
        "turn2_text": t2_txt,
        "called_tool": called_tool,
        "emitted_125033": (RESERVED_SLOT_ID in t1_ids) or (RESERVED_SLOT_ID in t2_ids),
        "pred_action": pred_action,
        "prefill_ms": round(prefill_ms, 2),
        "trigger_ms": round(trigger_ms, 2) if trigger_ms is not None else None,
        "inject_or_tool_ms": round(tool_feed_ms, 2) if tool_feed_ms is not None else None,
        "commit_ms": round(t_commit_ms, 2),
        "last_read_to_commit_ms": round(t_commit_ms - trigger_ms, 2) if trigger_ms is not None else round(t_commit_ms, 2),
        "post_read_world_changed": bool(sampled_snap is not None and (sampled_snap["rows"] != commit_snap["rows"] or sampled_snap.get("alert_text") != commit_snap.get("alert_text"))),
        "injected_or_tool_payload": payload_str,
        "turn1_tokens": len(t1_ids),
        "turn2_tokens": len(t2_ids),
        "turn1_token_ids": [int(x) for x in t1_ids],
        "turn2_token_ids": [int(x) for x in t2_ids],
        "sampled_snap": sampled_snap,
        "commit_snap": commit_snap,
    }


DEADLINE_CURVE_MS = (700, 900, 1200, 1500, 3500)


def exact_mcnemar_p(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def summarize_runs(records: list[dict]) -> dict:
    def _p95(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2)

    out: dict[str, dict] = {}
    for track in ("E1", "E2"):
        t_recs = [r for r in records if r["track"] == track]
        if not t_recs:
            continue
        by_arm: dict[str, list[dict]] = {}
        for r in t_recs:
            by_arm.setdefault(r["arm"], []).append(r)
        out[track] = {}
        for arm, items in sorted(by_arm.items()):
            commits = [float(r["commit_ms"]) for r in items]
            reads = [float(r["last_read_to_commit_ms"]) for r in items]
            trigs = [float(r["trigger_ms"]) for r in items if r.get("trigger_ms") is not None]
            injs = [float(r["inject_or_tool_ms"]) for r in items if r.get("inject_or_tool_ms") is not None]
            curve = {
                f"D{d}ms": sum(1 for r in items if r["correct_any_time"] and float(r["commit_ms"]) <= d)
                for d in DEADLINE_CURVE_MS
            }
            out[track][arm] = {
                "n": len(items),
                "correct_within_deadline": sum(1 for r in items if r["correct_within_deadline"]),
                "correct_any_time": sum(1 for r in items if r["correct_any_time"]),
                "deadline_curve_correct": curve,
                "deadline_misses": sum(1 for r in items if float(r["commit_ms"]) > DEADLINE_MS),
                "invalid_parse": sum(1 for r in items if r["pred_action"]["action"] == "INVALID"),
                "triggered_or_called": sum(1 for r in items if r.get("triggered_or_called", False)),
                "post_read_world_changed": sum(1 for r in items if r.get("detail", {}).get("post_read_world_changed", False)),
                "commit_ms_p50": round(statistics.median(commits), 2) if commits else None,
                "commit_ms_p95": _p95(commits),
                "trigger_ms_p50": round(statistics.median(trigs), 2) if trigs else None,
                "inject_or_tool_ms_p50": round(statistics.median(injs), 2) if injs else None,
                "last_read_to_commit_p50": round(statistics.median(reads), 2) if reads else None,
            }
    return out


def compute_paired_comparisons(records: list[dict]) -> dict:
    pairs_spec = [
        ("E1", "a5_inband_rpi", "a4_tool_call_kv"),
        ("E1", "a5_inband_rpi", "a3plus_host_atomic"),
        ("E2", "a5_inband_rpi", "a4_tool_call_kv"),
        ("E2", "a5_inband_rpi", "a1_prefill_frozen"),
    ]
    res = {}
    for track, arm_a, arm_b in pairs_spec:
        ma = {r["trial_id"]: r for r in records if r["track"] == track and r["arm"] == arm_a}
        mb = {r["trial_id"]: r for r in records if r["track"] == track and r["arm"] == arm_b}
        common = sorted(set(ma) & set(mb))
        if not common:
            continue
        diffs_ms = [float(ma[t]["commit_ms"]) - float(mb[t]["commit_ms"]) for t in common]
        ratios = [float(mb[t]["commit_ms"]) / max(1.0, float(ma[t]["commit_ms"])) for t in common]
        dl_stats = {}
        for d in (900, 1200, 3500):
            wa = sum(1 for t in common if (ma[t]["correct_any_time"] and ma[t]["commit_ms"] <= d) and not (mb[t]["correct_any_time"] and mb[t]["commit_ms"] <= d))
            wb = sum(1 for t in common if (mb[t]["correct_any_time"] and mb[t]["commit_ms"] <= d) and not (ma[t]["correct_any_time"] and ma[t]["commit_ms"] <= d))
            dl_stats[f"D{d}ms"] = {
                "a_wins": wa,
                "b_wins": wb,
                "ties": len(common) - wa - wb,
                "mcnemar_p": exact_mcnemar_p(wa, wb),
            }
        res[f"{track}:{arm_a}_vs_{arm_b}"] = {
            "n_pairs": len(common),
            "paired_commit_diff_a_minus_b_p50_ms": round(statistics.median(diffs_ms), 2),
            "paired_speedup_b_over_a_p50": round(statistics.median(ratios), 3),
            "by_deadline": dl_stats,
        }
    return res


def _load_arm_model(model_dir: Path, arm_dir: Path | None, load_slot: bool):
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    ).eval()
    if arm_dir is None:
        return base_model
    model = PeftModel.from_pretrained(base_model, str(arm_dir / "adapter")).eval()
    if load_slot:
        slot_ckpt = torch.load(arm_dir / "reserved_slot_125033.pt", map_location="cuda:0", weights_only=True)
        slot_vec = slot_ckpt["vector"].to(device="cuda:0", dtype=base_model.get_input_embeddings().weight.dtype)
        with torch.no_grad():
            model.base_model.model.get_input_embeddings().weight[RESERVED_SLOT_ID].copy_(slot_vec)
    return model


def _eval_one_arm_on_trials(model, processor, trials_subset: list[dict], arm: str, records: list[dict], fh) -> None:
    # Warmup GPU kernels for this loaded model before timed trials!
    w0 = DynamicBoardWorld(
        trial_id="warmup",
        initial_rows=[RowState(**r) for r in trials_subset[0]["initial_rows"]],
        events=[WorldEvent(**e) for e in trials_subset[0]["events"]],
    )
    if arm == "a3plus_host_atomic":
        _ = run_arm_a3plus_or_a1(model, processor, trials_subset[0], w0, "a3plus")
    elif arm == "a1_prefill_frozen":
        _ = run_arm_a3plus_or_a1(model, processor, trials_subset[0], w0, "a1")
    elif arm == "a4_tool_call_kv":
        _ = run_arm_a4_tool_call_kv(model, processor, trials_subset[0], w0, trials_subset[0]["track"])
    else:
        _ = run_arm_a5_inband_rpi(model, processor, trials_subset[0], w0, trials_subset[0]["track"])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    for idx, tm in enumerate(trials_subset, 1):
        track = tm["track"]
        init_rows = [RowState(**r) for r in tm["initial_rows"]]
        events = [WorldEvent(**e) for e in tm["events"]]
        world = DynamicBoardWorld(trial_id=tm["trial_id"], initial_rows=init_rows, events=events)

        if arm == "a3plus_host_atomic":
            res = run_arm_a3plus_or_a1(model, processor, tm, world, "a3plus")
            trig_flag = True
        elif arm == "a1_prefill_frozen":
            res = run_arm_a3plus_or_a1(model, processor, tm, world, "a1")
            trig_flag = False
        elif arm == "a4_tool_call_kv":
            res = run_arm_a4_tool_call_kv(model, processor, tm, world, track)
            trig_flag = res["called_tool"]
        else:
            res = run_arm_a5_inband_rpi(model, processor, tm, world, track)
            trig_flag = res["triggered_125033"]

        gold = (
            e1_gold_action_at_commit(init_rows, res["commit_snap"], tm["gold_target_entity"], tm["gold_on_change_policy"])
            if track == "E1"
            else e2_gold_action_at_commit(res["commit_snap"], tm["gold_target_entity"])
        )
        ok_any = (res["pred_action"] == gold)
        ok_dl = bool(ok_any and res["commit_ms"] <= DEADLINE_MS)
        rec = {
            "trial_id": tm["trial_id"],
            "track": track,
            "regime": tm["regime"],
            "arm": arm,
            "gold_target_step": tm["gold_target_step"],
            "gold_target_entity": tm["gold_target_entity"],
            "gold_action_at_commit": gold,
            "pred_action": res["pred_action"],
            "correct_any_time": ok_any,
            "correct_within_deadline": ok_dl,
            "triggered_or_called": bool(trig_flag),
            "prefill_ms": res["prefill_ms"],
            "trigger_ms": res["trigger_ms"],
            "inject_or_tool_ms": res["inject_or_tool_ms"],
            "commit_ms": res["commit_ms"],
            "last_read_to_commit_ms": res["last_read_to_commit_ms"],
            "detail": {k: v for k, v in res.items() if k not in ("commit_snap", "sampled_snap")},
        }
        records.append(rec)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        if idx % 6 == 0 or idx == len(trials_subset):
            ok_so_far = sum(1 for r in records if r["arm"] == arm and r["correct_within_deadline"])
            tot_so_far = sum(1 for r in records if r["arm"] == arm)
            print(f"[{arm}] {idx:2d}/{len(trials_subset)} {tm['trial_id']:<30s} | ok={ok_so_far}/{tot_so_far} | t={res['commit_ms']:.0f}ms trig={trig_flag}", flush=True)
        torch.cuda.empty_cache()


def strict_audit_showdown(
    manifest_path: Path,
    runs_path: Path,
    summary_path: Path,
    require_forensic_tokens: bool = False,
    require_per_track_counterbalanced: bool = False,
) -> None:
    """Independent tamper-detecting audit: NEVER trusts stored correct_* or gold_action_at_commit!

    Enforces:
      1. Manifest scale consistency + unique manifest trial_ids + exact 1-to-1 coverage of frozen
         track-design (trial_id, arm) pairs (never derived from untrusted runs.jsonl!).
      2. Timing invariants (prefill <= trigger <= commit, last_read_to_commit == commit - trigger),
         raw re-derivation of pred_action, commit_snap, gold_action_at_commit,
         post_read_world_changed, live payload (including inline A5 raw_text payload!),
         token-ID AutoTokenizer decode consistency (mandatory when require_forensic_tokens=True),
         and actual per-track counterbalanced block order (mandatory when claimed or required).
      3. Strict equality of summary.deadline_ms, summary.by_track_and_arm, AND summary.paired_comparisons.
    """
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_trials = mf["trials"]
    assert len(raw_trials) == int(mf["n_trials"]), f"Manifest n_trials mismatch: {len(raw_trials)} vs {mf['n_trials']}"
    assert sum(1 for t in raw_trials if t["track"] == "E1") == int(mf["n_e1"]), "Manifest n_e1 mismatch!"
    assert sum(1 for t in raw_trials if t["track"] == "E2") == int(mf["n_e2"]), "Manifest n_e2 mismatch!"

    trials_by_id: dict[str, dict] = {}
    for t in raw_trials:
        tid = t["trial_id"]
        assert tid not in trials_by_id, f"Duplicate trial_id in manifest: {tid}"
        trials_by_id[tid] = t

    recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert float(saved.get("deadline_ms", -1)) == float(DEADLINE_MS), f"Summary deadline_ms mismatch: {saved.get('deadline_ms')}"

    # 1. Derive expected (trial_id, arm) set strictly from frozen track design + manifest tracks
    frozen_arms_for_track = {
        "E1": ("a3plus_host_atomic", "a4_tool_call_kv", "a5_inband_rpi"),
        "E2": ("a1_prefill_frozen", "a4_tool_call_kv", "a5_inband_rpi"),
    }
    expected_pairs: set[tuple[str, str]] = set()
    present_tracks: set[str] = set()
    for t in raw_trials:
        tr = t["track"]
        assert tr in frozen_arms_for_track, f"Unsupported track in manifest: {tr}"
        present_tracks.add(tr)
        for arm in frozen_arms_for_track[tr]:
            expected_pairs.add((t["trial_id"], arm))

    seen_pairs: set[tuple[str, str]] = set()
    for r in recs:
        tid = r["trial_id"]
        arm = r["arm"]
        assert tid in trials_by_id, f"Unmanifested trial_id in runs.jsonl: {tid}"
        tm = trials_by_id[tid]
        assert r["track"] == tm["track"], f"Track mismatch for {tid}: {r['track']} != {tm['track']}"
        pair = (tid, arm)
        assert pair not in seen_pairs, f"Duplicate (trial_id, arm) pair in runs.jsonl: {pair}"
        seen_pairs.add(pair)

    missing_pairs = sorted(expected_pairs - seen_pairs)
    extra_pairs = sorted(seen_pairs - expected_pairs)
    assert not missing_pairs, f"Missing expected (trial_id, arm) pairs: {missing_pairs[:10]} (total {len(missing_pairs)})"
    assert not extra_pairs, f"Unexpected extra (trial_id, arm) pairs: {extra_pairs[:10]}"

    # 1b. If summary claims or caller requires per-track counterbalanced blocks, verify EXACT runs.jsonl disk order!
    if require_per_track_counterbalanced:
        assert saved.get("per_track_counterbalanced") is True, "Missing required per_track_counterbalanced=True!"
    if saved.get("per_track_counterbalanced"):
        block_orders = saved.get("block_arm_orders")
        assert isinstance(block_orders, list) and len(block_orders) == 2, "Invalid block_arm_orders!"
        expected_arms = {arm for (_, arm) in expected_pairs}
        assert len(block_orders[0]) == len(expected_arms) and set(block_orders[0]) == expected_arms, (
            f"block_arm_orders[0] does not match exact active arms {sorted(expected_arms)}: {block_orders[0]}"
        )
        assert block_orders[1] == list(reversed(block_orders[0])), "Block 2 order is not exact reverse of Block 1!"
        e1_ids = [t["trial_id"] for t in raw_trials if t["track"] == "E1"]
        e2_ids = [t["trial_id"] for t in raw_trials if t["track"] == "E2"]
        h1, h2 = len(e1_ids) // 2, len(e2_ids) // 2
        expected_order: list[tuple[str, str]] = []
        for b_idx, arm_order in enumerate(block_orders):
            for arm in arm_order:
                if arm == "a3plus_host_atomic":
                    sub_ids = e1_ids[:h1] if b_idx == 0 else e1_ids[h1:]
                elif arm == "a1_prefill_frozen":
                    sub_ids = e2_ids[:h2] if b_idx == 0 else e2_ids[h2:]
                else:
                    sub_ids = (e1_ids[:h1] + e2_ids[:h2]) if b_idx == 0 else (e1_ids[h1:] + e2_ids[h2:])
                for tid in sub_ids:
                    expected_order.append((tid, arm))
        actual_order = [(r["trial_id"], r["arm"]) for r in recs]
        assert actual_order == expected_order, "runs.jsonl execution order does not match claimed block_arm_orders!"

    # 2. Independently re-derive every single record from raw text + manifest world events
    from transformers import AutoTokenizer
    audit_tok = None
    if require_forensic_tokens or any(
        any(k in r.get("detail", {}) for k in ("gen_token_ids", "turn1_token_ids", "turn2_token_ids"))
        for r in recs
    ):
        audit_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)

    rederived_recs: list[dict] = []
    for r in recs:
        tm = trials_by_id[r["trial_id"]]
        track = tm["track"]
        arm = r["arm"]
        init_rows = [RowState(**row) for row in tm["initial_rows"]]
        events = [WorldEvent(**ev) for ev in tm["events"]]
        world = DynamicBoardWorld(trial_id=tm["trial_id"], initial_rows=init_rows, events=events)

        prefill_ms = float(r["prefill_ms"])
        commit_ms = float(r["commit_ms"])
        last_read_ms = float(r["last_read_to_commit_ms"])
        assert prefill_ms > 0.0 and commit_ms >= prefill_ms, f"Invalid timing order on {r['trial_id']} {arm}"
        if r.get("trigger_ms") is not None:
            trig_ms = float(r["trigger_ms"])
            assert prefill_ms <= trig_ms <= commit_ms, f"Invalid trigger_ms order on {r['trial_id']} {arm}"
            assert abs((commit_ms - trig_ms) - last_read_ms) <= 0.02, (
                f"Timing mismatch commit-trigger != last_read_to_commit on {r['trial_id']} {arm}"
            )
        elif arm in ("a1_prefill_frozen", "a5_inband_rpi", "a4_tool_call_kv"):
            assert abs(commit_ms - last_read_ms) <= 0.02, f"Untriggered last_read_to_commit mismatch on {r['trial_id']} {arm}"

        commit_snap = world.snapshot_at(commit_ms)
        gold = (
            e1_gold_action_at_commit(init_rows, commit_snap, tm["gold_target_entity"], tm["gold_on_change_policy"])
            if track == "E1"
            else e2_gold_action_at_commit(commit_snap, tm["gold_target_entity"])
        )
        assert r["gold_action_at_commit"] == gold, (
            f"Tampered/mismatched gold_action_at_commit on {r['trial_id']} {arm}: "
            f"stored={r['gold_action_at_commit']} vs recomputed={gold}"
        )

        det = r.get("detail", {})
        for tk in ("prefill_ms", "trigger_ms", "commit_ms", "last_read_to_commit_ms"):
            assert tk in r and tk in det, f"Missing required timing key {tk} on {r['trial_id']} {arm}"
            assert type(det[tk]) is type(r[tk]) and det[tk] == r[tk], (
                f"Top-level vs detail.{tk} mismatch on {r['trial_id']} {arm}: {r[tk]!r} vs {det[tk]!r}"
            )

        def _check_valid_ids(ids: list, label: str) -> None:
            assert isinstance(ids, list), f"{label} not a list on {r['trial_id']} {arm}"
            assert all(type(x) is int and 0 <= x < 128000 for x in ids), (
                f"Out-of-range or non-int token ID in {label} on {r['trial_id']} {arm}"
            )

        if arm == "a3plus_host_atomic":
            pol = parse_a3plus_policy(det["raw_text"])
            narr_vers = {row["name"]: row["ver"] for row in tm["initial_rows"]}
            narr_stats = {row["name"]: row["status"] for row in tm["initial_rows"]}
            pred = a3plus_atomic_host_execute(narr_vers, narr_stats, commit_snap, pol["entity"] or "", pol["policy"])
            trig_ok = True
            assert r.get("trigger_ms") is None, f"Unexpected trigger_ms on A3+ {r['trial_id']}"
            if require_forensic_tokens:
                assert "gen_token_ids" in det, f"Missing gen_token_ids on {r['trial_id']} {arm}"
            if "gen_token_ids" in det:
                _check_valid_ids(det["gen_token_ids"], "gen_token_ids")
                assert len(det["gen_token_ids"]) == int(det["gen_tokens"]) > 0
                assert RESERVED_SLOT_ID not in det["gen_token_ids"]
                assert audit_tok.decode(det["gen_token_ids"], skip_special_tokens=False) == det["raw_text"], f"Token decode mismatch on {r['trial_id']} {arm}"
        elif arm == "a4_tool_call_kv":
            calls = parse_tool_calls_strict(det["turn1_text"])
            called_tool = (len(calls) == 1 and calls[0]["function"] == "get_live_ops_state")
            assert bool(det.get("called_tool")) == called_tool, f"A4 called_tool mismatch on {r['trial_id']}"
            pred = parse_e_action(det["turn2_text"] if called_tool else det["turn1_text"])
            trig_ok = called_tool
            assert (r.get("trigger_ms") is not None) == called_tool, f"A4 trigger_ms nullability contradicts called_tool on {r['trial_id']}"
            if require_forensic_tokens:
                assert "turn1_token_ids" in det and "turn2_token_ids" in det and "injected_or_tool_payload" in det, (
                    f"Missing mandatory forensic fields on {r['trial_id']} {arm}"
                )
            if "turn1_token_ids" in det:
                _check_valid_ids(det["turn1_token_ids"], "turn1_token_ids")
                assert len(det["turn1_token_ids"]) == int(det["turn1_tokens"]) > 0
                assert RESERVED_SLOT_ID not in det["turn1_token_ids"]
                assert audit_tok.decode(det["turn1_token_ids"], skip_special_tokens=False) == det["turn1_text"], f"A4 turn1 decode mismatch on {r['trial_id']}"
            if "turn2_token_ids" in det:
                _check_valid_ids(det["turn2_token_ids"], "turn2_token_ids")
                assert len(det["turn2_token_ids"]) == int(det["turn2_tokens"])
                if called_tool:
                    assert len(det["turn2_token_ids"]) > 0
                assert RESERVED_SLOT_ID not in det["turn2_token_ids"]
                assert audit_tok.decode(det["turn2_token_ids"], skip_special_tokens=False) == det["turn2_text"], f"A4 turn2 decode mismatch on {r['trial_id']}"
        elif arm == "a5_inband_rpi":
            pred = parse_e_action(det["raw_text"])
            trig_ok = "<|rt_duplex|>" in det["raw_text"]
            assert bool(det.get("triggered_125033")) == trig_ok, f"A5 trigger mismatch on {r['trial_id']}"
            assert (r.get("trigger_ms") is not None) == trig_ok, f"A5 trigger_ms nullability contradicts triggered_125033 on {r['trial_id']}"
            if require_forensic_tokens:
                assert "gen_token_ids" in det and "injected_or_tool_payload" in det, (
                    f"Missing mandatory forensic fields on {r['trial_id']} {arm}"
                )
            if "gen_token_ids" in det:
                ids = det["gen_token_ids"]
                _check_valid_ids(ids, "gen_token_ids")
                assert len(ids) == int(det["gen_tokens"]) > 0
                assert (RESERVED_SLOT_ID in ids) == trig_ok
                if trig_ok:
                    pos = ids.index(RESERVED_SLOT_ID)
                    rebuilt = (
                        audit_tok.decode(ids[:pos], skip_special_tokens=False)
                        + "<|rt_duplex|>"
                        + (det.get("injected_or_tool_payload") or "")
                        + audit_tok.decode(ids[pos + 1:], skip_special_tokens=False)
                    )
                    assert rebuilt == det["raw_text"], f"A5 token+payload decode mismatch on {r['trial_id']}"
                else:
                    assert audit_tok.decode(ids, skip_special_tokens=False) == det["raw_text"], f"A5 non-trig decode mismatch on {r['trial_id']}"
        elif arm == "a1_prefill_frozen":
            pred = parse_e_action(det["raw_text"])
            trig_ok = False
            assert r.get("trigger_ms") is None, f"Unexpected trigger_ms on A1 {r['trial_id']}"
            if require_forensic_tokens:
                assert "gen_token_ids" in det, f"Missing gen_token_ids on {r['trial_id']} {arm}"
            if "gen_token_ids" in det:
                _check_valid_ids(det["gen_token_ids"], "gen_token_ids")
                assert len(det["gen_token_ids"]) == int(det["gen_tokens"]) > 0
                assert RESERVED_SLOT_ID not in det["gen_token_ids"]
                assert audit_tok.decode(det["gen_token_ids"], skip_special_tokens=False) == det["raw_text"], f"A1 token decode mismatch on {r['trial_id']}"
        else:
            raise AssertionError(f"Unknown arm: {arm}")

        assert r["pred_action"] == pred, (
            f"Tampered/mismatched pred_action on {r['trial_id']} {arm}: stored={r['pred_action']} vs reparsed={pred}"
        )
        assert bool(r["triggered_or_called"]) == bool(trig_ok), f"triggered_or_called mismatch on {r['trial_id']} {arm}"

        # Re-verify post_read_world_changed AND exact live payload whenever trigger_ms is recorded
        post_changed = False
        if r.get("trigger_ms") is not None:
            sampled_snap = world.snapshot_at(float(r["trigger_ms"]))
            post_changed = bool(
                sampled_snap["rows"] != commit_snap["rows"]
                or sampled_snap.get("alert_text") != commit_snap.get("alert_text")
            )
            assert bool(det.get("post_read_world_changed", False)) == post_changed, (
                f"post_read_world_changed mismatch on {r['trial_id']} {arm}"
            )
            exp_pay = (
                format_live_payload_e1(tm, sampled_snap)
                if track == "E1"
                else format_live_payload_e2(tm, sampled_snap)
            )
            if arm == "a5_inband_rpi" and trig_ok:
                # Even on Stage 2 (without injected_or_tool_payload field), verify inline payload in raw_text!
                after_tag = det["raw_text"].split("<|rt_duplex|>", 1)[1]
                assert after_tag.startswith(exp_pay), (
                    f"Inline A5 raw_text payload mismatch on {r['trial_id']}: expected prefix {exp_pay!r}"
                )
            if "injected_or_tool_payload" in det:
                chk_pay = exp_pay.lstrip("=").strip() if arm == "a4_tool_call_kv" else exp_pay
                assert det["injected_or_tool_payload"] == chk_pay, (
                    f"Tampered/mismatched live payload on {r['trial_id']} {arm}: "
                    f"stored={det['injected_or_tool_payload']!r} vs recomputed={chk_pay!r}"
                )
        elif "injected_or_tool_payload" in det:
            assert det["injected_or_tool_payload"] is None, f"Unexpected payload when trigger_ms is None on {r['trial_id']} {arm}"

        ok_any = (pred == gold)
        ok_dl = bool(ok_any and commit_ms <= DEADLINE_MS)
        assert bool(r["correct_any_time"]) == ok_any, f"Tampered correct_any_time on {r['trial_id']} {arm}"
        assert bool(r["correct_within_deadline"]) == ok_dl, f"Tampered correct_within_deadline on {r['trial_id']} {arm}"

        rederived_recs.append({
            **r,
            "gold_action_at_commit": gold,
            "pred_action": pred,
            "correct_any_time": ok_any,
            "correct_within_deadline": ok_dl,
            "triggered_or_called": bool(trig_ok),
            "detail": {**det, "post_read_world_changed": post_changed},
        })

    # 3. Re-derive summary and mandatory paired_comparisons from re-derived records ONLY
    recomp = summarize_runs(rederived_recs)
    assert saved["by_track_and_arm"] == recomp, "Phase E showdown summary mismatch!"
    assert "paired_comparisons" in saved, "Missing mandatory paired_comparisons in summary.json!"
    recomp_pairs = compute_paired_comparisons(rederived_recs)
    assert saved["paired_comparisons"] == recomp_pairs, "Paired comparisons mismatch!"
    assert saved.get("total_records", len(rederived_recs)) == len(rederived_recs), "total_records mismatch!"
    print(
        f"STRICT AUDIT OK: {len(rederived_recs)} unique (trial, arm) records independently re-derived "
        f"from raw text + manifest events ({sorted(present_tracks)}).",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODEL_DIR)
    ap.add_argument("--slot-dir", type=Path, default=DEFAULT_SLOT_DIR)
    ap.add_argument("--fair-arms-dir", type=Path, default=None, help="Directory with dedicated equal-budget adapters (a3plus/, a4_tool/, a5_rpi/).")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--base-only", action="store_true", help="Run A3+/A4/A1 on pristine Base LFM3-Omni-2B.")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"
    summary_path = args.out / "summary.json"

    if args.audit_only:
        strict_audit_showdown(args.manifest, runs_path, summary_path)
        return

    mf = json.loads(args.manifest.read_text(encoding="utf-8"))
    trials = mf["trials"]
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)

    records = []
    if args.fair_arms_dir is not None:
        # Fair Equal-Budget Multi-Adapter Evaluation with TRUE PER-TRACK counterbalancing!
        # Every present track (E1 and/or E2) is split 50/50 across Block 1 (forward order)
        # and Block 2 (exact reversed order), guaranteeing 50% A4-first / 50% A5-first per track.
        e1_trials = [t for t in trials if t["track"] == "E1"]
        e2_trials = [t for t in trials if t["track"] == "E2"]
        half_e1 = len(e1_trials) // 2
        half_e2 = len(e2_trials) // 2
        a1_dir = (args.fair_arms_dir / "a1_frozen") if (args.fair_arms_dir / "a1_frozen" / "adapter").is_dir() else None
        a3_dir = (args.fair_arms_dir / "a3plus") if (args.fair_arms_dir / "a3plus" / "adapter").is_dir() else None

        arm_specs = []
        if e1_trials and a3_dir is not None:
            arm_specs.append(("a3plus_host_atomic", a3_dir, False, e1_trials[:half_e1], e1_trials[half_e1:]))
        arm_specs.append((
            "a4_tool_call_kv",
            args.fair_arms_dir / "a4_tool",
            False,
            e1_trials[:half_e1] + e2_trials[:half_e2],
            e1_trials[half_e1:] + e2_trials[half_e2:],
        ))
        arm_specs.append((
            "a5_inband_rpi",
            args.fair_arms_dir / "a5_rpi",
            True,
            e1_trials[:half_e1] + e2_trials[:half_e2],
            e1_trials[half_e1:] + e2_trials[half_e2:],
        ))
        if e2_trials:
            arm_specs.append(("a1_prefill_frozen", a1_dir, False, e2_trials[:half_e2], e2_trials[half_e2:]))

        block_order_log = []
        with runs_path.open("w", encoding="utf-8") as fh:
            for block_idx, order in [(0, arm_specs), (1, list(reversed(arm_specs)))]:
                print(f"\n========== Per-Track Counterbalanced Block {block_idx + 1}/2 ==========", flush=True)
                block_order_log.append([x[0] for x in order])
                for arm_name, adir, has_slot, b0_sub, b1_sub in order:
                    sub = b0_sub if block_idx == 0 else b1_sub
                    if not sub:
                        continue
                    print(f"[phase-e-fair] Loading dedicated equal-budget arm: {arm_name} ({len(sub)} trials)...", flush=True)
                    model = _load_arm_model(args.model, adir, has_slot)
                    _eval_one_arm_on_trials(model, processor, sub, arm_name, records, fh)
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()

        summary = {
            "mode": "fair_equal_budget_dedicated_adapters",
            "per_track_counterbalanced": True,
            "block_arm_orders": block_order_log,
            "manifest": str(args.manifest.resolve().relative_to(ROOT.resolve()).as_posix()),
            "fair_arms_dir": str(args.fair_arms_dir.resolve().relative_to(ROOT.resolve()).as_posix()),
            "deadline_ms": DEADLINE_MS,
            "total_records": len(records),
            "by_track_and_arm": summarize_runs(records),
            "paired_comparisons": compute_paired_comparisons(records),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary["by_track_and_arm"], indent=2), flush=True)
        print("\nPAIRED COMPARISONS:\n" + json.dumps(summary["paired_comparisons"], indent=2), flush=True)
        return

    if args.base_only:
        print(f"[phase-e] Loading PRISTINE BASE LFM3-Omni-2B (no duplex LoRA)...", flush=True)
        model = _load_arm_model(args.model, None, False)
    else:
        print(f"[phase-e] Loading LFM3-Omni-2B + adapter + slot 125033 from {args.slot_dir}...", flush=True)
        model = _load_arm_model(args.model, args.slot_dir, True)

    # Warmup GPU kernels on trial 0 before timed evaluation!
    print("[phase-e] Warming up Audio+Vision+DynamicCache kernels...", flush=True)
    w0 = DynamicBoardWorld(
        trial_id="warmup",
        initial_rows=[RowState(**r) for r in trials[0]["initial_rows"]],
        events=[WorldEvent(**e) for e in trials[0]["events"]],
    )
    if not args.base_only:
        _ = run_arm_a5_inband_rpi(model, processor, trials[0], w0, "E1")
    _ = run_arm_a4_tool_call_kv(model, processor, trials[0], w0, "E1")
    _ = run_arm_a3plus_or_a1(model, processor, trials[0], w0, "a3plus")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    rng = random.Random(20261128)
    with runs_path.open("w", encoding="utf-8") as fh:
        for idx, tm in enumerate(trials, 1):
            track = tm["track"]
            init_rows = [RowState(**r) for r in tm["initial_rows"]]
            events = [WorldEvent(**e) for e in tm["events"]]
            world = DynamicBoardWorld(trial_id=tm["trial_id"], initial_rows=init_rows, events=events)

            if args.base_only:
                arms = ["a3plus_host_atomic", "a4_tool_call_kv"] if track == "E1" else ["a1_prefill_frozen", "a4_tool_call_kv"]
            else:
                arms = ["a3plus_host_atomic", "a4_tool_call_kv", "a5_inband_rpi"] if track == "E1" else ["a1_prefill_frozen", "a4_tool_call_kv", "a5_inband_rpi"]
            rng.shuffle(arms)  # Randomized paired crossover order!

            line_parts = []
            for arm in arms:
                if arm == "a3plus_host_atomic":
                    res = run_arm_a3plus_or_a1(model, processor, tm, world, "a3plus")
                    trig_flag = True
                elif arm == "a1_prefill_frozen":
                    res = run_arm_a3plus_or_a1(model, processor, tm, world, "a1")
                    trig_flag = False
                elif arm == "a4_tool_call_kv":
                    res = run_arm_a4_tool_call_kv(model, processor, tm, world, track)
                    trig_flag = res["called_tool"]
                else:
                    res = run_arm_a5_inband_rpi(model, processor, tm, world, track)
                    trig_flag = res["triggered_125033"]

                gold = (
                    e1_gold_action_at_commit(init_rows, res["commit_snap"], tm["gold_target_entity"], tm["gold_on_change_policy"])
                    if track == "E1"
                    else e2_gold_action_at_commit(res["commit_snap"], tm["gold_target_entity"])
                )
                ok_any = (res["pred_action"] == gold)
                ok_dl = bool(ok_any and res["commit_ms"] <= DEADLINE_MS)
                rec = {
                    "trial_id": tm["trial_id"],
                    "track": track,
                    "regime": tm["regime"],
                    "arm": arm,
                    "gold_target_step": tm["gold_target_step"],
                    "gold_target_entity": tm["gold_target_entity"],
                    "gold_action_at_commit": gold,
                    "pred_action": res["pred_action"],
                    "correct_any_time": ok_any,
                    "correct_within_deadline": ok_dl,
                    "triggered_or_called": bool(trig_flag),
                    "prefill_ms": res["prefill_ms"],
                    "trigger_ms": res["trigger_ms"],
                    "inject_or_tool_ms": res["inject_or_tool_ms"],
                    "commit_ms": res["commit_ms"],
                    "last_read_to_commit_ms": res["last_read_to_commit_ms"],
                    "detail": {k: v for k, v in res.items() if k not in ("commit_snap", "sampled_snap")},
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                line_parts.append(f"{arm.split('_')[0]}={'OK' if ok_dl else 'NO'}({res['commit_ms']:.0f}ms)")
                torch.cuda.empty_cache()
            print(f"[phase-e] {idx:2d}/{len(trials)} {tm['trial_id']:<32s} | " + " | ".join(line_parts), flush=True)

    summary = {
        "slot_dir": str(args.slot_dir.relative_to(ROOT).as_posix()),
        "deadline_ms": DEADLINE_MS,
        "total_records": len(records),
        "by_track_and_arm": summarize_runs(records),
        "paired_comparisons": compute_paired_comparisons(records),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["by_track_and_arm"], indent=2), flush=True)
    print("\nPAIRED COMPARISONS:\n" + json.dumps(summary["paired_comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
