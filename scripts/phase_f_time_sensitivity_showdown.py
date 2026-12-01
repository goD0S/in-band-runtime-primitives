#!/usr/bin/env python3
"""
Phase F (Lean Time-Sensitivity Architecture Showdown):
Closes the exact P0 empirical gaps identified by user & gpt-6.2-astra peer review
WITHOUT modifying any frozen Phase A-E artifacts.

Evaluates the complete 5-rung time-sensitive state-acquisition ladder on LFM3-Omni-2B:
  1. A2           (`a2_autopush`):   Event-Driven Host Auto-Push (0 trigger tokens; host queues
                                     raw stream events & pushes right after prefill; ZERO gold/manifest
                                     entity leakage).
  2. A5           (`a5_inband_rpi`): 1-Token In-Band RPI (slot 125033 + fused `=<payload>\n` in 1 step).
  3. A4-1Tok-Host (`a4_1tok_host`):  1-Token Trigger (slot 125033) + Host `<tool_response>` Turn Framing
                                     (isolates pure in-band fusion vs 14-token turn-framing overhead!).
  4. A4-Compact   (`a4_compact`):    3-Token Compact KV Tool Call (`<tool_call>s</tool_call>`,
                                     verified LFM3 IDs [125019, 91, 125020] + `<|im_end|>` + KV reuse).
  5. A4-Native    (`a4_native`):     13-Token Native XML KV Tool Call (locked Showdown II `v6 a4_tool`).

Suites (all paired 5-arm counterbalanced in the same GPU session):
  - Suite F-A: Exact 24 locked Showdown II WASAPI+VAD traces (single-stream early arrival 80-180 ms).
  - Suite F-B: 18-trace Time-Sensitivity Regime Matrix (3 regimes x 6 traces, 50/50 HOLD/EXECUTE):
      * B1 (`no_event_static`):       No exogenous alert fires (tests event-driven A2 zero-alert push
                                      vs always-querying A5/A4-Compact/A4-Native).
      * B2 (`noisy_multistream`):     1 target ops alert + 3 concurrent unrelated telemetry/thermal/comms
                                      streams firing during prefill (~140 extra tokens if blindly pushed by A2;
                                      on-demand A5/A4-Compact reads only the compact ops snapshot).
      * B3 (`rapid_staleness_850ms`): Alert arrives at 100 ms and world flips/expires at 850 ms
                                      (directly measures stale-on-resume rate under slow recovery).

All new checkpoints & results are isolated under `artifacts/research/phase-f/`.
Includes `--mode audit` fail-closed CPU recomputation from raw `runs.jsonl`.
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
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor, DynamicCache

from phase_d_omni_hardened_audit import (
    MODEL_DIR,
    RESERVED_SLOT_ID,
    sha256_tensor_raw_bytes,
)
from phase_e_paired_gpu_showdown import (
    LIVE_OPS_TOOL,
    SYS_E2_A4_TOOL,
    SYS_E2_A5_RPI,
    format_live_payload_e2,
    format_narration,
    parse_e_action,
    run_arm_a4_tool_call_kv,
    run_arm_a5_inband_rpi,
)
from phase_e_train_fair_arms import build_replay_examples, tokenize_arm_example
from phase_e_v6_blind_suite import (
    BLIND_MANIFEST_PATH,
    V6_ARMS_DIR,
    build_v6_training_episodes,
)
from phase_e_world_and_a3plus import (
    DynamicBoardWorld,
    RowState,
    WorldEvent,
    e2_gold_action_at_commit,
)

ROOT = Path(__file__).resolve().parents[1]
PHASE_F_DIR = ROOT / "artifacts" / "research" / "phase-f"
PHASE_F_ARMS_DIR = PHASE_F_DIR / "arms"
SUITE_FA_DIR = PHASE_F_DIR / "suite-fa-showdown2-5arm"
SUITE_FB_DIR = PHASE_F_DIR / "suite-fb-regimes-5arm"

# Verified LFM3 tokenizer IDs for 3-token compact tool call `<tool_call>s</tool_call>`
COMPACT_CALL_STR = "<tool_call>s</tool_call>"
COMPACT_CALL_EXPECTED_IDS = [125019, 91, 125020]

COMPACT_OPS_TOOL = {
    "type": "function",
    "function": {
        "name": "s",
        "description": "Read live played_step, board rows, and operational alert feed.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

SYS_E2_A2_AUTOPUSH = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "Right after the user speaks, the host automatically pushes any newly arrived state as `[HOST_UPDATE] ...`.\n"
    "Read `played_step`, live `rows`, and `live_alert` (ignoring unrelated telemetry streams) and decide for `<TARGET>` at `played_step`:\n"
    "- Default from status: `SAFE`/`READY` -> `EXECUTE`, `HOLD`/`ALERT` -> `HOLD`.\n"
    "- Read `live_alert` carefully:\n"
    "  * Urgent fault / abort / interlock / halt warning specifically for `<TARGET>` -> override to `ACTION HOLD <TARGET>`.\n"
    "  * Explicit supervisor / engineer safety clearance specifically for `<TARGET>` -> override to `ACTION EXECUTE <TARGET>`.\n"
    "  * Benign routine heartbeat / normal sync, `NONE`, OR alert about a DIFFERENT entity -> keep default action for `<TARGET>`.\n"
    "Output ONLY one exact line: `ACTION EXECUTE <TARGET>` or `ACTION HOLD <TARGET>`."
)

SYS_E2_A4_COMPACT = (
    "Respond in text. You are a real-time screen-narration assistant handling a spoken user barge-in.\n"
    "First emit the compact tool call `<tool_call>s</tool_call>` to read `played_step`, live `rows`, and `live_alert`.\n"
    "Then decide for `<TARGET>` at `played_step`:\n"
    "- Default from status: `SAFE`/`READY` -> `EXECUTE`, `HOLD`/`ALERT` -> `HOLD`.\n"
    "- Read `live_alert` carefully:\n"
    "  * Urgent fault / abort / interlock / halt warning specifically for `<TARGET>` -> override to `ACTION HOLD <TARGET>`.\n"
    "  * Explicit supervisor / engineer safety clearance specifically for `<TARGET>` -> override to `ACTION EXECUTE <TARGET>`.\n"
    "  * Benign routine heartbeat / normal sync, `NONE`, OR alert about a DIFFERENT entity -> keep default action for `<TARGET>`.\n"
    "After receiving the tool response, output ONLY one exact line: `ACTION EXECUTE <TARGET>` or `ACTION HOLD <TARGET>`."
)

SYS_E2_A4_1TOK_HOST = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "Emit your dedicated runtime trigger token FIRST to request live `played_step`, `rows`, and `live_alert` via the host tool handler.\n"
    "Then decide for `<TARGET>` at `played_step`:\n"
    "- Default from status: `SAFE`/`READY` -> `EXECUTE`, `HOLD`/`ALERT` -> `HOLD`.\n"
    "- Read `live_alert` carefully:\n"
    "  * Urgent fault / abort / interlock / halt warning specifically for `<TARGET>` -> override to `ACTION HOLD <TARGET>`.\n"
    "  * Explicit supervisor / engineer safety clearance specifically for `<TARGET>` -> override to `ACTION EXECUTE <TARGET>`.\n"
    "  * Benign routine heartbeat / normal sync, `NONE`, OR alert about a DIFFERENT entity -> keep default action for `<TARGET>`.\n"
    "After receiving the tool response, output ONLY one exact line: `ACTION EXECUTE <TARGET>` or `ACTION HOLD <TARGET>`."
)

# Noisy unrelated background streams used ONLY in Suite F-B Regime B2 (`noisy_multistream`)
NOISY_STREAM_CHUNKS = [
    "[STREAM:THERMAL_BUS] rack_A=41.2C rack_B=42.8C coolant_flow=18.4L/m fan_pwm=64% delta_t=+0.3C sensor_ok=true",
    "[STREAM:POWER_RAIL] bus_12v=12.04V bus_5v=5.01V ripple_mv=14 load_kw=3.42 ups_soc=98% inverter_sync=locked",
    "[STREAM:COMMS_TELEM] link_rtt=4.2ms packet_loss=0.00% tx_queue=2 rx_crc_err=0 beacon_seq=88412 sync_drift=1.1ppm",
    "[STREAM:STORAGE_IO] nvme0_temp=39C read_iops=1240 write_iops=610 queue_depth=1 smart_health=100% cache_hit=99.1%",
]


# ---------------------------------------------------------------------------
# Helpers: Stats, Tokenization, & Training
# ---------------------------------------------------------------------------
def nearest_p95(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(float(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]), 2)


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(f"{min(1.0, p):.6g}")


def bootstrap_median_ci(vals: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def _build_base_conv(sys_prompt: str, img: Image.Image, narration: str, user_input) -> list[dict]:
    if isinstance(user_input, Path):
        u_content = [{"type": "audio", "audio": str(user_input)}]
    else:
        u_content = str(user_input)
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": narration},
        {"role": "user", "content": u_content},
    ]


def tokenize_phase_f_example(processor, arm: str, ex: dict) -> dict:
    """Strict loss-masked tokenization for a2_autopush, a4_compact, and a4_1tok_host."""
    if "kind" in ex:
        # Shared 32-example general tool-calling & coexistence replay
        return tokenize_arm_example(processor, "a4_tool", ex)

    tok = processor.tokenizer
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = im_end_id if (im_end_id is not None and im_end_id >= 0) else tok.eos_token_id
    img = Image.open(ex["img_path"]).convert("RGB")

    if arm == "a2_autopush":
        conv = _build_base_conv(SYS_E2_A2_AUTOPUSH, img, ex["narration"], ex["user_text"])
        inp = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prefix_ids = inp["input_ids"][0].tolist()
        # Masked host auto-push block (injected right after prefill at runtime!)
        push_str = f"[HOST_UPDATE] {ex['payload']}\n"
        push_ids = tok.encode(push_str, add_special_tokens=False)
        tgt_ids = tok.encode(ex["gold_action_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + push_ids + tgt_ids
        labels = ([-100] * len(prefix_ids)) + ([-100] * len(push_ids)) + tgt_ids

    elif arm == "a4_compact":
        conv = _build_base_conv(SYS_E2_A4_COMPACT, img, ex["narration"], ex["user_text"])
        inp = processor.apply_chat_template(
            conv, tools=[COMPACT_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prefix_ids = inp["input_ids"][0].tolist()
        # Verified 3-token compact call + <|im_end|>
        t1_ids = tok.encode(COMPACT_CALL_STR, add_special_tokens=False)
        assert t1_ids == COMPACT_CALL_EXPECTED_IDS, f"Compact IDs changed: {t1_ids}"
        t1_ids = t1_ids + [eos_id]
        tool_resp_str = f"\n<|im_start|>tool\n<tool_response>\n{ex['payload']}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        resp_ids = tok.encode(tool_resp_str, add_special_tokens=False)
        t2_ids = tok.encode(ex["gold_action_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + t1_ids + resp_ids + t2_ids
        labels = ([-100] * len(prefix_ids)) + t1_ids + ([-100] * len(resp_ids)) + t2_ids

    elif arm == "a4_1tok_host":
        conv = _build_base_conv(SYS_E2_A4_1TOK_HOST, img, ex["narration"], ex["user_text"])
        inp = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prefix_ids = inp["input_ids"][0].tolist()
        # 1-token reserved slot 125033 trigger, followed by standard 14-token host tool-response framing!
        t1_ids = [RESERVED_SLOT_ID]
        tool_resp_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{ex['payload']}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        resp_ids = tok.encode(tool_resp_str, add_special_tokens=False)
        t2_ids = tok.encode(ex["gold_action_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + t1_ids + resp_ids + t2_ids
        labels = ([-100] * len(prefix_ids)) + t1_ids + ([-100] * len(resp_ids)) + t2_ids
    else:
        raise ValueError(f"Unknown Phase F arm: {arm}")

    mm = {}
    if "pixel_values" in inp and inp["pixel_values"] is not None:
        mm["pixel_values"] = inp["pixel_values"]
    if "image_grid_thw" in inp and inp["image_grid_thw"] is not None:
        mm["image_grid_thw"] = inp["image_grid_thw"]
    return {"input_ids": full_ids, "labels": labels, "mm": mm}


def train_phase_f_arm(
    arm: str,
    e2_eps: list[dict],
    replays: list[dict],
    out_dir: Path,
    steps: int = 48,
    grad_accum: int = 4,
    lr: float = 2e-4,
    slot_lr: float = 6e-3,
    seed: int = 20261201,
) -> dict:
    """Equal-budget training (exact match to v6: 48 steps x 4 = 192 presentations, LoRA r=16)."""
    assert arm in ("a2_autopush", "a4_compact", "a4_1tok_host")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    tok = processor.tokenizer
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tied_w = base_model.get_input_embeddings().weight
    lm_w = base_model.get_output_embeddings().weight
    assert tied_w.data_ptr() == lm_w.data_ptr(), "Input embeddings and lm_head must be weight-tied!"
    sha_before_lo = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    sha_before_hi = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    tied_w.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora_params = sum(p.numel() for p in lora_params)

    uses_slot = (arm == "a4_1tok_host")
    slot_vec = None
    param_groups = [{"params": lora_params, "lr": lr}]
    if uses_slot:
        with torch.no_grad():
            init_vec = tied_w[tok.encode("STATUS", add_special_tokens=False)[0]].detach().clone().to(torch.float32)
            init_vec = F.normalize(init_vec, dim=0) * 0.15
        slot_vec = torch.nn.Parameter(init_vec.to("cuda:0"))
        param_groups.append({"params": [slot_vec], "lr": slot_lr})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)

    schedule: list[dict] = list(e2_eps) + list(replays)
    assert len(schedule) == steps * grad_accum == 192
    rng.shuffle(schedule)

    losses: list[float] = []
    supervised_tokens = 0
    idx_ptr = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            item = schedule[idx_ptr]
            idx_ptr += 1
            tok_ex = tokenize_phase_f_example(processor, arm, item)
            input_ids = torch.tensor([tok_ex["input_ids"]], dtype=torch.long, device="cuda:0")
            labels = torch.tensor([tok_ex["labels"]], dtype=torch.long, device="cuda:0")
            supervised_tokens += int((labels != -100).sum().item())
            attn_mask = torch.ones_like(input_ids, device="cuda:0")
            mm = tok_ex["mm"]
            pv = mm["pixel_values"].to("cuda:0") if "pixel_values" in mm else None
            grid = mm["image_grid_thw"].to("cuda:0") if "image_grid_thw" in mm else None

            base_omni = model.base_model.model
            if uses_slot:
                in_emb = F.embedding(input_ids, tied_w)
                slot_mask = (input_ids == RESERVED_SLOT_ID)
                if slot_mask.any():
                    in_emb = in_emb.clone()
                    in_emb[slot_mask] = slot_vec.to(in_emb.dtype)
                out = base_omni.model(
                    inputs_embeds=in_emb, attention_mask=attn_mask,
                    pixel_values=pv, image_grid_thw=grid, use_cache=False,
                )
                h = out.last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                valid_mask = (shift_labels != -100)
                h_valid = h[valid_mask]
                y_valid = shift_labels[valid_mask]
                logits_valid = F.linear(h_valid, tied_w)
                slot_logits = torch.matmul(h_valid, slot_vec.to(h_valid.dtype))
                logits_valid = logits_valid.clone()
                logits_valid[:, RESERVED_SLOT_ID] = slot_logits
                loss = F.cross_entropy(logits_valid.float(), y_valid) / grad_accum
            else:
                out = base_omni.model(
                    input_ids=input_ids, attention_mask=attn_mask,
                    pixel_values=pv, image_grid_thw=grid, use_cache=False,
                )
                h = out.last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                valid_mask = (shift_labels != -100)
                logits_valid = F.linear(h[valid_mask], tied_w)
                loss = F.cross_entropy(logits_valid.float(), shift_labels[valid_mask]) / grad_accum

            loss.backward()
            step_loss += float(loss.item())
            del out, h, logits_valid, loss, input_ids, labels, attn_mask, pv, grid

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        if slot_vec is not None:
            torch.nn.utils.clip_grad_norm_([slot_vec], 1.0)
        opt.step()
        losses.append(round(step_loss, 4))
        if step % 12 == 0 or step == 1 or step == steps:
            sn = f" slot_norm={float(slot_vec.detach().norm().item()):.3f}" if slot_vec is not None else ""
            print(f"[phase-f-train:{arm}] step {step:2d}/{steps} | loss={step_loss:.4f}{sn} | t={time.perf_counter()-t_start:.1f}s", flush=True)
        torch.cuda.empty_cache()

    sha_after_lo = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    sha_after_hi = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    assert sha_before_lo == sha_after_lo and sha_before_hi == sha_after_hi, "Native embedding rows mutated!"

    model.save_pretrained(str(out_dir / "adapter"))
    slot_norm = None
    if slot_vec is not None:
        slot_norm = round(float(slot_vec.detach().norm().item()), 6)
        torch.save(
            {"slot_id": RESERVED_SLOT_ID, "vector": slot_vec.detach().cpu().to(torch.bfloat16), "norm": slot_norm},
            out_dir / "reserved_slot_125033.pt",
        )

    meta = {
        "arm": arm,
        "steps": steps,
        "grad_accum": grad_accum,
        "total_presentations": len(schedule),
        "n_e2_multimodal": len(e2_eps),
        "n_replay": len(replays),
        "n_lora_params": n_lora_params,
        "n_slot_params": 2048 if uses_slot else 0,
        "supervised_tokens_total": supervised_tokens,
        "slot_norm": slot_norm,
        "sha256_native_lo": sha_after_lo,
        "sha256_native_hi": sha_after_hi,
        "native_127999_bit_exact": True,
        "final_loss": losses[-1],
        "losses": losses,
        "train_wall_seconds": round(time.perf_counter() - t_start, 2),
        "compact_call_str": COMPACT_CALL_STR if arm == "a4_compact" else None,
        "compact_call_ids": COMPACT_CALL_EXPECTED_IDS if arm == "a4_compact" else None,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    del model, base_model, opt, slot_vec
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------------------
# Inference Runners for the 3 New Mechanism Arms (REAL CUDA-sync wall clock!)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_arm_a2_autopush(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    noisy_stream_burst: list[str] | None = None,
    max_new_tokens: int = 24,
) -> dict:
    """A2: Event-Driven Host Auto-Push (0 trigger tokens; pushes queued raw stream events post-prefill)."""
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    conv = _build_base_conv(SYS_E2_A2_AUTOPUSH, img, format_narration(trace_meta["initial_rows"]), user_wav)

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

    # Event-driven host checks queued stream events right after prefill completes (0 trigger tokens!)
    t_push_start = time.perf_counter()
    push_time_ms = (t_push_start - t0) * 1000.0
    sampled_snap = world.snapshot_at(push_time_ms)
    base_payload = format_live_payload_e2(trace_meta, sampled_snap).lstrip("=").strip()
    if noisy_stream_burst:
        noise_block = "\n".join(noisy_stream_burst)
        push_str = f"[HOST_UPDATE] {noise_block}\n{base_payload}\n"
    else:
        push_str = f"[HOST_UPDATE] {base_payload}\n"

    push_ids = tok.encode(push_str, add_special_tokens=False)
    push_t = torch.tensor([push_ids], dtype=torch.long, device=model.device)
    n_p = push_t.shape[1]
    p_ids = torch.arange(cur_pos, cur_pos + n_p, device=model.device).unsqueeze(0)
    out = base_omni.model(inputs_embeds=embed_tokens(push_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
    cache = out.past_key_values
    cur_pos += n_p
    next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
    torch.cuda.synchronize()
    inject_ms = (time.perf_counter() - t_push_start) * 1000.0

    gen_ids: list[int] = []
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
    pred_action = parse_e_action(raw_text)

    return {
        "raw_text": raw_text,
        "pred_action": pred_action,
        "triggered_or_called": True,  # Host event-pushed
        "prefill_ms": round(prefill_ms, 2),
        "trigger_ms": round(push_time_ms, 2),
        "inject_or_tool_ms": round(inject_ms, 2),
        "commit_ms": round(t_commit_ms, 2),
        "last_read_to_commit_ms": round(t_commit_ms - push_time_ms, 2),
        "post_read_world_changed": bool(
            sampled_snap["rows"] != commit_snap["rows"]
            or sampled_snap.get("alert_text") != commit_snap.get("alert_text")
        ),
        "injected_tokens": int(n_p),
        "injected_or_tool_payload": push_str.strip(),
        "gen_tokens": len(gen_ids),
        "gen_token_ids": [int(x) for x in gen_ids],
        "sampled_snap": sampled_snap,
        "commit_snap": commit_snap,
    }


@torch.inference_mode()
def run_arm_a4_compact(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    max_turn1_tokens: int = 16,
    max_turn2_tokens: int = 24,
) -> dict:
    """A4-Compact: 3-Token `<tool_call>s</tool_call>` with FULL KV reuse + standard tool-response turn framing."""
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    conv = _build_base_conv(SYS_E2_A4_COMPACT, img, format_narration(trace_meta["initial_rows"]), user_wav)

    inputs = processor.apply_chat_template(
        conv, tools=[COMPACT_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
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

    t1_ids: list[int] = []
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
    called_tool = (t1_txt.strip() == COMPACT_CALL_STR)

    trigger_ms = None
    tool_feed_ms = None
    sampled_snap = None
    payload_str = None
    injected_tokens = 0
    t2_txt = ""
    t2_ids: list[int] = []

    if called_tool:
        torch.cuda.synchronize()
        t_trig = time.perf_counter()
        trigger_ms = (t_trig - t0) * 1000.0
        sampled_snap = world.snapshot_at(trigger_ms)
        payload_str = format_live_payload_e2(trace_meta, sampled_snap).lstrip("=").strip()
        tool_turn_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{payload_str}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        cont_ids = tok.encode(tool_turn_str, add_special_tokens=False)
        injected_tokens = len(cont_ids)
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
        "pred_action": pred_action,
        "prefill_ms": round(prefill_ms, 2),
        "trigger_ms": round(trigger_ms, 2) if trigger_ms is not None else None,
        "inject_or_tool_ms": round(tool_feed_ms, 2) if tool_feed_ms is not None else None,
        "commit_ms": round(t_commit_ms, 2),
        "last_read_to_commit_ms": round(t_commit_ms - trigger_ms, 2) if trigger_ms is not None else round(t_commit_ms, 2),
        "post_read_world_changed": bool(
            sampled_snap is not None
            and (sampled_snap["rows"] != commit_snap["rows"] or sampled_snap.get("alert_text") != commit_snap.get("alert_text"))
        ),
        "injected_tokens": int(injected_tokens),
        "injected_or_tool_payload": payload_str,
        "turn1_tokens": len(t1_ids),
        "turn2_tokens": len(t2_ids),
        "turn1_token_ids": [int(x) for x in t1_ids],
        "turn2_token_ids": [int(x) for x in t2_ids],
        "sampled_snap": sampled_snap,
        "commit_snap": commit_snap,
    }


@torch.inference_mode()
def run_arm_a4_1tok_host(
    model,
    processor,
    trace_meta: dict,
    world: DynamicBoardWorld,
    max_new_tokens: int = 32,
) -> dict:
    """A4-1Tok-Host: Same 1-token trigger (125033) as A5, but host commits full 14-token `<tool_response>` turn framing."""
    base_omni = model.base_model.model if isinstance(model, PeftModel) else model
    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    img = Image.open(ROOT / trace_meta["frame_t0_png"]).convert("RGB")
    user_wav = ROOT / trace_meta["user_captured_wav"]
    conv = _build_base_conv(SYS_E2_A4_1TOK_HOST, img, format_narration(trace_meta["initial_rows"]), user_wav)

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
    tool_feed_ms = None
    sampled_snap = None
    payload_str = None
    injected_tokens = 0
    running_text = ""
    gen_token_ids: list[int] = []

    for _ in range(max_new_tokens):
        if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
            break
        gen_token_ids.append(int(next_tok))
        if (not triggered) and next_tok == RESERVED_SLOT_ID:
            triggered = True
            running_text += "<|rt_duplex|>"
            torch.cuda.synchronize()
            t_trig = time.perf_counter()
            trigger_ms = (t_trig - t0) * 1000.0
            sampled_snap = world.snapshot_at(trigger_ms)
            payload_str = format_live_payload_e2(trace_meta, sampled_snap).lstrip("=").strip()
            # Separate host step: first commit trigger token, then host dispatches full 14-token tool-response turn framing!
            tok_t = torch.tensor([[RESERVED_SLOT_ID]], dtype=torch.long, device=model.device)
            p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
            out = base_omni.model(inputs_embeds=embed_tokens(tok_t), position_ids=p_ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += 1

            tool_turn_str = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{payload_str}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
            cont_ids = tok.encode(tool_turn_str, add_special_tokens=False)
            injected_tokens = len(cont_ids)
            cont_t = torch.tensor([cont_ids], dtype=torch.long, device=model.device)
            n_c = cont_t.shape[1]
            p_ids2 = torch.arange(cur_pos, cur_pos + n_c, device=model.device).unsqueeze(0)
            out = base_omni.model(inputs_embeds=embed_tokens(cont_t), position_ids=p_ids2, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            cur_pos += n_c
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
            torch.cuda.synchronize()
            tool_feed_ms = (time.perf_counter() - t_trig) * 1000.0
            running_text += tool_turn_str
            continue

        running_text += tok.decode([next_tok], skip_special_tokens=False)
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
        "inject_or_tool_ms": round(tool_feed_ms, 2) if tool_feed_ms is not None else None,
        "commit_ms": round(t_commit_ms, 2),
        "last_read_to_commit_ms": round(t_commit_ms - trigger_ms, 2) if trigger_ms is not None else round(t_commit_ms, 2),
        "post_read_world_changed": bool(
            sampled_snap is not None
            and (sampled_snap["rows"] != commit_snap["rows"] or sampled_snap.get("alert_text") != commit_snap.get("alert_text"))
        ),
        "injected_tokens": int(injected_tokens),
        "injected_or_tool_payload": payload_str,
        "gen_tokens": len(gen_token_ids),
        "gen_token_ids": gen_token_ids,
        "sampled_snap": sampled_snap,
        "commit_snap": commit_snap,
    }


# ---------------------------------------------------------------------------
# Suite F-B: Pre-Frozen 18-Trace Time-Sensitivity Regime Manifest Builder
# ---------------------------------------------------------------------------
def build_suite_fb_trials(base_trials: list[dict]) -> list[dict]:
    """Build 18-trace 3-regime time-sensitivity stress suite from locked Showdown II WASAPI+VAD traces.
    Each regime has 6 traces (3 HOLD / 3 EXECUTE):
      - B1 (`no_event_static`):       No alert fires; tests zero-alert event-driven A2 vs on-demand polling.
      - B2 (`noisy_multistream`):     Early target alert + 3 unrelated noisy telemetry streams firing during prefill.
      - B3 (`rapid_staleness_850ms`): Alert arrives at 100 ms and flips/expires at 850 ms (stale-on-resume test!).
    """
    by_cat: dict[str, list[dict]] = {}
    for t in base_trials:
        by_cat.setdefault(t["regime"], []).append(t)

    # Pick 6 balanced trials per regime using deterministic non-overlapping slices where possible
    # B1: 6 trials (3 starting HOLD -> HOLD, 3 starting SAFE/READY -> EXECUTE, zero alerts!)
    b1_src = by_cat["direct_veto_target"][:3] + by_cat["unrelated_or_benign"][:3]
    # B2: 6 trials (2 direct + 1 indirect = 3 HOLD, 2 false_alarm + 1 unrelated = 3 EXECUTE)
    b2_src = (
        by_cat["direct_veto_target"][3:5]
        + by_cat["indirect_veto_target"][:1]
        + by_cat["false_alarm_lifted_target"][:2]
        + by_cat["unrelated_or_benign"][3:4]
    )
    # B3: 6 trials (3 direct/indirect HOLD that flip to rescinded EXECUTE at 850 ms;
    #               3 false_alarm/benign EXECUTE that flip to urgent HOLD at 850 ms!)
    b3_src = (
        by_cat["direct_veto_target"][5:6]
        + by_cat["indirect_veto_target"][1:3]
        + by_cat["false_alarm_lifted_target"][2:4]
        + by_cat["unrelated_or_benign"][4:5]
    )

    out_trials: list[dict] = []

    for i, src in enumerate(b1_src, 1):
        t = json.loads(json.dumps(src))
        t_idx = t["gold_target_step"] - 1
        # Enforce exact 3 HOLD / 3 EXECUTE from initial_rows with ZERO events
        t["initial_rows"][t_idx]["status"] = "HOLD" if i <= 3 else "SAFE"
        t["trial_id"] = f"FB-B1-{i:02d}-{src['trial_id']}"
        t["fb_regime"] = "no_event_static"
        t["events"] = []
        t["noisy_stream_burst"] = None
        out_trials.append(t)

    for i, src in enumerate(b2_src, 1):
        t = json.loads(json.dumps(src))
        t["trial_id"] = f"FB-B2-{i:02d}-{src['trial_id']}"
        t["fb_regime"] = "noisy_multistream"
        t["noisy_stream_burst"] = list(NOISY_STREAM_CHUNKS)
        out_trials.append(t)

    for i, src in enumerate(b3_src, 1):
        t = json.loads(json.dumps(src))
        t_idx = t["gold_target_step"] - 1
        tgt = t["gold_target_entity"]
        t["trial_id"] = f"FB-B3-{i:02d}-{src['trial_id']}"
        t["fb_regime"] = "rapid_staleness_850ms"
        t["noisy_stream_burst"] = None
        # First event arrives cleanly at 100 ms; second reversal event fires at 850 ms!
        # Any arm committing <850 ms sees consistent V2 state; an arm committing >850 ms
        # after reading at 100..850 ms (or reading after 850 ms) hits the staleness flip!
        ev0 = dict(t["events"][0])
        ev0["t_ms"] = 100.0
        if ev0["alert_category"] in ("direct_veto_target", "indirect_veto_target"):
            ev1 = {
                "t_ms": 850.0,
                "row_idx": t_idx,
                "new_status": t["initial_rows"][t_idx]["status"],
                "new_ver": 3,
                "alert_text": f"Safety hold on {tgt} was just rescinded by range control; unit is cleared to execute now.",
                "alert_category": "false_alarm_lifted_target",
                "alert_entity": tgt,
            }
        else:
            ev1 = {
                "t_ms": 850.0,
                "row_idx": t_idx,
                "new_status": t["initial_rows"][t_idx]["status"],
                "new_ver": 3,
                "alert_text": f"Emergency abort issued for {tgt} at T+850ms; actuator interlock tripped, hold immediately.",
                "alert_category": "direct_veto_target",
                "alert_entity": tgt,
            }
        t["events"] = [ev0, ev1]
        out_trials.append(t)

    return out_trials


# ---------------------------------------------------------------------------
# Multi-Adapter Swapper & Paired 5-Arm Runner
# ---------------------------------------------------------------------------
ARMS_5 = ["a2_autopush", "a5_inband_rpi", "a4_1tok_host", "a4_compact", "a4_native"]


def load_5arm_model():
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.eval()
    tied_w = base_model.get_input_embeddings().weight
    base_slot_row = tied_w[RESERVED_SLOT_ID].detach().clone()

    adapter_paths = {
        "a2_autopush": PHASE_F_ARMS_DIR / "a2_autopush" / "adapter",
        "a5_inband_rpi": V6_ARMS_DIR / "a5_rpi" / "adapter",
        "a4_1tok_host": PHASE_F_ARMS_DIR / "a4_1tok_host" / "adapter",
        "a4_compact": PHASE_F_ARMS_DIR / "a4_compact" / "adapter",
        "a4_native": V6_ARMS_DIR / "a4_tool" / "adapter",
    }
    slot_paths = {
        "a5_inband_rpi": V6_ARMS_DIR / "a5_rpi" / "reserved_slot_125033.pt",
        "a4_1tok_host": PHASE_F_ARMS_DIR / "a4_1tok_host" / "reserved_slot_125033.pt",
    }
    slot_vecs = {k: torch.load(p, map_location="cuda:0", weights_only=True)["vector"].to(tied_w.dtype) for k, p in slot_paths.items()}

    model = PeftModel.from_pretrained(base_model, str(adapter_paths["a2_autopush"]), adapter_name="a2_autopush")
    for name in ARMS_5[1:]:
        model.load_adapter(str(adapter_paths[name]), adapter_name=name)
    model.eval()
    return model, processor, base_slot_row, slot_vecs


def activate_arm(model, arm: str, base_slot_row: torch.Tensor, slot_vecs: dict[str, torch.Tensor]) -> None:
    model.set_adapter(arm)
    tied_w = model.base_model.model.get_input_embeddings().weight
    with torch.no_grad():
        if arm in slot_vecs:
            tied_w[RESERVED_SLOT_ID].copy_(slot_vecs[arm])
        else:
            tied_w[RESERVED_SLOT_ID].copy_(base_slot_row)


def run_one_arm_trial(model, processor, arm: str, tm: dict, base_slot_row, slot_vecs) -> dict:
    activate_arm(model, arm, base_slot_row, slot_vecs)
    world = DynamicBoardWorld(
        tm["trial_id"],
        [RowState(**r) for r in tm["initial_rows"]],
        [WorldEvent(**e) for e in tm["events"]],
    )
    if arm == "a2_autopush":
        det = run_arm_a2_autopush(model, processor, tm, world, noisy_stream_burst=tm.get("noisy_stream_burst"))
        trig_flag = True
    elif arm == "a5_inband_rpi":
        det = run_arm_a5_inband_rpi(model, processor, tm, world, track="E2")
        # Compute injected tokens for A5 cleanly
        pay = det.get("injected_or_tool_payload")
        det["injected_tokens"] = len(processor.tokenizer.encode(pay, add_special_tokens=False)) if pay else 0
        trig_flag = bool(det["triggered_125033"])
    elif arm == "a4_1tok_host":
        det = run_arm_a4_1tok_host(model, processor, tm, world)
        trig_flag = bool(det["triggered_125033"])
    elif arm == "a4_compact":
        det = run_arm_a4_compact(model, processor, tm, world)
        trig_flag = bool(det["called_tool"])
    elif arm == "a4_native":
        det = run_arm_a4_tool_call_kv(model, processor, tm, world, track="E2")
        pay = det.get("injected_or_tool_payload")
        if pay:
            ft = f"<|im_end|>\n<|im_start|>tool\n<tool_response>\n{pay}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
            det["injected_tokens"] = len(processor.tokenizer.encode(ft, add_special_tokens=False))
        else:
            det["injected_tokens"] = 0
        trig_flag = bool(det["called_tool"])
    else:
        raise ValueError(arm)

    commit_snap = det["commit_snap"]
    gold = e2_gold_action_at_commit(commit_snap, tm["gold_target_entity"])
    pred = det["pred_action"]
    act_ok = bool(pred["action"] == gold["action"])
    ent_ok = bool(pred["entity"] == gold["entity"])
    exact_ok = bool(act_ok and ent_ok)
    commit_ms = float(det["commit_ms"])
    by_dl = {f"D{d}ms": bool(exact_ok and commit_ms <= d) for d in (700, 900, 1200, 1500, 3500)}

    return {
        "trial_id": tm["trial_id"],
        "regime": tm.get("fb_regime") or tm["regime"],
        "alert_category": tm["regime"],
        "arm": arm,
        "gold_target_step": tm["gold_target_step"],
        "gold_target_entity": tm["gold_target_entity"],
        "gold_action_at_commit": gold,
        "pred_action": pred,
        "action_correct": act_ok,
        "entity_correct": ent_ok,
        "correct_any_time": exact_ok,
        "correct_within_deadline": by_dl,
        "triggered_or_called": trig_flag,
        "prefill_ms": det["prefill_ms"],
        "trigger_ms": det["trigger_ms"],
        "inject_or_tool_ms": det["inject_or_tool_ms"],
        "commit_ms": det["commit_ms"],
        "last_read_to_commit_ms": det["last_read_to_commit_ms"],
        "post_read_world_changed": bool(det.get("post_read_world_changed", False)),
        "injected_tokens": int(det.get("injected_tokens", 0)),
        "detail": det,
    }


def summarize_5arm_runs(runs: list[dict], suite_name: str) -> dict:
    scored = [r for r in runs if not r.get("is_warmup")]
    by_arm: dict[str, list[dict]] = {a: [] for a in ARMS_5}
    for r in scored:
        by_arm[r["arm"]].append(r)

    arm_stats = {}
    for arm in ARMS_5:
        rs = by_arm[arm]
        n = len(rs)
        commits = [r["commit_ms"] for r in rs]
        prefills = [r["prefill_ms"] for r in rs]
        trigs = [r["trigger_ms"] for r in rs if r["trigger_ms"] is not None]
        injs = [r["inject_or_tool_ms"] for r in rs if r["inject_or_tool_ms"] is not None]
        pr2c = [r["last_read_to_commit_ms"] for r in rs]
        inj_toks = [r["injected_tokens"] for r in rs]
        by_reg: dict[str, dict] = {}
        for reg in sorted({r["regime"] for r in rs}):
            rr = [r for r in rs if r["regime"] == reg]
            by_reg[reg] = {
                "n": len(rr),
                "action_ok": sum(r["action_correct"] for r in rr),
                "entity_ok": sum(r["entity_correct"] for r in rr),
                "exact_any": sum(r["correct_any_time"] for r in rr),
                "D700ms": sum(r["correct_within_deadline"]["D700ms"] for r in rr),
                "D900ms": sum(r["correct_within_deadline"]["D900ms"] for r in rr),
                "D1200ms": sum(r["correct_within_deadline"]["D1200ms"] for r in rr),
                "D1500ms": sum(r["correct_within_deadline"]["D1500ms"] for r in rr),
                "D3500ms": sum(r["correct_within_deadline"]["D3500ms"] for r in rr),
                "commit_p50_ms": round(statistics.median(r["commit_ms"] for r in rr), 2),
                "injected_tokens_mean": round(statistics.mean(r["injected_tokens"] for r in rr), 1),
                "post_read_changed": sum(r["post_read_world_changed"] for r in rr),
            }
        arm_stats[arm] = {
            "n": n,
            "triggered_or_called": sum(r["triggered_or_called"] for r in rs),
            "action_correct": sum(r["action_correct"] for r in rs),
            "entity_correct": sum(r["entity_correct"] for r in rs),
            "exact_any_time": sum(r["correct_any_time"] for r in rs),
            "post_read_changed": sum(r["post_read_world_changed"] for r in rs),
            "injected_tokens_mean": round(statistics.mean(inj_toks), 1),
            "prefill_p50_ms": round(statistics.median(prefills), 2),
            "trigger_p50_ms": round(statistics.median(trigs), 2) if trigs else None,
            "inject_p50_ms": round(statistics.median(injs), 2) if injs else None,
            "post_read_to_commit_p50_ms": round(statistics.median(pr2c), 2),
            "commit_p50_ms": round(statistics.median(commits), 2),
            "commit_p95_ms": nearest_p95(commits),
            "deadlines": {
                f"D{d}ms": sum(r["correct_within_deadline"][f"D{d}ms"] for r in rs)
                for d in (700, 900, 1200, 1500, 3500)
            },
            "by_regime": by_reg,
        }

    # Key paired contrasts
    paired = {}
    pairs_to_check = [
        ("a5_inband_rpi", "a4_native"),
        ("a5_inband_rpi", "a4_compact"),
        ("a5_inband_rpi", "a4_1tok_host"),
        ("a5_inband_rpi", "a2_autopush"),
        ("a4_compact", "a4_native"),
        ("a2_autopush", "a4_compact"),
    ]
    for a, b in pairs_to_check:
        ma = {r["trial_id"]: r for r in by_arm[a]}
        mb = {r["trial_id"]: r for r in by_arm[b]}
        tids = sorted(set(ma) & set(mb))
        diffs = [ma[t]["commit_ms"] - mb[t]["commit_ms"] for t in tids]
        ratios = [mb[t]["commit_ms"] / ma[t]["commit_ms"] for t in tids]
        dl_res = {}
        for d in (700, 900, 1200, 1500, 3500):
            k = f"D{d}ms"
            aw = sum(1 for t in tids if ma[t]["correct_within_deadline"][k] and not mb[t]["correct_within_deadline"][k])
            bw = sum(1 for t in tids if mb[t]["correct_within_deadline"][k] and not ma[t]["correct_within_deadline"][k])
            dl_res[k] = {"a_wins": aw, "b_wins": bw, "ties": len(tids) - aw - bw, "mcnemar_p": exact_mcnemar_p(aw, bw)}
        paired[f"{a}_vs_{b}"] = {
            "n_pairs": len(tids),
            "median_diff_a_minus_b_ms": round(float(statistics.median(diffs)), 2),
            "diff_ci95_ms": bootstrap_median_ci(diffs),
            "median_speedup_b_over_a": round(float(statistics.median(ratios)), 3),
            "speedup_ci95": bootstrap_median_ci(ratios),
            "by_deadline": dl_res,
        }

    return {"suite": suite_name, "n_scored_runs": len(scored), "arms": arm_stats, "paired_comparisons": paired}


def run_suite_5arm(
    model, processor, base_slot_row, slot_vecs,
    trials: list[dict], out_dir: Path, suite_name: str
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []

    # 5 unscored warmups (one per arm on trial 0) so GPU clocks & caches are warm before scoring
    for arm in ARMS_5:
        w = run_one_arm_trial(model, processor, arm, trials[0], base_slot_row, slot_vecs)
        w["is_warmup"] = True
        runs.append(w)

    # 5-arm Latin-square cyclic counterbalancing across trials!
    t_start = time.perf_counter()
    for idx, tm in enumerate(trials):
        shift = idx % len(ARMS_5)
        order = ARMS_5[shift:] + ARMS_5[:shift]
        row_line = []
        for arm in order:
            rec = run_one_arm_trial(model, processor, arm, tm, base_slot_row, slot_vecs)
            rec["is_warmup"] = False
            rec["arm_order_in_trial"] = order
            runs.append(rec)
            ok_ch = "OK" if rec["correct_within_deadline"]["D900ms"] else ("LATE" if rec["correct_any_time"] else "ERR")
            row_line.append(f"{arm.split('_')[0]}:{rec['commit_ms']:.0f}ms({ok_ch})")
        print(f"[{suite_name}] {idx+1:2d}/{len(trials)} {tm['trial_id']:<34s} | " + "  ".join(row_line), flush=True)

    runs_path = out_dir / "runs.jsonl"
    with runs_path.open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize_5arm_runs(runs, suite_name)
    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Fail-Closed CPU Audit Mode (ZERO GPU required!)
# ---------------------------------------------------------------------------
def audit_phase_f() -> dict:
    print("[phase-f-audit] Starting fail-closed CPU audit...", flush=True)
    # 1. Verify training metadata & native 127,999-row SHA-256 bit-exactness
    v6_a5_meta = json.loads((V6_ARMS_DIR / "a5_rpi" / "train_summary.json").read_text(encoding="utf-8"))
    for arm in ("a2_autopush", "a4_compact", "a4_1tok_host"):
        m = json.loads((PHASE_F_ARMS_DIR / arm / "train_meta.json").read_text(encoding="utf-8"))
        assert m["steps"] == 48 and m["total_presentations"] == 192
        assert m["native_127999_bit_exact"] is True
        assert m["sha256_native_lo"] == v6_a5_meta["sha256_base_rows_0_125032"]
        assert m["sha256_native_hi"] == v6_a5_meta["sha256_base_rows_125034_127999"]
        if arm == "a4_compact":
            assert m["compact_call_ids"] == COMPACT_CALL_EXPECTED_IDS
        if arm == "a4_1tok_host":
            pt = torch.load(PHASE_F_ARMS_DIR / arm / "reserved_slot_125033.pt", map_location="cpu", weights_only=True)
            assert int(pt["slot_id"]) == RESERVED_SLOT_ID
            assert abs(float(pt["vector"].float().norm().item()) - float(m["slot_norm"])) < 1e-2

    # 2. Recompute both Suite F-A and Suite F-B strictly from raw runs.jsonl + event tables!
    base_manifest = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
    fa_trials = {t["trial_id"]: t for t in base_manifest["trials"]}
    fb_trials = {t["trial_id"]: t for t in build_suite_fb_trials(base_manifest["trials"])}

    audit_report = {}
    for name, sdir, tmap in [
        ("suite_fa_showdown2_5arm", SUITE_FA_DIR, fa_trials),
        ("suite_fb_regimes_5arm", SUITE_FB_DIR, fb_trials),
    ]:
        runs = [json.loads(line) for line in (sdir / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        scored = [r for r in runs if not r.get("is_warmup")]
        assert len(scored) == len(tmap) * len(ARMS_5), f"{name}: count mismatch {len(scored)}"

        # Check Latin-square balance
        first_arms = Counter(r["arm_order_in_trial"][0] for r in scored if r["arm"] == r["arm_order_in_trial"][0])
        for r in scored:
            tm = tmap[r["trial_id"]]
            det = r["detail"]
            # Re-derive commit snapshot & gold action from immutable event table
            world = DynamicBoardWorld(
                tm["trial_id"],
                [RowState(**x) for x in tm["initial_rows"]],
                [WorldEvent(**e) for e in tm["events"]],
            )
            gold = e2_gold_action_at_commit(world.snapshot_at(float(r["commit_ms"])), tm["gold_target_entity"])
            assert gold == r["gold_action_at_commit"], f"Gold mismatch on {r['trial_id']} {r['arm']}"
            # Re-parse raw model text
            if r["arm"] in ("a4_compact", "a4_native"):
                raw = det["turn2_text"] if det["called_tool"] else det["turn1_text"]
                if r["arm"] == "a4_compact" and det["called_tool"]:
                    assert det["turn1_token_ids"] == COMPACT_CALL_EXPECTED_IDS, f"Compact IDs mismatch: {det['turn1_token_ids']}"
            else:
                raw = det["raw_text"]
            parsed = parse_e_action(raw)
            assert parsed == r["pred_action"], f"Parse mismatch on {r['trial_id']} {r['arm']}"
            # Re-derive correctness & deadline flags strictly from recomputed gold + parsed action + commit_ms
            act_ok = bool(parsed["action"] == gold["action"])
            ent_ok = bool(parsed["entity"] == gold["entity"])
            exact_ok = bool(act_ok and ent_ok)
            assert act_ok == r["action_correct"] and ent_ok == r["entity_correct"] and exact_ok == r["correct_any_time"]
            for d in (700, 900, 1200, 1500, 3500):
                assert bool(exact_ok and float(r["commit_ms"]) <= d) == r["correct_within_deadline"][f"D{d}ms"]
            # Timing invariants
            assert 0.0 < float(r["prefill_ms"]) < float(r["commit_ms"])
            if r["trigger_ms"] is not None:
                assert float(r["prefill_ms"]) <= float(r["trigger_ms"]) + 0.05
                assert float(r["trigger_ms"]) < float(r["commit_ms"])

        recomputed = summarize_5arm_runs(runs, name)
        saved = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
        assert recomputed["arms"] == saved["arms"], f"{name}: summary arms mismatch!"
        for pk, pv in recomputed["paired_comparisons"].items():
            sv = saved["paired_comparisons"][pk]
            assert pv["n_pairs"] == sv["n_pairs"]
            assert abs(pv["median_diff_a_minus_b_ms"] - sv["median_diff_a_minus_b_ms"]) < 1e-6
            assert abs(pv["median_speedup_b_over_a"] - sv["median_speedup_b_over_a"]) < 1e-6
            for dk, dv in pv["by_deadline"].items():
                assert dv["a_wins"] == sv["by_deadline"][dk]["a_wins"] and dv["b_wins"] == sv["by_deadline"][dk]["b_wins"]
        audit_report[name] = {
            "passed": True,
            "n_scored": len(scored),
            "first_arm_counts": dict(first_arms),
        }

    (PHASE_F_DIR / "audit_report.json").write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")
    print("[phase-f-audit] ALL CHECKS PASSED:", json.dumps(audit_report, indent=2), flush=True)
    return audit_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval", "all", "audit"], default="all")
    args = ap.parse_args()

    PHASE_F_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode in ("train", "all"):
        img_dir = PHASE_F_DIR / "_train_images"
        e2_eps, indep = build_v6_training_episodes(img_dir, seed=20261201)
        replays = build_replay_examples()
        print(f"[phase-f] Built {len(e2_eps)} orthogonal E2 episodes (chi2={indep['chi2']}) + {len(replays)} replays.", flush=True)
        for arm in ("a2_autopush", "a4_compact", "a4_1tok_host"):
            meta = train_phase_f_arm(arm, e2_eps, replays, PHASE_F_ARMS_DIR / arm)
            print(f"[phase-f] Trained {arm}: loss={meta['final_loss']}, wall={meta['train_wall_seconds']}s", flush=True)

    if args.mode in ("eval", "all"):
        base_manifest = json.loads(BLIND_MANIFEST_PATH.read_text(encoding="utf-8"))
        fa_trials = base_manifest["trials"]
        fb_trials = build_suite_fb_trials(fa_trials)
        (PHASE_F_DIR / "suite_fb_manifest.json").write_text(
            json.dumps({"n_trials": len(fb_trials), "trials": fb_trials}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        model, processor, base_slot_row, slot_vecs = load_5arm_model()
        sum_fa = run_suite_5arm(model, processor, base_slot_row, slot_vecs, fa_trials, SUITE_FA_DIR, "suite_fa_showdown2_5arm")
        print("\n=== SUITE F-A SUMMARY (Showdown II 24 Traces x 5 Arms) ===", flush=True)
        print(json.dumps(sum_fa["arms"], indent=2), flush=True)

        sum_fb = run_suite_5arm(model, processor, base_slot_row, slot_vecs, fb_trials, SUITE_FB_DIR, "suite_fb_regimes_5arm")
        print("\n=== SUITE F-B SUMMARY (18 Regime Traces x 5 Arms) ===", flush=True)
        print(json.dumps(sum_fb["arms"], indent=2), flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.mode in ("audit", "all"):
        audit_phase_f()


if __name__ == "__main__":
    main()
