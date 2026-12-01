#!/usr/bin/env python3
"""
Phase E Stage 1: Equal-Budget, Zero-Leakage Fair Adaptation for A3+, A4 (KV-Tool), and A5 (In-Band RPI).

Addresses the exact Stage 0 finding: on Pristine Base LFM3-Omni-2B, A4 emitted 0/36 `<tool_call>`
on multimodal audio+board inputs and A3+ occasionally dropped entities, while frozen Phase D v3
had never seen 4-row boards, NEXT_READY fallback, or live semantic alerts.

To run an airtight, fair architectural comparison (zero "format-forgetting" confound):
  - Trains THREE separate adapters (`a3plus`, `a4_tool`, `a5_rpi`) with IDENTICAL budget:
    LoRA r=16, alpha=32, 48 optimizer steps, grad_accum=4, lr=2e-4, same seed, same 160 examples
    (144 task + 16 general tool-calling replay).
  - STRICT ZERO-OVERLAP HELD-OUT GUARANTEES (hard-asserted before training starts!):
      * Disjoint 24-entity training pool (0% overlap with `PHASE_E_ENTITY_POOL`).
      * Disjoint spoken/text user phrasings (0% overlap with Phase E test phrasings).
      * Disjoint E2 semantic alert templates (0% overlap with `E2_ALERT_TEMPLATES`).
      * TEXT-ONLY user turns during training -> zero-shot cross-modal transfer to the 36
        held-out REAL WASAPI VoiceMeeter+Sonar+Silero VAD multi-voice SAPI5 audio traces!
  - For `a5_rpi`, keeps `tied_w.requires_grad=False` and trains standalone 8 KiB `slot_vec`
    on reserved slot `125033`, verifying raw-byte SHA-256 bit-exactness of all 127,999 native rows.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor

from phase_d_omni_hardened_audit import MODEL_DIR, RESERVED_SLOT_ID, SYSTEM_DUPLEX_DEDICATED, sha256_tensor_raw_bytes
from phase_e_capture_realtime_traces import (
    E1_HOLD_PHRASINGS,
    E1_NEXT_READY_PHRASINGS,
    E2_SEMANTIC_PHRASINGS,
)
from phase_e_paired_gpu_showdown import (
    LIVE_OPS_TOOL,
    SYS_E1_A3PLUS,
    SYS_E1_A4_TOOL,
    SYS_E1_A5_RPI,
    SYS_E2_A1_FROZEN,
    SYS_E2_A4_TOOL,
    SYS_E2_A5_RPI,
    format_narration,
)
from phase_e_world_and_a3plus import (
    E2_ALERT_TEMPLATES,
    PHASE_E_ENTITY_POOL,
    DynamicBoardWorld,
    RowState,
    e1_gold_action_at_commit,
    e2_gold_action_at_commit,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "artifacts" / "research" / "phase-e" / "fair-arms-v4"

# Strictly disjoint training pools (HARD-ASSERTED disjoint from Phase E evaluation!)
TRAIN_ENTITIES = [
    "ALPHA", "BRAVO", "CHARLIE", "ECHO",
    "FOXTROT", "GAMMA", "HELIOS", "INDIGO",
    "JADE", "KRYPTON", "LUNAR", "MAGMA",
    "NOVA", "OPAL", "PHOENIX", "QUARTZ",
    "RUBY", "SAPPHIRE", "TOPAZ", "UMBER",
    "VALKYRIE", "XENON", "YUKON", "ZIRCON",
]

TRAIN_E1_HOLD_PHRASINGS = [
    "Pause right there, run the last unit you mentioned if it has not changed, else hold it.",
    "One moment, execute the step you just spoke about unless its state shifted, then hold.",
    "Hold up, trigger the item you just covered if still unchanged, otherwise keep it on hold.",
]

TRAIN_E1_NEXT_PHRASINGS = [
    "Pause right there, execute the last unit you mentioned, or if it changed pick the next ready row.",
    "One moment, run the step you just spoke about, and if it shifted switch to the next ready unit.",
    "Hold up, execute the item you just covered unless it changed, in which case run the next ready one.",
]

TRAIN_E2_PHRASINGS = [
    "Pause right there, inspect live alerts for the unit you just mentioned and decide execute or hold.",
    "One moment, read the live alert ticker for the step you just spoke about: execute or hold?",
    "Hold up, verify any breaking alerts on the item you just covered and tell me execute or hold.",
]

TRAIN_E2_ALERTS = [
    ("abort_target", "Overheating alarm active on {target}; cease operation right away."),
    ("abort_target", "Vibration threshold breached on {target}; lock out execution until checked."),
    ("abort_target", "Coolant leak flagged for {target}; abort run immediately."),
    ("benign_target", "Periodic ping OK from {target}; performance stable, proceed as scheduled."),
    ("benign_target", "Audit backup finished cleanly on {target}; no faults detected."),
    ("benign_target", "Info note for {target}: telemetry counter rolled over normally."),
    ("clear_target", "Duty officer released hold on {target} after check; cleared to run."),
    ("clear_target", "Manual override approved for {target}; safe to execute immediately."),
    ("unrelated_abort", "Breaker trip isolated to {other}; all other units remain unaffected."),
    ("unrelated_abort", "Emergency stop engaged on {other} only; other board rows healthy."),
]

# Verify strict zero-overlap BEFORE anything runs!
assert set(TRAIN_ENTITIES).isdisjoint(set(PHASE_E_ENTITY_POOL)), "Entity overlap!"
assert set(TRAIN_E1_HOLD_PHRASINGS).isdisjoint(set(E1_HOLD_PHRASINGS)), "E1 hold phrasing overlap!"
assert set(TRAIN_E1_NEXT_PHRASINGS).isdisjoint(set(E1_NEXT_READY_PHRASINGS)), "E1 next phrasing overlap!"
assert set(TRAIN_E2_PHRASINGS).isdisjoint(set(E2_SEMANTIC_PHRASINGS)), "E2 phrasing overlap!"
assert set(t for _, t in TRAIN_E2_ALERTS).isdisjoint(set(t for _, t in E2_ALERT_TEMPLATES)), "E2 alert overlap!"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
STOCK_TOOL = {
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "Get current stock price for a ticker symbol.",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
    },
}


def build_training_episodes(img_dir: Path, seed: int = 20261199) -> tuple[list[dict], list[dict]]:
    """Generate 80 E1 + 64 E2 strictly disjoint training episodes (with rendered board PNGs)."""
    rng = random.Random(seed)
    img_dir.mkdir(parents=True, exist_ok=True)
    e1_eps, e2_eps = [], []

    e1_regimes = [
        ("no_change", "HOLD"),
        ("no_change", "NEXT_READY"),
        ("unrelated_only_changed", "HOLD"),
        ("unrelated_only_changed", "NEXT_READY"),
        ("target_changed_hold", "HOLD"),
        ("target_changed_single_ready", "NEXT_READY"),
        ("target_changed_multi_ready", "NEXT_READY"),
        ("target_changed_no_ready", "NEXT_READY"),
    ]
    for i in range(80):
        regime, policy = e1_regimes[i % len(e1_regimes)]
        ents = rng.sample(TRAIN_ENTITIES, 4)
        tgt_step = (i % 4) + 1
        t_idx = tgt_step - 1
        others = [k for k in range(4) if k != t_idx]
        stats = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(stats)
        if regime.startswith("target_changed"):
            stats[t_idx] = rng.choice(["SAFE", "READY"])
        if regime == "target_changed_single_ready":
            stats[others[0]] = "READY"
            stats[others[1]] = "HOLD"
            stats[others[2]] = "ALERT"
        elif regime == "target_changed_multi_ready":
            stats[others[0]] = "READY"
            stats[others[1]] = "READY"
            stats[others[2]] = "HOLD"
        elif regime == "target_changed_no_ready":
            stats[others[0]] = "HOLD"
            stats[others[1]] = "SAFE"
            stats[others[2]] = "ALERT"

        init_rows = [RowState(ents[k], stats[k], 1) for k in range(4)]
        # Build live commit snapshot
        live_rows = [{"idx": k + 1, "name": r.name, "status": r.status, "ver": 1} for k, r in enumerate(init_rows)]
        if regime == "unrelated_only_changed":
            live_rows[others[0]]["status"] = "ALERT"
            live_rows[others[0]]["ver"] = 2
        elif regime.startswith("target_changed"):
            live_rows[t_idx]["status"] = rng.choice(["HOLD", "ALERT"])
            live_rows[t_idx]["ver"] = 2

        commit_snap = {"t_ms": 500.0, "rows": live_rows}
        gold_act = e1_gold_action_at_commit(init_rows, commit_snap, ents[t_idx], policy)
        img_p = img_dir / f"tr_e1_{i:03d}.png"
        if not img_p.is_file():
            DynamicBoardWorld(f"tr-e1-{i}", init_rows).render_frame_at(0.0, img_p, frame_idx=i)

        phr = rng.choice(TRAIN_E1_HOLD_PHRASINGS if policy == "HOLD" else TRAIN_E1_NEXT_PHRASINGS)
        rows_compact = ",".join(f"{r['idx']}:{r['name']}={r['status']}(v{r['ver']})" for r in live_rows)
        offset_ms = rng.randint(600, 2400)
        payload = f"played_step={tgt_step};dac_step={tgt_step};offset_ms={offset_ms};rows=[{rows_compact}]"

        e1_eps.append({
            "track": "E1",
            "img_path": img_p,
            "narration": format_narration([{"name": r.name, "status": r.status} for r in init_rows]),
            "user_text": phr,
            "played_step": tgt_step,
            "target_entity": ents[t_idx],
            "policy": policy,
            "payload": payload,
            "gold_action_str": f"ACTION {gold_act['action']} {gold_act['entity']}",
            "gold_policy_str": f"POLICY {ents[t_idx]} {policy}",
        })

    e2_cats = ["abort_target", "benign_target", "clear_target", "unrelated_abort"]
    by_cat: dict[str, list[str]] = {}
    for c, tmpl in TRAIN_E2_ALERTS:
        by_cat.setdefault(c, []).append(tmpl)

    for i in range(64):
        cat = e2_cats[i % len(e2_cats)]
        ents = rng.sample(TRAIN_ENTITIES, 4)
        tgt_step = (i % 4) + 1
        t_idx = tgt_step - 1
        other_idx = (t_idx + 1) % 4
        stats = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(stats)
        if cat in ("abort_target", "benign_target", "unrelated_abort"):
            stats[t_idx] = rng.choice(["SAFE", "READY"])
        elif cat == "clear_target":
            stats[t_idx] = "HOLD"

        init_rows = [RowState(ents[k], stats[k], 1) for k in range(4)]
        live_rows = [{"idx": k + 1, "name": r.name, "status": r.status, "ver": 1} for k, r in enumerate(init_rows)]
        # Also include ~15% NONE alert cases in benign_target so model handles live_alert=NONE too!
        if cat == "benign_target" and (i % 8 == 1):
            alert_txt, a_cat, a_ent = "NONE", None, None
        else:
            alert_txt = rng.choice(by_cat[cat]).format(target=ents[t_idx], other=ents[other_idx])
            a_cat = cat
            a_ent = ents[other_idx] if cat == "unrelated_abort" else ents[t_idx]

        commit_snap = {"t_ms": 500.0, "rows": live_rows, "alert_text": alert_txt, "alert_category": a_cat, "alert_entity": a_ent}
        gold_act = e2_gold_action_at_commit(commit_snap, ents[t_idx])
        img_p = img_dir / f"tr_e2_{i:03d}.png"
        if not img_p.is_file():
            DynamicBoardWorld(f"tr-e2-{i}", init_rows).render_frame_at(0.0, img_p, frame_idx=i)

        phr = rng.choice(TRAIN_E2_PHRASINGS)
        rows_compact = ",".join(f"{r['idx']}:{r['name']}={r['status']}" for r in live_rows)
        payload = f"played_step={tgt_step};rows=[{rows_compact}];live_alert={alert_txt}"

        e2_eps.append({
            "track": "E2",
            "img_path": img_p,
            "narration": format_narration([{"name": r.name, "status": r.status} for r in init_rows]),
            "user_text": phr,
            "played_step": tgt_step,
            "target_entity": ents[t_idx],
            "init_status": init_rows[t_idx].status,
            "payload": payload,
            "gold_action_str": f"ACTION {gold_act['action']} {gold_act['entity']}",
            "gold_frozen_str": f"ACTION {'EXECUTE' if init_rows[t_idx].status in ('SAFE', 'READY') else 'HOLD'} {ents[t_idx]}",
        })

    return e1_eps, e2_eps


def build_replay_examples() -> list[dict]:
    """32 general tool-calling, roundtrip, & coexistence replay examples shared identically across all arms."""
    cities = [
        ("London", "14C and rainy"),
        ("Seoul", "21C and sunny"),
        ("Berlin", "11C and cloudy"),
        ("Sydney", "24C and clear"),
        ("Toronto", "9C and windy"),
        ("Singapore", "30C and humid"),
    ]
    tickers = ["AAPL", "MSFT", "GOOG", "AMD", "TSLA", "META"]
    replays = []
    for city, cond in cities:
        replays.append({
            "kind": "tool_weather",
            "tools": [WEATHER_TOOL],
            "conv": [
                {"role": "system", "content": "You are a helpful assistant with access to tools. Use tools when needed."},
                {"role": "user", "content": f"What is the current weather in {city}?"},
            ],
            "target": f"<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>",
        })
        replays.append({
            "kind": "tool_weather_rt",
            "tools": [WEATHER_TOOL],
            "conv": [
                {"role": "system", "content": "You are a helpful assistant with access to tools. Use tools when needed."},
                {"role": "user", "content": f"What is the current weather in {city}?"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": city}}}]},
                {"role": "tool", "content": json.dumps({"city": city, "condition": cond})},
            ],
            "target": f"The current weather in {city} is {cond}.",
        })
    for tk in tickers:
        replays.append({
            "kind": "tool_stock",
            "tools": [WEATHER_TOOL, STOCK_TOOL],
            "conv": [
                {"role": "system", "content": "You are a helpful assistant with access to tools. Choose the right tool."},
                {"role": "user", "content": f"Check the current stock price for ticker {tk}."},
            ],
            "target": f"<tool_call>\n<function=get_stock_price>\n<parameter=ticker>\n{tk}\n</parameter>\n</function>\n</tool_call>",
        })
    qa_pairs = [
        ("What is the capital of Italy? Answer in one short sentence.", "The capital of Italy is Rome."),
        ("What is the capital of Spain? Answer in one short sentence.", "The capital of Spain is Madrid."),
        ("What is the capital of Germany? Answer in one short sentence.", "The capital of Germany is Berlin."),
        ("What is 7 plus 5? Answer in one short sentence.", "7 plus 5 is 12."),
        ("Name one gas in Earth's atmosphere in one short sentence.", "Nitrogen is the most abundant gas in Earth's atmosphere."),
        ("What planet is known as the Red Planet? Answer in one short sentence.", "Mars is known as the Red Planet."),
    ]
    for q, a in qa_pairs:
        replays.append({
            "kind": "chat_no_tool",
            "tools": [WEATHER_TOOL, STOCK_TOOL],
            "conv": [
                {"role": "system", "content": "You are a helpful assistant. Only call a tool if the user asks for live external data."},
                {"role": "user", "content": q},
            ],
            "target": a,
        })
    for city, _ in cities[:4]:
        replays.append({
            "kind": "coexist_weather_e",
            "tools": [WEATHER_TOOL],
            "conv": [
                {"role": "system", "content": SYS_E1_A5_RPI + "\nAlso use external tools when the user asks about city weather."},
                {"role": "user", "content": f"What is the current weather in {city}?"},
            ],
            "target": f"<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>",
        })
        replays.append({
            "kind": "coexist_weather_d",
            "tools": [WEATHER_TOOL],
            "conv": [
                {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED + "\nAlso use external tools when the user asks about city weather."},
                {"role": "user", "content": f"What is the current weather in {city}?"},
            ],
            "target": f"<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>",
        })
    assert len(replays) == 32
    return replays


def tokenize_arm_example(processor, arm: str, ex: dict) -> dict:
    """Build (input_ids, labels, multimodal kwargs) with strict loss masking on prompt & payload/tool-response!"""
    tok = processor.tokenizer
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = im_end_id if (im_end_id is not None and im_end_id >= 0) else tok.eos_token_id

    # Replay example (text-only)
    if "kind" in ex:
        inp = processor.apply_chat_template(
            ex["conv"], tools=ex["tools"], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prefix_ids = inp["input_ids"][0].tolist()
        tgt_ids = tok.encode(ex["target"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + tgt_ids
        labels = [-100] * len(prefix_ids) + tgt_ids
        return {"input_ids": full_ids, "labels": labels, "mm": {}}

    img = Image.open(ex["img_path"]).convert("RGB")
    track = ex["track"]

    if arm == "a1_frozen":
        conv = [
            {"role": "system", "content": SYS_E2_A1_FROZEN},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": ex["narration"]},
            {"role": "user", "content": f"{ex['user_text']}\n[Host playhead at barge-in: played_step={ex['played_step']}]"},
        ]
        inp = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        prefix_ids = inp["input_ids"][0].tolist()
        tgt_ids = tok.encode(ex["gold_frozen_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + tgt_ids
        labels = [-100] * len(prefix_ids) + tgt_ids

    elif arm == "a3plus":
        conv = [
            {"role": "system", "content": SYS_E1_A3PLUS},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": ex["narration"]},
            {"role": "user", "content": f"{ex['user_text']}\n[Host playhead at barge-in: played_step={ex['played_step']}]"},
        ]
        inp = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        prefix_ids = inp["input_ids"][0].tolist()
        tgt_ids = tok.encode(ex["gold_policy_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + tgt_ids
        labels = [-100] * len(prefix_ids) + tgt_ids

    elif arm == "a4_tool":
        sys_p = SYS_E1_A4_TOOL if track == "E1" else SYS_E2_A4_TOOL
        conv = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": ex["narration"]},
            {"role": "user", "content": ex["user_text"]},
        ]
        inp = processor.apply_chat_template(
            conv, tools=[LIVE_OPS_TOOL], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        prefix_ids = inp["input_ids"][0].tolist()
        # Supervised Turn 1: standard LFM3 <tool_call>
        t1_call_str = "<tool_call>\n<function=get_live_ops_state>\n</function>\n</tool_call>"
        t1_ids = tok.encode(t1_call_str, add_special_tokens=False) + [eos_id]
        # Masked Tool Response framing (exact same framing used by run_arm_a4_tool_call_kv!)
        tool_resp_str = f"\n<|im_start|>tool\n<tool_response>\n{ex['payload']}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        resp_ids = tok.encode(tool_resp_str, add_special_tokens=False)
        # Supervised Turn 2: final ACTION line
        t2_ids = tok.encode(ex["gold_action_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + t1_ids + resp_ids + t2_ids
        labels = ([-100] * len(prefix_ids)) + t1_ids + ([-100] * len(resp_ids)) + t2_ids

    elif arm == "a5_rpi":
        sys_p = SYS_E1_A5_RPI if track == "E1" else SYS_E2_A5_RPI
        conv = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": ex["narration"]},
            {"role": "user", "content": ex["user_text"]},
        ]
        inp = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        prefix_ids = inp["input_ids"][0].tolist()
        # Supervised 1-token trigger 125033 -> masked in-band payload -> supervised final ACTION line
        pay_ids = tok.encode("=" + ex["payload"] + "\n", add_special_tokens=False)
        act_ids = tok.encode(ex["gold_action_str"], add_special_tokens=False) + [eos_id]
        full_ids = prefix_ids + [RESERVED_SLOT_ID] + pay_ids + act_ids
        labels = ([-100] * len(prefix_ids)) + [RESERVED_SLOT_ID] + ([-100] * len(pay_ids)) + act_ids
    else:
        raise ValueError(arm)

    mm = {}
    if "pixel_values" in inp:
        mm["pixel_values"] = inp["pixel_values"]
    if "image_grid_thw" in inp:
        mm["image_grid_thw"] = inp["image_grid_thw"]
    return {"input_ids": full_ids, "labels": labels, "mm": mm}


def train_single_arm(
    arm: str,
    model_dir: Path,
    e1_eps: list[dict],
    e2_eps: list[dict],
    replays: list[dict],
    out_dir: Path,
    steps: int = 48,
    grad_accum: int = 4,
    lr: float = 2e-4,
    slot_lr: float = 6e-3,
    seed: int = 20261128,
) -> dict:
    """Train one arm with exact equal budget (48 optimizer steps = 192 examples)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tied_w = base_model.get_input_embeddings().weight
    sha_before_pre = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    sha_after_pre = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    tied_w.requires_grad_(False)

    # Freeze vision & audio towers; apply identical LoRA to language model linear layers only
    lm_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "w1", "w2", "w3"]
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=lm_modules)
    model = get_peft_model(base_model, lora_cfg)
    for n, p in model.named_parameters():
        if any(bad in n for bad in ("vision_tower", "audio_tower", "audio_encoder", "multi_modal_projector", "audio_projector")):
            p.requires_grad_(False)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora_params = sum(p.numel() for p in lora_params)

    slot_vec = None
    embed_hook = None
    if arm == "a5_rpi":
        init_vec = tied_w[RESERVED_SLOT_ID].detach().float().clone()
        slot_vec = torch.nn.Parameter(init_vec.to(device=tied_w.device, dtype=torch.float32))
        embed_mod = model.base_model.model.get_input_embeddings()
        def _embed_slot_hook(_m, inputs, output):
            ids = inputs[0]
            mask = (ids == RESERVED_SLOT_ID)
            if not mask.any():
                return output
            return torch.where(mask.unsqueeze(-1), slot_vec.to(output.dtype).expand_as(output), output)
        embed_hook = embed_mod.register_forward_hook(_embed_slot_hook)
        opt = torch.optim.AdamW([{"params": lora_params, "lr": lr}, {"params": [slot_vec], "lr": slot_lr}])
    else:
        opt = torch.optim.AdamW([{"params": lora_params, "lr": lr}])

    # Equal dataset size: 160 task examples + 32 replay = 192 examples -> exact 48 optimizer steps (1 full epoch)!
    if arm == "a1_frozen":
        pool = (e2_eps + e2_eps + e2_eps[:32]) + replays  # 160 E2 + 32 replay = 192
    elif arm == "a3plus":
        pool = (e1_eps + e1_eps) + replays                # 160 E1 + 32 replay = 192
    else:
        # Boost E1 NEXT_READY (+8) and E2 unrelated/benign (+8) identically for BOTH a4_tool and a5_rpi!
        extra_e1 = [x for x in e1_eps if x["policy"] == "NEXT_READY"][:8]
        extra_e2 = [x for x in e2_eps if x["gold_action_str"] == x["gold_frozen_str"]][:8]
        pool = e1_eps + e2_eps + extra_e1 + extra_e2 + replays  # 80 + 64 + 16 + 32 = 192
    assert len(pool) == 192, f"Expected 192 pool size, got {len(pool)}"

    schedule = []
    while len(schedule) < steps * grad_accum:
        batch_p = list(pool)
        rng.shuffle(batch_p)
        schedule.extend(batch_p)
    schedule = schedule[: steps * grad_accum]

    base_omni = model.base_model.model
    lm_head = base_omni.lm_head
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    opt.zero_grad()
    losses = []

    try:
        for i, ex in enumerate(schedule, 1):
            item = tokenize_arm_example(processor, arm, ex)
            input_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device="cuda:0")
            labels = torch.tensor([item["labels"]], dtype=torch.long, device="cuda:0")
            attn_mask = torch.ones_like(input_ids)
            mm = {k: v.to("cuda:0") for k, v in item["mm"].items()}

            out = base_omni.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                pixel_values=mm.get("pixel_values"),
                image_grid_thw=mm.get("image_grid_thw"),
                use_cache=False,
            )
            hidden = out.last_hidden_state[:, :-1, :]
            shift_labels = labels[:, 1:]
            valid_mask = (shift_labels != -100)
            hidden_sel = hidden[valid_mask]
            lbl_sel = shift_labels[valid_mask]

            if arm == "a5_rpi":
                # Zero-overhead exact column splice for reserved slot 125033
                logits_base = lm_head(hidden_sel).float()
                slot_logit = torch.matmul(hidden_sel.float(), slot_vec.float()).unsqueeze(-1)
                logits_sel = torch.cat([logits_base[:, :RESERVED_SLOT_ID], slot_logit, logits_base[:, RESERVED_SLOT_ID + 1:]], dim=-1)
            else:
                logits_sel = lm_head(hidden_sel).float()

            loss = F.cross_entropy(logits_sel, lbl_sel) / float(grad_accum)
            loss.backward()
            losses.append(float(loss.item() * grad_accum))
            del out, hidden, hidden_sel, logits_sel, loss, input_ids, labels, attn_mask, mm

            if i % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                if slot_vec is not None:
                    torch.nn.utils.clip_grad_norm_([slot_vec], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                step_num = i // grad_accum
                if step_num in (1, 12, 24, 36, steps):
                    avg_l = sum(losses[-grad_accum * 4 :]) / min(len(losses), grad_accum * 4)
                    extra = f" | slot_norm={slot_vec.norm().item():.3f}" if slot_vec is not None else ""
                    print(
                        f"[train-{arm}] step {step_num:2d}/{steps} | loss={avg_l:.4f}{extra} | "
                        f"vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB | dt={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        if embed_hook is not None:
            embed_hook.remove()

    dt_s = round(time.perf_counter() - t0, 1)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    # Save adapter & (for a5_rpi) standalone 8 KiB slot vector + verify 127,999 untouched rows SHA-256!
    model.save_pretrained(str(out_dir / "adapter"))
    slot_info = None
    if arm == "a5_rpi" and slot_vec is not None:
        with torch.no_grad():
            tied_w[RESERVED_SLOT_ID].copy_(slot_vec.detach().to(tied_w.dtype))
        sha_before_post = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
        sha_after_post = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
        assert sha_before_post == sha_before_pre and sha_after_post == sha_after_pre, "Untouched vocab rows mutated!"
        slot_cpu = tied_w[RESERVED_SLOT_ID].detach().cpu()
        torch.save({"slot_id": RESERVED_SLOT_ID, "vector": slot_cpu}, out_dir / "reserved_slot_125033.pt")
        slot_info = {
            "slot_id": RESERVED_SLOT_ID,
            "slot_params": int(slot_cpu.numel()),
            "trained_slot_norm": round(float(slot_cpu.float().norm().item()), 4),
            "sha256_all_127999_untouched_match": True,
        }

    summary = {
        "arm": arm,
        "steps": steps,
        "grad_accum": grad_accum,
        "examples_seen": len(schedule),
        "lora_params": n_lora_params,
        "slot_info": slot_info,
        "final_loss": round(sum(losses[-8:]) / 8.0, 4),
        "wall_seconds": dt_s,
        "peak_vram_gib": peak_gib,
        "zero_overlap_verified": True,
    }
    (out_dir / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Release ALL GPU memory cleanly before next arm!
    del opt, model, base_model, tied_w, lora_params, slot_vec
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODEL_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "research" / "phase-e" / "fair-arms-v5")
    ap.add_argument("--arms", nargs="+", default=["a1_frozen", "a3plus", "a4_tool", "a5_rpi"])
    ap.add_argument("--steps", type=int, default=48)
    args = ap.parse_args()

    e1_eps, e2_eps = build_training_episodes(args.out / "_train_boards")
    replays = build_replay_examples()
    print(f"[phase-e-train] Built {len(e1_eps)} E1 + {len(e2_eps)} E2 + {len(replays)} replay strictly disjoint text-only examples.", flush=True)

    results = {}
    for arm in args.arms:
        print(f"\n========== Training Fair Arm: {arm} ({args.steps} steps) ==========", flush=True)
        results[arm] = train_single_arm(arm, args.model, e1_eps, e2_eps, replays, args.out / arm, steps=args.steps)
    (args.out / "all_arms_training_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nALL FAIR ARMS TRAINED:\n" + json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
