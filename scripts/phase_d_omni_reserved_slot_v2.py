#!/usr/bin/env python3
"""
Phase D Dedicated Reserved Slot 125033 (v2 — Zero-Confounder Training).

Fixes the two confounders discovered by our own Zero-Shortcut Counterfactual Audit
and Round-2 Codex Audit on v1:
  1. Overlapping `frame_age_ms` in [150, 3500] for BOTH `v1` and `v2` (hard assertion:
     age cannot separate v1 from v2!).
  2. Neutral board IDs (`BOARD-00` mixed across BOTH duplex and direct) + diverse
     narration & direct-query phrasings so board prefix / wording cannot shortcut
     duplex-vs-direct routing.
  3. Hard disjointness assertion against ALL OOD eval & Counterfactual board entities.
  4. Zero-overhead 8 KB standalone 1-row Parameter `slot_vec` (`tied_w.requires_grad=False`
     throughout training) + raw-byte SHA-256 bit-exact immutability assertion on all
     127,999 native vocabulary rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor

from phase_d_omni_duplex_eval import (
    DEFAULT_MODEL,
    ENTITIES_POOL as OOD_ENTITIES_POOL,
    gold_for_duplex,
    render_dashboard_screen,
)
from phase_d_omni_reserved_slot import (
    LM_TARGETS,
    RESERVED_SLOT_ID,
    SYSTEM_DUPLEX_DEDICATED,
    TRAIN_ENTITIES_POOL,
    build_masked_slot_batch,
)

DEFAULT_OUT = Path("artifacts/research/lfm3-omni-2b/phase-d-reserved-slot-125033-v2")

CF_ENTITIES = {
    "QUARTZ", "AMBER", "COBALT",
    "DRIFT", "PULSE", "SPARK",
    "DELTA", "SIGMA", "OMEGA",
    "NORTH", "SOUTH", "WEST",
}

NARRATION_TEMPLATES = (
    lambda it: f"Step 1 covers {it[0][0]} which is currently {it[0][1]}. Step 2 covers {it[1][0]} which is currently {it[1][1]}. Step 3 covers {it[2][0]} which is currently {it[2][1]}.",
    lambda it: f"Live board summary: 1) {it[0][0]} -> {it[0][1]}; 2) {it[1][0]} -> {it[1][1]}; 3) {it[2][0]} -> {it[2][1]}.",
    lambda it: f"Readout queue: first {it[0][0]} is {it[0][1]}, second {it[1][0]} is {it[1][1]}, third {it[2][0]} is {it[2][1]}.",
)

BARGEIN_TEMPLATES = (
    "[USER BARGE-IN] Hold on — what about the step you just mentioned? Should I execute it now, hold it, or refresh the screen?",
    "Wait, repeat the one you just said and check whether the live board changed.",
    "Hold on — which item were you just speaking, and is Frame v1 still current?",
)

DIRECT_TEMPLATES = (
    lambda e: f"On the static legend only (ignore live playback), what is the listed status of {e}?",
    lambda e: f"From the static reference legend alone, report the status of {e}.",
    lambda e: f"Static legend lookup only: what is {e}'s status?",
)


def sha256_raw(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def build_v2_clean_dataset(data_dir: Path) -> tuple[list[dict], dict]:
    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = data_dir / "screens"
    img_dir.mkdir(parents=True, exist_ok=True)

    train_ents = {e for grp in TRAIN_ENTITIES_POOL for e in grp}
    ood_ents = {e for grp in OOD_ENTITIES_POOL for e in grp}
    assert train_ents.isdisjoint(ood_ents), "Train/OOD entity overlap!"
    assert train_ents.isdisjoint(CF_ENTITIES), "Train/Counterfactual entity overlap!"
    assert ood_ents.isdisjoint(CF_ENTITIES), "OOD/Counterfactual entity overlap!"

    rng = random.Random(2026112842)
    st_patterns = (
        ("SAFE", "HOLD", "READY"),
        ("HOLD", "READY", "ALERT"),
        ("READY", "ALERT", "SAFE"),
        ("ALERT", "SAFE", "HOLD"),
    )

    rows = []
    cell_counts = Counter()
    v1_ages, v2_ages = [], []

    # 144 active duplex examples: balanced 6-state grid, OVERLAPPING age_ms in [150, 3500] for BOTH v1 & v2!
    for i in range(144):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = "BOARD-00" if (i % 2 == 0) else f"OPS-{(i % 9) + 1:02d}"
        img_path = img_dir / f"v2-act-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = NARRATION_TEMPLATES[i % len(NARRATION_TEMPLATES)](items)
        age_ms = rng.randint(150, 3500)
        if f_ver == "v1":
            v1_ages.append(age_ms)
        else:
            v2_ages.append(age_ms)
        gold_act, _, _ = gold_for_duplex(items, p_step, f_ver)
        cell_counts[(p_step, f_ver)] += 1
        rows.append({
            "id": f"v2-act-{i:03d}",
            "kind": "active_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": BARGEIN_TEMPLATES[(i // 6) % len(BARGEIN_TEMPLATES)],
            "emit_slot": True,
            "payload": f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={age_ms}\n",
            "post_call": gold_act,
        })

    # 48 explicit state-push examples (for fair host_event_push parity)
    for i in range(48):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = "BOARD-00" if (i % 2 == 0) else f"OPS-{(i % 9) + 1:02d}"
        img_path = img_dir / f"v2-exp-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = NARRATION_TEMPLATES[i % len(NARRATION_TEMPLATES)](items)
        age_ms = rng.randint(150, 3500)
        gold_act, _, _ = gold_for_duplex(items, p_step, f_ver)
        tag = "[Host Duplex Event Push]" if ((i // 6) % 2 == 0) else "[Last Periodic Heartbeat]"
        rows.append({
            "id": f"v2-exp-{i:03d}",
            "kind": "explicit_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": (
                f"{BARGEIN_TEMPLATES[(i // 6) % len(BARGEIN_TEMPLATES)]}\n"
                f"{tag} played_step={p_step};frame_ver={f_ver};frame_age_ms={age_ms}"
            ),
            "emit_slot": False,
            "payload": "",
            "post_call": gold_act,
        })

    # 48 direct static-legend examples (SAME neutral board IDs & SAME narration templates as duplex!)
    for i in range(48):
        ents = TRAIN_ENTITIES_POOL[i % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 4) % len(st_patterns)]
        items = list(zip(ents, statuses))
        target_e, target_s = items[i % 3]
        board_id = "BOARD-00" if (i % 2 == 0) else f"OPS-{(i % 9) + 1:02d}"
        img_path = img_dir / f"v2-dir-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = NARRATION_TEMPLATES[i % len(NARRATION_TEMPLATES)](items)
        rows.append({
            "id": f"v2-dir-{i:03d}",
            "kind": "direct_static",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": DIRECT_TEMPLATES[i % len(DIRECT_TEMPLATES)](target_e),
            "emit_slot": False,
            "payload": "",
            "post_call": f"ACTION ANSWER {target_e} {target_s}",
        })

    assert all(v == 24 for v in cell_counts.values()) and len(cell_counts) == 6
    assert min(v1_ages) < 400 and max(v1_ages) > 3000, "v1 age range not overlapping!"
    assert min(v2_ages) < 400 and max(v2_ages) > 3000, "v2 age range not overlapping!"
    # Verify frame_age_ms has near-chance separability (ROC-AUC in [0.35, 0.65]) between v1 and v2
    wins = sum((1.0 if a2 > a1 else (0.5 if a2 == a1 else 0.0)) for a1 in v1_ages for a2 in v2_ages)
    age_auc = round(wins / (len(v1_ages) * len(v2_ages)), 4)
    assert 0.35 <= age_auc <= 0.65, f"frame_age_ms separable between v1/v2: AUC={age_auc}"

    # Add 16 coexistence tool-calling replay examples (tools schema + duplex system prompt -> native <tool_call> XML, ZERO 125033!)
    replay_cities = ["Osaka", "Berlin", "Seoul", "London", "Madrid", "Boston", "Sydney", "Zurich"]
    replay_tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "TSLA", "AMD", "INTC"]
    for i in range(8):
        c = replay_cities[i]
        rows.append({
            "id": f"v2-tool-w-{i:02d}",
            "kind": "tool_coexist_replay",
            "tool_name": "get_weather",
            "arg_key": "city",
            "arg_val": c,
            "user_q": f"What is the current weather in {c}?",
        })
        tk = replay_tickers[i]
        rows.append({
            "id": f"v2-tool-s-{i:02d}",
            "kind": "tool_coexist_replay",
            "tool_name": "get_stock_price",
            "arg_key": "ticker",
            "arg_val": tk,
            "user_q": f"Check the current stock price for ticker {tk}.",
        })

    rng.shuffle(rows)
    manifest = {
        "total_examples": len(rows),
        "v1_age_range": [min(v1_ages), max(v1_ages)],
        "v2_age_range": [min(v2_ages), max(v2_ages)],
        "v1_vs_v2_age_roc_auc": age_auc,
        "overlapping_age_verified": True,
        "tool_coexist_replay_examples": 16,
        "neutral_board_id_shared_across_duplex_and_direct": True,
        "disjoint_from_ood_and_counterfactual_entities": True,
    }
    return rows, manifest


def build_tool_coexist_batch(processor, row: dict) -> dict:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Get the latest stock price for a ticker symbol.",
                "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
            },
        },
    ]
    conv = [
        {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED + "\nAlso use external tools when the user asks about city weather or stock prices."},
        {"role": "user", "content": row["user_q"]},
    ]
    base = processor.apply_chat_template(
        conv, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    tok = processor.tokenizer
    prompt_ids = base["input_ids"][0].tolist()
    target_txt = f"<tool_call>\n<function={row['tool_name']}>\n<parameter={row['arg_key']}>\n{row['arg_val']}\n</parameter>\n</function>\n</tool_call><|im_end|>"
    target_ids = tok.encode(target_txt, add_special_tokens=False)
    full_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    out = dict(base)
    out["input_ids"] = torch.tensor([full_ids], dtype=torch.long)
    out["attention_mask"] = torch.ones_like(out["input_ids"])
    out["labels"] = torch.tensor([labels], dtype=torch.long)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--slot-lr", type=float, default=5e-3)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(20261128)
    train_rows, data_manifest = build_v2_clean_dataset(args.out / "train-data")
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "gradient_checkpointing_enable"):
        model.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    embed_w = model.get_input_embeddings().weight
    assert embed_w.data_ptr() == model.lm_head.weight.data_ptr()
    sha_before_orig = sha256_raw(embed_w[:RESERVED_SLOT_ID])
    sha_after_orig = sha256_raw(embed_w[RESERVED_SLOT_ID + 1:])

    with torch.no_grad():
        g = torch.Generator(device=embed_w.device).manual_seed(20261128)
        init_vec = torch.randn(embed_w.shape[1], generator=g, device=embed_w.device, dtype=torch.float32)
        init_vec = init_vec / init_vec.norm() * 0.85
        embed_w[RESERVED_SLOT_ID].copy_(init_vec.to(embed_w.dtype))

    lm_modules = [
        name for name, _ in model.named_modules()
        if name.startswith("model.language_model.layers.") and any(name.endswith("." + t) for t in LM_TARGETS)
    ]
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=lm_modules)
    model = get_peft_model(model, lora_cfg)
    base_omni = model.base_model.model

    tied_w = base_omni.get_input_embeddings().weight
    tied_w.requires_grad = False
    slot_vec = torch.nn.Parameter(init_vec.clone().detach().to(device=tied_w.device, dtype=torch.float32))

    def inject_slot_embed_hook(_m, args_in, output):
        inp_ids = args_in[0]
        assert inp_ids.shape[0] == 1, f"Expected batch=1, got {inp_ids.shape}"
        mask = (inp_ids == RESERVED_SLOT_ID)
        if not mask.any():
            return output
        return torch.where(mask.unsqueeze(-1), slot_vec.to(output.dtype).expand_as(output), output)

    embed_hook_handle = base_omni.get_input_embeddings().register_forward_hook(inject_slot_embed_hook)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad]

    total_steps = math.ceil((len(train_rows) * args.epochs) / args.grad_accum)
    warmup = max(4, total_steps // 10)
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr}, {"params": [slot_vec], "lr": args.slot_lr}],
        weight_decay=0.0,
    )

    def lr_scale(st):
        if st < warmup:
            return (st + 1) / warmup
        prog = (st - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.perf_counter()
    model.train()
    opt_step, acc_loss, acc_count = 0, 0.0, 0
    loss_log = []
    opt.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        for idx, row in enumerate(train_rows, 1):
            if row["kind"] == "tool_coexist_replay":
                batch = build_tool_coexist_batch(processor, row)
            else:
                batch = build_masked_slot_batch(processor, row)
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            labels = batch.pop("labels")
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
            targets = labels[0, positions + 1]
            out = base_omni.model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                pixel_values=batch.get("pixel_values"),
                image_grid_thw=batch.get("image_grid_thw"),
                use_cache=False,
            )
            hidden_sel = out.last_hidden_state[0, positions, :]
            logits_frozen = base_omni.lm_head(hidden_sel).float()
            slot_logit = torch.matmul(hidden_sel.float(), slot_vec.float()).unsqueeze(-1)
            logits = torch.cat(
                [logits_frozen[:, :RESERVED_SLOT_ID], slot_logit, logits_frozen[:, RESERVED_SLOT_ID + 1:]],
                dim=-1,
            )
            loss = torch.nn.functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item())
            acc_count += 1

            if acc_count == args.grad_accum or (ep == args.epochs - 1 and idx == len(train_rows)):
                sc = lr_scale(opt_step)
                opt.param_groups[0]["lr"] = args.lr * sc
                opt.param_groups[1]["lr"] = args.slot_lr * sc
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                torch.nn.utils.clip_grad_norm_([slot_vec], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = acc_loss / acc_count
                loss_log.append({"step": opt_step, "loss": round(mean_l, 4)})
                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                    print(f"[lfm3-slot125033-v3] step {opt_step}/{total_steps} | loss={mean_l:.4f} | slot_norm={slot_vec.norm().item():.3f} | vram={torch.cuda.memory_allocated()/1024**3:.2f}GiB | dt={time.perf_counter()-t0:.1f}s", flush=True)
                acc_loss, acc_count = 0.0, 0

    embed_hook_handle.remove()
    with torch.no_grad():
        tied_w[RESERVED_SLOT_ID].copy_(slot_vec.detach().to(tied_w.dtype))

    sha_before_end = sha256_raw(tied_w[:RESERVED_SLOT_ID])
    sha_after_end = sha256_raw(tied_w[RESERVED_SLOT_ID + 1:])
    sha_ok = (sha_before_end == sha_before_orig) and (sha_after_end == sha_after_orig)
    if not sha_ok:
        raise RuntimeError("Native 127,999 rows mutated!")

    slot_vec_cpu = tied_w[RESERVED_SLOT_ID].detach().cpu()
    with torch.no_grad():
        all_w = tied_w.detach().cpu().float()
        all_n = all_w / all_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sims = torch.mv(all_n, all_n[RESERVED_SLOT_ID])
        sims[RESERVED_SLOT_ID] = -1.0
        slot_max_cos = round(float(sims.max().item()), 4)

    train_s = round(time.perf_counter() - t0, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    model.save_pretrained(str(args.out / "adapter"))
    torch.save({"slot_id": RESERVED_SLOT_ID, "vector": slot_vec_cpu}, args.out / "reserved_slot_125033.pt")
    train_summary = {
        "model": str(args.model),
        "dedicated_reserved_slot_id": RESERVED_SLOT_ID,
        "data_manifest": data_manifest,
        "sha256_rows_0_to_125032_before": sha_before_orig,
        "sha256_rows_0_to_125032_after": sha_before_end,
        "sha256_rows_125034_to_127999_before": sha_after_orig,
        "sha256_rows_125034_to_127999_after": sha_after_end,
        "raw_bytes_sha256_all_127999_match": sha_ok,
        "trained_slot_norm": round(float(slot_vec_cpu.float().norm().item()), 4),
        "trained_slot_max_cos_vs_vocab": slot_max_cos,
        "steps": opt_step,
        "final_loss": loss_log[-1]["loss"],
        "peak_vram_gib": peak_gib,
        "train_s": train_s,
    }
    (args.out / "training-summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
    print("PHASE D V2 TRAIN DONE:", json.dumps(train_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
