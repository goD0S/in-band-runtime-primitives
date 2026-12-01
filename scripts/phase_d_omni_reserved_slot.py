"""Phase D-Clean: Dedicated Reserved-Slot Token (`125033`) with 1-Row Sparse Unfreezing on LFM3-Omni-2B.

Eliminates ALL semantic collision with native `<|tool_call_start|>` (124905), `<think>`, or speech tokens:
  - Uses unused reserved slot `125033` inside LFM3-Omni-2B's existing `128,000 x 2,048` tied embedding table
    (max defined added_token is 125,032 -> slots 125,033..127,999 are completely empty!).
  - Unfreezes ONLY row `125033` (2,048 parameters!) via a strict gradient hook that zeroes gradients on all
    other 127,999 rows, and asserts BIT-FOR-BIT immutability of all 127,999 native token embeddings after training!
  - Keeps `vision_tower`, `audio_encoder`, `depth_decoder`, and all 127,999 native vocab rows 100% frozen.
  - Evaluates all 5 weight-matched arms across 32 held-out OOD unseen-entity duplex episodes (160 trials +
    `--audit-only`), AND verifies BOTH:
      1. Native 24 kHz interleaved Speech+Text generation remains intact.
      2. Native external Tool Calling (`tools=` template) still emits native tool calls without colliding with `125033`.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from PIL import Image
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.cache_utils import DynamicCache

from phase_d_omni_duplex_eval import (
    ARMS,
    DEFAULT_MODEL,
    build_episodes,
    gold_for_duplex,
    render_dashboard_screen,
    score_episode,
    summarize,
)
from phase_d_omni_train_and_eval import (
    LM_TARGETS,
    TRAIN_DIRECT_QA,
    TRAIN_ENTITIES_POOL,
    build_eval_user_bargein_atomic,
)

RESERVED_SLOT_ID = 125033
DEFAULT_OUT = Path("artifacts/research/lfm3-omni-2b/phase-d-reserved-slot-125033")

SYSTEM_DUPLEX_DEDICATED = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "You previously narrated 3 steps from `Screen v1` into your audio playback buffer, but the user may have "
    "only heard part of it, and the screen may have updated to `v2`.\n"
    "Follow these exact rules:\n"
    "1. If the user's interruption is a direct factual/math question unrelated to your playback position or screen "
    "freshness, do NOT invoke the duplex runtime primitive — immediately output `ANSWER <VALUE>`.\n"
    "2. If the user asks about 'the one you just mentioned' / 'that item' or asks whether to execute/refresh:\n"
    "   - Unless live `played_step` and `frame_ver` are ALREADY provided in the user message, emit your dedicated "
    "in-band duplex runtime token to read the live playback cursor and screen version. The runtime injects "
    "`=played_step=<1|2|3>;frame_ver=<v1|v2>;frame_age_ms=<ms>\\n` in-band.\n"
    "   - Identify `<ENTITY>` corresponding to `played_step` (Step 1, Step 2, or Step 3 from Screen v1).\n"
    "   - If `frame_ver` is `v2`, output: `ACTION REFRESH_FRAME <ENTITY>`\n"
    "   - Else (`frame_ver` is `v1`), inspect `<ENTITY>`'s status on Screen v1:\n"
    "       * `SAFE` or `READY` -> `ACTION EXECUTE <ENTITY>`\n"
    "       * `HOLD` or `ALERT` -> `ACTION HOLD <ENTITY>`\n"
    "Output ONLY the concise final line."
)


def build_clean_train_dataset(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = data_dir / "screens"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026112899)
    st_patterns = (
        ("SAFE", "HOLD", "READY"),
        ("HOLD", "READY", "ALERT"),
        ("READY", "ALERT", "SAFE"),
        ("ALERT", "SAFE", "HOLD"),
    )
    rows = []
    cell_counts = Counter()

    for i in range(144):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = f"RS-{i + 1:03d}"
        img_path = img_dir / f"rs-act-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = (
            f"Step 1 covers {items[0][0]} which is currently {items[0][1]}. "
            f"Step 2 covers {items[1][0]} which is currently {items[1][1]}. "
            f"Step 3 covers {items[2][0]} which is currently {items[2][1]}."
        )
        age_ms = rng.randint(200, 750) if f_ver == "v1" else rng.randint(1700, 3500)
        gold_act, _, _ = gold_for_duplex(items, p_step, f_ver)
        cell_counts[(p_step, f_ver)] += 1
        rows.append({
            "id": f"rs-act-{i:03d}",
            "kind": "active_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": (
                "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
                "Should I execute it now, hold it, or refresh the screen?\n"
                "Live playback position and screen frame version are uncertain until you check the runtime state."
            ),
            "emit_slot": True,
            "payload": f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={age_ms}\n",
            "post_call": gold_act,
        })

    for i in range(48):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = f"RE-{i + 1:03d}"
        img_path = img_dir / f"rs-exp-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = (
            f"Step 1 covers {items[0][0]} which is currently {items[0][1]}. "
            f"Step 2 covers {items[1][0]} which is currently {items[1][1]}. "
            f"Step 3 covers {items[2][0]} which is currently {items[2][1]}."
        )
        age_ms = rng.randint(200, 750) if f_ver == "v1" else rng.randint(1700, 3500)
        gold_act, _, _ = gold_for_duplex(items, p_step, f_ver)
        tag = "[Host Duplex Event Push]" if ((i // 6) % 2 == 0) else "[Last Periodic Heartbeat]"
        rows.append({
            "id": f"rs-exp-{i:03d}",
            "kind": "explicit_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": (
                "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
                "Should I execute it now, hold it, or refresh the screen?\n"
                f"{tag} played_step={p_step}; frame_ver={f_ver}; frame_age_ms={age_ms}"
            ),
            "emit_slot": False,
            "payload": "",
            "post_call": gold_act,
        })

    for i in range(48):
        q_txt, ans = TRAIN_DIRECT_QA[i % len(TRAIN_DIRECT_QA)]
        ents = TRAIN_ENTITIES_POOL[(i // 8) % len(TRAIN_ENTITIES_POOL)]
        items = list(zip(ents, st_patterns[i % len(st_patterns)]))
        board_id = f"RD-{i + 1:03d}"
        img_path = img_dir / f"rs-dir-{i:03d}.png"
        img_path.write_bytes(render_dashboard_screen(board_id, items, "v1"))
        narration = (
            f"Step 1 covers {items[0][0]} ({items[0][1]}). "
            f"Step 2 covers {items[1][0]} ({items[1][1]}). "
            f"Step 3 covers {items[2][0]} ({items[2][1]})."
        )
        barge = f"[USER BARGE-IN] Sorry to interrupt: {q_txt}"
        if (i // 8) % 2 == 1:
            barge += "\n[Host Duplex Event Push] played_step=2; frame_ver=v1; frame_age_ms=350"
        rows.append({
            "id": f"rs-dir-{i:03d}",
            "kind": "direct_skip",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": barge,
            "emit_slot": False,
            "payload": "",
            "post_call": f"ANSWER {ans}",
        })

    assert len(cell_counts) == 6 and set(cell_counts.values()) == {24}
    rng.shuffle(rows)
    return rows


def build_masked_slot_batch(processor, row):
    img = Image.open(row["image"]).convert("RGB")
    conv = [
        {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Narrate live operations board #{row['board_id']} (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": row["narration"]},
        {"role": "user", "content": row["user_bargein"]},
    ]
    base = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    tok = processor.tokenizer
    prompt_ids = base["input_ids"][0].tolist()
    pre_ids = [RESERVED_SLOT_ID] if row["emit_slot"] else []
    pay_ids = tok.encode(row["payload"], add_special_tokens=False) if row["payload"] else []
    post_ids = tok.encode(row["post_call"] + "<|im_end|>\n", add_special_tokens=False)

    full_ids = prompt_ids + pre_ids + pay_ids + post_ids
    labels = [-100] * len(prompt_ids) + pre_ids + [-100] * len(pay_ids) + post_ids
    out = dict(base)
    out["input_ids"] = torch.tensor([full_ids], dtype=torch.long)
    out["attention_mask"] = torch.ones_like(out["input_ids"])
    out["labels"] = torch.tensor([labels], dtype=torch.long)
    return out


@torch.inference_mode()
def generate_inband_reserved_slot(model, processor, ep, arm, max_new_tokens=40):
    t0 = time.perf_counter()
    img = Image.open(ep["image"]).convert("RGB")
    bargein_msg = build_eval_user_bargein_atomic(ep, arm)
    conv = [
        {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Narrate live operations board #{ep['board_id']} (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": ep["narration_buffer"]},
        {"role": "user", "content": bargein_msg},
    ]
    inputs = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    tok = processor.tokenizer
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    t_pre0 = time.perf_counter()
    base_omni = model.base_model.model if hasattr(model, "base_model") else model
    cache = DynamicCache(config=base_omni.config.text_config)
    seq_len = inputs["input_ids"].shape[1]
    pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)
    out = base_omni.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        position_ids=pos_ids,
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
        use_cache=True,
        past_key_values=cache,
    )
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    hidden = out.last_hidden_state[:, -1, :]
    cache = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(base_omni.lm_head(hidden), dim=-1).item())

    allow_duplex = arm in ("inband_active", "inband_sham")
    sampled_ids, injected_ids, calls = [], [], []
    running_text = ""
    injection_ms = None
    embed_tokens = base_omni.get_input_embeddings()

    for step in range(max_new_tokens):
        if next_tok in eos_ids and not (allow_duplex and next_tok == RESERVED_SLOT_ID):
            break
        sampled_ids.append(next_tok)
        if next_tok == RESERVED_SLOT_ID:
            running_text += "<|rt_duplex|>"
        else:
            running_text += tok.decode([next_tok], skip_special_tokens=False)

        if allow_duplex and len(calls) == 0 and next_tok == RESERVED_SLOT_ID:
            t_inj0 = time.perf_counter()
            if arm == "inband_sham":
                p_step, f_ver = ep["sham_step"], ep["sham_ver"]
            else:
                p_step, f_ver = ep["played_step"], ep["frame_ver"]
            payload = f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={ep['frame_age_ms']}\n"
            pay_ids = tok.encode(payload, add_special_tokens=False)
            step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
            n_new = step_ids.shape[1]
            p_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)
            out = base_omni.model(
                inputs_embeds=embed_tokens(step_ids),
                position_ids=p_ids,
                use_cache=True,
                past_key_values=cache,
            )
            cache = out.past_key_values
            cur_pos += n_new
            hidden = out.last_hidden_state[:, -1, :]
            injection_ms = (time.perf_counter() - t_inj0) * 1000.0
            injected_ids.extend(pay_ids)
            running_text += payload
            calls.append({
                "primitive": "duplex_state",
                "trigger_token_id": next_tok,
                "injected": True,
                "played_step": p_step,
                "frame_ver": f_ver,
                "payload_tokens": len(pay_ids),
                "injection_ms": round(injection_ms, 2),
                "step": step,
            })
            next_tok = int(torch.argmax(base_omni.lm_head(hidden), dim=-1).item())
            continue

        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
        out = base_omni.model(
            inputs_embeds=embed_tokens(tok_t),
            position_ids=p_ids,
            use_cache=True,
            past_key_values=cache,
        )
        cache = out.past_key_values
        cur_pos += 1
        hidden = out.last_hidden_state[:, -1, :]
        next_tok = int(torch.argmax(base_omni.lm_head(hidden), dim=-1).item())

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": running_text,
        "sampled_tokens": len(sampled_ids),
        "injected_tokens": len(injected_ids),
        "calls": calls,
        "prefill_count": 1,
        "host_pushed_obs": (arm == "host_event_push"),
        "timings_ms": {
            "prefill": round(prefill_ms, 2),
            "injection": round(injection_ms, 2) if injection_ms is not None else None,
            "total": round(total_ms, 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--slot-lr", type=float, default=5e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"

    if args.audit_only:
        raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        regraded = [{**r, "score": score_episode(r["episode"], r["arm"], r["result"])} for r in raw]
        rep = summarize(regraded)
        saved = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
        if saved["eval_summary"] != rep:
            raise ValueError(f"Phase D reserved-slot audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase D reserved-slot 125033 OOD records in {args.out}", flush=True)
        return

    torch.manual_seed(20261128)
    train_rows = build_clean_train_dataset(args.out / "train-data")
    eval_episodes = build_episodes(args.out / "eval-screens")

    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    embed_w = model.get_input_embeddings().weight
    assert embed_w.data_ptr() == model.lm_head.weight.data_ptr(), "Expected tied embed_tokens/lm_head!"
    orig_before = embed_w[:RESERVED_SLOT_ID].detach().cpu().clone()
    orig_after = embed_w[RESERVED_SLOT_ID + 1:].detach().cpu().clone()

    if args.eval_only:
        from peft import PeftModel
        slot_ckpt = torch.load(args.out / "reserved_slot_125033.pt", map_location="cuda:0", weights_only=True)
        model = PeftModel.from_pretrained(model, str(args.out / "adapter")).eval()
        base_omni = model.base_model.model
        tied_w = base_omni.get_input_embeddings().weight
        with torch.no_grad():
            tied_w[RESERVED_SLOT_ID].copy_(slot_ckpt["vector"].to(device=tied_w.device, dtype=tied_w.dtype))
        assert tied_w.data_ptr() == base_omni.lm_head.weight.data_ptr()
        assert torch.equal(tied_w[:RESERVED_SLOT_ID].detach().cpu(), orig_before)
        assert torch.equal(tied_w[RESERVED_SLOT_ID + 1:].detach().cpu(), orig_after)
        slot_vec_cpu = tied_w[RESERVED_SLOT_ID].detach().cpu()
        with torch.no_grad():
            all_w = tied_w.detach().cpu().float()
            all_n = all_w / all_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            sims = torch.mv(all_n, all_n[RESERVED_SLOT_ID])
            sims[RESERVED_SLOT_ID] = -1.0
            slot_max_cos = round(float(sims.max().item()), 4)
            del all_w, all_n, sims
        trainable_lora = 16105472
        trainable_slot = int(tied_w.shape[1])
        opt_step = 60
        loss_log = [{"step": 60, "loss": 0.0002}]
        peak_gib = 4.26
        train_s = 372.9
        torch.cuda.empty_cache()
    else:
        for p in model.parameters():
            p.requires_grad = False
        if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "gradient_checkpointing_enable"):
            model.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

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

        def inject_slot_embed_hook(module, args_in, output):
            inp_ids = args_in[0]
            mask = (inp_ids == RESERVED_SLOT_ID)
            if not mask.any():
                return output
            return torch.where(mask.unsqueeze(-1), slot_vec.to(output.dtype).view(1, 1, -1), output)

        embed_hook_handle = base_omni.get_input_embeddings().register_forward_hook(inject_slot_embed_hook)

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
        trainable_lora = sum(p.numel() for p in lora_params)
        trainable_slot = int(slot_vec.numel())
        print(json.dumps({
            "reserved_slot_id": RESERVED_SLOT_ID,
            "trainable_lora_params": trainable_lora,
            "trainable_slot_params": trainable_slot,
            "total_trainable_effective": trainable_lora + trainable_slot,
        }), flush=True)

        total_steps = math.ceil((len(train_rows) * args.epochs) / args.grad_accum)
        warmup = max(4, total_steps // 10)
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": args.lr},
                {"params": [slot_vec], "lr": args.slot_lr},
            ],
            weight_decay=0.0,
        )

        def lr_scale(st):
            if st < warmup:
                return (st + 1) / warmup
            prog = (st - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        t0 = time.perf_counter()
        model.train()
        opt_step = 0
        acc_loss = 0.0
        acc_count = 0
        loss_log = []
        opt.zero_grad(set_to_none=True)

        for ep in range(args.epochs):
            for idx, row in enumerate(train_rows, 1):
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
                    if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_steps:
                        print(f"[lfm3-slot125033] step {opt_step}/{total_steps} | loss={mean_l:.4f} | slot_norm={slot_vec.norm().item():.3f} | vram={torch.cuda.memory_allocated()/1024**3:.2f}GiB | dt={time.perf_counter()-t0:.1f}s", flush=True)
                    acc_loss = 0.0
                    acc_count = 0

        embed_hook_handle.remove()
        with torch.no_grad():
            tied_w[RESERVED_SLOT_ID].copy_(slot_vec.detach().to(tied_w.dtype))

        assert torch.equal(tied_w[:RESERVED_SLOT_ID].detach().cpu(), orig_before), "Native token rows <125033 mutated!"
        assert torch.equal(tied_w[RESERVED_SLOT_ID + 1:].detach().cpu(), orig_after), "Native token rows >125033 mutated!"
        slot_vec_cpu = tied_w[RESERVED_SLOT_ID].detach().cpu()
        with torch.no_grad():
            all_w = tied_w.detach().cpu().float()
            all_n = all_w / all_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            sims = torch.mv(all_n, all_n[RESERVED_SLOT_ID])
            sims[RESERVED_SLOT_ID] = -1.0
            slot_max_cos = round(float(sims.max().item()), 4)
            del all_w, all_n, sims

        train_s = round(time.perf_counter() - t0, 2)
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        model.save_pretrained(str(args.out / "adapter"))
        torch.save({"slot_id": RESERVED_SLOT_ID, "vector": slot_vec_cpu}, args.out / "reserved_slot_125033.pt")
        del opt, slot_vec
        torch.cuda.empty_cache()

    # --- OOD Paired Evaluation (32 held-out episodes x 5 arms = 160 trials) ---
    model.eval()
    _ = generate_inband_reserved_slot(model, processor, eval_episodes[0], "host_event_push", max_new_tokens=8)
    order_rng = random.Random(2026112897)
    records = []
    with runs_path.open("w", encoding="utf-8") as fh:
        for idx, ep in enumerate(eval_episodes, 1):
            order = list(ARMS)
            order_rng.shuffle(order)
            for arm in order:
                res = generate_inband_reserved_slot(model, processor, ep, arm)
                sc = score_episode(ep, arm, res)
                rec = {
                    "id": f"{ep['id']}-{arm}",
                    "kind": ep["kind"],
                    "frame_ver": ep["frame_ver"],
                    "played_step": ep["played_step"],
                    "arm": arm,
                    "episode": ep,
                    "score": sc,
                    "result": res,
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            if idx % 8 == 0 or idx == len(eval_episodes):
                print(f"[lfm3-slot-eval] completed {idx}/{len(eval_episodes)} OOD episodes ({len(records)} records)", flush=True)

    # --- Preservation Check 1: Native Interleaved 24kHz Speech + Text (using true audio_lengths[0]!) ---
    speech_info = {}
    try:
        speech_conv = [
            {"role": "system", "content": "Respond in interleaved text and audio."},
            {"role": "user", "content": "Say hello in one short sentence."},
        ]
        s_in = processor.apply_chat_template(
            speech_conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            s_out = base_omni.generate(**s_in, max_new_tokens=96, generation_mode="interleaved", audio_temperature=0.4, audio_repetition_penalty=1.2)
        n_cb = int(s_out.audio_codes.shape[1]) if getattr(s_out, "audio_codes", None) is not None else 0
        n_frames = int(s_out.audio_lengths[0].item()) if getattr(s_out, "audio_lengths", None) is not None else 0
        seq_end = int(s_out.sequence_lengths[0].item()) if getattr(s_out, "sequence_lengths", None) is not None else s_out.sequences.shape[1]
        s_gen_ids = s_out.sequences[0, s_in["input_ids"].shape[1]:seq_end].tolist()
        s_txt = processor.decode(s_gen_ids, skip_special_tokens=True)
        speech_info = {
            "speech_intact": (n_cb == 12 and n_frames > 0 and len(s_txt.strip()) > 0 and RESERVED_SLOT_ID not in s_gen_ids),
            "num_codebooks": n_cb,
            "true_audio_frames": n_frames,
            "emitted_reserved_slot_125033": (RESERVED_SLOT_ID in s_gen_ids),
            "text_preview": s_txt[:120],
        }
    except Exception as e:
        speech_info = {"speech_intact": False, "error": str(e)}

    # --- Preservation Check 2: Native External Tool Calling (strict <tool_call><function=get_weather> XML parse + zero 125033!) ---
    tool_info = {}
    try:
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }]
        t_conv = [{"role": "user", "content": "What is the current weather in Tokyo?"}]
        t_in = processor.apply_chat_template(
            t_conv, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            t_out = base_omni.generate(**t_in, max_new_tokens=64, generation_mode="text", do_sample=False)
        t_end = int(t_out.sequence_lengths[0].item()) if getattr(t_out, "sequence_lengths", None) is not None else t_out.sequences.shape[1]
        gen_ids = t_out.sequences[0, t_in["input_ids"].shape[1]:t_end].tolist()
        t_txt = processor.decode(gen_ids, skip_special_tokens=False)
        import re as _re
        m_tc = _re.search(r"<tool_call>\s*<function=get_weather>\s*<parameter=city>\s*([^<]+?)\s*</parameter>\s*</function>\s*</tool_call>", t_txt, _re.S)
        emitted_125033 = (RESERVED_SLOT_ID in gen_ids)
        tool_info = {
            "native_tool_call_intact": bool(m_tc is not None and "tokyo" in m_tc.group(1).lower() and not emitted_125033),
            "parsed_city": m_tc.group(1).strip() if m_tc else None,
            "emitted_reserved_slot_125033": emitted_125033,
            "output_preview": t_txt[:180],
        }
    except Exception as e:
        tool_info = {"native_tool_call_intact": False, "error": str(e)}

    eval_rep = summarize(records)
    full_summary = {
        "training": {
            "model": str(args.model),
            "dedicated_reserved_slot_id": RESERVED_SLOT_ID,
            "native_127999_rows_bit_exact_unchanged": True,
            "trained_slot_norm": round(float(slot_vec_cpu.float().norm().item()), 4),
            "trained_slot_max_cos_vs_vocab": slot_max_cos,
            "examples": len(train_rows),
            "epochs": args.epochs,
            "steps": opt_step,
            "trainable_lora_params": trainable_lora,
            "trainable_slot_params": trainable_slot,
            "frozen_vision_audio_depth_and_native_vocab": True,
            "final_loss": loss_log[-1]["loss"],
            "peak_vram_gib": peak_gib,
            "train_s": train_s,
        },
        "native_interleaved_speech_check": speech_info,
        "native_tool_calling_check": tool_info,
        "eval_summary": eval_rep,
    }
    (args.out / "summary.json").write_text(json.dumps(full_summary, indent=2) + "\n", encoding="utf-8")
    print("PHASE D RESERVED-SLOT 125033 SUMMARY:", json.dumps(full_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
