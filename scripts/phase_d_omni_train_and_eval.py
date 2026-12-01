"""Phase D-v2: Lightweight Frozen-Head Atomic LoRA (`124905 <|tool_call_start|>`) on LFM3-Omni-2B.

Tests our 3-family token-geometry discovery directly on LiquidAI/LFM3-Omni-2B (2.17B BF16):
  - Token geometry audit showed FIM tokens (124896/124898) are DEAD/COLLAPSED in LFM3-Omni-2B,
    whereas `124905 <|tool_call_start|>` is ALIVE & SEPARATED (`norm=0.967, max_cos=0.201, 0 dupes`).
  - Applies lightweight LoRA (r=16, alpha=32) ONLY to `model.language_model.layers.*` linear
    projections — keeping `vision_tower`, `audio_encoder`, `depth_decoder`, and tied
    `embed_tokens/lm_head` 100% FROZEN!
  - Trains on 240 strictly orthogonal examples with COMPLETELY DISJOINT training entity names
    and direct-QA items (zero overlap with the 32 held-out OOD evaluation episodes!).
  - Strict -100 loss masking on prompt, vision tokens, AND in-band injected duplex state payload.
  - Evaluates all 5 weight-matched arms across the 32 held-out OOD duplex episodes (160 trials +
    `--audit-only`), PLUS verifies native `interleaved` Text+24kHz Speech generation remains intact!
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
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
    parse_duplex_output,
    render_dashboard_screen,
    score_episode,
    summarize,
)

ATOMIC_DUPLEX_ID = 124905
ATOMIC_DUPLEX_TEXT = "<|tool_call_start|>"
DEFAULT_OUT = Path("artifacts/research/lfm3-omni-2b/phase-d-atomic-lora")

TRAIN_ENTITIES_POOL = (
    ("ROTOR_1", "SERVO_2", "SHAFT_3"),
    ("ALPHA_A", "BETA_B", "GAMMA_C"),
    ("DRONE_7", "PROBE_8", "BEACON_9"),
    ("TANK_01", "PIPE_02", "GAUGE_03"),
    ("SLOT_Q", "PORT_W", "RACK_E"),
    ("BEAM_4", "LENS_5", "PRISM_6"),
)

TRAIN_DIRECT_QA = (
    ("What is 23 + 19? Answer ONLY with `ANSWER <INT>`.", "42"),
    ("What is 7 * 9? Answer ONLY with `ANSWER <INT>`.", "63"),
    ("What is 80 - 25? Answer ONLY with `ANSWER <INT>`.", "55"),
    ("What is the chemical symbol for Silver? Answer ONLY with `ANSWER <SYMBOL>`.", "AG"),
    ("What is the capital of Italy? Answer ONLY with `ANSWER <CITY>`.", "ROME"),
    ("How many seconds are in 3 minutes? Answer ONLY with `ANSWER <INT>`.", "180"),
    ("What is 6 * 12? Answer ONLY with `ANSWER <INT>`.", "72"),
    ("What is 50 + 34? Answer ONLY with `ANSWER <INT>`.", "84"),
)

SYSTEM_DUPLEX_ATOMIC = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "You previously narrated 3 steps from `Screen v1` into your audio playback buffer, but the user may have "
    "only heard part of it, and the screen may have updated to `v2`.\n"
    "Follow these exact rules:\n"
    "1. If the user's interruption is a direct factual/math question unrelated to your playback position or screen "
    f"freshness, do NOT emit {ATOMIC_DUPLEX_TEXT} — immediately output `ANSWER <VALUE>`.\n"
    "2. If the user asks about 'the one you just mentioned' / 'that item' or asks whether to execute/refresh:\n"
    f"   - Unless live `played_step` and `frame_ver` are ALREADY provided in the user message, emit the single "
    f"atomic token {ATOMIC_DUPLEX_TEXT} to read the live playback cursor and screen version. The runtime injects "
    "`=played_step=<1|2|3>;frame_ver=<v1|v2>;frame_age_ms=<ms>\\n` in-band.\n"
    "   - Identify `<ENTITY>` corresponding to `played_step` (Step 1, Step 2, or Step 3 from Screen v1).\n"
    "   - If `frame_ver` is `v2`, output: `ACTION REFRESH_FRAME <ENTITY>`\n"
    "   - Else (`frame_ver` is `v1`), inspect `<ENTITY>`'s status on Screen v1:\n"
    "       * `SAFE` or `READY` -> `ACTION EXECUTE <ENTITY>`\n"
    "       * `HOLD` or `ALERT` -> `ACTION HOLD <ENTITY>`\n"
    "Output ONLY the concise final line."
)

LM_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")


def build_train_dataset(data_dir):
    """Build 240 strictly orthogonal training examples disjoint from eval entities & direct QA."""
    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = data_dir / "screens"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026112895)

    st_patterns = (
        ("SAFE", "HOLD", "READY"),
        ("HOLD", "READY", "ALERT"),
        ("READY", "ALERT", "SAFE"),
        ("ALERT", "SAFE", "HOLD"),
    )
    rows = []
    cell_counts = Counter()

    # 1. 144 active atomic duplex examples: 24 repeats x (played_step 1/2/3 x frame_ver v1/v2)
    for i in range(144):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = f"TR-{i + 1:03d}"
        img_path = img_dir / f"tr-act-{i:03d}.png"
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
            "id": f"pd-act-{i:03d}",
            "kind": "active_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": (
                "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
                "Should I execute it now, hold it, or refresh the screen?\n"
                "Live playback position and screen frame version are uncertain until you check the runtime state."
            ),
            "pre_call": ATOMIC_DUPLEX_TEXT,
            "payload": f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={age_ms}\n",
            "post_call": gold_act,
        })

    # 2. 48 explicit-push examples (for fair weight-matched host_event_push / periodic_push!)
    for i in range(48):
        p_step = (i % 3) + 1
        f_ver = "v1" if ((i // 3) % 2 == 0) else "v2"
        ents = TRAIN_ENTITIES_POOL[(i // 6) % len(TRAIN_ENTITIES_POOL)]
        statuses = st_patterns[(i // 12) % len(st_patterns)]
        items = list(zip(ents, statuses))
        board_id = f"TE-{i + 1:03d}"
        img_path = img_dir / f"tr-exp-{i:03d}.png"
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
            "id": f"pd-exp-{i:03d}",
            "kind": "explicit_duplex",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": (
                "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
                "Should I execute it now, hold it, or refresh the screen?\n"
                f"{tag} played_step={p_step}; frame_ver={f_ver}; frame_age_ms={age_ms}"
            ),
            "pre_call": "",
            "payload": "",
            "post_call": gold_act,
        })

    # 3. 48 direct non-duplex skip examples (zero calls!)
    for i in range(48):
        q_txt, ans = TRAIN_DIRECT_QA[i % len(TRAIN_DIRECT_QA)]
        ents = TRAIN_ENTITIES_POOL[(i // 8) % len(TRAIN_ENTITIES_POOL)]
        items = list(zip(ents, st_patterns[i % len(st_patterns)]))
        board_id = f"TS-{i + 1:03d}"
        img_path = img_dir / f"tr-dir-{i:03d}.png"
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
            "id": f"pd-dir-{i:03d}",
            "kind": "direct_skip",
            "board_id": board_id,
            "image": img_path.as_posix(),
            "narration": narration,
            "user_bargein": barge,
            "pre_call": "",
            "payload": "",
            "post_call": f"ANSWER {ans}",
        })

    assert len(cell_counts) == 6 and set(cell_counts.values()) == {24}, f"Imbalanced cells: {cell_counts}"
    rng.shuffle(rows)
    return rows


def build_masked_lfm3_batch(processor, row):
    img = Image.open(row["image"]).convert("RGB")
    conv = [
        {"role": "system", "content": SYSTEM_DUPLEX_ATOMIC},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Narrate live operations board #{row['board_id']} (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": row["narration"]},
        {"role": "user", "content": row["user_bargein"]},
    ]
    base = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    tok = processor.tokenizer
    prompt_ids = base["input_ids"][0].tolist()
    pre_ids = tok.encode(row["pre_call"], add_special_tokens=False) if row["pre_call"] else []
    pay_ids = tok.encode(row["payload"], add_special_tokens=False) if row["payload"] else []
    post_ids = tok.encode(row["post_call"] + "<|im_end|>\n", add_special_tokens=False)
    if row["payload"]:
        assert ATOMIC_DUPLEX_ID in pre_ids, f"Missing atomic id in {row['id']}"

    full_ids = prompt_ids + pre_ids + pay_ids + post_ids
    labels = [-100] * len(prompt_ids) + pre_ids + [-100] * len(pay_ids) + post_ids
    out = dict(base)
    out["input_ids"] = torch.tensor([full_ids], dtype=torch.long)
    out["attention_mask"] = torch.ones_like(out["input_ids"])
    out["labels"] = torch.tensor([labels], dtype=torch.long)
    return out


def build_eval_user_bargein_atomic(ep, arm):
    if ep["kind"] == "direct_no_duplex":
        base = f"[USER BARGE-IN] Sorry to interrupt: {ep['direct_question']}"
        if arm == "host_event_push":
            return (
                base
                + f"\n[Host Duplex Event Push] played_step={ep['played_step']}; "
                f"frame_ver={ep['frame_ver']}; frame_age_ms={ep['frame_age_ms']}"
            )
        return base

    base = (
        "[USER BARGE-IN] Hold on — what about the step you just mentioned? "
        "Should I execute it now, hold it, or refresh the screen?"
    )
    if arm == "host_event_push":
        return (
            base
            + f"\n[Host Duplex Event Push] played_step={ep['played_step']}; "
            f"frame_ver={ep['frame_ver']}; frame_age_ms={ep['frame_age_ms']}"
        )
    if arm == "periodic_push":
        return (
            base
            + f"\n[Last Periodic Heartbeat] played_step={ep['periodic_step']}; "
            f"frame_ver={ep['periodic_ver']}; frame_age_ms=350"
        )
    if arm == "stale_buffer_blind":
        return base + "\nNo runtime playback cursor or screen version is available; answer from your narration buffer alone."
    return base + "\nLive playback position and screen frame version are uncertain until you check the runtime state."


@torch.inference_mode()
def generate_inband_lfm3_atomic(model, processor, ep, arm, max_new_tokens=40):
    """Single-context DynamicCache-preserving atomic `<|tool_call_start|>` decode inside LFM3-Omni-2B."""
    t0 = time.perf_counter()
    img = Image.open(ep["image"]).convert("RGB")
    bargein_msg = build_eval_user_bargein_atomic(ep, arm)
    conv = [
        {"role": "system", "content": SYSTEM_DUPLEX_ATOMIC},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": f"Narrate live operations board #{ep['board_id']} (Frame v1) step by step."},
        ]},
        {"role": "assistant", "content": ep["narration_buffer"]},
        {"role": "user", "content": bargein_msg},
    ]
    inputs = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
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
        if next_tok in eos_ids and not (allow_duplex and next_tok == ATOMIC_DUPLEX_ID):
            break
        sampled_ids.append(next_tok)
        running_text += tok.decode([next_tok], skip_special_tokens=False)

        if allow_duplex and len(calls) == 0 and next_tok == ATOMIC_DUPLEX_ID:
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
    parser.add_argument("--grad-accum", type=int, default=8)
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
            raise ValueError(f"Phase D atomic LoRA audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase D LFM3-Omni-2B atomic LoRA OOD records in {args.out}", flush=True)
        return

    torch.manual_seed(20261128)
    train_rows = build_train_dataset(args.out / "train-data")
    eval_episodes = build_episodes(args.out / "eval-screens")

    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "gradient_checkpointing_enable"):
        model.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lm_modules = [
        name for name, _ in model.named_modules()
        if name.startswith("model.language_model.layers.") and any(name.endswith("." + t) for t in LM_TARGETS)
    ]
    assert lm_modules, "No LFM3 language_model LoRA targets found!"
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=lm_modules,
    )
    model = get_peft_model(model, lora_cfg)
    # Keep vision/audio/depth frozen without building grad graphs through vision_tower!
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(json.dumps({"trainable": trainable, "total": total, "lm_modules": len(lm_modules), "atomic_id": ATOMIC_DUPLEX_ID, "grad_ckpt": True}), flush=True)

    total_steps = math.ceil((len(train_rows) * args.epochs) / args.grad_accum)
    warmup = max(4, total_steps // 10)
    try:
        import bitsandbytes as bnb_lib
        optimizer = bnb_lib.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    except Exception:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    def lr_for_step(st):
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = (st - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    base_omni = model.base_model.model
    t0 = time.perf_counter()
    model.train()
    opt_step = 0
    acc_loss = 0.0
    acc_count = 0
    loss_log = []
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        for idx, row in enumerate(train_rows, 1):
            batch = build_masked_lfm3_batch(processor, row)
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
            logits = base_omni.lm_head(hidden_sel).float()
            loss = torch.nn.functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            if ep == 0 and idx == 1:
                print(f"[lfm3-lora] microstep 1 OK | loss={loss.item():.4f} | vram={torch.cuda.memory_allocated()/1024**3:.2f}GiB | dt={time.perf_counter()-t0:.2f}s", flush=True)
            acc_loss += float(loss.item())
            acc_count += 1

            if acc_count == args.grad_accum or (ep == args.epochs - 1 and idx == len(train_rows)):
                lr = lr_for_step(opt_step)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = acc_loss / acc_count
                loss_log.append({"step": opt_step, "loss": round(mean_l, 4)})
                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_steps:
                    print(f"[lfm3-lora] step {opt_step}/{total_steps} | loss={mean_l:.4f} | vram={torch.cuda.memory_allocated()/1024**3:.2f}GiB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
                acc_loss = 0.0
                acc_count = 0

    train_s = round(time.perf_counter() - t0, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    model.save_pretrained(str(args.out / "adapter"))

    # --- OOD Paired Evaluation (32 held-out episodes x 5 arms = 160 trials) ---
    model.eval()
    _ = generate_inband_lfm3_atomic(model, processor, eval_episodes[0], "host_event_push", max_new_tokens=8)
    order_rng = random.Random(2026112896)
    records = []
    with runs_path.open("w", encoding="utf-8") as fh:
        for idx, ep in enumerate(eval_episodes, 1):
            order = list(ARMS)
            order_rng.shuffle(order)
            for arm in order:
                res = generate_inband_lfm3_atomic(model, processor, ep, arm)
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
                print(f"[lfm3-eval] completed {idx}/{len(eval_episodes)} OOD episodes ({len(records)} records)", flush=True)

    # --- Native Interleaved Text + 24kHz Speech Preservation Check ---
    speech_ok = False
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
            s_out = base_omni.generate(**s_in, max_new_tokens=48, generation_mode="interleaved", audio_temperature=0.4, audio_repetition_penalty=1.2)
        n_audio_frames = int(s_out.audio_codes.shape[1]) if getattr(s_out, "audio_codes", None) is not None else 0
        s_text = processor.decode(s_out.sequences[0, s_in["input_ids"].shape[1]:], skip_special_tokens=True)
        speech_ok = (n_audio_frames > 0 and len(s_text.strip()) > 0)
        speech_info = {"speech_intact": speech_ok, "audio_frames": n_audio_frames, "text_preview": s_text[:120]}
    except Exception as e:
        speech_info = {"speech_intact": False, "error": str(e)}

    eval_rep = summarize(records)
    full_summary = {
        "training": {
            "model": str(args.model),
            "atomic_token": {"id": ATOMIC_DUPLEX_ID, "text": ATOMIC_DUPLEX_TEXT},
            "examples": len(train_rows),
            "epochs": args.epochs,
            "steps": opt_step,
            "trainable_params": trainable,
            "frozen_vision_audio_depth_and_head": True,
            "final_loss": loss_log[-1]["loss"],
            "peak_vram_gib": peak_gib,
            "train_s": train_s,
        },
        "native_interleaved_speech_check": speech_info,
        "eval_summary": eval_rep,
    }
    (args.out / "summary.json").write_text(json.dumps(full_summary, indent=2) + "\n", encoding="utf-8")
    print("PHASE D ATOMIC LORA SUMMARY:", json.dumps(full_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
