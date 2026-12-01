"""Lightweight 4-bit QLoRA Training for Qwen3-VL-4B-Instruct Atomic `<|fim_suffix|>` Runtime Clock.

Freezes the vision encoder AND lm_head (verifying our token-geometry finding that 151661 `<|fim_suffix|>`
is live and separable in Qwen3-VL-4B with max_cos=0.319), applying LoRA (r=16, alpha=32) only to the
language-model linear projections with strict -100 loss masking on:
  - all vision + system + user prompt tokens
  - all runtime-injected `=<elapsed_ms>\\n` payload tokens
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from PIL import Image
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c1_v2_data import CLOCK_ID, DEFAULT_OUT as DEFAULT_DATA
from phase_c_traffic_eval import DEFAULT_MODEL, load_processor

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_TRAIN_OUT = Path("artifacts/research/qwen3-vl-4b/c1-v2-atomic-qlora")


def build_masked_sample(processor, row):
    """Build multimodal model inputs + strictly masked labels (-100 on prompt, vision, and injected payload)."""
    img = Image.open(row["image"]).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": row["system"]}]},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": row["user"]},
        ]},
    ]
    prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    base_inputs = processor(text=[prompt_str], images=[img], padding=False, return_tensors="pt")
    prompt_ids = base_inputs["input_ids"][0].tolist()

    tok = processor.tokenizer
    pre_ids = tok.encode(row["pre_call"], add_special_tokens=False) if row["pre_call"] else []
    pay_ids = tok.encode(row["payload"], add_special_tokens=False) if row["payload"] else []
    post_ids = tok.encode(row["post_call"] + "<|im_end|>\n", add_special_tokens=False)

    if row["payload"]:
        assert CLOCK_ID in pre_ids, f"Missing atomic CLOCK_ID in {row['id']}"

    full_ids = prompt_ids + pre_ids + pay_ids + post_ids
    labels = [-100] * len(prompt_ids) + pre_ids + [-100] * len(pay_ids) + post_ids
    assert len(full_ids) == len(labels)
    n_extra = len(full_ids) - len(prompt_ids)

    out = dict(base_inputs)
    out["input_ids"] = torch.tensor([full_ids], dtype=torch.long)
    out["attention_mask"] = torch.ones_like(out["input_ids"])
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in out and out[key] is not None and n_extra > 0:
            pad = torch.zeros((out[key].shape[0], n_extra), dtype=out[key].dtype)
            out[key] = torch.cat([out[key], pad], dim=1)
    out["labels"] = torch.tensor([labels], dtype=torch.long)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA / "train.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--slot-id", type=int, default=None,
                        help="train this vocabulary row as a sparse in-band slot (clean-marker arm)")
    parser.add_argument("--slot-lr", type=float, default=5e-3)
    parser.add_argument("--slot-init", type=Path, default=None,
                        help="optional slot_rows.pt whose 'clock' vector initialises --slot-id")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    manifest = json.loads(args.data.with_name("manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    assert digest == manifest["sha256"]["train.jsonl"], "Data hash mismatch vs manifest!"
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]

    torch.manual_seed(20261128)
    args.out.mkdir(parents=True, exist_ok=True)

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
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # Target ONLY language-model projections (keep vision encoder & lm_head 100% frozen!)
    lm_targets = [
        name for name, mod in model.named_modules()
        if "visual" not in name and any(name.endswith("." + t) for t in TARGETS)
    ]
    assert lm_targets, "No language-model LoRA targets found!"
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lm_targets,
    )
    model = get_peft_model(model, lora_cfg)

    # Optional sparse vocabulary slot: one FP32 row trained jointly with the LoRA,
    # injected at embed time so the frozen embedding matrix is never mutated.
    slot_matrix = None
    slot_hook = None
    head_hook = None
    if args.slot_id is not None:
        base_model = model.base_model.model
        base_model.tie_weights()
        embed_module = base_model.get_input_embeddings()
        embed_weight = embed_module.weight
        if embed_weight.shape[0] <= args.slot_id:
            raise SystemExit(f"--slot-id {args.slot_id} outside vocab {embed_weight.shape[0]}")
        if args.slot_init is not None:
            payload = torch.load(args.slot_init, map_location="cpu", weights_only=False)
            names = list(payload["names"])
            index = names.index("clock")
            initial = payload["vectors"][index].float()
            assert int(payload["ids"][index]) == args.slot_id, "slot-init id does not match --slot-id"
        else:
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            initial = torch.randn(embed_weight.shape[1], generator=generator, dtype=torch.float32)
            initial = initial / initial.norm().clamp(min=1e-12) * 0.85
        slot_matrix = torch.nn.Parameter(initial.view(1, -1).to(embed_weight.device))
        lookup = torch.full((embed_weight.shape[0],), -1, dtype=torch.long, device=embed_weight.device)
        lookup[args.slot_id] = 0

        def inject_slot_embed(_module, inputs, output):
            input_ids = inputs[0]
            indices = lookup[input_ids]
            mask = indices >= 0
            if not bool(mask.any()):
                return output
            vectors = slot_matrix[indices.clamp(min=0)].to(output.dtype)
            return torch.where(mask.unsqueeze(-1), vectors, output)

        slot_hook = embed_module.register_forward_hook(inject_slot_embed)
        with torch.no_grad():
            before_block = embed_weight[: args.slot_id].clone()
            after_block = embed_weight[args.slot_id + 1:].clone()
            slot_base_row = embed_weight[args.slot_id].detach().float().clone()

        # The tied lm_head reads the *pristine* row during training unless it is corrected.
        # Reserved pad rows are near-duplicate clones (cos 1.0000 between 151669/151670), so
        # without this hook the cross-entropy cannot separate the trained slot from its clone
        # and the deployed model emits the clone instead.  Adding (v_slot - v_row) . h to the
        # slot logit makes the tied head see exactly the vector the input side uses, with
        # gradients flowing into slot_matrix.
        head_module = base_model.lm_head

        def adjust_slot_logits(_module, inputs, output):
            hidden = inputs[0]
            delta = (slot_matrix[0].float() - slot_base_row).to(hidden.dtype)
            output[..., args.slot_id] = output[..., args.slot_id] + (hidden @ delta)
            return output

        head_hook = head_module.register_forward_hook(adjust_slot_logits)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(json.dumps({"trainable": trainable, "total": total, "lm_target_layers": len(lm_targets)}), flush=True)

    # Pre-build inputs lazily in epoch loop to keep RAM tiny
    total_steps = math.ceil((len(rows) * args.epochs) / args.grad_accum)
    warmup = max(4, total_steps // 10)
    try:
        import bitsandbytes as bnb_lib
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
        if slot_matrix is not None:
            param_groups.append({"params": [slot_matrix], "lr": args.slot_lr})
        optimizer = bnb_lib.optim.PagedAdamW8bit(param_groups)
        opt_name = "PagedAdamW8bit"
    except Exception:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
        if slot_matrix is not None:
            param_groups.append({"params": [slot_matrix], "lr": args.slot_lr})
        optimizer = torch.optim.AdamW(param_groups)
        opt_name = "AdamW"
    print(json.dumps({"optimizer": opt_name, "sparse_logits_to_keep": True, "total_steps": total_steps}), flush=True)

    def lr_for_step(st):
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = (st - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.perf_counter()
    model.train()
    opt_step = 0
    loss_log = []
    acc_loss = 0.0
    acc_count = 0
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    for ep in range(args.epochs):
        for idx, row in enumerate(rows, 1):
            batch = build_masked_sample(processor, row)
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            labels = batch.pop("labels")
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
            targets = labels[0, positions + 1]
            out = model(**batch, use_cache=False, logits_to_keep=positions)
            logits = out.logits[0].float()
            loss = torch.nn.functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item())
            acc_count += 1

            if acc_count == args.grad_accum or (ep == args.epochs - 1 and idx == len(rows)):
                lr = lr_for_step(opt_step)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + ([slot_matrix] if slot_matrix is not None else []), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = acc_loss / acc_count
                loss_log.append({"step": opt_step, "epoch": round(ep + idx / len(rows), 3), "loss": round(mean_l, 4), "lr": round(lr, 6)})
                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_steps:
                    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    print(f"[vl-qlora] step {opt_step}/{total_steps} | loss={mean_l:.4f} | lr={lr:.2e} | vram={vram_gb:.2f}GiB | elapsed={time.perf_counter() - t0:.1f}s", flush=True)
                acc_loss = 0.0
                acc_count = 0

    adapter_dir = args.out / "adapter"
    model.save_pretrained(str(adapter_dir))
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    slot_block = None
    if slot_matrix is not None:
        if slot_hook is not None:
            slot_hook.remove()
        if head_hook is not None:
            head_hook.remove()
        vectors_cpu = slot_matrix.detach().float().cpu()
        torch.save({"ids": [args.slot_id], "names": ["clock"], "vectors": vectors_cpu,
                    "spellings": [manifest["clock_token"]["text"]]}, args.out / "slot_rows.pt")
        with torch.no_grad():
            embed_weight = model.base_model.model.get_input_embeddings().weight
            slot_block = {
                "before_first_slot_sha256": hashlib.sha256(
                    embed_weight[: args.slot_id].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                "after_last_slot_sha256": hashlib.sha256(
                    embed_weight[args.slot_id + 1:].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
            }
    summary = {
        "model": str(args.model),
        "data_sha256": digest,
        "examples": len(rows),
        "epochs": args.epochs,
        "steps": opt_step,
        "trainable_params": trainable,
        "frozen_vision_and_head": True,
        "clock_token_id": CLOCK_ID,
        "slot_id": args.slot_id,
        "slot_init": str(args.slot_init) if args.slot_init else None,
        "slot_norm": round(float(slot_matrix.detach().float().norm().item()), 6) if slot_matrix is not None else None,
        "slot_block_hashes": slot_block,
        "final_loss": loss_log[-1]["loss"],
        "peak_vram_gib": peak_gib,
        "elapsed_s": elapsed_s,
        "loss_log": loss_log,
    }
    (args.out / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("VL QLORA DONE:", json.dumps({k: v for k, v in summary.items() if k != "loss_log"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
