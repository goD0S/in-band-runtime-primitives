"""Train Qwen3-4B 4-bit QLoRA plus dedicated clean-marker embedding rows.

Mirrors the LFM3 single-row sparse-unfreezing technique:

  * the tied embedding matrix stays frozen (requires_grad=False),
  * a small FP32 matrix of slot vectors (one per marker) is optimized jointly
    with language-layer LoRA,
  * input embeddings at marker IDs are replaced by the slot vectors,
  * output logits at those IDs use h @ v instead of the frozen tied row,
  * every non-slot row is hashed before/after training and must be bit-identical.

The base checkpoint is never modified; the adapter and slot rows are written to
the new clean-marker namespace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import rerender, spec, tokenizer_surgery

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SLOT_NAMES = {
    "p1": ("clock", "rand3", "rand4", "rand5"),
    "p2": ("clock",),
    "p3a": ("clock",),
    "p3v2": ("clock",),
}


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve_device(device: str, visible: str | None) -> tuple[str | None, int | str]:
    """Map --device to (CUDA_VISIBLE_DEVICES pin, device_map ordinal).

    When the launcher has not chosen a visible set, pin the requested physical
    GPU so it becomes ordinal 0.  When it has, --device is already an ordinal in
    that set and must not be used as a physical index.
    """
    requested = device.strip().lower()
    if requested in ("cpu", "-1"):
        return "", "cpu"
    index = int(requested.split(":")[-1])
    if index < 0:
        raise ValueError(f"invalid device {device!r}")
    if visible is None:
        return str(index), 0
    return None, index


def load_and_validate(train_path: Path, manifest_path: Path) -> tuple[list[dict], str, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = spec.sha256_file(train_path)
    expected = manifest.get("sha256", {}).get(train_path.name)
    if expected is None or digest != expected:
        raise ValueError(f"{train_path} does not match its manifest hash")
    rows = rerender.read_jsonl(train_path)
    if len(rows) != manifest.get("train"):
        raise ValueError(f"expected {manifest.get('train')} rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate training row IDs")
    max_len = 0
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        if len(ids) != len(labels) or not 1 < len(ids) <= 512:
            raise ValueError(f"{row['id']}: invalid sequence length")
        if not any(label != -100 for label in labels[1:]):
            raise ValueError(f"{row['id']}: no supervised target")
        segments = sorted(row["segments"], key=lambda segment: segment["start"])
        cursor = 0
        for segment in segments:
            if segment["start"] != cursor:
                raise ValueError(f"{row['id']}: non-contiguous segment ranges")
            cursor = segment["end"]
            want = ids[segment["start"]:segment["end"]] if segment["source"] == "sampled" else [-100] * (
                segment["end"] - segment["start"])
            if labels[segment["start"]:segment["end"]] != want:
                raise ValueError(f"{row['id']}: loss mask mismatch on {segment['source']}")
        if cursor != len(ids):
            raise ValueError(f"{row['id']}: segments do not cover the sequence")
        max_len = max(max_len, len(ids))
    return rows, digest, manifest


def _sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _block_hashes(weight, slot_ids: list[int]) -> dict:
    first, last = min(slot_ids), max(slot_ids)
    return {
        "before_first_slot": _sha_raw(weight[:first]),
        "after_last_slot": _sha_raw(weight[last + 1:]),
        "slot_ids": slot_ids,
    }


def _chunked_max_cosine(weight, vectors) -> float:
    """Max cosine of each slot vector against all non-slot vocabulary rows."""
    import torch
    vocab_rows, hidden = weight.shape
    slot_set = set(int(x) for x in vectors.keys())
    best = -1.0
    with torch.no_grad():
        for slot_id, vector in vectors.items():
            v = vector.float().cpu()
            v = v / v.norm().clamp(min=1e-12)
            chunk = 8192
            for start in range(0, vocab_rows, chunk):
                end = min(start + chunk, vocab_rows)
                block = weight[start:end].detach().float().cpu()
                norms = block.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                sims = (block / norms) @ v
                for offset, row_id in enumerate(range(start, end)):
                    if row_id in slot_set:
                        sims[offset] = -1.0
                best = max(best, float(sims.max().item()))
    return round(best, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=tuple(SLOT_NAMES))
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, required=True, help="directory with train-sft.jsonl")
    parser.add_argument("--tokenizer", type=Path, required=True, help="clean-marker tokenizer snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--slot-lr", type=float, default=5e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=8,
                        help="linear warmup; the frozen Study 2 schedule used 8")
    parser.add_argument("--shuffle", dest="shuffle", action="store_true", default=True,
                        help="per-epoch randperm matching HF RandomSampler (default)")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false",
                        help="iterate train-sft.jsonl in frozen file order")
    parser.add_argument("--seed", type=int, default=261126)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.grad_accum < 1 or args.lr <= 0 or args.slot_lr <= 0:
        raise ValueError("epochs/accumulation must be >= 1 and learning rates > 0")
    if args.warmup_steps < 0:
        raise ValueError("warmup steps must be >= 0")

    slot_names = SLOT_NAMES[args.phase]
    markers = {name: spec.MARKER_BY_NAME[name] for name in slot_names}
    slot_ids = [markers[name].id for name in slot_names]
    train_path = args.data / "train-sft.jsonl"
    rows, digest, manifest = load_and_validate(train_path, args.data / "dataset-manifest.json")

    config = {
        "phase": args.phase,
        "model": args.model.resolve().as_posix(),
        "data": train_path.resolve().as_posix(),
        "train_sha256": digest,
        "examples": len(rows),
        "base_dtype": "bfloat16",
        "quantization": {
            "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16",
        },
        "epochs": args.epochs,
        "batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "slot_learning_rate": args.slot_lr,
        "scheduler": "cosine",
        "warmup_steps": args.warmup_steps,
        "data_order": "randperm(seed+epoch)" if args.shuffle else "file",
        "seed": args.seed,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.0, "targets": list(TARGETS)},
        "slots": {name: {"id": markers[name].id, "spelling": markers[name].spelling}
                  for name in slot_names},
        "max_train_tokens": max(len(row["input_ids"]) for row in rows),
        "manifest_version": manifest.get("version"),
    }
    total_steps = math.ceil(len(rows) * args.epochs / args.grad_accum)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": config, "steps": total_steps}, indent=2))
        return

    pin, device_target = resolve_device(args.device, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if pin is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = pin
    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    is_vl = spec.load_model_config(args.model).get("model_type") == "qwen3_vl"
    if is_vl:
        from transformers import Qwen3VLForConditionalGeneration as ModelClass
        targets = r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\.(" + "|".join(TARGETS) + ")"
    else:
        from transformers import AutoModelForCausalLM as ModelClass
        targets = list(TARGETS)
    if device_target != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
        if device_target >= torch.cuda.device_count():
            raise RuntimeError(
                f"--device {args.device!r} resolves to ordinal {device_target}, but "
                f"only {torch.cuda.device_count()} visible CUDA device(s) exist"
            )

    tokenizer = tokenizer_surgery.load_clean_tokenizer(args.tokenizer)
    if args.out.exists() and (args.out / "training-summary.json").exists():
        done = json.loads((args.out / "training-summary.json").read_text(encoding="utf-8"))
        if done.get("config") == config and (args.out / "adapter/adapter_model.safetensors").exists():
            print(json.dumps({"already_trained": True, "out": args.out.as_posix()}, indent=2))
            return
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "training-config.json", config)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    device_target = "cpu" if args.device == "cpu" else int(args.device.split(":")[-1])
    load_kwargs = dict(device_map={"": device_target}, local_files_only=True,
                       output_loading_info=True, quantization_config=quantization)
    try:
        model, loading = ModelClass.from_pretrained(
            args.model, dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        model, loading = ModelClass.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, **load_kwargs)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError("Incomplete text checkpoint load")
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets,
        bias="none", task_type="CAUSAL_LM",
    ))
    base = model.base_model.model
    base.tie_weights()
    embed = base.get_input_embeddings()
    embed.weight.requires_grad = False
    if base.lm_head.weight.data_ptr() != embed.weight.data_ptr():
        raise RuntimeError("embed_tokens and lm_head are not tied in the loaded checkpoint")
    if tuple(embed.weight.shape) != (spec.VOCAB_ROWS, spec.HIDDEN_SIZE):
        raise RuntimeError(f"unexpected embedding shape {tuple(embed.weight.shape)}")

    block_before = _block_hashes(embed.weight, slot_ids)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    initial = torch.randn(len(slot_ids), spec.HIDDEN_SIZE, generator=generator, dtype=torch.float32)
    initial = initial / initial.norm(dim=-1, keepdim=True).clamp(min=1e-12) * 0.85
    slot_matrix = torch.nn.Parameter(initial.to(device=embed.weight.device))

    lookup = torch.full((spec.VOCAB_ROWS,), -1, dtype=torch.long, device=embed.weight.device)
    for index, slot_id in enumerate(slot_ids):
        lookup[slot_id] = index
    slot_ids_tensor = torch.tensor(slot_ids, dtype=torch.long, device=embed.weight.device)

    def inject_slot_embed(_module, inputs, output):
        input_ids = inputs[0]
        indices = lookup[input_ids]
        mask = indices >= 0
        if not bool(mask.any()):
            return output
        vectors = slot_matrix[indices.clamp(min=0)].to(output.dtype)
        return torch.where(mask.unsqueeze(-1), vectors, output)

    hook = embed.register_forward_hook(inject_slot_embed)
    lora_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr},
         {"params": [slot_matrix], "lr": args.slot_lr}],
        weight_decay=0.0,
    )

    def lr_scale(step: int) -> float:
        warmup = config["warmup_steps"]
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accumulated = 0
    accumulated_loss = 0.0
    loss_log = []
    order_log = []
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        if args.shuffle:
            order_generator = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(len(rows), generator=order_generator).tolist()
        order_log.append(hashlib.sha256(",".join(map(str, order)).encode("ascii")).hexdigest())
        for position, index in enumerate(order, 1):
            row = rows[index]
            labels = torch.tensor([row["labels"]], dtype=torch.long, device=embed.weight.device)
            input_ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=embed.weight.device)
            attention_mask = torch.ones_like(input_ids)
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
            targets = labels[0, positions + 1]
            hidden = base.model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
            ).last_hidden_state
            hidden_selected = hidden[0, positions, :]
            frozen_logits = base.lm_head(hidden_selected).float()
            slot_logits = torch.matmul(hidden_selected.float(), slot_matrix.float().T)
            logits = frozen_logits.clone()
            logits[:, slot_ids_tensor] = slot_logits
            loss = functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            accumulated_loss += float(loss.item())
            accumulated += 1
            if accumulated == args.grad_accum or (epoch == args.epochs - 1 and position == len(order)):
                scale = lr_scale(opt_step)
                optimizer.param_groups[0]["lr"] = args.lr * scale
                optimizer.param_groups[1]["lr"] = args.slot_lr * scale
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                torch.nn.utils.clip_grad_norm_([slot_matrix], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_loss = accumulated_loss / accumulated
                loss_log.append({"step": opt_step, "loss": round(mean_loss, 6)})
                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                    vram = torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
                    print(
                        f"[clean-marker:{args.phase}] step {opt_step}/{total_steps} "
                        f"loss={mean_loss:.4f} slot_norm={slot_matrix.norm(dim=-1).mean().item():.3f} "
                        f"vram={vram:.2f}GiB dt={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
                accumulated_loss = 0.0
                accumulated = 0

    hook.remove()
    model.save_pretrained(str(args.out / "adapter"))
    vectors_cpu = slot_matrix.detach().float().cpu()
    slot_payload = {
        "ids": slot_ids,
        "names": list(slot_names),
        "spellings": [markers[name].spelling for name in slot_names],
        "vectors": vectors_cpu,
    }
    torch.save(slot_payload, args.out / "slot_rows.pt")

    with torch.no_grad():
        embed.weight[slot_ids_tensor] = vectors_cpu.to(
            device=embed.weight.device, dtype=embed.weight.dtype
        )
    block_after = _block_hashes(embed.weight, slot_ids)
    if block_before != block_after:
        raise RuntimeError("Native embedding rows outside the slot block were mutated")

    slot_hashes = {
        str(slot_id): _sha_raw(embed.weight[slot_id]) for slot_id in slot_ids
    }
    slot_norms = {
        name: round(float(vectors_cpu[index].norm().item()), 6)
        for index, name in enumerate(slot_names)
    }
    max_cos = _chunked_max_cosine(
        embed.weight, {slot_id: vectors_cpu[index] for index, slot_id in enumerate(slot_ids)}
    )
    summary = {
        "version": "qwen3-4b-clean-marker-train-v1",
        "config": config,
        "steps": opt_step,
        "final_loss": loss_log[-1]["loss"] if loss_log else None,
        "loss_log": loss_log,
        "epoch_order_sha256": order_log,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        if torch.cuda.is_available() else None,
        "train_s": round(time.perf_counter() - started, 2),
        "trainable_lora_params": sum(parameter.numel() for parameter in lora_params),
        "trainable_slot_params": int(slot_matrix.numel()),
        "embedding_block_before": block_before,
        "embedding_block_after": block_after,
        "native_rows_outside_slot_block_bit_exact": block_before == block_after,
        "slot_row_sha256": slot_hashes,
        "slot_norms": slot_norms,
        "slot_max_cos_vs_vocab": max_cos,
        "adapter_sha256": spec.sha256_file(args.out / "adapter" / "adapter_model.safetensors"),
        "slot_rows_sha256": spec.sha256_file(args.out / "slot_rows.pt"),
        "tied_embed_lm_head": True,
        "tokenizer_markers_sha256": spec.sha256_json(spec.marker_manifest(args.model)),
    }
    write_json(args.out / "training-summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
