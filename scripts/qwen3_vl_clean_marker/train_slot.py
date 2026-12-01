"""QLoRA + dedicated slot rows for Qwen3-VL-4B-Instruct, text-only arms.

This is the Qwen3-VL counterpart of ``scripts/qwen3_clean_marker/train.py``.  It
differs only where the architecture forces it:

  * the checkpoint is loaded as ``Qwen3VLForConditionalGeneration`` (there is no
    ``AutoModelForCausalLM`` mapping for ``qwen3_vl``),
  * the decoder lives at ``model.model.language_model`` and the embedding table at
    ``model.model.language_model.embed_tokens``,
  * LoRA targets are selected by module name with ``visual`` excluded explicitly,
  * the vision tower is never touched and text-only rows are fed without
    ``pixel_values``, so no image is required for P1/P2/P3.

The sparse-row technique is unchanged: the tied table stays frozen, a small FP32
matrix of slot vectors is optimized, input embeddings at slot IDs are replaced by
those vectors, output logits at those IDs use ``h @ v``, and every non-slot row is
hashed before and after training and must be bit-identical.

``--dry-run`` validates the data, the tokenizer, and the plan on CPU without
torch, peft, or bitsandbytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_vl_clean_marker"

from . import spec, tokenizer_surgery

SLOT_NAMES = {
    "p1": ("clock", "rand3", "rand4", "rand5"),
    "p2": ("clock",),
    "p3a": ("clock",),
    "p3v2": ("clock",),
}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj")
MAX_SEQ_LEN = 512


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_rows(rows: list[dict], manifest: dict, slot_ids: list[int]) -> dict:
    """Fail closed on anything the trainer would otherwise accept silently."""
    if len(rows) != manifest.get("train"):
        raise ValueError(f"expected {manifest.get('train')} rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate training row ids")
    token_total = 0
    supervised = 0
    marker_hits = 0
    max_len = 0
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        if len(ids) != len(labels) or not 1 < len(ids) <= MAX_SEQ_LEN:
            raise ValueError(f"{row['id']}: invalid sequence length {len(ids)}")
        positions = [i for i, label in enumerate(labels) if label != -100]
        if not positions:
            raise ValueError(f"{row['id']}: no supervised target")
        for i in positions:
            if ids[i] != labels[i]:
                raise ValueError(f"{row['id']}: supervised label differs from input id at {i}")
        segments = sorted(row["segments"], key=lambda segment: segment["start"])
        cursor = 0
        for segment in segments:
            if segment["start"] != cursor or segment["end"] <= segment["start"]:
                raise ValueError(f"{row['id']}: non-contiguous segment ranges")
            cursor = segment["end"]
            span = ids[segment["start"]:segment["end"]]
            want = span if segment["source"] == "sampled" else [-100] * len(span)
            if labels[segment["start"]:segment["end"]] != want:
                raise ValueError(f"{row['id']}: loss mask mismatch on {segment['source']}")
        if cursor != len(ids):
            raise ValueError(f"{row['id']}: segments do not cover the sequence")
        token_total += len(ids)
        supervised += len(positions)
        marker_hits += sum(1 for token in ids if token in slot_ids)
        max_len = max(max_len, len(ids))
    if marker_hits == 0:
        raise ValueError("no clean slot token appears in the data")
    return {
        "rows": len(rows),
        "tokens": token_total,
        "supervised_tokens": supervised,
        "slot_token_occurrences": marker_hits,
        "max_len": max_len,
    }


def resolve_device(device: str, visible: str | None) -> tuple[str | None, int | str]:
    requested = device.strip().lower()
    if requested in ("cpu", "-1"):
        return "", "cpu"
    index = int(requested.split(":")[-1])
    if visible is None:
        return str(index), 0
    return None, index


def sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def block_hashes(weight, slot_ids: list[int]) -> dict:
    first, last = min(slot_ids), max(slot_ids)
    return {
        "before_first_slot": sha_raw(weight[:first]),
        "after_last_slot": sha_raw(weight[last + 1:]),
        "slot_ids": slot_ids,
    }


def chunked_max_cosine(weight, vectors) -> float:
    """Max cosine of each slot vector against every non-slot vocabulary row."""
    import torch
    vocab_rows = weight.shape[0]
    slot_set = set(int(key) for key in vectors)
    best = -1.0
    with torch.no_grad():
        for slot_id, vector in vectors.items():
            unit = vector.detach().float().cpu()
            unit = unit / unit.norm().clamp(min=1e-12)
            for start in range(0, vocab_rows, 8192):
                end = min(start + 8192, vocab_rows)
                block = weight[start:end].detach().float().cpu()
                sims = (block / block.norm(dim=-1, keepdim=True).clamp(min=1e-12)) @ unit
                for offset, row_id in enumerate(range(start, end)):
                    if row_id in slot_set:
                        sims[offset] = -1.0
                best = max(best, float(sims.max().item()))
    return round(best, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", required=True, choices=tuple(SLOT_NAMES))
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--slot-lr", type=float, default=5e-3)
    parser.add_argument("--slot-init-scale", type=float, default=0.85)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=261126)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.grad_accum < 1 or args.lr <= 0 or args.slot_lr <= 0:
        raise ValueError("epochs/accumulation must be >= 1 and learning rates > 0")
    if args.slot_init_scale <= 0:
        raise ValueError("slot init scale must be > 0")

    slot_names = SLOT_NAMES[args.phase]
    markers = {name: spec.MARKER_BY_NAME[name] for name in slot_names}
    slot_ids = [markers[name].id for name in slot_names]

    train_path = args.data / "train-sft.jsonl"
    manifest = json.loads((args.data / "dataset-manifest.json").read_text(encoding="utf-8"))
    digest = spec.sha256_file(train_path)
    expected = manifest.get("sha256", {}).get("train-sft.jsonl")
    if expected is None or digest != expected:
        raise ValueError(f"{train_path} does not match its manifest hash")
    rows = read_jsonl(train_path)
    data_report = validate_rows(rows, manifest, slot_ids)

    tokenizer = tokenizer_surgery.load_clean_tokenizer(args.tokenizer)
    tokenizer_ids = {name: tokenizer.convert_tokens_to_ids(markers[name].spelling)
                     for name in slot_names}
    if tokenizer_ids != {name: markers[name].id for name in slot_names}:
        raise ValueError(f"tokenizer slot table mismatch: {tokenizer_ids}")

    total_steps = math.ceil(len(rows) * args.epochs / args.grad_accum)
    config = {
        "version": "qwen3-vl-4b-clean-marker-train-v1",
        "phase": args.phase,
        "model": args.model.resolve().as_posix(),
        "arch": spec.ARCH,
        "data": train_path.resolve().as_posix(),
        "train_sha256": digest,
        "examples": len(rows),
        "data_report": data_report,
        "base_dtype": "bfloat16",
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                         "bnb_4bit_use_double_quant": True,
                         "bnb_4bit_compute_dtype": "bfloat16"},
        "epochs": args.epochs,
        "batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "slot_learning_rate": args.slot_lr,
        "slot_init": {"scheme": "randn(seed).normalized() * scale",
                      "scale": args.slot_init_scale},
        "scheduler": "cosine",
        "warmup_steps": args.warmup_steps,
        "data_order": "randperm(seed+epoch)" if args.shuffle else "file",
        "seed": args.seed,
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0,
                 "targets": list(LORA_TARGETS), "excludes_visual": True},
        "slots": {name: {"id": markers[name].id, "spelling": markers[name].spelling}
                  for name in slot_names},
        "total_steps": total_steps,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": config}, indent=2))
        return

    pin, device_target = resolve_device(args.device, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if pin is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = pin

    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if device_target != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
        if int(device_target) >= torch.cuda.device_count():
            raise RuntimeError(f"only {torch.cuda.device_count()} visible CUDA device(s)")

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
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map={"": device_target},
        local_files_only=True, quantization_config=quantization,
    )
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    target_names = [name for name, _ in model.named_modules()
                    if "visual" not in name and any(name.endswith("." + target)
                                                    for target in LORA_TARGETS)]
    if not target_names:
        raise RuntimeError("no language-model LoRA targets found")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=target_names,
        bias="none", task_type="CAUSAL_LM",
    ))

    base = model.base_model.model
    base.tie_weights()
    embed = base.model.language_model.embed_tokens
    embed.weight.requires_grad = False
    if base.lm_head.weight.data_ptr() != embed.weight.data_ptr():
        raise RuntimeError("lm_head is not tied to the embedding table")
    if tuple(embed.weight.shape) != (spec.VOCAB_ROWS, spec.HIDDEN_SIZE):
        raise RuntimeError(f"unexpected embedding shape {tuple(embed.weight.shape)}")

    before = block_hashes(embed.weight, slot_ids)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    initial = torch.randn(len(slot_ids), spec.HIDDEN_SIZE, generator=generator, dtype=torch.float32)
    initial = initial / initial.norm(dim=-1, keepdim=True).clamp(min=1e-12) * args.slot_init_scale
    slot_matrix = torch.nn.Parameter(initial.to(device=embed.weight.device))

    lookup = torch.full((spec.VOCAB_ROWS,), -1, dtype=torch.long, device=embed.weight.device)
    for index, slot_id in enumerate(slot_ids):
        lookup[slot_id] = index
    slot_ids_tensor = torch.tensor(slot_ids, dtype=torch.long, device=embed.weight.device)

    def inject_slot_embed(_module, inputs, output):
        indices = lookup[inputs[0]]
        mask = indices >= 0
        if not bool(mask.any()):
            return output
        vectors = slot_matrix[indices.clamp(min=0)].to(output.dtype)
        return torch.where(mask.unsqueeze(-1), vectors, output)

    hook = embed.register_forward_hook(inject_slot_embed)
    lora_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr}, {"params": [slot_matrix], "lr": args.slot_lr}],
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
    loss_log: list[dict] = []
    order_log: list[str] = []
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        if args.shuffle:
            generator_epoch = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(len(rows), generator=generator_epoch).tolist()
        order_log.append(hashlib.sha256(",".join(map(str, order)).encode("ascii")).hexdigest())
        for position, index in enumerate(order, 1):
            row = rows[index]
            input_ids = torch.tensor([row["input_ids"]], dtype=torch.long,
                                     device=embed.weight.device)
            labels = torch.tensor([row["labels"]], dtype=torch.long, device=embed.weight.device)
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
            targets = labels[0, positions + 1]
            hidden = base.model.language_model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
            ).last_hidden_state
            selected = hidden[0, positions, :]
            logits = base.lm_head(selected).float()
            slot_logits = torch.matmul(selected.float(), slot_matrix.float().T)
            logits[:, slot_ids_tensor] = slot_logits
            loss = functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            accumulated_loss += float(loss.item())
            accumulated += 1
            if accumulated == args.grad_accum or (epoch == args.epochs - 1
                                                   and position == len(order)):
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
                    print(f"[vl-clean-marker:{args.phase}] step {opt_step}/{total_steps} "
                          f"loss={mean_loss:.4f} "
                          f"slot_norm={slot_matrix.norm(dim=-1).mean().item():.3f} "
                          f"dt={time.perf_counter() - started:.1f}s", flush=True)
                accumulated_loss = 0.0
                accumulated = 0

    hook.remove()
    model.save_pretrained(str(args.out / "adapter"))
    vectors_cpu = slot_matrix.detach().float().cpu()
    torch.save({
        "ids": slot_ids,
        "names": list(slot_names),
        "spellings": [markers[name].spelling for name in slot_names],
        "vectors": vectors_cpu,
    }, args.out / "slot_rows.pt")

    with torch.no_grad():
        embed.weight[slot_ids_tensor] = vectors_cpu.to(device=embed.weight.device,
                                                      dtype=embed.weight.dtype)
    after = block_hashes(embed.weight, slot_ids)
    if before != after:
        raise RuntimeError("native embedding rows outside the slot block were mutated")

    summary = {
        "version": "qwen3-vl-4b-clean-marker-train-v1",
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
        "embedding_block_before": before,
        "embedding_block_after": after,
        "native_rows_outside_slot_block_bit_exact": before == after,
        "slot_row_sha256": {str(i): sha_raw(embed.weight[i]) for i in slot_ids},
        "slot_norms": {name: round(float(vectors_cpu[i].norm().item()), 6)
                       for i, name in enumerate(slot_names)},
        "slot_max_cos_vs_vocab": chunked_max_cosine(
            embed.weight, {i: vectors_cpu[k] for k, i in enumerate(slot_ids)}),
        "tied_embed_lm_head": True,
        "adapter_sha256": spec.sha256_file(args.out / "adapter" / "adapter_model.safetensors"),
        "slot_rows_sha256": spec.sha256_file(args.out / "slot_rows.pt"),
    }
    write_json(args.out / "training-summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
