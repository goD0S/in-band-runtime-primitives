"""Offline Qwen3.5-4B QLoRA pilot: NF4 base + one FP32 shared clock row.

This mirrors the Qwen3 clean-slot trainer, adapted to the Qwen3.5 text model:

  * the tied embedding matrix stays frozen (``requires_grad=False``),
  * a single FP32 vector for row **248077** is trained jointly with LoRA,
  * input embeddings at 248077 are replaced by that vector, and output logits
    at 248077 use ``hidden @ v`` instead of the frozen tied row,
  * every non-slot row is hashed before/after training and must be bit-identical,
  * the release checkpoint is never modified; adapter + slot row are written to
    the pilot namespace.

Training is text-only: the staged ``Qwen3_5ForCausalLM`` directory has no
vision tower and the forward bypasses ``Qwen3_5ForConditionalGeneration``.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
    __package__ = "qwen3_5_clock_token"

from . import metrics, spec, text_model


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_and_validate(data_dir: Path) -> tuple[list[dict], str, dict]:
    """Re-hash and structurally validate the already-verified migrated set."""
    train_path = data_dir / "train-sft.jsonl"
    manifest_path = data_dir / "dataset-manifest.json"
    if not train_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"{data_dir} is missing train-sft.jsonl/dataset-manifest.json")
    manifest = text_model.read_json(manifest_path)
    digest = spec.sha256_file(train_path)
    expected = manifest.get("sha256", {}).get(train_path.name)
    if expected is None or digest != expected:
        raise ValueError(f"{train_path} does not match its manifest hash")
    rows = read_jsonl(train_path)
    if len(rows) != manifest.get("train"):
        raise ValueError(f"expected {manifest.get('train')} rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate training row IDs")
    kinds = Counter(row["kind"] for row in rows)
    if dict(kinds) != manifest.get("train_by_kind"):
        raise ValueError(f"kind counts {dict(kinds)} disagree with the manifest")

    clock_prompt = clock_sampled = 0
    max_len = 0
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        if len(ids) != len(labels) or not 1 < len(ids) <= spec.MAX_PILOT_TOKENS:
            raise ValueError(f"{row['id']}: invalid sequence length")
        if any(token < 0 or token >= spec.VOCAB_ROWS for token in ids):
            raise ValueError(f"{row['id']}: token id outside the embedding table")
        if not any(label != -100 for label in labels[1:]):
            raise ValueError(f"{row['id']}: no supervised target")
        segments = sorted(row["segments"], key=lambda segment: segment["start"])
        cursor = 0
        for segment in segments:
            start, end = segment["start"], segment["end"]
            if start != cursor or not 0 <= start <= end <= len(ids):
                raise ValueError(f"{row['id']}: non-contiguous segment ranges")
            cursor = end
            span = ids[start:end]
            want = span if segment["source"] == "sampled" else [-100] * (end - start)
            if labels[start:end] != want:
                raise ValueError(f"{row['id']}: loss mask mismatch on {segment['source']}")
            if spec.CLOCK_ID in span:
                if segment["source"] == "prompt":
                    clock_prompt += span.count(spec.CLOCK_ID)
                elif segment["source"] == "sampled":
                    clock_sampled += span.count(spec.CLOCK_ID)
                else:
                    raise ValueError(f"{row['id']}: clock id inside an injected span")
            for forbidden in spec.FORBIDDEN_TRIGGER_IDS:
                if forbidden in span:
                    raise ValueError(f"{row['id']}: forbidden trigger id {forbidden}")
        if cursor != len(ids):
            raise ValueError(f"{row['id']}: segments do not cover the sequence")
        max_len = max(max_len, len(ids))
    if clock_prompt != 1024 or clock_sampled != 640:
        raise ValueError(f"clock accounting prompt={clock_prompt}, sampled={clock_sampled}")
    if max_len != manifest.get("max_train_tokens"):
        raise ValueError(f"max tokens {max_len} != manifest {manifest.get('max_train_tokens')}")
    return rows, digest, manifest


def plan_steps(row_count: int, epochs: int, grad_accum: int, limit: int) -> dict:
    used = min(row_count, limit) if limit and limit > 0 else row_count
    if used < 1 or epochs < 1 or grad_accum < 1:
        raise ValueError("rows, epochs, and accumulation must be positive")
    steps = math.ceil(used * epochs / grad_accum)
    return {
        "rows": used,
        "epochs": epochs,
        "gradient_accumulation_steps": grad_accum,
        "steps": steps,
        "warmup_steps": max(4, steps // 10),
    }


def build_config(*, model: Path, data: Path, digest: str, rows: list[dict], manifest: dict,
                 epochs: int, lr: float, slot_lr: float, grad_accum: int, seed: int,
                 limit: int, lora_r: int, lora_alpha: int, lora_dropout: float) -> dict:
    plan = plan_steps(len(rows), epochs, grad_accum, limit)
    return {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-train-v1",
        "phase": "p2-cot-v2",
        "model": model.resolve().as_posix(),
        "model_arch": spec.TEXT_ARCH,
        "text_only_forward": True,
        "vision_tower_loaded": False,
        "data": data.resolve().as_posix(),
        "train_sha256": digest,
        "examples": len(rows),
        "rows_used": plan["rows"],
        "limit": limit,
        "base_dtype": "bfloat16",
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "embedding_quantized": False,
        },
        "epochs": epochs,
        "batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "steps": plan["steps"],
        "warmup_steps": plan["warmup_steps"],
        "learning_rate": lr,
        "slot_learning_rate": slot_lr,
        "scheduler": "cosine",
        "seed": seed,
        "shuffle": False,
        "data_order": "fixed-file-order",
        "lora": {
            "r": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "targets": list(spec.LORA_TARGETS),
        },
        "slot": {
            "id": spec.CLOCK_ID,
            "spelling": spec.CLOCK_SPELLING,
            "name": "clock",
            "dtype": "float32",
            "shared_input_output": True,
            "initial_norm": 0.85,
            "init": "torch.randn(seed) normalized to 0.85",
        },
        "max_train_tokens": max(len(row["input_ids"]) for row in rows),
        "manifest_version": manifest.get("version"),
        "forbidden_trigger_ids": list(spec.FORBIDDEN_TRIGGER_IDS),
    }


def enable_determinism(seed: int) -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    deterministic_algorithms = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        deterministic_algorithms = True
    except Exception:
        pass
    return {
        "seed": seed,
        "data_order": "fixed-file-order",
        "shuffle": False,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "allow_tf32": False,
        "deterministic_algorithms": deterministic_algorithms,
        "deterministic_algorithms_warn_only": True,
        "note": "bitsandbytes NF4 kernels may not be bitwise reproducible on GPU; "
                "compare checkpoint-sha256.json across reruns before claiming bitwise parity.",
    }


def slot_initial_vector(seed: int):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed)
    vector = torch.randn(1, spec.HIDDEN_SIZE, generator=generator, dtype=torch.float32)
    return vector / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12) * 0.85


def _sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def block_hashes(weight, slot_id: int) -> dict:
    return {
        "before_slot": _sha_raw(weight[:slot_id]),
        "after_slot": _sha_raw(weight[slot_id + 1:]),
        "slot_id": slot_id,
    }


def chunked_max_cosine(weight, slot_id: int, vector) -> float:
    """Max cosine of the slot vector against all non-slot vocabulary rows."""
    import torch
    best = -1.0
    v = vector.detach().float().cpu()
    v = v / v.norm().clamp(min=1e-12)
    with torch.no_grad():
        chunk = 8192
        for start in range(0, weight.shape[0], chunk):
            end = min(start + chunk, weight.shape[0])
            block = weight[start:end].detach().float().cpu()
            norms = block.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            sims = (block / norms) @ v
            if start <= slot_id < end:
                sims[slot_id - start] = -1.0
            best = max(best, float(sims.max().item()))
    return round(best, 6)


def slot_logits(hidden, vector):
    """FP32 output logits for the shared slot row."""
    return hidden.float() @ vector.float().T


def apply_slot_logits(logits, row_logits, slot_id: int):
    out = logits.clone()
    out[:, slot_id] = row_logits[:, 0]
    return out


def lr_scale(step: int, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _checkpoint_hashes(out: Path) -> dict:
    files = [
        out / "training-config.json",
        out / "training-summary.json",
        out / "adapter" / "adapter_config.json",
        out / "adapter" / "adapter_model.safetensors",
        out / "slot_rows.pt",
    ]
    return {path.relative_to(out).as_posix(): spec.sha256_file(path)
            for path in files if path.is_file()}


def run_training(args) -> None:
    rows, digest, manifest = load_and_validate(args.data)
    config = build_config(
        model=args.model, data=args.data, digest=digest, rows=rows, manifest=manifest,
        epochs=args.epochs, lr=args.lr, slot_lr=args.slot_lr,
        grad_accum=args.grad_accum, seed=args.seed, limit=args.limit,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "config": config,
                          "slot_init_sha256": None, "steps": config["steps"]}, indent=2))
        return

    if args.out.exists() and (args.out / "training-summary.json").exists() and not args.overwrite:
        raise FileExistsError(f"{args.out} already has a training summary; pass --overwrite")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "training-config.json", config)

    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    determinism = enable_determinism(args.seed)
    model_record = text_model.validate_text_checkpoint(args.model)
    model = text_model.load_text_model(args.model, device=args.device, quantize=True)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=list(spec.LORA_TARGETS), bias="none", task_type="CAUSAL_LM",
    ))
    base = model.base_model.model
    base.tie_weights()
    embed = base.model.embed_tokens
    # prepare_model_for_kbit_training upcasts non-quantized tensors to FP32.
    # The 248320-row tied table would cost 2.5 GiB; keep the frozen table BF16
    # and keep the *slot* parameter FP32 instead.
    with torch.no_grad():
        embed.weight.data = embed.weight.data.to(torch.bfloat16)
    base.lm_head.weight = embed.weight
    embed.weight.requires_grad = False
    if base.lm_head.weight.data_ptr() != embed.weight.data_ptr():
        raise RuntimeError("embed_tokens and lm_head are not tied after preparation")
    if tuple(embed.weight.shape) != (spec.VOCAB_ROWS, spec.HIDDEN_SIZE):
        raise RuntimeError(f"unexpected embedding shape {tuple(embed.weight.shape)}")

    module_names = {name.rsplit(".", 1)[-1] for name, _ in base.named_modules()}
    missing_targets = [target for target in spec.LORA_TARGETS if target not in module_names]
    if missing_targets:
        raise RuntimeError(f"LoRA target modules are absent: {missing_targets}")

    block_before = block_hashes(embed.weight, spec.CLOCK_ID)
    initial = slot_initial_vector(args.seed)
    slot_init_sha = _sha_raw(initial)
    slot_matrix = torch.nn.Parameter(initial.to(device=embed.weight.device))
    lookup = torch.full((spec.VOCAB_ROWS,), -1, dtype=torch.long, device=embed.weight.device)
    lookup[spec.CLOCK_ID] = 0
    slot_id_tensor = torch.tensor([spec.CLOCK_ID], dtype=torch.long, device=embed.weight.device)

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
    if not lora_params:
        raise RuntimeError("PEFT produced no trainable LoRA parameters")
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr},
         {"params": [slot_matrix], "lr": args.slot_lr}],
        weight_decay=0.0,
    )

    total_steps = config["steps"]
    warmup = config["warmup_steps"]
    used_rows = rows[:config["rows_used"]]
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accumulated = 0
    accumulated_loss = 0.0
    tokens_processed = 0
    supervised_tokens = 0
    loss_log = []
    peak_host_rss = metrics.current_rss_gib()

    for epoch in range(args.epochs):
        for index, row in enumerate(used_rows, 1):
            if accumulated == 0:
                step_started = time.perf_counter()
            labels = torch.tensor([row["labels"]], dtype=torch.long, device=embed.weight.device)
            input_ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=embed.weight.device)
            attention_mask = torch.ones_like(input_ids)
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
            if positions.numel() == 0:
                raise RuntimeError(f"{row['id']}: no supervised target after shift")
            targets = labels[0, positions + 1]
            hidden = base.model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
            ).last_hidden_state
            hidden_selected = hidden[0, positions, :]
            frozen_logits = base.lm_head(hidden_selected).float()
            row_logits = slot_logits(hidden_selected, slot_matrix)
            logits = apply_slot_logits(frozen_logits, row_logits, spec.CLOCK_ID)
            loss = functional.cross_entropy(logits, targets)
            (loss / args.grad_accum).backward()
            accumulated_loss += float(loss.item())
            accumulated += 1
            tokens_processed += len(row["input_ids"])
            supervised_tokens += int(positions.numel())
            current_rss = metrics.current_rss_gib()
            if current_rss is not None:
                peak_host_rss = max(peak_host_rss or 0.0, current_rss)
            if accumulated == args.grad_accum or (epoch == args.epochs - 1 and index == len(used_rows)):
                scale = lr_scale(opt_step, warmup, total_steps)
                optimizer.param_groups[0]["lr"] = args.lr * scale
                optimizer.param_groups[1]["lr"] = args.slot_lr * scale
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                torch.nn.utils.clip_grad_norm_([slot_matrix], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_loss = accumulated_loss / accumulated
                entry = {
                    "step": opt_step,
                    "loss": round(mean_loss, 6),
                    "lr": round(args.lr * scale, 9),
                    "slot_lr": round(args.slot_lr * scale, 9),
                    "step_s": round(time.perf_counter() - step_started, 4),
                    "tokens_s": metrics.tokens_per_second(tokens_processed, time.perf_counter() - started),
                    "slot_norm": round(float(slot_matrix.norm(dim=-1).mean().item()), 6),
                    "peak_vram_gib": metrics.gpu_peak_gib(torch),
                }
                loss_log.append(entry)
                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                    print(
                        f"[qwen3.5-pilot] step {opt_step}/{total_steps} loss={mean_loss:.4f} "
                        f"slot_norm={entry['slot_norm']:.3f} vram={entry['peak_vram_gib']}GiB "
                        f"tok/s={entry['tokens_s']} elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
                accumulated_loss = 0.0
                accumulated = 0

    hook.remove()
    train_seconds = time.perf_counter() - started
    model.save_pretrained(str(args.out / "adapter"))
    vectors_cpu = slot_matrix.detach().float().cpu()
    before_slot_row = embed.weight[spec.CLOCK_ID].detach().float().cpu().clone()
    base_row_sha_before = _sha_raw(before_slot_row)
    with torch.no_grad():
        embed.weight[spec.CLOCK_ID] = vectors_cpu[0].to(
            device=embed.weight.device, dtype=embed.weight.dtype)
    block_after = block_hashes(embed.weight, spec.CLOCK_ID)
    if block_before != block_after:
        raise RuntimeError("native embedding rows outside row 248077 were mutated")
    slot_row_hash = _sha_raw(embed.weight[spec.CLOCK_ID])
    max_cos = chunked_max_cosine(embed.weight, spec.CLOCK_ID, vectors_cpu[0])

    slot_payload = {
        "ids": [spec.CLOCK_ID],
        "names": ["clock"],
        "spellings": [spec.CLOCK_SPELLING],
        "vectors": vectors_cpu,
        "dtype": "float32",
        "shared_input_output": True,
        "base_row_sha256_before": base_row_sha_before,
        "written_row_sha256": slot_row_hash,
        "train_seed": args.seed,
        "slot_init_sha256": slot_init_sha,
    }
    torch.save(slot_payload, args.out / "slot_rows.pt")

    checkpoint_seconds = time.perf_counter() - started - train_seconds
    summary = {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-train-v1",
        "config": config,
        "model_validation": model_record,
        "determinism": determinism,
        "steps": opt_step,
        "rows_used": len(used_rows),
        "final_loss": loss_log[-1]["loss"] if loss_log else None,
        "loss_log": loss_log,
        "tokens_processed": tokens_processed,
        "supervised_tokens": supervised_tokens,
        "train_s": round(train_seconds, 2),
        "checkpoint_write_s": round(checkpoint_seconds, 2),
        "tokens_per_s": metrics.tokens_per_second(tokens_processed, train_seconds),
        "supervised_tokens_per_s": metrics.tokens_per_second(supervised_tokens, train_seconds),
        "peak_vram_gib": metrics.gpu_peak_gib(torch),
        "peak_host_rss_gib": metrics.peak_rss_gib() or (
            round(peak_host_rss, 3) if peak_host_rss else None),
        "trainable_lora_params": sum(parameter.numel() for parameter in lora_params),
        "trainable_slot_params": int(slot_matrix.numel()),
        "slot_init_sha256": slot_init_sha,
        "slot": {
            "id": spec.CLOCK_ID,
            "spelling": spec.CLOCK_SPELLING,
            "dtype": "float32",
            "shared_input_output": True,
            "norm": round(float(vectors_cpu[0].norm().item()), 6),
            "row_sha256": slot_row_hash,
            "base_row_sha256_before": base_row_sha_before,
            "max_cos_vs_vocab": max_cos,
        },
        "embedding_block_before": block_before,
        "embedding_block_after": block_after,
        "native_rows_outside_slot_block_bit_exact": block_before == block_after,
        "adapter_sha256": spec.sha256_file(args.out / "adapter" / "adapter_model.safetensors"),
        "slot_rows_sha256": spec.sha256_file(args.out / "slot_rows.pt"),
        "tied_embed_lm_head": True,
        "text_only_forward": True,
        "vision_tower_loaded": False,
    }
    write_json(args.out / "training-summary.json", summary)
    write_json(args.out / "checkpoint-sha256.json", {
        "version": "qwen3.5-4b-p2-cot-v2-pilot-checkpoint-v1",
        "config": config,
        "files": _checkpoint_hashes(args.out),
    })
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_PILOT / "text-base",
                        help="staged text-only Qwen3.5-4B checkpoint")
    parser.add_argument("--data", type=Path, default=spec.DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_PILOT / "qwen3.5-4b-p2-clock-qlora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--slot-lr", type=float, default=5e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first N rows (0 = all 1024)")
    parser.add_argument("--seed", type=int, default=261126)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.grad_accum < 1 or args.lr <= 0 or args.slot_lr <= 0:
        raise ValueError("epochs/accumulation must be >= 1 and learning rates > 0")
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")
    if args.device.startswith("cpu") and not args.dry_run:
        raise ValueError("NF4 QLoRA training requires CUDA; use --dry-run for CPU checks")
    run_training(args)


if __name__ == "__main__":
    main()
