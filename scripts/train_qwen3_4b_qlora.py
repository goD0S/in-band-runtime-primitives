"""Train Qwen3-4B once with 4-bit NF4 QLoRA on the masked runtime-primitive demonstrations."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from prelora_data import read_jsonl
from qwen3_clean_marker.spec import load_model_config

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SEED = 261126
ACCUMULATION = 8
SAVE_STEPS = 20


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def collate(batch):
    return {key: torch.tensor([row[key] for row in batch], dtype=torch.long)
            for key in ("input_ids", "labels")}


class MaskedTokenTrainer(Trainer):
    """Apply the vocabulary head only at the prediction positions with labels."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        if labels.shape[0] != 1:
            raise ValueError("Masked loss expects one sequence per microbatch")
        positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=True)[0]
        outputs = model(**inputs, logits_to_keep=positions)
        targets = labels[0, positions + 1]
        logits = outputs.logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        loss = loss / (targets.numel() if num_items_in_batch is None else num_items_in_batch)
        return (loss, outputs) if return_outputs else loss


def load_rows(train_path):
    gold_manifest = json.loads(train_path.with_name("dataset-manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(train_path.read_bytes()).hexdigest()
    if digest != gold_manifest["sha256"]["train-sft.jsonl"]:
        raise ValueError("Training data differs from the audited manifest")
    rows = read_jsonl(train_path)
    if len(rows) != gold_manifest["train"] or len(rows) % ACCUMULATION:
        raise ValueError("Unexpected training count or incomplete batch")
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        if not 1 < len(ids) == len(labels) <= 512 or not any(x != -100 for x in labels[1:]):
            raise ValueError(f"Invalid training row {row['id']}")
        for segment in row["segments"]:
            start, end = segment["start"], segment["end"]
            target = ids[start:end] if segment["source"] == "sampled" else [-100] * (end - start)
            if labels[start:end] != target:
                raise ValueError(f"Incorrect loss mask on {row['id']}")
    return rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--masked-head", action="store_true", help="equivalent sparse vocabulary projection")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("Epochs must be positive and learning rate must be > 0")
    rows, digest = load_rows(args.train)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("QLoRA requires the verified BF16 CUDA setup")

    args.out.mkdir(parents=True, exist_ok=True)
    checks = args.out / "checkpoints"
    checks.mkdir(exist_ok=True)
    expected_steps = args.epochs * len(rows) // ACCUMULATION
    config = {
        "model": str(args.model.resolve()), "train_sha256": digest, "examples": len(rows),
        "base_dtype": "bfloat16", "epochs": args.epochs, "seed": SEED,
        "batch_size": 1, "gradient_accumulation_steps": ACCUMULATION,
        "quantization": {
            "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16",
            "device_map": {"": 0},
        },
        "r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "modules": list(TARGETS),
        "learning_rate": args.lr, "scheduler": "cosine", "warmup_steps": 8,
        "optimizer": "adamw_torch", "gradient_checkpointing": "non-reentrant",
        "save_steps": SAVE_STEPS,
    }
    config_path = args.out / "training-config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Existing run has a different frozen configuration")
    write_json(config_path, config)
    receipt = args.out / "training-summary.json"
    if receipt.exists():
        done = json.loads(receipt.read_text(encoding="utf-8"))
        if done["steps"] != expected_steps or not (args.out / "adapter/adapter_model.safetensors").exists():
            raise ValueError("Finished training receipt has incomplete artifacts")
        print(receipt.read_text(encoding="utf-8"), flush=True)
        return

    set_seed(SEED)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model_class = AutoModelForCausalLM
    targets = list(TARGETS)
    if load_model_config(args.model).get("model_type") == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        model_class = Qwen3VLForConditionalGeneration
        targets = r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\.(" + "|".join(TARGETS) + ")"
    model, loading = model_class.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=quantization,
        output_loading_info=True, local_files_only=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError("Incomplete text checkpoint load")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=config["r"], lora_alpha=config["lora_alpha"], lora_dropout=0.0,
        target_modules=targets, bias="none", task_type="CAUSAL_LM",
    ))
    trainable, total = model.get_nb_trainable_parameters()
    if trainable <= 0 or trainable >= total:
        raise RuntimeError("Unexpected LoRA parameter selection")
    print(json.dumps({"trainable": trainable, "total": total,
                      "trainable_dtype": sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})}),
          flush=True)
    trainer_class = MaskedTokenTrainer if args.masked_head else Trainer
    trainer = trainer_class(
        model=model, train_dataset=rows, data_collator=collate,
        args=TrainingArguments(
            output_dir=str(checks), num_train_epochs=args.epochs,
            per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
            bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=8,
            optim="adamw_torch", seed=SEED, data_seed=SEED,
            logging_steps=5, save_steps=SAVE_STEPS, save_strategy="steps",
            remove_unused_columns=False, report_to=[], disable_tqdm=True,
            dataloader_num_workers=0, dataloader_pin_memory=False,
        ),
    )
    torch.cuda.reset_peak_memory_stats()
    checkpoint = get_last_checkpoint(str(checks))
    if args.masked_head:
        print(json.dumps({"masked_head": True, "resumed_checkpoint": checkpoint}), flush=True)
    trained = trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.state.global_step != expected_steps or not math.isclose(trainer.state.epoch, float(args.epochs)):
        raise RuntimeError(f"Incomplete training: {trainer.state.global_step}/{expected_steps}")
    if not math.isfinite(trained.training_loss):
        raise RuntimeError("Training loss is not finite")
    trainer.save_model(str(args.out / "adapter"))
    trainer.state.save_to_json(str(args.out / "trainer-state.json"))
    if not (args.out / "adapter/adapter_model.safetensors").exists():
        raise RuntimeError("Missing PEFT adapter weights")
    result = {
        "time_hong_kong": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "steps": trainer.state.global_step, "epoch": trainer.state.epoch,
        "examples": len(rows), "trainable": trainable, "total": total,
        "loss": trained.training_loss, "metrics": trained.metrics,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "adapter_sha256": hashlib.sha256((args.out / "adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
    }
    write_json(receipt, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
