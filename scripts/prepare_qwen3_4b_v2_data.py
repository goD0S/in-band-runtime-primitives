"""Prepare Qwen3-4B-Instruct-2507 v2 P1 & P2 datasets using distinct, pretrained non-degenerate control tokens.

Fixes the dead-token degeneracy discovered in Q4-1 (where vision tokens 151648-151651 had
identical frozen lm_head rows tied with 2,215 dead tokens in text-only Qwen3-4B) by using
four well-separated pretrained FIM control tokens (max full-vocab cosine <= 0.63):
  - clock: 151661 (<|fim_suffix|>, norm=0.6101, max_cos=0.4007)
  - rand3: 151664 (<|file_sep|>,   norm=0.5645, max_cos=0.5520)
  - rand4: 151660 (<|fim_middle|>, norm=0.5535, max_cos=0.5626)
  - rand5: 151659 (<|fim_prefix|>, norm=0.5367, max_cos=0.6298)
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import p1_atomic_data as p1
import p2_cot_deadline_data as p2
from prelora_data import write_jsonl
from train_qwen3_4b_qlora import load_rows

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path("F:/AI/metatuned/qwen3-4b-instruct-2507")
OUT_ROOT = ROOT / "artifacts/research/qwen3-4b"

ATOMIC_TOKENS_V2 = {
    "clock": {"id": 151661, "text": "<|fim_suffix|>"},
    "rand3": {"id": 151664, "text": "<|file_sep|>"},
    "rand4": {"id": 151660, "text": "<|fim_middle|>"},
    "rand5": {"id": 151659, "text": "<|fim_prefix|>"},
}


def qwen3_chat(system, user, examples=()):
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for question, response in examples:
        text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{response}\n"
    return text + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def remap_system(system_text, tokens):
    return (
        system_text
        .replace("<|box_start|>", tokens["clock"]["text"])
        .replace("<|box_end|>", tokens["rand3"]["text"])
        .replace("<|quad_start|>", tokens["rand4"]["text"])
        .replace("<|quad_end|>", tokens["rand5"]["text"])
    )


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    for name, info in ATOMIC_TOKENS_V2.items():
        enc = tokenizer.encode(info["text"], add_special_tokens=False)
        assert enc == [info["id"]], f"{name}: expected {[info['id']]}, got {enc}"
        assert tokenizer.decode(enc) == info["text"]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tokens_path = OUT_ROOT / "atomic-tokens-v2.json"
    tokens_path.write_text(json.dumps({
        "model": MODEL_DIR.as_posix(),
        "selection_reason": "Pretrained non-degenerate FIM special tokens (full-vocab max cosine <= 0.63)",
        "atomic_tokens": ATOMIC_TOKENS_V2,
    }, indent=2) + "\n", encoding="utf-8")

    # Patch p1 & p2 modules cleanly for v2 dataset encoding.
    p1.chat = qwen3_chat
    p1.SYSTEM = remap_system(p1.SYSTEM, ATOMIC_TOKENS_V2)
    p1.ATOMIC_TOKENS.clear()
    p1.ATOMIC_TOKENS.update(ATOMIC_TOKENS_V2)

    p2.chat = qwen3_chat
    p2.SYSTEM = remap_system(p2.SYSTEM, ATOMIC_TOKENS_V2)
    p2.CLOCK_ID = ATOMIC_TOKENS_V2["clock"]["id"]
    p2.CLOCK_TEXT = ATOMIC_TOKENS_V2["clock"]["text"]

    # 1. Build P1-v2
    p1_out = OUT_ROOT / "p1-atomic-v2-data"
    p1_out.mkdir(parents=True, exist_ok=True)
    rng1 = random.Random(p1.SEED)
    p1_train_cases = p1.make_train_cases(rng1)
    p1_heldout_cases = p1.make_heldout_cases(random.Random(p1.SEED + 999))
    p1_train_rows = [p1.encode_row(c, tokenizer) for c in p1_train_cases]
    rng1.shuffle(p1_train_rows)
    assert all("<think" not in s["text"] for r in p1_train_rows for s in r["segments"])

    p1_train_path = p1_out / "train-sft.jsonl"
    p1_heldout_path = p1_out / "heldout-cases.jsonl"
    write_jsonl(p1_train_path, p1_train_rows)
    write_jsonl(p1_heldout_path, p1_heldout_cases)
    p1_manifest = {
        "version": "qwen3-4b-p1-atomic-v2",
        "atomic_tokens": ATOMIC_TOKENS_V2,
        "train": len(p1_train_rows),
        "max_train_tokens": max(len(r["input_ids"]) for r in p1_train_rows),
        "heldout": len(p1_heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in p1_train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in p1_heldout_cases)),
        "sha256": {
            "train-sft.jsonl": sha256_file(p1_train_path),
            "heldout-cases.jsonl": sha256_file(p1_heldout_path),
        },
    }
    (p1_out / "dataset-manifest.json").write_text(json.dumps(p1_manifest, indent=2) + "\n", encoding="utf-8")

    # 2. Build P2-v2
    p2_out = OUT_ROOT / "p2-cot-v2-data"
    p2_out.mkdir(parents=True, exist_ok=True)
    rng2 = random.Random(p2.SEED)
    p2_train_cases = p2.make_train_cases(rng2)
    p2_heldout_cases = p2.make_heldout_cases(random.Random(p2.SEED + 777))
    p2_train_rows = [p2.encode_train_row(c, tokenizer) for c in p2_train_cases]
    rng2.shuffle(p2_train_rows)
    assert all("<think" not in s["text"] for r in p2_train_rows for s in r["segments"])

    p2_train_path = p2_out / "train-sft.jsonl"
    p2_heldout_path = p2_out / "heldout-cases.jsonl"
    write_jsonl(p2_train_path, p2_train_rows)
    write_jsonl(p2_heldout_path, p2_heldout_cases)
    p2_manifest = {
        "version": "qwen3-4b-p2-cot-v2",
        "clock_token": ATOMIC_TOKENS_V2["clock"],
        "train": len(p2_train_rows),
        "max_train_tokens": max(len(r["input_ids"]) for r in p2_train_rows),
        "heldout": len(p2_heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in p2_train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in p2_heldout_cases)),
        "sha256": {
            "train-sft.jsonl": sha256_file(p2_train_path),
            "heldout-cases.jsonl": sha256_file(p2_heldout_path),
        },
    }
    (p2_out / "dataset-manifest.json").write_text(json.dumps(p2_manifest, indent=2) + "\n", encoding="utf-8")

    # Validate both with train_qwen3_4b_qlora.load_rows()
    r1, h1 = load_rows(p1_train_path)
    r2, h2 = load_rows(p2_train_path)
    print(json.dumps({
        "atomic_tokens_v2": str(tokens_path),
        "p1": {"rows": len(r1), "max_len": p1_manifest["max_train_tokens"], "sha256": h1},
        "p2": {"rows": len(r2), "max_len": p2_manifest["max_train_tokens"], "sha256": h2},
    }, indent=2))


if __name__ == "__main__":
    main()
