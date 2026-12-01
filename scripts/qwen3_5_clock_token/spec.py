"""Constants and pure helpers for the Qwen3.5-4B dedicated clock-token migration.

P2-CoT-v2 was frozen against Qwen3-4B, which encoded the host clock marker as the
pretrained FIM token ``<|fim_suffix|>`` (id 151661).  Qwen3.5-4B allocates that
literal to a *native* FIM token (248062), so the marker cannot be reused: the
plan reserves the first free vocabulary row, 248077, and spells it
``<|rtp_clock|>``.

Two things therefore change, and nothing else:

  * the marker literal/ID is replaced, and
  * ``input_ids``/``labels`` are rebuilt with the Qwen3.5-4B tokenizer, because
    Qwen3-4B token IDs are meaningless on the Qwen3.5 vocabulary.

Every row keeps its id, kind, segment order, per-segment text (modulo the marker
literal), and sampled/injected supervision split.  This module stays
dependency-free so CPU tests can import it without transformers or torch.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3.5-4b")
DEFAULT_OUT = REPO_ROOT / "artifacts" / "research" / "qwen3.5-4b" / "p2-cot-v2-clock-token"
SOURCE_DATASET = REPO_ROOT / "artifacts" / "research" / "qwen3-4b" / "p2-cot-v2-data"
DEFAULT_PILOT = REPO_ROOT / "artifacts" / "research" / "qwen3.5-4b" / "p2-cot-v2-pilot"

# Text-only class registered by transformers 5.14 for both `qwen3_5` and
# `qwen3_5_text` configs.  The released checkpoint is a multimodal
# Qwen3_5ForConditionalGeneration, so the pilot stages its `text_config` as a
# standalone Qwen3_5ForCausalLM directory before training or GGUF conversion.
TEXT_ARCH = "Qwen3_5ForCausalLM"
TEXT_MODEL_TYPE = "qwen3_5_text"

# Qwen3.5-4B text layer inventory: 32 layers, 8 full-attention layers, 24
# GatedDeltaNet (linear-attention) layers.  The LoRA target list below covers
# both projections sets plus the shared MLP.
NUM_HIDDEN_LAYERS = 32
FULL_ATTENTION_LAYERS = 8
MAX_PILOT_TOKENS = 512
LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
)

# Qwen3.5-4B text config: hidden_size=2560, vocab_size=248320,
# tie_word_embeddings=true.  tokenizer.json allocates ids 0..248076, so 248077 is
# the first free row and add_tokens() assigns it exactly.  Because
# 248078 <= vocab_size, the embedding matrix does not have to be resized.
HIDDEN_SIZE = 2560
VOCAB_ROWS = 248320
TOKENIZER_ROWS = 248077
CLOCK_ID = 248077
CLOCK_SPELLING = "<|rtp_clock|>"

# Marker identity in the frozen Qwen3-4B P2-CoT-v2 dataset.
LEGACY_CLOCK_ID = 151661
LEGACY_CLOCK_TEXT = "<|fim_suffix|>"

# IDs that must never appear as a pilot trigger.  151661 is the frozen Qwen3
# FIM clock marker; 248062 is Qwen3.5's native <|fim_suffix|>.
FORBIDDEN_TRIGGER_IDS = (LEGACY_CLOCK_ID, 248062)

# Other Qwen3 control literals that must not survive into a Qwen3.5 sample.
FOREIGN_LEGACY_TEXTS: tuple[str, ...] = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|file_sep|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
)

# Native Qwen3.5 tokens that must keep their pretrained IDs after the install.
NATIVE_TOKENS: tuple[tuple[str, int], ...] = (
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", 248046),
    ("<|fim_prefix|>", 248060),
    ("<|fim_middle|>", 248061),
    ("<|fim_suffix|>", 248062),
    ("<|audio_pad|>", 248076),
)

# Image/video placeholders live in config.json, not the tokenizer.
NATIVE_CONFIG_TOKEN_IDS: tuple[tuple[str, int], ...] = (
    ("eos_token_id", 248044),
    ("vision_start_token_id", 248053),
    ("vision_end_token_id", 248054),
    ("image_token_id", 248056),
    ("video_token_id", 248057),
)

DATASET_FILES = ("train-sft.jsonl", "heldout-cases.jsonl")


@dataclass(frozen=True)
class Segment:
    source: str
    text: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def clock_manifest(base_model: Path = DEFAULT_MODEL) -> dict:
    return {
        "version": "qwen3.5-4b-p2-cot-v2-clock-token-v1",
        "base_model": base_model.resolve().as_posix(),
        "tie_word_embeddings": True,
        "hidden_size": HIDDEN_SIZE,
        "vocab_rows": VOCAB_ROWS,
        "tokenizer_rows": TOKENIZER_ROWS,
        "clock_token": {
            "id": CLOCK_ID,
            "spelling": CLOCK_SPELLING,
            "legacy_id": LEGACY_CLOCK_ID,
            "legacy_text": LEGACY_CLOCK_TEXT,
        },
    }


def rewrite_marker_text(text: str) -> tuple[str, int]:
    """Replace the legacy clock literal and nothing else.

    Fails closed if any other Qwen3 control literal is present, so the caller can
    never silently inherit a foreign special token.
    """
    for foreign in FOREIGN_LEGACY_TEXTS:
        if foreign in text:
            raise AssertionError(f"unexpected foreign control literal {foreign!r}")
    count = text.count(LEGACY_CLOCK_TEXT)
    rewritten = text.replace(LEGACY_CLOCK_TEXT, CLOCK_SPELLING)
    delta = count * (len(CLOCK_SPELLING) - len(LEGACY_CLOCK_TEXT))
    if len(rewritten) != len(text) + delta:
        raise AssertionError("marker rewrite changed text length unexpectedly")
    if LEGACY_CLOCK_TEXT in rewritten:
        raise AssertionError("legacy clock literal survived rewrite")
    return rewritten, count
