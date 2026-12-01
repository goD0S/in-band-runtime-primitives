"""Constants for the Qwen3-VL-4B-Instruct dedicated clock-slot (clean-marker) arm.

Qwen3-VL-4B-Instruct shares the Qwen3-4B-Instruct-2507 text tokenizer byte-for-byte
on ``vocab.json``/``merges.txt`` and allocates the same 151669 rows, so the clean
markers already used by the text-only clean-marker study keep their exact IDs and
spellings here: 151669..151672.  What changes is the *model*: Qwen3-VL wraps the
text stack in ``Qwen3VLForConditionalGeneration``, the LM lives under
``model.language_model``, the vision tower under ``model.visual``, and
``tie_word_embeddings=true`` with no ``lm_head`` tensor means one shared row serves
both token embedding and output logits.

This module is deliberately dependency-free so the CPU checks can import it
without torch/transformers.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Local checkpoints (already on disk; nothing is downloaded by this package).
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-vl-4b-instruct")
DEFAULT_GGUF_DIR = Path("F:/AI/metatuned/qwen3-vl-4b-gguf")
DEFAULT_BACKEND = Path("F:/llamacpp")
DEFAULT_LLAMA_SRC = REPO_ROOT / "vendor" / "llama.cpp-b9460"

# Frozen text-only study that shares the tokenizer; read-only inputs.
CLEAN_MARKER_ROOT = REPO_ROOT / "artifacts" / "research" / "qwen3-4b-clean-marker"
LEGACY_QWEN3_ROOT = REPO_ROOT / "artifacts" / "research" / "qwen3-4b"
CLEAN_TOKENIZER = CLEAN_MARKER_ROOT / "tokenizer"

# Phase C1-v2 visual arm (Qwen3-VL-4B), frozen artifacts used for reuse checks.
C1V2_ROOT = REPO_ROOT / "artifacts" / "research" / "qwen3-vl-4b"
C1V2_DATA = C1V2_ROOT / "c1-v2-vl-data"
C1V2_ADAPTER = C1V2_ROOT / "c1-v2-atomic-qlora" / "adapter"

# Where this arm's own outputs would go (never the frozen trees above).
DEFAULT_OUT = REPO_ROOT / "artifacts" / "research" / "qwen3-vl-4b" / "clean-marker"

# Text config (config.json -> text_config).
VOCAB_ROWS = 151936
HIDDEN_SIZE = 2560
NUM_HIDDEN_LAYERS = 36
TIE_WORD_EMBEDDINGS = True

# tokenizer.json allocates 0..151668, so add_tokens() assigns 151669 exactly.
TOKENIZER_ROWS = 151669
FIRST_FREE_ID = 151669

ARCH = "Qwen3VLForConditionalGeneration"
GGUF_ARCH = "qwen3vl"
EMBED_WEIGHT = "model.language_model.embed_tokens.weight"
VISION_PREFIX = "model.visual."
# No `lm_head.weight` in either safetensors shard: the tied embedding row is the
# output projection, so one trained vector controls both directions.
HAS_LM_HEAD_TENSOR = False

VISION_TOKENS: tuple[tuple[str, int], ...] = (
    ("<|object_ref_start|>", 151646),
    ("<|object_ref_end|>", 151647),
    ("<|box_start|>", 151648),
    ("<|box_end|>", 151649),
    ("<|quad_start|>", 151650),
    ("<|quad_end|>", 151651),
    ("<|vision_start|>", 151652),
    ("<|vision_end|>", 151653),
    ("<|vision_pad|>", 151654),
    ("<|image_pad|>", 151655),
    ("<|video_pad|>", 151656),
)
CONFIG_TOKEN_IDS: tuple[tuple[str, int], ...] = (
    ("vision_start_token_id", 151652),
    ("vision_end_token_id", 151653),
    ("image_token_id", 151655),
    ("video_token_id", 151656),
    ("eos_token_id", 151645),
)

# Qwen3-4B control-token literals that the clean markers replace.  Both a vision
# placeholder and a FIM token map onto the same clean row, exactly as in the
# text-only study, so the frozen datasets can be reused unchanged.
FOREIGN_LEGACY_TEXTS: tuple[str, ...] = (
    "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|file_sep|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
)


@dataclass(frozen=True)
class Marker:
    name: str
    id: int
    spelling: str
    legacy_texts: tuple[str, ...]
    legacy_ids: tuple[int, ...]


def _marker(name: str, index: int, legacy_texts: tuple[str, ...],
            legacy_ids: tuple[int, ...]) -> Marker:
    marker_id = FIRST_FREE_ID + index
    return Marker(name, marker_id, f"<|rt_{name}_{marker_id}|>", legacy_texts, legacy_ids)


MARKERS: tuple[Marker, ...] = (
    _marker("clock", 0, ("<|box_start|>", "<|fim_suffix|>"), (151648, 151661)),
    _marker("rand3", 1, ("<|box_end|>", "<|file_sep|>"), (151649, 151664)),
    _marker("rand4", 2, ("<|quad_start|>", "<|fim_middle|>"), (151650, 151660)),
    _marker("rand5", 3, ("<|quad_end|>", "<|fim_prefix|>"), (151651, 151659)),
)
MARKER_BY_NAME = {marker.name: marker for marker in MARKERS}
MARKER_BY_ID = {marker.id: marker for marker in MARKERS}
MARKER_IDS: tuple[int, ...] = tuple(marker.id for marker in MARKERS)
SPELLINGS: tuple[str, ...] = tuple(marker.spelling for marker in MARKERS)

ID_MAP: dict[int, int] = {old: marker.id for marker in MARKERS for old in marker.legacy_ids}
TEXT_MAP: dict[str, str] = {text: marker.spelling for marker in MARKERS for text in marker.legacy_texts}

# Text-only datasets whose stored token IDs this arm intends to reuse verbatim.
# Each entry is (label, directory, files).  Presence is optional; missing inputs
# are reported as skipped rather than failing the run.
PORTABLE_DATASETS: tuple[tuple[str, Path], ...] = (
    ("p1-original", LEGACY_QWEN3_ROOT / "p1-atomic-v2-data"),
    ("p1-clean", CLEAN_MARKER_ROOT / "p1-atomic-clean-marker"),
    ("p2-original", LEGACY_QWEN3_ROOT / "p2-cot-v2-data"),
    ("p2-clean", CLEAN_MARKER_ROOT / "p2-cot-clean-marker"),
    ("p3v2-original", LEGACY_QWEN3_ROOT / "p3-v2-data"),
    ("p3v2-clean", CLEAN_MARKER_ROOT / "p3-v2-clean-marker"),
)

# Clean datasets are already re-rendered for these IDs, so they need the clean
# tokenizer snapshot (151673 rows); the *-original entries need the pristine one.
CLEAN_LABELS = frozenset({"p1-clean", "p2-clean", "p3v2-clean"})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 26), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def marker_manifest(base_model: Path = DEFAULT_MODEL) -> dict:
    return {
        "version": "qwen3-vl-4b-clean-marker-v1",
        "base_model": Path(base_model).resolve().as_posix(),
        "arch": ARCH,
        "tie_word_embeddings": TIE_WORD_EMBEDDINGS,
        "hidden_size": HIDDEN_SIZE,
        "vocab_rows": VOCAB_ROWS,
        "tokenizer_rows": TOKENIZER_ROWS,
        "first_free_id": FIRST_FREE_ID,
        "slot_ids": list(MARKER_IDS),
        "markers": {
            marker.name: {
                "id": marker.id,
                "spelling": marker.spelling,
                "legacy_texts": list(marker.legacy_texts),
                "legacy_ids": list(marker.legacy_ids),
            }
            for marker in MARKERS
        },
    }


def rewrite_marker_text(text: str) -> tuple[str, int]:
    """Replace every legacy marker literal with its clean spelling.

    Fails closed when a legacy literal survives at a non-token boundary check,
    mirroring the text-only study's rewrite, but returns the replacement count so
    callers can assert it against the stored token spans.
    """
    out = text
    count = 0
    for legacy in sorted(TEXT_MAP, key=len, reverse=True):
        hits = out.count(legacy)
        if hits:
            out = out.replace(legacy, TEXT_MAP[legacy])
            count += hits
    if any(legacy in out for legacy in TEXT_MAP):
        raise AssertionError("legacy marker literal survived rewrite")
    return out, count


def row_block_report(slot_ids: tuple[int, ...] | list[int]) -> dict:
    """Describe which vocabulary rows the sparse-unfreezing guard must hash."""
    ordered = sorted(int(x) for x in slot_ids)
    first, last = ordered[0], ordered[-1]
    return {
        "slot_ids": ordered,
        "guard_before": [0, first],
        "guard_after": [last + 1, VOCAB_ROWS],
        "guarded_rows": first + (VOCAB_ROWS - (last + 1)),
        "slot_rows": len(ordered),
        "contiguous": ordered == list(range(first, first + len(ordered))),
    }
