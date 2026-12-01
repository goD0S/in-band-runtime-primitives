"""Constants and pure helpers for the Qwen3-4B clean-marker reproduction.

The clean-marker study replaces the four pretrained-Qwen3 control tokens used by
the published P1/P2/P3 arms (vision placeholders 151648-151651 and FIM tokens
151659/151660/151661/151664) with four dedicated, unallocated vocabulary rows
starting at 151669.  Only the marker token ID/spelling is changed; every other
example, control, order, and seed is preserved from the frozen artifacts.

This module is deliberately dependency-free so the CPU-only tests can import it
without torch, transformers, peft, or bitsandbytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507")
DEFAULT_BASE_GGUF = Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf")
DEFAULT_BACKEND = Path("F:/llamacpp")
DEFAULT_OUT = REPO_ROOT / "artifacts" / "research" / "qwen3-4b-clean-marker"
LEGACY_ROOT = REPO_ROOT / "artifacts" / "research" / "qwen3-4b"

# Qwen3-4B-Instruct-2507: config.tie_word_embeddings=true, hidden_size=2560,
# vocab_size=151936.  tokenizer.added_tokens ends at 151668, so 151669 is the
# first free row and add_tokens() assigns it exactly.
VOCAB_ROWS = 151936
HIDDEN_SIZE = 2560
FIRST_FREE_ID = 151669


def load_model_config(model_dir: Path) -> dict:
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Marker:
    name: str
    id: int
    spelling: str
    legacy_texts: tuple[str, ...]
    legacy_ids: tuple[int, ...]


def _marker(name: str, index: int, legacy_texts: tuple[str, ...], legacy_ids: tuple[int, ...]) -> Marker:
    marker_id = FIRST_FREE_ID + index
    return Marker(
        name=name,
        id=marker_id,
        spelling=f"<|rt_{name}_{marker_id}|>",
        legacy_texts=legacy_texts,
        legacy_ids=legacy_ids,
    )


# Order defines the contiguous allocation 151669..151672.
MARKERS: tuple[Marker, ...] = (
    _marker("clock", 0, ("<|box_start|>", "<|fim_suffix|>"), (151648, 151661)),
    _marker("rand3", 1, ("<|box_end|>", "<|file_sep|>"), (151649, 151664)),
    _marker("rand4", 2, ("<|quad_start|>", "<|fim_middle|>"), (151650, 151660)),
    _marker("rand5", 3, ("<|quad_end|>", "<|fim_prefix|>"), (151651, 151659)),
)
MARKER_BY_NAME = {m.name: m for m in MARKERS}
MARKER_BY_ID = {m.id: m for m in MARKERS}

# Optional candidate-row override for the Q1 ablation.  ``RTP_MARKER_SPEC`` holds a
# JSON list of {"name","id","spelling"} entries and lets the *same* trainer, exporter,
# evaluator and runtime flags run on a different set of legal rows (native FIM tokens,
# near-duplicate placeholders) while every other file stays untouched.  Unset by
# default, so every trusted path keeps 151669..151672.
import os as _os

_override = _os.environ.get("RTP_MARKER_SPEC")
if _override:
    _rows = json.loads(_override)
    if len(_rows) != len(MARKERS):
        raise SystemExit("RTP_MARKER_SPEC must define four markers")
    _by_name = {m.name: m for m in MARKERS}
    MARKERS = tuple(
        Marker(name=row["name"], id=int(row["id"]), spelling=row["spelling"],
               legacy_texts=_by_name[row["name"]].legacy_texts,
               legacy_ids=_by_name[row["name"]].legacy_ids)
        for row in _rows
    )
    MARKER_BY_NAME = {m.name: m for m in MARKERS}
    MARKER_BY_ID = {m.id: m for m in MARKERS}

# Full rewrite map used by every clean-marker dataset.  Two legacy IDs map to
# the same clean marker on purpose (vision placeholder and FIM token).
ID_MAP: dict[int, int] = {old: m.id for m in MARKERS for old in m.legacy_ids}
TEXT_MAP: dict[str, str] = {text: m.spelling for m in MARKERS for text in m.legacy_texts}

MARKER_IDS: tuple[int, ...] = tuple(m.id for m in MARKERS)
SPELLINGS: tuple[str, ...] = tuple(m.spelling for m in MARKERS)


@dataclass(frozen=True)
class DatasetSpec:
    phase: str
    name: str
    source: Path
    files: tuple[str, ...]
    kind: str  # "marker" or "copy"


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("p1", "p1-atomic-clean-marker", LEGACY_ROOT / "p1-atomic-v2-data",
                ("train-sft.jsonl", "heldout-cases.jsonl"), "marker"),
    DatasetSpec("p2", "p2-cot-clean-marker", LEGACY_ROOT / "p2-cot-v2-data",
                ("train-sft.jsonl", "heldout-cases.jsonl"), "marker"),
    DatasetSpec("p3a", "p3-adaptive-clean-marker", LEGACY_ROOT / "p3-adaptive-data",
                ("train-sft.jsonl", "heldout-cases.jsonl"), "marker"),
    DatasetSpec("p3v2", "p3-v2-clean-marker", LEGACY_ROOT / "p3-v2-data",
                ("train-sft.jsonl",), "marker"),
)

# P0 is the unchanged dual-checkpoint protocol: it uses sampled Q/W letters and
# host-injected clock units, not an atomic marker.  Re-stage the frozen fixtures
# byte-for-byte so the clean-marker namespace is self-contained.
P0_SOURCE = LEGACY_ROOT / "timing-v2-data"
P0_TRANSFER_SOURCE = LEGACY_ROOT / "timing-v2-transfer-expanded"
P0_FILES = ("train-sft.jsonl", "development.jsonl", "heldout.jsonl", "transfer.jsonl",
            "dataset-manifest.json")
P0_TRANSFER_FILES = ("transfer-expanded.jsonl", "dataset-manifest.json")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    # Stream large artifacts (multi-GB GGUFs) so audits stay RAM-bounded.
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
        "version": "qwen3-4b-clean-marker-v1",
        "base_model": base_model.resolve().as_posix(),
        "tie_word_embeddings": True,
        "hidden_size": HIDDEN_SIZE,
        "vocab_rows": VOCAB_ROWS,
        "first_free_id": FIRST_FREE_ID,
        "slot_rows": list(MARKER_IDS),
        "markers": {
            m.name: {
                "id": m.id,
                "spelling": m.spelling,
                "legacy_texts": list(m.legacy_texts),
                "legacy_ids": list(m.legacy_ids),
            }
            for m in MARKERS
        },
    }


def normalize_marker_text(text: str) -> str:
    """Rewrite every recognized legacy marker literal to its clean spelling."""
    out = text
    for legacy in sorted(TEXT_MAP, key=len, reverse=True):
        out = out.replace(legacy, TEXT_MAP[legacy])
    return out


def decode_marker_table() -> dict[int, str]:
    return {m.id: m.spelling for m in MARKERS}
