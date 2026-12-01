"""Install the four clean markers into a *copy* of the Qwen3-VL tokenizer.

The checkpoint directory is never touched.  The snapshot is the only input shared
by data rendering, slot training, and GGUF export, so it is written, reloaded, and
re-verified before any hash is reported.

Only transformers is imported, and only inside the functions, so the CPU audit can
import this module without the training stack.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import spec


def load_tokenizer(model_dir: Path, expected: int | None = spec.TOKENIZER_ROWS):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if expected is not None and len(tokenizer) != expected:
        raise AssertionError(
            f"{model_dir}: expected {expected} tokenizer rows, got {len(tokenizer)}"
        )
    return tokenizer


def baseline_ids(tokenizer) -> dict:
    """Snapshot every token spelling and special-token id *before* the install."""
    ids = list(range(len(tokenizer)))
    table = [tokenizer.convert_ids_to_tokens(i) for i in ids]
    return {
        "length": len(tokenizer),
        "table_sha256": spec.sha256_json(table),
        "special_ids": {
            text: tokenizer.convert_tokens_to_ids(text)
            for text, _ in spec.VISION_TOKENS
        },
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "add_bos_token": bool(getattr(tokenizer, "add_bos_token", False)),
    }


def assert_free_slots(tokenizer) -> None:
    for marker in spec.MARKERS:
        if marker.id < len(tokenizer):
            raise AssertionError(f"slot {marker.id} is already allocated")
        if tokenizer.convert_tokens_to_ids(marker.spelling) != tokenizer.unk_token_id:
            raise AssertionError(f"spelling {marker.spelling!r} already exists")
    for legacy in spec.ID_MAP:
        if legacy in spec.MARKER_IDS:
            raise AssertionError("legacy and clean marker ranges overlap")


def install_markers(tokenizer) -> list[dict]:
    from transformers import AddedToken

    assert_free_slots(tokenizer)
    added = tokenizer.add_tokens(
        [AddedToken(m.spelling, special=True, normalized=False, lstrip=False, rstrip=False)
         for m in spec.MARKERS],
        special_tokens=True,
    )
    if added != len(spec.MARKERS):
        raise AssertionError(f"expected {len(spec.MARKERS)} added tokens, got {added}")
    return verify_marker_table(tokenizer)


def verify_marker_table(tokenizer) -> list[dict]:
    records = []
    for marker in spec.MARKERS:
        encoded = tokenizer.encode(marker.spelling, add_special_tokens=False)
        decoded = tokenizer.decode([marker.id], skip_special_tokens=False)
        if encoded != [marker.id]:
            raise AssertionError(f"{marker.name}: {marker.spelling!r} encodes to {encoded}")
        if decoded != marker.spelling:
            raise AssertionError(f"{marker.name}: id {marker.id} decodes to {decoded!r}")
        if tokenizer.convert_ids_to_tokens(marker.id) != marker.spelling:
            raise AssertionError(f"{marker.name}: id {marker.id} has the wrong table entry")
        records.append({"name": marker.name, "id": marker.id, "spelling": marker.spelling})
    if len(tokenizer) != spec.TOKENIZER_ROWS + len(spec.MARKERS):
        raise AssertionError(f"unexpected tokenizer length {len(tokenizer)} after install")
    return records


def assert_prefix_unchanged(tokenizer, baseline: dict) -> dict:
    """Every pre-existing row must keep its exact id and spelling."""
    table = [tokenizer.convert_ids_to_tokens(i) for i in range(baseline["length"])]
    digest = spec.sha256_json(table)
    if digest != baseline["table_sha256"]:
        raise AssertionError("adding markers changed an existing token table entry")
    special = {
        text: tokenizer.convert_tokens_to_ids(text)
        for text, _ in spec.VISION_TOKENS
    }
    if special != baseline["special_ids"]:
        raise AssertionError(f"adding markers shifted a special token id: {special}")
    return {"prefix_table_sha256": digest, "special_ids_unchanged": True}


def save_snapshot(tokenizer, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    reloaded = load_tokenizer(out_dir, expected=None)
    verify_marker_table(reloaded)
    payload = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = {entry["content"]: int(entry["id"])
             for entry in payload.get("added_tokens", [])}
    for marker in spec.MARKERS:
        if added.get(marker.spelling) != marker.id:
            raise AssertionError(
                f"{out_dir}: tokenizer.json lacks {marker.spelling!r} at {marker.id}"
            )
    if len(reloaded) != spec.TOKENIZER_ROWS + len(spec.MARKERS):
        raise AssertionError("reloaded tokenizer changed length")
    return {
        "dir": Path(out_dir).resolve().as_posix(),
        "length": len(reloaded),
        "files": {
            path.name: spec.sha256_file(path)
            for path in sorted(out_dir.iterdir()) if path.is_file()
        },
    }


def load_clean_tokenizer(out_dir: Path):
    tokenizer = load_tokenizer(out_dir, expected=None)
    verify_marker_table(tokenizer)
    return tokenizer
