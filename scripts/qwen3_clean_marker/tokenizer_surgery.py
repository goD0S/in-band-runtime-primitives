"""Add the four clean markers to a *copy* of the Qwen3 tokenizer.

The base model directory is never modified.  The snapshot is written under the
new clean-marker namespace and used by data rendering, training, and GGUF export.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import spec


def _added_token_class():
    from transformers import AddedToken
    return AddedToken


def assert_free_slots(tokenizer) -> None:
    if len(tokenizer) != spec.FIRST_FREE_ID:
        raise AssertionError(
            f"expected tokenizer length {spec.FIRST_FREE_ID}, got {len(tokenizer)}"
        )
    for marker in spec.MARKERS:
        if tokenizer.convert_ids_to_tokens(marker.id) is not None:
            raise AssertionError(f"token id {marker.id} is already allocated")
        if tokenizer.convert_tokens_to_ids(marker.spelling) != tokenizer.unk_token_id:
            raise AssertionError(f"spelling {marker.spelling!r} already exists")
    for legacy in spec.ID_MAP:
        if legacy in spec.MARKER_IDS:
            raise AssertionError("legacy/clean marker ranges overlap")


def install_markers(tokenizer) -> list[dict]:
    """Add markers in registry order so IDs are exactly 151669..151672."""
    assert_free_slots(tokenizer)
    AddedToken = _added_token_class()
    tokens = [AddedToken(m.spelling, special=True, normalized=False) for m in spec.MARKERS]
    try:
        added = tokenizer.add_tokens(tokens, special_tokens=True)
    except TypeError:  # transformers < 5
        added = tokenizer.add_tokens(tokens, special=True)
    if added != len(spec.MARKERS):
        raise AssertionError(f"expected {len(spec.MARKERS)} added tokens, got {added}")
    records = verify_marker_table(tokenizer)
    return records


def verify_marker_table(tokenizer) -> list[dict]:
    records = []
    for marker in spec.MARKERS:
        encoded = tokenizer.encode(marker.spelling, add_special_tokens=False)
        decoded = tokenizer.decode([marker.id])
        if encoded != [marker.id]:
            raise AssertionError(f"{marker.name}: {marker.spelling!r} encodes to {encoded}")
        if decoded != marker.spelling:
            raise AssertionError(f"{marker.name}: id {marker.id} decodes to {decoded!r}")
        records.append({"name": marker.name, "id": marker.id, "spelling": marker.spelling,
                        "encoded": encoded, "decoded": decoded})
    if len(tokenizer) != spec.FIRST_FREE_ID + len(spec.MARKERS):
        raise AssertionError(f"unexpected tokenizer length after install: {len(tokenizer)}")
    return records


def save_snapshot(tokenizer, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    # save_pretrained must preserve the explicit IDs; re-load and prove it.
    from transformers import AutoTokenizer
    reloaded = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
    verify_marker_table(reloaded)
    return {
        "dir": out_dir.resolve().as_posix(),
        "length": len(reloaded),
        "files": {
            path.name: spec.sha256_file(path)
            for path in sorted(out_dir.iterdir()) if path.is_file()
        },
    }


def load_clean_tokenizer(out_dir: Path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
    verify_marker_table(tokenizer)
    return tokenizer


def writer_marker_json(out_dir: Path, base_model: Path, snapshot: dict,
                       records: list[dict]) -> dict:
    payload = spec.marker_manifest(base_model)
    payload["tokenizer"] = snapshot
    payload["roundtrip"] = records
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "markers.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload["markers_sha256"] = spec.sha256_file(path)
    return payload


def load_markers(out_dir: Path) -> dict:
    path = out_dir / "markers.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = spec.marker_manifest()
    for key in ("first_free_id", "hidden_size", "vocab_rows", "slot_rows", "markers"):
        if payload.get(key) != expected.get(key):
            raise AssertionError(f"markers.json disagrees with spec on {key}")
    return payload
