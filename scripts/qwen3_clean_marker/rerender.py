"""Re-render frozen Qwen3-4B datasets with the clean marker IDs/spellings only.

Every row keeps the exact original text, order, labels, segment boundaries, and
paired seed.  The only permitted edits are:

  * replacing a legacy marker token ID with the corresponding clean row ID
    (one token for one token, so sequence length never changes), and
  * replacing the matching marker literal inside a segment's audit text.

The validators below fail closed if any non-marker token, label, segment range,
or unmapped text changes.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path

from . import spec


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def remap_row(row: dict, id_map: dict[int, int] | None = None,
              text_map: dict[str, str] | None = None) -> tuple[dict, dict]:
    """Apply the ID/text rewrite and return (new_row, per-row stats)."""
    id_map = spec.ID_MAP if id_map is None else id_map
    text_map = spec.TEXT_MAP if text_map is None else text_map

    old_ids = row["input_ids"]
    old_labels = row["labels"]
    new_ids = [id_map.get(token, token) for token in old_ids]
    new_labels = [-100 if label == -100 else id_map.get(label, label) for label in old_labels]

    if len(new_ids) != len(old_ids):
        raise AssertionError(f"{row['id']}: marker rewrite changed sequence length")
    if len(new_labels) != len(old_labels):
        raise AssertionError(f"{row['id']}: marker rewrite changed label length")

    changed_positions = [i for i, (a, b) in enumerate(zip(old_ids, new_ids)) if a != b]
    for i in changed_positions:
        if old_ids[i] not in id_map:
            raise AssertionError(f"{row['id']}: non-marker id changed at {i}")
    for i, (a, b) in enumerate(zip(old_labels, new_labels)):
        if a != b and a not in id_map:
            raise AssertionError(f"{row['id']}: non-marker label changed at {i}")

    new_row = copy.deepcopy(row)
    new_row["input_ids"] = new_ids
    new_row["labels"] = new_labels
    text_changes = 0
    for segment in new_row["segments"]:
        start, end = segment["start"], segment["end"]
        if not (0 <= start <= end <= len(new_ids)):
            raise AssertionError(f"{row['id']}: invalid segment range {start}:{end}")
        want = new_ids[start:end] if segment["source"] == "sampled" else [-100] * (end - start)
        if new_labels[start:end] != want:
            raise AssertionError(f"{row['id']}: loss mask does not match {segment['source']} segment")
        text = segment.get("text", "")
        if text:
            rendered = _rewrite_text(text, text_map, row["id"])
            if rendered != text:
                text_changes += 1
            if any(legacy in rendered for legacy in text_map):
                raise AssertionError(f"{row['id']}: legacy marker text survived rewrite")
            segment["text"] = rendered
    stats = {
        "changed_tokens": len(changed_positions),
        "changed_legacy_ids": dict(Counter(old_ids[i] for i in changed_positions)),
        "text_segments_changed": text_changes,
    }
    return new_row, stats


def _rewrite_text(text: str, text_map: dict[str, str], row_id: str) -> str:
    out = text
    for legacy in sorted(text_map, key=len, reverse=True):
        out = out.replace(legacy, text_map[legacy])
    # Rewriting must never add or remove ordinary words; only the marker literal
    # is replaced, so an exact length delta check is a useful tripwire.
    delta = sum(text.count(legacy) * (len(text_map[legacy]) - len(legacy)) for legacy in text_map)
    if len(out) != len(text) + delta:
        raise AssertionError(f"{row_id}: unexpected text rewrite length")
    return out


def validate_pair(old: dict, new: dict) -> dict:
    """Prove that old -> new differs only at mapped marker positions."""
    if old["id"] != new["id"]:
        raise AssertionError("row identity changed")
    if len(old["input_ids"]) != len(new["input_ids"]) or len(old["labels"]) != len(new["labels"]):
        raise AssertionError(f"{old['id']}: length changed")
    if len(old["segments"]) != len(new["segments"]):
        raise AssertionError(f"{old['id']}: segment count changed")
    changed = []
    for i, (a, b) in enumerate(zip(old["input_ids"], new["input_ids"])):
        if a != b:
            if a not in spec.ID_MAP or spec.ID_MAP[a] != b:
                raise AssertionError(f"{old['id']}: illegal id change {a}->{b} at {i}")
            changed.append(i)
    for i, (a, b) in enumerate(zip(old["labels"], new["labels"])):
        if a != b and (a not in spec.ID_MAP or spec.ID_MAP[a] != b):
            raise AssertionError(f"{old['id']}: illegal label change {a}->{b} at {i}")
    for old_seg, new_seg in zip(old["segments"], new["segments"]):
        if (old_seg["start"], old_seg["end"], old_seg["source"]) != (
                new_seg["start"], new_seg["end"], new_seg["source"]):
            raise AssertionError(f"{old['id']}: segment geometry/source changed")
    return {"changed_positions": len(changed), "changed_ids": dict(
        Counter(old["input_ids"][i] for i in changed))}


def audit_dataset(old_rows: list[dict], new_rows: list[dict]) -> dict:
    if len(old_rows) != len(new_rows):
        raise AssertionError("dataset row count changed")
    totals = Counter()
    changed_rows = 0
    text_segments_changed = 0
    by_legacy: Counter = Counter()
    for old, new in zip(old_rows, new_rows):
        stats = validate_pair(old, new)
        totals["tokens"] += len(old["input_ids"])
        totals["labels"] += sum(1 for x in old["labels"] if x != -100)
        totals["changed_tokens"] += stats["changed_positions"]
        totals["sampled_marker_tokens"] += sum(
            1 for seg in old["segments"] if seg["source"] == "sampled"
            for token in old["input_ids"][seg["start"]:seg["end"]] if token in spec.ID_MAP)
        if stats["changed_positions"]:
            changed_rows += 1
            by_legacy.update(stats["changed_ids"])
        for old_seg, new_seg in zip(old["segments"], new["segments"]):
            if old_seg.get("text", "") != new_seg.get("text", ""):
                text_segments_changed += 1
    return {
        "rows": len(old_rows),
        "rows_with_marker_rewrite": changed_rows,
        "changed_tokens": totals["changed_tokens"],
        "sampled_marker_tokens": totals["sampled_marker_tokens"],
        "text_segments_rewritten": text_segments_changed,
        "legacy_id_counts": {str(k): v for k, v in sorted(by_legacy.items())},
        "non_marker_tokens_unchanged": True,
        "segment_geometry_unchanged": True,
        "loss_masks_preserved": True,
    }


def rerender_dataset(source: Path, destination: Path, tokenizer=None) -> dict:
    """Write one clean-marker dataset plus its manifest into destination."""
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "dataset-manifest.json").read_text(encoding="utf-8"))
    output_manifest = copy.deepcopy(manifest)

    old_rows = read_jsonl(source / "train-sft.jsonl")
    new_rows, per_row = [], []
    for row in old_rows:
        new_row, stats = remap_row(row)
        if tokenizer is not None:
            verify_rendered_with_tokenizer(new_row, tokenizer)
        new_rows.append(new_row)
        per_row.append(stats)
    write_jsonl(destination / "train-sft.jsonl", new_rows)

    for filename in ("heldout-cases.jsonl",):
        if (source / filename).is_file():
            payload = (source / filename).read_bytes()
            (destination / filename).write_bytes(payload)

    diff = audit_dataset(old_rows, new_rows)
    diff["text_segments_rewritten"] = sum(s["text_segments_changed"] for s in per_row)
    output_manifest["source_version"] = manifest.get("version")
    stem = destination.name.removesuffix("-clean-marker")
    base_version = manifest.get("version") or f"qwen3-4b-{stem}"
    output_manifest["version"] = f"{base_version}-clean-marker"
    if "atomic_tokens" in output_manifest:
        output_manifest["atomic_tokens"] = {
            marker.name: {"id": marker.id, "text": marker.spelling} for marker in spec.MARKERS
        }
    if "clock_token" in output_manifest:
        clock = spec.MARKER_BY_NAME["clock"]
        output_manifest["clock_token"] = {"id": clock.id, "text": clock.spelling}
    output_manifest.update({
        "clean_marker": spec.marker_manifest(),
        "clean_marker_diff": diff,
    })
    output_manifest["sha256"] = {
        filename: spec.sha256_file(destination / filename)
        for filename in ("train-sft.jsonl", "heldout-cases.jsonl")
        if (destination / filename).is_file()
    }
    (destination / "dataset-manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"manifest": output_manifest, "diff": diff}


def verify_rendered_with_tokenizer(row: dict, tokenizer) -> None:
    """Every non-empty segment must re-encode to its exact stored token span."""
    for segment in row["segments"]:
        text = segment.get("text", "")
        if not text:
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        stored = row["input_ids"][segment["start"]:segment["end"]]
        if encoded != stored:
            raise AssertionError(
                f"{row['id']}: {segment['source']} text re-encodes to {len(encoded)} tokens, "
                f"stored span has {len(stored)}"
            )
