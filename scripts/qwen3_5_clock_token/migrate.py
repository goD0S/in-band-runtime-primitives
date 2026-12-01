"""Migrate the frozen P2-CoT-v2 SFT set onto Qwen3.5-4B's clock row 248077.

CPU-only: loads the local Qwen3.5-4B tokenizer snapshot, never model weights,
never CUDA, never the network, and never writes inside the frozen Qwen3-4B
artifact tree.

    python -m qwen3_5_clock_token.migrate            (from scripts/)
    python scripts/qwen3_5_clock_token/migrate.py

The migration is deliberately narrow:

  * every row keeps ``id``, ``kind``, segment order, and segment source,
  * every segment text is preserved except the clock literal,
  * ``input_ids``/``labels`` are rebuilt with the Qwen3.5 tokenizer, and
  * a token is supervised iff its segment source is ``sampled``; ``prompt`` and
    host-``injected`` tokens stay at -100.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_5_clock_token"

from . import spec  # noqa: E402

SEGMENT_SOURCES = ("prompt", "sampled", "injected")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def install_clock_token(tokenizer) -> dict:
    """Add exactly one special token and prove it lands on id 248077."""
    from transformers import AddedToken

    if len(tokenizer) != spec.TOKENIZER_ROWS:
        raise AssertionError(f"expected tokenizer length {spec.TOKENIZER_ROWS}, got {len(tokenizer)}")
    if tokenizer.convert_tokens_to_ids(spec.CLOCK_SPELLING) is not None:
        raise AssertionError(f"{spec.CLOCK_SPELLING!r} already exists in the tokenizer")
    if tokenizer.convert_ids_to_tokens(spec.CLOCK_ID) is not None:
        raise AssertionError(f"token id {spec.CLOCK_ID} is already allocated")

    added = tokenizer.add_tokens(
        [AddedToken(spec.CLOCK_SPELLING, special=True, normalized=False)],
        special_tokens=True,
    )
    if added != 1:
        raise AssertionError(f"expected 1 added token, got {added}")
    if len(tokenizer) != spec.TOKENIZER_ROWS + 1:
        raise AssertionError(f"tokenizer length after install is {len(tokenizer)}")

    encoded = tokenizer.encode(spec.CLOCK_SPELLING, add_special_tokens=False)
    decoded = tokenizer.decode([spec.CLOCK_ID])
    if encoded != [spec.CLOCK_ID]:
        raise AssertionError(f"{spec.CLOCK_SPELLING!r} encodes to {encoded}")
    if decoded != spec.CLOCK_SPELLING:
        raise AssertionError(f"id {spec.CLOCK_ID} decodes to {decoded!r}")
    if tokenizer.convert_tokens_to_ids(spec.CLOCK_SPELLING) != spec.CLOCK_ID:
        raise AssertionError("clock spelling does not round-trip through the vocabulary")

    for token, expected in spec.NATIVE_TOKENS:
        actual = tokenizer.convert_tokens_to_ids(token)
        if actual != expected:
            raise AssertionError(f"native token {token} moved to {actual}, expected {expected}")
        if tokenizer.encode(token, add_special_tokens=False) != [expected]:
            raise AssertionError(f"native token {token} no longer encodes to exactly one id")

    if spec.CLOCK_ID + 1 > spec.VOCAB_ROWS:
        raise AssertionError("clock row exceeds the model embedding matrix")

    return {
        "id": spec.CLOCK_ID,
        "spelling": spec.CLOCK_SPELLING,
        "encoded": encoded,
        "decoded": decoded,
        "tokenizer_length": len(tokenizer),
        "embedding_rows": spec.VOCAB_ROWS,
        "native_tokens": {token: tokenizer.convert_tokens_to_ids(token)
                          for token, _ in spec.NATIVE_TOKENS},
    }


def save_snapshot(tokenizer, out_dir: Path) -> dict:
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    reloaded = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
    if len(reloaded) != spec.TOKENIZER_ROWS + 1:
        raise AssertionError(f"reloaded tokenizer length is {len(reloaded)}")
    if reloaded.encode(spec.CLOCK_SPELLING, add_special_tokens=False) != [spec.CLOCK_ID]:
        raise AssertionError("reloaded tokenizer lost the clock token")
    for token, expected in spec.NATIVE_TOKENS:
        if reloaded.convert_tokens_to_ids(token) != expected:
            raise AssertionError(f"reloaded tokenizer moved native token {token}")
    return {
        "dir": out_dir.resolve().as_posix(),
        "length": len(reloaded),
        "files": {
            path.name: spec.sha256_file(path)
            for path in sorted(out_dir.iterdir()) if path.is_file()
        },
    }


def audit_source_row(row: dict) -> dict:
    """Prove the frozen row is internally consistent before it is migrated."""
    ids, labels, segments = row["input_ids"], row["labels"], row["segments"]
    if len(ids) != len(labels):
        raise AssertionError(f"{row['id']}: input/label length mismatch in source")
    if not segments or segments[0]["start"] != 0 or segments[-1]["end"] != len(ids):
        raise AssertionError(f"{row['id']}: source segments do not cover the sequence")
    for left, right in zip(segments, segments[1:]):
        if left["end"] != right["start"]:
            raise AssertionError(f"{row['id']}: source segment gap/overlap")
    clock_sampled = clock_masked = 0
    for segment in segments:
        if segment["source"] not in SEGMENT_SOURCES:
            raise AssertionError(f"{row['id']}: unknown source {segment['source']!r}")
        start, end = segment["start"], segment["end"]
        span = ids[start:end]
        want = span if segment["source"] == "sampled" else [-100] * (end - start)
        if labels[start:end] != want:
            raise AssertionError(f"{row['id']}: source mask disagrees with {segment['source']} segment")
        if spec.LEGACY_CLOCK_ID in span:
            if segment["source"] == "sampled":
                clock_sampled += span.count(spec.LEGACY_CLOCK_ID)
            elif segment["source"] == "injected":
                clock_masked += span.count(spec.LEGACY_CLOCK_ID)
        if segment["source"] == "injected" and spec.LEGACY_CLOCK_ID in span:
            raise AssertionError(f"{row['id']}: injected span carries the clock token")
    return {"clock_sampled": clock_sampled, "clock_injected": clock_masked}


def build_row(row: dict, tokenizer) -> tuple[dict, dict]:
    """Re-render one row onto the Qwen3.5 vocabulary, preserving every mask."""
    audit_source_row(row)

    new_segments: list[dict] = []
    new_ids: list[int] = []
    new_labels: list[int] = []
    marker_total = 0
    marker_by_source: Counter = Counter()
    text_rewrites = 0

    for segment in row["segments"]:
        source = segment["source"]
        text = segment.get("text", "")
        rewritten, count = spec.rewrite_marker_text(text)
        if count:
            text_rewrites += 1
            marker_total += count
            marker_by_source[source] += count

        encoded = tokenizer.encode(rewritten, add_special_tokens=False)
        start, end = len(new_ids), len(new_ids) + len(encoded)
        new_ids.extend(encoded)
        new_labels.extend(encoded if source == "sampled" else [-100] * len(encoded))
        new_segments.append({"start": start, "end": end, "source": source, "text": rewritten})

    new_row = {
        "id": row["id"],
        "kind": row["kind"],
        "input_ids": new_ids,
        "labels": new_labels,
        "segments": new_segments,
    }
    validate_row(row, new_row, tokenizer)
    stats = {
        "old_tokens": len(row["input_ids"]),
        "new_tokens": len(new_ids),
        "marker_literals": marker_total,
        "marker_by_source": dict(marker_by_source),
        "text_segments_rewritten": text_rewrites,
    }
    return new_row, stats


def validate_row(old: dict, new: dict, tokenizer) -> None:
    """Fail closed unless content, geometry, and supervision are preserved."""
    if old["id"] != new["id"] or old["kind"] != new["kind"]:
        raise AssertionError("row identity changed")
    if len(old["segments"]) != len(new["segments"]):
        raise AssertionError(f"{old['id']}: segment count changed")
    if len(new["input_ids"]) != len(new["labels"]):
        raise AssertionError(f"{old['id']}: input/label length mismatch")
    if not new["segments"] or new["segments"][0]["start"] != 0 \
            or new["segments"][-1]["end"] != len(new["input_ids"]):
        raise AssertionError(f"{old['id']}: output segments do not cover the sequence")
    for left, right in zip(new["segments"], new["segments"][1:]):
        if left["end"] != right["start"]:
            raise AssertionError(f"{old['id']}: output segment gap/overlap")

    for old_seg, new_seg in zip(old["segments"], new["segments"]):
        if old_seg["source"] != new_seg["source"]:
            raise AssertionError(f"{old['id']}: segment source changed")
        # Exact content check: undoing the marker swap must reproduce the source text.
        restored = new_seg["text"].replace(spec.CLOCK_SPELLING, spec.LEGACY_CLOCK_TEXT)
        if restored != old_seg.get("text", ""):
            raise AssertionError(f"{old['id']}: segment text changed beyond the marker literal")
        span = new["input_ids"][new_seg["start"]:new_seg["end"]]
        if tokenizer.encode(new_seg["text"], add_special_tokens=False) != span:
            raise AssertionError(f"{old['id']}: stored span does not re-encode to its text")
        want_labels = span if new_seg["source"] == "sampled" else [-100] * len(span)
        if new["labels"][new_seg["start"]:new_seg["end"]] != want_labels:
            raise AssertionError(f"{old['id']}: loss mask disagrees with {new_seg['source']} segment")

    # Whole-row boundary check: concatenated segments must equal one encode pass.
    joined = "".join(segment["text"] for segment in new["segments"])
    if tokenizer.encode(joined, add_special_tokens=False) != new["input_ids"]:
        raise AssertionError(f"{old['id']}: segment boundaries are not tokenizer-stable")

    # Marker accounting.
    if spec.LEGACY_CLOCK_ID in new["input_ids"] or spec.LEGACY_CLOCK_ID in new["labels"]:
        raise AssertionError(f"{old['id']}: legacy clock id survived")
    native_fim_suffix = 248062
    if native_fim_suffix in new["input_ids"]:
        raise AssertionError(f"{old['id']}: native FIM suffix token leaked into the sample")
    if spec.CLOCK_SPELLING not in joined:
        raise AssertionError(f"{old['id']}: clock literal missing after rewrite")


def migrate(source: Path, out: Path, model: Path) -> dict:
    from transformers import AutoTokenizer

    source_manifest = json.loads((source / "dataset-manifest.json").read_text(encoding="utf-8"))
    source_rows = read_jsonl(source / "train-sft.jsonl")
    expected = source_manifest["sha256"]["train-sft.jsonl"]
    actual = spec.sha256_file(source / "train-sft.jsonl")
    if actual != expected:
        raise AssertionError("source train-sft.jsonl differs from its frozen manifest")

    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    base_length = len(tokenizer)
    clock = install_clock_token(tokenizer)
    snapshot = save_snapshot(tokenizer, out / "tokenizer")

    new_rows, per_row = [], []
    for row in source_rows:
        new_row, stats = build_row(row, tokenizer)
        new_rows.append(new_row)
        per_row.append(stats)
    write_jsonl(out / "train-sft.jsonl", new_rows)

    for filename in ("heldout-cases.jsonl",):
        if (source / filename).is_file():
            (out / filename).write_bytes((source / filename).read_bytes())

    diff = audit_migration(source_rows, new_rows, tokenizer, per_row)

    manifest = dict(source_manifest)
    manifest["source_version"] = source_manifest.get("version")
    manifest["version"] = "qwen3.5-4b-p2-cot-v2-clock-token-v1"
    # The source max was measured with the Qwen3-4B tokenizer; retokenization
    # changes it, so the Qwen3.5 value must replace it rather than be inherited.
    manifest["source_max_train_tokens"] = source_manifest.get("max_train_tokens")
    manifest["max_train_tokens"] = diff["max_new_tokens"]
    manifest["clock_token"] = {"id": spec.CLOCK_ID, "text": spec.CLOCK_SPELLING}
    manifest["clock_token_migration"] = {
        "base_model": model.resolve().as_posix(),
        "source_dataset": source.resolve().as_posix(),
        "source_clock": {"id": spec.LEGACY_CLOCK_ID, "text": spec.LEGACY_CLOCK_TEXT},
        "retokenized": True,
        "tokenizer": {"dir": snapshot["dir"], "length": snapshot["length"]},
        "diff": diff,
    }
    manifest["sha256"] = {
        filename: spec.sha256_file(out / filename)
        for filename in spec.DATASET_FILES if (out / filename).is_file()
    }
    write_json(out / "dataset-manifest.json", manifest)
    write_json(out / "clock-token.json", {
        **spec.clock_manifest(model),
        "tokenizer": snapshot,
        "roundtrip": clock,
    })

    report = {
        "version": "qwen3.5-4b-p2-cot-v2-clock-token-migration-v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_only": True,
        "model": model.resolve().as_posix(),
        "source": source.resolve().as_posix(),
        "out": out.resolve().as_posix(),
        "tokenizer": {
            "base_length": base_length,
            "length": snapshot["length"],
            "added": 1,
            "snapshot_dir": snapshot["dir"],
            "snapshot_files": snapshot["files"],
        },
        "clock_token": clock,
        "config_tokens": dict(spec.NATIVE_CONFIG_TOKEN_IDS),
        "dataset": {
            "rows": len(new_rows),
            "by_kind": dict(sorted(Counter(row["kind"] for row in new_rows).items())),
            "source_hashes": {"train-sft.jsonl": actual},
            "destination_hashes": manifest["sha256"],
            "diff": diff,
            "max_tokens": max(len(row["input_ids"]) for row in new_rows),
            "total_tokens": sum(len(row["input_ids"]) for row in new_rows),
            "supervised_tokens": sum(1 for row in new_rows for x in row["labels"] if x != -100),
        },
        "checks": {
            "source_matches_frozen_manifest": True,
            "clock_token_single_id": True,
            "clock_token_roundtrip": True,
            "native_token_ids_unchanged": True,
            "embedding_rows_sufficient": True,
            "row_identity_and_order_preserved": True,
            "segment_text_preserved_except_marker": True,
            "segment_sources_preserved": True,
            "segment_boundaries_tokenizer_stable": True,
            "sampled_tokens_supervised": True,
            "injected_and_prompt_tokens_masked": True,
            "legacy_clock_id_absent": True,
            "native_fim_suffix_absent_from_samples": True,
        },
        "ok": True,
    }
    write_json(out / "migration-report.json", report)
    return report


def audit_migration(old_rows: list[dict], new_rows: list[dict], tokenizer,
                    per_row: list[dict]) -> dict:
    if len(old_rows) != len(new_rows):
        raise AssertionError("dataset row count changed")
    if [r["id"] for r in old_rows] != [r["id"] for r in new_rows]:
        raise AssertionError("row order or identity changed")

    totals = Counter()
    kinds = Counter()
    markers_by_source = Counter()
    clock_in_prompt = clock_in_sampled = 0
    old_supervised = 0
    for old, new, stats in zip(old_rows, new_rows, per_row):
        validate_row(old, new, tokenizer)
        totals["rows"] += 1
        totals["old_tokens"] += len(old["input_ids"])
        totals["new_tokens"] += len(new["input_ids"])
        totals["marker_literals"] += stats["marker_literals"]
        totals["text_segments_rewritten"] += stats["text_segments_rewritten"]
        kinds[new["kind"]] += 1
        markers_by_source.update(stats["marker_by_source"])
        old_supervised += sum(1 for x in old["labels"] if x != -100)
        for segment in new["segments"]:
            span = new["input_ids"][segment["start"]:segment["end"]]
            if spec.CLOCK_ID in span:
                if segment["source"] == "prompt":
                    clock_in_prompt += span.count(spec.CLOCK_ID)
                elif segment["source"] == "sampled":
                    clock_in_sampled += span.count(spec.CLOCK_ID)
                else:
                    raise AssertionError(f"{new['id']}: clock token inside an injected span")
        if sum(1 for x in new["labels"] if x == spec.CLOCK_ID) \
                != (1 if new["kind"] == "cot_clock" else 0):
            raise AssertionError(f"{new['id']}: unexpected supervised clock tokens")

    if clock_in_prompt != len(new_rows):
        raise AssertionError(f"clock documentation count drifted: {clock_in_prompt}")
    if clock_in_sampled != 640:
        raise AssertionError(
            f"clock accounting drifted: sampled={clock_in_sampled}, prompt={clock_in_prompt}")

    return {
        "rows": totals["rows"],
        "by_kind": dict(sorted(kinds.items())),
        "old_tokens": totals["old_tokens"],
        "new_tokens": totals["new_tokens"],
        "token_delta": totals["new_tokens"] - totals["old_tokens"],
        "marker_literals_rewritten": totals["marker_literals"],
        "marker_literals_by_source": dict(sorted(markers_by_source.items())),
        "text_segments_rewritten": totals["text_segments_rewritten"],
        "clock_in_prompt_tokens": clock_in_prompt,
        "clock_in_sampled_tokens": clock_in_sampled,
        "clock_in_injected_tokens": 0,
        "old_supervised_tokens": old_supervised,
        "new_supervised_tokens": sum(1 for row in new_rows for x in row["labels"] if x != -100),
        "rows_with_sampled_clock": sum(
            1 for row in new_rows if any(x == spec.CLOCK_ID for x in row["labels"])),
        "max_new_tokens": max(len(row["input_ids"]) for row in new_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--source", type=Path, default=spec.SOURCE_DATASET)
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_OUT)
    args = parser.parse_args()

    report = migrate(args.source, args.out, args.model)
    print(json.dumps({
        "ok": report["ok"],
        "out": report["out"],
        "clock_token": {"id": report["clock_token"]["id"],
                        "spelling": report["clock_token"]["spelling"]},
        "dataset": report["dataset"]["diff"],
        "destination_hashes": report["dataset"]["destination_hashes"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
