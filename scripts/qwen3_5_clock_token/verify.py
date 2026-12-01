"""Read-only verification of the migrated Qwen3.5-4B P2-CoT-v2 clock-token set.

Runs on CPU with the saved tokenizer snapshot.  It writes nothing: it re-derives
every row from the frozen Qwen3-4B source, compares it to the stored Qwen3.5
artifact, and re-checks the supervision masks and marker accounting directly on
the stored rows, so the audit does not merely trust the migration script.

    python scripts/qwen3_5_clock_token/verify.py
"""
from __future__ import annotations

import argparse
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

from . import migrate, spec  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(out: Path, source: Path) -> dict:
    from transformers import AutoTokenizer

    checks: dict[str, bool] = {}
    clock_record = load_json(out / "clock-token.json")
    manifest = load_json(out / "dataset-manifest.json")
    report = load_json(out / "migration-report.json")

    expected_clock = spec.clock_manifest(Path(clock_record["base_model"]))
    for key in ("first_free_id" if "first_free_id" in expected_clock else "tokenizer_rows",
                "vocab_rows", "hidden_size", "clock_token"):
        if clock_record.get(key) != expected_clock.get(key):
            raise AssertionError(f"clock-token.json mismatch on {key}")
    checks["clock_record_matches_spec"] = True

    tokenizer_dir = Path(clock_record["tokenizer"]["dir"])
    for filename, digest in clock_record["tokenizer"]["files"].items():
        if spec.sha256_file(tokenizer_dir / filename) != digest:
            raise AssertionError(f"tokenizer snapshot file {filename} changed")
    checks["tokenizer_snapshot_intact"] = True

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    if len(tokenizer) != spec.TOKENIZER_ROWS + 1:
        raise AssertionError("saved tokenizer length is wrong")
    if tokenizer.encode(spec.CLOCK_SPELLING, add_special_tokens=False) != [spec.CLOCK_ID]:
        raise AssertionError("saved tokenizer cannot encode the clock token as one id")
    if tokenizer.decode([spec.CLOCK_ID]) != spec.CLOCK_SPELLING:
        raise AssertionError("saved tokenizer cannot decode the clock token")
    for token, expected in spec.NATIVE_TOKENS:
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise AssertionError(f"saved tokenizer moved native token {token}")
    for _name, value in spec.NATIVE_CONFIG_TOKEN_IDS:
        if value == spec.CLOCK_ID:
            raise AssertionError("clock row collides with a configured special token")
    checks["tokenizer_roundtrip_and_native_ids"] = True

    for filename, digest in manifest["sha256"].items():
        if spec.sha256_file(out / filename) != digest:
            raise AssertionError(f"{filename} hash mismatch")
    checks["dataset_hashes_match_manifest"] = True

    if manifest.get("clock_token") != {"id": spec.CLOCK_ID, "text": spec.CLOCK_SPELLING}:
        raise AssertionError("manifest clock_token block is wrong")
    if manifest.get("source_version") != "qwen3-4b-p2-cot-v2":
        raise AssertionError("manifest source_version is wrong")
    checks["manifest_marker_block"] = True

    source_manifest = load_json(source / "dataset-manifest.json")
    if spec.sha256_file(source / "train-sft.jsonl") != source_manifest["sha256"]["train-sft.jsonl"]:
        raise AssertionError("frozen Qwen3-4B source changed")
    if spec.sha256_file(out / "heldout-cases.jsonl") != spec.sha256_file(source / "heldout-cases.jsonl"):
        raise AssertionError("held-out cases are not byte-identical to the source")
    checks["source_frozen_and_heldout_byte_identical"] = True

    old_rows = migrate.read_jsonl(source / "train-sft.jsonl")
    stored_rows = migrate.read_jsonl(out / "train-sft.jsonl")
    if len(old_rows) != len(stored_rows) or len(stored_rows) != 1024:
        raise AssertionError("unexpected row count")
    if [r["id"] for r in old_rows] != [r["id"] for r in stored_rows]:
        raise AssertionError("row order or identity changed")
    checks["row_identity_and_order"] = True

    rebuilt, per_row = [], []
    for row in old_rows:
        new_row, stats = migrate.build_row(row, tokenizer)
        rebuilt.append(new_row)
        per_row.append(stats)
    if rebuilt != stored_rows:
        raise AssertionError("re-derived rows differ from the stored artifact")
    checks["rows_reproduce_from_source"] = True

    # Independent mask audit on the stored rows, not the rebuilt ones.
    clock_prompt = clock_sampled = 0
    supervised_clock_rows = 0
    for old, row in zip(old_rows, stored_rows):
        ids, labels, segments = row["input_ids"], row["labels"], row["segments"]
        if len(ids) != len(labels):
            raise AssertionError(f"{row['id']}: length mismatch")
        if any(token in (spec.LEGACY_CLOCK_ID, 248062) for token in ids):
            raise AssertionError(f"{row['id']}: forbidden clock/FIM id present")
        if spec.LEGACY_CLOCK_TEXT in "".join(s["text"] for s in segments):
            raise AssertionError(f"{row['id']}: legacy clock literal present")
        if row["kind"] != old["kind"]:
            raise AssertionError(f"{row['id']}: kind changed")
        for old_seg, seg in zip(old["segments"], segments):
            start, end = seg["start"], seg["end"]
            span = ids[start:end]
            want = span if seg["source"] == "sampled" else [-100] * (end - start)
            if labels[start:end] != want:
                raise AssertionError(f"{row['id']}: mask/source mismatch on {seg['source']}")
            if seg["source"] != old_seg["source"]:
                raise AssertionError(f"{row['id']}: segment source changed")
            if seg["text"].replace(spec.CLOCK_SPELLING, spec.LEGACY_CLOCK_TEXT) \
                    != old_seg.get("text", ""):
                raise AssertionError(f"{row['id']}: segment text changed")
            if tokenizer.encode(seg["text"], add_special_tokens=False) != span:
                raise AssertionError(f"{row['id']}: span does not re-encode")
            if spec.CLOCK_ID in span:
                if seg["source"] == "prompt":
                    clock_prompt += span.count(spec.CLOCK_ID)
                elif seg["source"] == "sampled":
                    clock_sampled += span.count(spec.CLOCK_ID)
                else:
                    raise AssertionError(f"{row['id']}: clock id inside an injected span")
        if spec.CLOCK_ID in labels:
            supervised_clock_rows += 1
    if clock_prompt != 1024 or clock_sampled != 640 or supervised_clock_rows != 640:
        raise AssertionError(
            f"clock accounting: prompt={clock_prompt}, sampled={clock_sampled}, "
            f"supervised_rows={supervised_clock_rows}")
    checks["masks_preserved_prompt_injected_masked"] = True
    checks["clock_accounting_1024_prompt_640_sampled"] = True

    diff = migrate.audit_migration(old_rows, stored_rows, tokenizer, per_row)
    if manifest["clock_token_migration"]["diff"] != diff:
        raise AssertionError("stored manifest diff disagrees with a fresh audit")
    if report["dataset"]["diff"] != diff:
        raise AssertionError("stored report diff disagrees with a fresh audit")
    if manifest.get("max_train_tokens") != diff["max_new_tokens"]:
        raise AssertionError("manifest max_train_tokens does not match the retokenized data")
    checks["recorded_diff_recomputes"] = True

    return {
        "ok": all(checks.values()),
        "read_only": True,
        "out": out.resolve().as_posix(),
        "source": source.resolve().as_posix(),
        "checks": checks,
        "dataset": diff,
        "destination_hashes": manifest["sha256"],
        "tokenizer": {"dir": clock_record["tokenizer"]["dir"],
                      "length": clock_record["tokenizer"]["length"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_OUT)
    parser.add_argument("--source", type=Path, default=spec.SOURCE_DATASET)
    args = parser.parse_args()
    result = verify(args.out, args.source)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
