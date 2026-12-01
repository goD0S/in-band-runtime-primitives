"""Build the clean-marker tokenizer snapshot and all re-rendered datasets.

CPU-only: this script loads the local tokenizer but never loads model weights,
never touches CUDA, and never modifies the frozen artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Must be set before importing transformers/torch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import rerender, spec, tokenizer_surgery


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_source(spec_item: spec.DatasetSpec) -> dict:
    manifest = json.loads((spec_item.source / "dataset-manifest.json").read_text(encoding="utf-8"))
    report = {}
    for filename in spec_item.files:
        path = spec_item.source / filename
        expected = manifest.get("sha256", {}).get(filename)
        if expected is None:
            raise AssertionError(f"{spec_item.name}: no manifest hash for {filename}")
        actual = spec.sha256_file(path)
        if actual != expected:
            raise AssertionError(f"{spec_item.name}: {filename} differs from frozen manifest")
        report[filename] = actual
    return {"manifest_sha256": spec.sha256_json(manifest), "files": report}


def stage_p0(out_root: Path) -> dict:
    report = {}
    for label, source, files in (
        ("main", spec.P0_SOURCE, spec.P0_FILES),
        ("transfer", spec.P0_TRANSFER_SOURCE, spec.P0_TRANSFER_FILES),
    ):
        manifest = json.loads((source / "dataset-manifest.json").read_text(encoding="utf-8"))
        destination = out_root / "p0-data" / label
        destination.mkdir(parents=True, exist_ok=True)
        files_report = {}
        for filename in files:
            payload = (source / filename).read_bytes()
            if filename != "dataset-manifest.json":
                expected = manifest.get("sha256", {}).get(filename)
                if expected is None:
                    raise AssertionError(f"P0 {label}: no manifest hash for {filename}")
                if spec.sha256_bytes(payload) != expected:
                    raise AssertionError(f"P0 {label}: {filename} differs from frozen manifest")
            (destination / filename).write_bytes(payload)
            files_report[filename] = spec.sha256_file(destination / filename)
        report[label] = {"source": source.resolve().as_posix(),
                         "destination": destination.resolve().as_posix(),
                         "files": files_report}
    write_json(out_root / "p0-data" / "stage-manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_OUT)
    parser.add_argument("--phases", nargs="+", default=["p0", "p1", "p2", "p3a", "p3v2"],
                        choices=("p0", "p1", "p2", "p3a", "p3v2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer_surgery.assert_free_slots(tokenizer)
    records = tokenizer_surgery.install_markers(tokenizer)
    snapshot = tokenizer_surgery.save_snapshot(tokenizer, args.out / "tokenizer")
    markers = tokenizer_surgery.writer_marker_json(args.out, args.model, snapshot, records)

    summary: dict = {
        "version": "qwen3-4b-clean-marker-prep-v1",
        "model": args.model.resolve().as_posix(),
        "out": args.out.resolve().as_posix(),
        "phases": args.phases,
        "markers": markers,
        "datasets": {},
    }

    if "p0" in args.phases:
        summary["p0"] = stage_p0(args.out)

    for spec_item in spec.DATASETS:
        if spec_item.phase not in args.phases:
            continue
        source_report = verify_source(spec_item)
        destination = args.out / spec_item.name
        result = rerender.rerender_dataset(spec_item.source, destination, tokenizer)
        summary["datasets"][spec_item.phase] = {
            "name": spec_item.name,
            "source": spec_item.source.resolve().as_posix(),
            "destination": destination.resolve().as_posix(),
            "source_hashes": source_report,
            "manifest": result["manifest"],
            "diff": result["diff"],
        }

    write_json(args.out / "prep-summary.json", summary)
    print(json.dumps({
        "out": args.out.resolve().as_posix(),
        "markers": {m.name: {"id": m.id, "spelling": m.spelling} for m in spec.MARKERS},
        "datasets": {
            phase: {
                "destination": data["destination"],
                "rows": data["diff"]["rows"],
                "changed_tokens": data["diff"]["changed_tokens"],
                "text_segments_rewritten": data["diff"]["text_segments_rewritten"],
            }
            for phase, data in summary["datasets"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
