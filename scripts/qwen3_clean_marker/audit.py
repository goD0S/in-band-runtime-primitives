"""Audit the clean-marker preparation, training, export, and evaluation artifacts.

`offline` runs without model weights or CUDA and is the gate for this prep
dispatch.  `training`, `export`, and `eval` are intended for the future GPU
worker after the corresponding stage has run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import rerender, spec


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_offline(out_root: Path) -> dict:
    markers = load_json(out_root / "markers.json")
    expected = spec.marker_manifest()
    for key in ("first_free_id", "hidden_size", "vocab_rows", "slot_rows", "markers"):
        if markers.get(key) != expected.get(key):
            raise AssertionError(f"markers.json mismatch on {key}")
    snapshot = markers["tokenizer"]
    tokenizer_dir = Path(snapshot["dir"])
    for name, digest in snapshot["files"].items():
        if spec.sha256_file(tokenizer_dir / name) != digest:
            raise AssertionError(f"tokenizer snapshot file {name} changed")

    report = {"markers": True, "tokenizer": True, "datasets": {}, "p0": {}}
    for item in spec.DATASETS:
        destination = out_root / item.name
        manifest = load_json(destination / "dataset-manifest.json")
        for filename, digest in manifest["sha256"].items():
            if spec.sha256_file(destination / filename) != digest:
                raise AssertionError(f"{item.name}: {filename} hash mismatch")
        if manifest.get("clean_marker") != spec.marker_manifest():
            raise AssertionError(f"{item.name}: clean_marker block mismatch")
        old_rows = rerender.read_jsonl(item.source / "train-sft.jsonl")
        new_rows = rerender.read_jsonl(destination / "train-sft.jsonl")
        diff = rerender.audit_dataset(old_rows, new_rows)
        recorded = manifest["clean_marker_diff"]
        for key in ("rows", "changed_tokens", "sampled_marker_tokens",
                    "non_marker_tokens_unchanged", "segment_geometry_unchanged",
                    "loss_masks_preserved"):
            if diff[key] != recorded[key]:
                raise AssertionError(f"{item.name}: diff mismatch on {key}")
        legacy_heldout = item.source / "heldout-cases.jsonl"
        if legacy_heldout.is_file():
            if spec.sha256_file(legacy_heldout) != spec.sha256_file(destination / "heldout-cases.jsonl"):
                raise AssertionError(f"{item.name}: held-out cases changed")
        report["datasets"][item.phase] = diff

    stage = load_json(out_root / "p0-data" / "stage-manifest.json")
    for label, entry in stage.items():
        for filename, digest in entry["files"].items():
            path = Path(entry["destination"]) / filename
            if spec.sha256_file(path) != digest:
                raise AssertionError(f"P0 {label}: {filename} changed after staging")
        report["p0"][label] = {"files": len(entry["files"]), "destination": entry["destination"]}
    report["ok"] = True
    return report


def audit_training(out_root: Path, phase: str, model: Path) -> dict:
    import torch
    from . import export
    directory = out_root / f"{phase}-qlora"
    summary = load_json(directory / "training-summary.json")
    slot = torch.load(directory / "slot_rows.pt", map_location="cpu", weights_only=False)
    ids = [int(x) for x in slot["ids"]]
    if ids != [spec.MARKER_BY_NAME[name].id for name in slot["names"]]:
        raise AssertionError("slot IDs/names disagree with markers")
    if spec.sha256_file(directory / "slot_rows.pt") != summary["slot_rows_sha256"]:
        raise AssertionError("slot_rows.pt hash mismatch")
    if spec.sha256_file(directory / "adapter" / "adapter_model.safetensors") != summary["adapter_sha256"]:
        raise AssertionError("adapter hash mismatch")
    pristine = export.base_block_hashes(model, ids)
    if summary["embedding_block_before"] != pristine:
        # QLoRA preparation upcasts bf16 parameters to fp32, so the trainer hashes
        # the identical values with a 4-byte dtype.  Accept that view explicitly.
        pristine_fp32 = export.base_block_hashes(model, ids, upcast="fp32")
        if summary["embedding_block_before"] != pristine_fp32:
            raise AssertionError("training did not start from the pristine embedding block")
    if not summary["native_rows_outside_slot_block_bit_exact"]:
        raise AssertionError("training summary reports a native-row mutation")
    for index, row_id in enumerate(ids):
        digest = None
        for dtype in (torch.bfloat16, torch.float32):
            vector = slot["vectors"][index].to(dtype).contiguous()
            digest = hashlib.sha256(vector.view(torch.uint8).numpy().tobytes()).hexdigest()
            if summary["slot_row_sha256"][str(row_id)] == digest:
                break
        else:
            raise AssertionError(f"slot row {row_id} hash mismatch")
    return {"phase": phase, "steps": summary["steps"],
            "native_rows_outside_slot_block_bit_exact": True,
            "slot_ids": ids}


def audit_export(out_root: Path, phase: str, directory: Path | None = None) -> dict:
    from . import export
    directory = directory if directory is not None else out_root / f"{phase}-export"
    manifest = load_json(directory / "export-manifest.json")
    run_config = manifest["config"]
    if "phase" not in run_config:
        # Exports produced before the staged-model config clobber was fixed record the
        # HF model config under "config"; the identical run config survives in "plan".
        run_config = manifest["plan"]["config"]
    for entry in manifest["gguf"].values():
        if spec.sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise AssertionError(f"GGUF hash mismatch: {entry['path']}")
    if not manifest["native_rows_outside_slot_block_bit_exact"]:
        raise AssertionError("export reports a native-row mutation")
    cosines = manifest["gguf"].get("deploy_base", {}).get("slot_row_cosine", {})
    if cosines:
        for row_id, cosine in cosines.items():
            if cosine < 0.995:
                raise AssertionError(f"slot row {row_id} cosine {cosine} below 0.995")
    return {"phase": phase, "mode": run_config["mode"],
            "evaluation_layout": manifest["evaluation_layout"],
            "slot_row_cosine": cosines,
            "native_rows_outside_slot_block_bit_exact": True}


def audit_eval(out_root: Path, phase: str, data_dir: Path | None, eval_dir: Path,
               model: Path | None = None, adapter: Path | None = None,
               binary: Path | None = None, backend: Path | None = None,
               arms: list[str] | None = None, mode: str | None = None,
               fixtures: Path | None = None) -> dict:
    script = Path(__file__).with_name("evaluate.py")
    command = [sys.executable, str(script), phase]
    if fixtures is not None:
        command += ["--fixtures", str(fixtures)]
    elif data_dir is not None:
        command += ["--data-dir", str(data_dir)]
    command += ["--out", str(eval_dir), "--audit-only"]
    if model is not None:
        command += ["--model", str(model)]
    if adapter is not None:
        command += ["--adapter", str(adapter)]
    if binary is not None:
        command += ["--binary", str(binary)]
    if backend is not None:
        command += ["--backend", str(backend)]
    if arms:
        command += ["--arms", *arms]
    if mode:
        command += ["--mode", mode]
    completed = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                               capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(f"eval audit failed:\n{completed.stdout}\n{completed.stderr}")
    return {"phase": phase, "stdout": completed.stdout.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("offline", "training", "export", "eval"))
    parser.add_argument("--out-root", type=Path, default=spec.DEFAULT_OUT)
    parser.add_argument("--phase", choices=("p0", "p1", "p2", "p3a", "p3v2"))
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--fixtures", type=Path, help="P0 fixture file (overrides --data-dir)")
    parser.add_argument("--export-dir", type=Path, help="override <out-root>/<phase>-export")
    parser.add_argument("--eval-dir", type=Path)
    parser.add_argument("--gguf-model", type=Path)
    parser.add_argument("--gguf-adapter", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--arms", nargs="+", help="restrict P1 arms, e.g. --arms active none")
    parser.add_argument("--mode", help="restrict P2/P3 mode, e.g. --mode sandbox")
    args = parser.parse_args()
    if args.stage == "offline":
        report = audit_offline(args.out_root)
    elif args.stage == "training":
        if not args.phase:
            raise SystemExit("--phase is required")
        if args.phase == "p0":
            raise SystemExit("P0 uses the frozen trainer; audit it with audit_phase_b.py b1")
        report = audit_training(args.out_root, args.phase, args.model)
    elif args.stage == "export":
        if not args.phase:
            raise SystemExit("--phase is required")
        if args.phase == "p0":
            raise SystemExit("P0 has no slot export; use convert_lora_to_gguf.py directly")
        report = audit_export(args.out_root, args.phase, args.export_dir)
    else:
        if not (args.phase and args.eval_dir and (args.data_dir or args.fixtures)):
            raise SystemExit("--phase --eval-dir and --data-dir (or --fixtures) are required")
        report = audit_eval(args.out_root, args.phase, args.data_dir, args.eval_dir,
                            args.gguf_model, args.gguf_adapter, args.binary, args.backend,
                            args.arms, args.mode, args.fixtures)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
