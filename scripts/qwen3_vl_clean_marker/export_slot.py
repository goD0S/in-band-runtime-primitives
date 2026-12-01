"""Export a clean-marker Qwen3-VL-4B-Instruct arm to llama.cpp (b9460).

Three layouts, same semantics as ``scripts/qwen3_clean_marker/export.py`` but for
the ``qwen3vl`` architecture and its longer, two-shard checkpoint:

  base-clean   pristine weights + the four clean token spellings, no slot write and
               no adapter.  The matched baseline arm.  Staged by copying the two
               safetensors shards byte-for-byte (no HF model load).
  adapter      slot-baked text GGUF (Q8_0 token embeddings) + LoRA GGUF, evaluated
               as ``--model base-slot --lora lora``.
  merged       one GGUF with base + LoRA + slot rows.

Text-side only: the vision tower is dropped by the b9460 converter, so visual
evaluation keeps using the mmproj GGUF next to the base model.

``--plan`` validates every input, prints the exact commands and the disk estimate,
and loads no weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_vl_clean_marker"

from . import spec, tokenizer_surgery

SLOT_NAMES = {
    "p1": ("clock", "rand3", "rand4", "rand5"),
    "p2": ("clock",),
    "p3a": ("clock",),
    "p3v2": ("clock",),
}


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def run(command: list[str], cwd: Path | None = None) -> str:
    print("+", " ".join(str(item) for item in command), flush=True)
    completed = subprocess.run(command, cwd=str(cwd) if cwd else None, text=True,
                               encoding="utf-8", errors="replace", capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(map(str, command))}\n"
            f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
        )
    return completed.stdout


def _sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def shard_layout(model_dir: Path) -> dict:
    from safetensors import safe_open
    layout = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                view = handle.get_slice(name)
                layout[(shard.name, name)] = (str(view.get_dtype()), tuple(view.get_shape()))
    return layout


def embed_block_hashes(model_dir: Path, slot_ids: list[int]) -> dict:
    """Hash the embedding rows outside the slot block, straight from the shards."""
    import torch
    from safetensors import safe_open
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard = model_dir / index["weight_map"][spec.EMBED_WEIGHT]
    first, last = min(slot_ids), max(slot_ids)
    hashes = {}
    with safe_open(str(shard), framework="pt", device="cpu") as handle:
        sl = handle.get_slice(spec.EMBED_WEIGHT)
        for label, start, end in (("before_first_slot", 0, first),
                                  ("after_last_slot", last + 1, spec.VOCAB_ROWS)):
            hashes[label] = hashlib.sha256(
                sl[start:end].contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
    hashes["slot_ids"] = slot_ids
    return hashes


def load_slot_payload(path: Path, phase: str) -> dict:
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    names = list(payload["names"])
    ids = [int(x) for x in payload["ids"]]
    vectors = payload["vectors"].float()
    expected_names = list(SLOT_NAMES[phase])
    if names != expected_names:
        raise ValueError(f"slot names {names} != expected {expected_names}")
    if ids != [spec.MARKER_BY_NAME[name].id for name in names]:
        raise ValueError(f"slot ids {ids} do not match the marker registry")
    if list(payload.get("spellings", [])) != [spec.MARKER_BY_NAME[n].spelling for n in names]:
        raise ValueError("slot spellings do not match the marker registry")
    if tuple(vectors.shape) != (len(ids), spec.HIDDEN_SIZE):
        raise ValueError(f"slot vector shape {tuple(vectors.shape)}")
    if not torch.isfinite(vectors).all():
        raise ValueError("slot vectors contain non-finite values")
    return {"names": names, "ids": ids, "vectors": vectors}


def gguf_token_ids(executable: Path, model: Path, spelling: str) -> list[int]:
    output = run([str(executable), "-m", str(model), "-p", spelling, "--ids", "--no-bos",
                  "--no-escape", "--log-disable"])
    for line in reversed([item.strip() for item in output.splitlines() if item.strip()]):
        if line.startswith("[") and line.endswith("]"):
            return json.loads(line)
    raise RuntimeError(f"llama-tokenize produced no id list: {output!r}")


def gguf_row_cosine(path: Path, row_id: int, vector) -> float:
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
    reader = GGUFReader(str(path))
    tensor = next(item for item in reader.tensors if item.name == "token_embd.weight")
    data = np.asarray(tensor.data)
    row = np.asarray(dequantize(data[row_id:row_id + 1], tensor.tensor_type)[0],
                     dtype=np.float32)
    trained = vector.detach().float().cpu().numpy()
    return round(float(np.dot(row, trained) /
                       (np.linalg.norm(row) * np.linalg.norm(trained) + 1e-12)), 8)


def check_gguf(label: str, path: Path, slot: dict, executable: Path,
               check_cosine: bool) -> dict:
    from gguf import GGUFReader
    from gguf.constants import TokenType
    reader = GGUFReader(str(path))
    tokens = [str(token) for token in reader.fields["tokenizer.ggml.tokens"].contents()]
    types = list(reader.fields["tokenizer.ggml.token_type"].contents())
    roundtrip = {}
    for marker in spec.MARKERS:
        if marker.id >= len(tokens) or tokens[marker.id] != marker.spelling:
            raise RuntimeError(f"{label}: token {marker.id} is not {marker.spelling!r}")
        if int(types[marker.id]) != int(TokenType.CONTROL):
            raise RuntimeError(f"{label}: token {marker.id} is not CONTROL")
        if executable.is_file():
            roundtrip[marker.name] = gguf_token_ids(executable, path, marker.spelling)
            if roundtrip[marker.name] != [marker.id]:
                raise RuntimeError(f"{label}: tokenize round-trip failed for {marker.name}")
    cosines = {}
    if check_cosine:
        for index, row_id in enumerate(slot["ids"]):
            cosines[str(row_id)] = gguf_row_cosine(path, row_id, slot["vectors"][index])
            if cosines[str(row_id)] < 0.995:
                raise RuntimeError(f"{label}: quantized slot row {row_id} cosine "
                                   f"{cosines[str(row_id)]}")
    return {
        "path": path.resolve().as_posix(),
        "sha256": spec.sha256_file(path),
        "size_bytes": path.stat().st_size,
        "token_roundtrip": roundtrip,
        "slot_row_cosine": cosines,
        "token_embd_type": next(t.tensor_type.name for t in reader.tensors
                                if t.name == "token_embd.weight"),
        "has_output_weight": any(t.name == "output.weight" for t in reader.tensors),
    }


def quantize_command(executable: Path, f16: Path, deploy: Path, quant: str,
                     embed_type: str) -> list[str]:
    return [str(executable), "--token-embedding-type", embed_type, str(f16), str(deploy), quant]


def validate_inputs(args) -> dict:
    tokenizer = tokenizer_surgery.load_clean_tokenizer(args.tokenizer)
    table = {marker.name: tokenizer.convert_tokens_to_ids(marker.spelling)
             for marker in spec.MARKERS}
    if table != {marker.name: marker.id for marker in spec.MARKERS}:
        raise ValueError(f"clean tokenizer table mismatch: {table}")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    if text_config.get("vocab_size") != spec.VOCAB_ROWS:
        raise ValueError("unexpected vocab_size")
    if text_config.get("hidden_size") != spec.HIDDEN_SIZE:
        raise ValueError("unexpected hidden_size")
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("checkpoint is not weight-tied")

    slot = None
    if args.mode != "base-clean":
        if args.slots is None or args.adapter is None:
            raise SystemExit("--slots and --adapter are required for adapter/merged")
        slot = load_slot_payload(args.slots, args.phase)
        if not (args.adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(args.adapter / "adapter_model.safetensors")
    for path in (args.convert_script, args.convert_lora_script, args.llama_quantize):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return {"tokenizer_table": table, "slot": slot, "config": config}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", required=True, choices=tuple(SLOT_NAMES))
    parser.add_argument("--mode", choices=("base-clean", "adapter", "merged"), default="adapter")
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--slots", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--embed-type", default="Q8_0")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--convert-script",
                        default=spec.DEFAULT_LLAMA_SRC / "convert_hf_to_gguf.py")
    parser.add_argument("--convert-lora-script",
                        default=spec.DEFAULT_LLAMA_SRC / "convert_lora_to_gguf.py")
    parser.add_argument("--llama-quantize", default=spec.DEFAULT_BACKEND / "llama-quantize.exe")
    parser.add_argument("--llama-tokenize", default=spec.DEFAULT_BACKEND / "llama-tokenize.exe")
    parser.add_argument("--skip-quantize", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    validated = validate_inputs(args)
    slot = validated["slot"] or {"names": [m.name for m in spec.MARKERS],
                                 "ids": list(spec.MARKER_IDS), "vectors": None}
    prefix = f"clean-marker-{args.phase}" if args.mode != "base-clean" else "clean-marker-base"
    staging_name = {"merged": "merged", "base-clean": "base-clean"}.get(args.mode, "base-slot")
    plan = {
        "mode": args.mode,
        "model": args.model.resolve().as_posix(),
        "staging_dir": (args.out / staging_name).resolve().as_posix(),
        "f16_gguf": (args.out / f"{prefix}-f16.gguf").resolve().as_posix(),
        "deploy_gguf": None if args.skip_quantize else
        (args.out / f"{prefix}-{args.quant}.gguf").resolve().as_posix(),
        "lora_gguf": None if args.mode != "adapter" else
        (args.out / f"{prefix}-lora-f16.gguf").resolve().as_posix(),
        "slot_ids": slot["ids"],
        "slot_rows_written": args.mode != "base-clean",
        "estimated_disk_gib": 8.9 + 8.9 + (2.6 if not args.skip_quantize else 0.0)
        + (0.07 if args.mode == "adapter" else 0.0),
        "commands": {
            "convert": [sys.executable, str(args.convert_script), "<staging>",
                        "--outfile", "<f16>", "--outtype", "f16"],
            "quantize": None if args.skip_quantize else quantize_command(
                args.llama_quantize, Path("<f16>"), Path("<deploy>"), args.quant, args.embed_type),
            "convert_lora": None if args.mode != "adapter" else [
                sys.executable, str(args.convert_lora_script), str(args.adapter),
                "--base", str(args.model), "--outfile", "<lora>", "--outtype", "f16"],
        },
    }
    if args.plan:
        print(json.dumps({"plan": plan, "tokenizer_table": validated["tokenizer_table"]},
                         indent=2))
        return

    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.out} is not empty; pass --overwrite")
    args.out.mkdir(parents=True, exist_ok=True)
    staging = args.out / staging_name
    pristine = embed_block_hashes(args.model, slot["ids"])

    if args.mode == "base-clean":
        # Copy the pristine shards byte-for-byte and overlay the tokenizer; no
        # tensor is written, so no HF model has to be materialised.
        staging.mkdir(parents=True, exist_ok=True)
        index = json.loads((args.model / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
        copied = {}
        for name in ["config.json", "generation_config.json", *shards, "model.safetensors.index.json"]:
            source = args.model / name
            if not source.is_file():
                continue
            shutil.copy2(source, staging / name)
            copied[name] = {"sha256": spec.sha256_file(staging / name),
                            "size_bytes": source.stat().st_size}
        for item in sorted(args.tokenizer.iterdir()):
            if item.is_file():
                shutil.copy2(item, staging / item.name)
        if shard_layout(args.model) != shard_layout(staging):
            raise RuntimeError("staged shard layout differs from the pristine checkpoint")
        blocks_before = blocks_after = pristine
        slot_hashes = {}
    else:
        import torch
        from transformers import Qwen3VLForConditionalGeneration

        base = Qwen3VLForConditionalGeneration.from_pretrained(
            str(args.model), dtype=torch.bfloat16, device_map={"": args.device},
            local_files_only=True)
        base.tie_weights()
        if base.lm_head.weight.data_ptr() != base.get_input_embeddings().weight.data_ptr():
            raise RuntimeError("base checkpoint is not weight-tied")
        model = base
        if args.mode == "merged":
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
            model.tie_weights()
        embed = model.get_input_embeddings().weight
        if model.get_output_embeddings().weight.data_ptr() != embed.data_ptr():
            raise RuntimeError("export model lost the tied embedding/output row")

        blocks_before = {
            "before_first_slot": _sha_raw(embed[:min(slot["ids"])]),
            "after_last_slot": _sha_raw(embed[max(slot["ids"]) + 1:]),
            "slot_ids": slot["ids"],
        }
        if blocks_before != pristine:
            raise RuntimeError("loaded/merged model changed native embedding rows")
        with torch.no_grad():
            for index_row, row_id in enumerate(slot["ids"]):
                embed[row_id].copy_(slot["vectors"][index_row].to(embed.dtype))
        blocks_after = {
            "before_first_slot": _sha_raw(embed[:min(slot["ids"])]),
            "after_last_slot": _sha_raw(embed[max(slot["ids"]) + 1:]),
            "slot_ids": slot["ids"],
        }
        if blocks_after != pristine:
            raise RuntimeError("writing slot rows changed native embedding rows")
        slot_hashes = {str(row_id): _sha_raw(embed[row_id]) for row_id in slot["ids"]}
        model.save_pretrained(str(staging), safe_serialization=True, max_shard_size="9GB")
        for item in sorted(args.tokenizer.iterdir()):
            if item.is_file():
                shutil.copy2(item, staging / item.name)

    staged_config = json.loads((staging / "config.json").read_text(encoding="utf-8"))
    if staged_config.get("text_config", staged_config).get("vocab_size") != spec.VOCAB_ROWS:
        raise RuntimeError("staged config vocab_size changed")
    from safetensors import safe_open
    staged_names: set[str] = set()
    for shard in sorted(staging.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            staged_names.update(handle.keys())
    if any("lm_head" in name for name in staged_names):
        raise RuntimeError("staged checkpoint materialised lm_head; the row would no longer be shared")
    if spec.EMBED_WEIGHT not in staged_names:
        raise RuntimeError("staged checkpoint lost the embedding tensor")

    f16 = Path(plan["f16_gguf"])
    run([sys.executable, str(args.convert_script), str(staging),
         "--outfile", str(f16), "--outtype", "f16"], cwd=spec.REPO_ROOT)
    deploy = Path(plan["deploy_gguf"]) if plan["deploy_gguf"] else None
    if deploy is not None:
        run(quantize_command(args.llama_quantize, f16, deploy, args.quant, args.embed_type),
            cwd=spec.REPO_ROOT)

    checks = {"f16": check_gguf("f16", f16, slot, args.llama_tokenize, check_cosine=False)}
    if deploy is not None:
        checks["deploy"] = check_gguf("deploy", deploy, slot, args.llama_tokenize,
                                      check_cosine=args.mode != "base-clean")

    lora_gguf = None
    if args.mode == "adapter":
        lora_gguf = Path(plan["lora_gguf"])
        run([sys.executable, str(args.convert_lora_script), str(args.adapter),
             "--base", str(args.model), "--outfile", str(lora_gguf), "--outtype", "f16"],
            cwd=spec.REPO_ROOT)
        if not lora_gguf.is_file():
            raise RuntimeError("LoRA GGUF was not produced")

    manifest = {
        "version": "qwen3-vl-4b-clean-marker-export-v1",
        "phase": args.phase,
        "mode": args.mode,
        "arch": spec.ARCH,
        "gguf_arch": spec.GGUF_ARCH,
        "plan": plan,
        "pristine_embedding_block_hashes": pristine,
        "embedding_block_hashes_before_slot_write": blocks_before,
        "embedding_block_hashes_after_slot_write": blocks_after,
        "native_rows_outside_slot_block_bit_exact": pristine == blocks_after,
        "slot_row_sha256": slot_hashes,
        "gguf": checks,
        "lora_gguf": {
            "path": lora_gguf.resolve().as_posix(),
            "sha256": spec.sha256_file(lora_gguf),
            "size_bytes": lora_gguf.stat().st_size,
        } if lora_gguf else None,
        "evaluation_layout": (
            {"model": checks.get("deploy", checks["f16"])["path"],
             "adapter": lora_gguf.resolve().as_posix() if lora_gguf else None}
        ),
        "vision_layout": {
            "note": "text GGUF only; keep mmproj from the base GGUF directory for images",
            "mmproj": (spec.DEFAULT_GGUF_DIR / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")
            .resolve().as_posix(),
        },
    }
    write_json(args.out / "export-manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
