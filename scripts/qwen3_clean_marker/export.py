"""Export clean-marker slot rows and the language adapter for llama.cpp.

Two deployment layouts are supported:

  adapter (default, matches the published evaluation harness)
      base-slot GGUF  = pristine Qwen3-4B with rows 151669.. written from the
                        trained slot vectors, token embeddings at Q8_0
      lora GGUF       = the PEFT language adapter converted with
                        convert_lora_to_gguf.py
      evaluation      = rtp_cli --model base-slot.gguf --lora lora.gguf

  merged
      one GGUF containing base + LoRA + slot rows (single-file deployment).

  base (matched baseline arm)
      clean-base GGUF = pristine Qwen3-4B with the clean-tokenizer additions but
                        *no* slot write and *no* adapter, token embeddings Q8_0.
      This is the causal control for every clean-marker arm: the marker spelling
      maps to an untrained vocabulary row instead of a trained slot.

In every layout the tokenizer gains the exact marker spellings at their fixed
IDs, and every native embedding row outside the slot block is proven
bit-identical to the pristine safetensors checkpoint.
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
    __package__ = "qwen3_clean_marker"

from . import spec, tokenizer_surgery

SLOT_NAMES = {
    "p1": ("clock", "rand3", "rand4", "rand5"),
    "p2": ("clock",),
    "p3a": ("clock",),
    "p3v2": ("clock",),
}


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(command: list[str], cwd: Path | None = None) -> str:
    print("+", " ".join(str(item) for item in command), flush=True)
    completed = subprocess.run(
        command, cwd=str(cwd) if cwd else None, text=True, encoding="utf-8",
        errors="replace", capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(str(x) for x in command)}\n"
            f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
        )
    return completed.stdout


def _sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _safe_open(path: Path):
    from safetensors import safe_open
    return safe_open(str(path), framework="pt", device="cpu")


def embed_shards(model_dir: Path, weight_name: str) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return [model_dir / index["weight_map"][weight_name]]
    return [model_dir / "model.safetensors"]


def base_block_hashes(model_dir: Path, slot_ids: list[int], upcast: str | None = None) -> dict:
    """Raw-byte digests of the native embedding rows around the slot block.

    `upcast="fp32"` reproduces the training-time view: `prepare_model_for_kbit_training`
    promotes fp16/bf16 parameters to float32, so the QLoRA trainer hashes the same
    values with a 4-byte dtype.  The bytes differ, the numbers do not.
    """
    import torch
    config = spec.load_model_config(model_dir)
    weight_name = ("model.language_model.embed_tokens.weight" if config.get("model_type") == "qwen3_vl"
                   else "model.embed_tokens.weight")
    shards = embed_shards(model_dir, weight_name)
    first, last = min(slot_ids), max(slot_ids)
    hashes = {}
    for field, start, end in (
        ("before_first_slot", 0, first),
        ("after_last_slot", last + 1, spec.VOCAB_ROWS),
    ):
        digest = hashlib.sha256()
        for shard in shards:
            with _safe_open(shard) as handle:
                tensor = handle.get_slice(weight_name)[start:end]
            if upcast == "fp32":
                tensor = tensor.to(torch.float32)
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        hashes[field] = digest.hexdigest()
    hashes["slot_ids"] = slot_ids
    return hashes


def _copy_with_digest(source: Path, destination: Path) -> dict:
    """Copy one file byte-for-byte, hashing the bytes as they stream through."""
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as handle_in, destination.open("wb") as handle_out:
        for chunk in iter(lambda: handle_in.read(1 << 26), b""):
            digest.update(chunk)
            handle_out.write(chunk)
            size += len(chunk)
    shutil.copystat(source, destination)
    if destination.stat().st_size != source.stat().st_size:
        raise RuntimeError(f"copy of {source.name} is truncated")
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def _safetensors_layout(path: Path) -> dict:
    """Tensor names, dtypes, and shapes from the safetensors header only."""
    from safetensors import safe_open
    layout = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            view = handle.get_slice(name)
            layout[name] = {"dtype": str(view.get_dtype()),
                            "shape": [int(dim) for dim in view.get_shape()]}
    return layout


def stage_base_from_safetensors(model_dir: Path, staging: Path, tokenizer: Path) -> dict:
    """Stage `--mode base` without loading the checkpoint into a HF model.

    The base arm writes no tensors, so the pristine shards, index, and config are
    copied byte-for-byte and only the prepared tokenizer files are overlaid.
    This is the same staged input `save_pretrained()` would produce (config plus
    weights plus the clean tokenizer), minus the ~7.8 GiB of bf16 model state.
    """
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        shard_names = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]
    for name in shard_names:
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)

    staging.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in ["config.json", *shard_names]:
        copied[name] = _copy_with_digest(model_dir / name, staging / name)
    if (model_dir / "generation_config.json").is_file():
        copied["generation_config.json"] = _copy_with_digest(
            model_dir / "generation_config.json", staging / "generation_config.json")
    if index_path.is_file():
        copied[index_path.name] = _copy_with_digest(index_path, staging / index_path.name)

    for item in sorted(tokenizer.iterdir()):
        if item.is_file():
            shutil.copy2(item, staging / item.name)

    for name in shard_names:
        source_layout = _safetensors_layout(model_dir / name)
        staged_layout = _safetensors_layout(staging / name)
        if source_layout != staged_layout:
            raise RuntimeError(f"staged {name} tensor layout differs from the pristine shard")

    config = spec.load_model_config(staging)
    text_config = config.get("text_config", config)
    if text_config.get("vocab_size") != spec.VOCAB_ROWS:
        raise RuntimeError("staged config vocab_size changed")
    if config.get("tie_word_embeddings") is not True:
        raise RuntimeError("staged config is no longer weight-tied")
    if text_config.get("hidden_size") != spec.HIDDEN_SIZE:
        raise RuntimeError("staged config hidden_size changed")

    return {
        "method": "copy-safetensors-overlay-tokenizer",
        "source": model_dir.resolve().as_posix(),
        "shards": {name: copied[name] for name in shard_names},
        "config_sha256": copied["config.json"]["sha256"],
        "index_sha256": copied[index_path.name]["sha256"] if index_path.is_file() else None,
        "tokenizer_files": sorted(item.name for item in tokenizer.iterdir() if item.is_file()),
        "hf_model_loaded": False,
    }


def load_slot_payload(path: Path, phase: str) -> dict:
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    names = list(payload["names"])
    ids = [int(x) for x in payload["ids"]]
    vectors = payload["vectors"].float()
    expected_names = list(SLOT_NAMES[phase])
    if names != expected_names:
        raise ValueError(f"slot names {names} != expected {expected_names}")
    expected_ids = [spec.MARKER_BY_NAME[name].id for name in names]
    if ids != expected_ids:
        raise ValueError(f"slot ids {ids} != expected {expected_ids}")
    expected_spellings = [spec.MARKER_BY_NAME[name].spelling for name in names]
    if list(payload.get("spellings", [])) != expected_spellings:
        raise ValueError("slot spellings do not match the marker registry")
    if tuple(vectors.shape) != (len(ids), spec.HIDDEN_SIZE):
        raise ValueError(f"slot vector shape {tuple(vectors.shape)} is wrong")
    if not torch.isfinite(vectors).all():
        raise ValueError("slot vectors contain non-finite values")
    return {"names": names, "ids": ids, "vectors": vectors.cpu()}


def gguf_token_table(path: Path) -> list[str]:
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    return list(reader.fields["tokenizer.ggml.tokens"].contents())


def gguf_tokenize(executable: Path, model: Path, spelling: str) -> list[int]:
    output = run([
        str(executable), "-m", str(model), "-p", spelling, "--ids", "--no-bos",
        "--no-escape", "--log-disable",
    ])
    for line in reversed([item.strip() for item in output.splitlines() if item.strip()]):
        if line.startswith("[") and line.endswith("]"):
            return json.loads(line)
    raise RuntimeError(f"llama-tokenize produced no id list: {output!r}")


def gguf_slot_cosine(path: Path, row_id: int, vector) -> float:
    """Cosine between the exported embedding row and the FP32 trained vector."""
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
    reader = GGUFReader(str(path))
    tensor = next(item for item in reader.tensors if item.name == "token_embd.weight")
    data = np.asarray(tensor.data)
    if data.dtype == np.float32:
        row = np.asarray(data[row_id], dtype=np.float32)
    else:
        if data.ndim >= 2:
            row = np.asarray(dequantize(data[row_id:row_id + 1], tensor.tensor_type)[0],
                             dtype=np.float32)
        else:
            rows = np.asarray(dequantize(data, tensor.tensor_type))
            if rows.ndim == 1:
                rows = rows.reshape(-1, int(tensor.shape[0]))
            row = np.asarray(rows[row_id], dtype=np.float32)
    trained = vector.detach().float().cpu().numpy()
    cosine = float(np.dot(row, trained) / (np.linalg.norm(row) * np.linalg.norm(trained) + 1e-12))
    return round(cosine, 8)


def check_gguf(label: str, path: Path, tokenizer, slot: dict, executable: Path,
               check_cosine: bool, embed_type: str) -> dict:
    tokens = gguf_token_table(path)
    roundtrip = {}
    for marker in spec.MARKERS:
        if marker.id >= len(tokens) or tokens[marker.id] != marker.spelling:
            raise RuntimeError(f"{label} GGUF token {marker.id} is not {marker.spelling!r}")
        roundtrip[marker.name] = gguf_tokenize(executable, path, marker.spelling)
        if roundtrip[marker.name] != [marker.id]:
            raise RuntimeError(f"{label} tokenize round-trip failed for {marker.name}")
    cosines = {}
    if check_cosine and embed_type.upper() == "Q8_0":
        for index, row_id in enumerate(slot["ids"]):
            cosines[str(row_id)] = gguf_slot_cosine(path, row_id, slot["vectors"][index])
            if cosines[str(row_id)] < 0.995:
                raise RuntimeError(f"quantized slot row {row_id} cosine too low: {cosines[str(row_id)]}")
    return {
        "path": path.resolve().as_posix(),
        "sha256": spec.sha256_file(path),
        "size_bytes": path.stat().st_size,
        "token_roundtrip": roundtrip,
        "slot_row_cosine": cosines,
    }


def build_quantize_command(executable: Path, f16_gguf: Path, deploy_gguf: Path,
                           quant: str, embed_type: str,
                           output_type: str | None = None,
                           nthreads: int | None = None) -> list[str]:
    """b9460 parses `model-in model-out type [nthreads]` positionally.

    Everything after the ftype is read as `nthreads`, so all option flags must
    come before the input/output/ftype triple.
    """
    command = [str(executable)]
    command += ["--token-embedding-type", embed_type]
    if output_type:
        command += ["--output-tensor-type", output_type]
    command += [str(f16_gguf), str(deploy_gguf), quant]
    if nthreads is not None:
        command.append(str(int(nthreads)))
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=tuple(SLOT_NAMES))
    parser.add_argument("--mode", choices=("adapter", "merged", "base"), default="adapter")
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--slots", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--embed-type", default="Q8_0")
    parser.add_argument("--output-type", default=None,
                        help="optional output.weight type; Qwen3 ties it to token_embd")
    parser.add_argument("--convert-script", type=Path,
                        default=spec.REPO_ROOT / "vendor/llama.cpp-b9460/convert_hf_to_gguf.py")
    parser.add_argument("--convert-lora-script", type=Path,
                        default=spec.REPO_ROOT / "vendor/llama.cpp-b9460/convert_lora_to_gguf.py")
    parser.add_argument("--llama-quantize", type=Path, default=spec.DEFAULT_BACKEND / "llama-quantize.exe")
    parser.add_argument("--llama-tokenize", type=Path, default=spec.DEFAULT_BACKEND / "llama-tokenize.exe")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage-mode", choices=("save", "copy"), default="save",
                        help="base mode only: copy pristine safetensors shards instead of "
                             "loading the checkpoint into a HF model")
    parser.add_argument("--quantize-threads", type=int, default=None,
                        help="optional llama-quantize worker count (positional nthreads)")
    parser.add_argument("--skip-quantize", action="store_true")
    parser.add_argument("--plan", action="store_true", help="validate inputs and print the plan only")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "base":
        # The baseline arm is phase-independent: it carries all four clean
        # spellings but writes no slot rows, so no trained payload is needed.
        slot = {
            "names": [marker.name for marker in spec.MARKERS],
            "ids": list(spec.MARKER_IDS),
            "vectors": None,
        }
    else:
        if args.slots is None:
            raise SystemExit("--slots is required for --mode adapter/merged")
        slot = load_slot_payload(args.slots, args.phase)
    tokenizer = tokenizer_surgery.load_clean_tokenizer(args.tokenizer)
    needs_adapter = args.mode in ("adapter", "merged")
    if args.stage_mode == "copy" and args.mode != "base":
        raise SystemExit("--stage-mode copy is only supported with --mode base")
    if needs_adapter and args.adapter is None:
        raise SystemExit("--adapter is required for --mode adapter/merged")
    adapter_weights = args.adapter / "adapter_model.safetensors" if needs_adapter else None
    if adapter_weights is not None and not adapter_weights.is_file():
        raise FileNotFoundError(adapter_weights)
    if not args.convert_script.is_file():
        raise FileNotFoundError(args.convert_script)
    if args.mode == "adapter" and not args.convert_lora_script.is_file():
        raise FileNotFoundError(args.convert_lora_script)

    suffix = "" if not args.skip_quantize else "-f16"
    prefix = "clean-marker-base" if args.mode == "base" else f"clean-marker-{args.phase}"
    staging_name = {"merged": "merged", "base": "base-clean"}.get(args.mode, "base-slot")
    config = {
        "version": "qwen3-4b-clean-marker-export-v1",
        "phase": args.phase,
        "mode": args.mode,
        "model": args.model.resolve().as_posix(),
        "adapter": args.adapter.resolve().as_posix() if needs_adapter else None,
        "adapter_sha256": spec.sha256_file(adapter_weights) if adapter_weights else None,
        "slots": args.slots.resolve().as_posix() if args.slots else None,
        "slots_sha256": spec.sha256_file(args.slots) if args.slots else None,
        "slot_ids": slot["ids"],
        "slot_names": slot["names"],
        "slot_rows_written": args.mode != "base",
        "tokenizer": args.tokenizer.resolve().as_posix(),
        "quant": None if args.skip_quantize else args.quant,
        "embed_type": None if args.skip_quantize else args.embed_type,
        "output_type": None if args.skip_quantize else args.output_type,
        "device": args.device,
        "stage_mode": args.stage_mode,
        "quantize_threads": args.quantize_threads,
    }
    plan = {
        "config": config,
        "staging_dir": (args.out / staging_name).resolve().as_posix(),
        "f16_gguf": (args.out / f"{prefix}-f16.gguf").resolve().as_posix(),
        "deploy_gguf": None if args.skip_quantize else (
            args.out / f"{prefix}-{args.quant}{suffix}.gguf"
        ).resolve().as_posix(),
        "lora_gguf": None if args.mode != "adapter" else (
            args.out / f"clean-marker-{args.phase}-lora-f16.gguf"
        ).resolve().as_posix(),
        "estimated_disk_gib": 7.8 + 7.8 + (2.6 if not args.skip_quantize else 0.0)
        + (0.07 if args.mode == "adapter" else 0.0),
    }
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.out} is not empty; pass --overwrite")
    args.out.mkdir(parents=True, exist_ok=True)

    staging = args.out / staging_name
    copy_staging = None
    if args.stage_mode == "copy":
        # Base arm only: no tensor is written, so stage the pristine shards
        # byte-for-byte and overlay the prepared tokenizer.  No HF model load.
        pristine = base_block_hashes(args.model, slot["ids"])
        copy_staging = stage_base_from_safetensors(args.model, staging, args.tokenizer)
        blocks_before = base_block_hashes(staging, slot["ids"])
        if blocks_before != pristine:
            raise RuntimeError("staged safetensors copy changed native embedding rows")
        blocks_after = blocks_before
        slot_row_hashes = {}
    else:
        import torch

        if spec.load_model_config(args.model).get("model_type") == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration as ModelClass
        else:
            from transformers import AutoModelForCausalLM as ModelClass

        # transformers < 5 uses torch_dtype; keep the export path portable.
        try:
            base = ModelClass.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map={"": args.device},
                local_files_only=True,
            )
        except TypeError:
            base = ModelClass.from_pretrained(
                args.model, torch_dtype=torch.bfloat16, device_map={"": args.device},
                local_files_only=True,
            )
        base.tie_weights()
        if base.lm_head.weight.data_ptr() != base.get_input_embeddings().weight.data_ptr():
            raise RuntimeError("base checkpoint is not weight-tied")
        pristine = base_block_hashes(args.model, slot["ids"])

        if args.mode == "merged":
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
            model.tie_weights()
        else:
            model = base
        embed = model.get_input_embeddings().weight
        if model.lm_head.weight.data_ptr() != embed.data_ptr():
            raise RuntimeError("export model is not weight-tied")

        blocks_before = {
            "before_first_slot": _sha_raw(embed[:min(slot["ids"])]),
            "after_last_slot": _sha_raw(embed[max(slot["ids"]) + 1:]),
            "slot_ids": slot["ids"],
        }
        if blocks_before != pristine:
            raise RuntimeError("loaded/merged model changed native embedding rows")
        slot_row_hashes = {}
        if args.mode != "base":
            with torch.no_grad():
                for index, row_id in enumerate(slot["ids"]):
                    embed[row_id].copy_(slot["vectors"][index].to(embed.dtype))
            blocks_after = {
                "before_first_slot": _sha_raw(embed[:min(slot["ids"])]),
                "after_last_slot": _sha_raw(embed[max(slot["ids"]) + 1:]),
                "slot_ids": slot["ids"],
            }
            if blocks_after != pristine:
                raise RuntimeError("writing slot rows changed native embedding rows")
            slot_row_hashes = {str(row_id): _sha_raw(embed[row_id]) for row_id in slot["ids"]}
        else:
            blocks_after = blocks_before

        model.save_pretrained(str(staging), safe_serialization=True, max_shard_size="9GB")
        for item in args.tokenizer.iterdir():
            if item.is_file():
                shutil.copy2(item, staging / item.name)
        staged_config = spec.load_model_config(staging)
        if staged_config.get("text_config", staged_config).get("vocab_size") != spec.VOCAB_ROWS:
            raise RuntimeError("staged config vocab_size changed")

    f16_gguf = plan["f16_gguf"] and Path(plan["f16_gguf"])
    run([sys.executable, str(args.convert_script), str(staging),
         "--outfile", str(f16_gguf), "--outtype", "f16"], cwd=spec.REPO_ROOT)
    deploy_gguf = Path(plan["deploy_gguf"]) if plan["deploy_gguf"] else None
    if deploy_gguf is not None:
        # b9460 parses `model-in model-out type [nthreads]` positionally and
        # treats anything after the type as nthreads.  All option flags must
        # therefore precede the input/output/ftype triple.
        quantize_command = build_quantize_command(
            args.llama_quantize, f16_gguf, deploy_gguf, args.quant,
            args.embed_type, args.output_type, args.quantize_threads)
        run(quantize_command, cwd=spec.REPO_ROOT)

    checks = {
        "f16_base": check_gguf("f16_base", f16_gguf, tokenizer, slot, args.llama_tokenize,
                               check_cosine=False, embed_type=args.embed_type),
    }
    if deploy_gguf is not None:
        checks["deploy_base"] = check_gguf(
            "deploy_base", deploy_gguf, tokenizer, slot, args.llama_tokenize,
            check_cosine=args.mode != "base", embed_type=args.embed_type,
        )

    lora_gguf = None
    if args.mode == "adapter":
        lora_gguf = Path(plan["lora_gguf"])
        run([sys.executable, str(args.convert_lora_script), str(args.adapter),
             "--base", str(args.model), "--outfile", str(lora_gguf), "--outtype", "f16"],
            cwd=spec.REPO_ROOT)
        if not lora_gguf.is_file():
            raise RuntimeError("LoRA GGUF was not produced")

    manifest = {
        "config": config,
        "plan": plan,
        "staging": copy_staging or {"method": "save-pretrained", "hf_model_loaded": True},
        "pristine_embedding_block_hashes": pristine,
        "embedding_block_hashes_before_slot_write": blocks_before,
        "embedding_block_hashes_after_slot_write": blocks_after,
        "native_rows_outside_slot_block_bit_exact": pristine == blocks_after,
        "slot_rows_written": args.mode != "base",
        "slot_row_sha256": slot_row_hashes,
        "gguf": checks,
        "lora_gguf": {
            "path": lora_gguf.resolve().as_posix(),
            "sha256": spec.sha256_file(lora_gguf),
            "size_bytes": lora_gguf.stat().st_size,
        } if lora_gguf else None,
        "evaluation_layout": (
            {"model": checks["deploy_base"]["path"], "adapter": str(lora_gguf.resolve().as_posix())}
            if lora_gguf else
            {"model": checks.get("deploy_base", checks["f16_base"])["path"], "adapter": None}
        ),
    }
    write_json(args.out / "export-manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
