"""Export the Qwen3.5 clock pilot to llama.cpp GGUFs.

Layout (matches the published adapter harness)::

    base-slot GGUF = staged text-only Qwen3.5 with row 248077 written from the
                     trained FP32 vector, token embeddings at Q8_0 (primary)
                     or Q6_K (fallback)
    lora GGUF      = the PEFT language adapter converted with
                     convert_lora_to_gguf.py

The tied table must stay tied: the converted GGUF has ``token_embd.weight``
only, no ``output.weight``.  Both table types are verified with
``gguf_checks.py``; Q6_K is selected only if Q8_0 is absent or below its floor.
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
    __package__ = "qwen3_5_clock_token"

from . import gguf_checks, spec, text_model


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(command: list[str], cwd: Path | None = None) -> str:
    print("+", " ".join(str(item) for item in command), flush=True)
    completed = subprocess.run(
        [str(item) for item in command], cwd=str(cwd) if cwd else None,
        text=True, encoding="utf-8", errors="replace", capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(str(x) for x in command)}\n"
            f"stdout:\n{completed.stdout[-3000:]}\nstderr:\n{completed.stderr[-3000:]}")
    return completed.stdout


def _sha_raw(tensor) -> str:
    import torch
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def embedding_shards(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = text_model.read_json(index_path)
        return [model_dir / index["weight_map"]["model.embed_tokens.weight"]]
    return [model_dir / "model.safetensors"]


def base_block_hashes(model_dir: Path, slot_id: int) -> dict:
    import torch
    from safetensors import safe_open
    digest_before = hashlib.sha256()
    digest_after = hashlib.sha256()
    for shard in embedding_shards(model_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            before = handle.get_slice("model.embed_tokens.weight")[:slot_id]
            after = handle.get_slice("model.embed_tokens.weight")[slot_id + 1:]
        digest_before.update(before.contiguous().view(torch.uint8).numpy().tobytes())
        digest_after.update(after.contiguous().view(torch.uint8).numpy().tobytes())
    return {
        "before_slot": digest_before.hexdigest(),
        "after_slot": digest_after.hexdigest(),
        "slot_id": slot_id,
    }


def load_slot_payload(path: Path) -> dict:
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    ids = [int(value) for value in payload["ids"]]
    names = list(payload["names"])
    vectors = payload["vectors"].float().cpu()
    if ids != [spec.CLOCK_ID] or names != ["clock"]:
        raise ValueError(f"slot ids/names are {ids}/{names}, expected [{spec.CLOCK_ID}]/['clock']")
    if list(payload.get("spellings", [])) != [spec.CLOCK_SPELLING]:
        raise ValueError("slot spellings do not match the clock token")
    if tuple(vectors.shape) != (1, spec.HIDDEN_SIZE):
        raise ValueError(f"slot vector shape {tuple(vectors.shape)} is wrong")
    if not torch.isfinite(vectors).all():
        raise ValueError("slot vector contains non-finite values")
    return {"ids": ids, "names": names, "vectors": vectors}


def merge_lora_into_model(model, adapter_dir: Path) -> dict:
    """Merge a PEFT LoRA into the loaded text model (CPU, bf16, no drop-out).

    ``convert_lora_to_gguf.py`` cannot convert Qwen3.5 linear-attention
    adapters: ``conversion/qwen.py`` reorders V heads for ggml broadcast and
    ``LoraTorchTensor.reshape`` refuses the row-size change, so the adapter
    GGUF path raises ``NotImplementedError``.  Merging the adapter into the
    bf16 weights first keeps the exact same numerics in a single GGUF.
    """
    import math

    import torch
    from safetensors.torch import load_file

    config = text_model.read_json(adapter_dir / "adapter_config.json")
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    factor = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, object]] = {}
    for key, tensor in weights.items():
        if not key.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"unexpected adapter tensor {key}")
        module, _, kind = key.rpartition(".lora_")
        pairs.setdefault(module, {})["A" if kind == "A.weight" else "B"] = tensor

    merged = 0
    with torch.no_grad():
        for module_name in sorted(pairs):
            pair = pairs[module_name]
            if set(pair) != {"A", "B"}:
                raise ValueError(f"{module_name} has an incomplete LoRA pair")
            path = module_name
            if path.startswith("base_model.model."):
                path = path[len("base_model.model."):]
            if path.endswith(("embed_tokens", "lm_head")):
                raise ValueError(f"adapter targets the tied table ({path})")
            target = model
            for part in path.split("."):
                target = getattr(target, part)
            weight = target.weight
            delta = (pair["B"].float() @ pair["A"].float()) * factor
            if tuple(delta.shape) != tuple(weight.shape):
                raise ValueError(f"{module_name}: delta {tuple(delta.shape)} != "
                                 f"weight {tuple(weight.shape)}")
            weight.add_(delta.to(device=weight.device, dtype=weight.dtype))
            merged += 1
    return {
        "merged_modules": merged,
        "rank": rank,
        "alpha": alpha,
        "factor": round(factor, 9),
        "use_rslora": bool(config.get("use_rslora", False)),
        "adapter_sha256": spec.sha256_file(adapter_dir / "adapter_model.safetensors"),
        "note": "PEFT LoRA folded into bf16 weights because the vendored "
                "convert_lora_to_gguf.py cannot reorder Qwen3.5 linear-attn LoRA tensors",
    }


def plan_export(args) -> dict:
    return {
        "config": {
            "version": "qwen3.5-4b-p2-cot-v2-pilot-export-v1",
            "model": args.model.resolve().as_posix(),
            "adapter": args.adapter.resolve().as_posix(),
            "slots": args.slots.resolve().as_posix(),
            "tokenizer": args.tokenizer.resolve().as_posix(),
            "quant": args.quant,
            "embed_types": list(args.embed_types),
        },
        "staging_dir": (args.out / "base-slot").resolve().as_posix(),
        "f16_gguf": (args.out / "qwen3.5-4b-p2-clock-f16.gguf").resolve().as_posix(),
        "deploy_ggufs": {
            embed_type: (args.out / f"qwen3.5-4b-p2-clock-{args.quant}-{embed_type}.gguf")
            .resolve().as_posix()
            for embed_type in args.embed_types
        } if args.quant else {},
        "lora_gguf": (args.out / "qwen3.5-4b-p2-clock-lora-f16.gguf").resolve().as_posix(),
        "estimated_disk_gib": 9.0 + 9.0 + 3.1 + 2.9 + 0.1,
    }


def export(args) -> None:
    plan = plan_export(args)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    slot = load_slot_payload(args.slots)
    text_model.validate_text_checkpoint(args.model)
    adapter_weights = args.adapter / "adapter_model.safetensors"
    if not adapter_weights.is_file():
        raise FileNotFoundError(adapter_weights)
    if not args.convert_script.is_file():
        raise FileNotFoundError(args.convert_script)
    if not args.skip_lora and not args.merge_lora and not args.convert_lora_script.is_file():
        raise FileNotFoundError(args.convert_lora_script)
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.out} is not empty; pass --overwrite")
    args.out.mkdir(parents=True, exist_ok=True)

    import torch

    model = text_model.load_text_model(args.model, device=args.device, quantize=False)
    model.tie_weights()
    embed = model.model.embed_tokens.weight
    if model.lm_head.weight.data_ptr() != embed.data_ptr():
        raise RuntimeError("export model is not weight-tied")

    pristine = base_block_hashes(args.model, slot["ids"][0])
    blocks_before = {
        "before_slot": _sha_raw(embed[:slot["ids"][0]]),
        "after_slot": _sha_raw(embed[slot["ids"][0] + 1:]),
        "slot_id": slot["ids"][0],
    }
    if blocks_before != pristine:
        raise RuntimeError("loaded text model changed native embedding rows")
    with torch.no_grad():
        embed[slot["ids"][0]].copy_(slot["vectors"][0].to(embed.dtype))
    blocks_after = {
        "before_slot": _sha_raw(embed[:slot["ids"][0]]),
        "after_slot": _sha_raw(embed[slot["ids"][0] + 1:]),
        "slot_id": slot["ids"][0],
    }
    if blocks_after != pristine:
        raise RuntimeError("writing row 248077 changed native embedding rows")
    slot_row_sha = _sha_raw(embed[slot["ids"][0]])

    merge_info = None
    if args.merge_lora:
        merge_info = merge_lora_into_model(model, args.adapter)
        blocks_merged = {
            "before_slot": _sha_raw(embed[:slot["ids"][0]]),
            "after_slot": _sha_raw(embed[slot["ids"][0] + 1:]),
            "slot_id": slot["ids"][0],
        }
        if blocks_merged != pristine:
            raise RuntimeError("merging the LoRA changed native embedding rows")
        merge_info["native_rows_still_bit_exact"] = True

    staging = args.out / "base-slot"
    model.save_pretrained(str(staging), safe_serialization=True, max_shard_size="4GB")
    for item in args.tokenizer.iterdir():
        if item.is_file():
            shutil.copy2(item, staging / item.name)
    if text_model.read_json(staging / "config.json").get("vocab_size") != spec.VOCAB_ROWS:
        raise RuntimeError("staged config vocab_size changed")
    text_model.validate_text_checkpoint(staging)

    f16_gguf = args.out / "qwen3.5-4b-p2-clock-f16.gguf"
    run([sys.executable, args.convert_script, staging, "--outfile", f16_gguf,
         "--outtype", "f16"], cwd=spec.REPO_ROOT)

    reports = {}
    if args.quant:
        for embed_type in args.embed_types:
            deploy = args.out / f"qwen3.5-4b-p2-clock-{args.quant}-{embed_type}.gguf"
            # llama-quantize (b9460) stops option parsing at the first positional
            # argument, so the table option must precede model/outfile/type.
            run([args.llama_quantize, "--token-embedding-type", embed_type,
                 f16_gguf, deploy, args.quant], cwd=spec.REPO_ROOT)
            reports[embed_type] = gguf_checks.verify_gguf(
                deploy, slot["vectors"][0], expect_type=embed_type,
                tokenize_exe=args.llama_tokenize if args.llama_tokenize.is_file() else None,
            )
    selection = gguf_checks.choose_table(list(reports.values()), "Q8_0", "Q6_K")

    lora_gguf = None
    if not args.skip_lora and not args.merge_lora:
        lora_gguf = args.out / "qwen3.5-4b-p2-clock-lora-f16.gguf"
        run([sys.executable, args.convert_lora_script, args.adapter,
             "--base", staging, "--outfile", lora_gguf, "--outtype", "f16"],
            cwd=spec.REPO_ROOT)
        if not lora_gguf.is_file():
            raise RuntimeError("LoRA GGUF was not produced")

    selected = selection["selected"]
    manifest = {
        "config": plan["config"],
        "plan": plan,
        "pristine_embedding_block_hashes": pristine,
        "embedding_block_hashes_before_slot_write": blocks_before,
        "embedding_block_hashes_after_slot_write": blocks_after,
        "native_rows_outside_slot_block_bit_exact": pristine == blocks_after,
        "slot_row_sha256": slot_row_sha,
        "gguf": reports,
        "table_selection": selection,
        "lora_merge": merge_info,
        "lora_gguf": {
            "path": lora_gguf.resolve().as_posix(),
            "sha256": spec.sha256_file(lora_gguf),
            "size_bytes": lora_gguf.stat().st_size,
        } if lora_gguf else None,
        "evaluation_layout": {
            "model": (args.out / f"qwen3.5-4b-p2-clock-{args.quant}-{selected}.gguf")
            .resolve().as_posix() if selected else None,
            "adapter": lora_gguf.resolve().as_posix() if lora_gguf else None,
        },
    }
    write_json(args.out / "export-manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    if selected is None:
        raise SystemExit("no table variant passed verification")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_PILOT / "text-base")
    parser.add_argument("--adapter", type=Path,
                        default=spec.DEFAULT_PILOT / "qwen3.5-4b-p2-clock-qlora" / "adapter")
    parser.add_argument("--slots", type=Path,
                        default=spec.DEFAULT_PILOT / "qwen3.5-4b-p2-clock-qlora" / "slot_rows.pt")
    parser.add_argument("--tokenizer", type=Path, default=spec.DEFAULT_OUT / "tokenizer")
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_PILOT / "export")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--embed-types", nargs="+", default=["Q8_0"], choices=("Q8_0", "Q6_K"))
    parser.add_argument("--convert-script", type=Path,
                        default=spec.REPO_ROOT / "vendor/llama.cpp-b9460/convert_hf_to_gguf.py")
    parser.add_argument("--convert-lora-script", type=Path,
                        default=spec.REPO_ROOT / "vendor/llama.cpp-b9460/convert_lora_to_gguf.py")
    parser.add_argument("--llama-quantize", type=Path, default=Path("F:/llamacpp/llama-quantize.exe"))
    parser.add_argument("--llama-tokenize", type=Path, default=Path("F:/llamacpp/llama-tokenize.exe"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--merge-lora", action="store_true",
                        help="fold the PEFT adapter into the bf16 weights before GGUF "
                             "conversion (needed for Qwen3.5 linear-attention adapters)")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
