"""Stage and load a text-only Qwen3.5-4B checkpoint for the clock pilot.

The released ``F:/AI/metatuned/qwen3.5-4b`` directory is a multimodal
``Qwen3_5ForConditionalGeneration`` checkpoint.  Its text tensors are stored
under ``model.language_model.*``, a vision tower under ``model.visual.*``, and
an optional next-token-prediction block under ``mtp.*``.  The pilot needs only
the text decoder, so this module:

  * validates and stages a standalone ``Qwen3_5ForCausalLM`` directory without
    ever modifying the source checkpoint, and
  * loads that directory with the model class that actually matches it.

Staging copies token tensors exactly (no dtype change, no re-quantization) and
uses the already-verified clock-token tokenizer snapshot for ids/spellings.
Everything is importable without torch so the CPU test suite can plan a stage
without loading the 9 GiB checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_5_clock_token"

from . import spec


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def text_config_payload(config: dict) -> dict:
    """Return a standalone Qwen3_5ForCausalLM config derived from the release."""
    if not config.get("tie_word_embeddings", False):
        raise ValueError("release checkpoint is not weight-tied; the pilot requires a tied table")
    if "text_config" in config:
        text = dict(config["text_config"])
    else:
        text = dict(config)
    if int(text.get("vocab_size", 0)) != spec.VOCAB_ROWS:
        raise ValueError(f"text vocab_size {text.get('vocab_size')} != {spec.VOCAB_ROWS}")
    if int(text.get("hidden_size", 0)) != spec.HIDDEN_SIZE:
        raise ValueError(f"text hidden_size {text.get('hidden_size')} != {spec.HIDDEN_SIZE}")
    if not text.get("tie_word_embeddings", True):
        raise ValueError("text_config is not weight-tied")
    text["architectures"] = [spec.TEXT_ARCH]
    text["model_type"] = spec.TEXT_MODEL_TYPE
    text["tie_word_embeddings"] = True
    # The pilot does not train or export the MTP head.
    text["mtp_num_hidden_layers"] = 0
    text["mtp_use_dedicated_embeddings"] = False
    for key in ("vision_config", "image_token_id", "video_token_id",
                "vision_start_token_id", "vision_end_token_id"):
        text.pop(key, None)
    return text


def _index_weight_map(model_dir: Path) -> tuple[dict[str, str], dict]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        return dict(index["weight_map"]), index
    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"no safetensors index or model.safetensors under {model_dir}")
    # A single-shard file has no weight map; the caller handles this case.
    return {"*": single.name}, {}


def _target_name(source_name: str, tied: bool) -> str | None:
    """Map a released-checkpoint tensor name onto Qwen3_5ForCausalLM naming."""
    if source_name.startswith(("mtp.", "model.mtp.")):
        return None
    if source_name.startswith("model.visual."):
        return None
    if source_name.startswith("model.language_model."):
        return "model." + source_name[len("model.language_model."):]
    if source_name == "lm_head.weight":
        if tied:
            return None
        return source_name
    if source_name.startswith("model."):
        return source_name
    raise ValueError(f"unrecognized checkpoint tensor {source_name!r}")


def tensor_plan(model_dir: Path) -> dict:
    """Plan the text-only tensor copy without opening any tensor payload."""
    config = read_json(model_dir / "config.json")
    text = text_config_payload(config)
    weight_map, index = _index_weight_map(model_dir)
    if "*" in weight_map:
        shards: dict[str, list[str]] = {weight_map["*"]: []}
        # Force a safetensors header read through a light import only when the
        # caller really wants an inventory of a single-shard file.
        try:
            from safetensors import safe_open
            with safe_open(str(model_dir / weight_map["*"]), framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
        except ImportError:  # planning still works for the full release
            keys = []
        shards[weight_map["*"]] = keys
    else:
        shards = {}
        for source_name, filename in weight_map.items():
            shards.setdefault(filename, []).append(source_name)

    tied = bool(text.get("tie_word_embeddings", True))
    remapped: dict[str, str] = {}
    skipped = {"vision": 0, "mtp": 0, "tied_lm_head": 0}
    per_shard = []
    for filename in sorted(shards):
        mapping = {}
        for source_name in sorted(shards[filename]):
            if source_name.startswith("model.visual."):
                skipped["vision"] += 1
                continue
            if source_name.startswith(("mtp.", "model.mtp.")):
                skipped["mtp"] += 1
                continue
            target = _target_name(source_name, tied)
            if target is None:
                skipped["tied_lm_head"] += 1
                continue
            if target in remapped:
                raise ValueError(f"duplicate target tensor {target}")
            remapped[target] = source_name
            mapping[target] = source_name
        if mapping:
            per_shard.append({"source": filename, "keys": mapping})
    if not remapped:
        raise ValueError(f"no text tensors found under {model_dir}")

    layers = text.get("num_hidden_layers")
    if layers != spec.NUM_HIDDEN_LAYERS:
        raise ValueError(f"unexpected num_hidden_layers {layers}")
    required = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        *(f"model.layers.{index}.input_layernorm.weight" for index in range(layers)),
        *(f"model.layers.{index}.post_attention_layernorm.weight" for index in range(layers)),
    }
    missing = sorted(required - set(remapped))
    if missing:
        raise ValueError(f"text checkpoint is missing {missing[:6]} ({len(missing)} total)")
    if tuple(text.get("layer_types", ())) and len(text["layer_types"]) != layers:
        raise ValueError("layer_types length does not match num_hidden_layers")
    if layers != spec.NUM_HIDDEN_LAYERS:
        raise ValueError("unexpected text layer count")

    return {
        "source": model_dir.resolve().as_posix(),
        "text_config": text,
        "tied": tied,
        "shards": per_shard,
        "tensor_count": len(remapped),
        "source_index_total_size": index.get("metadata", {}).get("total_size"),
        "skipped": skipped,
        "embedding_shape": [
            int(text["vocab_size"]),
            int(text["hidden_size"]),
        ],
    }


def _copy_tokenizer(tokenizer_dir: Path, out_dir: Path) -> dict:
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(tokenizer_dir)
    copied = {}
    for item in sorted(tokenizer_dir.iterdir()):
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)
            copied[item.name] = spec.sha256_file(item)
    if "tokenizer.json" not in copied:
        raise FileNotFoundError(f"{tokenizer_dir} has no tokenizer.json")
    return {"dir": tokenizer_dir.resolve().as_posix(), "files": copied}


def stage_text_checkpoint(source: Path, out: Path, tokenizer_dir: Path,
                          overwrite: bool = False) -> dict:
    """Write a standalone text-only checkpoint; return its manifest."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    plan = tensor_plan(source)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    shard_names = [f"model-{index + 1:05d}-of-{len(plan['shards']):05d}.safetensors"
                   for index in range(len(plan["shards"]))]
    weight_map: dict[str, str] = {}
    total_size = 0
    for shard, filename in zip(plan["shards"], shard_names):
        destination = out / filename
        tensors = {}
        with safe_open(str(source / shard["source"]), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for target, source_name in shard["keys"].items():
                if source_name not in available:
                    raise KeyError(f"{source_name} missing from {shard['source']}")
                tensor = handle.get_tensor(source_name)
                if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    raise TypeError(f"{source_name} has unexpected dtype {tensor.dtype}")
                tensors[target] = tensor
                weight_map[target] = filename
                total_size += tensor.numel() * tensor.element_size()
        if not tensors:
            continue
        save_file(tensors, str(destination), metadata={"format": "pt"})
        del tensors
    if not weight_map:
        raise RuntimeError("staging produced no text tensors")
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(weight_map.items())),
    }
    write_json(out / "model.safetensors.index.json", index)
    write_json(out / "config.json", plan["text_config"])

    source_config = read_json(source / "config.json")
    tokenizer_record = _copy_tokenizer(tokenizer_dir, out)
    manifest = {
        "version": "qwen3.5-4b-text-only-stage-v1",
        "source": source.resolve().as_posix(),
        "source_config_sha256": spec.sha256_file(source / "config.json"),
        "tokenizer": tokenizer_record,
        "text_config": plan["text_config"],
        "tensor_count": plan["tensor_count"],
        "skipped": plan["skipped"],
        "weight_map": dict(sorted(weight_map.items())),
        "source_was_multimodal": "vision_config" in source_config,
        "total_size": total_size,
        "embedding_shape": plan["embedding_shape"],
        "tied": True,
    }
    write_json(out / "text-stage.json", manifest)
    validation = validate_text_checkpoint(out)
    manifest["validation"] = validation
    write_json(out / "text-stage.json", manifest)
    return manifest


def validate_text_checkpoint(model_dir: Path) -> dict:
    """Validate config/index/tokenizer without loading any weight tensor."""
    config_path = model_dir / "config.json"
    index_path = model_dir / "model.safetensors.index.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = read_json(config_path)
    if config.get("architectures") != [spec.TEXT_ARCH]:
        raise ValueError(f"{model_dir} is not a {spec.TEXT_ARCH} checkpoint")
    if config.get("model_type") != spec.TEXT_MODEL_TYPE:
        raise ValueError(f"unexpected model_type {config.get('model_type')!r}")
    if not config.get("tie_word_embeddings", False):
        raise ValueError("text checkpoint is not weight-tied")
    if int(config.get("vocab_size", 0)) != spec.VOCAB_ROWS:
        raise ValueError(f"vocab_size {config.get('vocab_size')} != {spec.VOCAB_ROWS}")
    if int(config.get("hidden_size", 0)) != spec.HIDDEN_SIZE:
        raise ValueError(f"hidden_size {config.get('hidden_size')} != {spec.HIDDEN_SIZE}")
    layers = int(config.get("num_hidden_layers", 0))
    if layers != spec.NUM_HIDDEN_LAYERS:
        raise ValueError(f"num_hidden_layers {layers} != {spec.NUM_HIDDEN_LAYERS}")
    if int(config.get("mtp_num_hidden_layers", 0)) != 0:
        raise ValueError("text checkpoint still requests MTP tensors")

    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    index = read_json(index_path)
    weight_map = index.get("weight_map", {})
    names = set(weight_map)
    forbidden = [name for name in names
                 if name.startswith("model.visual.") or name.startswith("mtp.")
                 or name == "lm_head.weight"]
    if forbidden:
        raise ValueError(f"text checkpoint contains non-text tensors: {forbidden[:4]}")
    required = {
        "model.embed_tokens.weight", "model.norm.weight",
        *(f"model.layers.{index}.input_layernorm.weight" for index in range(layers)),
        *(f"model.layers.{index}.post_attention_layernorm.weight" for index in range(layers)),
    }
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"text checkpoint is missing {missing[:4]}")
    if not any(name.endswith("mlp.down_proj.weight") for name in names):
        raise ValueError("text checkpoint has no MLP tensors")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if len(tokenizer) != spec.TOKENIZER_ROWS + 1:
        raise ValueError(f"tokenizer length {len(tokenizer)} != {spec.TOKENIZER_ROWS + 1}")
    if tokenizer.encode(spec.CLOCK_SPELLING, add_special_tokens=False) != [spec.CLOCK_ID]:
        raise ValueError("tokenizer does not encode the clock spelling as one id")
    if tokenizer.decode([spec.CLOCK_ID]) != spec.CLOCK_SPELLING:
        raise ValueError("tokenizer does not decode the clock id to its spelling")
    for token, expected in spec.NATIVE_TOKENS:
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError(f"native token {token} moved from {expected}")
    return {
        "architectures": config["architectures"],
        "vocab_rows": int(config["vocab_size"]),
        "hidden_size": int(config["hidden_size"]),
        "layers": layers,
        "full_attention_layers": int(config.get("layer_types", []).count("full_attention")),
        "linear_attention_layers": int(config.get("layer_types", []).count("linear_attention")),
        "tensor_count": len(names),
        "tokenizer_length": len(tokenizer),
        "clock_id": spec.CLOCK_ID,
        "clock_spelling": spec.CLOCK_SPELLING,
        "tied": True,
    }


def load_text_model(model_dir: Path, device: str = "cuda:0", quantize: bool = True,
                    local_files_only: bool = True):
    """Load the staged text checkpoint with the Qwen3.5 causal-LM class."""
    import torch
    from transformers import Qwen3_5ForCausalLM

    validate_text_checkpoint(model_dir)
    device_target = "cpu" if device == "cpu" else int(device.split(":")[-1])
    kwargs = {
        "device_map": {"": device_target},
        "local_files_only": local_files_only,
        "output_loading_info": True,
    }
    if quantize:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    try:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, **kwargs)
    except TypeError:
        model, loading = Qwen3_5ForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, **kwargs)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        missing = [key for key in loading.get("missing_keys") or [] if key != "lm_head.weight"]
        if missing or loading.get("mismatched_keys"):
            raise RuntimeError(
                f"incomplete text load: missing={missing[:4]}, "
                f"mismatched={(loading.get('mismatched_keys') or [])[:4]}")
    unexpected = loading.get("unexpected_keys") or []
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:4]}")
    model.config.use_cache = False
    model.tie_weights()
    embed = model.model.embed_tokens
    if model.lm_head.weight.data_ptr() != embed.weight.data_ptr():
        raise RuntimeError("embed_tokens and lm_head are not tied after loading")
    if tuple(embed.weight.shape) != (spec.VOCAB_ROWS, spec.HIDDEN_SIZE):
        raise RuntimeError(f"unexpected embedding shape {tuple(embed.weight.shape)}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print the text-only tensor plan")
    plan.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    stage = sub.add_parser("stage", help="write the text-only checkpoint")
    stage.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    stage.add_argument("--tokenizer", type=Path, default=spec.DEFAULT_OUT / "tokenizer")
    stage.add_argument("--out", type=Path, default=spec.DEFAULT_PILOT / "text-base")
    stage.add_argument("--overwrite", action="store_true")
    validate = sub.add_parser("validate", help="validate a staged text checkpoint")
    validate.add_argument("--model", type=Path, default=spec.DEFAULT_PILOT / "text-base")
    args = parser.parse_args()
    if args.command == "plan":
        result = tensor_plan(args.model)
        result.pop("text_config", None)
        print(json.dumps(result, indent=2))
    elif args.command == "stage":
        print(json.dumps(stage_text_checkpoint(args.model, args.out, args.tokenizer,
                                               overwrite=args.overwrite), indent=2))
    else:
        print(json.dumps(validate_text_checkpoint(args.model), indent=2))


if __name__ == "__main__":
    main()
