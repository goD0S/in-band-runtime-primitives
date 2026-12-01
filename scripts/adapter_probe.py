"""Write a synthetic PEFT adapter fixture without loading or updating model weights."""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors import safe_open
from safetensors.torch import save_file

MODULE = "model.layers.3.self_attn.o_proj"
CHECKPOINT_TENSOR = "model.language_model.layers.3.self_attn.o_proj.weight"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mapping = json.loads((args.base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with safe_open(args.base / mapping["weight_map"][CHECKPOINT_TENSOR], framework="pt") as source:
        output_features, input_features = source.get_slice(CHECKPOINT_TENSOR).get_shape()
    args.out.mkdir(parents=True, exist_ok=True)
    config = LoraConfig(r=2, lora_alpha=2, target_modules=[MODULE], task_type="CAUSAL_LM",
                        base_model_name_or_path=str(args.base.resolve()))
    config.save_pretrained(args.out)
    key = "base_model.model." + MODULE
    random = torch.Generator(device="cpu").manual_seed(1126)
    weights = {
        key + ".lora_A.weight": torch.randn(2, input_features, generator=random).mul(0.08),
        key + ".lora_B.weight": torch.randn(output_features, 2, generator=random).mul(0.08),
    }
    save_file(weights, args.out / "adapter_model.safetensors", metadata={"format": "pt"})
    print(json.dumps({"synthetic": True, "trained": False, "module": MODULE,
                      "base_shape": [output_features, input_features]}))


if __name__ == "__main__":
    main()

