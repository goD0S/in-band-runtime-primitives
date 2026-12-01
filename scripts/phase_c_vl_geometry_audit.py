"""Audit special control-token embedding geometry in Qwen3-VL-4B-Instruct vs text-only Qwen3-4B-Instruct-2507.

Runs strictly on CPU (reads embed_tokens / lm_head directly from safetensors) so it can be verified
without GPU contention. Directly tests the hypothesis that multimodal pretraining populates vision
special tokens (151648-151656) that remained collapsed dead vectors in text-only Qwen3-4B.
"""
import argparse
import json
from pathlib import Path
from safetensors import safe_open
import torch
from transformers import AutoTokenizer

TOKENS_TO_CHECK = [
    151648, 151649, 151650, 151651,  # box/quad tokens (dead in text-only Qwen3-4B)
    151652, 151653, 151654, 151655, 151656,  # vision_start/end/pad/image_pad/video_pad
    151659, 151660, 151661, 151664,  # FIM tokens used in P1-v2/P2-v2/P3
]


def load_embed_matrix(model_dir):
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    key = None
    for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "lm_head.weight"):
        if cand in wm:
            key = cand
            break
    if key is None:
        raise KeyError(f"Could not find embed_tokens weight in {idx_path}")
    shard = Path(model_dir) / wm[key]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        W = f.get_tensor(key).float()
    return key, W


def inspect_model(name, model_dir):
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    key, W = load_embed_matrix(model_dir)
    norms = torch.linalg.norm(W, dim=1, keepdim=True).clamp(min=1e-12)
    Wn = W / norms

    rows = {}
    for tid in TOKENS_TO_CHECK:
        if tid >= W.shape[0]:
            continue
        v = Wn[tid]
        cos_all = Wn @ v
        cos_all[tid] = -2.0
        max_cos, argmax_id = torch.max(cos_all, dim=0)
        near_dup = int((cos_all > 0.999).sum().item())
        rows[str(tid)] = {
            "text": tok.convert_ids_to_tokens(tid),
            "l2_norm": round(float(norms[tid].item()), 6),
            "max_cos_other": round(float(max_cos.item()), 6),
            "nearest_id": int(argmax_id.item()),
            "nearest_text": tok.convert_ids_to_tokens(int(argmax_id.item())),
            "near_duplicate_count_gt_0999": near_dup,
        }

    # Pairwise cosine matrix for 151648..151651
    sub = Wn[[151648, 151649, 151650, 151651]]
    pw = (sub @ sub.T).tolist()
    pw_round = [[round(x, 6) for x in r] for r in pw]
    return {
        "name": name,
        "model_dir": str(model_dir),
        "weight_key": key,
        "vocab_shape": list(W.shape),
        "tokens": rows,
        "pairwise_cos_151648_151651": pw_round,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-model", type=Path, default=Path("F:/AI/metatuned/qwen3-4b-instruct-2507"))
    parser.add_argument("--vl-model", type=Path, default=Path("F:/AI/metatuned/qwen3-vl-4b-instruct"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/research/qwen3-vl-4b/token-geometry-comparison.json"))
    args = parser.parse_args()

    res = {
        "qwen3_4b_text": inspect_model("Qwen3-4B-Instruct-2507", args.text_model),
        "qwen3_vl_4b": inspect_model("Qwen3-VL-4B-Instruct", args.vl_model),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
