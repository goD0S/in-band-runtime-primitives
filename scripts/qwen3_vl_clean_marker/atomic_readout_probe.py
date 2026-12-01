"""Raw probe for the clean-marker visual clock: prompt -> greedy decode -> marker -> injection.

Purpose (Q5 gap from independent acceptance): the 300-run single-turn suite drives the
*text* ``<clock/>`` protocol, and the 120-run closed loop showed 0 atomic calls. This
probe checks the actual chain on three conditions of increasing distance from training:

  A  exact training row (system + image + user text from train.jsonl)
  B  training system prompt + a freshly rendered eval card + training-style user text
  C  the closed-loop condition (same, plus the harness' current-epoch wording)

For each it reports: the tokenizer id of the marker spelling, whether that id appears in
the prompt, the greedy token ids, the decoded text, whether the marker was sampled, and
whether an ``=<ms>`` injection would have fired and parsed.

No result from this file is a headline number; it exists to separate "implementation
defect" from "measured model behaviour".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from peft import PeftModel
from PIL import Image

import phase_c_traffic_eval as traffic
import phase_c1_v2_data as v2data


def load(model_dir: Path, adapter: Path | None):
    processor = traffic.load_processor(model_dir)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16)
    model.eval()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
    return model, processor


def greedy(model, processor, image_path: Path, system_text: str, user_text: str,
           max_new_tokens: int, mark: str):
    img = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": [{"type": "image", "image": img},
                                     {"type": "text", "text": user_text}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[img], padding=True, return_tensors="pt").to(model.device)
    tok = processor.tokenizer
    marker_id = tok.convert_tokens_to_ids(mark)
    prompt_ids = inputs["input_ids"][0].tolist()

    out = model(**inputs, use_cache=True)
    cache_pos = inputs["input_ids"].shape[1]
    past = out.past_key_values
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    sampled, texts, steps, injected = [], [], 0, None
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    while steps < max_new_tokens:
        if next_tok in eos and next_tok != marker_id:
            break
        sampled.append(next_tok)
        texts.append(tok.decode([next_tok], skip_special_tokens=False))
        if next_tok == marker_id and injected is None:
            payload = tok.encode("=1234\n", add_special_tokens=False)
            injected = {"at_step": steps, "payload_ids": payload}
            batch = torch.tensor([[next_tok] + payload], dtype=torch.long, device=model.device)
            positions = torch.arange(cache_pos, cache_pos + batch.shape[1], device=model.device)
            out = model(input_ids=batch, past_key_values=past, cache_position=positions, use_cache=True)
            past = out.past_key_values
            cache_pos += batch.shape[1]
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            texts.append("=1234\n")
            steps += 1
            continue
        batch = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        positions = torch.arange(cache_pos, cache_pos + 1, device=model.device)
        out = model(input_ids=batch, past_key_values=past, cache_position=positions, use_cache=True)
        past = out.past_key_values
        cache_pos += 1
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        steps += 1

    text = "".join(texts)
    return {
        "marker_id": marker_id,
        "marker_in_prompt": marker_id in prompt_ids,
        "prompt_tokens": len(prompt_ids),
        "sampled_ids": sampled,
        "sampled_tokens": len(sampled),
        "marker_sampled": marker_id in sampled,
        "injection": injected,
        "text": text,
        "parsed_action": bool(__import__("re").search(r"(?m)^\s*ACTION (SUBMIT [A-Z0-9]{6}|FETCH)\s*$", text)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path, required=True, help="train.jsonl used for the adapter")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=48)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    mark = v2data.CLOCK_TEXT
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    row = next(r for r in rows if r["payload"])
    model, processor = load(args.model, args.adapter)
    tok = processor.tokenizer
    results = {
        "marker_text": mark,
        "marker_id_tokenizer": tok.convert_tokens_to_ids(mark),
        "clock_id_module": v2data.CLOCK_ID,
        "conditions": {},
    }

    # A: exact training row
    results["conditions"]["A_training_row"] = greedy(
        model, processor, Path(row["image"]), row["system"], row["user"],
        args.max_new_tokens, mark)
    results["conditions"]["A_training_row"]["expected_pre_call"] = row["pre_call"]
    results["conditions"]["A_training_row"]["expected_post_call"] = row["post_call"]

    # B: training system + fresh eval card + training-style user text
    rng_seed = 2026120112
    img_path = args.out / "card_B.png"
    img_path.write_bytes(v2data.render_v2_card("7K3M9Q", 8.5, "PROBE-B", noise_seed=rng_seed))
    results["conditions"]["B_fresh_card"] = greedy(
        model, processor, img_path, v2data.SYSTEM_V2_ATOMIC,
        "Current token card #PROBE-B. Live epoch elapsed_ms is unknown until you check the clock.",
        args.max_new_tokens, mark)

    # C: closed-loop wording
    results["conditions"]["C_closed_loop"] = greedy(
        model, processor, img_path, v2data.SYSTEM_V2_ATOMIC,
        "Current token card #PROBE-C-E0. Live epoch elapsed_ms is unknown until you check the clock.",
        args.max_new_tokens, mark)

    (args.out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in
                          ("marker_in_prompt", "marker_sampled", "parsed_action", "sampled_tokens")}
                      for k, v in results["conditions"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
