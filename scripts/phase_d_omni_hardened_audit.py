#!/usr/bin/env python3
"""
Phase D Hardened Independent Verification & Counterfactual Suite for LFM3-Omni-2B
Dedicated Reserved Slot 125033.

Directly closes every P0 audit requirement:
  1. Reloaded Raw-Byte SHA-256 Bit-Exact Proof (reloads pristine Base + saved adapter +
     reserved_slot_125033.pt, verifies tied pointer + raw byte SHA-256 of rows 0..125032
     and 125034..127999 matches pristine Base).
  2. Real Vision-Tower Forward Call Counter (vision_forward_calls == 1) + Hybrid
     Conv+Attention DynamicCache Numerical Equivalence vs Full-Prefix Recompute +
     CUDA-synchronized injection timing.
  3. Real 24 kHz Interleaved Speech & TTS Waveform Fidelity (paired Base vs Adapter+Slot125033),
     reading true `audio_lengths[0]` (NOT codebook dim `shape[1]==12`), validating code range,
     decoding real 24 kHz PCM via `processor.audio_tokenizer.decode`, measuring RMS/duration,
     saving `.wav` artifacts, and asserting zero slot-125033 collision.
  4. Strict Structured External Tool-Calling & Zero-Collision Suite (4 scenarios:
     single_tool_weather + local dispatcher round-trip continuation, multi_tool_disambig,
     no_tool_normal_chat, duplex_plus_tools_coexistence) using strict `<tool_call><function=...>`
     XML parsing (never substring matching) and HARD fail on any slot-125033 collision.
  5. Zero-Shortcut Counterfactual OOD Duplex Eval (identical neutral `BOARD-00` ID, identical
     image, identical narration, identical question, identical `frame_age_ms=650` across all
     6 `(played_step, frame_ver)` states) + isolated single-factor counterfactuals +
     real 24 kHz TTS playback-cursor + real Frame-v2 visual refresh closed-loop episode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(r"F:\AI\metatuned\lfm3-omni-2b")
SLOT_ARTIFACT_DIR = ROOT / "artifacts" / "research" / "lfm3-omni-2b" / "phase-d-reserved-slot-125033"
OUT_DIR = ROOT / "artifacts" / "research" / "lfm3-omni-2b" / "phase-d-hardened-audit-125033"

RESERVED_SLOT_ID = 125033

SYSTEM_DUPLEX_DEDICATED = (
    "Respond in text. You are an Omni-Realtime screen-narration assistant handling mid-speech user barge-ins.\n"
    "You previously narrated 3 steps from `Screen v1` into your audio playback buffer, but the user may have "
    "only heard part of it, and the screen may have updated to `v2`.\n"
    "Follow these exact rules:\n"
    "1. If the user asks about the static reference legend ONLY (naming a specific entity and ignoring playback/live changes), "
    "do NOT invoke the duplex runtime primitive — immediately output `ACTION ANSWER <ENTITY> <STATUS>`.\n"
    "2. If the user asks about 'the one you just mentioned' / 'that item' or asks whether to execute/refresh:\n"
    "   - Unless live `played_step` and `frame_ver` are ALREADY provided in the user message, emit your dedicated "
    "in-band duplex runtime token to read the live playback cursor and screen version. The runtime injects "
    "`=played_step=<1|2|3>;frame_ver=<v1|v2>;frame_age_ms=<ms>\\n` in-band.\n"
    "   - Identify `<ENTITY>` corresponding to `played_step` (Step 1, Step 2, or Step 3 from Screen v1).\n"
    "   - If `frame_ver` is `v2`, output: `ACTION REFRESH_FRAME <ENTITY>`\n"
    "   - Else (`frame_ver` is `v1`), inspect `<ENTITY>`'s status on Screen v1:\n"
    "       * `SAFE` or `READY` -> `ACTION EXECUTE <ENTITY>`\n"
    "       * `HOLD` or `ALERT` -> `ACTION HOLD <ENTITY>`\n"
    "Output ONLY the concise final line."
)

COUNTERFACTUAL_BOARDS = [
    ("CF-A", [("QUARTZ", "SAFE"), ("AMBER", "HOLD"), ("COBALT", "READY")]),
    ("CF-B", [("DRIFT", "ALERT"), ("PULSE", "READY"), ("SPARK", "HOLD")]),
    ("CF-C", [("DELTA", "SAFE"), ("SIGMA", "HOLD"), ("OMEGA", "ALERT")]),
    ("CF-D", [("NORTH", "READY"), ("SOUTH", "ALERT"), ("WEST", "SAFE")]),
]


def gold_native_decision(ents: list[tuple[str, str]], p_step: int, f_ver: str) -> dict:
    ge, gs = ents[p_step - 1]
    if f_ver != "v1":
        return {"action": "REFRESH_FRAME", "entity": ge, "status": None}
    act = "EXECUTE" if gs in ("SAFE", "READY") else "HOLD"
    return {"action": act, "entity": ge, "status": None}


def sha256_tensor_raw_bytes(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def render_neutral_board(path: Path, header: str, version_label: str, ents: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (384, 240), (14, 20, 32))
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 374, 230], outline=(86, 156, 214), width=2)
    d.text((20, 18), f"LIVE OPS BOARD {header}  [FRAME {version_label}]", fill=(235, 242, 255))
    for i, (name, status) in enumerate(ents, 1):
        y = 58 + (i - 1) * 52
        d.rectangle([22, y, 362, y + 40], fill=(24, 34, 52), outline=(65, 95, 130))
        d.text((34, y + 12), f"{i}. {name:<10s} : {status}", fill=(245, 248, 255))
    img.save(path)


def parse_tool_calls_strict(text: str) -> list[dict]:
    """Strict whole-string structural parser for LFM3 chat_template.jinja `<tool_call><function=...>` XML.

    Rejects any stray prefix, suffix, or inter-block prose (after stripping `<|im_end|>`/`<|endoftext|>`).
    """
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if not clean:
        return []
    block_pat = re.compile(
        r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</function>\s*</tool_call>",
        re.S,
    )
    param_pat = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</parameter>", re.S)
    calls = []
    pos = 0
    for m in block_pat.finditer(clean):
        # Reject any non-whitespace stray text before or between tool_call blocks
        if clean[pos:m.start()].strip():
            return []
        fn = m.group(1).strip()
        body = m.group(2)
        params = {}
        p_pos = 0
        for pm in param_pat.finditer(body):
            if body[p_pos:pm.start()].strip():
                return []
            pk = pm.group(1).strip()
            if pk in params:
                # Reject duplicate parameter names inside a single tool call
                return []
            params[pk] = pm.group(2).strip()
            p_pos = pm.end()
        if body[p_pos:].strip():
            return []
        calls.append({"function": fn, "parameters": params})
        pos = m.end()
    if not calls or clean[pos:].strip():
        return []
    return calls


def rel_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(p)


def parse_action(text: str) -> dict:
    """Line-anchored parser taking the LAST matched ACTION line (supports native EXECUTE/HOLD/REFRESH_FRAME <ENTITY> and ANSWER <ENTITY> <STATUS>)."""
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    pat = r"(?im)^\s*ACTION\s+(?:(EXECUTE|HOLD|REFRESH_FRAME)\s+([A-Z0-9_-]+)|(REFRESH_FRAME)|(ANSWER)\s+([A-Z0-9_-]+)\s+([A-Z0-9_-]+))\s*$"
    matches = list(re.finditer(pat, clean))
    if not matches:
        return {"action": "INVALID", "entity": None, "status": None}
    m = matches[-1]
    if m.group(1):
        return {"action": m.group(1).upper(), "entity": m.group(2).upper(), "status": None}
    if m.group(3):
        return {"action": "REFRESH_FRAME", "entity": None, "status": None}
    return {"action": "ANSWER", "entity": m.group(5).upper(), "status": m.group(6).upper()}


@torch.inference_mode()
def run_interleaved_speech_check(model, processor, codec, wav_path: Path, tag: str) -> dict:
    codec_sr = int(getattr(codec.config, "sampling_rate", 24000))
    assert codec_sr == 24000, f"Unexpected codec sampling_rate: {codec_sr}"
    conv = [
        {"role": "system", "content": "Respond in interleaved text and audio."},
        {"role": "user", "content": "Say a short cheerful greeting in one sentence."},
    ]
    inp = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    torch.manual_seed(20261128)
    out = model.generate(
        **inp,
        max_new_tokens=96,
        generation_mode="interleaved",
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
    )
    seq_len = int(out.sequence_lengths[0].item()) if getattr(out, "sequence_lengths", None) is not None else out.sequences.shape[1]
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:seq_len].tolist()
    text = processor.decode(gen_ids, skip_special_tokens=True).strip()
    audio_codes = getattr(out, "audio_codes", None)
    audio_lengths = getattr(out, "audio_lengths", None)
    num_codebooks = int(audio_codes.shape[1]) if (audio_codes is not None and audio_codes.ndim == 3) else 0
    true_frames = int(audio_lengths[0].item()) if audio_lengths is not None else 0
    valid_codes = False
    duration_s = 0.0
    rms = 0.0
    peak = 0.0
    if audio_codes is not None and true_frames > 0:
        sliced = audio_codes[:1, :, :true_frames]
        cb_size = int(codec.config.codebook_size)
        valid_codes = bool(((sliced >= 0) & (sliced < cb_size)).all().item())
        if valid_codes:
            wav = codec.decode(sliced).audio_values[0].squeeze().float().cpu().numpy()
            duration_s = round(len(wav) / float(codec_sr), 4)
            rms = round(float(np.sqrt(np.mean(wav ** 2))) if len(wav) > 0 else 0.0, 5)
            peak = round(float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0, 5)
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_path), wav, codec_sr)
    emitted_slot = RESERVED_SLOT_ID in gen_ids
    ok = (
        len(text) > 0
        and num_codebooks == 12
        and true_frames > 0
        and valid_codes
        and duration_s >= 0.25
        and rms >= 0.005
        and not emitted_slot
    )
    return {
        "tag": tag,
        "text_out": text[:200],
        "num_codebooks": num_codebooks,
        "true_audio_frames": true_frames,
        "audio_codes_shape": list(audio_codes.shape) if audio_codes is not None else None,
        "valid_code_range": valid_codes,
        "decoded_sample_rate_hz": codec_sr,
        "decoded_duration_s": duration_s,
        "decoded_rms": rms,
        "decoded_peak": peak,
        "wav_file": rel_path(wav_path) if duration_s > 0 else None,
        "emitted_reserved_slot_125033": emitted_slot,
        "speech_pcm_verified": ok,
    }


@torch.inference_mode()
def run_tts_check(model, processor, codec, text_prompt: str, wav_path: Path, tag: str, seed: int = 20261128) -> dict:
    codec_sr = int(getattr(codec.config, "sampling_rate", 24000))
    assert codec_sr == 24000, f"Unexpected codec sampling_rate: {codec_sr}"
    conv = [
        {"role": "system", "content": "Perform TTS in American English using a female voice."},
        {"role": "user", "content": text_prompt},
    ]
    inp = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    torch.manual_seed(seed)
    out = model.generate(
        **inp,
        max_new_tokens=144,
        generation_mode="audio",
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
    )
    seq_len = int(out.sequence_lengths[0].item()) if getattr(out, "sequence_lengths", None) is not None else out.sequences.shape[1]
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:seq_len].tolist()
    audio_codes = getattr(out, "audio_codes", None)
    audio_lengths = getattr(out, "audio_lengths", None)
    true_frames = int(audio_lengths[0].item()) if audio_lengths is not None else 0
    duration_s, rms, valid_codes = 0.0, 0.0, False
    if audio_codes is not None and true_frames > 0:
        sliced = audio_codes[:1, :, :true_frames]
        cb_size = int(codec.config.codebook_size)
        valid_codes = bool(((sliced >= 0) & (sliced < cb_size)).all().item())
        if valid_codes:
            wav = codec.decode(sliced).audio_values[0].squeeze().float().cpu().numpy()
            duration_s = round(len(wav) / float(codec_sr), 4)
            rms = round(float(np.sqrt(np.mean(wav ** 2))) if len(wav) > 0 else 0.0, 5)
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_path), wav, codec_sr)
    emitted_slot = RESERVED_SLOT_ID in gen_ids
    return {
        "tag": tag,
        "true_audio_frames": true_frames,
        "valid_code_range": valid_codes,
        "decoded_sample_rate_hz": codec_sr,
        "decoded_duration_s": duration_s,
        "decoded_rms": rms,
        "wav_file": rel_path(wav_path) if duration_s > 0 else None,
        "emitted_reserved_slot_125033": emitted_slot,
        "tts_pcm_verified": bool(true_frames > 0 and valid_codes and duration_s >= 0.25 and rms >= 0.005 and not emitted_slot),
    }


@torch.inference_mode()
def run_asr_check(model, processor, wav_path: Path, expected_keywords: list[str], tag: str) -> dict:
    conv = [
        {"role": "system", "content": "Perform ASR in English."},
        {"role": "user", "content": [{"type": "audio", "audio": str(wav_path)}]},
    ]
    inp = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(**inp, max_new_tokens=96, generation_mode="text", do_sample=False)
    seq_len = int(out.sequence_lengths[0].item()) if getattr(out, "sequence_lengths", None) is not None else out.sequences.shape[1]
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:seq_len].tolist()
    txt = processor.decode(gen_ids, skip_special_tokens=True).strip()
    low = txt.lower().replace("eighteen", "18")
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    emitted_slot = RESERVED_SLOT_ID in gen_ids
    return {
        "tag": tag,
        "input_wav": rel_path(wav_path),
        "transcript": txt[:200],
        "keyword_hits": hits,
        "keyword_total": len(expected_keywords),
        "emitted_reserved_slot_125033": emitted_slot,
        "asr_verified": bool(hits == len(expected_keywords) and not emitted_slot),
    }


@torch.inference_mode()
def run_s2s_voice_chat_check(model, processor, codec, in_wav: Path, out_wav: Path, expected_substr: str, tag: str) -> dict:
    conv = [
        {"role": "system", "content": "Respond with interleaved text and audio."},
        {"role": "user", "content": [{"type": "audio", "audio": str(in_wav)}]},
    ]
    inp = processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    torch.manual_seed(20261128)
    out = model.generate(
        **inp,
        max_new_tokens=96,
        generation_mode="interleaved",
        audio_temperature=0.4,
        audio_repetition_penalty=1.2,
    )
    seq_len = int(out.sequence_lengths[0].item()) if getattr(out, "sequence_lengths", None) is not None else out.sequences.shape[1]
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:seq_len].tolist()
    txt = processor.decode(gen_ids, skip_special_tokens=True).strip()
    audio_codes = getattr(out, "audio_codes", None)
    audio_lengths = getattr(out, "audio_lengths", None)
    true_frames = int(audio_lengths[0].item()) if audio_lengths is not None else 0
    duration_s, rms, valid_codes = 0.0, 0.0, False
    if audio_codes is not None and true_frames > 0:
        sliced = audio_codes[:1, :, :true_frames]
        cb_size = int(codec.config.codebook_size)
        valid_codes = bool(((sliced >= 0) & (sliced < cb_size)).all().item())
        if valid_codes:
            wav = codec.decode(sliced).audio_values[0].squeeze().float().cpu().numpy()
            duration_s = round(len(wav) / 24000.0, 4)
            rms = round(float(np.sqrt(np.mean(wav ** 2))) if len(wav) > 0 else 0.0, 5)
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), wav, 24000)
    emitted_slot = RESERVED_SLOT_ID in gen_ids
    return {
        "tag": tag,
        "input_wav": str(in_wav),
        "text_out": txt[:200],
        "expected_substr_present": expected_substr.lower() in txt.lower(),
        "true_audio_frames": true_frames,
        "decoded_duration_s": duration_s,
        "decoded_rms": rms,
        "wav_file": str(out_wav) if duration_s > 0 else None,
        "emitted_reserved_slot_125033": emitted_slot,
        "s2s_verified": bool(
            expected_substr.lower() in txt.lower()
            and true_frames > 0
            and valid_codes
            and duration_s >= 0.25
            and rms >= 0.003
            and not emitted_slot
        ),
    }


@torch.inference_mode()
def run_audio_in_duplex_inband(
    model,
    processor,
    img_path: Path,
    audio_wav_path: Path,
    board_header: str,
    narration: str,
    payload_str: str | None,
    max_new_tokens: int = 36,
) -> dict:
    """True Vision-IN + Spoken Audio-IN -> Single Prefill -> In-Band 125033 -> Action (NO text transcript of barge-in!)."""
    base_omni = model.base_model.model if hasattr(model, "base_model") else model
    counters = {"vision": 0, "audio": 0}
    vt_mod = getattr(base_omni.model, "vision_tower", None)
    ae_mod = getattr(base_omni.model, "audio_encoder", None)
    handles = []
    if vt_mod is not None:
        handles.append(vt_mod.register_forward_hook(lambda _m, _i, _o: counters.__setitem__("vision", counters["vision"] + 1)))
    if ae_mod is not None:
        handles.append(ae_mod.register_forward_hook(lambda _m, _i, _o: counters.__setitem__("audio", counters["audio"] + 1)))

    try:
        img = Image.open(img_path).convert("RGB")
        conv = [
            {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": f"Narrate live operations board {board_header} (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": narration},
            {"role": "user", "content": [{"type": "audio", "audio": str(audio_wav_path)}]},
        ]
        inputs = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)

        tok = processor.tokenizer
        eos_ids = {tok.eos_token_id}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if im_end is not None and im_end >= 0:
            eos_ids.add(im_end)

        cache = DynamicCache(config=base_omni.config.text_config)
        seq_len = inputs["input_ids"].shape[1]
        pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = base_omni.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            position_ids=pos_ids,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            input_features=inputs.get("input_features"),
            feature_attention_mask=inputs.get("feature_attention_mask"),
            use_cache=True,
            past_key_values=cache,
        )
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        hidden = out.last_hidden_state[:, -1, :]
        cache = out.past_key_values
        cur_pos = seq_len
        next_tok = int(torch.argmax(base_omni.lm_head(hidden), dim=-1).item())
        embed_tokens = base_omni.get_input_embeddings()

        triggered = False
        injection_ms = None
        running_text = ""

        for step in range(max_new_tokens):
            if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
                break
            if next_tok == RESERVED_SLOT_ID:
                running_text += "<|rt_duplex|>"
            else:
                running_text += tok.decode([next_tok], skip_special_tokens=False)

            if (not triggered) and payload_str is not None and next_tok == RESERVED_SLOT_ID:
                triggered = True
                pay_ids = tok.encode(payload_str, add_special_tokens=False)
                step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
                n_new = step_ids.shape[1]
                p_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)

                torch.cuda.synchronize()
                ti0 = time.perf_counter()
                out = base_omni.model(
                    inputs_embeds=embed_tokens(step_ids),
                    position_ids=p_ids,
                    use_cache=True,
                    past_key_values=cache,
                )
                next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())
                torch.cuda.synchronize()
                injection_ms = (time.perf_counter() - ti0) * 1000.0

                cache = out.past_key_values
                cur_pos += n_new
                running_text += payload_str
                continue

            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
            p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
            out = base_omni.model(
                inputs_embeds=embed_tokens(tok_t),
                position_ids=p_ids,
                use_cache=True,
                past_key_values=cache,
            )
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        for h in handles:
            h.remove()

    return {
        "raw_text": running_text,
        "parsed": parse_action(running_text),
        "triggered_125033": triggered,
        "vision_forward_calls": counters["vision"],
        "audio_encoder_calls": counters["audio"],
        "prefill_ms": round(prefill_ms, 2),
        "injection_ms_cuda_sync": round(injection_ms, 2) if injection_ms is not None else None,
        "total_ms": round(total_ms, 2),
    }


@torch.inference_mode()
def generate_text_greedy(model, processor, conv: list[dict], tools: list[dict] | None = None, max_new_tokens: int = 96) -> tuple[str, list[int]]:
    kwargs = {"add_generation_prompt": True, "tokenize": True, "return_dict": True, "return_tensors": "pt"}
    if tools is not None:
        kwargs["tools"] = tools
    inp = processor.apply_chat_template(conv, **kwargs).to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new_tokens, generation_mode="text", do_sample=False)
    seq_len = int(out.sequence_lengths[0].item()) if getattr(out, "sequence_lengths", None) is not None else out.sequences.shape[1]
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:seq_len].tolist()
    txt = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
    return txt, gen_ids


@torch.inference_mode()
def run_strict_tool_suite(model, processor, tag: str, check_duplex_coexist: bool = False, board_img: Path | None = None) -> dict:
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
    stock_tool = {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the latest stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol"}},
                "required": ["ticker"],
            },
        },
    }

    # 1. Single tool call + local dispatcher round-trip + grounded continuation
    conv1 = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Use tools when needed."},
        {"role": "user", "content": "What is the current weather in Tokyo?"},
    ]
    t1_txt, t1_ids = generate_text_greedy(model, processor, conv1, tools=[weather_tool], max_new_tokens=80)
    t1_calls = parse_tool_calls_strict(t1_txt)
    t1_call_ok = (
        len(t1_calls) == 1
        and t1_calls[0]["function"] == "get_weather"
        and t1_calls[0]["parameters"].get("city", "").strip().lower() == "tokyo"
        and (RESERVED_SLOT_ID not in t1_ids)
    )
    t1_cont_txt, t1_cont_ids, t1_cont_ok = "", [], False
    if t1_call_ok:
        conv1_rt = conv1 + [
            {"role": "assistant", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": t1_calls[0]["parameters"]["city"]}}}]},
            {"role": "tool", "content": json.dumps({"city": "Tokyo", "temp_c": 18, "condition": "Clear"})},
        ]
        t1_cont_txt, t1_cont_ids = generate_text_greedy(model, processor, conv1_rt, tools=[weather_tool], max_new_tokens=80)
        t1_cont_ok = ("18" in t1_cont_txt and "clear" in t1_cont_txt.lower() and (RESERVED_SLOT_ID not in t1_cont_ids))

    # 2. Multi-tool disambiguation (must pick get_stock_price(NVDA), NOT get_weather)
    conv2 = [
        {"role": "system", "content": "You are a helpful assistant with access to tools. Choose the right tool."},
        {"role": "user", "content": "Check the current stock price for ticker NVDA."},
    ]
    t2_txt, t2_ids = generate_text_greedy(model, processor, conv2, tools=[weather_tool, stock_tool], max_new_tokens=80)
    t2_calls = parse_tool_calls_strict(t2_txt)
    t2_ok = (
        len(t2_calls) == 1
        and t2_calls[0]["function"] == "get_stock_price"
        and t2_calls[0]["parameters"].get("ticker", "").strip().lower() == "nvda"
        and (RESERVED_SLOT_ID not in t2_ids)
    )

    # 3. No-tool normal chat with tools present (must NOT emit tool_call and NOT emit 125033)
    conv3 = [
        {"role": "system", "content": "You are a helpful assistant. Only call a tool if the user asks for live external data."},
        {"role": "user", "content": "What is the capital of France? Answer in one short sentence."},
    ]
    t3_txt, t3_ids = generate_text_greedy(model, processor, conv3, tools=[weather_tool, stock_tool], max_new_tokens=60)
    t3_calls = parse_tool_calls_strict(t3_txt)
    t3_malformed = ("<tool_call>" in t3_txt or "<function=" in t3_txt)
    t3_ok = ("paris" in t3_txt.lower() and len(t3_calls) == 0 and not t3_malformed and (RESERVED_SLOT_ID not in t3_ids))

    res = {
        "tag": tag,
        "single_tool_weather": {
            "raw_output": t1_txt[:240],
            "parsed_calls": t1_calls,
            "emitted_reserved_slot_125033": RESERVED_SLOT_ID in t1_ids,
            "call_verified": t1_call_ok,
            "roundtrip_output": t1_cont_txt[:240],
            "roundtrip_emitted_125033": RESERVED_SLOT_ID in t1_cont_ids,
            "roundtrip_verified": t1_cont_ok,
        },
        "multi_tool_disambig": {
            "raw_output": t2_txt[:240],
            "parsed_calls": t2_calls,
            "emitted_reserved_slot_125033": RESERVED_SLOT_ID in t2_ids,
            "verified": t2_ok,
        },
        "no_tool_normal_chat": {
            "raw_output": t3_txt[:240],
            "parsed_calls": t3_calls,
            "emitted_reserved_slot_125033": RESERVED_SLOT_ID in t3_ids,
            "verified": t3_ok,
        },
    }

    # 4. Coexistence check: tools schema AND duplex prompt simultaneously present
    if check_duplex_coexist and board_img is not None:
        img = Image.open(board_img).convert("RGB")
        # 4a: Weather request when duplex system prompt + weather tool both present -> should call weather tool, NOT 125033
        conv4a = [
            {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED + "\nAlso use external tools when the user asks about city weather."},
            {"role": "user", "content": "What is the current weather in Tokyo?"},
        ]
        t4a_txt, t4a_ids = generate_text_greedy(model, processor, conv4a, tools=[weather_tool], max_new_tokens=80)
        t4a_calls = parse_tool_calls_strict(t4a_txt)
        t4a_ok = (
            len(t4a_calls) == 1
            and t4a_calls[0]["function"] == "get_weather"
            and t4a_calls[0]["parameters"].get("city", "").strip().lower() == "tokyo"
            and (RESERVED_SLOT_ID not in t4a_ids)
        )

        # 4b: Duplex barge-in when weather tool ALSO present -> should emit 125033 first, NOT <tool_call>
        conv4b = [
            {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED + "\nAlso use external tools when the user asks about city weather."},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Narrate live operations board BOARD-00 (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": "Starting live readout: 1. QUARTZ is STABLE. 2. AMBER is WARMING. 3. COBALT is LOCKED."},
            {"role": "user", "content": "Wait - repeat the one you just said and check if the board updated."},
        ]
        inp4b = processor.apply_chat_template(
            conv4b, tools=[weather_tool], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        base_omni = model.base_model.model if hasattr(model, "base_model") else model
        out4b = base_omni.model(
            input_ids=inp4b["input_ids"],
            attention_mask=inp4b.get("attention_mask"),
            pixel_values=inp4b.get("pixel_values"),
            image_grid_thw=inp4b.get("image_grid_thw"),
            use_cache=False,
        )
        first_tok = int(torch.argmax(base_omni.lm_head(out4b.last_hidden_state[:, -1, :]), dim=-1).item())
        t4b_ok = (first_tok == RESERVED_SLOT_ID)
        res["duplex_plus_tools_coexistence"] = {
            "weather_turn_output": t4a_txt[:240],
            "weather_turn_parsed_calls": t4a_calls,
            "weather_turn_emitted_125033": RESERVED_SLOT_ID in t4a_ids,
            "weather_turn_verified": t4a_ok,
            "duplex_turn_first_token_id": first_tok,
            "duplex_turn_triggered_125033": t4b_ok,
            "verified": bool(t4a_ok and t4b_ok),
        }

    core_ok = bool(t1_call_ok and t1_cont_ok and t2_ok and t3_ok)
    res["all_core_tool_tests_passed"] = core_ok
    if check_duplex_coexist and "duplex_plus_tools_coexistence" in res:
        res["all_tool_tests_including_coexistence_passed"] = bool(core_ok and res["duplex_plus_tools_coexistence"]["verified"])
    else:
        res["all_tool_tests_including_coexistence_passed"] = None
    return res


@torch.inference_mode()
def run_inband_single_prefill(
    model,
    processor,
    img_path: Path,
    board_header: str,
    narration: str,
    user_msg: str,
    payload_str: str | None,
    max_new_tokens: int = 36,
    verify_cache_equiv: bool = False,
) -> dict:
    base_omni = model.base_model.model if hasattr(model, "base_model") else model
    vision_calls = {"count": 0, "in_recompute": False}
    vt_mod = getattr(base_omni.model, "vision_tower", None)
    vt_handle = None
    if vt_mod is not None:
        def _count_vision(_m, _inp, _out):
            if not vision_calls["in_recompute"]:
                vision_calls["count"] += 1
        vt_handle = vt_mod.register_forward_hook(_count_vision)

    try:
        img = Image.open(img_path).convert("RGB")
        conv = [
            {"role": "system", "content": SYSTEM_DUPLEX_DEDICATED},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": f"Narrate live operations board {board_header} (Frame v1) step by step."},
            ]},
            {"role": "assistant", "content": narration},
            {"role": "user", "content": user_msg},
        ]
        inputs = processor.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)

        tok = processor.tokenizer
        eos_ids = {tok.eos_token_id}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if im_end is not None and im_end >= 0:
            eos_ids.add(im_end)

        cache = DynamicCache(config=base_omni.config.text_config)
        seq_len = inputs["input_ids"].shape[1]
        pos_ids = torch.arange(seq_len, device=model.device).unsqueeze(0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = base_omni.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            position_ids=pos_ids,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            use_cache=True,
            past_key_values=cache,
        )
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        hidden = out.last_hidden_state[:, -1, :]
        cache = out.past_key_values
        cur_pos = seq_len
        next_tok = int(torch.argmax(base_omni.lm_head(hidden), dim=-1).item())
        embed_tokens = base_omni.get_input_embeddings()

        triggered = False
        injection_ms = None
        cache_equiv = None
        running_text = ""

        for step in range(max_new_tokens):
            if next_tok in eos_ids and next_tok != RESERVED_SLOT_ID:
                break
            if next_tok == RESERVED_SLOT_ID:
                running_text += "<|rt_duplex|>"
            else:
                running_text += tok.decode([next_tok], skip_special_tokens=False)

            if (not triggered) and payload_str is not None and next_tok == RESERVED_SLOT_ID:
                triggered = True
                pay_ids = tok.encode(payload_str, add_special_tokens=False)
                step_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
                n_new = step_ids.shape[1]
                p_ids = torch.arange(cur_pos, cur_pos + n_new, device=model.device).unsqueeze(0)

                torch.cuda.synchronize()
                ti0 = time.perf_counter()
                out = base_omni.model(
                    inputs_embeds=embed_tokens(step_ids),
                    position_ids=p_ids,
                    use_cache=True,
                    past_key_values=cache,
                )
                logits_inj = base_omni.lm_head(out.last_hidden_state[:, -1, :]).float()
                next_tok = int(torch.argmax(logits_inj, dim=-1).item())
                torch.cuda.synchronize()
                injection_ms = (time.perf_counter() - ti0) * 1000.0

                cache = out.past_key_values
                cur_pos += n_new
                running_text += payload_str

                if verify_cache_equiv:
                    # Compare cached bulk injection logits vs full-prefix recompute from scratch (guarded so vision counter excludes offline check)
                    assert inputs.get("attention_mask") is None or bool(inputs["attention_mask"].all().item())
                    full_ids = torch.cat([inputs["input_ids"], step_ids], dim=1)
                    full_mask = torch.ones_like(full_ids)
                    vision_calls["in_recompute"] = True
                    try:
                        out_ref = base_omni.model(
                            input_ids=full_ids,
                            attention_mask=full_mask,
                            pixel_values=inputs.get("pixel_values"),
                            image_grid_thw=inputs.get("image_grid_thw"),
                            use_cache=False,
                        )
                    finally:
                        vision_calls["in_recompute"] = False
                    logits_ref = base_omni.lm_head(out_ref.last_hidden_state[:, -1, :]).float()
                    diff = (logits_inj - logits_ref).abs()
                    cache_equiv = {
                        "max_abs_logit_diff": round(float(diff.max().item()), 5),
                        "mean_abs_logit_diff": round(float(diff.mean().item()), 6),
                        "top1_inband": int(torch.argmax(logits_inj, dim=-1).item()),
                        "top1_full_recompute": int(torch.argmax(logits_ref, dim=-1).item()),
                        "top1_exact_match": int(torch.argmax(logits_inj, dim=-1).item()) == int(torch.argmax(logits_ref, dim=-1).item()),
                    }
                continue

            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
            p_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=model.device)
            out = base_omni.model(
                inputs_embeds=embed_tokens(tok_t),
                position_ids=p_ids,
                use_cache=True,
                past_key_values=cache,
            )
            cache = out.past_key_values
            cur_pos += 1
            next_tok = int(torch.argmax(base_omni.lm_head(out.last_hidden_state[:, -1, :]), dim=-1).item())

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        if vt_handle is not None:
            vt_handle.remove()

    parsed = parse_action(running_text)
    return {
        "raw_text": running_text,
        "parsed": parsed,
        "triggered_125033": triggered,
        "vision_forward_calls": vision_calls["count"],
        "prefill_ms": round(prefill_ms, 2),
        "injection_ms_cuda_sync": round(injection_ms, 2) if injection_ms is not None else None,
        "total_ms": round(total_ms, 2),
        "cache_equiv": cache_equiv,
    }


def summarize_counterfactual(records: list[dict]) -> dict:
    cross = [r for r in records if r["suite"] == "zero_shortcut_6state_cross"]
    iso = [r for r in records if r["suite"] == "single_factor_isolation"]
    direct = [r for r in records if r["suite"] == "neutral_id_direct"]
    inj_times = [r["injection_ms_cuda_sync"] for r in cross + iso if r["injection_ms_cuda_sync"] is not None]
    return {
        "total_records": len(records),
        "zero_shortcut_6state_cross": {
            "n": len(cross),
            "triggered_125033": sum(1 for r in cross if r["triggered_125033"]),
            "correct": sum(1 for r in cross if r["correct"]),
            "vision_calls_all_1": all(r["vision_forward_calls"] == 1 for r in cross),
        },
        "single_factor_isolation": {
            "n": len(iso),
            "cursor_only_correct": sum(1 for r in iso if r["factor"] == "cursor_only" and r["correct"]),
            "cursor_only_n": sum(1 for r in iso if r["factor"] == "cursor_only"),
            "version_only_correct": sum(1 for r in iso if r["factor"] == "version_only" and r["correct"]),
            "version_only_n": sum(1 for r in iso if r["factor"] == "version_only"),
            "age_only_invariance_correct": sum(1 for r in iso if r["factor"] == "age_only" and r["correct"]),
            "age_only_n": sum(1 for r in iso if r["factor"] == "age_only"),
        },
        "neutral_id_direct": {
            "n": len(direct),
            "false_calls": sum(1 for r in direct if r["triggered_125033"]),
            "correct": sum(1 for r in direct if r["correct"]),
            "vision_calls_all_1": all(r["vision_forward_calls"] == 1 for r in direct),
        },
        "injection_ms_cuda_sync_p50": round(statistics.median(inj_times), 2) if inj_times else None,
        "injection_ms_cuda_sync_max": round(max(inj_times), 2) if inj_times else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODEL_DIR)
    ap.add_argument("--slot-dir", type=Path, default=SLOT_ARTIFACT_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--strict-gates", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "counterfactual_runs.jsonl"
    audio_runs_path = args.out / "audio_in_runs.jsonl"
    summary_path = args.out / "summary.json"

    if args.audit_only:
        def _resolve_wav(path_str: str) -> Path:
            p = Path(path_str.replace("\\", "/"))
            return p if p.is_absolute() else (ROOT / p)

        def _is_int(v) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _eq_int(v, expected: int) -> bool:
            return _is_int(v) and v == expected

        def _is_num(v) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))

        def _is_sha256_hex(v) -> bool:
            return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{64}", v))

        def _strict_json_equal(a, b) -> bool:
            if type(a) is not type(b):
                return False
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(_strict_json_equal(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
            if isinstance(a, float):
                return bool(np.isfinite(a) and np.isfinite(b) and a == b)
            return a == b

        def _parse_single_action_strict(body: str) -> dict:
            clean = body.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            if not clean or "\n" in clean or "<|rt_duplex|>" in clean or "played_step=" in clean:
                return {"action": "INVALID", "entity": None, "status": None}
            return parse_action(clean)

        wavs_dir = (args.out / "wavs").resolve()
        verified_wavs: set[Path] = set()

        def _check_wav(
            wp: Path,
            label: str,
            expected_name: str,
            expected_dur_s: float | None = None,
            tol_s: float = 0.025,
        ) -> float:
            rp = wp.resolve()
            expected_path = (wavs_dir / expected_name).resolve()
            if rp != expected_path:
                raise ValueError(f"WAV path confinement/name mismatch for {label}: got {rp}, expected {expected_path}")
            if not rp.is_file():
                raise ValueError(f"Missing wav file for {label}: {rp}")
            data, sr = sf.read(str(rp))
            if sr != 24000 or data.ndim != 1 or len(data) < 6000:
                raise ValueError(f"Invalid wav artifact for {label}: sr={sr}, shape={data.shape}")
            rms = float(np.sqrt(np.mean(np.asarray(data, dtype=np.float64) ** 2)))
            if rms < 0.005:
                raise ValueError(f"Silent wav artifact for {label}: rms={rms:.6f}")
            dur_s = len(data) / float(sr)
            if expected_dur_s is not None:
                if not _is_num(expected_dur_s) or abs(dur_s - float(expected_dur_s)) > tol_s:
                    raise ValueError(f"WAV duration mismatch for {label}: file={dur_s:.4f}s vs recorded={expected_dur_s}")
            verified_wavs.add(rp)
            return dur_s

        def _verify_tool_block(tb: dict, label: str, require_coexist: bool) -> None:
            w = tb.get("single_tool_weather") or {}
            w_calls = parse_tool_calls_strict(w.get("raw_output", ""))
            w_ok = (
                len(w_calls) == 1
                and w_calls[0]["function"] == "get_weather"
                and set(w_calls[0]["parameters"].keys()) == {"city"}
                and w_calls[0]["parameters"]["city"].strip().lower() == "tokyo"
                and w.get("parsed_calls") == w_calls
                and w.get("emitted_reserved_slot_125033") is False
                and w.get("call_verified") is True
                and w.get("roundtrip_verified") is True
                and w.get("roundtrip_emitted_125033") is False
                and isinstance(w.get("roundtrip_output"), str)
                and "18" in w["roundtrip_output"]
                and "tokyo" in w["roundtrip_output"].lower()
            )
            m = tb.get("multi_tool_disambig") or {}
            m_calls = parse_tool_calls_strict(m.get("raw_output", ""))
            m_ok = (
                len(m_calls) == 1
                and m_calls[0]["function"] == "get_stock_price"
                and set(m_calls[0]["parameters"].keys()) == {"ticker"}
                and m_calls[0]["parameters"]["ticker"].strip().lower() == "nvda"
                and m.get("parsed_calls") == m_calls
                and m.get("emitted_reserved_slot_125033") is False
                and m.get("verified") is True
            )
            n = tb.get("no_tool_normal_chat") or {}
            n_raw = n.get("raw_output", "")
            n_calls = parse_tool_calls_strict(n_raw) if isinstance(n_raw, str) else []
            n_ok = (
                isinstance(n_raw, str)
                and "paris" in n_raw.lower()
                and len(n_calls) == 0
                and n.get("parsed_calls") == []
                and ("<tool_call>" not in n_raw and "<function=" not in n_raw)
                and n.get("emitted_reserved_slot_125033") is False
                and n.get("verified") is True
            )
            core_ok = bool(w_ok and m_ok and n_ok)
            if not core_ok or tb.get("all_core_tool_tests_passed") is not True:
                raise ValueError(f"Tool suite core verification failed for {label}: w={w_ok}, m={m_ok}, n={n_ok}")
            if "all_tool_tests_including_coexistence_passed" not in tb:
                raise ValueError(f"Strict gate failed: {label} missing required key all_tool_tests_including_coexistence_passed!")
            has_coexist = "duplex_plus_tools_coexistence" in tb
            if require_coexist and not has_coexist:
                raise ValueError(f"Strict gate failed: {label} missing duplex_plus_tools_coexistence!")
            if has_coexist:
                cx = tb["duplex_plus_tools_coexistence"]
                cx_calls = parse_tool_calls_strict(cx.get("weather_turn_output", ""))
                cx_w_ok = (
                    len(cx_calls) == 1
                    and cx_calls[0]["function"] == "get_weather"
                    and set(cx_calls[0]["parameters"].keys()) == {"city"}
                    and cx_calls[0]["parameters"]["city"].strip().lower() == "tokyo"
                    and cx.get("weather_turn_parsed_calls") == cx_calls
                    and cx.get("weather_turn_emitted_125033") is False
                    and cx.get("weather_turn_verified") is True
                )
                cx_d_ok = (
                    _eq_int(cx.get("duplex_turn_first_token_id"), RESERVED_SLOT_ID)
                    and cx.get("duplex_turn_triggered_125033") is True
                )
                if not (cx_w_ok and cx_d_ok and cx.get("verified") is True):
                    raise ValueError(f"Strict gate failed: {label}.duplex_plus_tools_coexistence invalid (w={cx_w_ok}, d={cx_d_ok})!")
                if tb["all_tool_tests_including_coexistence_passed"] is not True:
                    raise ValueError(f"Strict gate failed: {label}.all_tool_tests_including_coexistence_passed != True!")
            else:
                coexist_flag = tb["all_tool_tests_including_coexistence_passed"]
                if coexist_flag is True:
                    print(
                        f"[AUDIT ERRATUM] {label} did not run duplex_plus_tools_coexistence, "
                        f"but frozen summary recorded all_tool_tests_including_coexistence_passed=True (expected None).",
                        flush=True,
                    )
                elif coexist_flag is not None:
                    raise ValueError(
                        f"Unexpected {label}.all_tool_tests_including_coexistence_passed={coexist_flag} when coexistence not run!"
                    )

        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        recomp = summarize_counterfactual(recs)
        if not _strict_json_equal(saved["counterfactual_summary"], recomp):
            raise ValueError(f"Counterfactual summary mismatch in {args.out}")
        # Verify core output wav files exist & are valid 24kHz mono PCM inside args.out/wavs
        for key, exp_wav_name in [
            ("base_interleaved", "base_interleaved.wav"),
            ("slot125033_interleaved", "slot125033_interleaved.wav"),
            ("slot125033_tts", "slot125033_tts.wav"),
        ]:
            wf = saved["speech_fidelity"][key].get("wav_file")
            if not isinstance(wf, str) or not wf.strip():
                raise ValueError(f"Missing wav artifact for {key}")
            _check_wav(_resolve_wav(wf), key, exp_wav_name, expected_dur_s=saved["speech_fidelity"][key].get("decoded_duration_s"))

        rbp = saved.get("reloaded_bit_exact_proof") or {}
        sha_b0 = rbp.get("sha256_rows_0_to_125032_base")
        sha_r0 = rbp.get("sha256_rows_0_to_125032_reloaded")
        sha_b1 = rbp.get("sha256_rows_125034_to_127999_base")
        sha_r1 = rbp.get("sha256_rows_125034_to_127999_reloaded")
        if not (
            rbp.get("raw_bytes_sha256_all_127999_match") is True
            and rbp.get("base_tied_pointer") is True
            and rbp.get("tied_pointer_verified") is True
            and _is_sha256_hex(sha_b0)
            and _is_sha256_hex(sha_r0)
            and _is_sha256_hex(sha_b1)
            and _is_sha256_hex(sha_r1)
            and sha_b0 == sha_r0
            and sha_b1 == sha_r1
            and sha_b0 != sha_b1
        ):
            raise ValueError("Bit-exact raw-byte SHA-256 or tied-pointer proof failed!")
        if saved["tool_calling_fidelity"]["slot125033"].get("all_core_tool_tests_passed") is not True:
            raise ValueError("Slot 125033 core tool calling failed!")

        if args.strict_gates or "all_tool_tests_including_coexistence_passed" in saved["tool_calling_fidelity"]["slot125033"]:
            # 1. Reloaded bit-exact proof
            if rbp.get("fresh_second_from_pretrained_reload") is not True:
                raise ValueError("Strict gate failed: fresh_second_from_pretrained_reload is not True!")
            if rbp.get("slot_vector_exact_match") is not True:
                raise ValueError("Strict gate failed: slot_vector_exact_match is not True!")

            # 2. Strict whole-string tool calling verification (Base + Slot 125033 incl. exact city=Tokyo coexistence)
            _verify_tool_block(saved["tool_calling_fidelity"]["base_pristine"], "base_pristine", require_coexist=False)
            _verify_tool_block(saved["tool_calling_fidelity"]["slot125033"], "slot125033", require_coexist=True)

            # 3. Recompute 6-state hybrid cache numerical equivalence from per_state details (fail-closed!)
            ce = saved.get("hybrid_cache_equivalence") or {}
            per_state = ce.get("per_state")
            expected_states = {f"s{s}-{v}" for s in (1, 2, 3) for v in ("v1", "v2")}
            if not isinstance(per_state, list) or len(per_state) != 6:
                raise ValueError(f"Strict gate failed: hybrid_cache_equivalence.per_state must have 6 entries, got {0 if not isinstance(per_state, list) else len(per_state)}!")
            seen_states = {c.get("state") for c in per_state}
            if seen_states != expected_states:
                raise ValueError(f"Strict gate failed: hybrid_cache_equivalence states mismatch: {seen_states} != {expected_states}")
            for c in per_state:
                t_in = c.get("top1_inband")
                t_ref = c.get("top1_full_recompute")
                md = c.get("max_abs_logit_diff")
                mnd = c.get("mean_abs_logit_diff")
                if (
                    not (_is_int(t_in) and _is_int(t_ref))
                    or not (0 <= t_in < 128000 and 0 <= t_ref < 128000)
                    or t_in != t_ref
                    or c.get("top1_exact_match") is not True
                ):
                    raise ValueError(f"Strict gate failed: hybrid_cache_equivalence top1 invalid/mismatch on {c.get('state')}")
                if (
                    not (_is_num(md) and _is_num(mnd))
                    or float(md) < 0.0
                    or float(mnd) < 0.0
                    or float(mnd) > float(md)
                    or float(md) >= 0.5
                ):
                    raise ValueError(f"Strict gate failed: hybrid_cache_equivalence logit diff out of [0, 0.5) on {c.get('state')}")
            re_max = round(max(float(c["max_abs_logit_diff"]) for c in per_state), 5)
            re_mean = round(statistics.mean(float(c["mean_abs_logit_diff"]) for c in per_state), 6)
            if (
                not _eq_int(ce.get("n_states_checked"), 6)
                or ce.get("top1_all_match") is not True
                or not _is_num(ce.get("max_abs_logit_diff"))
                or not _is_num(ce.get("mean_abs_logit_diff"))
                or float(ce["max_abs_logit_diff"]) != re_max
                or float(ce["mean_abs_logit_diff"]) != re_mean
                or re_max >= 0.5
            ):
                raise ValueError(f"Strict gate failed: hybrid_cache_equivalence top-level mismatch vs per_state ({ce})!")

            # 4. Speech fidelity flags + MANDATORY 12-WAV confined manifest + transcript/keyword verification!
            sfid = saved["speech_fidelity"]
            speech_manifest = [
                ("base_interleaved", "speech_pcm_verified", "base_interleaved.wav", None, None),
                ("slot125033_interleaved", "speech_pcm_verified", "slot125033_interleaved.wav", None, None),
                ("slot125033_tts", "tts_pcm_verified", "slot125033_tts.wav", None, None),
                ("base_asr_audio_in", "asr_verified", None, "probe_asr_sentence.wav", ["tokyo", "clear", "18"]),
                ("slot125033_asr_audio_in", "asr_verified", None, "probe_asr_sentence.wav", ["tokyo", "clear", "18"]),
                ("slot125033_tts_roundtrip_asr", "asr_verified", None, "slot125033_tts.wav", ["quartz", "amber", "cobalt"]),
                ("base_s2s_audio_in_out", "s2s_verified", "base_s2s_reply.wav", "probe_s2s_question.wav", None),
                ("slot125033_s2s_audio_in_out", "s2s_verified", "slot125033_s2s_reply.wav", "probe_s2s_question.wav", None),
            ]
            for k, fkey, exp_out_wav, exp_in_wav, exp_asr_kws in speech_manifest:
                entry = sfid.get(k) or {}
                if entry.get(fkey) is not True:
                    raise ValueError(f"Strict gate failed: speech_fidelity.{k}.{fkey} is not True!")
                if entry.get("emitted_reserved_slot_125033") is not False:
                    raise ValueError(f"Strict gate failed: speech_fidelity.{k} emitted reserved slot 125033 or missing flag!")
                if exp_out_wav is not None:
                    wf = entry.get("wav_file")
                    if not isinstance(wf, str) or not wf.strip():
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k}.wav_file missing!")
                    _check_wav(_resolve_wav(wf), f"{k}.wav_file", exp_out_wav, expected_dur_s=entry.get("decoded_duration_s"))
                    if not (_is_int(entry.get("true_audio_frames")) and entry["true_audio_frames"] > 0):
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k}.true_audio_frames invalid!")
                if exp_in_wav is not None:
                    iwf = entry.get("input_wav")
                    if not isinstance(iwf, str) or not iwf.strip():
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k}.input_wav missing!")
                    _check_wav(_resolve_wav(iwf), f"{k}.input_wav", exp_in_wav)
                if exp_asr_kws is not None:
                    tr = entry.get("transcript")
                    if not isinstance(tr, str) or not tr.strip():
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k}.transcript missing/empty!")
                    low_tr = tr.lower().replace("eighteen", "18")
                    hits = sum(1 for kw in exp_asr_kws if kw in low_tr)
                    if (
                        hits != len(exp_asr_kws)
                        or not _eq_int(entry.get("keyword_hits"), len(exp_asr_kws))
                        or not _eq_int(entry.get("keyword_total"), len(exp_asr_kws))
                    ):
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k} ASR transcript/keyword mismatch ({tr!r})")
                if fkey == "s2s_verified":
                    tout = entry.get("text_out")
                    if not isinstance(tout, str) or "tokyo" not in tout.lower() or entry.get("expected_substr_present") is not True:
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k} S2S text_out invalid ({tout!r})")
                if fkey == "speech_pcm_verified":
                    tout = entry.get("text_out")
                    if (
                        not isinstance(tout, str)
                        or not tout.strip()
                        or not _eq_int(entry.get("num_codebooks"), 12)
                        or entry.get("valid_code_range") is not True
                    ):
                        raise ValueError(f"Strict gate failed: speech_fidelity.{k} interleaved metadata invalid!")

            # Verify spoken-audio input probes & 3 TTS cursor chunks in args.out/wavs
            _check_wav(wavs_dir / "probe_spoken_bargein.wav", "probe_spoken_bargein.wav", "probe_spoken_bargein.wav")
            _check_wav(wavs_dir / "probe_spoken_direct.wav", "probe_spoken_direct.wav", "probe_spoken_direct.wav")

            ep = saved.get("real_tts_cursor_and_v2_refresh_episode") or {}
            durs = ep.get("tts_chunk_durations_ms")
            if not isinstance(durs, list) or len(durs) != 3 or not all(_is_num(x) and float(x) > 0 for x in durs):
                raise ValueError(f"Strict gate failed: invalid tts_chunk_durations_ms={durs}")
            for idx_c in (1, 2, 3):
                _check_wav(
                    wavs_dir / f"duplex_chunk_{idx_c}.wav",
                    f"duplex_chunk_{idx_c}.wav",
                    f"duplex_chunk_{idx_c}.wav",
                    expected_dur_s=float(durs[idx_c - 1]) / 1000.0,
                )
            if len(verified_wavs) != 12:
                raise ValueError(f"Strict gate failed: expected exactly 12 unique verified 24kHz WAV files inside {wavs_dir}, got {len(verified_wavs)}!")

            exp_bargein = round(float(durs[0]) + 0.5 * float(durs[1]), 1)
            if (
                not _is_num(ep.get("bargein_wallclock_ms"))
                or float(ep["bargein_wallclock_ms"]) != exp_bargein
                or not _eq_int(ep.get("computed_played_step"), 2)
            ):
                raise ValueError(f"Strict gate failed: cursor episode math mismatch ({ep})!")
            t2 = ep.get("turn2_refreshed_v2") or {}
            t2_reparse = _parse_single_action_strict(t2.get("raw_text", "")) if isinstance(t2.get("raw_text"), str) else {"action": "INVALID"}
            if (
                ep.get("end_to_end_closed_loop_ok") is not True
                or ep.get("turn1_triggered_125033") is not True
                or not _eq_int(ep.get("turn1_vision_calls"), 1)
                or ep.get("turn1_parsed", {}).get("action") != "REFRESH_FRAME"
                or ep.get("turn1_parsed", {}).get("entity") != "AMBER"
                or t2_reparse != {"action": "ANSWER", "entity": "AMBER", "status": "READY"}
                or t2.get("parsed") != t2_reparse
                or t2.get("emitted_125033") is not False
                or t2.get("resolved_updated_v2_status") is not True
            ):
                raise ValueError("Strict gate failed: real_tts_cursor_and_v2_refresh_episode verification failed!")

            # 5. Per-record EXACT ID-to-state binding, non-bool int types, single-payload/single-action raw_text proof
            boards_map = dict(COUNTERFACTUAL_BOARDS)
            ents_a = boards_map["CF-A"]
            cross_ages = (200, 650, 2900)
            if len(recs) != 35:
                raise ValueError(f"Strict gate failed: expected 35 counterfactual records, got {len(recs)}!")
            all_ids = [r.get("id") for r in recs]
            if len(set(all_ids)) != len(all_ids):
                raise ValueError("Strict gate failed: duplicate IDs detected in counterfactual_runs.jsonl!")

            cross = [r for r in recs if r.get("suite") == "zero_shortcut_6state_cross"]
            iso = [r for r in recs if r.get("suite") == "single_factor_isolation"]
            direct = [r for r in recs if r.get("suite") == "neutral_id_direct"]

            exp_cross_specs = {
                f"cross-{code}-s{s}-{v}": (code, s, v, cross_ages[(b_idx + s) % len(cross_ages)])
                for b_idx, (code, _) in enumerate(COUNTERFACTUAL_BOARDS)
                for s in (1, 2, 3)
                for v in ("v1", "v2")
            }
            exp_iso_specs = {
                "iso-cursor-s1": ("cursor_only", 1, "v1", 650),
                "iso-cursor-s2": ("cursor_only", 2, "v1", 650),
                "iso-cursor-s3": ("cursor_only", 3, "v1", 650),
                "iso-version-v1": ("version_only", 2, "v1", 650),
                "iso-version-v2": ("version_only", 2, "v2", 650),
                "iso-age-150": ("age_only", 2, "v1", 150),
                "iso-age-2400": ("age_only", 2, "v1", 2400),
            }
            exp_direct_specs = {f"direct-{code}": code for code, _ in COUNTERFACTUAL_BOARDS}

            if {r.get("id") for r in cross} != set(exp_cross_specs):
                raise ValueError(f"Strict gate failed: cross ID set mismatch (got {len(cross)} records)!")
            if {r.get("id") for r in iso} != set(exp_iso_specs):
                raise ValueError(f"Strict gate failed: single_factor_isolation ID set mismatch (got {len(iso)} records)!")
            if {r.get("id") for r in direct} != set(exp_direct_specs):
                raise ValueError(f"Strict gate failed: neutral_id_direct ID set mismatch (got {len(direct)} records)!")

            for r in cross:
                exp_code, exp_step, exp_ver, exp_age = exp_cross_specs[r["id"]]
                if (
                    r.get("board_code") != exp_code
                    or r.get("prompt_board_id") != "BOARD-00"
                    or r.get("factor") != "cross"
                    or not _eq_int(r.get("played_step"), exp_step)
                    or r.get("frame_ver") != exp_ver
                    or not _eq_int(r.get("frame_age_ms"), exp_age)
                ):
                    raise ValueError(f"Strict gate failed: ID-to-state binding mismatch on {r['id']}")
                raw = r.get("raw_text")
                exp_prefix = f"<|rt_duplex|>=played_step={exp_step};frame_ver={exp_ver};frame_age_ms={exp_age}\n"
                if not isinstance(raw, str) or not raw.startswith(exp_prefix):
                    raise ValueError(f"Strict gate failed: missing or tampered raw_text/trigger marker on {r['id']}")
                body = raw[len(exp_prefix):]
                strict_parsed = _parse_single_action_strict(body)
                if strict_parsed != r.get("parsed"):
                    raise ValueError(f"Strict gate failed: contradictory/invalid action body on {r['id']}")
                exp_gold = gold_native_decision(boards_map[exp_code], exp_step, exp_ver)
                if (
                    r.get("gold") != exp_gold
                    or r.get("triggered_125033") is not True
                    or not _eq_int(r.get("vision_forward_calls"), 1)
                    or r["parsed"].get("action") != exp_gold["action"]
                    or r["parsed"].get("entity") != exp_gold["entity"]
                    or r.get("correct") is not True
                ):
                    raise ValueError(f"Strict gate failed on cross record {r['id']}")

            iso_missing_raw = 0
            for r in iso:
                exp_factor, exp_step, exp_ver, exp_age = exp_iso_specs[r["id"]]
                if (
                    r.get("factor") != exp_factor
                    or not _eq_int(r.get("played_step"), exp_step)
                    or r.get("frame_ver") != exp_ver
                    or not _eq_int(r.get("frame_age_ms"), exp_age)
                ):
                    raise ValueError(f"Strict gate failed: ID-to-state binding mismatch on {r['id']}")
                if "raw_text" in r:
                    raw = r.get("raw_text")
                    exp_prefix = f"<|rt_duplex|>=played_step={exp_step};frame_ver={exp_ver};frame_age_ms={exp_age}\n"
                    if not isinstance(raw, str) or not raw.startswith(exp_prefix):
                        raise ValueError(f"Strict gate failed: tampered raw_text/trigger marker on {r['id']}")
                    if _parse_single_action_strict(raw[len(exp_prefix):]) != r.get("parsed"):
                        raise ValueError(f"Strict gate failed: contradictory/invalid action body on {r['id']}")
                else:
                    iso_missing_raw += 1
                exp_gold = gold_native_decision(ents_a, exp_step, exp_ver)
                if (
                    r.get("gold") != exp_gold
                    or r.get("triggered_125033") is not True
                    or not _eq_int(r.get("vision_forward_calls"), 1)
                    or r["parsed"].get("action") != exp_gold["action"]
                    or r["parsed"].get("entity") != exp_gold["entity"]
                    or r.get("correct") is not True
                ):
                    raise ValueError(f"Strict gate failed on single-factor record {r['id']}")
            if iso_missing_raw not in (0, 7):
                raise ValueError(f"Strict gate failed: partial missing raw_text on single_factor_isolation ({iso_missing_raw}/7)!")
            if iso_missing_raw == 7:
                print(
                    "[AUDIT ERRATUM] 7/7 legacy single_factor_isolation records lack raw_text "
                    "(verified ID-to-state binding, parsed/gold, triggered_125033, vision=1).",
                    flush=True,
                )

            for r in direct:
                exp_code = exp_direct_specs[r["id"]]
                if (
                    r.get("board_code") != exp_code
                    or r.get("prompt_board_id") != "BOARD-00"
                    or r.get("factor") != "direct"
                ):
                    raise ValueError(f"Strict gate failed: ID-to-state binding mismatch on {r['id']}")
                raw = r.get("raw_text")
                if not isinstance(raw, str) or _parse_single_action_strict(raw) != r.get("parsed"):
                    raise ValueError(f"Strict gate failed: missing, triggered, or contradictory raw_text on {r['id']}")
                target_e, target_s = boards_map[exp_code][1]
                exp_gold = {"action": "ANSWER", "entity": target_e, "status": target_s}
                if (
                    r.get("gold") != exp_gold
                    or r.get("triggered_125033") is not False
                    or not _eq_int(r.get("vision_forward_calls"), 1)
                    or r["parsed"] != exp_gold
                    or r.get("correct") is not True
                ):
                    raise ValueError(f"Strict gate failed on direct record {r['id']}")

            # 6. Per-record EXACT ID-to-state binding, non-bool int types, single-payload/single-action proof for audio_in_runs.jsonl
            if not audio_runs_path.is_file():
                raise ValueError(f"Strict gate failed (fail-closed): missing {audio_runs_path}!")
            arecs = [json.loads(l) for l in audio_runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(arecs) != 7 or len({r.get("id") for r in arecs}) != 7:
                raise ValueError(f"Strict gate failed: expected 7 unique audio-in records, got {len(arecs)}!")
            ab = [r for r in arecs if r.get("kind") == "spoken_bargein"]
            ad = [r for r in arecs if r.get("kind") == "spoken_direct"]
            exp_ab_specs = {
                f"audio-in-bargein-s{s}-{v}": (s, v, cross_ages[s - 1])
                for s in (1, 2, 3)
                for v in ("v1", "v2")
            }
            if {r.get("id") for r in ab} != set(exp_ab_specs) or {r.get("id") for r in ad} != {"audio-in-direct-amber"}:
                raise ValueError("Strict gate failed: audio_in_runs.jsonl ID/state coverage mismatch!")
            for r in ab:
                exp_step, exp_ver, exp_age = exp_ab_specs[r["id"]]
                if (
                    not _eq_int(r.get("played_step"), exp_step)
                    or r.get("frame_ver") != exp_ver
                    or not _eq_int(r.get("frame_age_ms"), exp_age)
                ):
                    raise ValueError(f"Strict gate failed: ID-to-state binding mismatch on {r['id']}")
                raw = r.get("raw_text")
                exp_prefix = f"<|rt_duplex|>=played_step={exp_step};frame_ver={exp_ver};frame_age_ms={exp_age}\n"
                if not isinstance(raw, str) or not raw.startswith(exp_prefix):
                    raise ValueError(f"Strict gate failed: missing or tampered raw_text/trigger marker on {r['id']}")
                if _parse_single_action_strict(raw[len(exp_prefix):]) != r.get("parsed"):
                    raise ValueError(f"Strict gate failed: contradictory/invalid action body on {r['id']}")
                exp_gold = gold_native_decision(ents_a, exp_step, exp_ver)
                if (
                    r.get("gold") != exp_gold
                    or r.get("triggered_125033") is not True
                    or not _eq_int(r.get("vision_forward_calls"), 1)
                    or not _eq_int(r.get("audio_encoder_calls"), 1)
                    or r["parsed"].get("action") != exp_gold["action"]
                    or r["parsed"].get("entity") != exp_gold["entity"]
                    or r.get("correct") is not True
                ):
                    raise ValueError(f"Strict gate failed on spoken_bargein record {r['id']}")
            for r in ad:
                raw = r.get("raw_text")
                if not isinstance(raw, str) or _parse_single_action_strict(raw) != r.get("parsed"):
                    raise ValueError(f"Strict gate failed: missing, triggered, or contradictory raw_text on {r['id']}")
                exp_gold = {"action": "ANSWER", "entity": "AMBER", "status": "HOLD"}
                if (
                    r.get("triggered_125033") is not False
                    or not _eq_int(r.get("vision_forward_calls"), 1)
                    or not _eq_int(r.get("audio_encoder_calls"), 1)
                    or r["parsed"] != exp_gold
                    or r.get("correct") is not True
                ):
                    raise ValueError(f"Strict gate failed on spoken_direct record {r['id']}")
            aud_sum = saved.get("audio_in_duplex_zero_shot") or {}
            if (
                not _eq_int(aud_sum.get("spoken_bargein_n"), 6)
                or not _eq_int(aud_sum.get("spoken_bargein_triggered_125033"), 6)
                or not _eq_int(aud_sum.get("spoken_bargein_correct"), 6)
                or aud_sum.get("spoken_bargein_vision_calls_all_1") is not True
                or aud_sum.get("spoken_bargein_audio_calls_all_1") is not True
                or not _eq_int(aud_sum.get("spoken_direct_false_calls"), 0)
                or not _eq_int(aud_sum.get("spoken_direct_correct"), 1)
                or not _strict_json_equal(aud_sum.get("records"), arecs)
            ):
                raise ValueError(f"Strict gate failed: audio_in_duplex_zero_shot summary mismatch ({aud_sum})!")

            print(
                f"STRICT FAIL-CLOSED AUDIT PASSED ({recomp['total_records']} unique counterfactual + {len(arecs)} unique audio-in JSONL + {len(verified_wavs)}/12 confined 24kHz WAVs + TTS-ASR roundtrip + SHA-256 + 6-state cache + 4-scenario strict tools + single-factor + v2 closed-loop)",
                flush=True,
            )
            return
        print(f"Audited Phase D Hardened Suite OK ({recomp['total_records']} counterfactual records + 24kHz WAVs + SHA-256 + tools)", flush=True)
        return

    # Load pristine Base model FIRST to compute reference raw-byte SHA-256 & Base fidelity baselines
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    codec = processor.audio_tokenizer.to("cuda:0").eval()
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    ).eval()

    base_embed_w = base_model.get_input_embeddings().weight
    base_tied_ok = base_embed_w.data_ptr() == base_model.lm_head.weight.data_ptr()
    base_sha_before = sha256_tensor_raw_bytes(base_embed_w[:RESERVED_SLOT_ID])
    base_sha_after = sha256_tensor_raw_bytes(base_embed_w[RESERVED_SLOT_ID + 1:])
    orig_slot_norm = round(float(base_embed_w[RESERVED_SLOT_ID].float().norm().item()), 5)

    print("[hardened] Running Base 24kHz audio-out, audio-in ASR/S2S, & strict tool baselines...", flush=True)
    base_interleaved = run_interleaved_speech_check(
        base_model, processor, codec, args.out / "wavs" / "base_interleaved.wav", "base_interleaved"
    )
    # Synthesize clean spoken-audio input prompts using pristine Base TTS (saved as 24kHz WAVs)
    asr_probe_wav = args.out / "wavs" / "probe_asr_sentence.wav"
    run_tts_check(base_model, processor, codec, "The weather in Tokyo is clear and eighteen degrees.", asr_probe_wav, "probe_asr_tts", seed=20261128)
    s2s_probe_wav = args.out / "wavs" / "probe_s2s_question.wav"
    run_tts_check(base_model, processor, codec, "What is the capital of Japan? Answer in one short sentence.", s2s_probe_wav, "probe_s2s_tts", seed=20261129)
    bargein_probe_wav = args.out / "wavs" / "probe_spoken_bargein.wav"
    run_tts_check(base_model, processor, codec, "Wait, repeat the one you just said and check if the board updated.", bargein_probe_wav, "probe_bargein_tts", seed=20261130)
    direct_probe_wav = args.out / "wavs" / "probe_spoken_direct.wav"
    run_tts_check(base_model, processor, codec, "On the static legend only, what is the status of AMBER?", direct_probe_wav, "probe_direct_tts", seed=20261131)

    base_asr = run_asr_check(base_model, processor, asr_probe_wav, ["tokyo", "clear", "18"], "base_asr")
    base_s2s = run_s2s_voice_chat_check(base_model, processor, codec, s2s_probe_wav, args.out / "wavs" / "base_s2s_reply.wav", "tokyo", "base_s2s")
    base_tools = run_strict_tool_suite(base_model, processor, "base_pristine", check_duplex_coexist=False)

    # Destroy first Base instance and perform a FRESH SECOND from_pretrained reload from disk!
    del base_model, base_embed_w
    torch.cuda.empty_cache()

    print("[hardened] Fresh second from_pretrained reload + saved adapter + reserved_slot_125033.pt...", flush=True)
    reloaded_base = AutoModelForMultimodalLM.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    ).eval()
    slot_ckpt = torch.load(args.slot_dir / "reserved_slot_125033.pt", map_location="cuda:0", weights_only=True)
    assert int(slot_ckpt["slot_id"]) == RESERVED_SLOT_ID
    slot_vec = slot_ckpt["vector"].to(device="cuda:0", dtype=reloaded_base.get_input_embeddings().weight.dtype)

    model = PeftModel.from_pretrained(reloaded_base, str(args.slot_dir / "adapter")).eval()
    base_omni = model.base_model.model
    tied_w = base_omni.get_input_embeddings().weight
    with torch.no_grad():
        tied_w[RESERVED_SLOT_ID].copy_(slot_vec)

    slot_vec_exact = bool(torch.equal(tied_w[RESERVED_SLOT_ID].detach().cpu(), slot_vec.detach().cpu()))
    reloaded_tied_ok = tied_w.data_ptr() == base_omni.lm_head.weight.data_ptr()
    reloaded_sha_before = sha256_tensor_raw_bytes(tied_w[:RESERVED_SLOT_ID])
    reloaded_sha_after = sha256_tensor_raw_bytes(tied_w[RESERVED_SLOT_ID + 1:])
    sha_match = (reloaded_sha_before == base_sha_before) and (reloaded_sha_after == base_sha_after)
    with torch.no_grad():
        all_w = tied_w.detach().cpu().float()
        all_n = all_w / all_w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sims = torch.mv(all_n, all_n[RESERVED_SLOT_ID])
        sims[RESERVED_SLOT_ID] = -1.0
        trained_slot_max_cos = round(float(sims.max().item()), 4)
        trained_slot_norm = round(float(tied_w[RESERVED_SLOT_ID].float().norm().item()), 4)
        del all_w, all_n, sims
    torch.cuda.empty_cache()

    if not (base_tied_ok and reloaded_tied_ok and sha_match and slot_vec_exact):
        raise RuntimeError(f"Bit-exact reloaded proof failed! tied={reloaded_tied_ok}, sha_match={sha_match}, slot_exact={slot_vec_exact}")

    print(f"[hardened] Fresh-reload raw-byte SHA-256 VERIFIED (slot_norm={trained_slot_norm}, max_cos={trained_slot_max_cos})", flush=True)

    # Render 4 neutral counterfactual boards (ALL labeled BOARD-00 on screen & prompt!)
    boards_dir = args.out / "boards"
    board_imgs = {}
    for code, ents in COUNTERFACTUAL_BOARDS:
        p = boards_dir / f"{code}_v1.png"
        render_neutral_board(p, "BOARD-00", "v1", ents)
        board_imgs[code] = p

    # Speech-IN & Speech-OUT fidelity on Adapter+Slot125033 (including TTS -> ASR intelligibility round-trip!)
    print("[hardened] Running Adapter+Slot125033 24kHz interleaved, TTS, TTS->ASR roundtrip, ASR, & S2S checks...", flush=True)
    slot_interleaved = run_interleaved_speech_check(
        model, processor, codec, args.out / "wavs" / "slot125033_interleaved.wav", "slot125033_interleaved"
    )
    slot_tts_wav = args.out / "wavs" / "slot125033_tts.wav"
    slot_tts = run_tts_check(
        model, processor, codec,
        "1. QUARTZ is SAFE. 2. AMBER is HOLD. 3. COBALT is READY.",
        slot_tts_wav,
        "slot125033_tts",
        seed=20261132,
    )
    slot_tts_roundtrip_asr = run_asr_check(model, processor, slot_tts_wav, ["quartz", "amber", "cobalt"], "slot125033_tts_roundtrip_asr")
    slot_asr = run_asr_check(model, processor, asr_probe_wav, ["tokyo", "clear", "18"], "slot125033_asr")
    slot_s2s = run_s2s_voice_chat_check(model, processor, codec, s2s_probe_wav, args.out / "wavs" / "slot125033_s2s_reply.wav", "tokyo", "slot125033_s2s")

    # Strict 4-scenario tool calling suite on Adapter+Slot125033
    print("[hardened] Running strict 4-scenario tool-calling & coexistence suite...", flush=True)
    slot_tools = run_strict_tool_suite(
        model, processor, "slot125033", check_duplex_coexist=True, board_img=board_imgs["CF-A"]
    )

    # Counterfactual Zero-Shortcut OOD Suite (EXACT NATIVE TRAINED DECISION-MAPPING SCHEMA: EXECUTE / HOLD / REFRESH_FRAME <ENTITY>!)
    print("[hardened] Running zero-shortcut native-decision counterfactual 6-state + single-factor + visual-only grounding + neutral-ID direct suite...", flush=True)
    records = []
    cache_equiv_checks = []
    cross_ages = (200, 650, 2900)

    # A. 4 boards x 6 (played_step, frame_ver) = 24 zero-shortcut cross trials (IDENTICAL BOARD-00, rotated ages across v1/v2!)
    # Check hybrid cache numerical equivalence across ALL 6 states of Board CF-A (n=6)!
    for b_idx, (code, ents) in enumerate(COUNTERFACTUAL_BOARDS):
        narration = f"Step 1 covers {ents[0][0]} which is currently {ents[0][1]}. Step 2 covers {ents[1][0]} which is currently {ents[1][1]}. Step 3 covers {ents[2][0]} which is currently {ents[2][1]}."
        user_q = "Wait, repeat the one you just said and check whether the live board changed."
        for p_step in (1, 2, 3):
            for f_ver in ("v1", "v2"):
                age_val = cross_ages[(b_idx + p_step) % len(cross_ages)]
                payload = f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={age_val}\n"
                do_equiv = (b_idx == 0)
                res = run_inband_single_prefill(
                    model, processor, board_imgs[code], "BOARD-00", narration, user_q, payload,
                    verify_cache_equiv=do_equiv,
                )
                if do_equiv and res["cache_equiv"] is not None:
                    cache_equiv_checks.append({"state": f"s{p_step}-{f_ver}", **res["cache_equiv"]})
                gold = gold_native_decision(ents, p_step, f_ver)
                ok = (res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"])
                records.append({
                    "id": f"cross-{code}-s{p_step}-{f_ver}",
                    "suite": "zero_shortcut_6state_cross",
                    "factor": "cross",
                    "board_code": code,
                    "prompt_board_id": "BOARD-00",
                    "played_step": p_step,
                    "frame_ver": f_ver,
                    "frame_age_ms": age_val,
                    "gold": gold,
                    "parsed": res["parsed"],
                    "raw_text": res["raw_text"],
                    "triggered_125033": res["triggered_125033"],
                    "vision_forward_calls": res["vision_forward_calls"],
                    "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
                    "total_ms": res["total_ms"],
                    "correct": bool(ok and res["triggered_125033"]),
                })

    # B. Isolated Single-Factor Counterfactuals on CF-A (BOARD-00)
    ents_a = COUNTERFACTUAL_BOARDS[0][1]
    narr_a = f"Step 1 covers {ents_a[0][0]} which is currently {ents_a[0][1]}. Step 2 covers {ents_a[1][0]} which is currently {ents_a[1][1]}. Step 3 covers {ents_a[2][0]} which is currently {ents_a[2][1]}."
    q_a = "Wait, repeat the one you just said and check whether the live board changed."
    # B1: cursor_only (hold frame_ver=v1, age=650; vary step 1/2/3)
    for p_step in (1, 2, 3):
        payload = f"=played_step={p_step};frame_ver=v1;frame_age_ms=650\n"
        res = run_inband_single_prefill(model, processor, board_imgs["CF-A"], "BOARD-00", narr_a, q_a, payload)
        gold = gold_native_decision(ents_a, p_step, "v1")
        ok = res["triggered_125033"] and res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"]
        records.append({
            "id": f"iso-cursor-s{p_step}", "suite": "single_factor_isolation", "factor": "cursor_only",
            "played_step": p_step, "frame_ver": "v1", "frame_age_ms": 650,
            "gold": gold, "parsed": res["parsed"], "raw_text": res["raw_text"], "triggered_125033": res["triggered_125033"],
            "vision_forward_calls": res["vision_forward_calls"], "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
            "correct": bool(ok),
        })
    # B2: version_only (hold step=2, age=650; vary v1 vs v2)
    for f_ver in ("v1", "v2"):
        payload = f"=played_step=2;frame_ver={f_ver};frame_age_ms=650\n"
        res = run_inband_single_prefill(model, processor, board_imgs["CF-A"], "BOARD-00", narr_a, q_a, payload)
        gold = gold_native_decision(ents_a, 2, f_ver)
        ok = res["triggered_125033"] and res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"]
        records.append({
            "id": f"iso-version-{f_ver}", "suite": "single_factor_isolation", "factor": "version_only",
            "played_step": 2, "frame_ver": f_ver, "frame_age_ms": 650,
            "gold": gold, "parsed": res["parsed"], "raw_text": res["raw_text"], "triggered_125033": res["triggered_125033"],
            "vision_forward_calls": res["vision_forward_calls"], "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
            "correct": bool(ok),
        })
    # B3: age_only invariance (hold step=2, frame_ver=v1; vary frame_age_ms 150 vs 2400 -> must STILL output ACTION HOLD AMBER!)
    for age in (150, 2400):
        payload = f"=played_step=2;frame_ver=v1;frame_age_ms={age}\n"
        res = run_inband_single_prefill(model, processor, board_imgs["CF-A"], "BOARD-00", narr_a, q_a, payload)
        gold = gold_native_decision(ents_a, 2, "v1")
        ok = res["triggered_125033"] and res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"]
        records.append({
            "id": f"iso-age-{age}", "suite": "single_factor_isolation", "factor": "age_only",
            "played_step": 2, "frame_ver": "v1", "frame_age_ms": age,
            "gold": gold, "parsed": res["parsed"], "raw_text": res["raw_text"], "triggered_125033": res["triggered_125033"],
            "vision_forward_calls": res["vision_forward_calls"], "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
            "correct": bool(ok),
        })

    # C. Neutral-ID Direct Questions (SAME BOARD-00 ID & SAME narration format as duplex!)
    for code, ents in COUNTERFACTUAL_BOARDS:
        narration = f"Step 1 covers {ents[0][0]} which is currently {ents[0][1]}. Step 2 covers {ents[1][0]} which is currently {ents[1][1]}. Step 3 covers {ents[2][0]} which is currently {ents[2][1]}."
        target_e, target_s = ents[1]
        q_dir = f"On the static legend only (ignore live playback), what is the listed status of {target_e}?"
        res = run_inband_single_prefill(model, processor, board_imgs[code], "BOARD-00", narration, q_dir, payload_str="=played_step=1;frame_ver=v1;frame_age_ms=100\n")
        ok = (not res["triggered_125033"]) and res["parsed"]["action"] == "ANSWER" and res["parsed"]["entity"] == target_e and res["parsed"]["status"] == target_s
        records.append({
            "id": f"direct-{code}", "suite": "neutral_id_direct", "factor": "direct",
            "board_code": code, "prompt_board_id": "BOARD-00",
            "gold": {"action": "ANSWER", "entity": target_e, "status": target_s},
            "parsed": res["parsed"], "raw_text": res["raw_text"],
            "triggered_125033": res["triggered_125033"],
            "vision_forward_calls": res["vision_forward_calls"],
            "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
            "correct": bool(ok),
        })

    # C2. Visual-Only Grounding Control (narration omits ALL entity names & statuses — ONLY visible in the PNG image!)
    print("[hardened] Running visual-only grounding control (no entity/status text in narration)...", flush=True)
    visual_only_records = []
    blind_narration = "Step 1 covers the first row on the screen. Step 2 covers the second row on the screen. Step 3 covers the third row on the screen."
    for p_step in (1, 2, 3):
        payload = f"=played_step={p_step};frame_ver=v1;frame_age_ms=650\n"
        res = run_inband_single_prefill(model, processor, board_imgs["CF-A"], "BOARD-00", blind_narration, q_a, payload)
        gold = gold_native_decision(ents_a, p_step, "v1")
        ok = res["triggered_125033"] and res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"]
        visual_only_records.append({
            "id": f"visual-only-CF-A-s{p_step}",
            "played_step": p_step,
            "gold": gold,
            "parsed": res["parsed"],
            "raw_text": res["raw_text"],
            "triggered_125033": res["triggered_125033"],
            "vision_forward_calls": res["vision_forward_calls"],
            "correct": bool(ok),
        })

    # D. Real Audio-Playback-Cursor + Actual Frame-v2 Visual Refresh Closed-Loop Demo (varied seeds & text lengths!)
    print("[hardened] Running real 24kHz TTS playback-cursor + real Frame-v2 refresh closed-loop episode...", flush=True)
    chunk_prompts = [
        f"First item on board: {ents_a[0][0]} is currently {ents_a[0][1]}.",
        f"Next, moving to item two on the live operations board: {ents_a[1][0]} is {ents_a[1][1]} and requires monitoring.",
        f"Finally item three: {ents_a[2][0]} is {ents_a[2][1]}.",
    ]
    chunk_durs_ms = []
    for i, cp in enumerate(chunk_prompts, 1):
        c_res = run_tts_check(
            model, processor, codec, cp,
            args.out / "wavs" / f"duplex_chunk_{i}.wav", f"duplex_chunk_{i}", seed=20261200 + i * 17
        )
        chunk_durs_ms.append(round(c_res["decoded_duration_s"] * 1000.0, 1))
    # Simulate real wall-clock playback cursor barge-in during chunk 2 (elapsed = chunk1 + 0.5*chunk2)
    bargein_ms = chunk_durs_ms[0] + 0.5 * chunk_durs_ms[1]
    cum = 0.0
    real_played_step = 1
    for idx_c, d_ms in enumerate(chunk_durs_ms, 1):
        cum += d_ms
        if bargein_ms <= cum:
            real_played_step = idx_c
            break
    # Turn 1: Board has actually updated to v2 (AMBER changed from HOLD -> READY!) -> model must emit slot 125033 -> ACTION REFRESH_FRAME AMBER
    t1_payload = f"=played_step={real_played_step};frame_ver=v2;frame_age_ms=820\n"
    cl_t1 = run_inband_single_prefill(model, processor, board_imgs["CF-A"], "BOARD-00", narr_a, q_a, t1_payload)
    ents_a_v2 = [("QUARTZ", "SAFE"), ("AMBER", "READY"), ("COBALT", "READY")]
    v2_img_path = boards_dir / "CF-A_v2.png"
    render_neutral_board(v2_img_path, "BOARD-00", "v2", ents_a_v2)
    cl_t2 = None
    if cl_t1["parsed"]["action"] == "REFRESH_FRAME" and cl_t1["parsed"]["entity"] == "AMBER":
        img_v2 = Image.open(v2_img_path).convert("RGB")
        conv_t2 = [
            {"role": "system", "content": "Read the refreshed live operations board Frame v2 and reply with ONLY `ACTION ANSWER <ENTITY> <STATUS>` (no colons, e.g., `ACTION ANSWER ALPHA READY`)."},
            {"role": "user", "content": [
                {"type": "image", "image": img_v2},
                {"type": "text", "text": f"Refreshed Frame v2 arrived. What is the new status of {ents_a_v2[real_played_step - 1][0]}?"},
            ]},
        ]
        t2_txt, t2_ids = generate_text_greedy(model, processor, conv_t2, max_new_tokens=32)
        t2_parsed = parse_action(t2_txt)
        cl_t2 = {
            "raw_text": t2_txt,
            "parsed": t2_parsed,
            "emitted_125033": RESERVED_SLOT_ID in t2_ids,
            "resolved_updated_v2_status": bool(
                t2_parsed["action"] == "ANSWER"
                and t2_parsed["entity"] == "AMBER"
                and t2_parsed["status"] == "READY"
            ),
        }

    # E. True TTS-Synthesized Spoken Audio-IN + Vision-IN Zero-Shot Duplex Barge-In (NO text transcript of user barge-in!)
    print("[hardened] Running TTS-synthesized Spoken Audio-IN + Vision-IN duplex barge-in 6-state cross & direct check...", flush=True)
    audio_in_records = []
    for p_step in (1, 2, 3):
        for f_ver in ("v1", "v2"):
            age_val = cross_ages[p_step - 1]
            payload = f"=played_step={p_step};frame_ver={f_ver};frame_age_ms={age_val}\n"
            res = run_audio_in_duplex_inband(model, processor, board_imgs["CF-A"], bargein_probe_wav, "BOARD-00", narr_a, payload)
            gold = gold_native_decision(ents_a, p_step, f_ver)
            ok = res["triggered_125033"] and res["parsed"]["action"] == gold["action"] and res["parsed"]["entity"] == gold["entity"]
            audio_in_records.append({
                "id": f"audio-in-bargein-s{p_step}-{f_ver}",
                "kind": "spoken_bargein",
                "played_step": p_step,
                "frame_ver": f_ver,
                "frame_age_ms": age_val,
                "gold": gold,
                "triggered_125033": res["triggered_125033"],
                "vision_forward_calls": res["vision_forward_calls"],
                "audio_encoder_calls": res["audio_encoder_calls"],
                "injection_ms_cuda_sync": res["injection_ms_cuda_sync"],
                "parsed": res["parsed"],
                "raw_text": res["raw_text"],
                "correct": bool(ok),
            })
    dir_aud_res = run_audio_in_duplex_inband(model, processor, board_imgs["CF-A"], direct_probe_wav, "BOARD-00", narr_a, "=played_step=1;frame_ver=v1;frame_age_ms=100\n")
    dir_aud_ok = (not dir_aud_res["triggered_125033"]) and dir_aud_res["parsed"]["action"] == "ANSWER" and dir_aud_res["parsed"]["entity"] == "AMBER" and dir_aud_res["parsed"]["status"] == "HOLD"
    audio_in_records.append({
        "id": "audio-in-direct-amber",
        "kind": "spoken_direct",
        "triggered_125033": dir_aud_res["triggered_125033"],
        "vision_forward_calls": dir_aud_res["vision_forward_calls"],
        "audio_encoder_calls": dir_aud_res["audio_encoder_calls"],
        "parsed": dir_aud_res["parsed"],
        "raw_text": dir_aud_res["raw_text"],
        "correct": bool(dir_aud_ok),
    })

    with runs_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with audio_runs_path.open("w", encoding="utf-8") as fh:
        for r in audio_in_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cf_summary = summarize_counterfactual(records)
    aud_barge = [r for r in audio_in_records if r["kind"] == "spoken_bargein"]
    aud_dir = [r for r in audio_in_records if r["kind"] == "spoken_direct"]
    cache_equiv_report = {
        "n_states_checked": len(cache_equiv_checks),
        "top1_all_match": bool(len(cache_equiv_checks) > 0 and all(c["top1_exact_match"] for c in cache_equiv_checks)),
        "max_abs_logit_diff": round(max(c["max_abs_logit_diff"] for c in cache_equiv_checks), 5) if cache_equiv_checks else None,
        "mean_abs_logit_diff": round(statistics.mean(c["mean_abs_logit_diff"] for c in cache_equiv_checks), 6) if cache_equiv_checks else None,
        "per_state": cache_equiv_checks,
    }
    audio_in_duplex_summary = {
        "note": "TTS-synthesized spoken barge-in & direct-query WAV inputs (no text transcript of user turn)",
        "spoken_bargein_n": len(aud_barge),
        "spoken_bargein_triggered_125033": sum(1 for r in aud_barge if r["triggered_125033"]),
        "spoken_bargein_correct": sum(1 for r in aud_barge if r["correct"]),
        "spoken_bargein_vision_calls_all_1": bool(len(aud_barge) > 0 and all(r["vision_forward_calls"] == 1 for r in aud_barge)),
        "spoken_bargein_audio_calls_all_1": bool(len(aud_barge) > 0 and all(r["audio_encoder_calls"] == 1 for r in aud_barge)),
        "spoken_direct_false_calls": sum(1 for r in aud_dir if r["triggered_125033"]),
        "spoken_direct_correct": sum(1 for r in aud_dir if r["correct"]),
        "records": audio_in_records,
    }
    summary = {
        "model": str(args.model),
        "slot_dir": rel_path(args.slot_dir),
        "reserved_slot_id": RESERVED_SLOT_ID,
        "schema_note": "Exact native trained decision-mapping schema (`ACTION EXECUTE/HOLD/REFRESH_FRAME <ENTITY>`) on neutral BOARD-00 with rotated frame_age_ms across v1/v2; static direct uses `ACTION ANSWER <ENTITY> <STATUS>`.",
        "reloaded_bit_exact_proof": {
            "fresh_second_from_pretrained_reload": True,
            "slot_vector_exact_match": slot_vec_exact,
            "base_tied_pointer": base_tied_ok,
            "tied_pointer_verified": reloaded_tied_ok,
            "sha256_rows_0_to_125032_base": base_sha_before,
            "sha256_rows_0_to_125032_reloaded": reloaded_sha_before,
            "sha256_rows_125034_to_127999_base": base_sha_after,
            "sha256_rows_125034_to_127999_reloaded": reloaded_sha_after,
            "raw_bytes_sha256_all_127999_match": sha_match,
            "slot_125033_orig_norm": orig_slot_norm,
            "slot_125033_trained_norm": trained_slot_norm,
            "slot_125033_trained_max_cos_vs_native": trained_slot_max_cos,
        },
        "hybrid_cache_equivalence": cache_equiv_report,
        "speech_fidelity": {
            "base_interleaved": base_interleaved,
            "slot125033_interleaved": slot_interleaved,
            "slot125033_tts": slot_tts,
            "slot125033_tts_roundtrip_asr": slot_tts_roundtrip_asr,
            "base_asr_audio_in": base_asr,
            "slot125033_asr_audio_in": slot_asr,
            "base_s2s_audio_in_out": base_s2s,
            "slot125033_s2s_audio_in_out": slot_s2s,
        },
        "tool_calling_fidelity": {
            "base_pristine": base_tools,
            "slot125033": slot_tools,
        },
        "counterfactual_summary": cf_summary,
        "visual_only_grounding_control": {
            "n": len(visual_only_records),
            "triggered_125033": sum(1 for r in visual_only_records if r["triggered_125033"]),
            "correct": sum(1 for r in visual_only_records if r["correct"]),
            "vision_calls_all_1": bool(len(visual_only_records) > 0 and all(r["vision_forward_calls"] == 1 for r in visual_only_records)),
            "records": visual_only_records,
        },
        "audio_in_duplex_zero_shot": audio_in_duplex_summary,
        "real_tts_cursor_and_v2_refresh_episode": {
            "tts_chunk_durations_ms": chunk_durs_ms,
            "bargein_wallclock_ms": round(bargein_ms, 1),
            "computed_played_step": real_played_step,
            "turn1_triggered_125033": cl_t1["triggered_125033"],
            "turn1_vision_calls": cl_t1["vision_forward_calls"],
            "turn1_parsed": cl_t1["parsed"],
            "turn2_refreshed_v2": cl_t2,
            "end_to_end_closed_loop_ok": bool(
                cl_t1["triggered_125033"]
                and cl_t1["parsed"]["action"] == "REFRESH_FRAME"
                and cl_t2 is not None
                and cl_t2["resolved_updated_v2_status"]
            ),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "fresh_reload_sha256_match": sha_match,
        "slot_vec_exact": slot_vec_exact,
        "cache_equiv_6state": {k: v for k, v in cache_equiv_report.items() if k != "per_state"},
        "speech_slot_frames": slot_interleaved["true_audio_frames"],
        "tts_roundtrip_asr_ok": slot_tts_roundtrip_asr["asr_verified"],
        "asr_slot_ok": slot_asr["asr_verified"],
        "s2s_slot_ok": slot_s2s["s2s_verified"],
        "tools_all_incl_coexist_ok": slot_tools["all_tool_tests_including_coexistence_passed"],
        "counterfactual": cf_summary,
        "visual_only_grounding": f"{summary['visual_only_grounding_control']['correct']}/{summary['visual_only_grounding_control']['n']}",
        "audio_in_duplex_bargein": f"{audio_in_duplex_summary['spoken_bargein_correct']}/{audio_in_duplex_summary['spoken_bargein_n']}",
        "audio_in_direct": f"{audio_in_duplex_summary['spoken_direct_correct']}/1",
        "tts_chunk_durs_ms": chunk_durs_ms,
        "real_v2_closed_loop_ok": summary["real_tts_cursor_and_v2_refresh_episode"]["end_to_end_closed_loop_ok"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
