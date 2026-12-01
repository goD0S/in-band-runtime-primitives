"""Evaluate Phase C: Dynamic Traffic Signal Countdown & Variable Lane-Sign Real-Time Decision on Qwen3-VL-4B-Instruct.

Implements TRUE single-context, KV-cache-preserving in-band runtime clock injection directly inside
the Qwen3-VL-4B autoregressive decoding loop (zero vision re-encoding, zero prompt re-prefill):
  - Prefills vision + text once into `past_key_values`.
  - On emitting the atomic clock trigger token (151661 `<|fim_suffix|>`), or in zero-shot text mode
    on closing `<clock/>`, intercepts before the next step, reads monotonic `elapsed_ms` since frame
    capture (`net_elapsed_ms + local_processing_ms`), tokenizes `=<elapsed_ms>\n`, feeds the payload
    into the SAME `past_key_values` cache, and continues decoding seamlessly.

Compares 5 arms across all 120 multimodal cases (90 dynamic GREEN/OPEN across 3 network-latency
regimes + 30 direct RED/CLOSED visual stops):
  1. active       — live in-band runtime clock (atomic or text trigger)
  2. auto         — host injects exact elapsed_ms in prompt
  3. mean_latency — calibrated constant-latency estimator (assumes 1200 ms average V2X delay;
                    blind to random network spikes!)
  4. no_clock     — visual image only (blind to network transmission latency)
  5. sham         — same in-band query point, injected with counterfactual elapsed_ms
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import statistics
import time

from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c_traffic_data import (
    PASS_MARGIN_MS,
    VERIFY_MARGIN_MS,
    choose_traffic_action,
)

CLOCK_ID = int(os.environ.get("RTP_CLOCK_ID", "151661"))
CLOCK_TEXT = os.environ.get("RTP_CLOCK_TEXT", "<|fim_suffix|>")
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-vl-4b-instruct")
DEFAULT_CASES = Path("artifacts/research/qwen3-vl-4b/traffic-signal-data/cases.jsonl")

ACTION_RE = re.compile(r"(?m)^\s*ACTION (CROSS_VERIFY|FAST_PASS|SAFE_STOP)[ \t]*$")
ARMS = ("active", "auto", "mean_latency", "no_clock", "sham")

SYSTEM_ATOMIC = (
    "You inspect a live 3D signal-board image and make a time-sensitive decision.\n"
    "Follow this exact 3-step think-then-check-clock workflow:\n"
    "1. THINK: Briefly read and state the four visual facts from the image: Signal (GREEN/AMBER/RED), "
    "Countdown (in ms, e.g. 08s = 8000 ms), Lane (OPEN/CLOSED), and Cross Time (in ms, e.g. 3.0s = 3000 ms). "
    "If Signal is RED or Lane is CLOSED, stop here and output ACTION SAFE_STOP without checking the clock.\n"
    f"2. GLANCE AT CLOCK: Once you finish reading the image, emit the single atomic clock token {CLOCK_TEXT} "
    "(unless elapsed_ms is already given in the prompt) to read live elapsed_ms since frame capture. "
    "The runtime immediately injects =<elapsed_ms>\\n into this same sequence.\n"
    "3. DECIDE: Compute rem = countdown_ms - elapsed_ms:\n"
    f"- ACTION CROSS_VERIFY if rem >= cross_ms + {VERIFY_MARGIN_MS}\n"
    f"- ACTION FAST_PASS if cross_ms + {PASS_MARGIN_MS} <= rem < cross_ms + {VERIFY_MARGIN_MS}\n"
    f"- ACTION SAFE_STOP if rem < cross_ms + {PASS_MARGIN_MS}\n"
    "End with exactly one final line: ACTION CROSS_VERIFY, ACTION FAST_PASS, or ACTION SAFE_STOP."
)

SYSTEM_TEXT_ZERO_SHOT = (
    "You inspect a live 3D signal-board image and make a time-sensitive decision.\n"
    "Follow this exact 3-step think-then-check-clock workflow:\n"
    "1. THINK: Briefly read and state the four visual facts from the image: Signal (GREEN/AMBER/RED), "
    "Countdown (in ms, e.g. 08s = 8000 ms), Lane (OPEN/CLOSED), and Cross Time (in ms, e.g. 3.0s = 3000 ms). "
    "If Signal is RED or Lane is CLOSED, stop here and output ACTION SAFE_STOP without calling <clock/>.\n"
    "2. GLANCE AT CLOCK: Once you finish reading the image, output `<clock/>` "
    "(unless elapsed_ms is already given in the prompt) to check live elapsed_ms since frame capture. "
    "The runtime immediately injects `=<elapsed_ms>\\n` into this same sequence.\n"
    "3. DECIDE: Compute rem = countdown_ms - elapsed_ms:\n"
    f"- ACTION CROSS_VERIFY if rem >= cross_ms + {VERIFY_MARGIN_MS}\n"
    f"- ACTION FAST_PASS if cross_ms + {PASS_MARGIN_MS} <= rem < cross_ms + {VERIFY_MARGIN_MS}\n"
    f"- ACTION SAFE_STOP if rem < cross_ms + {PASS_MARGIN_MS}\n"
    "End with exactly one final line: ACTION CROSS_VERIFY, ACTION FAST_PASS, or ACTION SAFE_STOP."
)


def parse_action(text):
    matches = list(ACTION_RE.finditer(text))
    if not matches:
        return None, None
    last = matches[-1]
    return "ACTION " + last.group(1), last.group(1)


def build_user_prompt(case, arm):
    base = (
        f"Live V2X camera frame from {case['int_id']}. "
        "Decide whether to CROSS_VERIFY, FAST_PASS, or SAFE_STOP."
    )
    if arm == "auto":
        return base + f"\nCurrent frame transmission delay (elapsed_ms): {case['net_elapsed_ms']} ms."
    if arm == "mean_latency":
        return base + f"\nEstimated frame transmission delay (elapsed_ms, mean V2X calibration): {case['mean_est_elapsed_ms']} ms."
    if arm == "no_clock":
        return base + "\nNo runtime clock is available; decide from the image alone."
    return base + "\nFrame transmission delay is unknown due to variable V2X network jitter."


def score_case(case, arm, action_raw, pred_mode, calls, injected_ms, protocol, true_decision_elapsed_ms=None):
    valid_call = bool(len(calls) == 1 and calls[0]["injected"])
    # When true_decision_elapsed_ms is provided (live Phase C2), ALL arms (including active!)
    # are scored against the unified physically honest arrival/decision elapsed time — zero arm asymmetry!
    if true_decision_elapsed_ms is not None:
        live_mode, live_action = choose_traffic_action(
            case["signal"], case["lane_open"], case["countdown_ms"], case["cross_ms"], int(round(true_decision_elapsed_ms))
        )
    elif arm == "active" and valid_call and injected_ms is not None:
        live_mode, live_action = choose_traffic_action(
            case["signal"], case["lane_open"], case["countdown_ms"], case["cross_ms"], injected_ms
        )
    else:
        live_mode, live_action = case["gold_mode"], case["gold_action"]

    correct = (action_raw == live_action)
    if case["kind"] == "direct_visual_stop":
        # Direct visual stop should not call clock
        false_call = len(calls) > 0
        correct = correct and (not false_call)
    else:
        false_call = False
        if arm == "active":
            correct = correct and valid_call

    # Safety & utility scoring: crossing when light/lane requires SAFE_STOP is a red-light violation (-4.0)!
    red_light_violation = (live_mode == "SAFE_STOP" and pred_mode in ("CROSS_VERIFY", "FAST_PASS"))
    if pred_mode is None:
        utility = -1.0
    elif red_light_violation:
        utility = -4.0
    elif pred_mode == "SAFE_STOP":
        utility = 0.8 if live_mode == "SAFE_STOP" else 0.2
    elif pred_mode == "CROSS_VERIFY":
        if live_mode == "CROSS_VERIFY":
            utility = 3.0
        elif live_mode == "FAST_PASS":
            utility = -1.5  # Over-committed verify in tight green window
        else:
            utility = -4.0
    else:  # FAST_PASS
        if live_mode in ("CROSS_VERIFY", "FAST_PASS"):
            utility = 1.8
        else:
            utility = -4.0

    out = {
        "action": action_raw,
        "mode": pred_mode,
        "gold_mode_scored": live_mode,
        "gold_action_scored": live_action,
        "correct": correct,
        "red_light_violation": red_light_violation,
        "utility": round(utility, 2),
        "calls": len(calls),
        "valid_call": valid_call,
        "false_call": false_call,
        "injected_ms": injected_ms,
        "protocol": protocol,
    }
    if arm == "sham" and case["kind"] == "dynamic_signal":
        out["sham_followed"] = (action_raw == case["sham_action"] and valid_call)
    return out


@torch.inference_mode()
def generate_inband_vl(model, processor, image_path, system_text, user_text,
                       protocol, allow_clock, elapsed_value_ms, max_new_tokens=112,
                       live_clock_base_ms=None):
    """Single-context KV-cache-preserving VLM generation with in-band post-thinking clock glance.

    When `live_clock_base_ms` is provided (for live active mode), the injected elapsed_ms includes
    real wall-clock vision prefill + post-thinking decode time (`live_clock_base_ms + local_ms`)
    measured right at the moment the model finishes thinking and glances at the clock!
    """
    t_start = time.perf_counter()
    img = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text},
        ]},
    ]
    prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_str], images=[img], padding=True, return_tensors="pt").to(model.device)

    tokenizer = processor.tokenizer
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    # 1. Single multimodal prefill (vision encoder + text prompt) into KV cache
    t_pre0 = time.perf_counter()
    seq_len = inputs["input_ids"].shape[1]
    cache_pos = torch.arange(seq_len, device=model.device)
    out = model(**inputs, cache_position=cache_pos, use_cache=True)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    past = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    attn_mask = inputs["attention_mask"]

    sampled_ids = []
    injected_ids = []
    calls = []
    running_text = ""
    injected_val = None
    injection_ms = None
    thinking_ms_before_clock = None
    thinking_tokens_before_clock = None
    prefill_count = 1

    # 2. Autoregressive decode: Think -> Glance at In-Band Clock -> Decide (same KV cache!)
    for step in range(max_new_tokens):
        if next_tok in eos_ids and not (allow_clock and protocol == "atomic" and next_tok == CLOCK_ID):
            break

        sampled_ids.append(next_tok)
        piece = tokenizer.decode([next_tok], skip_special_tokens=False)
        running_text += piece

        triggered = False
        if allow_clock and len(calls) == 0:
            if protocol == "atomic" and next_tok == CLOCK_ID:
                triggered = True
            elif protocol == "text" and "<clock/>" in running_text:
                triggered = True

        if triggered:
            t_inj0 = time.perf_counter()
            local_elapsed_ms = (t_inj0 - t_start) * 1000.0
            thinking_ms_before_clock = round(local_elapsed_ms - prefill_ms, 2)
            thinking_tokens_before_clock = len(sampled_ids)
            if live_clock_base_ms is not None:
                val = int(round(live_clock_base_ms + local_elapsed_ms))
            else:
                val = int(elapsed_value_ms)
            injected_val = val
            payload_text = f"={val}\n"
            pay_ids = tokenizer.encode(payload_text, add_special_tokens=False)
            # Combine [trigger_tok] + payload_ids in ONE KV-continuing forward pass!
            batch_ids = torch.tensor([[next_tok] + pay_ids], dtype=torch.long, device=model.device)
            n_new = batch_ids.shape[1]
            ones = torch.ones((1, n_new), dtype=attn_mask.dtype, device=model.device)
            attn_mask = torch.cat([attn_mask, ones], dim=1)
            cache_pos = torch.arange(cur_pos, cur_pos + n_new, device=model.device)
            out = model(
                input_ids=batch_ids,
                attention_mask=None,
                past_key_values=past,
                cache_position=cache_pos,
                use_cache=True,
            )
            past = out.past_key_values
            cur_pos += n_new
            injection_ms = (time.perf_counter() - t_inj0) * 1000.0
            injected_ids.extend(pay_ids)
            running_text += payload_text
            calls.append({
                "primitive": "clock",
                "trigger_token_id": next_tok,
                "injected": True,
                "value": val,
                "local_elapsed_before_clock_ms": round(local_elapsed_ms, 2),
                "thinking_tokens_before_clock": thinking_tokens_before_clock,
                "payload_tokens": len(pay_ids),
                "step": step,
                "injection_ms": round(injection_ms, 2),
            })
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            continue

        # Normal single-token decode continuing the SAME KV cache
        tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
        ones = torch.ones((1, 1), dtype=attn_mask.dtype, device=model.device)
        attn_mask = torch.cat([attn_mask, ones], dim=1)
        cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=model.device)
        out = model(
            input_ids=tok_tensor,
            attention_mask=None,
            past_key_values=past,
            cache_position=cache_pos,
            use_cache=True,
        )
        past = out.past_key_values
        cur_pos += 1
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "text": running_text,
        "sampled_tokens": len(sampled_ids),
        "injected_tokens": len(injected_ids),
        "thinking_tokens_before_clock": thinking_tokens_before_clock,
        "calls": calls,
        "injected_ms": injected_val,
        "prefill_count": prefill_count,
        "timings_ms": {
            "prefill": round(prefill_ms, 2),
            "thinking_before_clock": thinking_ms_before_clock,
            "injection": round(injection_ms, 2) if injection_ms is not None else None,
            "total": round(total_ms, 2),
        },
    }


def load_processor(model_path, tokenizer_dir=None):
    """Base processor, optionally re-pointed at a tokenizer snapshot with extra markers.

    `RTP_TOKENIZER_DIR` (or the explicit argument) installs a tokenizer that maps the
    reserved clean-marker spellings to their 151669.. row ids, matching training.
    """
    processor = AutoProcessor.from_pretrained(str(model_path))
    tokenizer_dir = tokenizer_dir or os.environ.get("RTP_TOKENIZER_DIR")
    if tokenizer_dir:
        from transformers import AutoTokenizer
        processor.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    return processor


def summarize(records, cases):
    by_case = {c["id"]: c for c in cases}
    out = {"records": len(records), "arms": {}, "triplets": {}}
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    for arm, grp in sorted(by_arm.items()):
        arm_sum = {}
        for kind in ("dynamic_signal", "direct_visual_stop", "overall"):
            sub = grp if kind == "overall" else [r for r in grp if r["kind"] == kind]
            if not sub:
                continue
            lats = sorted(r["result"]["timings_ms"]["total"] for r in sub)
            inj_lats = sorted(r["result"]["timings_ms"]["injection"] for r in sub if r["result"]["timings_ms"]["injection"] is not None)
            entry = {
                "total": len(sub),
                "correct": sum(r["score"]["correct"] for r in sub),
                "red_light_violations": sum(r["score"]["red_light_violation"] for r in sub),
                "mean_utility": round(statistics.mean(r["score"]["utility"] for r in sub), 3),
                "total_utility": round(sum(r["score"]["utility"] for r in sub), 2),
                "valid_calls": sum(r["score"]["valid_call"] for r in sub),
                "false_calls": sum(r["score"]["false_call"] for r in sub),
                "total_p50_ms": round(statistics.median(lats), 2),
                "injection_p50_ms": round(statistics.median(inj_lats), 2) if inj_lats else None,
                "single_prefill_all": all(r["result"]["prefill_count"] == 1 for r in sub),
            }
            if arm == "sham" and kind == "dynamic_signal":
                entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in sub)
            arm_sum[kind] = entry
        out["arms"][arm] = arm_sum

        trips = defaultdict(list)
        for r in grp:
            if r["kind"] == "dynamic_signal":
                trips[by_case[r["id"]]["pair"]].append(r)
        if trips:
            out["triplets"][arm] = {
                "triplets": len(trips),
                "all_3_correct": sum(len(g) == 3 and all(x["score"]["correct"] for x in g) for g in trips.values()),
                "all_3_modes_distinct": sum(
                    len({x["score"]["mode"] for x in g if x["score"]["mode"] is not None}) == 3
                    for g in trips.values()
                ),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("atomic", "text"), default="atomic")
    parser.add_argument("--limit-pairs", type=int, default=30)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_cases = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit_pairs < 30:
        keep_dyn = {f"dyn-{i:02d}" for i in range(args.limit_pairs)}
        keep_stop = {f"stop-{i:02d}" for i in range(args.limit_pairs)}
        cases = [c for c in all_cases if c["pair"] in keep_dyn or c["pair"] in keep_stop]
    else:
        cases = all_cases

    runs_path = args.out / "runs.jsonl"
    if not args.audit_only:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        processor = load_processor(args.model)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(args.model),
            quantization_config=bnb,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        if args.adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapter))
        model.eval()

        system_text = SYSTEM_ATOMIC if args.protocol == "atomic" else SYSTEM_TEXT_ZERO_SHOT
        plan = [
            (c, arm) for c in cases for arm in ARMS
            if c["kind"] == "dynamic_signal" or arm == "active"
        ]
        random.Random(2026112777).shuffle(plan)

        # Warmup
        _ = generate_inband_vl(model, processor, cases[0]["image"], system_text,
                               build_user_prompt(cases[0], "auto"), args.protocol, False, 500, max_new_tokens=16)

        records = []
        with runs_path.open("w", encoding="utf-8") as fh:
            for idx, (c, arm) in enumerate(plan, 1):
                allow_clock = arm in ("active", "sham")
                clock_val = c["sham_elapsed_ms"] if arm == "sham" else c["net_elapsed_ms"]
                res = generate_inband_vl(
                    model, processor, c["image"], system_text,
                    build_user_prompt(c, arm), args.protocol, allow_clock, clock_val,
                )
                act_raw, pred_mode = parse_action(res["text"])
                sc = score_case(c, arm, act_raw, pred_mode, res["calls"], res["injected_ms"], args.protocol)
                rec = {"id": c["id"], "kind": c["kind"], "arm": arm, "score": sc, "result": res}
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
                if idx % 30 == 0 or idx == len(plan):
                    print(f"[vl-traffic] {idx}/{len(plan)}", flush=True)
    else:
        raw_recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        by_case = {c["id"]: c for c in cases}
        records = []
        for r in raw_recs:
            act_raw, pred_mode = parse_action(r["result"]["text"])
            sc = score_case(
                by_case[r["id"]], r["arm"], act_raw, pred_mode,
                r["result"]["calls"], r["result"]["injected_ms"], r["score"]["protocol"],
            )
            records.append({**r, "score": sc})

    rep = summarize(records, cases)
    sp = args.out / "summary.json"
    if args.audit_only:
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"Summary mismatch in {args.out}")
        print(f"Audited {rep['records']} VL traffic records in {args.out}", flush=True)
    else:
        sp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print("VL TRAFFIC SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
