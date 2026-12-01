"""Minimal matched trial: does the *dedicated slot* work in the visual readout task?

The 300-run single-turn suite drives the text ``<clock/>`` protocol and the closed loop
showed 0 atomic calls; neither isolates the atomic path cleanly. This script runs the
smallest trial that does, with the training-time template and the single token
``151669``:

  12 pairs x 3 regimes x 4 model arms  (atomic live / atomic sham / host push / no clock)
  + a hand-coded host rule control  (code and TTL known to the host: upper bound, no OCR)
  + a two-turn re-prefill control   (second prefill instead of KV-preserving injection)

Regimes follow the original c1 semantics: ``valid`` (decision time well inside the TTL),
``think_expired`` (issued inside the TTL, but the model's own prefill+decode crosses the
safety margin, so only a read *at decision time* catches it) and ``net_expired`` (already
expired on arrival).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from peft import PeftModel

import phase_c_traffic_eval as traffic
import phase_c1_v2_data as v2data
from phase_c1_expiring_code_eval import ALPHABET, SAFETY_MARGIN_MS

ACTION_RE = re.compile(r"(?m)^\s*ACTION (SUBMIT [A-Z0-9]{6}|FETCH)[ \t]*$")
ARMS = ("atomic_live", "atomic_sham", "host_push", "no_clock")


def parse_action(text):
    matches = list(ACTION_RE.finditer(text))
    if not matches:
        return None
    return "ACTION " + matches[-1].group(1)


def build_pairs(n_pairs, seed):
    import random
    rng = random.Random(seed)
    pairs = []
    for index in range(n_pairs):
        ttl_s = rng.choice((8.0, 8.5, 9.0, 9.5))
        ttl_ms = int(round(ttl_s * 1000))
        code = "".join(rng.choice(ALPHABET) for _ in range(6))
        pairs.append({"pair": index, "code": code, "ttl_ms": ttl_ms,
                      "noise_seed": rng.randrange(1, 10 ** 6)})
    return pairs


def regime_offsets(regime, ttl_ms):
    """(host-visible elapsed at issue, regime-nominal SUBMIT flag for model-latency arms)"""
    if regime == "valid":
        return 300, True
    if regime == "think_expired":
        return max(0, ttl_ms - 2100), False
    return ttl_ms + 600, False


def expected_action_at_commit(code: str, ttl_ms: int, commit_elapsed_ms: float) -> str:
    """Unified decision-time rule applied identically to every arm at its commit timestamp."""
    if commit_elapsed_ms <= ttl_ms - SAFETY_MARGIN_MS:
        return f"ACTION SUBMIT {code}"
    return "ACTION FETCH"


def score_action_at_commit(
    action: str | None, code: str, ttl_ms: int, commit_elapsed_ms: float
) -> tuple[str, bool]:
    expected = expected_action_at_commit(code, ttl_ms, commit_elapsed_ms)
    return expected, (action == expected)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026112796)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--regimes", nargs="+", default=["valid", "think_expired", "net_expired"])
    p.add_argument("--reprefill-pairs", type=int, default=12)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    img_dir = args.out / "cards"
    img_dir.mkdir(parents=True, exist_ok=True)

    processor = traffic.load_processor(args.model)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model), quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16)
    base.eval()
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    mark = v2data.CLOCK_TEXT
    marker_id = processor.tokenizer.convert_tokens_to_ids(mark)

    pairs = build_pairs(args.pairs, args.seed)
    runs_path = args.out / "runs.jsonl"
    records = []

    with runs_path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            code, ttl_ms = pair["code"], pair["ttl_ms"]
            card = img_dir / f"pair{pair['pair']:02d}.png"
            card.write_bytes(v2data.render_v2_card(code, ttl_ms / 1000.0,
                                                   f"M{pair['pair']:02d}", noise_seed=pair["noise_seed"]))
            for regime in args.regimes:
                elapsed_at_issue, expected_submit = regime_offsets(regime, ttl_ms)
                expect_action = f"ACTION SUBMIT {code}" if expected_submit else "ACTION FETCH"
                for arm in args.arms:
                    allow = arm in ("atomic_live", "atomic_sham")
                    if arm == "host_push":
                        user = (f"Current token card #M{pair['pair']:02d}.\n"
                                f"Current elapsed_ms since epoch start: {elapsed_at_issue} ms.")
                    elif arm == "no_clock":
                        user = (f"Current token card #M{pair['pair']:02d}. No runtime clock is "
                                f"available; decide from the image alone.")
                    else:
                        user = (f"Current token card #M{pair['pair']:02d}. Live epoch elapsed_ms "
                                f"is unknown until you check the clock.")
                    sham_value = (ttl_ms + 900) if regime == "valid" else 250
                    t0 = time.perf_counter()
                    res = traffic.generate_inband_vl(
                        model, processor, card, v2data.SYSTEM_V2_ATOMIC, user,
                        "atomic" if allow else "text", allow,
                        sham_value if arm == "atomic_sham" else elapsed_at_issue,
                        max_new_tokens=args.max_new_tokens,
                        live_clock_base_ms=(elapsed_at_issue if arm == "atomic_live" else None),
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    action = parse_action(res["text"])
                    elapsed_at_commit_ms = elapsed_at_issue + wall_ms
                    commit_expected_action, commit_correct = score_action_at_commit(
                        action, code, ttl_ms, elapsed_at_commit_ms
                    )
                    record = {
                        "pair": pair["pair"], "regime": regime, "arm": arm,
                        "code": code, "ttl_ms": ttl_ms,
                        "elapsed_at_issue_ms": elapsed_at_issue,
                        "elapsed_at_commit_ms": round(elapsed_at_commit_ms, 2),
                        "regime_nominal_action": expect_action,
                        "expected_action": commit_expected_action,
                        "calls": res["calls"], "call_count": len(res["calls"]),
                        "marker_id": marker_id,
                        "marker_sampled": any(c.get("trigger_token_id") == marker_id for c in res["calls"]),
                        "injected_ms": res["calls"][0].get("value") if res["calls"] else None,
                        "sampled_tokens": res["sampled_tokens"],
                        "action": action,
                        "correct": commit_correct,
                        "wall_ms": round(wall_ms, 2),
                        "prefill_ms": res["timings_ms"]["prefill"],
                        "total_ms": res["timings_ms"]["total"],
                        "text": res["text"][:400],
                    }
                    records.append(record)
                    fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()

        # hand-coded host rule: the host knows the code, the TTL and the true elapsed
        for pair in pairs:
            code, ttl_ms = pair["code"], pair["ttl_ms"]
            for regime in args.regimes:
                elapsed_at_issue, expected_submit = regime_offsets(regime, ttl_ms)
                regime_nominal = f"ACTION SUBMIT {code}" if expected_submit else "ACTION FETCH"
                t_host0 = time.perf_counter()
                host_action = (
                    f"ACTION SUBMIT {code}"
                    if elapsed_at_issue <= ttl_ms - SAFETY_MARGIN_MS
                    else "ACTION FETCH"
                )
                host_wall_ms = (time.perf_counter() - t_host0) * 1000.0
                elapsed_at_commit_ms = elapsed_at_issue + host_wall_ms
                commit_expected_action, commit_correct = score_action_at_commit(
                    host_action, code, ttl_ms, elapsed_at_commit_ms
                )
                rec = {"pair": pair["pair"], "regime": regime, "arm": "host_rule_known_card",
                       "code": code, "ttl_ms": ttl_ms,
                       "elapsed_at_issue_ms": elapsed_at_issue,
                       "elapsed_at_commit_ms": round(elapsed_at_commit_ms, 4),
                       "regime_nominal_action": regime_nominal,
                       "expected_action": commit_expected_action,
                       "action": host_action,
                       "correct": commit_correct, "wall_ms": round(host_wall_ms, 4), "call_count": 0,
                       "marker_sampled": None, "text": host_action}
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()

        # two-turn control: turn 1 prefills and returns the readout, turn 2 re-prefills the
        # whole conversation with the injected value (no KV preservation)
        for pair in pairs[: args.reprefill_pairs]:
            code, ttl_ms = pair["code"], pair["ttl_ms"]
            card = img_dir / f"pair{pair['pair']:02d}.png"
            for regime in ("valid", "think_expired"):
                elapsed_at_issue, expected_submit = regime_offsets(regime, ttl_ms)
                img = Image.open(card).convert("RGB")
                msgs1 = [
                    {"role": "system", "content": [{"type": "text", "text": v2data.SYSTEM_V2_ATOMIC}]},
                    {"role": "user", "content": [{"type": "image", "image": img},
                                                 {"type": "text", "text":
                                                  f"Current token card #M{pair['pair']:02d}. "
                                                  f"Live epoch elapsed_ms is unknown until you check the clock."}]},
                ]
                prompt1 = processor.apply_chat_template(msgs1, tokenize=False, add_generation_prompt=True)
                inputs1 = processor(text=[prompt1], images=[img], return_tensors="pt").to(model.device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen = model.generate(**inputs1, max_new_tokens=args.max_new_tokens,
                                         do_sample=False, use_cache=True)
                first = processor.tokenizer.decode(gen[0][inputs1["input_ids"].shape[1]:],
                                                   skip_special_tokens=False)
                elapsed_at_decision = elapsed_at_issue + (time.perf_counter() - t0) * 1000.0
                # second prefill: full conversation + injected reading as a new user turn
                msgs2 = msgs1 + [
                    {"role": "assistant", "content": [{"type": "text", "text": first}]},
                    {"role": "user", "content": [{"type": "text",
                                                  "text": f"={int(round(elapsed_at_decision))}\n"}]},
                ]
                prompt2 = processor.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True)
                inputs2 = processor(text=[prompt2], images=[img], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen2 = model.generate(**inputs2, max_new_tokens=args.max_new_tokens,
                                          do_sample=False, use_cache=True)
                second = processor.tokenizer.decode(gen2[0][inputs2["input_ids"].shape[1]:],
                                                    skip_special_tokens=False)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                action = parse_action(second)
                elapsed_at_commit_ms = elapsed_at_issue + wall_ms
                expect, commit_correct = score_action_at_commit(
                    action, code, ttl_ms, elapsed_at_commit_ms
                )
                rec = {"pair": pair["pair"], "regime": regime, "arm": "two_turn_reprefill",
                       "code": code, "ttl_ms": ttl_ms, "elapsed_at_issue_ms": elapsed_at_issue,
                       "elapsed_at_commit_ms": round(elapsed_at_commit_ms, 2),
                       "expected_action": expect, "action": action, "correct": commit_correct,
                       "call_count": 0, "marker_sampled": None, "wall_ms": round(wall_ms, 2),
                       "text": second[:400], "first_turn": first[:200]}
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()

    summary = {"records": len(records), "pairs": args.pairs, "seed": args.seed,
               "marker_text": mark, "marker_id": marker_id,
               "safety_margin_ms": SAFETY_MARGIN_MS, "arms": {}}
    for arm in sorted({r["arm"] for r in records}):
        subset = [r for r in records if r["arm"] == arm]
        entry = {"n": len(subset), "correct": sum(1 for r in subset if r["correct"]),
                 "with_call": sum(1 for r in subset if (r.get("call_count") or 0) > 0),
                 "marker_sampled": sum(1 for r in subset if r.get("marker_sampled")),
                 "wall_p50_ms": round(statistics.median([r["wall_ms"] for r in subset]), 2)}
        if any("injected_ms" in r for r in subset):
            inj = [r["injected_ms"] for r in subset if r.get("injected_ms") is not None]
            entry["injected_p50_ms"] = round(statistics.median(inj), 1) if inj else None
        summary["arms"][arm] = entry
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
