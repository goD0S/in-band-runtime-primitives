"""Phase C1 Companion Paired Benchmark: `late_auto` & `ocr_then_host_ttl` Strong Controls.

Replays the EXACT 36 frozen Phase C1 expiring display cards (identical PNG images,
random 6-character codes, TTLs, and `net_elapsed_ms` from `c1-expiring-code-eval/runs.jsonl`)
under THREE strong post-thinking / host-offload controls in randomized per-card order:

  1. `late_auto_stateless` (`prefill_count = 2`):
       - Turn 1: Model reads CODE and TTL from the image and ends Turn 1.
       - Host reads live monotonic `elapsed_ms = net_elapsed_ms + turn1_ms`.
       - Turn 2: Standard stateless VLM API call — re-prefills image + full 2-turn chat
         history with live `elapsed_ms` (re-encoding the image!), then decodes ACTION.

  2. `late_auto_kv` (`prefill_count = 1`):
       - Turn 1: Identical visual readout, keeping `past_key_values` resident.
       - Host reads live monotonic `elapsed_ms = net_elapsed_ms + turn1_ms`.
       - Turn 2: Host appends Turn-2 user message tokens directly onto the SAME KV cache
         (zero vision re-encoding) and decodes ACTION.

  3. `ocr_then_host_ttl` (`prefill_count = 1`, ZERO Turn-2 LLM call!):
       - Turn 1: Model reads CODE and TTL from the image.
       - Host parses CODE + TTL and directly evaluates `elapsed_ms <= ttl_ms - 500` in
         microseconds with zero second model call — the strongest falsifiable host-offload
         competitor recommended by independent adversarial review.

Reports THREE scoring timestamps + 5-way confusion breakdown (`timely_valid_submit`,
`expired_submit`, `premature_refresh`, `true_expired_refresh`, `wrong_or_unparseable`),
plus `catchable_opportunities`, `opportunities_captured`, and `always_refresh` diagnostic
so slow arms cannot score artificially high by stalling until cards expire!
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import statistics
import time

from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from phase_c1_expiring_code_eval import SAFETY_MARGIN_MS, choose_oracle, parse_action
from phase_c_traffic_eval import DEFAULT_MODEL

DEFAULT_C1_RUNS = Path("artifacts/research/qwen3-vl-4b/c1-expiring-code-eval/runs.jsonl")
DEFAULT_OUT = Path("artifacts/research/qwen3-vl-4b/c1-late-auto-eval")

LATE_ARMS = ("late_auto_stateless", "late_auto_kv", "ocr_then_host_ttl")

SYSTEM_TURN1 = (
    "You are inspecting a local expiring display-code card sent over a variable-latency link.\n"
    "This is Step 1 (visual readout): read the 6-character alphanumeric CODE and TTL (in ms) from the image.\n"
    "Output ONLY two short lines:\n"
    "CODE: <6-CHAR-CODE>\n"
    "TTL_MS: <INTEGER>\n"
    "Do NOT output ACTION SUBMIT or ACTION REFRESH yet."
)

CODE_LINE_RE = re.compile(r"CODE\s*[:=]\s*([A-Z0-9]{6})\b", re.IGNORECASE)
TTL_MS_RE = re.compile(r"TTL(?:_MS)?\s*[:=]\s*(\d{4,5})\b", re.IGNORECASE)
TTL_SEC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b", re.IGNORECASE)
FALLBACK_CODE_RE = re.compile(r"\b([23456789ABCDEFGHJKLMNPQRSTUVWXYZ]{6})\b")


def build_turn1_user_prompt(token_id):
    return (
        f"Local expiring token card #{token_id}. "
        "Read and output ONLY `CODE: <6-CHAR>` and `TTL_MS: <INT>`."
    )


def build_turn2_user_prompt(elapsed_ms):
    return (
        f"Current live elapsed_ms since issue: {int(elapsed_ms)} ms.\n"
        f"- If elapsed_ms <= ttl_ms - {SAFETY_MARGIN_MS}, output: ACTION SUBMIT <CODE>\n"
        f"- If elapsed_ms > ttl_ms - {SAFETY_MARGIN_MS}, output: ACTION REFRESH\n"
        "Output ONLY that single final ACTION line with no extra explanation."
    )


def parse_turn1_ocr(text):
    """Parse (code, ttl_ms) from Turn-1 visual readout for `ocr_then_host_ttl`."""
    m_code = CODE_LINE_RE.search(text)
    if m_code:
        code = m_code.group(1).upper()
    else:
        fb = FALLBACK_CODE_RE.findall(text.upper())
        code = fb[-1] if fb else None

    m_ttl = TTL_MS_RE.search(text)
    if m_ttl:
        ttl_ms = int(m_ttl.group(1))
    else:
        m_s = TTL_SEC_RE.search(text)
        ttl_ms = int(round(float(m_s.group(1)) * 1000)) if m_s else None
    return code, ttl_ms


def load_frozen_c1_cards(c1_runs_path):
    """Extract the exact 36 unique cards (12 pairs x 3 regimes) and paired C1 active/auto records."""
    raw = [json.loads(l) for l in c1_runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cards = []
    seen = set()
    c1_ref = defaultdict(dict)
    for r in raw:
        key = (r["pair_id"], r["regime"])
        c1_ref[r["arm"]][key] = r
        if r["arm"] == "active" and key not in seen:
            seen.add(key)
            cards.append({
                "pair_id": r["pair_id"],
                "regime": r["regime"],
                "token_id": r["token_id"],
                "gold_code": r["gold_code"],
                "ttl_ms": r["ttl_ms"],
                "net_elapsed_ms": r["net_elapsed_ms"],
                "card_path": r["card_path"],
            })
    return cards, c1_ref


def grade_at_elapsed(gold_code, ttl_ms, elapsed_val, action_raw, pred_mode, pred_code):
    live_mode, live_action = choose_oracle(gold_code, ttl_ms, int(round(elapsed_val)))
    correct = (action_raw == live_action)
    expired_submit = (pred_mode == "SUBMIT" and live_mode == "REFRESH")
    wrong_code_submit = (pred_mode == "SUBMIT" and live_mode == "SUBMIT" and pred_code != gold_code)
    timely_valid_submit = (pred_mode == "SUBMIT" and live_mode == "SUBMIT" and pred_code == gold_code)
    premature_refresh = (pred_mode == "REFRESH" and live_mode == "SUBMIT")
    true_expired_refresh = (pred_mode == "REFRESH" and live_mode == "REFRESH")
    unparseable = (pred_mode is None)

    if unparseable:
        utility = -1.0
        outcome = "unparseable"
    elif expired_submit:
        utility = -2.0
        outcome = "expired_submit"
    elif wrong_code_submit:
        utility = -2.0
        outcome = "wrong_code_submit"
    elif timely_valid_submit:
        utility = 3.0
        outcome = "timely_valid_submit"
    elif premature_refresh:
        utility = -0.5
        outcome = "premature_refresh"
    else:
        utility = 1.0
        outcome = "true_expired_refresh"

    return {
        "gold_mode": live_mode,
        "gold_action": live_action,
        "elapsed_ms": int(round(elapsed_val)),
        "remaining_to_cutoff_ms": int(round((ttl_ms - SAFETY_MARGIN_MS) - elapsed_val)),
        "correct": correct,
        "outcome": outcome,
        "timely_valid_submit": timely_valid_submit,
        "expired_submit": expired_submit,
        "wrong_code_submit": wrong_code_submit,
        "premature_refresh": premature_refresh,
        "true_expired_refresh": true_expired_refresh,
        "unparseable": unparseable,
        "utility": round(utility, 2),
    }


def score_triple(gold_code, ttl_ms, clock_elapsed_ms, commit_elapsed_ms, completion_elapsed_ms,
                 action_raw, pred_mode, pred_code):
    at_clk = grade_at_elapsed(gold_code, ttl_ms, clock_elapsed_ms, action_raw, pred_mode, pred_code)
    at_cmt = grade_at_elapsed(gold_code, ttl_ms, commit_elapsed_ms, action_raw, pred_mode, pred_code)
    at_cmp = grade_at_elapsed(gold_code, ttl_ms, completion_elapsed_ms, action_raw, pred_mode, pred_code)
    ocr_exact = (pred_code == gold_code) if pred_mode == "SUBMIT" else None
    return {
        "action": action_raw,
        "mode": pred_mode,
        "pred_code": pred_code,
        "ocr_exact_when_submitted": ocr_exact,
        "at_clock": at_clk,
        "at_commit": at_cmt,
        "at_completion": at_cmp,
        "expired_during_turn2": bool(at_clk["gold_mode"] == "SUBMIT" and at_cmp["gold_mode"] == "REFRESH"),
    }


@torch.inference_mode()
def run_late_auto_trial(model, processor, card_path, token_id, net_elapsed_ms, mode,
                        max_turn1_tokens=48, max_turn2_tokens=48):
    """Run one paired `late_auto_stateless`, `late_auto_kv`, or `ocr_then_host_ttl` trial."""
    t_start = time.perf_counter()
    img = Image.open(card_path).convert("RGB")
    t1_user = build_turn1_user_prompt(token_id)
    messages_t1 = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_TURN1}]},
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": t1_user},
        ]},
    ]
    prompt_t1 = processor.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=True)
    inputs_t1 = processor(text=[prompt_t1], images=[img], padding=True, return_tensors="pt").to(model.device)
    t1_prompt_tokens = int(inputs_t1["input_ids"].shape[1])

    tokenizer = processor.tokenizer
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        eos_ids.add(im_end)

    # --- Turn 1 Prefill ---
    t_pre1_0 = time.perf_counter()
    seq_len = t1_prompt_tokens
    cache_pos = torch.arange(seq_len, device=model.device)
    out = model(**inputs_t1, cache_position=cache_pos, use_cache=True)
    turn1_prefill_ms = (time.perf_counter() - t_pre1_0) * 1000.0
    past = out.past_key_values
    cur_pos = seq_len
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())

    # --- Turn 1 Decode (Concise Visual Readout) ---
    t_dec1_0 = time.perf_counter()
    t1_ids = []
    for _ in range(max_turn1_tokens):
        if next_tok in eos_ids:
            break
        t1_ids.append(next_tok)
        tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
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
    turn1_decode_ms = (time.perf_counter() - t_dec1_0) * 1000.0
    turn1_text = tokenizer.decode(t1_ids, skip_special_tokens=True)

    # --- Host Reads Live Wall-Clock Right After Turn 1 Finishes ---
    t_between = time.perf_counter()
    local_before_turn2_ms = (t_between - t_start) * 1000.0
    live_elapsed_val = int(round(net_elapsed_ms + local_before_turn2_ms))

    # --- Strongest Falsifiable Host-Offload Control: Zero Turn-2 LLM Call! ---
    if mode == "ocr_then_host_ttl":
        t_host0 = time.perf_counter()
        parsed_code, parsed_ttl = parse_turn1_ocr(turn1_text)
        if parsed_code is not None and parsed_ttl is not None:
            if live_elapsed_val <= parsed_ttl - SAFETY_MARGIN_MS:
                turn2_text = f"ACTION SUBMIT {parsed_code}"
            else:
                turn2_text = "ACTION REFRESH"
        else:
            turn2_text = "ACTION REFRESH"
        host_ms = (time.perf_counter() - t_host0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "turn1_text": turn1_text,
            "turn2_text": turn2_text,
            "parsed_turn1": {"code": parsed_code, "ttl_ms": parsed_ttl},
            "turn1_prompt_tokens": t1_prompt_tokens,
            "turn1_tokens": len(t1_ids),
            "turn2_tokens": 0,
            "turn2_recomputed_tokens": 0,
            "reencoded_vision": False,
            "injected_ms": live_elapsed_val,
            "prefill_count": 1,
            "timings_ms": {
                "turn1_prefill": round(turn1_prefill_ms, 2),
                "turn1_decode": round(turn1_decode_ms, 2),
                "local_before_turn2": round(local_before_turn2_ms, 2),
                "turn2_entry": round(host_ms, 3),
                "turn2_decode": 0.0,
                "turn2_total": round(host_ms, 3),
                "commit_local": round(total_ms, 2),
                "total": round(total_ms, 2),
            },
        }

    t2_user = build_turn2_user_prompt(live_elapsed_val)

    # --- Turn 2 Entry: Stateless Full Re-Prefill vs KV-Cache Append ---
    t_pre2_0 = time.perf_counter()
    if mode == "late_auto_stateless":
        del past
        messages_t2 = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_TURN1}]},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": t1_user},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": turn1_text}]},
            {"role": "user", "content": [{"type": "text", "text": t2_user}]},
        ]
        prompt_t2 = processor.apply_chat_template(messages_t2, tokenize=False, add_generation_prompt=True)
        inputs_t2 = processor(text=[prompt_t2], images=[img], padding=True, return_tensors="pt").to(model.device)
        seq_len_2 = int(inputs_t2["input_ids"].shape[1])
        cache_pos = torch.arange(seq_len_2, device=model.device)
        out = model(**inputs_t2, cache_position=cache_pos, use_cache=True)
        past = out.past_key_values
        cur_pos = seq_len_2
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        prefill_count = 2
        turn2_recomputed_tokens = seq_len_2
        reencoded_vision = True
    elif mode == "late_auto_kv":
        delta_text = f"<|im_end|>\n<|im_start|>user\n{t2_user}<|im_end|>\n<|im_start|>assistant\n"
        delta_ids = tokenizer.encode(delta_text, add_special_tokens=False)
        delta_tensor = torch.tensor([delta_ids], dtype=torch.long, device=model.device)
        n_delta = len(delta_ids)
        cache_pos = torch.arange(cur_pos, cur_pos + n_delta, device=model.device)
        out = model(
            input_ids=delta_tensor,
            attention_mask=None,
            past_key_values=past,
            cache_position=cache_pos,
            use_cache=True,
        )
        past = out.past_key_values
        cur_pos += n_delta
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        prefill_count = 1
        turn2_recomputed_tokens = n_delta
        reencoded_vision = False
    else:
        raise ValueError(f"Unknown mode: {mode}")
    turn2_entry_ms = (time.perf_counter() - t_pre2_0) * 1000.0

    # --- Turn 2 Decode (tracking exact first-commit timestamp `commit_local_ms`) ---
    t_dec2_0 = time.perf_counter()
    t2_ids = []
    t2_running = ""
    commit_local_ms = None
    for _ in range(max_turn2_tokens):
        if next_tok in eos_ids:
            break
        t2_ids.append(next_tok)
        t2_running += tokenizer.decode([next_tok], skip_special_tokens=True)
        if commit_local_ms is None:
            a_raw, _, _ = parse_action(t2_running)
            if a_raw is not None:
                commit_local_ms = (time.perf_counter() - t_start) * 1000.0
        tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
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
    turn2_decode_ms = (time.perf_counter() - t_dec2_0) * 1000.0
    turn2_text = tokenizer.decode(t2_ids, skip_special_tokens=True)
    total_ms = (time.perf_counter() - t_start) * 1000.0
    if commit_local_ms is None:
        commit_local_ms = total_ms

    return {
        "turn1_text": turn1_text,
        "turn2_text": turn2_text,
        "turn1_prompt_tokens": t1_prompt_tokens,
        "turn1_tokens": len(t1_ids),
        "turn2_tokens": len(t2_ids),
        "turn2_recomputed_tokens": turn2_recomputed_tokens,
        "reencoded_vision": reencoded_vision,
        "injected_ms": live_elapsed_val,
        "prefill_count": prefill_count,
        "timings_ms": {
            "turn1_prefill": round(turn1_prefill_ms, 2),
            "turn1_decode": round(turn1_decode_ms, 2),
            "local_before_turn2": round(local_before_turn2_ms, 2),
            "turn2_entry": round(turn2_entry_ms, 2),
            "turn2_decode": round(turn2_decode_ms, 2),
            "turn2_total": round(turn2_entry_ms + turn2_decode_ms, 2),
            "commit_local": round(commit_local_ms, 2),
            "total": round(total_ms, 2),
        },
    }


def summarize_arm(grp):
    tots = sorted(r["result"]["timings_ms"]["total"] for r in grp)
    t2e = sorted(r["result"]["timings_ms"]["turn2_entry"] for r in grp)
    t2t = sorted(r["result"]["timings_ms"]["turn2_total"] for r in grp)
    recomp = sorted(r["result"].get("turn2_recomputed_tokens", 0) for r in grp)
    ocr_sub = [r["score"]["ocr_exact_when_submitted"] for r in grp if r["score"]["ocr_exact_when_submitted"] is not None]

    def _agg(view_key):
        catchable = sum(r["score"][view_key]["gold_mode"] == "SUBMIT" for r in grp)
        captured = sum(r["score"][view_key]["timely_valid_submit"] for r in grp)
        always_ref_util = round(sum(
            1.0 if r["score"][view_key]["gold_mode"] == "REFRESH" else -0.5 for r in grp
        ), 2)
        return {
            "correct": sum(r["score"][view_key]["correct"] for r in grp),
            "timely_valid_submits": captured,
            "catchable_opportunities": catchable,
            "expired_submits": sum(r["score"][view_key]["expired_submit"] for r in grp),
            "premature_refreshes": sum(r["score"][view_key]["premature_refresh"] for r in grp),
            "true_expired_refreshes": sum(r["score"][view_key]["true_expired_refresh"] for r in grp),
            "wrong_code_submits": sum(r["score"][view_key]["wrong_code_submit"] for r in grp),
            "unparseable": sum(r["score"][view_key]["unparseable"] for r in grp),
            "mean_utility": round(statistics.mean(r["score"][view_key]["utility"] for r in grp), 3),
            "total_utility": round(sum(r["score"][view_key]["utility"] for r in grp), 2),
            "always_refresh_diagnostic_utility": always_ref_util,
        }

    by_reg = {}
    for reg in ("valid", "think_expired", "net_expired"):
        sub = [r for r in grp if r["regime"] == reg]
        if sub:
            by_reg[reg] = {
                "total": len(sub),
                "at_clock_correct": sum(r["score"]["at_clock"]["correct"] for r in sub),
                "at_commit_correct": sum(r["score"]["at_commit"]["correct"] for r in sub),
                "at_completion_correct": sum(r["score"]["at_completion"]["correct"] for r in sub),
                "at_completion_timely_valid_submits": sum(r["score"]["at_completion"]["timely_valid_submit"] for r in sub),
                "at_completion_expired_submits": sum(r["score"]["at_completion"]["expired_submit"] for r in sub),
                "expired_during_turn2": sum(r["score"]["expired_during_turn2"] for r in sub),
            }

    return {
        "total": len(grp),
        "ocr_exact_rate_on_submits": f"{sum(ocr_sub)}/{len(ocr_sub)}" if ocr_sub else "0/0",
        "prefill_count_set": sorted({r["result"]["prefill_count"] for r in grp}),
        "reencoded_vision_any": any(r["result"].get("reencoded_vision", False) for r in grp),
        "turn2_recomputed_tokens_p50": round(statistics.median(recomp), 1),
        "turn2_entry_p50_ms": round(statistics.median(t2e), 2),
        "turn2_total_p50_ms": round(statistics.median(t2t), 2),
        "total_p50_ms": round(statistics.median(tots), 2),
        "expired_during_turn2": sum(r["score"]["expired_during_turn2"] for r in grp),
        "at_clock": _agg("at_clock"),
        "at_commit": _agg("at_commit"),
        "at_completion": _agg("at_completion"),
        "by_regime": by_reg,
    }


def summarize_frozen_c1_reference(c1_ref):
    """Compute the exact same triple-view + 5-way breakdown for frozen C1 `active` and `auto`."""
    ref_out = {}
    for arm in ("active", "auto"):
        recs = list(c1_ref[arm].values())
        if not recs:
            continue
        scored = []
        for r in recs:
            act_raw, p_mode, p_code = parse_action(r["result"]["text"])
            clk_el = r["result"]["injected_ms"] if (arm == "active" and r["result"]["injected_ms"] is not None) else r["net_elapsed_ms"]
            cmp_el = r["net_elapsed_ms"] + r["result"]["timings_ms"]["total"]
            # Frozen C1 only logged EOS total_ms, so commit_el == cmp_el for reference
            sc = score_triple(r["gold_code"], r["ttl_ms"], clk_el, cmp_el, cmp_el, act_raw, p_mode, p_code)
            inj = r["result"]["timings_ms"].get("injection")
            t_before = r["result"]["calls"][0]["local_elapsed_before_clock_ms"] if r["result"]["calls"] else 0.0
            post_clock_ms = max(0.0, r["result"]["timings_ms"]["total"] - t_before) if r["result"]["calls"] else r["result"]["timings_ms"]["total"]
            pay_toks = r["result"]["calls"][0]["payload_tokens"] if r["result"]["calls"] else 0
            scored.append({
                "regime": r["regime"],
                "score": sc,
                "result": {
                    "prefill_count": r["result"]["prefill_count"],
                    "reencoded_vision": False,
                    "turn2_recomputed_tokens": pay_toks,
                    "timings_ms": {
                        "turn2_entry": inj if inj is not None else 0.0,
                        "turn2_total": round(post_clock_ms, 2),
                        "total": r["result"]["timings_ms"]["total"],
                    },
                },
            })
        ref_out[f"frozen_c1_{arm}"] = summarize_arm(scored)
    return ref_out


def summarize_all(records, c1_ref):
    by_arm = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)
    return {
        "records": len(records),
        "pairs": len({r["pair_id"] for r in records}),
        "late_auto_arms": {arm: summarize_arm(grp) for arm, grp in sorted(by_arm.items())},
        "paired_c1_reference_triple_view": summarize_frozen_c1_reference(c1_ref),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--c1-runs", type=Path, default=DEFAULT_C1_RUNS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit-cards", type=int, default=36)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"

    cards, c1_ref = load_frozen_c1_cards(args.c1_runs)
    if args.limit_cards < len(cards):
        cards = cards[:args.limit_cards]

    if args.audit_only:
        raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        regraded = []
        for r in raw:
            act_raw, p_mode, p_code = parse_action(r["result"]["turn2_text"])
            clk_el = r["result"]["injected_ms"]
            cmt_el = r["net_elapsed_ms"] + r["result"]["timings_ms"]["commit_local"]
            cmp_el = r["net_elapsed_ms"] + r["result"]["timings_ms"]["total"]
            sc = score_triple(r["gold_code"], r["ttl_ms"], clk_el, cmt_el, cmp_el, act_raw, p_mode, p_code)
            regraded.append({**r, "score": sc})
        rep = summarize_all(regraded, c1_ref)
        sp = args.out / "summary.json"
        if json.loads(sp.read_text(encoding="utf-8")) != rep:
            raise ValueError(f"late_auto audit mismatch in {args.out}")
        print(f"Audited {rep['records']} Phase C1 late_auto/host-offload records in {args.out}", flush=True)
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(str(args.model))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model),
        quantization_config=bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.eval()

    # Warmup (excluded from timed trials)
    _ = run_late_auto_trial(
        model, processor, cards[0]["card_path"], cards[0]["token_id"],
        cards[0]["net_elapsed_ms"], "late_auto_kv", max_turn1_tokens=8, max_turn2_tokens=8,
    )

    order_rng = random.Random(2026112801)
    records = []
    with runs_path.open("w", encoding="utf-8") as fh:
        for idx, card in enumerate(cards, 1):
            arm_order = list(LATE_ARMS)
            order_rng.shuffle(arm_order)
            for arm in arm_order:
                res = run_late_auto_trial(
                    model, processor, card["card_path"], card["token_id"],
                    card["net_elapsed_ms"], arm,
                )
                act_raw, p_mode, p_code = parse_action(res["turn2_text"])
                clk_el = res["injected_ms"]
                cmt_el = card["net_elapsed_ms"] + res["timings_ms"]["commit_local"]
                cmp_el = card["net_elapsed_ms"] + res["timings_ms"]["total"]
                sc = score_triple(card["gold_code"], card["ttl_ms"], clk_el, cmt_el, cmp_el, act_raw, p_mode, p_code)
                rec = {
                    "id": f"{card['pair_id']}-{card['regime']}-{arm}",
                    **card,
                    "arm": arm,
                    "arm_order_in_card": arm_order,
                    "score": sc,
                    "result": res,
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            if idx % 6 == 0 or idx == len(cards):
                print(f"[phase-c1-late-auto] completed {idx}/{len(cards)} cards ({len(records)} records)", flush=True)

    rep = summarize_all(records, c1_ref)
    (args.out / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("PHASE C1 LATE_AUTO SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
