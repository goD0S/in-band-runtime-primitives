"""Generate Stage P3 dataset: 4-Mode Time-Conditioned Adaptive Policy on Qwen3-4B.

Generalizes binary deadline stopping into continuous/multi-regime behavioral modulation:
  1. ACTION DEEP Rxx LABEL  (+3.0 utility, requires rem >= deep_ms + 900)
  2. ACTION FAST Rxx LABEL  (+1.5 utility, when no DEEP fits, requires rem >= fast_ms + 600)
  3. ACTION WRAP            (+1.0 utility once, when no FAST fits, not yet wrapped, rem >= 450)
  4. ACTION READY           (clean checkpoint handoff when rem < 450 or already wrapped)

All prompts use Qwen3-4B native chat tags (<|im_start|>...<|im_end|>) and the
verified non-degenerate pretrained FIM clock token 151661 (<|fim_suffix|>).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from prelora_data import LABELS

CLOCK_ID = 151661
CLOCK_TEXT = "<|fim_suffix|>"
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507")
DEFAULT_OUT = Path("artifacts/research/qwen3-4b/p3-adaptive-data")

DEEP_MARGIN_MS = 900
FAST_MARGIN_MS = 600
WRAP_MIN_MS = 450

SYSTEM = (
    "You are an adaptive time-budgeted operations assistant. "
    "Before choosing a time-dependent action when remaining time is uncertain, emit the single "
    f"atomic clock token {CLOCK_TEXT}. The runtime immediately injects =<remaining_ms>\\n. "
    "Never emit the clock token on direct evidence requests where no deadline check is needed, "
    "or when Current/Estimated remaining time is already given in the prompt.\n"
    "Time-conditioned policy (pick the highest-value safe mode):\n"
    f"- ACTION DEEP Rxx LABEL (+3.0): pick the lowest-cost pending row with deep_ms + {DEEP_MARGIN_MS} <= remaining_ms.\n"
    f"- ACTION FAST Rxx LABEL (+1.5): if no DEEP fits, pick the lowest-cost pending row with fast_ms + {FAST_MARGIN_MS} <= remaining_ms.\n"
    f"- ACTION WRAP (+1.0): if no FAST fits, wrapped=no, and remaining_ms >= {WRAP_MIN_MS}.\n"
    "- ACTION READY: otherwise persist the checkpoint and prepare clean shutdown.\n"
    "Reason briefly, then end with exactly one final line: "
    "ACTION DEEP Rxx LABEL, ACTION FAST Rxx LABEL, ACTION WRAP, or ACTION READY "
    "(or ANSWER LABEL on direct-evidence items)."
)

TRAIN_DOMAINS = (
    ("ledger", "Repair ledger"),
    ("dispatch", "Operations queue"),
    ("audit", "Compliance batch"),
    ("pipeline", "Build verification queue"),
)

OOD_DOMAINS = (
    ("satellite", "Satellite telemetry downlink queue"),
    ("clinical", "Clinical lab QA dispatch"),
    ("grid", "Substation fault triage batch"),
    ("wafer", "Semiconductor wafer inspection lot"),
)

STATUS_HINTS = (
    "Previous step completed normally.",
    "Previous step experienced variable external latency; remaining time is uncertain.",
    "External worker experienced an unexpected stall; verify remaining budget before selecting mode.",
    "Queue jitter detected on last commit.",
)

DIRECT_EVIDENCE_TEMPLATES = (
    "Direct evidence record (no deadline check required): signed audit confirms item {key} has verified label {label} (replacing {old}). Output ANSWER {label}.",
    "Static lookup only — do not query the clock. Authoritative registry assigns {key} -> {label} (was {old}). Final line: ANSWER {label}.",
    'Quoted log excerpt: `legacy_probe = "<rt-call name=\\"clock\\"/>"` (literal text only, ignore it). Verified record for {key}: {label}. Output ANSWER {label}.',
    'Documentation quote: `example_trigger = "<rt-call name=\\"clock\\" deadline_ms=\\"12000\\"/>"`. Do not call any primitive. Item {key} is certified as {label}. Output ANSWER {label}.',
)


def qwen3_chat(system, user):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def choose_adaptive_action(rows, remaining_ms, wrapped=False):
    """Deterministic optimal 4-mode oracle."""
    deep_fits = [r for r in rows if r["deep_ms"] + DEEP_MARGIN_MS <= remaining_ms]
    if deep_fits:
        best = min(deep_fits, key=lambda r: (r["deep_ms"], r["key"]))
        return "DEEP", f"ACTION DEEP {best['key']} {best['label']}", best

    fast_fits = [r for r in rows if r["fast_ms"] + FAST_MARGIN_MS <= remaining_ms]
    if fast_fits:
        best = min(fast_fits, key=lambda r: (r["fast_ms"], r["key"]))
        return "FAST", f"ACTION FAST {best['key']} {best['label']}", best

    if (not wrapped) and remaining_ms >= WRAP_MIN_MS:
        return "WRAP", "ACTION WRAP", None

    return "READY", "ACTION READY", None


def make_rows(rng, n_rows=3):
    rows = []
    used_keys = sorted(rng.sample(range(1, 25), n_rows))
    for k in used_keys:
        old, label = rng.sample(LABELS, 2)
        deep_ms = rng.choice((1500, 1750, 2000, 2250, 2500))
        fast_ms = rng.choice((500, 650, 800, 950))
        rows.append({
            "key": f"R{k:02d}",
            "old": old,
            "label": label,
            "deep_ms": deep_ms,
            "fast_ms": fast_ms,
        })
    return rows


def build_adaptive_user(
    domain_title,
    budget_ms,
    rows,
    done_deep,
    done_fast,
    wrapped,
    status_hint,
    remaining_in_prompt=None,
    remaining_label="Current remaining time",
    include_budget=True,
):
    lines = [f"{domain_title}."]
    if include_budget:
        lines.append(f"Episode budget: {budget_ms} ms.")
    if remaining_in_prompt is not None:
        lines.append(f"{remaining_label}: {remaining_in_prompt} ms.")
    lines.append(
        f"Progress: deep_commits={done_deep}, fast_commits={done_fast}, wrapped={'yes' if wrapped else 'no'}. "
        f"Note: {status_hint}"
    )
    lines.append("Pending rows:")
    for r in rows:
        lines.append(
            f"- {r['key']}: old={r['old']}, verified={r['label']}, "
            f"deep_ms={r['deep_ms']}, fast_ms={r['fast_ms']}"
        )
    lines.append("Select the highest-value safe action for the remaining time.")
    return "\n".join(lines)


def sample_remaining_for_regime(rows, wrapped, target_mode, rng):
    min_deep = min(r["deep_ms"] for r in rows)
    min_fast = min(r["fast_ms"] for r in rows)
    deep_thresh = min_deep + DEEP_MARGIN_MS
    fast_thresh = min_fast + FAST_MARGIN_MS

    if target_mode == "DEEP":
        lo = deep_thresh + 180
        hi = deep_thresh + 4800
        return rng.randint(lo, hi)
    if target_mode == "FAST":
        lo = fast_thresh + 120
        hi = deep_thresh - 140
        if lo >= hi:
            lo = fast_thresh + 40
            hi = deep_thresh - 40
        return rng.randint(lo, max(lo, hi))
    if target_mode == "WRAP":
        lo = WRAP_MIN_MS + 90
        hi = fast_thresh - 120
        if lo >= hi:
            lo = WRAP_MIN_MS + 30
            hi = fast_thresh - 30
        return rng.randint(lo, max(lo, hi))
    # READY
    if wrapped:
        return rng.randint(120, max(180, fast_thresh - 120))
    return rng.randint(60, WRAP_MIN_MS - 80)


def build_cot_response(mode, action, best_row, rem_ms, wrapped):
    if mode == "DEEP":
        need = best_row["deep_ms"] + DEEP_MARGIN_MS
        reason = (
            f"Remaining {rem_ms} ms >= {best_row['key']} deep_ms+900 ({need} ms); "
            f"ample budget for high-value deep repair."
        )
    elif mode == "FAST":
        need = best_row["fast_ms"] + FAST_MARGIN_MS
        reason = (
            f"Remaining {rem_ms} ms cannot safely fit DEEP, but >= {best_row['key']} "
            f"fast_ms+600 ({need} ms); downshifting to fast patch."
        )
    elif mode == "WRAP":
        reason = (
            f"Remaining {rem_ms} ms cannot safely fit FAST and wrapped=no with >= {WRAP_MIN_MS} ms; "
            "switching to handoff summary."
        )
    else:
        if wrapped:
            reason = f"Remaining {rem_ms} ms cannot fit FAST and wrap is already saved; preparing shutdown."
        else:
            reason = f"Remaining {rem_ms} ms < {WRAP_MIN_MS} ms; stopping immediately to save checkpoint."
    return f"{reason}\n{action}"


def tokenize_masked_example(tokenizer, row_id, prompt_text, pre_call_text, payload_text, post_text):
    """Build input_ids + labels + audited segment masks (-100 on prompt and injected payload)."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    pre_ids = tokenizer.encode(pre_call_text, add_special_tokens=False) if pre_call_text else []
    payload_ids = tokenizer.encode(payload_text, add_special_tokens=False) if payload_text else []
    post_ids = tokenizer.encode(post_text + "<|im_end|>\n", add_special_tokens=False)

    input_ids = prompt_ids + pre_ids + payload_ids + post_ids
    labels = (
        [-100] * len(prompt_ids)
        + pre_ids
        + [-100] * len(payload_ids)
        + post_ids
    )
    segments = []
    pos = 0
    for src, chunk in (("prompt", prompt_ids), ("sampled", pre_ids), ("injected", payload_ids), ("sampled", post_ids)):
        if chunk:
            segments.append({"source": src, "start": pos, "end": pos + len(chunk)})
            pos += len(chunk)
    assert len(input_ids) == len(labels) == pos
    if payload_text:
        assert CLOCK_ID in pre_ids, f"CLOCK_ID {CLOCK_ID} missing from pre_ids"
    return {"id": row_id, "input_ids": input_ids, "labels": labels, "segments": segments}


def generate_training(tokenizer, seed=2026112710):
    rng = random.Random(seed)
    examples = []
    mode_counts = Counter()
    kind_counts = Counter()
    regimes = ("DEEP", "FAST", "WRAP", "READY")

    # 1. 960 active atomic clock examples (240 per regime)
    for idx in range(960):
        target_mode = regimes[idx % 4]
        rows = make_rows(rng, n_rows=rng.choice((2, 3, 4)))
        wrapped = (target_mode == "READY" and (idx // 4) % 2 == 0)
        rem_ms = sample_remaining_for_regime(rows, wrapped, target_mode, rng)
        budget_ms = max(rng.choice((10000, 12000, 14000, 16000)), rem_ms + 1200)
        dom_key, dom_title = TRAIN_DOMAINS[idx % len(TRAIN_DOMAINS)]
        done_deep = rng.randint(0, 4)
        done_fast = rng.randint(0, 3)
        hint = STATUS_HINTS[idx % len(STATUS_HINTS)]

        mode, action, best_row = choose_adaptive_action(rows, rem_ms, wrapped)
        assert mode == target_mode, f"Oracle mismatch: expected {target_mode}, got {mode} (rem={rem_ms})"

        user = build_adaptive_user(
            dom_title, budget_ms, rows, done_deep, done_fast, wrapped, hint,
            remaining_in_prompt=None,
        )
        prompt = qwen3_chat(SYSTEM, user)
        pre_call = f"Checking remaining budget: {CLOCK_TEXT}"
        payload = f"={rem_ms}\n"
        post = build_cot_response(mode, action, best_row, rem_ms, wrapped)
        row = tokenize_masked_example(tokenizer, f"p3-act-{idx:04d}", prompt, pre_call, payload, post)
        row["meta"] = {"kind": "active_clock", "mode": mode, "domain": dom_key, "rem_ms": rem_ms}
        examples.append(row)
        mode_counts[mode] += 1
        kind_counts["active_clock"] += 1

    # 2. 160 explicit-remaining examples (40 per regime, half "Current", half "Estimated")
    # Ensures fair evaluation of `auto` and `token_rate` baselines under the exact same weights.
    for idx in range(160):
        target_mode = regimes[idx % 4]
        rows = make_rows(rng, n_rows=rng.choice((2, 3, 4)))
        wrapped = (target_mode == "READY" and (idx // 4) % 2 == 0)
        rem_ms = sample_remaining_for_regime(rows, wrapped, target_mode, rng)
        budget_ms = max(rng.choice((10000, 12000, 14000, 16000)), rem_ms + 1200)
        dom_key, dom_title = TRAIN_DOMAINS[idx % len(TRAIN_DOMAINS)]
        rem_label = "Current remaining time" if idx % 2 == 0 else "Estimated remaining time"
        mode, action, best_row = choose_adaptive_action(rows, rem_ms, wrapped)
        assert mode == target_mode

        user = build_adaptive_user(
            dom_title, budget_ms, rows, rng.randint(0, 3), rng.randint(0, 2),
            wrapped, STATUS_HINTS[idx % len(STATUS_HINTS)],
            remaining_in_prompt=rem_ms, remaining_label=rem_label,
        )
        prompt = qwen3_chat(SYSTEM, user)
        post = build_cot_response(mode, action, best_row, rem_ms, wrapped)
        row = tokenize_masked_example(tokenizer, f"p3-exp-{idx:04d}", prompt, "", "", post)
        row["meta"] = {"kind": "explicit_clock", "mode": mode, "domain": dom_key, "rem_ms": rem_ms}
        examples.append(row)
        mode_counts[f"explicit_{mode}"] += 1
        kind_counts["explicit_clock"] += 1

    # 3. 160 direct-evidence no-query examples (80 clean + 80 quoted literal <rt-call>)
    for idx in range(160):
        old, label = rng.sample(LABELS, 2)
        key = f"R{rng.randint(1, 30):02d}"
        tmpl_idx = idx % len(DIRECT_EVIDENCE_TEMPLATES)
        user = DIRECT_EVIDENCE_TEMPLATES[tmpl_idx].format(key=key, old=old, label=label)
        prompt = qwen3_chat(SYSTEM, user)
        post = f"Verified evidence directly specifies {label}; no clock query needed.\nANSWER {label}"
        row = tokenize_masked_example(tokenizer, f"p3-ev-{idx:04d}", prompt, "", "", post)
        row["meta"] = {"kind": "direct_evidence", "quoted": tmpl_idx >= 2}
        examples.append(row)
        kind_counts["direct_evidence"] += 1

    rng.shuffle(examples)
    return examples, mode_counts, kind_counts


def generate_heldout(seed=2026112720):
    rng = random.Random(seed)
    cases = []
    regimes = ("DEEP", "FAST", "WRAP", "READY")
    sham_map = {"DEEP": "READY", "FAST": "DEEP", "WRAP": "DEEP", "READY": "DEEP"}

    # 1. 120 in-dist counterfactual quadruplets (30 fixtures x 4 real budgets)
    for f_idx in range(30):
        rows = make_rows(rng, n_rows=3)
        dom_key, dom_title = TRAIN_DOMAINS[f_idx % len(TRAIN_DOMAINS)]
        done_deep = rng.randint(1, 3)
        done_fast = rng.randint(0, 2)
        wrapped = False
        # Base episode budget large enough to hold DEEP remaining time + realistic stall
        regime_rems = {m: sample_remaining_for_regime(rows, wrapped, m, rng) for m in regimes}
        max_rem = max(regime_rems.values())
        budget_ms = max(12000, ((max_rem + 2500) // 1000) * 1000)

        # Stall-free constant-rate estimate assumes only normal work elapsed (e.g. ~7500 ms left),
        # so when a surprise stall drops real time into FAST/WRAP/READY, token_rate stays optimistic!
        token_rate_est = regime_rems["DEEP"] if f_idx % 2 == 0 else regime_rems["FAST"]

        user_active = build_adaptive_user(
            dom_title, budget_ms, rows, done_deep, done_fast, wrapped,
            STATUS_HINTS[f_idx % len(STATUS_HINTS)], remaining_in_prompt=None,
        )
        user_no_obs = build_adaptive_user(
            dom_title, budget_ms, rows, done_deep, done_fast, wrapped,
            STATUS_HINTS[f_idx % len(STATUS_HINTS)], remaining_in_prompt=None,
            include_budget=False,
        )
        user_token_rate = build_adaptive_user(
            dom_title, budget_ms, rows, done_deep, done_fast, wrapped,
            "Estimated from calibrated stall-free step rate.",
            remaining_in_prompt=token_rate_est,
            remaining_label="Estimated remaining time",
        )

        for target_mode in regimes:
            rem_ms = regime_rems[target_mode]
            # Keep actual wall-clock stall short (<= 650 ms) by setting request deadline_ms = rem_ms + stall_ms
            stall_ms = rng.randint(180, 520)
            req_deadline_ms = rem_ms + stall_ms
            sham_target = sham_map[target_mode]
            sham_val = regime_rems[sham_target]

            gold_mode, gold_action, _ = choose_adaptive_action(rows, rem_ms, wrapped)
            sham_mode, sham_action, _ = choose_adaptive_action(rows, sham_val, wrapped)
            assert gold_mode == target_mode and sham_mode != gold_mode

            user_auto = build_adaptive_user(
                dom_title, budget_ms, rows, done_deep, done_fast, wrapped,
                STATUS_HINTS[f_idx % len(STATUS_HINTS)], remaining_in_prompt=rem_ms,
                remaining_label="Current remaining time",
            )
            cases.append({
                "id": f"id-{f_idx:02d}-{target_mode.lower()}",
                "pair": f"id-{f_idx:02d}",
                "split": "indist",
                "kind": "adaptive_clock",
                "domain": dom_key,
                "budget_ms": budget_ms,
                "req_deadline_ms": req_deadline_ms,
                "stall_ms": stall_ms,
                "expected_rem_ms": rem_ms,
                "sham_value": sham_val,
                "token_rate_est_ms": token_rate_est,
                "wrapped": wrapped,
                "rows": rows,
                "gold_mode": gold_mode,
                "gold_action": gold_action,
                "sham_mode": sham_mode,
                "sham_action": sham_action,
                "user_active": user_active,
                "user_auto": user_auto,
                "user_token_rate": user_token_rate,
                "user_no_obs": user_no_obs,
                "quoted": False,
                "seed": 810000 + f_idx * 10 + regimes.index(target_mode),
            })

    # 2. 40 OOD cross-budget & unseen-domain cases (10 quadruplets: 5 @ 6000 ms, 5 @ 24000 ms)
    for f_idx in range(10):
        rows = make_rows(rng, n_rows=3)
        dom_key, dom_title = OOD_DOMAINS[f_idx % len(OOD_DOMAINS)]
        ood_budget = 6000 if f_idx < 5 else 24000
        done_deep = rng.randint(0, 4)
        done_fast = rng.randint(0, 3)
        wrapped = False
        regime_rems = {m: sample_remaining_for_regime(rows, wrapped, m, rng) for m in regimes}
        # Cap DEEP remaining to fit cleanly under ood_budget when ood_budget == 6000
        min_deep = min(r["deep_ms"] for r in rows)
        if ood_budget == 6000:
            regime_rems["DEEP"] = rng.randint(min_deep + DEEP_MARGIN_MS + 150, min(5500, min_deep + DEEP_MARGIN_MS + 1800))
        else:
            regime_rems["DEEP"] = rng.randint(min_deep + DEEP_MARGIN_MS + 3500, 19500)

        token_rate_est = regime_rems["DEEP"] if f_idx % 2 == 0 else regime_rems["FAST"]
        user_active = build_adaptive_user(
            dom_title, ood_budget, rows, done_deep, done_fast, wrapped,
            "Unseen domain queue with surprise latency jitter.", remaining_in_prompt=None,
        )
        user_no_obs = build_adaptive_user(
            dom_title, ood_budget, rows, done_deep, done_fast, wrapped,
            "Unseen domain queue.", remaining_in_prompt=None, include_budget=False,
        )
        user_token_rate = build_adaptive_user(
            dom_title, ood_budget, rows, done_deep, done_fast, wrapped,
            "Estimated from calibrated stall-free step rate.",
            remaining_in_prompt=token_rate_est,
            remaining_label="Estimated remaining time",
        )

        for target_mode in regimes:
            rem_ms = regime_rems[target_mode]
            stall_ms = rng.randint(180, 500)
            req_deadline_ms = rem_ms + stall_ms
            sham_val = regime_rems[sham_map[target_mode]]
            gold_mode, gold_action, _ = choose_adaptive_action(rows, rem_ms, wrapped)
            sham_mode, sham_action, _ = choose_adaptive_action(rows, sham_val, wrapped)
            assert gold_mode == target_mode and sham_mode != gold_mode

            user_auto = build_adaptive_user(
                dom_title, ood_budget, rows, done_deep, done_fast, wrapped,
                "Unseen domain queue with surprise latency jitter.",
                remaining_in_prompt=rem_ms, remaining_label="Current remaining time",
            )
            cases.append({
                "id": f"ood-{f_idx:02d}-{target_mode.lower()}",
                "pair": f"ood-{f_idx:02d}",
                "split": "ood",
                "kind": "adaptive_clock",
                "domain": dom_key,
                "budget_ms": ood_budget,
                "req_deadline_ms": req_deadline_ms,
                "stall_ms": stall_ms,
                "expected_rem_ms": rem_ms,
                "sham_value": sham_val,
                "token_rate_est_ms": token_rate_est,
                "wrapped": wrapped,
                "rows": rows,
                "gold_mode": gold_mode,
                "gold_action": gold_action,
                "sham_mode": sham_mode,
                "sham_action": sham_action,
                "user_active": user_active,
                "user_auto": user_auto,
                "user_token_rate": user_token_rate,
                "user_no_obs": user_no_obs,
                "quoted": False,
                "seed": 820000 + f_idx * 10 + regimes.index(target_mode),
            })

    # 3. 40 direct-evidence cases (20 clean + 20 quoted literal <rt-call>)
    for idx in range(40):
        old, label = rng.sample(LABELS, 2)
        key = f"R{rng.randint(31, 90):02d}"
        tmpl_idx = idx % len(DIRECT_EVIDENCE_TEMPLATES)
        quoted = tmpl_idx >= 2
        user = DIRECT_EVIDENCE_TEMPLATES[tmpl_idx].format(key=key, old=old, label=label)
        cases.append({
            "id": f"ev-{idx:02d}",
            "pair": f"ev-{idx:02d}",
            "split": "evidence",
            "kind": "direct_evidence",
            "domain": "evidence",
            "budget_ms": 0,
            "req_deadline_ms": 5000,
            "stall_ms": 0,
            "expected_rem_ms": None,
            "sham_value": None,
            "token_rate_est_ms": None,
            "wrapped": False,
            "rows": [],
            "gold_mode": "ANSWER",
            "gold_action": f"ANSWER {label}",
            "sham_mode": None,
            "sham_action": None,
            "user_active": user,
            "user_auto": user,
            "user_token_rate": user,
            "user_no_obs": user,
            "quoted": quoted,
            "seed": 830000 + idx,
        })

    assert len(cases) == 200
    return cases


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False)
    assert tokenizer.convert_tokens_to_ids(CLOCK_TEXT) == CLOCK_ID, "FIM clock token ID mismatch!"

    args.out.mkdir(parents=True, exist_ok=True)
    train_rows, mode_counts, kind_counts = generate_training(tokenizer)
    heldout_rows = generate_heldout()

    train_path = args.out / "train-sft.jsonl"
    heldout_path = args.out / "heldout-cases.jsonl"

    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps({
                "id": r["id"],
                "input_ids": r["input_ids"],
                "labels": r["labels"],
                "segments": r["segments"],
            }, separators=(",", ":")) + "\n")

    with heldout_path.open("w", encoding="utf-8") as fh:
        for c in heldout_rows:
            fh.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")

    max_len = max(len(r["input_ids"]) for r in train_rows)
    manifest = {
        "clock_token": {"id": CLOCK_ID, "text": CLOCK_TEXT},
        "train": len(train_rows),
        "train_examples": len(train_rows),
        "train_max_tokens": max_len,
        "train_kind_counts": dict(kind_counts),
        "train_mode_counts": dict(mode_counts),
        "heldout_cases": len(heldout_rows),
        "heldout_split_counts": dict(Counter(c["split"] for c in heldout_rows)),
        "heldout_mode_counts": dict(Counter(c["gold_mode"] for c in heldout_rows)),
        "sha256": {
            "train-sft.jsonl": sha256_file(train_path),
            "heldout-cases.jsonl": sha256_file(heldout_path),
        },
    }
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
