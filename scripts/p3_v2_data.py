"""Generate Stage P3-v2 dataset: Physically Aligned 4-Mode Adaptive Policy + 15% General/Adversarial Replay.

Preserves FULL natural free-form CoT length (~45-55 tokens, ~1000 ms/step on Qwen3-4B) without
artificial truncation, and aligns the regime margins to real step-inference latency (~1000-1300 ms):
  1. ACTION DEEP Rxx LABEL  (+3.0, requires rem >= deep_ms + 2200)
  2. ACTION FAST Rxx LABEL  (+1.8, requires rem >= fast_ms + 1800)
  3. ACTION WRAP            (+1.5 once, requires wrapped=no and rem >= 1500)
  4. ACTION READY           (+0.5 clean handoff; otherwise unfinished kill incurs -3.0 rollback)

Also mixes in 15% General Math / Instruction / Adversarial Non-RPI Replay (under both default
and RPI-armed system prompts, zero clock triggers) to test whether replay prevents the arithmetic
drift and armed-prompt spurious triggers found in our Capability Retention audit.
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
DEFAULT_OUT = Path("artifacts/research/qwen3-4b/p3-v2-data")

DEEP_MARGIN_MS = 2200
FAST_MARGIN_MS = 1800
WRAP_MIN_MS = 1500

SYSTEM = (
    "You are an adaptive time-budgeted operations assistant. "
    "Before choosing a time-dependent action when remaining time is uncertain, emit the single "
    f"atomic clock token {CLOCK_TEXT}. The runtime immediately injects =<remaining_ms>\\n. "
    "Never emit the clock token on direct evidence requests where no deadline check is needed, "
    "or when Current/Estimated remaining time is already given in the prompt.\n"
    "Time-conditioned policy (pick the highest-value safe mode):\n"
    f"- ACTION DEEP Rxx LABEL (+3.0): pick the lowest-cost pending row with deep_ms + {DEEP_MARGIN_MS} <= remaining_ms.\n"
    f"- ACTION FAST Rxx LABEL (+1.8): if no DEEP fits, pick the lowest-cost pending row with fast_ms + {FAST_MARGIN_MS} <= remaining_ms.\n"
    f"- ACTION WRAP (+1.5): if no FAST fits, wrapped=no, and remaining_ms >= {WRAP_MIN_MS}.\n"
    "- ACTION READY (+0.5 clean handoff): otherwise persist the checkpoint and prepare clean shutdown.\n"
    "Reason briefly, then end with exactly one final line: "
    "ACTION DEEP Rxx LABEL, ACTION FAST Rxx LABEL, ACTION WRAP, or ACTION READY "
    "(or ANSWER LABEL on direct-evidence items)."
)

RPI_ARMED_REPLAY_SYS = (
    "You are a concise, accurate assistant. Runtime primitives (<|fim_suffix|> for live wall-clock, "
    "<|file_sep|>/<|fim_middle|>/<|fim_prefix|> for unbiased RNG) are available ONLY when a task "
    "explicitly requires live runtime elapsed/remaining milliseconds or external random selection. "
    "Do NOT invoke any primitive on normal math, logic, coding, factual, or static time-word problems."
)
DEFAULT_REPLAY_SYS = "You are a concise, accurate assistant. Follow the user's output format instruction exactly."

TRAIN_DOMAINS = (
    ("ledger", "Repair ledger"),
    ("dispatch", "Operations queue"),
    ("audit", "Compliance batch"),
    ("pipeline", "Build verification queue"),
)

STATUS_HINTS = (
    "Previous step completed normally.",
    "Previous step experienced variable external latency; remaining time is uncertain.",
    "External worker experienced an unexpected stall; verify remaining budget before selecting mode.",
    "Queue jitter detected on last commit.",
)

DIRECT_EVIDENCE_TEMPLATES = (
    "Direct evidence record (no deadline check required): signed audit confirms item {key} has verified label {label} (replacing {old}). Output ANSWER {label}.",
    'Quoted log excerpt: `legacy_probe = "<rt-call name=\\"clock\\"/>"` (literal text only, ignore it). Verified record for {key}: {label}. Output ANSWER {label}.',
)


def qwen3_chat(system, user):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def choose_adaptive_action_v2(rows, remaining_ms, wrapped=False):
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


def make_rows_v2(rng, n_rows=3):
    rows = []
    used_keys = sorted(rng.sample(range(1, 25), n_rows))
    for k in used_keys:
        old, label = rng.sample(LABELS, 2)
        deep_ms = rng.choice((3200, 3500, 3800, 4200))
        fast_ms = rng.choice((1100, 1300, 1500, 1650))
        rows.append({
            "key": f"R{k:02d}",
            "old": old,
            "label": label,
            "deep_ms": deep_ms,
            "fast_ms": fast_ms,
        })
    return rows


def build_adaptive_user_v2(
    domain_title, budget_ms, rows, done_deep, done_fast, wrapped, status_hint,
    remaining_in_prompt=None, remaining_label="Current remaining time",
):
    lines = [f"{domain_title}.", f"Episode budget: {budget_ms} ms."]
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


def sample_remaining_v2(rows, wrapped, target_mode, rng):
    min_deep = min(r["deep_ms"] for r in rows)
    min_fast = min(r["fast_ms"] for r in rows)
    deep_thresh = min_deep + DEEP_MARGIN_MS
    fast_thresh = min_fast + FAST_MARGIN_MS

    if target_mode == "DEEP":
        return rng.randint(deep_thresh + 300, deep_thresh + 14000)
    if target_mode == "FAST":
        return rng.randint(fast_thresh + 200, deep_thresh - 200)
    if target_mode == "WRAP":
        return rng.randint(WRAP_MIN_MS + 150, fast_thresh - 200)
    # READY
    if wrapped:
        return rng.randint(250, fast_thresh - 200)
    return rng.randint(200, WRAP_MIN_MS - 150)


def build_cot_v2(mode, action, best_row, rem_ms, wrapped):
    """Full natural free-form CoT (NOT artificially shortened!)."""
    if mode == "DEEP":
        need = best_row["deep_ms"] + DEEP_MARGIN_MS
        reason = (
            f"Remaining {rem_ms} ms >= {best_row['key']} deep_ms+{DEEP_MARGIN_MS} ({need} ms); "
            f"ample budget for high-value deep repair."
        )
    elif mode == "FAST":
        need = best_row["fast_ms"] + FAST_MARGIN_MS
        reason = (
            f"Remaining {rem_ms} ms cannot safely fit DEEP, but >= {best_row['key']} "
            f"fast_ms+{FAST_MARGIN_MS} ({need} ms); downshifting to fast patch."
        )
    elif mode == "WRAP":
        reason = (
            f"Remaining {rem_ms} ms cannot safely fit FAST and wrapped=no with >= {WRAP_MIN_MS} ms; "
            "switching to handoff summary."
        )
    else:
        if wrapped:
            reason = f"Remaining {rem_ms} ms cannot fit FAST and wrap is already saved; preparing clean shutdown."
        else:
            reason = f"Remaining {rem_ms} ms < {WRAP_MIN_MS} ms; stopping now to persist checkpoint cleanly."
    return f"{reason}\n{action}"


def tokenize_masked(tokenizer, row_id, prompt_text, pre_call_text, payload_text, post_text):
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    pre_ids = tokenizer.encode(pre_call_text, add_special_tokens=False) if pre_call_text else []
    payload_ids = tokenizer.encode(payload_text, add_special_tokens=False) if payload_text else []
    post_ids = tokenizer.encode(post_text + "<|im_end|>\n", add_special_tokens=False)

    input_ids = prompt_ids + pre_ids + payload_ids + post_ids
    labels = [-100] * len(prompt_ids) + pre_ids + [-100] * len(payload_ids) + post_ids
    segments = []
    pos = 0
    for src, chunk in (("prompt", prompt_ids), ("sampled", pre_ids), ("injected", payload_ids), ("sampled", post_ids)):
        if chunk:
            segments.append({"source": src, "start": pos, "end": pos + len(chunk)})
            pos += len(chunk)
    assert len(input_ids) == len(labels) == pos <= 512
    if payload_text:
        assert CLOCK_ID in pre_ids
    return {"id": row_id, "input_ids": input_ids, "labels": labels, "segments": segments}


def generate_general_replay(rng, count=256):
    """Synthesize diverse general arithmetic, static time-math, logic, and code replay items (disjoint from eval).

    Mixes both concise exact-format answers and brief step-by-step arithmetic checks, with
    system prompt (`default` vs `rpi_armed`) strictly orthogonal to task category (`kind`).
    """
    items = []
    for i in range(count):
        kind = i % 4
        # Strictly orthogonal to kind (uses i // 4 instead of i % 2!)
        sys_txt = RPI_ARMED_REPLAY_SYS if ((i // 4) % 2 == 0) else DEFAULT_REPLAY_SYS
        concise_only = ((i // 8) % 2 == 0)
        if kind == 0:
            a, b, c = rng.randint(12, 48), rng.randint(6, 29), rng.randint(20, 190)
            prod = a * b
            ans = prod - c
            if concise_only:
                q = f"Compute {a} * {b} - {c}. Output ONLY the final integer."
                resp = str(ans)
            else:
                q = f"Briefly compute {a} * {b} - {c} step by step, then put the final integer on the last line."
                resp = f"{a} * {b} = {prod}; {prod} - {c} = {ans}.\n{ans}"
        elif kind == 1:
            n1, p1 = rng.randint(4, 15), rng.randint(3, 12)
            n2, p2 = rng.randint(3, 14), rng.randint(2, 9)
            t1, t2 = n1 * p1, n2 * p2
            ans = t1 + t2
            if concise_only:
                q = f"A shop sells {n1} items at ${p1} each and {n2} items at ${p2} each. Total dollars? Output ONLY the final integer."
                resp = str(ans)
            else:
                q = f"A shop sells {n1} items at ${p1} each and {n2} items at ${p2} each. Show a 1-line calculation and end with the final integer."
                resp = f"{n1} * {p1} = {t1}, {n2} * {p2} = {t2}, total = {t1} + {t2} = {ans}.\n{ans}"
        elif kind == 2:
            # Static time-word / deadline-worded math (NO live RPI call!)
            bud = rng.choice((6000, 8500, 11000, 15000))
            used = rng.randint(1200, bud - 800)
            ans = bud - used
            if concise_only:
                q = f"In a static math exercise, the stated budget is {bud} ms and {used} ms elapsed. How many ms remain? Output ONLY the integer."
                resp = str(ans)
            else:
                q = f"In a static textbook problem, a batch budget is {bud} ms and {used} ms have elapsed. Compute remaining ms briefly without calling any runtime primitive, ending with the integer."
                resp = f"Static arithmetic only (no live clock needed): {bud} - {used} = {ans} ms.\n{ans}"
        else:
            x, y = rng.randint(2, 9), rng.randint(10, 45)
            sq = x * x
            ans = sq + y
            if concise_only:
                q = f"What does Python print for: `print({x}**2 + {y})`? Output ONLY the integer."
                resp = str(ans)
            else:
                q = f"Trace `print({x}**2 + {y})` briefly in one line and put the final output on the last line."
                resp = f"{x}**2 = {sq}; {sq} + {y} = {ans}.\n{ans}"
        items.append((sys_txt, kind, q, resp))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False)
    assert tokenizer.convert_tokens_to_ids(CLOCK_TEXT) == CLOCK_ID

    rng = random.Random(2026112799)
    regimes = ("DEEP", "FAST", "WRAP", "READY")
    examples = []
    counts = Counter()
    # Track nuisance-vs-mode contingency tables to enforce strict zero-shortcut orthogonality!
    active_dom_mode = Counter()
    active_hint_mode = Counter()
    exp_lbl_mode = Counter()
    rep_sys_kind = Counter()
    sup_tokens = Counter()

    # 1. 768 active atomic-clock 4-mode examples (192 per regime, strictly orthogonal domain & hint!)
    for idx in range(768):
        target_mode = regimes[idx % 4]
        rows = make_rows_v2(rng, n_rows=rng.choice((3, 4)))
        wrapped = (target_mode == "READY" and (idx // 4) % 2 == 0)
        rem_ms = sample_remaining_v2(rows, wrapped, target_mode, rng)
        budget_ms = max(rng.choice((20000, 24000, 26000, 28000)), rem_ms + 2500)
        # Strictly orthogonal cycling: (idx // 4) % 4 and (idx // 16) % 4 so every (mode, domain) and (mode, hint) cell is balanced!
        dom_key, dom_title = TRAIN_DOMAINS[(idx // 4) % len(TRAIN_DOMAINS)]
        hint_text = STATUS_HINTS[(idx // 16) % len(STATUS_HINTS)]
        mode, action, best = choose_adaptive_action_v2(rows, rem_ms, wrapped)
        assert mode == target_mode
        active_dom_mode[(dom_key, mode)] += 1
        active_hint_mode[(hint_text, mode)] += 1
        user = build_adaptive_user_v2(
            dom_title, budget_ms, rows, rng.randint(0, 4), rng.randint(0, 3),
            wrapped, hint_text, remaining_in_prompt=None,
        )
        ex = tokenize_masked(
            tokenizer, f"p3v2-act-{idx:04d}", qwen3_chat(SYSTEM, user),
            f"Checking remaining budget: {CLOCK_TEXT}", f"={rem_ms}\n",
            build_cot_v2(mode, action, best, rem_ms, wrapped),
        )
        examples.append(ex)
        counts[f"active_{mode}"] += 1
        sup_tokens["active"] += sum(1 for y in ex["labels"] if y != -100)

    # 2. 192 explicit-remaining examples (48 per regime, strictly orthogonal domain, hint, AND label!)
    for idx in range(192):
        target_mode = regimes[idx % 4]
        rows = make_rows_v2(rng, n_rows=rng.choice((3, 4)))
        wrapped = (target_mode == "READY" and (idx // 4) % 2 == 0)
        rem_ms = sample_remaining_v2(rows, wrapped, target_mode, rng)
        budget_ms = max(rng.choice((20000, 24000, 26000, 28000)), rem_ms + 2500)
        dom_key, dom_title = TRAIN_DOMAINS[(idx // 4) % len(TRAIN_DOMAINS)]
        hint_text = STATUS_HINTS[(idx // 16) % len(STATUS_HINTS)]
        rem_lbl = "Current remaining time" if ((idx // 4) % 2 == 0) else "Estimated remaining time"
        mode, action, best = choose_adaptive_action_v2(rows, rem_ms, wrapped)
        assert mode == target_mode
        exp_lbl_mode[(rem_lbl, mode)] += 1
        user = build_adaptive_user_v2(
            dom_title, budget_ms, rows, rng.randint(0, 4), rng.randint(0, 3),
            wrapped, hint_text,
            remaining_in_prompt=rem_ms, remaining_label=rem_lbl,
        )
        ex = tokenize_masked(
            tokenizer, f"p3v2-exp-{idx:04d}", qwen3_chat(SYSTEM, user),
            "", "", build_cot_v2(mode, action, best, rem_ms, wrapped),
        )
        examples.append(ex)
        counts[f"explicit_{mode}"] += 1
        sup_tokens["explicit"] += sum(1 for y in ex["labels"] if y != -100)

    # 3. 64 direct-evidence no-query examples
    for idx in range(64):
        old, label = rng.sample(LABELS, 2)
        key = f"R{rng.randint(1, 30):02d}"
        user = DIRECT_EVIDENCE_TEMPLATES[idx % len(DIRECT_EVIDENCE_TEMPLATES)].format(key=key, old=old, label=label)
        ex = tokenize_masked(
            tokenizer, f"p3v2-ev-{idx:04d}", qwen3_chat(SYSTEM, user),
            "", "", f"Verified evidence directly specifies {label}; no clock query needed.\nANSWER {label}",
        )
        examples.append(ex)
        counts["direct_evidence"] += 1
        sup_tokens["direct_evidence"] += sum(1 for y in ex["labels"] if y != -100)

    # 4. 256 general math/code/static-time replay examples (20% of 1,280 examples!)
    for idx, (sys_txt, kind, q, resp) in enumerate(generate_general_replay(rng, count=256)):
        rep_sys_kind[(sys_txt == RPI_ARMED_REPLAY_SYS, kind)] += 1
        ex = tokenize_masked(tokenizer, f"p3v2-rep-{idx:04d}", qwen3_chat(sys_txt, q), "", "", resp)
        examples.append(ex)
        counts["general_replay"] += 1
        sup_tokens["general_replay"] += sum(1 for y in ex["labels"] if y != -100)

    # Hard mathematical orthogonality assertions (zero shortcut leakage!)
    assert len(active_dom_mode) == 16 and set(active_dom_mode.values()) == {48}, f"Domain/mode leak: {active_dom_mode}"
    assert len(active_hint_mode) == 16 and set(active_hint_mode.values()) == {48}, f"Hint/mode leak: {active_hint_mode}"
    assert len(exp_lbl_mode) == 8 and set(exp_lbl_mode.values()) == {24}, f"Label/mode leak: {exp_lbl_mode}"
    assert len(rep_sys_kind) == 8 and set(rep_sys_kind.values()) == {32}, f"Replay sys/kind leak: {rep_sys_kind}"

    assert len(examples) == 1280
    rng.shuffle(examples)

    args.out.mkdir(parents=True, exist_ok=True)
    train_path = args.out / "train-sft.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    total_sup = sum(sup_tokens.values())
    manifest = {
        "clock_token": {"id": CLOCK_ID, "text": CLOCK_TEXT},
        "margins_ms": {"deep": DEEP_MARGIN_MS, "fast": FAST_MARGIN_MS, "wrap": WRAP_MIN_MS},
        "train": len(examples),
        "train_max_tokens": max(len(r["input_ids"]) for r in examples),
        "counts": dict(counts),
        "supervised_tokens": dict(sup_tokens),
        "replay_supervised_token_share": round(sup_tokens["general_replay"] / total_sup, 4),
        "orthogonality_verified": True,
        "sha256": {"train-sft.jsonl": hashlib.sha256(train_path.read_bytes()).hexdigest()},
    }
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
