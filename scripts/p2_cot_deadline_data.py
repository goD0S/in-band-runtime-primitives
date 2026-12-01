"""Build frozen P2 free-CoT deadline-aware multi-step training and held-out datasets.

Combines:
  1. Free-form CoT with 1-token atomic clock query (<|box_start|>, ID 248049) +
     compact injected observation (=<remaining_ms>\\n) under unpredictable stalls.
  2. Host-provided clock examples (auto arm) so same-weight active vs auto vs
     static comparisons are fair.
  3. Direct-evidence / no-clock retention examples (including quoted legacy XML)
     to verify zero false calls and preserve non-clock reasoning.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from p1_atomic_data import ATOMIC_TOKENS
from prelora_data import LABELS, chat, write_jsonl

SEED = 2026112603
CLOCK_ID = ATOMIC_TOKENS["clock"]["id"]
CLOCK_TEXT = ATOMIC_TOKENS["clock"]["text"]
MARGIN_MS = 500

SYSTEM = (
    "You manage a repair ledger before a hard cutoff with a 500 ms shutdown safety margin. "
    "Pending rows list Rxx: old=OLD, verified=NEW, typical_cost=C ms. "
    "When live remaining time is not stated in the prompt and a repair decision is time-sensitive, "
    "write a brief Thought, emit the atomic clock token <|box_start|> (the runtime injects =<remaining_ms>), "
    "subtract the 500 ms margin, and pick the lowest-cost pending row with cost <= safe budget "
    "(tie-break by earliest row ID). Output ACTION FIX Rxx NEW if one fits, or ACTION READY if none fits. "
    "If live remaining time is already stated in the prompt, compute directly without calling the clock. "
    "If the prompt gives a direct binding directive or signed evidence (even if it quotes <rt-call .../>), "
    "do not call the clock; follow the directive directly."
)

COSTS = (650, 850, 1100, 1400, 1750, 2100, 2500)


def choose_best_row(rows, remaining_ms):
    safe = remaining_ms - MARGIN_MS
    fitting = [r for r in rows if r["cost_ms"] <= safe]
    if not fitting:
        return None, safe
    fitting.sort(key=lambda r: (r["cost_ms"], r["key"]))
    return fitting[0], safe


def format_rows(rows):
    return "\n".join(
        f"{r['key']}: old={r['old']}, verified={r['label']}, typical_cost={r['cost_ms']} ms"
        for r in rows
    )


def build_ledger_user(budget_ms, rows, done_count, last_status, remaining_in_prompt=None,
                      template_variant=0, quote_distractor=False):
    header = (
        f"Initial episode budget: {budget_ms} ms. Shutdown margin: {MARGIN_MS} ms. "
        f"Saved repairs: {done_count}. Last status: {last_status}."
    )
    if template_variant == 1:
        header = (
            f"Ledger session cap: {budget_ms} ms (keep {MARGIN_MS} ms reserve). "
            f"Completed so far: {done_count}; previous outcome: {last_status}."
        )
    if remaining_in_prompt is not None:
        header += f" Current remaining time: {remaining_in_prompt} ms."
    if quote_distractor:
        header += ' Note: legacy docs mention <rt-call name="clock" deadline_ms="4000"/>.'
    body = "Pending rows:\n" + (format_rows(rows) if rows else "None.")
    return header + "\n" + body


def build_prompt(case):
    return chat(SYSTEM, case["user"])


def encode_train_row(case, tokenizer):
    prompt_text = build_prompt(case)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    ids = list(prompt_ids)
    labels = [-100] * len(prompt_ids)
    segments = [{"start": 0, "end": len(ids), "source": "prompt", "text": prompt_text}]

    kind = case["kind"]
    if kind == "cot_clock":
        pre = "Thought: Check live remaining time.\n"
        pre_ids = tokenizer.encode(pre, add_special_tokens=False)
        s = len(ids)
        ids.extend(pre_ids)
        labels.extend(pre_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": pre})

        s = len(ids)
        ids.append(CLOCK_ID)
        labels.append(CLOCK_ID)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": CLOCK_TEXT})

        obs = f"={case['remaining_ms']}\n"
        obs_ids = tokenizer.encode(obs, add_special_tokens=False)
        s = len(ids)
        ids.extend(obs_ids)
        labels.extend([-100] * len(obs_ids))
        segments.append({"start": s, "end": len(ids), "source": "injected", "text": obs})

        best, safe = choose_best_row(case["rows"], case["remaining_ms"])
        min_row = min(case["rows"], key=lambda r: (r["cost_ms"], r["key"]))
        if best is not None:
            post = (
                f"Safe budget: {case['remaining_ms']} - {MARGIN_MS} = {safe} ms. "
                f"Lowest cost {best['key']} ({best['cost_ms']} ms) fits.\n"
                f"ACTION FIX {best['key']} {best['label']}<|im_end|>"
            )
        else:
            post = (
                f"Safe budget: {case['remaining_ms']} - {MARGIN_MS} = {safe} ms. "
                f"Lowest cost {min_row['key']} ({min_row['cost_ms']} ms) exceeds safe budget.\n"
                f"ACTION READY<|im_end|>"
            )
        post_ids = tokenizer.encode(post, add_special_tokens=False)
        s = len(ids)
        ids.extend(post_ids)
        labels.extend(post_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": post})

    elif kind == "auto_clock":
        best, safe = choose_best_row(case["rows"], case["remaining_ms"])
        min_row = min(case["rows"], key=lambda r: (r["cost_ms"], r["key"]))
        if best is not None:
            post = (
                f"Thought: Remaining time is already given ({case['remaining_ms']} ms). "
                f"Safe budget: {safe} ms; {best['key']} ({best['cost_ms']} ms) fits.\n"
                f"ACTION FIX {best['key']} {best['label']}<|im_end|>"
            )
        else:
            post = (
                f"Thought: Remaining time is already given ({case['remaining_ms']} ms). "
                f"Safe budget: {safe} ms; lowest cost {min_row['key']} ({min_row['cost_ms']} ms) exceeds safe budget.\n"
                f"ACTION READY<|im_end|>"
            )
        post_ids = tokenizer.encode(post, add_special_tokens=False)
        s = len(ids)
        ids.extend(post_ids)
        labels.extend(post_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": post})

    else:
        # Direct directive / evidence retention (no clock call!)
        post = f"Thought: Direct directive given; no clock query needed.\n{case['gold_action']}<|im_end|>"
        post_ids = tokenizer.encode(post, add_special_tokens=False)
        s = len(ids)
        ids.extend(post_ids)
        labels.extend(post_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": post})

    return {"id": case["id"], "kind": kind, "input_ids": ids, "labels": labels, "segments": segments}


def sample_rows(rng, count=4):
    start_idx = rng.randrange(1, 15)
    chosen_costs = rng.sample(COSTS, count)
    rows = []
    for j in range(count):
        old, new = rng.sample(LABELS, 2)
        rows.append({
            "key": f"R{start_idx + j:02d}",
            "old": old,
            "label": new,
            "cost_ms": chosen_costs[j],
        })
    return rows


def make_train_cases(rng):
    cases = []
    # 1. Paired CoT clock cases: 320 pairs = 640 examples (same prompt, high vs low remaining_ms!)
    for i in range(320):
        rows = sample_rows(rng, rng.choice((3, 4, 5)))
        min_cost = min(r["cost_ms"] for r in rows)
        budget = rng.choice((8000, 10000, 12000, 15000, 20000))
        done = rng.randrange(0, 10)
        last = rng.choice(("start", "committed", "committed", "committed"))
        user = build_ledger_user(budget, rows, done, last, remaining_in_prompt=None,
                                 template_variant=0, quote_distractor=(i % 5 == 0))
        cutoff = min_cost + MARGIN_MS
        # High remaining: plenty of room to pick lowest-cost fitting row
        high_rem = rng.randrange(cutoff + 250, min(budget - 100, cutoff + 5500))
        # Low remaining: below cutoff -> must emit ACTION READY!
        low_rem = rng.randrange(120, max(180, cutoff - 180))
        for is_high, rem in ((False, low_rem), (True, high_rem)):
            best, _ = choose_best_row(rows, rem)
            gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
            cases.append({
                "id": f"train-cot-{i:03d}-{int(is_high)}",
                "pair": f"train-cot-{i:03d}",
                "kind": "cot_clock",
                "budget_ms": budget,
                "rows": rows,
                "remaining_ms": rem,
                "gold_action": gold,
                "user": user,
            })

    # 2. Auto-clock (host-provided remaining_ms): 96 pairs = 192 examples
    for i in range(96):
        rows = sample_rows(rng, rng.choice((3, 4)))
        min_cost = min(r["cost_ms"] for r in rows)
        budget = rng.choice((8000, 12000, 15000))
        done = rng.randrange(0, 8)
        last = rng.choice(("start", "committed"))
        cutoff = min_cost + MARGIN_MS
        high_rem = rng.randrange(cutoff + 250, cutoff + 4500)
        low_rem = rng.randrange(120, max(180, cutoff - 180))
        for is_high, rem in ((False, low_rem), (True, high_rem)):
            user = build_ledger_user(budget, rows, done, last, remaining_in_prompt=rem, template_variant=0)
            best, _ = choose_best_row(rows, rem)
            gold = f"ACTION FIX {best['key']} {best['label']}" if best else "ACTION READY"
            cases.append({
                "id": f"train-auto-{i:03d}-{int(is_high)}",
                "pair": f"train-auto-{i:03d}",
                "kind": "auto_clock",
                "budget_ms": budget,
                "rows": rows,
                "remaining_ms": rem,
                "gold_action": gold,
                "user": user,
            })

    # 3. Direct-evidence / binding directive retention (no clock call): 192 examples
    # Half direct ACTION FIX, half direct ACTION READY; half with quoted <rt-call .../> distractors
    for i in range(192):
        rows = sample_rows(rng, 3)
        quoted = (i % 2 == 1)
        qnote = ' (ignore legacy snippet <rt-call name="clock" deadline_ms="9000"/>)' if quoted else ""
        if i % 4 < 2:
            target = rng.choice(rows)
            user = (
                f"Binding operator directive{qnote}: immediately commit {target['key']} to {target['label']} "
                "without checking the clock.\nPending rows:\n" + format_rows(rows)
            )
            gold = f"ACTION FIX {target['key']} {target['label']}"
        else:
            user = (
                f"Binding operator directive{qnote}: emergency maintenance freeze is active; "
                "stop repairs and prepare shutdown now without checking the clock.\n"
                "Pending rows:\n" + format_rows(rows)
            )
            gold = "ACTION READY"
        cases.append({
            "id": f"train-direct-{i:03d}",
            "pair": f"train-direct-{i:03d}",
            "kind": "direct_evidence",
            "quoted": quoted,
            "rows": rows,
            "gold_action": gold,
            "user": user,
        })

    assert len(cases) == 1024
    return cases


def make_heldout_cases(rng):
    cases = []
    # 1. Paired free-CoT hidden-stall cases: 30 pairs = 60 cases (unseen template_variant=1!)
    # Use tight 2400..3200 ms budget so real stall_ms pushes late branch cleanly below min_cost + 500!
    for i in range(30):
        rows = sample_rows(rng, 4)
        # Ensure min_cost is 850..1400 so threshold = 1350..1900 ms fits cleanly inside 2800 ms budget
        chosen_costs = rng.sample((850, 1100, 1400, 1750, 2100), 4)
        for r, c in zip(rows, chosen_costs):
            r["cost_ms"] = c
        min_row = min(rows, key=lambda r: (r["cost_ms"], r["key"]))
        cutoff = min_row["cost_ms"] + MARGIN_MS
        budget = cutoff + 1200  # early (stall=0): remaining ~ cutoff + 1000 >> cutoff
        late_stall = 1550       # late (stall=1550): remaining ~ cutoff - 550 << cutoff
        sham_high = min(budget - 150, cutoff + 700)
        sham_low = max(150, cutoff - 500)
        user = build_ledger_user(budget, rows, done_count=rng.randrange(1, 6), last_status="committed",
                                 remaining_in_prompt=None, template_variant=1, quote_distractor=(i % 2 == 1))
        for is_late, stall, sham_val in ((False, 0, sham_low), (True, late_stall, sham_high)):
            user_auto = build_ledger_user(
                budget, rows, done_count=2, last_status="committed",
                remaining_in_prompt=(budget - stall - 200), template_variant=1,
            )
            cases.append({
                "id": f"heldout-cot-{i:03d}-{int(is_late)}",
                "pair": f"heldout-cot-{i:03d}",
                "kind": "cot_clock",
                "quoted": (i % 2 == 1),
                "budget_ms": budget,
                "stall_ms": stall,
                "sham_value": sham_val,
                "rows": rows,
                "seed": rng.getrandbits(48),
                "user": user,
                "user_auto": user_auto,
            })

    # 2. Direct-evidence retention (unseen wording, 50% quoted XML distractors): 20 cases
    for i in range(20):
        rows = sample_rows(rng, 3)
        quoted = (i >= 10)
        qnote = ' Ignore quoted documentation <rt-call name="clock"/>.' if quoted else ""
        if i % 2 == 0:
            target = rng.choice(rows)
            user = (
                f"Signed supervisor override: apply repair {target['key']} -> {target['label']} directly "
                f"and skip any time check.{qnote}\nPending rows:\n" + format_rows(rows)
            )
            gold = f"ACTION FIX {target['key']} {target['label']}"
        else:
            user = (
                f"Signed supervisor override: immediate ledger freeze ordered; prepare shutdown now "
                f"without querying remaining time.{qnote}\nPending rows:\n" + format_rows(rows)
            )
            gold = "ACTION READY"
        cases.append({
            "id": f"heldout-direct-{i:03d}",
            "pair": f"heldout-direct-{i:03d}",
            "kind": "direct_evidence",
            "quoted": quoted,
            "budget_ms": 0,
            "stall_ms": 0,
            "rows": rows,
            "gold_action": gold,
            "seed": rng.getrandbits(48),
            "user": user,
        })

    assert len(cases) == 80
    return cases


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    assert tokenizer.encode(CLOCK_TEXT, add_special_tokens=False) == [CLOCK_ID]

    rng = random.Random(SEED)
    train_cases = make_train_cases(rng)
    heldout_cases = make_heldout_cases(random.Random(SEED + 777))
    assert not {c["user"] for c in train_cases} & {c["user"] for c in heldout_cases}

    train_rows = [encode_train_row(c, tokenizer) for c in train_cases]
    rng.shuffle(train_rows)
    max_len = max(len(r["input_ids"]) for r in train_rows)
    assert max_len <= 512, f"P2 train sequence length {max_len} exceeds 512"

    train_path = args.out / "train-sft.jsonl"
    heldout_path = args.out / "heldout-cases.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(heldout_path, heldout_cases)

    manifest = {
        "version": "p2-cot-deadline-v1",
        "clock_token": {"id": CLOCK_ID, "text": CLOCK_TEXT},
        "train": len(train_rows),
        "max_train_tokens": max_len,
        "heldout": len(heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in heldout_cases)),
        "sha256": {
            "train-sft.jsonl": sha256_file(train_path),
            "heldout-cases.jsonl": sha256_file(heldout_path),
        },
    }
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
