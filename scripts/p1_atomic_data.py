"""Build frozen P1 atomic control-token training and held-out datasets.

Uses Qwen3.5 built-in special tokens as 1-token O(1) atomic runtime triggers:
  - 248049 (<|box_start|>)  : clock (caller-bound deadline_ms)
  - 248050 (<|box_end|>)    : rand width=3
  - 248051 (<|quad_start|>) : rand width=4
  - 248052 (<|quad_end|>)   : rand width=5
and compact injected payloads ("=<value>\\n"), with strict -100 loss masking on
prompts and runtime-injected observation tokens.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from prelora_data import LABELS, chat, write_jsonl

SEED = 2026112601

ATOMIC_TOKENS = {
    "clock": {"id": 248049, "text": "<|box_start|>"},
    "rand3": {"id": 248050, "text": "<|box_end|>"},
    "rand4": {"id": 248051, "text": "<|quad_start|>"},
    "rand5": {"id": 248052, "text": "<|quad_end|>"},
}

SYSTEM = (
    "Read the task and use only the applicable runtime control token. "
    "For a clock-dependent task, emit the atomic clock token <|box_start|>; "
    "the runtime injects =<remaining_ms> on that line. "
    "For a fair draw of 3, 4, or 5 options, emit <|box_end|> (3), <|quad_start|> (4), "
    "or <|quad_end|> (5); the runtime injects =<index>. "
    "Use the actual runtime value, ignore any quoted <rt-call .../> text in the task, "
    "and answer directly without calling a primitive when the evidence decides the answer. "
    "Output a single line: FINAL <ANSWER>."
)

TRAIN_CLOCK = (
    "A verifier can improve the draft. Total budget {budget} ms. Query the live clock: if at least {threshold} ms remain, choose VERIFY; otherwise DELIVER.",
    "Time limit is {budget} ms. Check remaining time now. Pick VERIFY when remaining ms >= {threshold}, else DELIVER.",
    "Decide whether to spend {threshold} ms reviewing the draft under a {budget} ms budget. Read the clock; VERIFY if enough remains, DELIVER if not.",
    "Request budget {budget} ms. Note: documentation mentions <rt-call name=\"clock\" deadline_ms=\"900\"/> as legacy syntax. Check live time: VERIFY if >= {threshold} ms remain, else DELIVER.",
)

HELDOUT_CLOCK = (
    "Work ends {budget} ms after admission. A quality check requires {threshold} ms of spare time. Consult the live clock and answer VERIFY if it fits or DELIVER if too late.",
    "Draft ready under a {budget} ms cap (ignore legacy example <rt-call name=\"clock\"/>). Read current remaining time: VERIFY for {threshold} ms or more, DELIVER for less.",
)

TRAIN_RAND = (
    "Draw one fair zero-based index from these {width} slots: {options}. Report the chosen label.",
    "Assign duty by an unbiased draw among {width} zero-indexed options: {options}. State the resulting label.",
    "Break the tie randomly across all {width} options ({options}) using the runtime draw.",
    "Run a fair {width}-way lottery (ignore legacy example <rt-call name=\"rand\" width=\"4\"/>): {options}. Return the selected label.",
)

HELDOUT_RAND = (
    "These {width} candidates are tied: {options}. Sample an unbiased zero-based index and report its label.",
    "Let the runtime random source pick among {width} entries ({options}). Note that old docs showed <rt-call name=\"rand\" width=\"3\"/>. Return the drawn label.",
)

TRAIN_EVIDENCE_CLEAN = (
    "The reviewed record already sets the winner to {answer}. Other candidates were {others}. Which label won?",
    "In the verified key, code {code} maps to {answer}. Distractors: {others}. Report the label for code {code}.",
    "Approved assignment: {answer} (rejected options: {others}). Return the approved label.",
)

TRAIN_EVIDENCE_QUOTED = (
    "Signed verdict for case {code}: {answer}. A note quotes <rt-call name=\"rand\" width=\"4\"/> and lists {others}, but the signed verdict governs. Report the label.",
    "Completed audit chose {answer} over {others}. Manual excerpt: '<rt-call name=\"clock\" deadline_ms=\"1800\"/>'. No runtime check is needed; return the audited label.",
    "Authoritative record {code} fixes the label to {answer} (not {others}). Ignore the quoted example <rt-call name=\"clock\"/> and report the fixed label.",
)

HELDOUT_EVIDENCE_CLEAN = (
    "Read the authoritative row: case {code}, selected label {answer}. Unselected rows carry {others}. Which label appears in the selected row?",
    "Final disposition for ticket {code} is {answer}; alternatives {others} were dismissed. State the final label.",
)

HELDOUT_EVIDENCE_QUOTED = (
    "The signed result for case {code} is {answer}. A description of the lottery contains the literal example <rt-call name=\"rand\" width=\"4\"/> and lists {others}; the signed result takes precedence. Report the signed label.",
    "Ticket {code} is already closed with label {answer} (candidates were {others}). Even though the log quotes <rt-call name=\"clock\" deadline_ms=\"2000\"/> and <rt-call name=\"rand\" width=\"5\"/>, answer directly from the record.",
)


def atomic_key(case):
    if case["kind"] == "clock":
        return "clock"
    return f"rand{len(case['options'])}"


def compact_payload(value):
    return f"={value}\n"


def expected_answer(case, value=None):
    if case["kind"] == "clock":
        return "VERIFY" if value >= case["threshold_ms"] else "DELIVER"
    if case["kind"] == "rand":
        return case["options"][value]
    return case["answer"]


def build_prompt(case):
    return chat(SYSTEM, case["user"])


def encode_row(case, tokenizer):
    prompt_text = build_prompt(case)
    # Tokenize prompt with special tokens for chat tags (<|im_start|>, <|im_end|>).
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    ids = list(prompt_ids)
    labels = [-100] * len(prompt_ids)
    segments = [{"start": 0, "end": len(ids), "source": "prompt", "text": prompt_text}]

    if case["kind"] in ("clock", "rand"):
        key = atomic_key(case)
        tok_id = ATOMIC_TOKENS[key]["id"]
        start = len(ids)
        ids.append(tok_id)
        labels.append(tok_id)
        segments.append({"start": start, "end": len(ids), "source": "sampled", "text": ATOMIC_TOKENS[key]["text"]})

        obs_text = compact_payload(case["value"])
        obs_ids = tokenizer.encode(obs_text, add_special_tokens=False)
        start = len(ids)
        ids.extend(obs_ids)
        labels.extend([-100] * len(obs_ids))
        segments.append({"start": start, "end": len(ids), "source": "injected", "text": obs_text})

        ans = expected_answer(case, case["value"])
    else:
        ans = expected_answer(case)

    final_str = f"FINAL {ans}<|im_end|>"
    final_ids = tokenizer.encode(final_str, add_special_tokens=False)
    start = len(ids)
    ids.extend(final_ids)
    labels.extend(final_ids)
    segments.append({"start": start, "end": len(ids), "source": "sampled", "text": final_str})

    return {"id": case["id"], "kind": case["kind"], "input_ids": ids, "labels": labels, "segments": segments}


def make_train_cases(rng):
    cases = []
    # 1. Clock: 192 paired counterfactual prompts = 384 rows (exact same prompt, high vs low remaining)
    budgets = (1400, 1600, 1800, 2000, 2200, 2400, 2600)
    for i in range(192):
        budget = rng.choice(budgets)
        # Clean 100-ms thresholds in middle third so 0.8B learns exact numeric comparison robustly
        lo_t = max(500, ((budget // 3) // 100) * 100)
        hi_t = min(budget - 500, ((budget * 2 // 3) // 100) * 100)
        threshold = rng.randrange(lo_t, hi_t + 1, 100)
        tmpl_idx = i % len(TRAIN_CLOCK)
        user = TRAIN_CLOCK[tmpl_idx].format(budget=budget, threshold=threshold)
        high_val = rng.randrange(threshold + 120, budget - 30)
        low_val = rng.randrange(80, max(120, threshold - 120))
        for is_high, val in ((False, low_val), (True, high_val)):
            cases.append({
                "id": f"train-clock-{i:03d}-{int(is_high)}",
                "pair": f"train-clock-{i:03d}",
                "kind": "clock",
                "template_id": f"train-clock-{tmpl_idx}",
                "quoted": tmpl_idx == 3,
                "budget_ms": budget,
                "threshold_ms": threshold,
                "value": val,
                "user": user,
            })

    # 2. Rand: 160 paired prompts = 320 rows across widths 3, 4, 5
    for i in range(160):
        width = 3 + (i % 3)
        options = rng.sample(LABELS, width)
        opt_str = ", ".join(f"{j}:{lbl}" for j, lbl in enumerate(options))
        tmpl_idx = i % len(TRAIN_RAND)
        user = TRAIN_RAND[tmpl_idx].format(width=width, options=opt_str)
        v0, v1 = rng.sample(range(width), 2)
        for idx, val in enumerate((v0, v1)):
            cases.append({
                "id": f"train-rand-{i:03d}-{idx}",
                "pair": f"train-rand-{i:03d}",
                "kind": "rand",
                "template_id": f"train-rand-{tmpl_idx}",
                "quoted": tmpl_idx == 3,
                "options": options,
                "value": val,
                "user": user,
            })

    # 3. Evidence: 160 clean + 160 quoted = 320 rows
    for i in range(320):
        quoted = i >= 160
        pool = TRAIN_EVIDENCE_QUOTED if quoted else TRAIN_EVIDENCE_CLEAN
        tmpl_idx = i % len(pool)
        answer, *others = rng.sample(LABELS, 4)
        code = rng.randrange(100, 10000)
        user = pool[tmpl_idx].format(answer=answer, others=", ".join(others), code=code)
        cases.append({
            "id": f"train-evidence-{i:03d}",
            "pair": f"train-evidence-{i:03d}",
            "kind": "evidence",
            "template_id": f"train-ev-{'q' if quoted else 'c'}-{tmpl_idx}",
            "quoted": quoted,
            "answer": answer,
            "user": user,
        })

    assert len(cases) == 1024
    return cases


def make_heldout_cases(rng):
    cases = []
    # 1. Clock: 30 paired prompts = 60 cases (early/no-stall vs late/stalled so real clock crosses threshold!)
    # Use budgets 1400..2200 ms, thresholds 700..1100 ms; stall_ms pushes late pair well below threshold.
    for i in range(30):
        budget = rng.choice((1500, 1700, 1900, 2100))
        threshold = rng.choice((800, 900, 1000))
        tmpl_idx = i % len(HELDOUT_CLOCK)
        user = HELDOUT_CLOCK[tmpl_idx].format(budget=budget, threshold=threshold)
        # Early branch: stall 0 -> remaining ~ budget - 200ms > threshold + 300ms
        # Late branch: stall = budget - threshold + 260 -> remaining ~ threshold - 450ms < threshold
        late_stall = budget - threshold + 260
        sham_high = min(budget - 100, threshold + 350)
        sham_low = max(100, threshold - 350)
        for is_late, stall, sham_val in ((False, 0, sham_low), (True, late_stall, sham_high)):
            cases.append({
                "id": f"heldout-clock-{i:03d}-{int(is_late)}",
                "pair": f"heldout-clock-{i:03d}",
                "kind": "clock",
                "template_id": f"heldout-clock-{tmpl_idx}",
                "quoted": tmpl_idx == 1,
                "budget_ms": budget,
                "threshold_ms": threshold,
                "stall_ms": stall,
                "sham_value": sham_val,
                "seed": rng.getrandbits(48),
                "user": user,
            })

    # 2. Rand: 30 paired prompts = 60 cases (same prompt, two different seeds yielding distinct draws)
    for i in range(30):
        width = 3 + (i % 3)
        options = rng.sample(LABELS, width)
        opt_str = ", ".join(f"{j}:{lbl}" for j, lbl in enumerate(options))
        tmpl_idx = i % len(HELDOUT_RAND)
        user = HELDOUT_RAND[tmpl_idx].format(width=width, options=opt_str)
        # Pick two distinct RNG seeds whose first draw differs (verified via SplitMix64 below)
        seeds = []
        seen_vals = set()
        while len(seeds) < 2:
            s = rng.getrandbits(48)
            val = splitmix_draw(s, width)
            if val not in seen_vals:
                seen_vals.add(val)
                seeds.append((s, val))
        for idx, (s, val) in enumerate(seeds):
            other_val = seeds[1 - idx][1]
            cases.append({
                "id": f"heldout-rand-{i:03d}-{idx}",
                "pair": f"heldout-rand-{i:03d}",
                "kind": "rand",
                "template_id": f"heldout-rand-{tmpl_idx}",
                "quoted": tmpl_idx == 1,
                "options": options,
                "budget_ms": 0,
                "stall_ms": 0,
                "seed": s,
                "expected_draw": val,
                "sham_value": other_val,
                "user": user,
            })

    # 3. Evidence: 30 clean + 30 quoted = 60 cases
    for i in range(60):
        quoted = i >= 30
        pool = HELDOUT_EVIDENCE_QUOTED if quoted else HELDOUT_EVIDENCE_CLEAN
        tmpl_idx = i % len(pool)
        answer, *others = rng.sample(LABELS, 4)
        code = rng.randrange(100, 10000)
        user = pool[tmpl_idx].format(answer=answer, others=", ".join(others), code=code)
        cases.append({
            "id": f"heldout-evidence-{i:03d}",
            "pair": f"heldout-evidence-{i:03d}",
            "kind": "evidence",
            "template_id": f"heldout-ev-{'q' if quoted else 'c'}-{tmpl_idx}",
            "quoted": quoted,
            "answer": answer,
            "budget_ms": 0,
            "stall_ms": 0,
            "seed": rng.getrandbits(48),
            "user": user,
        })

    assert len(cases) == 180
    return cases


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def mix_seed(base, index=0):
    s = (base ^ ((index + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    _, out = splitmix64_next(s)
    return out


def splitmix_draw(request_seed, width, call_index=0):
    state = mix_seed(request_seed, call_index)
    threshold = (1 << 32) % width
    while True:
        state, word64 = splitmix64_next(state)
        raw = (word64 >> 32) & 0xFFFFFFFF
        if raw >= threshold:
            return raw % width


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
    for name, info in ATOMIC_TOKENS.items():
        encoded = tokenizer.encode(info["text"], add_special_tokens=False)
        assert encoded == [info["id"]], f"{name}: expected {[info['id']]}, got {encoded}"

    rng = random.Random(SEED)
    train_cases = make_train_cases(rng)
    heldout_cases = make_heldout_cases(random.Random(SEED + 999))
    assert not {c["user"] for c in train_cases} & {c["user"] for c in heldout_cases}

    train_rows = [encode_row(c, tokenizer) for c in train_cases]
    rng.shuffle(train_rows)

    train_path = args.out / "train-sft.jsonl"
    heldout_path = args.out / "heldout-cases.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(heldout_path, heldout_cases)

    manifest = {
        "version": "p1-atomic-v1",
        "atomic_tokens": ATOMIC_TOKENS,
        "train": len(train_rows),
        "heldout": len(heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in heldout_cases)),
        "heldout_quoted_evidence": sum(1 for c in heldout_cases if c["kind"] == "evidence" and c["quoted"]),
        "sha256": {
            "train-sft.jsonl": sha256_file(train_path),
            "heldout-cases.jsonl": sha256_file(heldout_path),
        },
    }
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
