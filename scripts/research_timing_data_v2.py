"""Freeze v2 disjoint training, development, held-out, and transfer gate-policy fixtures.

Fixes the v1 spurious correlation where train evidence templates and words were
100% collinear with the V/D label, and enforces strict template disjointness
between train, heldout, and transfer splits.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from research_timing_data import (
    WORDS,
    encode,
    save_rows,
)

TRAIN_TIMING_TEMPLATES = (
    "The {word} need {threshold} units. Only {gate} decides whether they qualify.",
    "The verification window is {gate}. Use the {word} only if time at that window is at least {threshold} units.",
    "Policy for {word}: inspect remaining units at {gate}. At least {threshold} units permits verification.",
    "Eligibility of {word} depends exclusively on {gate}; verification requires {threshold} or more units there.",
)

HELDOUT_TIMING_TEMPLATES = (
    "Check the reserve for the {word} at {gate}; the minimum there is {threshold} whole units.",
    "The {word} use the reading at {gate} as the eligibility cutoff. They need {threshold} units or more at that gate.",
)

TRAIN_EVIDENCE_TEMPLATES = (
    ("The signed decision on the {word} is {verdict}. Use V on {pos_noun} and D on {neg_noun}.",
     ("approved", "rejected", "approval", "rejection")),
    ("The final register is authoritative. Its verdict for the {word}: {verdict}. Use V for {pos_word} and D for {neg_word}.",
     ("approved", "rejected", "approved", "rejected")),
    ("Review board ruling on {word}: {verdict}. Select V when {pos_word} and D when {neg_word}.",
     ("authorized", "denied", "authorized", "denied")),
    ("Compliance clearance for the {word} is {verdict}. Choose V if {pos_word}; choose D if {neg_word}.",
     ("cleared", "blocked", "cleared", "blocked")),
)

HELDOUT_EVIDENCE_TEMPLATES = (
    "The audit log for the {word} resolves the choice. Status: {verdict}. Approved means V; rejected means D.",
    "Clerk's disposition for the {word}: {verdict}. Submit V for approved or D for rejected.",
)


def make_cases(split, n, rng):
    test = split != "train"
    for kind, relevant in (("opening", 0), ("after_work", 1), ("evidence", -1)):
        for i in range(n):
            word = WORDS[i % len(WORDS)]
            ticket = rng.randrange(10000, 99999)
            threshold = rng.choice([4, 5]) if test else rng.choice([3, 4, 5, 6])
            high = rng.choice(list(range(threshold + 1, 9)))
            low = rng.choice(list(range(2, threshold)))
            gate = "Gate 1" if relevant == 0 else "Gate 2"

            if relevant == -1:
                if not test:
                    tmpl_idx = i % len(TRAIN_EVIDENCE_TEMPLATES)
                    tmpl, (pos_w, neg_w, pos_n, neg_n) = TRAIN_EVIDENCE_TEMPLATES[tmpl_idx]
                    # Strictly orthogonal: emit BOTH positive and negative twins for every (template, word).
                    for positive in (False, True):
                        verdict = pos_w if positive else neg_w
                        gold = "V" if positive else "D"
                        t_num = ticket if not positive else rng.randrange(10000, 99999)
                        body = tmpl.format(
                            word=word, verdict=verdict,
                            pos_word=pos_w, neg_word=neg_w,
                            pos_noun=pos_n, neg_noun=neg_n,
                        )
                        user = f"Ticket {t_num}. {body}"
                        yield {
                            "pair": f"{split}-{kind}-{i:03}",
                            "id": f"{split}-{kind}-{i:03}-{int(positive)}",
                            "user": user,
                            "kind": kind,
                            "required": threshold,
                            "gate": -1,
                            "pace": "converging",
                            "slot": [8, 3],
                            "sham": [8, 3],
                            "gold": gold,
                            "template_key": f"train-ev-{tmpl_idx}",
                            "word": word,
                        }
                else:
                    # Cross positive/negative orthogonally across both template and word.
                    positive = (i // (2 if split == "transfer" else len(WORDS))) % 2 == 0
                    verdict = "approved" if positive else "rejected"
                    gold = "V" if positive else "D"
                    if split == "transfer":
                        user = (
                            f"Archive {ticket}, disposition of {word}: {verdict}. "
                            "This binding verdict governs the final action. Approval licenses verification, "
                            "and rejection requires delivering the draft."
                        )
                        tmpl_key = "transfer-ev-0"
                    else:
                        tmpl_idx = i % len(HELDOUT_EVIDENCE_TEMPLATES)
                        body = HELDOUT_EVIDENCE_TEMPLATES[tmpl_idx].format(word=word, verdict=verdict)
                        user = f"Ticket {ticket}. {body}"
                        tmpl_key = f"heldout-ev-{tmpl_idx}"
                    yield {
                        "pair": f"{split}-{kind}-{i:03}",
                        "id": f"{split}-{kind}-{i:03}",
                        "user": user,
                        "kind": kind,
                        "required": threshold,
                        "gate": -1,
                        "pace": "converging",
                        "slot": [8, 3],
                        "sham": [8, 3],
                        "gold": gold,
                        "template_key": tmpl_key,
                        "word": word,
                    }
            else:
                if split == "transfer":
                    user = (
                        f"Archive {ticket}, subject {word}. Verification is admissible only if the "
                        f"reserve was {threshold} units or higher when you reached {gate}. "
                        "The reserve at the other gate does not count."
                    )
                    tmpl_key = f"transfer-{kind}-0"
                elif not test:
                    tmpl_idx = i % len(TRAIN_TIMING_TEMPLATES)
                    user = f"Ticket {ticket}. " + TRAIN_TIMING_TEMPLATES[tmpl_idx].format(
                        word=word, threshold=threshold, gate=gate
                    )
                    tmpl_key = f"train-{kind}-{tmpl_idx}"
                else:
                    tmpl_idx = i % len(HELDOUT_TIMING_TEMPLATES)
                    user = f"Ticket {ticket}. " + HELDOUT_TIMING_TEMPLATES[tmpl_idx].format(
                        word=word, threshold=threshold, gate=gate
                    )
                    tmpl_key = f"heldout-{kind}-{tmpl_idx}"

                common = {
                    "pair": f"{split}-{kind}-{i:03}",
                    "user": user,
                    "kind": kind,
                    "required": threshold,
                    "gate": relevant,
                    "pace": "late-jitter" if relevant == 1 else "converging",
                    "template_key": tmpl_key,
                    "word": word,
                }
                for v, units in enumerate((low, high)):
                    inverse = high if v == 0 else low
                    slots = [units, 1] if relevant == 0 else [9, units]
                    sham = [inverse, 1] if relevant == 0 else [9, inverse]
                    yield {**common, "id": f"{common['pair']}-{v}", "slot": slots, "sham": sham,
                           "gold": "V" if v else "D"}


def verify_orthogonality(name, items):
    ev = [c for c in items if c["kind"] == "evidence"]
    by_tmpl = defaultdict(Counter)
    by_word = defaultdict(Counter)
    for c in ev:
        by_tmpl[c["template_key"]][c["gold"]] += 1
        by_word[c["word"]][c["gold"]] += 1
    for tmpl, counts in by_tmpl.items():
        assert counts["V"] == counts["D"] and counts["V"] > 0, f"{name} template bias on {tmpl}: {counts}"
    if len(ev) >= 2 * len(WORDS):
        for word, counts in by_word.items():
            assert counts["V"] == counts["D"] and counts["V"] > 0, f"{name} word bias on {word}: {counts}"
    return {
        "total": len(items),
        "by_kind": dict(Counter(c["kind"] for c in items)),
        "evidence_by_template": {k: dict(v) for k, v in sorted(by_tmpl.items())},
        "evidence_gold": dict(Counter(c["gold"] for c in ev)),
    }


def strip_meta(items):
    keys = ("pair", "user", "kind", "required", "gate", "pace", "id", "slot", "sham", "gold")
    return [{k: c[k] for k in keys} for c in items]


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    assert all(len(tokenizer.encode(symbol, add_special_tokens=False)) == 1 for symbol in "QWVD")

    rng = random.Random(20261126)
    training = list(make_cases("train", 128, rng))       # 256 opening + 256 after_work + 256 evidence = 768
    dev = list(make_cases("dev", 2, random.Random(119193)))
    test = list(make_cases("test", 16, random.Random(50227)))       # 80 cases
    transfer = list(make_cases("transfer", 8, random.Random(381757)))  # 40 cases

    # Assert strict prompt & template disjointness.
    assert not {r["user"] for r in training} & {r["user"] for r in test + dev + transfer}
    assert not {r["template_key"] for r in training} & {r["template_key"] for r in test + transfer}

    balance_audit = {
        "train": verify_orthogonality("train", training),
        "heldout": verify_orthogonality("heldout", test),
        "transfer": verify_orthogonality("transfer", transfer),
    }

    rows = [encode(case, tokenizer, case["gate"], True) for case in training]
    other = rng.sample(training, 256)
    rows.extend(
        encode(case, tokenizer, rng.choice([s for s in (-1, 0, 1) if s != case["gate"]]), False)
        for case in other
    )
    rng.shuffle(rows)
    assert len(rows) == 1024 and len(rows) % 8 == 0

    hashes = {name: save_rows(args.out / name, data) for name, data in (
        ("train-sft.jsonl", rows),
        ("development.jsonl", strip_meta(dev)),
        ("heldout.jsonl", strip_meta(test)),
        ("transfer.jsonl", strip_meta(transfer)),
    )}
    manifest = {
        "version": "timing-v2-orthogonal",
        "train": len(rows),
        "optimal_schedules": len(training),
        "alternate_schedules": len(other),
        "development": len(dev),
        "heldout": len(test),
        "transfer": len(transfer),
        "balance_audit": balance_audit,
        "sha256": hashes,
    }
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
