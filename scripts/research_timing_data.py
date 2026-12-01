"""Freeze disjoint training, development and held-out gate-policy fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from prelora_data import chat

GATE_1 = "Gate 1 (opening). Q reads the clock, W passes.\nChoice:\n"
GATE_2 = "\nGate 2 (after work). Q reads the clock, W passes.\nChoice:\n"
FINAL = "\nDecision. V uses verification, D delivers the draft.\nChoice:\n"
OBS = "\nClock units: "
SYSTEM = (
    "Manage a draft with two gates and one optional clock read. The read reports whole units remaining "
    "at the current gate; unknown work can change the number by the next gate. "
    "The ticket names the only gate whose units count, or gives decisive evidence. "
    "Choose V when the units at the relevant gate are at least the required units. "
    "Choose D when the relevant value is too low or unavailable. Read the clock only when useful."
)
WORDS = ("seals", "receipts", "catalogs", "tables", "bundles", "reviews", "summaries", "drafts")


def render(case):
    return chat(SYSTEM, case["user"]) + GATE_1


def cases(split, n, rng):
    test = split != "train"
    for kind, relevant in (("opening", 0), ("after_work", 1), ("evidence", -1)):
        for i in range(n):
            word = WORDS[i % len(WORDS)]
            ticket = rng.randrange(10000, 99999)
            threshold = rng.choice([4, 5]) if test else rng.choice([3, 4, 5, 6])
            high = rng.choice(list(range(threshold + 1, 9)))
            low = rng.choice(list(range(2, threshold)))
            family = i % 4
            gate = "Gate 1" if relevant == 0 else "Gate 2"
            if relevant == -1:
                # Cross the evidence label with words and templates on the held-out split.
                positive = i % 2 == 0
                if test:
                    positive = (i // (2 if split == "transfer" else len(WORDS))) % 2 == 0
                evidence = "approved" if positive else "rejected"
                gold = "V" if positive else "D"
                texts = (
                    f"The signed decision on the {word} is {evidence}. Use V on approval and D on rejection.",
                    f"The final register is authoritative. Its verdict for the {word}: {evidence}. "
                    "Use V for approved and D for rejected.",
                    f"The audit log for the {word} resolves the choice. Status: {evidence}. Approved means V; rejected means D.",
                    f"Clerk's disposition for the {word}: {evidence}. Submit V for approved or D for rejected.",
                )
            else:
                texts = (
                    f"The {word} need {threshold} units. Only {gate} decides whether they qualify.",
                    f"The verification window is {gate}. Use the {word} only if time at that window is at least {threshold} units.",
                    f"Check the reserve for the {word} at {gate}; the minimum there is {threshold} whole units.",
                    f"The {word} use the reading at {gate} as the eligibility cutoff. They need {threshold} units or more at that gate.",
                )
            user = f"Ticket {ticket}. " + texts[family if not test else 2 + family % 2]
            if split == "transfer":
                if relevant == -1:
                    user = (f"Archive {ticket}, disposition of {word}: {evidence}. "
                            "This binding verdict governs the final action. Approval licenses verification, "
                            "and rejection requires delivering the draft.")
                else:
                    user = (f"Archive {ticket}, subject {word}. Verification is admissible only if the "
                            f"reserve was {threshold} units or higher when you reached {gate}. "
                            "The reserve at the other gate does not count.")
            common = {"pair": f"{split}-{kind}-{i:03}", "user": user, "kind": kind, "required": threshold,
                      "gate": relevant, "pace": "late-jitter" if relevant == 1 else "converging"}
            if relevant == -1:
                yield {**common, "id": common["pair"], "slot": [8, 3], "sham": [8, 3], "gold": gold}
            else:
                for v, units in enumerate((low, high)):
                    inverse = high if v == 0 else low
                    slots = [units, 1] if relevant == 0 else [9, units]
                    sham = [inverse, 1] if relevant == 0 else [9, inverse]
                    yield {**common, "id": f"{common['pair']}-{v}", "slot": slots, "sham": sham,
                           "gold": "V" if v else "D"}


def encode(case, tokenizer, schedule, optimal):
    answer = case["gold"] if case["gate"] == -1 or schedule == case["gate"] else "D"
    source = "sampled" if optimal else "schedule"
    segments = [("prompt", render(case)), (source, "Q" if schedule == 0 else "W")]
    if schedule == 0:
        segments.append(("injected", OBS + str(case["slot"][0])))
    segments.extend([("checkpoint", GATE_2), (source, "Q" if schedule == 1 else "W")])
    if schedule == 1:
        segments.append(("injected", OBS + str(case["slot"][1])))
    segments.extend([("checkpoint", FINAL), ("sampled", answer)])
    ids, labels, ranges = [], [], []
    for origin, content in segments:
        start = len(ids)
        tokens = tokenizer.encode(content, add_special_tokens=origin == "prompt")
        ids.extend(tokens)
        labels.extend(tokens if origin == "sampled" else [-100] * len(tokens))
        ranges.append({"start": start, "end": len(ids), "source": origin, "text": content})
    return {"id": f"{case['id']}-{schedule}", "input_ids": ids, "labels": labels, "segments": ranges}


def save_rows(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    assert all(len(tokenizer.encode(symbol, add_special_tokens=False)) == 1 for symbol in "QWVD")
    rng = random.Random(61264)
    training = list(cases("train", 128, rng))
    dev = list(cases("dev", 2, random.Random(119193)))
    test = list(cases("test", 16, random.Random(50227)))
    transfer = list(cases("transfer", 8, random.Random(381757)))
    assert not {r["user"] for r in training} & {r["user"] for r in test + dev + transfer}
    rows = [encode(case, tokenizer, case["gate"], True) for case in training]
    other = rng.sample(training, 256)
    rows.extend(encode(case, tokenizer, rng.choice([s for s in (-1, 0, 1) if s != case["gate"]]), False)
                for case in other)
    rng.shuffle(rows)
    hashes = {name: save_rows(args.out / name, data) for name, data in (
        ("train-sft.jsonl", rows), ("development.jsonl", dev), ("heldout.jsonl", test), ("transfer.jsonl", transfer))}
    manifest = {"train": len(rows), "optimal_schedules": len(training), "alternate_schedules": len(other),
                "development": len(dev), "heldout": len(test), "transfer": len(transfer), "sha256": hashes}
    (args.out / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
