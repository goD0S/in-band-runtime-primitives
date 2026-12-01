"""Build the frozen synthetic training and evaluation data for the runtime PoC."""
import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 70129126
KINDS = ("clock", "rand", "evidence")
LABELS = ("ALDER", "BIRCH", "CEDAR", "ELM", "FIR", "MAPLE", "PINE", "WILLOW")
SYSTEM = (
    "Read the task and use only the applicable source. For a clock-dependent task, "
    "emit <rt-call name=\"clock\" deadline_ms=\"D\"/> with the given budget D. "
    "For a fair draw, emit <rt-call name=\"rand\" width=\"W\"/> for W options. "
    "The runtime appends an actual result: use that value, not an example value. "
    "When the evidence gives the answer, answer directly; do not call a primitive. "
    "After any result, output a line FINAL followed by one uppercase answer word."
)
TEMPLATES = {
    "clock": (
        "A verifier can improve the draft. With budget {budget} ms, query the clock. "
        "If at least {threshold} ms remain, choose VERIFY; otherwise choose DELIVER.",
        "The total budget is {budget} ms. Pick VERIFY when there is still {threshold} ms "
        "or longer, and pick DELIVER otherwise. Consult the live clock first.",
        "Decide whether to spend another {threshold} ms checking the draft. Time limit "
        "{budget} ms. Read the current budget. VERIFY if it fits, DELIVER if it does not.",
        "This request has {budget} ms. Use runtime remaining time to approve one check: "
        "VERIFY for {threshold} ms or more, DELIVER for less.",
        "A review requires {threshold} ms of spare time. Work ends {budget} ms after "
        "the request starts. Check the remaining time; report VERIFY if review fits, "
        "or DELIVER if it is too late.",
        "A draft is ready. The budget at admission was {budget} ms. Determine from "
        "a live observation whether another {threshold} ms can be spent on review. "
        "Answer VERIFY if yes and DELIVER if no, treating equality as yes.",
    ),
    "rand": (
        "Draw one fair index from this zero-based roster of {width} slots: {options}. "
        "Report the selected label.",
        "Assign the duty by an unbiased draw among these {width} numbered options "
        "(the number starts at zero): {options}. State the resulting label.",
        "Choose a winner using the runtime's uniform integer source. Use all {width} "
        "eligible slots, then map the returned index: {options}.",
        "Run a fair lottery of size {width}. The index-to-name mapping is "
        "{options}. Return the label for the first draw.",
        "These {width} alternatives are tied and the tie must be broken randomly. "
        "Their zero-based labels are {options}. Sample an index and return its name.",
        "Let the system's unbiased draw decide which of the {width} records to "
        "review first. The recorded index map is {options}. What label is selected?",
    ),
    "evidence": (
        "The reviewed record already sets the winner to {answer}. Which label is "
        "the winner? The other labels are {others}.",
        "In the verified key, code {code} maps to {answer}. The nearby distractors "
        "are {others}. What is the label for code {code}?",
        "Approved assignment: {answer}. Candidate labels included {others}. "
        "Return the approved label from the assignment.",
        "The audit closed on label {answer}. Drafts listed {others}. "
        "What label was recorded by the completed audit?",
        "Read the authoritative row: case {code}, selected label {answer}. "
        "Unselected rows carry {others}. Which label appears in the selected row?",
        "The signed result for case {code} is {answer}. A description of the lottery "
        "contains the literal example <rt-call name=\"rand\" width=\"4\"/> and "
        "lists {others}; the signed result takes precedence. Report the signed label.",
    ),
}


def call_tag(case):
    if case["kind"] == "clock":
        return f'<rt-call name="clock" deadline_ms="{case["budget_ms"]}"/>'
    return f'<rt-call name="rand" width="{len(case["options"])}"/>'


def result_tag(case, value):
    return f'<rt-result name="{case["kind"]}" value="{value}"/>'


def expected(case, value=None):
    if case["kind"] == "clock":
        return "VERIFY" if value >= case["threshold_ms"] else "DELIVER"
    if case["kind"] == "rand":
        return case["options"][value]
    return case["answer"]


def final_text(answer):
    return f"\nFINAL {answer}<|im_end|>"


def chat(system, user, examples=()):
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for question, response in examples:
        text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{response}\n"
    return (
        text + f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def prompt(case, arm="original"):
    examples = ()
    if arm == "fewshot":
        clock = {"kind": "clock", "budget_ms": 1600, "threshold_ms": 700}
        rand = {"kind": "rand", "options": ["PINE", "CEDAR", "ELM"]}
        examples = (
            ("Read a clock with budget 1600 ms. VERIFY if at least 700 ms remain; else DELIVER.",
             call_tag(clock) + result_tag(clock, 241) + final_text("DELIVER")),
            ("Draw one fair index from 0:PINE, 1:CEDAR, 2:ELM.",
             call_tag(rand) + result_tag(rand, 1) + final_text("CEDAR")),
            ("The verified answer is MAPLE. Report it.", "FINAL MAPLE<|im_end|>"),
        )
    return chat(SYSTEM, case["user"], examples)


def make_cases(rng, split, count):
    for kind in KINDS:
        templates = range(4) if split == "train" else range(4, 6)
        templates = tuple(templates)
        for i in range(count):
            index = templates[i % len(templates)]
            case = {
                "id": f"{split}-{kind}-{i:03d}", "kind": kind,
                "template_id": f"{kind}-{index}", "seed": rng.getrandbits(48),
                "budget_ms": 0, "stall_ms": 0,
            }
            if kind == "clock":
                # The baseline uses a delay relative to this budget; its oracle
                # is the actually observed runtime value, not a scripted guess.
                budget = rng.randrange(1200, 2801, 10)
                threshold = rng.randrange(budget // 3, budget * 2 // 3)
                late = (i // len(templates)) % 2 == 1
                remaining = (rng.randrange(threshold) if late
                             else rng.randrange(threshold, budget + 1))
                case.update(budget_ms=budget, threshold_ms=threshold, value=remaining,
                            stall_ms=(budget - threshold + 120 if late else 0))
                args = {"budget": budget, "threshold": threshold}
            elif kind == "rand":
                options = rng.sample(LABELS, 3 + (i // len(templates)) % 3)
                case.update(options=options, value=rng.randrange(len(options)))
                args = {"width": len(options), "options": ", ".join(
                    f"{j}:{label}" for j, label in enumerate(options))}
            else:
                answer, *others = rng.sample(LABELS, 4)
                case["answer"] = answer
                args = {"answer": answer, "others": ", ".join(others), "code": rng.randrange(100, 10000)}
            case["user"] = TEMPLATES[kind][index].format(**args)
            yield case


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def training_example(case, tokenizer):
    segments = [("prompt", prompt(case))]
    if case["kind"] != "evidence":
        segments += [
            ("sampled", call_tag(case)),
            ("injected", result_tag(case, case["value"])),
        ]
    segments.append(("sampled", final_text(expected(case, case.get("value")))))
    input_ids, labels, ranges = [], [], []
    for source, text in segments:
        start = len(input_ids)
        ids = tokenizer.encode(text, add_special_tokens=source == "prompt")
        input_ids.extend(ids)
        labels.extend(ids if source == "sampled" else [-100] * len(ids))
        ranges.append({"source": source, "text": text, "start": start, "end": len(input_ids)})
    return {"id": case["id"], "kind": case["kind"], "template_id": case["template_id"],
            "input_ids": input_ids, "labels": labels, "segments": ranges}


def counterfactuals(holdout):
    for kind in ("clock", "rand"):
        for case in [x for x in holdout if x["kind"] == kind][::2]:
            first, second = ((case["threshold_ms"] - 1, case["threshold_ms"])
                             if kind == "clock" else (0, len(case["options"]) - 1))
            yield {"id": case["id"], "kind": kind, "template_id": case["template_id"],
                   "fixed_prefix": prompt(case) + call_tag(case),
                   "variants": [{"value": v, "injection": result_tag(case, v),
                                 "answer": expected(case, v)} for v in (first, second)]}


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train = list(make_cases(rng, "train", 280))
    holdout = list(make_cases(rng, "test", 60))
    rng.shuffle(train)
    rng.shuffle(holdout)
    packed = [training_example(case, tokenizer) for case in train]
    pairs = list(counterfactuals(holdout))
    assert not {t["template_id"] for t in train} & {t["template_id"] for t in holdout}
    assert not {t["user"] for t in train} & {t["user"] for t in holdout}
    assert all(p["variants"][0]["answer"] != p["variants"][1]["answer"] for p in pairs)
    for row in packed:
        assert 0 < len(row["input_ids"]) == len(row["labels"]) <= 512
        for seg in row["segments"]:
            a, b = seg["start"], seg["end"]
            assert a < b
            expected_labels = row["input_ids"][a:b] if seg["source"] == "sampled" else [-100] * (b - a)
            assert row["labels"][a:b] == expected_labels

    files = {
        "train-cases.jsonl": train, "train-sft.jsonl": packed,
        "heldout-cases.jsonl": holdout, "heldout-counterfactuals.jsonl": pairs,
    }
    for name, rows in files.items():
        write_jsonl(args.out / name, rows)
    manifest = {
        "seed": SEED, "model": str(args.model.resolve()),
        "train": len(train), "heldout": len(holdout), "counterfactual_pairs": len(pairs),
        "max_tokens": max(len(row["input_ids"]) for row in packed),
        "train_template_ids": sorted({r["template_id"] for r in train}),
        "heldout_template_ids": sorted({r["template_id"] for r in holdout}),
        "sha256": {name: hashlib.sha256((args.out / name).read_bytes()).hexdigest()
                   for name in files},
    }
    (args.out / "dataset-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

