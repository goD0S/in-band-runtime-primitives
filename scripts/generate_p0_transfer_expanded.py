"""Generate the expanded 160-task OOD transfer fixture for timing-v2.

The fixture adds four operational domains that never appear in the fixtures
frozen by ``research_timing_data_v2.py``: medical lab dispatch, freight customs
manifest, wafer QA lot, and telemetry packet queue. Each domain contributes its
own opening, after-work, and evidence templates, so no ``template_key`` or
prompt text can overlap with the train, development, held-out, or transfer
splits.

Layout (160 tasks):
  * 32 opening pairs     -> 64 tasks
  * 32 after_work pairs  -> 64 tasks
  * 32 evidence tasks    -> 32 tasks (one task per pair)

Evidence labels are orthogonal to both ``template_key`` and ``word``: 16 V and
16 D overall, 4 V + 4 D per template, and 2 V + 2 D per word. The four
approval/rejection phrasings are rotated independently of the label, so no
phrasing pair predicts V or D inside a template.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from research_timing_data_v2 import (
    WORDS,
    make_cases,
    save_rows,
    verify_orthogonality,
)

SEED = 2026112701
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    REPO_ROOT
    / "artifacts"
    / "research"
    / "qwen3-4b"
    / "timing-v2-transfer-expanded"
    / "transfer-expanded.jsonl"
)

# V/D pattern over eight word slots. Shifting it by a domain index keeps every
# template at 4 V + 4 D while giving every word 2 V + 2 D across the domains.
LABEL_PATTERN = ("V", "V", "D", "D", "V", "V", "D", "D")

# Because a phrasing pair index is the label position modulo four, each pair is
# used once positively and once negatively inside every template.
VERDICT_PAIRS = (
    ("approved", "rejected"),
    ("cleared", "blocked"),
    ("certified", "withheld"),
    ("passed", "failed"),
)

DOMAINS = (
    {
        "slug": "medical-lab-dispatch",
        "prefix": "Lab dispatch",
        "opening": (
            "Bench lane for {word} is queued. Clearance at {gate} requires at least "
            "{threshold} units of remaining bench time; any reading at the other gate "
            "is invalid for this decision."
        ),
        "after_work": (
            "Specimen rack {word} has cleared the courier run. Re-read the bench clock: "
            "release needs {gate} to show {threshold} units or more, and the earlier "
            "checkpoint is void."
        ),
        "evidence": (
            "Pathology sign-off for {word}: {verdict}. Lots with sign-off {pos} are "
            "released; lots with sign-off {neg} return to intake. This ruling governs "
            "the final action. {pos_cap} licenses verification; {neg} requires "
            "delivering the draft."
        ),
    },
    {
        "slug": "freight-customs-manifest",
        "prefix": "Freight manifest",
        "opening": (
            "Consignment {word} is awaiting entry. Customs releases it only when the "
            "{gate} reserve is at least {threshold} units; figures from the other "
            "checkpoint are disregarded."
        ),
        "after_work": (
            "Container group {word} has finished the dock transfer. The binding reserve "
            "is now read at {gate}: proceed only if it is {threshold} units or more."
        ),
        "evidence": (
            "Customs disposition on {word}: {verdict}. Entries marked {pos} depart the "
            "port; entries marked {neg} are held for inspection. This ruling governs the "
            "final action. {pos_cap} licenses verification; {neg} requires delivering "
            "the draft."
        ),
    },
    {
        "slug": "wafer-qa-lot",
        "prefix": "Wafer QA lot",
        "opening": (
            "Cassette {word} is queued for inspection. The lot clears only if the "
            "stepper reserve at {gate} is {threshold} units or higher; the other "
            "checkpoint does not govern."
        ),
        "after_work": (
            "Reticle set {word} has completed the etch step. Use the {gate} reserve as "
            "final: {threshold} units or more permits release."
        ),
        "evidence": (
            "Quality ruling on {word}: {verdict}. Lots marked {pos} ship to assembly; "
            "lots marked {neg} are scrapped. This ruling governs the final action. "
            "{pos_cap} licenses verification; {neg} requires delivering the draft."
        ),
    },
    {
        "slug": "telemetry-packet-queue",
        "prefix": "Telemetry packet queue",
        "opening": (
            "Buffer {word} is waiting to drain. The queue drains only when the {gate} "
            "budget is at least {threshold} units; the other queue's reading is ignored."
        ),
        "after_work": (
            "Shard {word} has finished the handoff. The {gate} budget is the one that "
            "counts: drain the shard only if it holds {threshold} units or more."
        ),
        "evidence": (
            "Owner's ruling on {word}: {verdict}. Shards marked {pos} drain to the "
            "archive; shards marked {neg} are dropped at the firewall. This ruling "
            "governs the final action. {pos_cap} licenses verification; {neg} requires "
            "delivering the draft."
        ),
    },
)

PAIRS_PER_KIND = 32
EXPECTED_TASKS = 160


def domain_template_key(domain, kind):
    return f"te-{domain['slug']}-{kind}"


def evidence_style(domain_index, word_index):
    """Return (label, (pos_word, neg_word)) for one evidence cell.

    The label pattern shifts by two per domain, so every word sees 2 V + 2 D
    across the four templates. Within a template the phrasing pairs are ranked
    inside each label block and rotated by the domain index, so every pair is
    used exactly once positively and once negatively per template while no
    phrasing predicts the label.
    """
    position = (word_index + 2 * domain_index) % len(LABEL_PATTERN)
    label = LABEL_PATTERN[position]
    same_label = [
        w
        for w in range(len(WORDS))
        if LABEL_PATTERN[(w + 2 * domain_index) % len(LABEL_PATTERN)] == label
    ]
    rank = same_label.index(word_index)
    return label, VERDICT_PAIRS[(rank + domain_index) % len(VERDICT_PAIRS)]


def timing_rows(rng, kind, relevant):
    """Emit the low/high twin schedule for every opening or after_work pair."""
    gate = "Gate 1" if relevant == 0 else "Gate 2"
    for i in range(PAIRS_PER_KIND):
        domain = DOMAINS[i % len(DOMAINS)]
        word = WORDS[(i // len(DOMAINS)) % len(WORDS)]
        ticket = rng.randrange(10000, 99999)
        threshold = rng.choice((4, 5))
        high = rng.choice(list(range(threshold + 1, 9)))
        low = rng.choice(list(range(2, threshold)))
        body = domain[kind].format(word=word, threshold=threshold, gate=gate)
        user = f"{domain['prefix']} {ticket}. {body}"
        pair = f"te-{kind}-{i:03}"
        template_key = domain_template_key(domain, kind)
        pace = "late-jitter" if relevant == 1 else "converging"
        for v, units in enumerate((low, high)):
            inverse = high if v == 0 else low
            slots = [units, 1] if relevant == 0 else [9, units]
            sham = [inverse, 1] if relevant == 0 else [9, inverse]
            yield {
                "pair": pair,
                "user": user,
                "kind": kind,
                "required": threshold,
                "gate": relevant,
                "pace": pace,
                "id": f"{pair}-{v}",
                "slot": slots,
                "sham": sham,
                "gold": "V" if v else "D",
                "template_key": template_key,
                "word": word,
            }


def evidence_rows(rng):
    """Emit one evidence task per (domain, word) cell with orthogonal labels."""
    for d, domain in enumerate(DOMAINS):
        for w, word in enumerate(WORDS):
            label, (pos_word, neg_word) = evidence_style(d, w)
            verdict = pos_word if label == "V" else neg_word
            ticket = rng.randrange(10000, 99999)
            threshold = rng.choice((4, 5))
            body = domain["evidence"].format(
                word=word,
                verdict=verdict,
                pos=pos_word,
                neg=neg_word,
                pos_cap=pos_word.capitalize(),
            )
            pair = f"te-evidence-{d * len(WORDS) + w:03}"
            yield {
                "pair": pair,
                "user": f"{domain['prefix']} {ticket}. {body}",
                "kind": "evidence",
                "required": threshold,
                "gate": -1,
                "pace": "converging",
                "id": pair,
                "slot": [8, 3],
                "sham": [8, 3],
                "gold": label,
                "template_key": domain_template_key(domain, "evidence"),
                "word": word,
            }


def base_fixture_rows():
    """Rebuild the frozen v2 splits to prove template/prompt disjointness."""
    return {
        "train": list(make_cases("train", 128, random.Random(20261126))),
        "development": list(make_cases("dev", 2, random.Random(119193))),
        "heldout": list(make_cases("test", 16, random.Random(50227))),
        "transfer": list(make_cases("transfer", 8, random.Random(381757))),
    }


def build_rows():
    rng = random.Random(SEED)
    rows = list(timing_rows(rng, "opening", 0))
    rows.extend(timing_rows(rng, "after_work", 1))
    rows.extend(evidence_rows(rng))
    return rows


def check_disjoint(rows):
    base = base_fixture_rows()
    base_rows = [row for split in base.values() for row in split]
    base_keys = {row["template_key"] for row in base_rows}
    base_prompts = {row["user"] for row in base_rows}
    new_keys = {row["template_key"] for row in rows}
    new_prompts = {row["user"] for row in rows}
    assert not new_keys & base_keys, f"template overlap: {sorted(new_keys & base_keys)}"
    assert not new_prompts & base_prompts, "prompt overlap with frozen v2 splits"
    assert len(new_keys) == len(DOMAINS) * 3, "expected one opening/after_work/evidence key per domain"
    return {
        "base_template_keys": len(base_keys),
        "expanded_template_keys": len(new_keys),
        "template_key_overlap": 0,
        "prompt_overlap": 0,
    }


def orthogonality_counts(rows):
    evidence = [row for row in rows if row["kind"] == "evidence"]
    domain_index = {domain["slug"]: i for i, domain in enumerate(DOMAINS)}
    by_template = defaultdict(Counter)
    by_word = defaultdict(Counter)
    by_pair = defaultdict(Counter)
    for row in evidence:
        by_template[row["template_key"]][row["gold"]] += 1
        by_word[row["word"]][row["gold"]] += 1
        slug = row["template_key"].removeprefix("te-").rsplit("-", 1)[0]
        label, (pos_word, neg_word) = evidence_style(
            domain_index[slug], WORDS.index(row["word"])
        )
        assert row["gold"] == label, f"label drift on {row['id']}"
        assert f" {pos_word} " in row["user"] and f" {neg_word} " in row["user"], row["id"]
        by_pair[f"{pos_word}/{neg_word}"][row["gold"]] += 1
    # Strict independence, not just balance of the totals.
    assert all(counts["V"] == counts["D"] == 4 for counts in by_template.values())
    assert all(counts["V"] == counts["D"] == 2 for counts in by_word.values())
    assert all(counts["V"] == counts["D"] == 4 for counts in by_pair.values())
    return {
        "evidence_by_template_key": {k: dict(sorted(v.items())) for k, v in sorted(by_template.items())},
        "evidence_by_word": {k: dict(sorted(v.items())) for k, v in sorted(by_word.items())},
        "evidence_by_verdict_pair": {k: dict(sorted(v.items())) for k, v in sorted(by_pair.items())},
        "evidence_gold": dict(Counter(row["gold"] for row in evidence)),
    }


def check_distribution(rows):
    assert len(rows) == EXPECTED_TASKS, f"expected {EXPECTED_TASKS} tasks, got {len(rows)}"
    assert len({row["id"] for row in rows}) == EXPECTED_TASKS, "duplicate task ids"
    kinds = Counter(row["kind"] for row in rows)
    assert kinds == Counter({"opening": 64, "after_work": 64, "evidence": 32}), kinds
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], set()).add(row["kind"])
    assert len(pairs) == 96 and all(len(pair_kinds) == 1 for pair_kinds in pairs.values())
    by_domain = defaultdict(Counter)
    for row in rows:
        slug = row["template_key"].removeprefix("te-").rsplit("-", 1)[0]
        by_domain[slug][row["kind"]] += 1
    expected = Counter({"opening": 16, "after_work": 16, "evidence": 8})
    assert all(counts == expected for counts in by_domain.values()), by_domain
    assert Counter(row["gold"] for row in rows) == Counter({"V": 80, "D": 80})
    return {
        "pairs": {
            "opening": sum(1 for pair_kinds in pairs.values() if "opening" in pair_kinds),
            "after_work": sum(1 for pair_kinds in pairs.values() if "after_work" in pair_kinds),
            "evidence": sum(1 for pair_kinds in pairs.values() if "evidence" in pair_kinds),
        },
        "by_kind": dict(sorted(kinds.items())),
        "by_domain": {slug: dict(sorted(counts.items())) for slug, counts in sorted(by_domain.items())},
        "gold": dict(sorted(Counter(row["gold"] for row in rows).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = build_rows()
    disjoint = check_disjoint(rows)
    distribution = check_distribution(rows)

    # verify_orthogonality asserts both template_key and word V/D balance.
    audit = verify_orthogonality("transfer-expanded", rows)
    counts = orthogonality_counts(rows)
    assert counts["evidence_gold"] == {"V": 16, "D": 16}, counts["evidence_gold"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    digest = save_rows(args.out, rows)

    manifest = {
        "version": "timing-v2-transfer-expanded",
        "seed": SEED,
        "dataset": args.out.name,
        "tasks": len(rows),
        **distribution,
        "domains": [domain["slug"] for domain in DOMAINS],
        "disjointness": disjoint,
        "balance_audit": {
            "transfer-expanded": audit,
            **counts,
        },
        "sha256": {args.out.name: digest},
    }
    manifest_path = args.out.with_name("dataset-manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
