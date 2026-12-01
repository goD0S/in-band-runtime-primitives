"""Prepare Qwen3-4B-Instruct-2507 native-chat datasets for runtime primitives.

Case generation is imported unchanged from the frozen producers:

  * research_timing_data_v2.make_cases  -> timing-v2-data
  * p1_atomic_data.make_*_cases         -> p1-atomic-data
  * p2_cot_deadline_data.make_*_cases   -> p2-cot-data

Only three things change for Qwen3-4B-Instruct-2507:

  * native chat framing that ends with the assistant generation prefix and
    contains no think tags,
  * the local tokenizer (local_files_only=True),
  * atomic control-token IDs 151648-151651.

Runs CPU-only and writes artifacts/research/qwen3-4b/.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

# Guarantee CPU-only execution for this preparation script.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import research_timing_data as timing_base
from p1_atomic_data import (
    SEED as P1_SEED,
    SYSTEM as P1_SYSTEM,
    atomic_key,
    compact_payload,
    expected_answer,
    make_heldout_cases as p1_make_heldout_cases,
    make_train_cases as p1_make_train_cases,
)
from p2_cot_deadline_data import (
    MARGIN_MS,
    SEED as P2_SEED,
    SYSTEM as P2_SYSTEM,
    choose_best_row,
    make_heldout_cases as p2_make_heldout_cases,
    make_train_cases as p2_make_train_cases,
)
from prelora_data import write_jsonl
from research_timing_data_v2 import (
    make_cases as timing_make_cases,
    strip_meta,
    verify_orthogonality,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507")
DEFAULT_OUT = ROOT / "artifacts" / "research" / "qwen3-4b"

ASSISTANT_PREFIX = "<|im_start|>assistant\n"
TIMING_SEED = 20261126

ATOMIC_TOKENS = {
    "clock": {"id": 151648, "text": "<|box_start|>"},
    "rand3": {"id": 151649, "text": "<|box_end|>"},
    "rand4": {"id": 151650, "text": "<|quad_start|>"},
    "rand5": {"id": 151651, "text": "<|quad_end|>"},
}
CLOCK_ID = ATOMIC_TOKENS["clock"]["id"]
CLOCK_TEXT = ATOMIC_TOKENS["clock"]["text"]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(path, manifest):
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def assistant_chat(system, user, tokenizer):
    """Render the native Qwen3-4B-Instruct-2507 chat prefix for an assistant turn."""
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not text.endswith(ASSISTANT_PREFIX):
        raise ValueError(f"Unexpected assistant prefix: {text[-48:]!r}")
    if "<think" in text:
        raise ValueError("Qwen3-4B-Instruct-2507 chat must not contain think tags")
    return text


def verify_tokens(tokenizer, model_path):
    """Assert one-token round-trips for the atomic tokens and the Q/W/V/D answers."""
    roundtrip = {}
    for name, info in ATOMIC_TOKENS.items():
        encoded = tokenizer.encode(info["text"], add_special_tokens=False)
        if encoded != [info["id"]]:
            raise AssertionError(f"{name} ({info['text']}): expected [{info['id']}], got {encoded}")
        decoded = tokenizer.decode([info["id"]])
        if decoded != info["text"]:
            raise AssertionError(f"{name} ({info['id']}): decoded {decoded!r} != {info['text']!r}")
        roundtrip[name] = {"id": info["id"], "text": info["text"], "encoded": encoded, "decoded": decoded}

    chars = {}
    for symbol in "QWVD":
        encoded = tokenizer.encode(symbol, add_special_tokens=False)
        if len(encoded) != 1:
            raise AssertionError(f"{symbol!r}: expected 1 token, got {encoded}")
        chars[symbol] = {"id": encoded[0], "decoded": tokenizer.decode(encoded)}

    return {
        "model": str(model_path.resolve()),
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "assistant_prefix": ASSISTANT_PREFIX,
        "atomic_tokens": ATOMIC_TOKENS,
        "roundtrip": roundtrip,
        "single_character_tokens": chars,
    }


def timing_encode(case, tokenizer, schedule, optimal):
    """research_timing_data.encode with the native Qwen3 chat prefix."""
    answer = case["gold"] if case["gate"] == -1 or schedule == case["gate"] else "D"
    source = "sampled" if optimal else "schedule"
    prompt_text = assistant_chat(timing_base.SYSTEM, case["user"], tokenizer) + timing_base.GATE_1
    segments = [("prompt", prompt_text), (source, "Q" if schedule == 0 else "W")]
    if schedule == 0:
        segments.append(("injected", timing_base.OBS + str(case["slot"][0])))
    segments.extend([("checkpoint", timing_base.GATE_2), (source, "Q" if schedule == 1 else "W")])
    if schedule == 1:
        segments.append(("injected", timing_base.OBS + str(case["slot"][1])))
    segments.extend([("checkpoint", timing_base.FINAL), ("sampled", answer)])
    ids, labels, ranges = [], [], []
    for origin, content in segments:
        start = len(ids)
        tokens = tokenizer.encode(content, add_special_tokens=origin == "prompt")
        ids.extend(tokens)
        labels.extend(tokens if origin == "sampled" else [-100] * len(tokens))
        ranges.append({"start": start, "end": len(ids), "source": origin, "text": content})
    return {"id": f"{case['id']}-{schedule}", "input_ids": ids, "labels": labels, "segments": ranges}


def p1_encode_row(case, tokenizer):
    """p1_atomic_data.encode_row with the native Qwen3 chat prefix and token IDs."""
    prompt_text = assistant_chat(P1_SYSTEM, case["user"], tokenizer)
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
        segments.append({"start": start, "end": len(ids), "source": "sampled",
                         "text": ATOMIC_TOKENS[key]["text"]})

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


def p2_encode_train_row(case, tokenizer):
    """p2_cot_deadline_data.encode_train_row with native Qwen3 chat and the new clock ID."""
    prompt_text = assistant_chat(P2_SYSTEM, case["user"], tokenizer)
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
                f"Safe budget: {safe} ms; lowest cost {min_row['key']} ({min_row['cost_ms']} ms) "
                f"exceeds safe budget.\n"
                f"ACTION READY<|im_end|>"
            )
        post_ids = tokenizer.encode(post, add_special_tokens=False)
        s = len(ids)
        ids.extend(post_ids)
        labels.extend(post_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": post})

    else:
        post = f"Thought: Direct directive given; no clock query needed.\n{case['gold_action']}<|im_end|>"
        post_ids = tokenizer.encode(post, add_special_tokens=False)
        s = len(ids)
        ids.extend(post_ids)
        labels.extend(post_ids)
        segments.append({"start": s, "end": len(ids), "source": "sampled", "text": post})

    return {"id": case["id"], "kind": kind, "input_ids": ids, "labels": labels, "segments": segments}


def build_timing(tokenizer, model_path, out_root):
    rng = random.Random(TIMING_SEED)
    training = list(timing_make_cases("train", 128, rng))
    dev = list(timing_make_cases("dev", 2, random.Random(119193)))
    test = list(timing_make_cases("test", 16, random.Random(50227)))
    transfer = list(timing_make_cases("transfer", 8, random.Random(381757)))

    if {r["user"] for r in training} & {r["user"] for r in test + dev + transfer}:
        raise AssertionError("Timing prompt overlap between train and evaluation splits")
    if {r["template_key"] for r in training} & {r["template_key"] for r in test + transfer}:
        raise AssertionError("Timing template overlap between train and evaluation splits")

    balance_audit = {
        "train": verify_orthogonality("train", training),
        "heldout": verify_orthogonality("heldout", test),
        "transfer": verify_orthogonality("transfer", transfer),
    }

    rows = [timing_encode(case, tokenizer, case["gate"], True) for case in training]
    other = rng.sample(training, 256)
    rows.extend(
        timing_encode(case, tokenizer, rng.choice([s for s in (-1, 0, 1) if s != case["gate"]]), False)
        for case in other
    )
    rng.shuffle(rows)
    if len(rows) != 1024 or len(test) != 80 or len(transfer) != 40:
        raise AssertionError(f"Unexpected timing counts: {len(rows)}, {len(test)}, {len(transfer)}")
    max_len = max(len(row["input_ids"]) for row in rows)
    if max_len > 512:
        raise AssertionError(f"Timing train sequence length {max_len} exceeds 512")

    out = out_root / "timing-v2-data"
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "train-sft.jsonl": rows,
        "development.jsonl": strip_meta(dev),
        "heldout.jsonl": strip_meta(test),
        "transfer.jsonl": strip_meta(transfer),
    }
    for name, data in files.items():
        write_jsonl(out / name, data)

    manifest = {
        "version": "timing-v2-orthogonal-qwen3-4b",
        "model": str(model_path.resolve()),
        "chat_format": "qwen3-4b-instruct-2507-native",
        "assistant_prefix": ASSISTANT_PREFIX,
        "train": len(rows),
        "max_train_tokens": max_len,
        "optimal_schedules": len(training),
        "alternate_schedules": len(other),
        "development": len(dev),
        "heldout": len(test),
        "transfer": len(transfer),
        "balance_audit": balance_audit,
        "sha256": {name: sha256_file(out / name) for name in files},
    }
    write_manifest(out / "dataset-manifest.json", manifest)
    return manifest


def build_p1(tokenizer, model_path, out_root):
    rng = random.Random(P1_SEED)
    train_cases = p1_make_train_cases(rng)
    heldout_cases = p1_make_heldout_cases(random.Random(P1_SEED + 999))
    if {c["user"] for c in train_cases} & {c["user"] for c in heldout_cases}:
        raise AssertionError("P1 prompt overlap between train and heldout")

    train_rows = [p1_encode_row(case, tokenizer) for case in train_cases]
    rng.shuffle(train_rows)
    if len(train_rows) != 1024 or len(heldout_cases) != 180:
        raise AssertionError(f"Unexpected P1 counts: {len(train_rows)}, {len(heldout_cases)}")
    max_len = max(len(row["input_ids"]) for row in train_rows)
    if max_len > 512:
        raise AssertionError(f"P1 train sequence length {max_len} exceeds 512")

    out = out_root / "p1-atomic-data"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train-sft.jsonl", train_rows)
    write_jsonl(out / "heldout-cases.jsonl", heldout_cases)

    manifest = {
        "version": "p1-atomic-qwen3-4b",
        "model": str(model_path.resolve()),
        "chat_format": "qwen3-4b-instruct-2507-native",
        "assistant_prefix": ASSISTANT_PREFIX,
        "atomic_tokens": ATOMIC_TOKENS,
        "train": len(train_rows),
        "max_train_tokens": max_len,
        "heldout": len(heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in heldout_cases)),
        "heldout_quoted_evidence": sum(
            1 for c in heldout_cases if c["kind"] == "evidence" and c["quoted"]
        ),
        "sha256": {
            "train-sft.jsonl": sha256_file(out / "train-sft.jsonl"),
            "heldout-cases.jsonl": sha256_file(out / "heldout-cases.jsonl"),
        },
    }
    write_manifest(out / "dataset-manifest.json", manifest)
    return manifest


def build_p2(tokenizer, model_path, out_root):
    rng = random.Random(P2_SEED)
    train_cases = p2_make_train_cases(rng)
    heldout_cases = p2_make_heldout_cases(random.Random(P2_SEED + 777))
    if {c["user"] for c in train_cases} & {c["user"] for c in heldout_cases}:
        raise AssertionError("P2 prompt overlap between train and heldout")

    train_rows = [p2_encode_train_row(case, tokenizer) for case in train_cases]
    rng.shuffle(train_rows)
    if len(train_rows) != 1024 or len(heldout_cases) != 80:
        raise AssertionError(f"Unexpected P2 counts: {len(train_rows)}, {len(heldout_cases)}")
    max_len = max(len(row["input_ids"]) for row in train_rows)
    if max_len > 512:
        raise AssertionError(f"P2 train sequence length {max_len} exceeds 512")

    out = out_root / "p2-cot-data"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train-sft.jsonl", train_rows)
    write_jsonl(out / "heldout-cases.jsonl", heldout_cases)

    manifest = {
        "version": "p2-cot-deadline-qwen3-4b",
        "model": str(model_path.resolve()),
        "chat_format": "qwen3-4b-instruct-2507-native",
        "assistant_prefix": ASSISTANT_PREFIX,
        "clock_token": {"id": CLOCK_ID, "text": CLOCK_TEXT},
        "train": len(train_rows),
        "max_train_tokens": max_len,
        "heldout": len(heldout_cases),
        "train_by_kind": dict(Counter(c["kind"] for c in train_cases)),
        "heldout_by_kind": dict(Counter(c["kind"] for c in heldout_cases)),
        "sha256": {
            "train-sft.jsonl": sha256_file(out / "train-sft.jsonl"),
            "heldout-cases.jsonl": sha256_file(out / "heldout-cases.jsonl"),
        },
    }
    write_manifest(out / "dataset-manifest.json", manifest)
    return manifest


def validate(out_root):
    from train_qwen3_4b_qlora import load_rows

    report = {}
    for name in ("timing-v2-data", "p1-atomic-data", "p2-cot-data"):
        path = out_root / name / "train-sft.jsonl"
        rows, digest = load_rows(path)
        report[name] = {
            "rows": len(rows),
            "max_tokens": max(len(row["input_ids"]) for row in rows),
            "sha256": digest,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    atomic_record = verify_tokens(tokenizer, args.model)
    (args.out / "atomic-tokens.json").write_text(
        json.dumps(atomic_record, indent=2) + "\n", encoding="utf-8"
    )

    manifests = {
        "timing-v2-data": build_timing(tokenizer, args.model, args.out),
        "p1-atomic-data": build_p1(tokenizer, args.model, args.out),
        "p2-cot-data": build_p2(tokenizer, args.model, args.out),
    }
    report = validate(args.out)

    summary = {
        "atomic_tokens": {name: info["id"] for name, info in ATOMIC_TOKENS.items()},
        "outputs": {
            name: {
                "train": manifest["train"],
                "max_train_tokens": manifest["max_train_tokens"],
                "heldout": manifest.get("heldout"),
                "development": manifest.get("development"),
                "transfer": manifest.get("transfer"),
            }
            for name, manifest in manifests.items()
        },
        "validation": report,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
