"""Recheck training inputs, baseline scoring, and timed shutdown evidence."""
import argparse
import collections
import hashlib
import json
from datetime import datetime
from pathlib import Path

from tokenizers import Tokenizer

from prelora_data import KINDS, read_jsonl
from prelora_eval import grade, summarize
from verify_calls import check_call


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_data(root, tokenizer):
    data = root / "data"
    manifest = load(data / "dataset-manifest.json")
    for name, sha in manifest["sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == sha, name
    train = read_jsonl(data / "train-cases.jsonl")
    packed = read_jsonl(data / "train-sft.jsonl")
    heldout = read_jsonl(data / "heldout-cases.jsonl")
    pairs = read_jsonl(data / "heldout-counterfactuals.jsonl")
    assert len(packed) == len(train) == 840 and len(heldout) == 180 and len(pairs) == 60
    assert collections.Counter(r["kind"] for r in train) == dict.fromkeys(KINDS, 280)
    assert collections.Counter(r["kind"] for r in heldout) == dict.fromkeys(KINDS, 60)
    assert not {r["template_id"] for r in train} & {r["template_id"] for r in heldout}
    assert not {r["user"] for r in train} & {r["user"] for r in heldout}
    assert len({r["id"] for r in train + heldout}) == len(train) + len(heldout)
    assert {r["id"] for r in packed} == {r["id"] for r in train}
    assert {r["id"] for r in pairs} <= {r["id"] for r in heldout}
    for row in pairs:
        first, second = row["variants"]
        assert first["value"] != second["value"] and first["answer"] != second["answer"]
        assert row["fixed_prefix"].endswith("/>")
    for row in packed:
        position = 0
        for segment in row["segments"]:
            a, b = segment["start"], segment["end"]
            assert a == position < b
            position = b
            source = segment["source"]
            ids = tokenizer.encode(segment["text"], add_special_tokens=source == "prompt").ids
            assert ids == row["input_ids"][a:b]
            assert row["labels"][a:b] == (ids if source == "sampled" else [-100] * len(ids))
        assert position == len(row["input_ids"]) == len(row["labels"]) <= 512
    return manifest, heldout


def verify_mixed(root, tokenizer, heldout):
    lookup = {r["id"]: r for r in heldout}
    rows = read_jsonl(root / "mixed/mixed-runs.jsonl")
    keys = {(r["id"], r["arm"]) for r in rows}
    assert len(rows) == len(keys) == 360
    assert keys == {(case, arm) for case in lookup for arm in ("original", "fewshot")}
    injected_count = 0
    for row in rows:
        native = row["native_run"]
        assert native["invariants"]["ok"]
        assert grade(lookup[row["id"]], native) == row["score"]
        assert tokenizer.encode(native["prompt"]["text"], add_special_tokens=True).ids == native["prompt"]["ids"]
        for call in native["calls"]:
            if call["injected"]:
                assert tokenizer.encode(call["payload"], add_special_tokens=False).ids == call["payload_ids"]
                injected_count += 1
    result = load(root / "mixed/mixed-summary.json")
    actual = summarize(rows)
    assert actual["groups"] == result["groups"] and actual["paired"] == result["paired"]
    return {"heldout_runs": len(rows), "verified_injections": injected_count,
            "hf_tokenizer_matches_gguf_prompts_and_injected_payloads": True,
            "summary": result}


def verify_deadline(root):
    results = []
    fixtures = {}
    deadline_root = root / "deadline"
    for path in sorted(deadline_root.glob("*/episode.json")):
        step_file = path.with_name("steps.jsonl")
        row = load(path)
        snapshot = load(path.with_name("checkpoint.json"))
        fixture = load(path.with_name("fixture.json"))
        assert snapshot["records"] == fixture
        assert set(row["recovered"]["corrected"]) == set(snapshot["repaired"])
        assert set(row["recovered"]["pending"]) == set(fixture) - set(snapshot["repaired"])
        deadline = row["deadline_ns"]
        assert row["replace_worker_recovered"] and row["stop_lateness_ms"] >= 0
        if row["absolute_hhmm"]:
            wall = datetime.fromisoformat(row["wall_target"])
            assert wall.second == wall.microsecond == 0
            assert wall.utcoffset().total_seconds() == 8 * 3600
        else:
            if row["pair"] in fixtures:
                assert fixtures[row["pair"]] == (fixture, row["budget_ms"])
            fixtures[row["pair"]] = (fixture, row["budget_ms"])
        seen = set()
        for step in read_jsonl(step_file):
            native = step["native_run"]
            assert native["invariants"]["ok"]
            reply = step["worker_reply"]
            if reply and reply["status"] == "committed" and reply["saved_ns"] <= deadline:
                key = reply["key"]
                assert key not in seen
                assert snapshot["repaired"][key]["label"] == fixture[key]["label"]
                assert reply["commit_ns"] <= reply["saved_ns"] <= deadline
                assert snapshot["repaired"][key]["commit_ns"] == reply["commit_ns"]
                seen.add(key)
            for call in native["calls"]:
                if call["injected"]:
                    check_call(native, call)
        assert len(seen) == row["verified_commits_before_deadline"]
        results.append(row)
    assert len(results) == 21
    assert len({row["worker_pid"] for row in results}) == 21
    assert len(fixtures) == 6
    assert all({r["arm"] for r in results if r["pair"] == pair} == {"static", "auto", "native"}
               for pair in fixtures)
    assert sum(row["absolute_hhmm"] for row in results) == 3
    from deadline_eval import summarize as summarize_deadlines
    summary = load(deadline_root / "deadline-summary.json")
    assert summarize_deadlines(results) == summary
    relative = [row for row in results if not row["absolute_hhmm"]]
    paired = {}
    for pair in sorted(fixtures):
        scores = {row["arm"]: row["verified_commits_before_deadline"]
                  for row in relative if row["pair"] == pair}
        paired[pair] = scores
    absolute = [{
        "arm": row["arm"], "wall_target": row["wall_target"],
        "stop_lateness_ms": row["stop_lateness_ms"], "checkpoint_recovered": row["replace_worker_recovered"],
    } for row in results if row["absolute_hhmm"]]
    return {"all": summary, "relative_only": summarize_deadlines(relative),
            "paired_commits": paired, "absolute_only": absolute}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--include-deadline", action="store_true")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    data, heldout = verify_data(args.root, tokenizer)
    result = {"data": data, "baseline": verify_mixed(args.root, tokenizer, heldout)}
    if args.include_deadline:
        result["deadline"] = verify_deadline(args.root)
    path = args.root / ("audit.json" if args.include_deadline else "data-and-baseline-audit.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verified": list(result), "path": str(path)}))


if __name__ == "__main__":
    main()

