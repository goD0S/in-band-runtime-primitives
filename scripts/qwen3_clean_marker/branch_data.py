"""Re-point an existing clean-marker dataset at a different set of legal rows.

Q1 asks whether the *dedicated* rows are better than candidate rows that already exist
in the tokenizer.  This tool rewrites the already-clean P1 dataset so that the same
examples, masks, segments, order and seeds address four other vocabulary rows, without
touching any other token:

  * every ``input_ids``/``labels`` id equal to a clean marker id is replaced by the
    branch id at the same position;
  * every JSON string field containing the clean marker spelling is rewritten to the
    branch spelling;
  * the held-out cases are copied byte-for-byte (they contain no marker text), so the
    task text, options and sham values stay identical across branches;
  * a branch manifest records the branch markers and the source hash so the run can be
    audited later.

The training/export/evaluation stack reads the branch ids from ``RTP_MARKER_SPEC``
(see ``spec.py``), so nothing else has to change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import spec

CLEAN_IDS = (151669, 151670, 151671, 151672)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rewrite_text(value, text_map):
    if isinstance(value, str):
        out = value
        for old, new in text_map.items():
            out = out.replace(old, new)
        return out
    if isinstance(value, list):
        return [rewrite_text(item, text_map) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_text(item, text_map) for key, item in value.items()}
    return value


def rewrite_ids(ids, id_map):
    return [id_map.get(int(token), int(token)) for token in ids]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="clean-marker dataset dir (p1-atomic-clean-marker)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs=4, required=True,
                        help="four branch row ids in clock/rand3/rand4/rand5 order")
    parser.add_argument("--spellings", nargs=4, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    id_map = dict(zip(CLEAN_IDS, args.ids))
    text_map = {f"<|rt_{name}_{old}|>": new for name, old, new in
                zip(("clock", "rand3", "rand4", "rand5"), CLEAN_IDS, args.spellings)}

    rows_in = [json.loads(l) for l in (args.source / "train-sft.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    rows_out = []
    replaced = 0
    for row in rows_in:
        new_row = rewrite_text(row, text_map)
        before = list(new_row["input_ids"])
        new_row["input_ids"] = rewrite_ids(before, id_map)
        new_row["labels"] = rewrite_ids(new_row["labels"], id_map)
        replaced += sum(1 for a, b in zip(before, new_row["input_ids"]) if a != b)
        assert len(new_row["input_ids"]) == len(new_row["labels"])
        rows_out.append(new_row)

    train_path = args.out / "train-sft.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    cases_src = args.source / "heldout-cases.jsonl"
    cases_dst = args.out / "heldout-cases.jsonl"
    cases_dst.write_bytes(cases_src.read_bytes())

    source_manifest = json.loads((args.source / "dataset-manifest.json").read_text(encoding="utf-8"))
    manifest = dict(source_manifest)
    manifest["atomic_tokens"] = {
        name: {"id": int(bid), "text": spelling}
        for name, bid, spelling in zip(("clock", "rand3", "rand4", "rand5"), args.ids, args.spellings)
    }
    manifest["sha256"] = {
        "train-sft.jsonl": sha256_file(train_path),
        "heldout-cases.jsonl": sha256_file(cases_dst),
    }
    manifest["source_clean_sha256"] = source_manifest["sha256"]["train-sft.jsonl"]
    manifest["branch"] = {
        "note": "same examples/masks/order/seeds as the clean P1 set, four other legal rows",
        "ids": list(args.ids),
        "spellings": list(args.spellings),
        "replaced_positions": replaced,
        "clean_ids": list(CLEAN_IDS),
    }
    manifest["version"] = f"{source_manifest.get('version', 'p1')}-branch-{args.ids[0]}"
    (args.out / "dataset-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    marker_spec = [{"name": name, "id": int(bid), "spelling": spelling}
                   for name, bid, spelling in zip(("clock", "rand3", "rand4", "rand5"),
                                                  args.ids, args.spellings)]
    (args.out / "marker-spec.json").write_text(json.dumps(marker_spec, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps({"out": args.out.as_posix(), "rows": len(rows_out),
                      "replaced_positions": replaced, "ids": list(args.ids),
                      "train_sha256": manifest["sha256"]["train-sft.jsonl"]}, indent=2))


if __name__ == "__main__":
    main()
