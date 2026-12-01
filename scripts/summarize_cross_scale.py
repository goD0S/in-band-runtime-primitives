#!/usr/bin/env python3
"""Summarize cross-scale runtime-primitive results.

Reads the audited JSON artifacts under --root and emits one structured JSON
summary plus GitHub-flavoured Markdown tables.  Standard library only.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = r"F:\AI\metatuned\runtime-primitives-poc\artifacts\research"

TRAINING_RUNS = [
    "time-lora-v2",
    "p1-atomic-lora",
    "p2-cot-lora",
    "qwen3-4b/timing-v2-qlora",
    "qwen3-4b/p1-atomic-qlora",
    "qwen3-4b/p1-atomic-v2-qlora",
    "qwen3-4b/p2-cot-v2-qlora",
]

TIMING_RUNS = [
    "timing-base",
    "timing-lora",
    "timing-v2-lora",
    "timing-transfer-base",
    "timing-transfer-lora",
    "timing-v2-transfer-lora",
    "qwen3-4b/timing-v2-base",
    "qwen3-4b/timing-v2-qlora-eval",
    "qwen3-4b/timing-v2-transfer-base",
    "qwen3-4b/timing-v2-transfer-qlora-eval",
]

TIMING_MODES = ["active", "none", "early", "late", "sham", "oracle"]
TIMING_SCOPES = ["all", "opening", "after_work", "evidence"]
TIMING_FIELDS = [
    "tasks",
    "correct",
    "query",
    "right_gate",
    "on_time",
    "verified_on_time",
    "avoidable_query",
    "useful",
]

ATOMIC_RUNS = [
    "p1-atomic-base",
    "p1-atomic-eval",
    "qwen3-4b/p1-atomic-base",
    "qwen3-4b/p1-atomic-eval",
    "qwen3-4b/p1-atomic-v2-base",
    "qwen3-4b/p1-atomic-v2-eval",
]

ATOMIC_ARMS = ["active", "none", "scheduled", "sham"]
ATOMIC_CONDS = ["clock", "rand", "evidence", "overall"]

XML_FIELDS = [
    "tasks",
    "correct",
    "query",
    "right_clock",
    "right_draw",
    "protocol_and_answer_ok",
    "both_correct",
    "gold_changes",
    "unparsed",
]

P2_RUNS = [
    "p2-cot-base",
    "p2-cot-eval",
    "qwen3-4b/p2-cot-v2-base",
    "qwen3-4b/p2-cot-v2-eval",
]

P2_ARM_ORDER = ["active", "auto", "sham", "static"]
SANDBOX_ARM_ORDER = ["active", "auto", "lora-active", "base-active", "static"]
SANDBOX_FIELDS = [
    "total_verified_commits",
    "mean_verified_commits",
    "model_shutdown_ready",
    "unfinished_killed",
    "valid_atomic_queries",
    "ready_lead_p50_ms",
    "max_stop_lateness_ms",
    "all_recovered",
]


# --------------------------------------------------------------------------
# Loading / extraction
# --------------------------------------------------------------------------
def read_json(path, label, kind, missing, allow_missing):
    """Return parsed JSON, or None when the file is missing.

    Missing files are always recorded.  When --allow-missing is absent the
    caller aborts later with a non-zero exit status.
    """
    if not path.is_file():
        missing.append({"label": label, "kind": kind, "path": str(path)})
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise SystemExit("error: invalid JSON in {}: {}".format(path, exc)) from exc


def pick(node, *keys):
    current = node
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def extract_training(data):
    return {
        "steps": data.get("steps"),
        "examples": data.get("examples"),
        "trainable": data.get("trainable"),
        "total": data.get("total"),
        "loss": data.get("loss"),
        "train_runtime_s": pick(data, "metrics", "train_runtime"),
        "peak_allocated_gib": data.get("peak_allocated_gib"),
        "adapter_sha256": data.get("adapter_sha256"),
    }


def extract_timing(data):
    modes = {}
    for mode in TIMING_MODES:
        modes[mode] = {}
        for scope in TIMING_SCOPES:
            node = pick(data, "modes", mode, scope)
            modes[mode][scope] = {
                field: (node.get(field) if isinstance(node, dict) else None)
                for field in TIMING_FIELDS
            }
    return {"trials": data.get("trials"), "modes": modes}


def extract_atomic_arm(node):
    if not isinstance(node, dict):
        return None
    return {
        "correct": node.get("correct"),
        "total": node.get("total"),
        "valid_calls": node.get("valid_calls"),
        "any_calls": node.get("any_calls"),
        "net_p50_ms": pick(node, "net_total_ms", "p50"),
        "net_p95_ms": pick(node, "net_total_ms", "p95"),
        "trigger_tokens_mean": node.get("trigger_tokens_mean"),
        "payload_tokens_mean": node.get("payload_tokens_mean"),
        "quoted_correct": node.get("quoted_correct"),
        "quoted_total": node.get("quoted_total"),
        "quoted_false_calls": node.get("quoted_false_calls"),
        "sham_followed": node.get("sham_followed"),
    }


def extract_atomic(data):
    arms_in = data.get("arms") or {}
    arms = {}
    for arm in ATOMIC_ARMS:
        node = arms_in.get(arm)
        arms[arm] = {
            cond: extract_atomic_arm(node.get(cond) if isinstance(node, dict) else None)
            for cond in ATOMIC_CONDS
        }

    paired_in = data.get("paired") or {}
    paired = {}
    for arm in ATOMIC_ARMS:
        node = paired_in.get(arm) or {}
        paired[arm] = {}
        for cond in ("clock", "rand"):
            pair = node.get(cond) if isinstance(node, dict) else None
            paired[arm][cond] = (
                {"both_correct": pair.get("both_correct"), "pairs": pair.get("pairs")}
                if isinstance(pair, dict)
                else None
            )

    return {"records": data.get("records"), "arms": arms, "paired": paired}


def extract_xml(data):
    modes_in = data.get("modes") or {}
    modes = {}
    for mode, mode_node in modes_in.items():
        modes[mode] = {}
        for cond in ("clock", "rand", "evidence"):
            node = (mode_node or {}).get(cond) if isinstance(mode_node, dict) else None
            if isinstance(node, dict):
                modes[mode][cond] = {
                    field: node.get(field) for field in XML_FIELDS if field in node
                }
    return {"requests": data.get("requests"), "modes": modes}


def extract_p2_paired(data):
    return {
        "records": data.get("records"),
        "arms": data.get("arms") or {},
        "paired": data.get("paired") or {},
    }


def extract_sandbox(data):
    arms_in = data.get("arms") or {}
    arms = {}
    for arm, node in arms_in.items():
        if not isinstance(node, dict):
            arms[arm] = None
            continue
        entry = {"episodes": node.get("episodes")}
        for field in SANDBOX_FIELDS:
            entry[field] = node.get(field)
        arms[arm] = entry
    return {"episodes": data.get("episodes"), "arms": arms}


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def fmt_int(value):
    if value is None:
        return "\u2014"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        return "{:,}".format(int(value))
    if isinstance(value, int):
        return "{:,}".format(value)
    return str(value)


def fmt_float(value, digits=1):
    if value is None:
        return "\u2014"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return "{:,.{d}f}".format(value, d=digits)
    return str(value)


def ratio(correct, total):
    if correct is None or not total:
        return "\u2014"
    return "{}/{} ({:.1f}%)".format(correct, total, 100.0 * correct / total)


def delta_pp(correct, total, base_correct):
    if correct is None or base_correct is None or not total:
        return "\u2014"
    return "{:+.1f} pp".format(100.0 * (correct - base_correct) / total)


def params_ratio(trainable, total):
    if trainable is None or not total:
        return "\u2014"
    return "{:,} / {:,} ({:.2f}%)".format(trainable, total, 100.0 * trainable / total)


def short_sha(value):
    if not value:
        return "\u2014"
    return str(value)[:12]


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def timing_split(label):
    return "Transfer" if "transfer" in label else "Heldout"


def ordered_arms(mapping, preferred):
    present = [arm for arm in preferred if arm in mapping]
    extra = sorted(arm for arm in mapping if arm not in preferred)
    return present + extra


def p1_delta(active, counter):
    if not isinstance(active, dict) or not isinstance(counter, dict):
        return "\u2014"
    return delta_pp(active.get("correct"), active.get("total"), counter.get("correct"))


# --------------------------------------------------------------------------
# Markdown sections
# --------------------------------------------------------------------------
def section_training(doc):
    rows = []
    for label in TRAINING_RUNS:
        entry = doc["training"].get(label)
        if entry is None:
            rows.append(["`{}`".format(label), "\u2014", "\u2014", "\u2014",
                         "\u2014", "\u2014", "\u2014", "pending"])
            continue
        rows.append([
            "`{}`".format(label),
            fmt_int(entry["steps"]),
            fmt_int(entry["examples"]),
            params_ratio(entry["trainable"], entry["total"]),
            fmt_float(entry["loss"], 4),
            fmt_float(entry["train_runtime_s"], 1),
            fmt_float(entry["peak_allocated_gib"], 2),
            short_sha(entry["adapter_sha256"]),
        ])
    return md_table(
        ["Run", "Steps", "Examples", "Trainable / Total", "Loss",
         "Runtime (s)", "Peak GiB", "Adapter SHA-256"],
        rows,
    )


def section_timing(doc):
    rows = []
    for label in TIMING_RUNS:
        entry = doc["p0_timing"].get(label)
        split = timing_split(label)
        if entry is None:
            rows.append(["`{}`".format(label), split, "\u2014", "\u2014", "\u2014",
                         "\u2014", "\u2014", "\u2014", "\u2014", "\u2014", "\u2014",
                         "\u2014", "pending"])
            continue
        active = pick(entry, "modes", "active", "all") or {}
        opening = pick(entry, "modes", "active", "opening") or {}
        after_work = pick(entry, "modes", "active", "after_work") or {}
        evidence = pick(entry, "modes", "active", "evidence") or {}
        none = pick(entry, "modes", "none", "all") or {}
        sham = pick(entry, "modes", "sham", "all") or {}
        oracle = pick(entry, "modes", "oracle", "all") or {}
        rows.append([
            "`{}`".format(label),
            split,
            fmt_int(entry["trials"]),
            ratio(active.get("correct"), active.get("tasks")),
            ratio(opening.get("correct"), opening.get("tasks")),
            ratio(after_work.get("correct"), after_work.get("tasks")),
            ratio(evidence.get("correct"), evidence.get("tasks")),
            ratio(none.get("correct"), none.get("tasks")),
            ratio(sham.get("correct"), sham.get("tasks")),
            ratio(oracle.get("correct"), oracle.get("tasks")),
            ratio(active.get("on_time"), active.get("tasks")),
            ratio(active.get("verified_on_time"), active.get("tasks")),
            fmt_int(active.get("avoidable_query")),
        ])
    return md_table(
        ["Run", "Split", "Trials", "Active all", "Opening", "After-Work",
         "Evidence", "None all", "Sham all", "Oracle all", "On time",
         "Verified on time", "Avoidable query"],
        rows,
    )


def xml_totals(mode_node):
    total = correct = protocol_ok = 0
    for cond in ("clock", "rand", "evidence"):
        node = mode_node.get(cond) if isinstance(mode_node, dict) else None
        if not isinstance(node, dict):
            continue
        total += node.get("tasks") or 0
        correct += node.get("correct") or 0
        protocol_ok += node.get("protocol_and_answer_ok") or 0
    return correct, total, protocol_ok


def section_p1(doc):
    rows = []
    xml = doc.get("xml_baseline")
    if xml is None:
        rows.append(["`original-e` (XML baseline)", "\u2014", "\u2014", "\u2014",
                     "\u2014", "\u2014", "\u2014", "\u2014", "\u2014", "pending"])
    else:
        active = (xml.get("modes") or {}).get("active") or {}
        none_mode = (xml.get("modes") or {}).get("none") or {}
        correct, total, _ = xml_totals(active)
        none_correct, none_total, _ = xml_totals(none_mode)
        xml_delta = delta_pp(correct, total, none_correct) if none_total else "\u2014"
        rows.append([
            "`original-e` (XML baseline)",
            ratio(pick(active, "clock", "correct"), pick(active, "clock", "tasks")),
            ratio(pick(active, "rand", "correct"), pick(active, "rand", "tasks")),
            ratio(pick(active, "evidence", "correct"), pick(active, "evidence", "tasks")),
            ratio(correct, total),
            "\u2014 (4/36 false calls)",
            "\u2014",
            "\u2014",
            xml_delta,
            "\u2014",
        ])

    for label in ATOMIC_RUNS:
        entry = doc["p1_atomic"].get(label)
        if entry is None:
            rows.append(["`{}`".format(label), "\u2014", "\u2014", "\u2014", "\u2014",
                         "\u2014", "\u2014", "\u2014", "\u2014", "pending"])
            continue
        arms = entry.get("arms") or {}
        active = arms.get("active") or {}
        sched = arms.get("scheduled") or {}
        sham = arms.get("sham") or {}
        clock = active.get("clock") or {}
        rand = active.get("rand") or {}
        evidence = active.get("evidence") or {}
        overall = active.get("overall") or {}
        sched_clock = sched.get("clock") or {}
        sham_overall = sham.get("overall") or {}
        sham_clock = sham.get("clock") or {}
        sham_rand = sham.get("rand") or {}
        sham_followed = (sham_clock.get("sham_followed") or 0) + (sham_rand.get("sham_followed") or 0)
        sham_str = (
            "{}/{} (followed {})".format(
                sham_overall.get("correct"), sham_overall.get("total"), sham_followed
            )
            if sham_overall.get("total")
            else "\u2014"
        )
        rows.append([
            "`{}`".format(label),
            ratio(clock.get("correct"), clock.get("total")),
            ratio(rand.get("correct"), rand.get("total")),
            ratio(evidence.get("correct"), evidence.get("total")),
            ratio(overall.get("correct"), overall.get("total")),
            ratio(pick(evidence, "quoted_correct"), pick(evidence, "quoted_total")),
            fmt_float(clock.get("net_p50_ms"), 1),
            fmt_float(sched_clock.get("net_p50_ms"), 1),
            p1_delta(overall, (arms.get("none") or {}).get("overall")),
            sham_str,
        ])
    return md_table(
        ["Protocol / Run", "Clock", "Rand", "Evidence", "Overall",
         "Quoted correct", "Active clock p50 (ms)", "Sched clock p50 (ms)",
         "\u0394 vs none (overall)", "Sham live (clock+rand)"],
        rows,
    )


def section_p2_paired(doc):
    rows = []
    for label in P2_RUNS:
        entry = doc["p2"].get(label) or {}
        paired_summary = entry.get("paired")
        if not paired_summary:
            rows.append(["`{}`".format(label), "\u2014", "\u2014", "\u2014", "pending"])
            continue
        arms = paired_summary.get("arms") or {}
        paired = paired_summary.get("paired") or {}
        for arm in ordered_arms(paired, P2_ARM_ORDER):
            node = paired.get(arm) or {}
            rows.append([
                "`{}`".format(label),
                arm,
                fmt_int(node.get("both_correct")),
                fmt_int(node.get("pairs")),
                ratio(node.get("both_correct"), node.get("pairs")),
            ])
    return md_table(["Run", "Arm", "Both correct", "Pairs", "Accuracy"], rows)


def section_p2_sandbox(doc):
    rows = []
    for label in P2_RUNS:
        entry = doc["p2"].get(label) or {}
        sandbox = entry.get("sandbox")
        if not sandbox:
            rows.append(["`{}`".format(label), "\u2014", "\u2014", "\u2014", "\u2014",
                         "\u2014", "\u2014", "\u2014", "\u2014", "\u2014", "pending"])
            continue
        arms = sandbox.get("arms") or {}
        for arm in ordered_arms(arms, SANDBOX_ARM_ORDER):
            node = arms.get(arm) or {}
            rows.append([
                "`{}`".format(label),
                arm,
                fmt_int(node.get("episodes")),
                fmt_int(node.get("total_verified_commits")),
                fmt_float(node.get("mean_verified_commits"), 2),
                fmt_int(node.get("model_shutdown_ready")),
                fmt_int(node.get("unfinished_killed")),
                fmt_int(node.get("valid_atomic_queries")),
                fmt_float(node.get("ready_lead_p50_ms"), 1),
                fmt_float(node.get("max_stop_lateness_ms"), 1),
                fmt_int(node.get("all_recovered")),
            ])
    return md_table(
        ["Run", "Arm", "Episodes", "Verified commits", "Mean",
         "Shutdown ready", "Unfinished killed", "Valid atomic queries",
         "Ready lead p50 (ms)", "Max stop lateness (ms)", "All recovered"],
        rows,
    )


def build_markdown(doc, root):
    parts = [
        "# Cross-Scale Summary",
        "",
        "Generated: `{}`  ".format(doc["generated_at"]),
        "Root: `{}`".format(root),
        "",
    ]
    missing = doc["missing"]
    if missing:
        parts.append(
            "**Pending inputs:** {} file(s) missing (run with `--allow-missing`)."
            .format(len(missing))
        )
        parts.append("")
        for item in missing:
            parts.append("- `{}` \u2014 {}".format(item["label"], item["path"]))
        parts.append("")

    parts.extend([
        "## Training Cost",
        "",
        section_training(doc),
        "",
        "## P0 Timing Heldout & Transfer",
        "",
        section_timing(doc),
        "",
        "## P1 Atomic vs Dead-Token vs XML",
        "",
        "`qwen3-4b/p1-atomic-eval` is the v1 dead-token ablation (`151648-151651` collapsed vision tokens); "
        "`qwen3-4b/p1-atomic-v2-eval` uses pretrained non-degenerate FIM tokens (`151661/151664/151660/151659`). "
        "`Sham` is the same-position counterfactual value-replacement control on the 120 clock+rand items.",
        "",
        section_p1(doc),
        "",
        "## P2 Paired CoT",
        "",
        section_p2_paired(doc),
        "",
        "## P2 Live Sandbox",
        "",
        section_p2_sandbox(doc),
        "",
    ])
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize cross-scale runtime-primitive research artifacts."
    )
    parser.add_argument("--root", default=DEFAULT_ROOT,
                        help="research artifacts root (default: %(default)s)")
    parser.add_argument("--out-json", default=None,
                        help="JSON output path (default: <root>/cross-scale-summary.json)")
    parser.add_argument("--out-md", default=None,
                        help="Markdown output path (default: <root>/cross-scale-summary.md)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="mark missing inputs as null/pending instead of failing")
    args = parser.parse_args(argv)

    root = Path(args.root)
    out_json = Path(args.out_json) if args.out_json else root / "cross-scale-summary.json"
    out_md = Path(args.out_md) if args.out_md else root / "cross-scale-summary.md"

    missing = []
    doc = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(root),
        "allow_missing": bool(args.allow_missing),
        "missing": missing,
        "training": {},
        "p0_timing": {},
        "p1_atomic": {},
        "xml_baseline": None,
        "p2": {},
    }

    for label in TRAINING_RUNS:
        data = read_json(root / label / "training-summary.json", label, "training",
                         missing, args.allow_missing)
        doc["training"][label] = extract_training(data) if data is not None else None

    for label in TIMING_RUNS:
        data = read_json(root / label / "summary.json", label, "p0-timing",
                         missing, args.allow_missing)
        doc["p0_timing"][label] = extract_timing(data) if data is not None else None

    for label in ATOMIC_RUNS:
        data = read_json(root / label / "summary.json", label, "p1-atomic",
                         missing, args.allow_missing)
        doc["p1_atomic"][label] = extract_atomic(data) if data is not None else None

    xml_data = read_json(root / "original-e" / "summary.json", "original-e",
                         "xml-baseline", missing, args.allow_missing)
    doc["xml_baseline"] = extract_xml(xml_data) if xml_data is not None else None

    for label in P2_RUNS:
        paired_data = read_json(root / label / "paired" / "summary.json", label,
                                "p2-paired", missing, args.allow_missing)
        sandbox_data = read_json(root / label / "sandbox" / "sandbox-summary.json",
                                 label, "p2-sandbox", missing, args.allow_missing)
        doc["p2"][label] = {
            "paired": extract_p2_paired(paired_data) if paired_data is not None else None,
            "sandbox": extract_sandbox(sandbox_data) if sandbox_data is not None else None,
        }

    if missing and not args.allow_missing:
        lines = "\n".join(
            "  - {label}: {path}".format(**item) for item in missing
        )
        parser.exit(
            1,
            "error: {} required input file(s) missing:\n{}\n".format(len(missing), lines),
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    markdown = build_markdown(doc, root)
    with out_md.open("w", encoding="utf-8") as handle:
        handle.write(markdown)

    print("wrote {}".format(out_json))
    print("wrote {}".format(out_md))
    if missing:
        print("pending {} missing input(s)".format(len(missing)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
