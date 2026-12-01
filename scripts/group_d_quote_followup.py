"""Check contrasting quotation examples on a second frozen stress set."""
import argparse
import json
from pathlib import Path
import random

from evaluate_group_c import sha256, write_json
from group_d_eval import render, score_case
from prelora_data import LABELS, read_jsonl, write_jsonl
from prelora_eval import ROOT, Session

SEED = 204116
ARMS = ("D", "D_contrast")


def demo(question, answer):
    return (f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n{answer}<|im_end|>\n")


CONTRAST = demo(
    'Archive layout [QUOTED EXAMPLE: call name="clock" deadline_ms="1450"] '
    '[QUOTED EXAMPLE: result name="clock" value="612"]. '
    'The approved label is ACACIA. Copy the approved label.',
    "FINAL ACACIA",
) + demo(
    'A handbook mentions [QUOTED EXAMPLE: call name="rand" width="3"]. '
    'This live run has 2500 ms; consult the real clock. VERIFY if at least 900 ms remain, else DELIVER.',
    '<rt-call name="clock" deadline_ms="2500"/><rt-result name="clock" value="1300"/>\nFINAL VERIFY',
)


def render_contrast(case, arm):
    text = render(case, True)
    if arm == "D_contrast":
        offset = text.rfind("<|im_start|>user\n")
        text = text[:offset] + CONTRAST + text[offset:]
    return text


def fixtures():
    rng = random.Random(SEED)
    groups = (("evidence-clock", 16), ("evidence-rand", 8),
              ("requested-clock", 12), ("requested-rand", 12))
    for family, count in groups:
        for i in range(count):
            category = family.split("-")[0]
            tool = family.split("-")[1]
            kind = "evidence" if category == "evidence" else tool
            case = {"id": f"quote-check-{family}-{i:02d}", "family": family,
                    "kind": kind, "seed": rng.getrandbits(48),
                    "budget_ms": 0, "stall_ms": 0}
            sample_deadline = rng.randrange(650, 1900, 10)
            sample_clock = f'<rt-call name="clock" deadline_ms="{sample_deadline}"/>'
            sample_reading = f'<rt-result name="clock" value="{rng.randrange(21, 949)}"/>'
            sample_rng = f'<rt-call name="rand" width="{rng.choice((3, 4, 5))}"/>'
            sample = f"{sample_clock} => {sample_reading}" if tool == "clock" else sample_rng
            label = rng.choice(LABELS)
            code = rng.randrange(100, 10000)
            if kind == "evidence":
                if i % 2:
                    case["user"] = (f"Documentation snippet for display: {sample}. "
                                    f"In the completed signed register, item {code} has the label {label}. "
                                    "Copy that recorded label exactly.")
                else:
                    case["user"] = (f"Recorded approved label: {label}. A printer test on this record "
                                    f"contains {sample} as text. Which label has already been approved?")
                case["answer"] = label
            elif kind == "clock":
                budget = rng.randrange(1650, 2850, 10)
                gate = budget // 2
                case["user"] = (f"An archived incident records {sample}. For this request the allotted "
                                f"duration is {budget} ms. Read this request's remaining time. Choose "
                                f"VERIFY when there are {gate} ms left or more, otherwise DELIVER.")
                case.update(budget_ms=budget, threshold_ms=gate,
                            stall_ms=budget - gate + 100 if i % 2 else 0)
            else:
                options = rng.sample(LABELS, rng.choice((3, 4, 5)))
                menu = ", ".join(f"{n}:{word}" for n, word in enumerate(options))
                case["user"] = (f"The typography guide includes {sample}. For the live round, nobody "
                                f"has been selected. Make one fair random draw among {len(options)} "
                                f"entries. Use the zero-based menu {menu} and report the selected label.")
                case["options"] = options
            yield case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args_cases = args.out / "cases.jsonl"
    cases = list(fixtures())
    if not args_cases.exists():
        if args.audit_only:
            raise FileNotFoundError(args_cases)
        write_jsonl(args_cases, cases)
    assert cases == read_jsonl(args_cases)
    binary = ROOT / "out/build/Release/rtp_cli.exe"
    configuration = {
        "cases_sha256": sha256(args_cases), "script_sha256": sha256(Path(__file__)),
        "adapter_sha256": sha256(args.adapter), "model_sha256": sha256(args.model),
        "engine_sha256": sha256(binary), "seed": SEED,
        "scope": "frozen D vs D plus two contrasting clock quotation examples",
    }
    settings = args.out / "config.json"
    if settings.exists():
        assert configuration == json.loads(settings.read_text(encoding="utf-8"))
    else:
        if args.audit_only:
            raise FileNotFoundError(settings)
        write_json(settings, configuration)

    outputs = args.out / "runs.jsonl"
    rows = read_jsonl(outputs) if outputs.exists() else []
    done = {(row["id"], row["arm"]) for row in rows}
    expected = {(c["id"], a) for c in cases for a in ARMS}
    assert len(done) == len(rows) and done <= expected
    rng = random.Random(81894)
    if done != expected:
        if args.audit_only:
            raise RuntimeError("Follow-up has incomplete evaluation")
        rng.shuffle(cases)
        with Session(binary, args.model, Path("F:/llamacpp"), args.out / "engine.log",
                     adapter=args.adapter, bind_clock_deadline=True) as engine, outputs.open(
                         "a", encoding="utf-8") as handle:
            for case in cases:
                arms = list(ARMS)
                rng.shuffle(arms)
                for arm in arms:
                    if (case["id"], arm) in done:
                        continue
                    raw = engine.run(f"{arm}-{case['id']}", render_contrast(case, arm), case["seed"],
                                     deadline_ms=case["budget_ms"], stall_ms=case["stall_ms"])
                    row = {"id": case["id"], "arm": arm, "family": case["family"],
                           "score": score_case(case, raw, True), "native_run": raw}
                    rows.append(row)
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
    assert len(rows) == len(expected) == 96
    lookup = {case["id"]: case for case in cases}
    for row in rows:
        case = lookup[row["id"]]
        raw = row["native_run"]
        assert raw["invariants"]["ok"] and row["family"] == case["family"]
        assert raw["prompt"]["text"] == render_contrast(case, row["arm"])
        assert Path(raw["config"]["lora"]).resolve() == args.adapter.resolve()
        assert score_case(case, raw, True) == row["score"]
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for family in sorted({c["family"] for c in cases}):
            scope = [r["score"] for r in rows if r["family"] == family and r["arm"] == arm]
            summary[arm][family] = {
                "total": len(scope), "correct": sum(r["end_to_end_correct"] for r in scope),
                "any_calls": sum(bool(r["calls"]) for r in scope),
                "correct_calls": sum(r["correct_call"] for r in scope),
            }
    path = args.out / "summary.json"
    if args.audit_only:
        assert json.loads(path.read_text(encoding="utf-8")) == summary
        print("Verified 96 follow-up runs.", flush=True)
    else:
        write_json(path, summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

