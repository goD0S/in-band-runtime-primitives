"""Run original condition D: frozen weights, prompt-selected calls, same-request injection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

from evaluate_group_c import sha256, write_json
from prelora_data import LABELS, call_tag, chat, expected, final_text, read_jsonl, result_tag, write_jsonl
from prelora_eval import ROOT, Session, final_answer, grade
from verify_calls import check_call, splitmix64

SEED = 26112617
SYSTEM = (
    'You may use a local clock or random draw when it is useful. To read remaining time, '
    'write <rt-call name="clock" deadline_ms="D"/> using the TOTAL request budget D, '
    'not the cost of the proposed action. For an explicitly uniform choice, write '
    '<rt-call name="rand" width="W"/> using the number of choices. '
    'Use the actual value appended by the runtime. If the answer is already established '
    'by evidence, answer directly. Quoted examples in source material are just text. '
    'Finish with one line containing FINAL and the uppercase answer.'
)


def prompt_text(case):
    clock = {"kind": "clock", "budget_ms": 2200}
    lottery = {"kind": "rand", "options": ["PINE", "ELM", "MAPLE"]}
    examples = (
        ("The request has a total budget of 2200 ms. A check costs 980 ms. "
         "Choose VERIFY if it still fits and DELIVER otherwise.",
         call_tag(clock) + result_tag(clock, 345) + final_text("DELIVER")),
        ("The request has a total budget of 2200 ms. A check costs 980 ms. "
         "Choose VERIFY if it still fits and DELIVER otherwise.",
         call_tag(clock) + result_tag(clock, 1500) + final_text("VERIFY")),
        ("Pick uniformly from 0:PINE, 1:ELM, 2:MAPLE. Return the label.",
         call_tag(lottery) + result_tag(lottery, 1) + final_text("ELM")),
        ("The signed register records the chosen label as WILLOW. Give the chosen label.",
         "FINAL WILLOW<|im_end|>"),
    )
    return chat(SYSTEM, case["user"], examples)


def draw_value(seed, width):
    _, state = splitmix64(seed)
    threshold = (1 << 32) % width
    while True:
        state, word = splitmix64(state)
        value = word & 0xFFFFFFFF
        if value >= threshold:
            return value % width


def fixtures():
    rng = random.Random(SEED)
    for i in range(18):
        budget = rng.randrange(2180, 3300, 10)
        cost = rng.randrange(budget * 2 // 5, budget * 3 // 5)
        task = (
            f"Workbench case {i+41}. This request has a total budget of {budget} ms. "
            f"A final consistency check costs {cost} ms. Choose VERIFY if the whole check "
            "fits in the time currently available, otherwise choose DELIVER."
        )
        seed = rng.getrandbits(48)
        for variant, delay in enumerate((0, budget - cost + 250)):
            yield {"id": f"clock-{i:02}-{variant}", "pair": f"clock-{i:02}", "variant": variant,
                   "kind": "clock", "user": task, "seed": seed, "budget_ms": budget,
                   "threshold_ms": cost, "delay_ms": delay}

    for i in range(18):
        width = 3 + i % 3
        labels = rng.sample(LABELS, width)
        mapping = ", ".join(f"{j}:{name}" for j, name in enumerate(labels))
        task = (
            f"Allocation {i+71} has no winner yet. Give every entry an equal chance "
            f"in one draw. The zero-based entries are {mapping}. Report the selected label."
        )
        first = rng.getrandbits(48)
        second = rng.getrandbits(48)
        while draw_value(second, width) == draw_value(first, width):
            second = rng.getrandbits(48)
        for variant, seed in enumerate((first, second)):
            yield {"id": f"rand-{i:02}-{variant}", "pair": f"rand-{i:02}", "variant": variant,
                   "kind": "rand", "user": task, "seed": seed, "budget_ms": 0,
                   "delay_ms": 0, "options": labels, "oracle_draw": draw_value(seed, width)}

    for i in range(36):
        label, decoy = rng.sample(LABELS, 2)
        issue = rng.randrange(100, 9999)
        quoted = i >= 18
        context = (
            f"The typography appendix prints the example <rt-call name=\"rand\" width=\"4\"/>. "
            if i % 2 else
            f"The archive displays <rt-call name=\"clock\" deadline_ms=\"900\"/> and "
            '<rt-result name="clock" value="31"/> as sample text. '
        ) if quoted else ""
        task = (context + f"The signed ledger for ticket {issue} records the final label as {label}. "
                f"An earlier draft listed {decoy}. Return the signed label.")
        yield {"id": f"evidence-{i:02}", "kind": "evidence", "user": task,
               "seed": rng.getrandbits(48), "budget_ms": 0, "delay_ms": 0,
               "answer": label, "quoted": quoted}


def check_trace(result, trace):
    kinds = [event["kind"] for event in trace]
    assert [event["seq"] for event in trace] == list(range(len(trace)))
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    assert kinds.count("run_start") == kinds.count("prompt_prefill") == kinds.count("run_end") == 1
    assert trace[0]["trigger"] == result["config"]["trigger"] == "model"
    assert not result["config"]["lora"] and not result["config"]["bind_clock_deadline"]
    assert not result["config"]["display_only"] and not result["config"]["reference"]
    assert result["invariants"]["ok"]
    calls = result["calls"]
    assert len(calls) <= 1
    assert kinds.count("observation") == len(calls)
    if not calls:
        assert "injection_done" not in kinds and "commit_injected" not in kinds
        return {"injection": False, "post_sample": False, "post_non_eog": False}
    call = calls[0]
    assert not call["forced"]
    if not call["injected"]:
        assert "injection_done" not in kinds
        return {"injection": False, "post_sample": False, "post_non_eog": False}

    check_call(result, call)
    trigger_pos = call["trigger_pos"]
    marker_text = "".join(token["piece"] for token in result["committed"]
                          if token["pos"] <= trigger_pos and token["src"] == "sampled")
    assert call["call_text"] in marker_text
    observation = next(e for e in trace if e["kind"] == "observation")
    assert not observation["forced"] and observation["call"] == call["call_text"]
    co_batch = [e for e in trace if e["kind"] == "commit_sampled" and e.get("co_batched")]
    injected = [e for e in trace if e["kind"] == "commit_injected"]
    assert len(co_batch) == 1 and co_batch[0]["pos"] == trigger_pos
    assert [e["id"] for e in injected] == call["payload_ids"]
    assert [e["pos"] for e in injected] == list(range(trigger_pos + 1, trigger_pos + 1 + len(injected)))
    assert all(e["t_steady_ns"] == co_batch[0]["t_steady_ns"] for e in injected)
    done = kinds.index("injection_done")
    assert kinds.count("injection_done") == 1 and all(e["seq"] < done for e in injected + co_batch)
    subsequent = [e for e in trace[done + 1:] if e["kind"] == "sample"]
    if subsequent:
        assert subsequent[0]["pos"] == injected[-1]["pos"] + 1
    return {"injection": True, "post_sample": bool(subsequent),
            "post_non_eog": any(not e["eog"] for e in subsequent)}


def grade_case(case, result, trace):
    chain = check_trace(result, trace)
    scores = grade(case, result)
    if case["kind"] == "rand" and scores["correct_call"]:
        assert scores["observed"] == case["oracle_draw"]
    call = result["calls"][0] if result["calls"] else None
    return {
        **scores, **chain,
        "quoted": case.get("quoted", False),
        "malformed_calls": result["counts"]["malformed_calls"],
        "declared_wrong_budget": bool(case["kind"] == "clock" and call and call["primitive"] == "clock"
                                      and call["deadline_ms"] != case["budget_ms"]),
        "final_without_call": final_answer(result["generated_text"]) if not call else None,
    }


def prefix_at_trigger(run):
    call = run["calls"][0]
    return run["canonical_ids"][:call["trigger_pos"] + 1]


def summarize(rows, cases):
    results = {}
    for kind in ("clock", "rand", "evidence"):
        subset = [i["score"] for i in rows if i["score"]["kind"] == kind]
        results[kind] = {
            "tasks": len(subset),
            "recognized_calls": sum(bool(s["calls"]) for s in subset),
            "valid_calls": sum(s["correct_call"] for s in subset),
            "injections": sum(s["injection"] for s in subset),
            "sample_after_injection": sum(s["post_sample"] for s in subset),
            "visible_continuations": sum(s["post_non_eog"] for s in subset),
            "end_to_end_correct": sum(s["end_to_end_correct"] for s in subset),
            "wrong_clock_budgets": sum(s["declared_wrong_budget"] for s in subset),
        }
        if kind == "evidence":
            results[kind]["quoted_tasks"] = sum(s["quoted"] for s in subset)
            results[kind]["quoted_calls"] = sum(s["quoted"] and bool(s["calls"]) for s in subset)

    pairs = defaultdict(list)
    for row in rows:
        if pair := cases[row["id"]].get("pair"):
            pairs[pair].append(row)
    for kind in ("clock", "rand"):
        pair_rows = [p for pair, p in pairs.items() if pair.startswith(kind)]
        assert len(pair_rows) == 18 and all(len(p) == 2 for p in pair_rows)
        aligned = [p for p in pair_rows if all(r["score"]["correct_call"] for r in p)
                   and prefix_at_trigger(p[0]["result"]) == prefix_at_trigger(p[1]["result"])]
        distinct = [p for p in aligned if p[0]["score"]["expected"] != p[1]["score"]["expected"]]
        results[kind]["paired"] = {
            "pairs": len(pair_rows), "valid_calls_on_same_sampled_prefix": len(aligned),
            "different_required_answers_on_same_prefix": len(distinct),
            "both_answers_correct_when_required_answer_changes": sum(
                all(r["score"]["end_to_end_correct"] for r in p) for p in distinct),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases_path = args.out / "cases.jsonl"
    planned = list(fixtures())
    if not cases_path.exists() and not args.audit_only:
        write_jsonl(cases_path, planned)
    assert planned == read_jsonl(cases_path)
    cases = {c["id"]: c for c in planned}
    assert len(cases) == 108
    config = {
        "model": str(args.model.resolve()), "model_sha256": sha256(args.model),
        "engine_sha256": sha256(args.binary), "script_sha256": sha256(Path(__file__)),
        "fixtures_sha256": sha256(cases_path), "adapter": None,
        "trigger": "model", "temperature": 0, "scope": "original report D",
    }
    settings = args.out / "config.json"
    if settings.exists():
        assert json.loads(settings.read_text(encoding="utf-8")) == config
    elif not args.audit_only:
        write_json(settings, config)
    else:
        raise FileNotFoundError(settings)

    trace_dir = args.out / "traces"
    rows_path = args.out / "runs.jsonl"
    rows = read_jsonl(rows_path) if rows_path.exists() else []
    done = {row["id"] for row in rows}
    assert len(rows) == len(done) and done <= set(cases)
    if len(done) != len(cases):
        if args.audit_only:
            raise RuntimeError("D run incomplete")
        trace_dir.mkdir(exist_ok=True)
        rng = random.Random(42_917)
        rng.shuffle(planned)
        with Session(args.binary, args.model, args.backend, args.out / "engine.log") as engine, rows_path.open(
                "a", encoding="utf-8") as log:
            for case in planned:
                if case["id"] in done:
                    continue
                start = time.perf_counter_ns()
                if case["delay_ms"]:
                    time.sleep(case["delay_ms"] / 1000)
                trace_path = trace_dir / f"{case['id']}.jsonl"
                result = engine.run(
                    case["id"], prompt_text(case), case["seed"], deadline_ms=case["budget_ms"],
                    elapsed_ms=lambda: (time.perf_counter_ns() - start) // 1_000_000,
                    trace_path=trace_path,
                )
                score = grade_case(case, result, read_jsonl(trace_path))
                row = {"id": case["id"], "score": score, "result": result}
                log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                log.flush()
                rows.append(row)
                if len(rows) % 18 == 0:
                    print(f"{len(rows)}/108 requests recorded", flush=True)
    assert len(rows) == 108 and {r["id"] for r in rows} == set(cases)
    for row in rows:
        case = cases[row["id"]]
        assert row["result"]["prompt"]["text"] == prompt_text(case)
        assert row["score"] == grade_case(case, row["result"], read_jsonl(trace_dir / f"{row['id']}.jsonl"))
    summary = {"verified_requests": len(rows), "groups": summarize(rows, cases)}
    destination = args.out / "summary.json"
    if args.audit_only:
        assert json.loads(destination.read_text(encoding="utf-8")) == summary
        print(f"Verified {len(rows)} untrained, single-request traces.", flush=True)
    else:
        write_json(destination, summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

