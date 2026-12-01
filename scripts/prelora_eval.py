"""Run the two untrained prompting baselines against the frozen mixed cases."""
import argparse
import collections
import json
import os
import queue
import random
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from prelora_data import KINDS, call_tag, expected, prompt, read_jsonl
from verify_calls import check_call

FINAL = re.compile(r"(?m)^\s*FINAL[ \t]+([A-Z]+)[ \t]*[.!]?[ \t]*$")
ROOT = Path(__file__).resolve().parents[1]


def final_answer(text):
    matches = list(FINAL.finditer(text))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None
    return matches[0][1]


class Session:
    """Keep model weights resident; each run still receives its own context."""

    def __init__(self, binary, model, backend, log, max_steps=72, post_steps=28, adapter=None,
                 bind_clock_deadline=False, inject_value=None):
        environment = dict(os.environ)
        environment["PATH"] = str(backend) + os.pathsep + environment.get("PATH", "")
        self.log = log.open("w", encoding="utf-8")
        command = [str(binary.resolve()), "session", "--model", str(model.resolve()), "--backend-dir",
                   backend.resolve().as_posix(), "--n-ctx", "1024", "--max-steps", str(max_steps),
                   "--post-steps", str(post_steps), "--temperature", "0"]
        if adapter is not None:
            command.extend(("--lora", str(adapter.resolve())))
        if bind_clock_deadline:
            command.append("--bind-clock-deadline")
        if inject_value is not None:
            command.extend(("--inject-value", str(inject_value)))
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=environment,
        )
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self.read_responses, daemon=True)
        self.reader.start()
        self.directory = tempfile.TemporaryDirectory(prefix="request-", dir=log.parent)
        self.prompt_path = Path(self.directory.name, "prompt.txt")

    def read_responses(self):
        for line in self.process.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def receive(self, timeout):
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty as error:
            raise RuntimeError(f"Local engine response timed out (pid {self.process.pid})") from error
        if line is None:
            raise RuntimeError(f"Local engine closed stdout (exit {self.process.poll()})")
        return json.loads(line)

    def __enter__(self):
        try:
            if self.receive(90) != {"ready": True}:
                raise RuntimeError("Local engine did not report readiness")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)
        finally:
            self.reader.join(timeout=2)
            self.process.stdout.close()
            self.log.close()
            self.directory.cleanup()

    def run(self, identifier, text, seed, mode="model", deadline_ms=0, stall_ms=0,
            elapsed_ms=lambda: 0, observation=None, trace_path=None):
        self.prompt_path.write_text(text, encoding="utf-8", newline="\n")
        fields = (identifier, self.prompt_path.as_posix(), mode, seed,
                  deadline_ms, stall_ms, elapsed_ms(),
                  trace_path.resolve().as_posix() if trace_path is not None else "-")
        if observation is not None:
            if mode not in {"replay", "scheduled"} or any(c in observation for c in "\r\n\t"):
                raise ValueError("Expected a single observation or scheduled primitive")
            fields += (observation,)
        self.process.stdin.write("\t".join(map(str, fields)) + "\n")
        self.process.stdin.flush()
        response = self.receive(20)
        if response["id"] != identifier or "error" in response:
            raise RuntimeError(f"Unexpected runtime reply: {response}")
        result = response["result"]
        if not result["invariants"]["ok"]:
            raise RuntimeError(f"{identifier}: {result['invariants']}")
        return result


def canonical(text):
    return re.sub(r"[ \t]", "", text)


def grade(case, result):
    calls = result["calls"]
    kind = case["kind"]
    call_correct = bool(
        len(calls) == 1 and kind != "evidence" and calls[0]["injected"]
        and canonical(calls[0]["call_text"]) == canonical(call_tag(case))
    )
    if calls and calls[0]["injected"]:
        check_call(result, calls[0])
    if kind == "evidence":
        answer = final_answer(result["generated_text"])
        gold = expected(case)
        success = not calls and answer == gold
    elif call_correct:
        answer = final_answer(result["post_text"])
        gold = expected(case, calls[0]["value"])
        success = answer == gold
    else:
        answer, gold, success = None, None, False
    return {
        "kind": kind, "calls": len(calls), "correct_call": call_correct,
        "answer": answer, "expected": gold, "end_to_end_correct": success,
        "observed": calls[0]["value"] if call_correct else None,
    }


def summarize(rows):
    by_group = collections.defaultdict(list)
    per_case = collections.defaultdict(dict)
    for row in rows:
        by_group[row["arm"], row["score"]["kind"]].append(row["score"])
        per_case[row["id"]][row["arm"]] = row["score"]["end_to_end_correct"]
    return {
        "groups": {
            arm: {
                kind: {
                    "total": len(group),
                    "correct": sum(item["end_to_end_correct"] for item in group),
                    "correct_calls": sum(item["correct_call"] for item in group),
                    "any_calls": sum(bool(item["calls"]) for item in group),
                }
                for kind in KINDS if (group := by_group[arm, kind])
            }
            for arm in ("original", "fewshot")
        },
        "paired": {
            "fewshot_only_correct": sum(
                g.get("fewshot") is True and g.get("original") is False for g in per_case.values()),
            "original_only_correct": sum(
                g.get("original") is True and g.get("fewshot") is False for g in per_case.values()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "out/build/Release/rtp_cli.exe")
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--limit-per-kind", type=int)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    cases = read_jsonl(args.cases)
    if args.limit_per_kind is not None:
        cases = [row for kind in KINDS
                 for row in [item for item in cases if item["kind"] == kind][:args.limit_per_kind]]
    args.out.mkdir(parents=True, exist_ok=True)
    saved = args.out / "mixed-runs.jsonl"
    rows = read_jsonl(saved) if saved.exists() else []
    completed = {(r["id"], r["arm"]) for r in rows}
    assert len(completed) == len(rows)
    expected_rows = {(c["id"], arm) for c in cases for arm in ("original", "fewshot")}
    if completed - expected_rows:
        raise ValueError("Existing results do not match requested cases")
    rng = random.Random(880031)
    rng.shuffle(cases)
    if completed != expected_rows:
        with saved.open("a", encoding="utf-8") as handle, Session(
            args.binary, args.model, args.backend, args.out / "engine-stderr.log") as engine:
            for case in cases:
                arms = ["original", "fewshot"]
                rng.shuffle(arms)
                for arm in arms:
                    if (case["id"], arm) in completed:
                        continue
                    result = engine.run(
                        f"{case['id']}-{arm}", prompt(case, arm), case["seed"],
                        deadline_ms=case["budget_ms"], stall_ms=case["stall_ms"])
                    row = {"id": case["id"], "arm": arm, "score": grade(case, result),
                           "native_run": result}
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
                    rows.append(row)
                if len(rows) % 30 == 0:
                    print(f"{len(rows)}/{len(expected_rows)} evaluations saved", flush=True)
    assert len(rows) == len(expected_rows)
    if args.rescore:
        lookup = {case["id"]: case for case in cases}
        for row in rows:
            row["score"] = grade(lookup[row["id"]], row["native_run"])
        temporary = saved.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary, saved)
    summary = {"model": str(args.model.resolve()), "cases": len(cases), **summarize(rows)}
    with (args.out / "mixed-summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

