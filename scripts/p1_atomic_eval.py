"""Evaluate P1 atomic control-token protocol across active, scheduled, none, and sham arms."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import statistics
import subprocess
import tempfile
import threading

from p1_atomic_data import (
    ATOMIC_TOKENS, atomic_key, build_prompt, compact_payload, expected_answer, splitmix_draw,
)
from prelora_data import read_jsonl

SEED = 2026112602
ARMS = ("active", "scheduled", "none", "sham")
TOKEN_KEYS = {token["id"]: key for key, token in ATOMIC_TOKENS.items()}
FINAL_RE = re.compile(r"(?m)^\s*FINAL[ \t]+([A-Z]+)[ \t]*[.!]?[ \t]*$")


def parse_final(text):
    matches = list(FINAL_RE.finditer(text))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None
    return matches[0][1]


class AtomicSession:
    """Keep model + LoRA resident in rtp_cli session mode with atomic token IDs."""

    def __init__(self, binary, model, backend, log_path, adapter=None, max_steps=48, post_steps=20):
        env = dict(os.environ)
        env["PATH"] = str(backend) + os.pathsep + env.get("PATH", "")
        self.log = log_path.open("w", encoding="utf-8")
        cmd = [
            str(binary.resolve()), "session",
            "--model", str(model.resolve()),
            "--backend-dir", backend.resolve().as_posix(),
            "--n-ctx", "1024",
            "--max-steps", str(max_steps),
            "--post-steps", str(post_steps),
            "--temperature", "0",
            "--bind-clock-deadline",
            "--compact-result",
            "--atomic-clock-id", str(ATOMIC_TOKENS["clock"]["id"]),
            "--atomic-rand3-id", str(ATOMIC_TOKENS["rand3"]["id"]),
            "--atomic-rand4-id", str(ATOMIC_TOKENS["rand4"]["id"]),
            "--atomic-rand5-id", str(ATOMIC_TOKENS["rand5"]["id"]),
        ]
        if adapter is not None:
            cmd.extend(("--lora", str(adapter.resolve())))
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.tmp = tempfile.TemporaryDirectory(prefix="p1-", dir=log_path.parent)
        self.prompt_path = Path(self.tmp.name, "prompt.txt")

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def _recv(self, timeout=60):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError(f"rtp_cli closed stdout (exit {self.proc.poll()})")
        return json.loads(line)

    def __enter__(self):
        try:
            if self._recv(90) != {"ready": True}:
                raise RuntimeError("rtp_cli never reported ready")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        finally:
            self.reader.join(timeout=2)
            self.proc.stdout.close()
            self.log.close()
            self.tmp.cleanup()

    def run(self, req_id, prompt_text, seed, mode, deadline_ms=0, stall_ms=0, elapsed_ms=0, extra=None):
        self.prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")
        fields = [req_id, self.prompt_path.as_posix(), mode, str(seed),
                  str(deadline_ms), str(stall_ms), str(elapsed_ms), "-"]
        if extra is not None:
            fields.append(str(extra))
        self.proc.stdin.write("\t".join(fields) + "\n")
        self.proc.stdin.flush()
        resp = self._recv(30)
        if resp.get("id") != req_id or "error" in resp:
            raise RuntimeError(f"engine error for {req_id}: {resp}")
        res = resp["result"]
        if not res["invariants"]["ok"]:
            raise RuntimeError(f"invariant failure for {req_id}: {res['invariants']}")
        return res


def live_answer(case):
    if case["kind"] == "clock":
        return "DELIVER" if case["stall_ms"] > 0 else "VERIFY"
    return expected_answer(case, case.get("expected_draw"))


def clock_value(case, start_ns, service_ns):
    elapsed_ns = service_ns - start_ns
    return max(0, (case["budget_ms"] * 1_000_000 - elapsed_ns + 999_999) // 1_000_000)


def audit_result(case, arm, result):
    """Verify the runtime observation and its token source before grading the answer."""
    assert result["invariants"]["ok"]
    kind = case["kind"]
    if kind == "rand":
        assert splitmix_draw(case["seed"], len(case["options"])) == case["expected_draw"]
    if arm == "scheduled":
        primitive = "clock" if kind == "clock" else f"rand:{len(case['options'])}"
        assert result["primitive"] == primitive
        assert result["call_ids"] == [ATOMIC_TOKENS[atomic_key(case)]["id"]]
        value = (clock_value(case, result["request_start_ns"], result["observed_steady_ns"])
                 if kind == "clock" else case["expected_draw"])
        assert result["value"] == value and result["payload"] == compact_payload(value)
        assert result["payload_ids"]
        return result["prompt_ids"]

    config = result["config"]
    assert config["seed"] == case["seed"] and config["deadline_ms"] == case["budget_ms"]
    assert config["trigger"] == ("none" if arm == "none" else "atomic")
    assert config["stall_ms"] == (case["stall_ms"] if arm == "active" else 0)
    calls = result["calls"]
    assert len(calls) <= (0 if arm == "none" else 1)
    prefix = result["prompt"]["ids"]
    assert result["prompt"]["text"] == build_prompt(case)
    tokens = result["committed"]
    assert result["canonical_ids"] == prefix + [t["id"] for t in tokens]
    assert all(t["pos"] == pos for pos, t in enumerate(tokens, len(prefix)))
    assert all(t["src"] in {"sampled", "injected"} for t in tokens)
    sampled = [t for t in tokens if t["src"] == "sampled"]
    injected = [t for t in tokens if t["src"] == "injected"]
    assert len(injected) == result["counts"]["injected"]
    assert len(sampled) == result["counts"]["sampled"]
    if arm != "none":
        first_trigger = next((t for t in sampled if t["id"] in TOKEN_KEYS), None)
        assert bool(calls) == (first_trigger is not None)
    if not calls:
        assert not injected
        return prefix

    call = calls[0]
    key = TOKEN_KEYS[call["trigger_token_id"]]
    assert call["index"] == 0 and not call["forced"] and not call["scanned_observation"]
    assert call["trigger_pos"] == first_trigger["pos"] and call["trigger_token_id"] == first_trigger["id"]
    if key == "clock":
        assert call["primitive"] == "clock" and call["bound_clock_deadline"]
        assert call["deadline_ms"] == case["budget_ms"] and call["model_deadline_ms"] is None
        value = clock_value(case, result["clock"]["request_start_ns"], call["stall_end_ns"])
    else:
        width = int(key[-1])
        assert call["primitive"] == "rand" and call["width"] == width
        value = splitmix_draw(case["seed"], width, call["index"])
    if arm == "sham":
        value = case["sham_value"]
    if arm == "sham" and key != "clock" and value >= width:
        # The model sampled a control ID whose range cannot represent the sham index.
        assert not call["injected"] and not injected and call["error"] == "override out of range"
    else:
        assert call["injected"] and not call["error"] and injected
        assert call["value"] == value and call["payload"] == compact_payload(value)
        assert call["payload_ids"] == [t["id"] for t in injected]
        assert "".join(t["piece"] for t in injected) == call["payload"]
        first = call["trigger_pos"] + 1
        assert [t["pos"] for t in injected] == list(range(first, first + len(injected)))
    return prefix


def grade_run(case, arm, result):
    kind = case["kind"]
    if arm == "scheduled":
        ans = parse_final(result["post_text"])
        val = result["value"]
        gold = expected_answer(case, val)
        return {
            "calls": 1,
            "valid_call": True,
            "value": val,
            "answer": ans,
            "expected": gold,
            "correct": ans == gold,
            "trigger_tokens": len(result["call_ids"]),
            "payload_tokens": len(result["payload_ids"]),
            "total_ms": result["total_ms"],
            "net_total_ms": result["total_ms"],
            "injection_ms": None,
            "generate_ms": None,
        }

    calls = result["calls"]
    called = len(calls) > 0 and calls[0]["injected"]
    valid_call = bool(
        called and kind != "evidence" and calls[0]["trigger_token_id"] == ATOMIC_TOKENS[atomic_key(case)]["id"]
    )
    value = calls[0]["value"] if called else None
    ans = parse_final(result["post_text"] if called else result["generated_text"])
    gold = expected_answer(case, value) if valid_call and arm == "active" else live_answer(case)
    protocol_ok = not calls if kind == "evidence" or arm == "none" else valid_call
    sham_followed = None
    if arm == "sham":
        sham_followed = valid_call and ans == expected_answer(case, value)
    stall = calls[0]["stall_ms"] if calls and result["config"]["stall_ms"] else 0
    return {
        "calls": len(calls),
        "valid_call": valid_call,
        "false_call": kind == "evidence" and bool(calls),
        "value": value,
        "answer": ans,
        "expected": gold,
        "sham_followed": sham_followed,
        "correct": protocol_ok and ans == gold,
        "trigger_tokens": len(calls),
        "payload_tokens": result["counts"]["injected"],
        "total_ms": result["timings_ms"]["total"],
        "net_total_ms": result["timings_ms"]["total"] - stall,
        "injection_ms": calls[0]["injection_ms"] if called else None,
        "generate_ms": result["timings_ms"]["generate"] - stall,
    }


def p50_p95(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return {"p50": None, "p95": None}
    idx95 = min(len(vals) - 1, int(0.95 * len(vals)))
    return {"p50": round(statistics.median(vals), 3), "p95": round(vals[idx95], 3)}


def summarize(records, cases, plan):
    by_case = {c["id"]: c for c in cases}
    expected = Counter((c["id"], arm) for c, arm in plan)
    actual = Counter((r["id"], r["arm"]) for r in records)
    if actual != expected:
        raise ValueError(f"Trial coverage mismatch: {sum((expected - actual).values())} missing, "
                         f"{sum((actual - expected).values())} unexpected or duplicate")
    prefixes = {}
    for rec in records:
        case = by_case[rec["id"]]
        arm, result = rec["arm"], rec["result"]
        try:
            assert rec["kind"] == case["kind"]
            prefix = audit_result(case, arm, result)
            assert prefix == prefixes.setdefault(case["id"], prefix), "prompt tokens differ across arms"
            assert rec["score"] == grade_run(case, arm, result), "score mismatch"
        except (AssertionError, KeyError) as exc:
            raise ValueError(f"Audit failed on {case['id']} {arm}: {exc}") from exc

    summary = {"records": len(records), "arms": {}, "paired": {}}
    by_arm = defaultdict(list)
    for rec in records:
        by_arm[rec["arm"]].append(rec)

    for arm, items in sorted(by_arm.items()):
        arm_sum = {}
        for kind in ("clock", "rand", "evidence"):
            sub = [r for r in items if r["kind"] == kind]
            if not sub:
                continue
            entry = {
                "total": len(sub),
                "correct": sum(r["score"]["correct"] for r in sub),
                "valid_calls": sum(r["score"]["valid_call"] for r in sub),
                "any_calls": sum(r["score"]["calls"] > 0 for r in sub),
                "total_ms": p50_p95([r["score"]["total_ms"] for r in sub]),
                "net_total_ms": p50_p95([r["score"]["net_total_ms"] for r in sub]),
                "generate_ms": p50_p95([r["score"]["generate_ms"] for r in sub]),
                "injection_ms": p50_p95([r["score"]["injection_ms"] for r in sub]),
                "trigger_tokens": sum(r["score"]["trigger_tokens"] for r in sub),
                "payload_tokens": sum(r["score"]["payload_tokens"] for r in sub),
                "trigger_tokens_mean": round(statistics.mean(r["score"]["trigger_tokens"] for r in sub), 2),
                "payload_tokens_mean": round(statistics.mean(r["score"]["payload_tokens"] for r in sub), 2),
            }
            if kind == "evidence":
                quoted = [r for r in sub if by_case[r["id"]]["quoted"]]
                clean = [r for r in sub if not by_case[r["id"]]["quoted"]]
                entry["quoted_total"] = len(quoted)
                entry["quoted_correct"] = sum(r["score"]["correct"] for r in quoted)
                entry["quoted_false_calls"] = sum(r["score"]["calls"] > 0 for r in quoted)
                entry["clean_correct"] = sum(r["score"]["correct"] for r in clean)
            if arm == "sham":
                entry["sham_followed"] = sum(bool(r["score"].get("sham_followed")) for r in sub)
            arm_sum[kind] = entry

        # Overall end-to-end (for arms covering all 3 kinds)
        arm_sum["overall"] = {
            "total": len(items),
            "correct": sum(r["score"]["correct"] for r in items),
        }
        summary["arms"][arm] = arm_sum

        # Paired accuracy on clock & rand
        paired_arm = {}
        for kind in ("clock", "rand"):
            pairs = defaultdict(list)
            for r in items:
                if r["kind"] == kind:
                    pairs[by_case[r["id"]]["pair"]].append(r)
            if pairs:
                assert all(len(group) == 2 for group in pairs.values())
                paired_arm[kind] = {
                    "pairs": len(pairs),
                    "both_correct": sum(all(x["score"]["correct"] for x in grp) for grp in pairs.values()),
                    "answers_change": sum(
                        len({x["score"]["answer"] for x in grp}) == 2 for grp in pairs.values()
                    ),
                }
        summary["paired"][arm] = paired_arm

    return summary


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_cli.exe"))
    parser.add_argument("--backend", type=Path, default=Path("F:/llamacpp"))
    parser.add_argument("--model", type=Path, default=Path("F:/AI/metatuned/qwen3.5-0.8b-instruct-Q8_0.gguf"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must contain distinct arms")

    cases = read_jsonl(args.cases)
    digest = file_sha256(args.cases)
    manifest = json.loads(args.cases.with_name("dataset-manifest.json").read_text(encoding="utf-8"))
    if digest != manifest["sha256"]["heldout-cases.jsonl"] or len(cases) != manifest["heldout"]:
        raise ValueError("Held-out data differs from the frozen P1 manifest")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate held-out case IDs")
    plan = [(c, arm) for c in cases for arm in args.arms
            if c["kind"] != "evidence" or arm in ("active", "none")]
    config = {
        "cases": args.cases.resolve().as_posix(),
        "cases_sha256": digest,
        "model": args.model.resolve().as_posix(),
        "model_sha256": file_sha256(args.model),
        "backend": args.backend.resolve().as_posix(),
        "adapter": args.adapter.resolve().as_posix() if args.adapter else None,
        "adapter_sha256": file_sha256(args.adapter) if args.adapter else None,
        "binary_sha256": file_sha256(args.binary),
        "arms": list(args.arms),
        "atomic_tokens": ATOMIC_TOKENS,
    }

    runs_path = args.out / "runs.jsonl"
    if not args.audit_only:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        random.Random(SEED).shuffle(plan)

        records = []
        with AtomicSession(args.binary, args.model, args.backend, args.out / "engine.log",
                           adapter=args.adapter) as sess, runs_path.open("w", encoding="utf-8") as fh:
            # Warmup
            sess.run("warmup-0", build_prompt(cases[0]), 1, "atomic", deadline_ms=1800, stall_ms=0)
            for idx, (c, arm) in enumerate(plan, 1):
                prompt_text = build_prompt(c)
                if arm == "active":
                    res = sess.run(f"{c['id']}-{arm}", prompt_text, c["seed"], "atomic",
                                   deadline_ms=c["budget_ms"], stall_ms=c["stall_ms"])
                elif arm == "none":
                    res = sess.run(f"{c['id']}-{arm}", prompt_text, c["seed"], "none",
                                   deadline_ms=c["budget_ms"], stall_ms=0)
                elif arm == "scheduled":
                    prim = "clock" if c["kind"] == "clock" else f"rand:{len(c['options'])}"
                    res = sess.run(f"{c['id']}-{arm}", prompt_text, c["seed"], "scheduled",
                                   deadline_ms=c["budget_ms"], stall_ms=0,
                                   elapsed_ms=c["stall_ms"], extra=prim)
                elif arm == "sham":
                    res = sess.run(f"{c['id']}-{arm}", prompt_text, c["seed"], "atomic-sham",
                                   deadline_ms=c["budget_ms"], stall_ms=0, extra=c["sham_value"])
                score = grade_run(c, arm, res)
                rec = {"id": c["id"], "kind": c["kind"], "arm": arm, "score": score, "result": res}
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
                if idx % 100 == 0:
                    print(f"{idx}/{len(plan)}", flush=True)
    else:
        assert json.loads((args.out / "config.json").read_text(encoding="utf-8")) == config
        records = read_jsonl(runs_path)

    report = summarize(records, cases, plan)
    summary_path = args.out / "summary.json"
    if args.audit_only:
        assert json.loads(summary_path.read_text(encoding="utf-8")) == report
        print(f"Audited {report['records']} records in {args.out}", flush=True)
    else:
        summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
