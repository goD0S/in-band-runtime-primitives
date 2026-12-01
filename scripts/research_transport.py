"""Compare native, cache-preserving IPC, replay, and llama-server tool turns."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import time


def interval(values, seed):
    rng = random.Random(seed)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(4000))
    return [medians[100], medians[3899]]


def distribution(values):
    return {"median": statistics.median(values), "p95": sorted(values)[(95 * len(values) - 1) // 100]}


def local(args, log):
    env = dict(os.environ)
    env["PATH"] = str(args.server.parent) + os.pathsep + env["PATH"]
    command = [str(args.binary.resolve()), str(args.model.resolve()), args.server.parent.as_posix()]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                          text=True, encoding="utf-8", bufsize=1, env=env) as p:
        def send(line):
            p.stdin.write(line + "\n")
            p.stdin.flush()

        def receive():
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("Transport terminated; read local-engine.log")
            return json.loads(line)

        if receive() != {"ready": True}:
            raise RuntimeError("No local transport readiness")
        try:
            for length in args.lengths:
                for shape in args.shapes:
                    send(f"fixture {length} {shape}")
                    fixture = receive()
                    assert len(fixture["prefix"]) == length
                    yield "fixture", (length, shape), fixture
            order = [(length, shape, i) for length in args.lengths for shape in args.shapes
                     for i in range(-2, args.repeats)]
            rng = random.Random(args.seed)
            offset = 2 * len(args.lengths) * len(args.shapes)
            warmups = [case for case in order if case[2] < 0]
            measured = [case for case in order if case[2] >= 0]
            assert len(warmups) == offset
            rng.shuffle(measured)
            for length, shape, rep in warmups + measured:
                modes = ["native", "cached", "replay"]
                rng.shuffle(modes)
                for mode in modes:
                    send(f"{mode} {length} {shape}")
                    trigger = receive()["trigger"]
                    start = time.perf_counter_ns()
                    if mode == "cached":
                        value = (5_000_000_000 - 4_993_000_000 + 999_999) // 1_000_000
                        send(str(value) if shape == "short" else f'<rt-result name="clock" value="{value}"/>')
                    result = receive()
                    result.update(rep=rep, shape=shape, length=length, mode=mode, trigger=trigger,
                                  host_ms=(time.perf_counter_ns() - start) / 1e6)
                    if rep >= 0:
                        yield "result", (length, shape), result
        finally:
            p.stdin.close()
            if p.wait(timeout=30):
                raise RuntimeError("Local benchmark engine exited with an error")


def http_turns(args, fixtures, log):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [str(args.server), "--model", str(args.model.resolve()), "--host", "127.0.0.1",
               "--port", str(port), "--gpu-layers", "99", "--ctx-size", "2048", "--parallel", "1",
               "--flash-attn", "on", "--cache-prompt"]
    p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=45)

    def request(path, body=None):
        headers = {} if body is None else {"Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path,
                     json.dumps(body, separators=(",", ":")) if body is not None else None, headers)
        response = conn.getresponse()
        payload = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status} {payload}")
        return payload

    try:
        end = time.monotonic() + 90
        while True:
            try:
                if request("/health")["status"] == "ok":
                    break
            except (OSError, RuntimeError):
                conn.close()
            if p.poll() is not None or time.monotonic() >= end:
                raise RuntimeError("llama-server failed to start; read server.log")
            time.sleep(0.25)
        common = {"id_slot": 0, "n_predict": 1, "temperature": 0, "return_tokens": True,
                  "stream": False}
        order = [(key, rep) for key in fixtures for rep in range(args.repeats)]
        random.Random(args.seed + 1).shuffle(order)
        for (length, shape), rep in [(key, -1) for key in fixtures] + order:
            f = fixtures[length, shape]
            before = request("/completion", {**common, "prompt": f["prefix"], "cache_prompt": False,
                                              "logit_bias": [[f["trigger"], 1000]]})
            assert before["tokens"] == [f["trigger"]], before
            start = time.perf_counter_ns()
            # The host evaluates the same virtual time instant for every mode.
            value = (5_000_000_000 - 4_993_000_000 + 999_999) // 1_000_000
            assert value == f["value"]
            result = request("/completion", {**common, "prompt": f["prefix"] + [f["trigger"]] + f["ids"],
                                             "cache_prompt": True})
            elapsed = (time.perf_counter_ns() - start) / 1e6
            assert len(result["tokens"]) == 1, result
            if rep >= 0:
                yield {"mode": "http", "rep": rep, "shape": shape, "length": length, "next": result["tokens"][0],
                       "host_ms": elapsed, "prefill": before["timings"], "resume": result["timings"],
                       "tokens_cached_field": result["tokens_cached"], "payload_ids": f["ids"]}
    finally:
        conn.close()
        p.terminate()
        p.wait(timeout=30)


def summarize(rows, fixtures, args):
    groups = {}
    for length, shape in fixtures:
        group = [row for row in rows if (row["length"], row["shape"]) == (length, shape)]
        by = {(row["mode"], row["rep"]): row for row in group}
        assert len(by) == len(group)
        modes = sorted({row["mode"] for row in group})
        fixture = fixtures[length, shape]
        canonical = [fixture["prefix"], fixture["trigger"], fixture["ids"]]
        out = {"payload_tokens": len(fixture["ids"]), "token_sha256": hashlib.sha256(
            json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()}
        for row in group:
            assert row["payload_ids"] == fixture["ids"]
            if row["mode"] != "http":
                assert row["trigger"] == fixture["trigger"]
                decoded = 1 + len(fixture["ids"]) + (length if row["mode"] == "replay" else 0)
                assert row["decoded"] == decoded
        for name in modes:
            items = [by[name, i] for i in range(args.repeats)]
            out[name] = {"trials": len(items), "host_ms": distribution([r["host_ms"] for r in items]),
                         "same_next_as_native": sum(r["next"] == by["native", r["rep"]]["next"] for r in items)}
            if name == "http":
                out[name].update(cache_n=sorted({r["resume"]["cache_n"] for r in items}),
                                 prompt_n=sorted({r["resume"]["prompt_n"] for r in items}),
                                 tokens_cached_field=sorted({r["tokens_cached_field"] for r in items}))
                assert all(r["resume"]["cache_n"] + r["resume"]["prompt_n"] ==
                           length + 1 + len(fixture["ids"]) for r in items)
            else:
                for metric in ("prefill_ms", "restore_ms", "prepare_ms", "forward_ms"):
                    out[name][metric] = distribution([r[metric] for r in items])
            if name in ("cached", "replay"):
                deltas = [r["restore_ms"] - by["native", r["rep"]]["restore_ms"] for r in items]
                out[name]["minus_native_ms"] = {"median": statistics.median(deltas), "ci95": interval(deltas, args.seed),
                                                "positive": sum(d > 0 for d in deltas)}
            if name == "cached":
                pre = [r["prepare_ms"] - by["native", r["rep"]]["prepare_ms"] for r in items]
                out[name]["prepare_minus_native_ms"] = {"median": statistics.median(pre), "ci95": interval(pre, args.seed),
                                                        "positive": sum(d > 0 for d in pre)}
            if name == "http":
                out[name]["difference_of_host_medians_ms"] = (out[name]["host_ms"]["median"] -
                    distribution([by["native", i]["host_ms"] for i in range(args.repeats)])["median"])
        assert out["cached"]["same_next_as_native"] == args.repeats
        groups[f"{length}-{shape}"] = out
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_transport.exe"))
    parser.add_argument("--server", type=Path, default=Path("F:/llamacpp/llama-server.exe"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--shapes", nargs="+", default=["short", "xml"])
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--seed", type=int, default=901876)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        saved = json.loads((args.out / "fixtures.json").read_text(encoding="utf-8"))
        fixtures = {(int(key.split("-")[0]), key.split("-")[1]): value for key, value in saved.items()}
        rows = [json.loads(row) for row in (args.out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        print(json.dumps({"model": args.model.resolve().as_posix(), "seed": args.seed,
                          "audited_trials": len(rows), "groups": summarize(rows, fixtures, args)}, indent=2))
        return
    fixtures, rows = {}, []
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as raw:
        def record(row):
            raw.write(json.dumps(row) + "\n")
            raw.flush()
            rows.append(row)

        with (args.out / "local-engine.log").open("w", encoding="utf-8") as log:
            for kind, key, row in local(args, log):
                if kind == "fixture":
                    fixtures[key] = row
                else:
                    record(row)
        with (args.out / "server.log").open("w", encoding="utf-8") as log:
            for row in http_turns(args, fixtures, log):
                record(row)
    (args.out / "fixtures.json").write_text(json.dumps({f"{n}-{s}": v for (n, s), v in fixtures.items()}) + "\n",
                                           encoding="utf-8")
    report = {"model": args.model.resolve().as_posix(), "seed": args.seed, "groups": summarize(rows, fixtures, args)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
