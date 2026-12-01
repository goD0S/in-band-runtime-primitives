"""Check runtime values and token provenance directly from saved trial JSON."""
import argparse
import json
import re
from pathlib import Path

MASK = (1 << 64) - 1
STEP = 0x9E3779B97F4A7C15


def splitmix64(state):
    state = (state + STEP) & MASK
    result = state
    result = ((result ^ (result >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    result = ((result ^ (result >> 27)) * 0x94D049BB133111EB) & MASK
    return state, result ^ (result >> 31)


def check_call(document, call):
    value = call["value"]
    primitive = call["primitive"]
    assert call["injected"] and not call["forced"]
    assert call["injection_start_ns"] <= call["injection_end_ns"]
    if primitive == "clock":
        match = re.search(r'deadline_ms\s*=\s*"(\d+)"', call["call_text"])
        declared = int(match[1]) if match else None
        if call.get("bound_clock_deadline", False):
            assert document["config"]["bind_clock_deadline"]
            assert call["model_deadline_ms"] == declared
            deadline = document["config"]["deadline_ms"]
            assert call["deadline_ms"] == deadline
        else:
            assert declared is not None
            deadline = declared
            assert call.get("deadline_ms", deadline) == deadline
        start = document["clock"]["request_start_ns"]
        elapsed = call["stall_end_ns"] - start
        expected = max(0, (deadline * 1_000_000 - elapsed + 999_999) // 1_000_000)
    else:
        assert primitive == "rand"
        width = call["width"]
        _, state = splitmix64(document["config"]["seed"] ^ (call["index"] * STEP & MASK))
        assert state == call["rng_seed"]
        attempts = call["draws"]
        assert len(attempts) == call["rng_attempts"] and attempts
        for i, recorded in enumerate(attempts, 1):
            state, word = splitmix64(state)
            raw = word & 0xFFFFFFFF
            threshold = (1 << 32) % width
            accepted = raw >= threshold
            assert recorded["attempt"] == i
            assert recorded["raw"] == raw and recorded["threshold"] == threshold
            assert recorded["accepted"] == accepted == (i == len(attempts))
        expected = raw % width
        assert attempts[-1]["value"] == expected
    assert value == expected and call["payload"] == f'<rt-result name="{primitive}" value="{value}"/>'
    tokens_by_position = {row["pos"]: row for row in document["committed"]}
    start_position = call["trigger_pos"] + 1
    assert tokens_by_position[start_position - 1]["src"] == "sampled"
    for pos, token_id in enumerate(call["payload_ids"], start_position):
        assert tokens_by_position[pos]["src"] == "injected"
        assert tokens_by_position[pos]["id"] == token_id
    return {
        "primitive": primitive,
        "value": value,
        "value_appears_in_following_sampled_text": str(value) in re.findall(r"\d+", document["post_text"]),
        "post_text": document["post_text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    trials = []
    for path in sorted(args.traces.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        assert document["invariants"]["ok"], path
        calls = [check_call(document, call) for call in document["calls"]]
        trials.append({"file": path.name, "calls": calls})
    if not trials:
        raise ValueError("No trace JSON files found")
    result = json.dumps({"trials": trials}, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()

