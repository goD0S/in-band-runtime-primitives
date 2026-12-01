"""One-episode runtime smoke test: the exported model must *sample* the marker ID.

This closes the loop that tokenizer round-trip alone cannot: it proves the
deployed GGUF/adaptor pair emits token 151669 at inference time and that the
runtime dispatches it as the atomic clock primitive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import evaluate, rerender, spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("p1", "p2"))
    parser.add_argument("--model", type=Path, required=True, help="slot-base GGUF")
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA GGUF")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("out/build/Release/rtp_cli.exe"))
    parser.add_argument("--backend", type=Path, default=spec.DEFAULT_BACKEND)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.phase == "p1":
        data, module = evaluate.patch_p1()
        cases = rerender.read_jsonl(args.data_dir / "heldout-cases.jsonl")
        case = next(item for item in cases if item["kind"] == "clock")
        prompt = module.build_prompt(case)
        context = module.AtomicSession(args.binary, args.model, args.backend,
                                       args.out / "engine.log", adapter=args.adapter)
        run_kwargs = {"deadline_ms": case["budget_ms"], "stall_ms": case["stall_ms"]}
    else:
        data, module = evaluate.patch_p2()
        cases = rerender.read_jsonl(args.data_dir / "heldout-cases.jsonl")
        case = next(item for item in cases if item["kind"] == "cot_clock")
        prompt = module.build_prompt(case)
        context = module.P2Session(args.binary, args.model, args.backend,
                                   args.out / "engine.log", adapter=args.adapter)
        run_kwargs = {"deadline_ms": case["budget_ms"], "stall_ms": case["stall_ms"]}

    with context as session:
        result = session.run(f"smoke-{args.phase}", prompt, case["seed"], "atomic", **run_kwargs)
    calls = result.get("calls", [])
    clock = spec.MARKER_BY_NAME["clock"]
    if not calls or calls[0].get("trigger_token_id") != clock.id:
        raise RuntimeError(f"{args.phase} smoke did not sample marker {clock.id}: {calls}")
    record = {
        "phase": args.phase,
        "case": case["id"],
        "model": args.model.resolve().as_posix(),
        "adapter": args.adapter.resolve().as_posix(),
        "expected_trigger_token_id": clock.id,
        "calls": calls,
        "sampled_marker_verified": True,
        "result_preview": {
            "generated_text": result.get("generated_text", "")[:200],
            "committed": result.get("committed", [])[:8],
        },
    }
    (args.out / "smoke.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
