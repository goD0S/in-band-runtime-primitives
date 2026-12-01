"""Evaluate clean-marker checkpoints with the frozen scoring harnesses.

Only marker IDs/spellings and the Qwen3 chat wrapper are switched; the
published arms, prompts, seeds, parsing, scoring, and summaries are reused
unchanged.  Subcommands:

  p0         dual-checkpoint timing (rtp_timing.exe, no marker)
  p1         atomic trigger, 180 held-out tasks, four arms
  p2         free-form CoT deadlines, 80 held-out tasks
  p3a        variable-stall adaptive sandbox (1280-row adapter)
  p3v2       step-aligned four-tier sandbox (64 runs)
  retention  capability-retention / spurious-trigger audit

Pass `--data-dir <clean-marker dataset>` so the frozen scripts read the
re-rendered cases rather than the legacy paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_clean_marker"

from . import spec


def qwen3_chat(system, user, examples=()):
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for question, response in examples:
        text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{response}\n"
    return text + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def assert_clean(text: str, label: str) -> None:
    # The Q1 branch ablation deliberately re-points the markers at rows whose own
    # spellings are the legacy ones (FIM / placeholder), so the legacy-text guard is
    # only meaningful for the default clean allocation.
    import os
    if os.environ.get("RTP_MARKER_SPEC"):
        return
    for legacy in spec.TEXT_MAP:
        if legacy in text:
            raise AssertionError(f"{label} still contains legacy marker {legacy!r}")


def marker_payload() -> dict:
    return {marker.name: {"id": marker.id, "text": marker.spelling} for marker in spec.MARKERS}


def patch_p1():
    import prelora_data
    import p1_atomic_data
    prelora_data.chat = qwen3_chat
    p1_atomic_data.chat = qwen3_chat
    p1_atomic_data.SYSTEM = spec.normalize_marker_text(p1_atomic_data.SYSTEM)
    assert_clean(p1_atomic_data.SYSTEM, "P1 system")
    tokens = marker_payload()
    p1_atomic_data.ATOMIC_TOKENS.clear()
    p1_atomic_data.ATOMIC_TOKENS.update(tokens)
    import p1_atomic_eval
    p1_atomic_eval.ATOMIC_TOKENS = p1_atomic_data.ATOMIC_TOKENS
    p1_atomic_eval.TOKEN_KEYS = {token["id"]: name for name, token in tokens.items()}
    return p1_atomic_data, p1_atomic_eval


def patch_p2():
    import prelora_data
    import p2_cot_deadline_data
    prelora_data.chat = qwen3_chat
    p2_cot_deadline_data.chat = qwen3_chat
    p2_cot_deadline_data.SYSTEM = spec.normalize_marker_text(p2_cot_deadline_data.SYSTEM)
    assert_clean(p2_cot_deadline_data.SYSTEM, "P2 system")
    clock = spec.MARKER_BY_NAME["clock"]
    p2_cot_deadline_data.CLOCK_ID = clock.id
    p2_cot_deadline_data.CLOCK_TEXT = clock.spelling
    import p2_cot_deadline_eval
    p2_cot_deadline_eval.chat = qwen3_chat
    p2_cot_deadline_eval.SYSTEM = p2_cot_deadline_data.SYSTEM
    p2_cot_deadline_eval.CLOCK_ID = clock.id
    return p2_cot_deadline_data, p2_cot_deadline_eval


def patch_p3a():
    import prelora_data
    import p3_adaptive_data
    prelora_data.chat = qwen3_chat
    clock = spec.MARKER_BY_NAME["clock"]
    p3_adaptive_data.CLOCK_ID = clock.id
    p3_adaptive_data.CLOCK_TEXT = clock.spelling
    p3_adaptive_data.SYSTEM = spec.normalize_marker_text(p3_adaptive_data.SYSTEM)
    assert_clean(p3_adaptive_data.SYSTEM, "P3-adaptive system")
    import p3_adaptive_eval
    p3_adaptive_eval.CLOCK_ID = clock.id
    p3_adaptive_eval.SYSTEM = p3_adaptive_data.SYSTEM
    return p3_adaptive_data, p3_adaptive_eval


def patch_p3v2():
    import prelora_data
    import p3_v2_data
    prelora_data.chat = qwen3_chat
    clock = spec.MARKER_BY_NAME["clock"]
    p3_v2_data.CLOCK_ID = clock.id
    p3_v2_data.CLOCK_TEXT = clock.spelling
    p3_v2_data.SYSTEM = spec.normalize_marker_text(p3_v2_data.SYSTEM)
    p3_v2_data.RPI_ARMED_REPLAY_SYS = spec.normalize_marker_text(p3_v2_data.RPI_ARMED_REPLAY_SYS)
    assert_clean(p3_v2_data.SYSTEM, "P3-v2 system")
    assert_clean(p3_v2_data.RPI_ARMED_REPLAY_SYS, "P3-v2 replay system")
    # P3-v2 reuses P3Session from p3_adaptive_eval, whose CLOCK_ID is captured
    # into the subprocess command. Patch it before importing the sandbox module.
    import p3_adaptive_eval
    p3_adaptive_eval.CLOCK_ID = clock.id
    import p3_v2_sandbox_eval
    p3_v2_sandbox_eval.CLOCK_ID = clock.id
    p3_v2_sandbox_eval.SYSTEM = p3_v2_data.SYSTEM
    return p3_v2_data, p3_v2_sandbox_eval


def patch_retention():
    import eval_capability_retention as retention
    attributes = {"clock": "CLOCK_ID", "rand3": "RAND3_ID", "rand4": "RAND4_ID", "rand5": "RAND5_ID"}
    for name, attribute in attributes.items():
        setattr(retention, attribute, spec.MARKER_BY_NAME[name].id)
    retention.RPI_ARMED_SYS = spec.normalize_marker_text(retention.RPI_ARMED_SYS)
    assert_clean(retention.RPI_ARMED_SYS, "retention armed system")
    return retention


def pop_value(rest: list[str], option: str) -> tuple[str | None, list[str]]:
    value, cleaned, index = None, [], 0
    while index < len(rest):
        if rest[index] == option and index + 1 < len(rest):
            value = rest[index + 1]
            index += 2
        else:
            cleaned.append(rest[index])
            index += 1
    return value, cleaned


def run_p0(rest: list[str]) -> None:
    import prelora_data
    import research_timing_data
    import research_timing
    prelora_data.chat = qwen3_chat
    research_timing_data.chat = qwen3_chat
    # The phase token is *not* passed through: every frozen harness parses its
    # own flat argument list, so sys.argv[1] must already be the first option.
    sys.argv = ["evaluate.py"] + rest
    research_timing.main()


def run_p1(rest: list[str]) -> None:
    _, module = patch_p1()
    sys.argv = ["evaluate.py"] + rest
    module.main()


def run_p2(rest: list[str]) -> None:
    _, module = patch_p2()
    sys.argv = ["evaluate.py"] + rest
    module.main()


def run_p3a(rest: list[str]) -> None:
    _, module = patch_p3a()
    sys.argv = ["evaluate.py"] + rest
    module.main()


def run_p3v2(rest: list[str]) -> None:
    _, module = patch_p3v2()
    sys.argv = ["evaluate.py"] + rest
    module.main()


def run_retention(rest: list[str]) -> None:
    module = patch_retention()
    sys.argv = ["evaluate.py"] + rest
    module.main()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    phase = sys.argv[1]
    rest = sys.argv[2:]
    data_dir, rest = pop_value(rest, "--data-dir")
    if data_dir is not None:
        data_dir = Path(data_dir)
        if phase in ("p1", "p2", "p3a"):
            rest = ["--cases", str(data_dir / "heldout-cases.jsonl")] + rest
        elif phase == "p0":
            rest = ["--fixtures", str(data_dir / "heldout.jsonl")] + rest
    dispatch = {
        "p0": run_p0, "p1": run_p1, "p2": run_p2, "p3a": run_p3a,
        "p3v2": run_p3v2, "retention": run_retention,
    }
    if phase not in dispatch:
        raise SystemExit(f"unknown phase {phase!r}; choose from {sorted(dispatch)}")
    dispatch[phase](rest)


if __name__ == "__main__":
    main()
