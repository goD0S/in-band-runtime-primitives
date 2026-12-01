"""Point the frozen Qwen evaluation harnesses at the clean clock slot, unedited.

The harness modules hardcode their trigger:
``p1_atomic_data.ATOMIC_TOKENS`` now carries Qwen3.5 ids (248049..), ``p3_adaptive_data``
and ``phase_c1_v2_data`` still carry Qwen3-4B's 151661/``<|fim_suffix|>``.  Rather than
editing frozen scripts, this shim imports the data module first, rewrites its marker
registry and prompt strings in memory, and only then imports the evaluation module
(which copies those constants at import time).

Modes
  p1          frozen ``p1_atomic_eval.py``        (4 markers)
  p2          frozen ``p2_cot_deadline_eval.py``  (clock)
  p3a         frozen ``p3_adaptive_eval.py``      (clock)
  c1v2-data   frozen ``phase_c1_v2_data.py``      (visual arm, regenerated into --out)
  c1v2-eval   frozen ``phase_c1_v2_closed_loop_eval.py`` (visual arm)

``--check`` prints the resolved constants and the number of prompt strings rewritten,
without touching the model, the GPU, or any artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_vl_clean_marker"

from . import spec

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _rewrite_strings(module, report: dict) -> None:
    """Replace legacy marker literals inside module-level strings (prompts)."""
    for name, value in list(vars(module).items()):
        if name.startswith("__") and name not in ("__doc__",):
            continue
        if isinstance(value, str) and any(text in value for text in spec.TEXT_MAP):
            rewritten, count = spec.rewrite_marker_text(value)
            setattr(module, name, rewritten)
            report["strings_rewritten"] += 1
            report["replacements"] += count


def patch_text_marker(module, name: str) -> dict:
    """Set one module's CLOCK_ID/CLOCK_TEXT and rewrite its prompt strings."""
    marker = spec.MARKER_BY_NAME[name]
    report = {"module": module.__name__, "id": marker.id, "spelling": marker.spelling,
              "strings_rewritten": 0, "replacements": 0}
    if hasattr(module, "CLOCK_ID"):
        setattr(module, "CLOCK_ID", marker.id)
    if hasattr(module, "CLOCK_TEXT"):
        setattr(module, "CLOCK_TEXT", marker.spelling)
    _rewrite_strings(module, report)
    return report


def patch_atomic_registry(module) -> dict:
    """Rewrite ATOMIC_TOKENS in place so later imports derive the clean ids."""
    registry = getattr(module, "ATOMIC_TOKENS")
    report = {"module": module.__name__, "registry": {}, "strings_rewritten": 0,
              "replacements": 0}
    for name, marker in spec.MARKER_BY_NAME.items():
        if name not in registry:
            raise KeyError(f"{module.__name__}.ATOMIC_TOKENS lacks {name!r}")
        registry[name]["id"] = marker.id
        registry[name]["text"] = marker.spelling
        report["registry"][name] = {"id": marker.id, "spelling": marker.spelling}
    _rewrite_strings(module, report)
    return report


def _prepare(mode: str) -> tuple[object, dict]:
    if mode == "p1":
        import p1_atomic_data as data
        reports = {"atomic": patch_atomic_registry(data)}
        import p1_atomic_eval as harness
    elif mode == "p2":
        import p1_atomic_data as base
        atomic = patch_atomic_registry(base)
        import p2_cot_deadline_data as data
        reports = {"atomic": atomic, "clock": patch_text_marker(data, "clock")}
        import p2_cot_deadline_eval as harness
    elif mode == "p3a":
        import p3_adaptive_data as data
        reports = {"clock": patch_text_marker(data, "clock")}
        import p3_adaptive_eval as harness
    elif mode == "c1v2-data":
        import phase_c1_v2_data as data
        reports = {"clock": patch_text_marker(data, "clock")}
        harness = data
    elif mode == "c1v2-eval":
        import phase_c1_v2_data as data
        reports = {"clock": patch_text_marker(data, "clock")}
        try:
            import phase_c1_v2_closed_loop_eval as harness
        except ImportError as error:
            # The HF visual harness needs the CUDA/peft environment; --check must
            # still work on the CPU-only interpreter.
            harness = None
            reports["harness_import_error"] = f"{type(error).__name__}: {error}"
    else:  # pragma: no cover - argparse enforces choices
        raise ValueError(mode)

    # Cross-check the patched constants wherever the harness exposes them.
    checks = {}
    for module in (data, harness):
        if module is None:
            continue
        if hasattr(module, "CLOCK_ID"):
            checks[f"{module.__name__}.CLOCK_ID"] = getattr(module, "CLOCK_ID")
        if hasattr(module, "CLOCK_TEXT"):
            checks[f"{module.__name__}.CLOCK_TEXT"] = getattr(module, "CLOCK_TEXT")
        if hasattr(module, "ATOMIC_TOKENS"):
            checks[f"{module.__name__}.ATOMIC_TOKENS"] = getattr(module, "ATOMIC_TOKENS")
    return harness, {"patches": reports, "constants": checks}


def verify_c1v2_golden(data_module) -> dict:
    """Regenerate the C1-v2 visual set with clean markers and diff the frozen one.

    The generator is deterministic (seed 2026112811), so the regenerated cards,
    codes, TTLs, elapsed values and images must be byte-identical to the frozen
    arm; only the clock literal/id may change.  Runs on CPU with PIL only.
    """
    import filecmp
    import shutil
    import tempfile

    frozen = spec.C1V2_DATA
    work = Path(tempfile.mkdtemp(prefix="vl-c1v2-golden-"))
    try:
        sys.argv = ["phase_c1_v2_data", "--out", str(work),
                    "--n-active", "192", "--n-explicit", "64", "--n-permanent", "64"]
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            # The frozen generator prints its own manifest; keep our report JSON clean.
            data_module.main()

        def read(path: Path) -> list[dict]:
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]

        new = read(work / "train.jsonl")
        old = read(frozen / "train.jsonl")
        marker = spec.MARKER_BY_NAME["clock"]
        legacy = "<|fim_suffix|>"
        differing = {}
        for left, right in zip(new, old):
            for field in ("kind", "code", "ttl_ms", "elapsed_ms", "gold_action", "payload", "user"):
                if left[field] != right[field]:
                    differing.setdefault(field, []).append(left["id"])
            for field in ("pre_call", "system"):
                if left[field].replace(marker.spelling, legacy) != right[field]:
                    differing.setdefault(field, []).append(left["id"])
            if Path(left["image"]).name != Path(right["image"]).name:
                differing.setdefault("image", []).append(left["id"])

        names = sorted(path.name for path in (work / "images").glob("*.png"))
        frozen_names = sorted(path.name for path in (frozen / "images").glob("*.png"))
        identical = sum(
            filecmp.cmp(work / "images" / name, frozen / "images" / name, shallow=False)
            for name in names
        )
        report = {
            "rows": len(new),
            "row_ids_match": [row["id"] for row in new] == [row["id"] for row in old],
            "field_differences_after_marker_normalization": {
                key: len(value) for key, value in differing.items()},
            "images": {"generated": len(names), "frozen": len(frozen_names),
                       "names_match": names == frozen_names, "identical_bytes": identical},
            "legacy_literals_left": sum(legacy in json.dumps(row) for row in new),
            "marker_in_pre_call": sum(1 for row in new if marker.spelling in row["pre_call"]),
        }
        report["ok"] = (report["row_ids_match"] and not differing
                        and report["images"]["names_match"]
                        and identical == len(names)
                        and report["legacy_literals_left"] == 0)
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("p1", "p2", "p3a", "c1v2-data", "c1v2-eval",
                                         "c1v2-golden"))
    parser.add_argument("--check", action="store_true",
                        help="print patched constants and exit without running the harness")
    args, rest = parser.parse_known_args()

    if args.mode == "c1v2-golden":
        import phase_c1_v2_data as data
        patch_text_marker(data, "clock")
        report = verify_c1v2_golden(data)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
        return

    harness, report = _prepare(args.mode)
    if args.check:
        print(json.dumps(report, indent=2, default=str))
        return
    if harness is None:
        raise SystemExit(
            f"{args.mode} needs the CUDA/peft environment "
            f"(e.g. C:\\venvs\\metatuned\\Scripts\\python.exe); "
            f"see --check output: {report['patches'].get('harness_import_error')}"
        )

    # The frozen harnesses parse sys.argv themselves.
    sys.argv = [getattr(harness, "__name__", "harness"), *rest]
    harness.main()


if __name__ == "__main__":
    main()
