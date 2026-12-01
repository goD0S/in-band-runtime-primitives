"""Read-only GGUF checks for the Qwen3.5 clock row and tied token table.

The pilot's deployment table is tied: ``token_embd.weight`` is used for both
input embeddings and output logits, so there must be **no** ``output.weight``
tensor.  The clock row is only 2,560 values out of 635M, and a low-norm trained
row is easy to damage with block quantization.  This tool:

  * confirms token 248077 decodes to ``<|rtp_clock|>``,
  * confirms the table is tied (no output tensor),
  * confirms ``token_embd.weight`` is the requested type,
  * dequantizes row 248077 and reports cosine vs the trained FP32 vector, and
  * selects Q6_K only when Q8_0 is unavailable or below its acceptance floor.

The primary table type is Q8_0.  Q6_K is the documented fallback for memory
pressure or an unavailable Q8_0 run; both are checked with explicit thresholds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_5_clock_token"

from . import spec

MIN_COSINE = {"Q8_0": 0.995, "Q6_K": 0.990}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _reader(path: Path):
    from gguf import GGUFReader
    return GGUFReader(str(path))


def token_table(path: Path) -> list[str]:
    return list(_reader(path).fields["tokenizer.ggml.tokens"].contents())


def tensor_names(path: Path) -> list[str]:
    return [tensor.name for tensor in _reader(path).tensors]


def _dequant_row(tensor, row_id: int):
    import numpy as np
    from gguf.quants import dequantize

    data = np.asarray(tensor.data)
    if data.dtype == np.float32:
        return np.asarray(data[row_id], dtype=np.float32)
    if data.ndim >= 2:
        return np.asarray(dequantize(data[row_id:row_id + 1], tensor.tensor_type)[0],
                          dtype=np.float32)
    rows = np.asarray(dequantize(data, tensor.tensor_type))
    if rows.ndim == 1:
        rows = rows.reshape(-1, int(tensor.shape[0]))
    return np.asarray(rows[row_id], dtype=np.float32)


def row_cosine(path: Path, row_id: int, vector) -> float:
    import numpy as np
    reader = _reader(path)
    tensor = next((item for item in reader.tensors if item.name == "token_embd.weight"), None)
    if tensor is None:
        raise ValueError(f"{path} has no token_embd.weight")
    row = _dequant_row(tensor, row_id)
    trained = np.asarray(vector, dtype=np.float32).reshape(-1)
    if row.shape != trained.shape:
        raise ValueError(f"row shape {row.shape} != trained vector {trained.shape}")
    return round(float(np.dot(row, trained) /
                       (np.linalg.norm(row) * np.linalg.norm(trained) + 1e-12)), 8)


def tokenize_roundtrip(executable: Path, model: Path, spelling: str) -> list[int]:
    completed = subprocess.run(
        [str(executable), "-m", str(model), "-p", spelling, "--ids", "--no-bos",
         "--no-escape", "--log-disable"],
        text=True, encoding="utf-8", errors="replace", capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"llama-tokenize failed: {completed.stderr[-1000:]}")
    for line in reversed([item.strip() for item in completed.stdout.splitlines() if item.strip()]):
        if line.startswith("[") and line.endswith("]"):
            return json.loads(line)
    raise RuntimeError(f"llama-tokenize produced no id list: {completed.stdout!r}")


def verify_gguf(path: Path, slot_vector, expect_type: str | None = None,
                tokenize_exe: Path | None = None, expected_id: int = spec.CLOCK_ID,
                expected_spelling: str = spec.CLOCK_SPELLING,
                min_cosine: float | None = None, require_tied: bool = True) -> dict:
    failures = []
    tokens = token_table(path)
    token_ok = expected_id < len(tokens) and tokens[expected_id] == expected_spelling
    if not token_ok:
        actual = tokens[expected_id] if expected_id < len(tokens) else "<out of range>"
        failures.append(f"token {expected_id} is {actual!r}, expected {expected_spelling!r}")

    names = tensor_names(path)
    has_output = "output.weight" in names
    if require_tied and has_output:
        failures.append("output.weight is present; the token table is not tied")
    if "token_embd.weight" not in names:
        failures.append("token_embd.weight is missing")

    reader = _reader(path)
    tensor = next((item for item in reader.tensors if item.name == "token_embd.weight"), None)
    actual_type = None
    shape = None
    cosine = None
    if tensor is not None:
        actual_type = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        shape = [int(value) for value in tensor.shape]
        if expect_type is not None and actual_type != expect_type:
            failures.append(f"token_embd.weight is {actual_type}, expected {expect_type}")
        if int(tensor.n_elements) != spec.VOCAB_ROWS * spec.HIDDEN_SIZE:
            failures.append(f"unexpected token_embd element count {shape}")
        cosine = row_cosine(path, expected_id, slot_vector)
        floor = (min_cosine if min_cosine is not None
                 else MIN_COSINE.get(expect_type or actual_type or "", 0.0))
        if cosine < floor:
            failures.append(f"row {expected_id} cosine {cosine} < {floor}")

    roundtrip = None
    if tokenize_exe is not None:
        roundtrip = tokenize_roundtrip(tokenize_exe, path, expected_spelling)
        if roundtrip != [expected_id]:
            failures.append(f"llama-tokenize round-trip is {roundtrip}, expected [{expected_id}]")

    return {
        "ok": not failures,
        "failures": failures,
        "path": path.resolve().as_posix(),
        "sha256": spec.sha256_file(path),
        "size_bytes": path.stat().st_size,
        "expected_id": expected_id,
        "expected_spelling": expected_spelling,
        "token_table_ok": token_ok,
        "tied": not has_output,
        "output_weight_present": has_output,
        "token_embd_type": actual_type,
        "expected_type": expect_type,
        "token_embd_shape": shape,
        "slot_row_cosine": cosine,
        "cosine_floor": MIN_COSINE.get(expect_type or actual_type or ""),
        "tokenize_roundtrip": roundtrip,
    }


def load_slot_vector(path: Path):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    ids = [int(value) for value in payload["ids"]]
    if ids != [spec.CLOCK_ID]:
        raise ValueError(f"slot ids {ids} != [{spec.CLOCK_ID}]")
    if list(payload["names"]) != ["clock"]:
        raise ValueError(f"slot names {payload['names']} != ['clock']")
    if list(payload.get("spellings", [])) != [spec.CLOCK_SPELLING]:
        raise ValueError("slot spellings do not match the clock token")
    vector = payload["vectors"].float().cpu()
    if tuple(vector.shape) != (1, spec.HIDDEN_SIZE):
        raise ValueError(f"slot vector shape {tuple(vector.shape)} is wrong")
    if not torch.isfinite(vector).all():
        raise ValueError("slot vector contains non-finite values")
    return vector[0]


def choose_table(reports: list[dict], primary: str = "Q8_0", fallback: str = "Q6_K") -> dict:
    by_type = {report.get("expect_type") or report.get("expected_type"): report
               for report in reports}
    primary_report = by_type.get(primary)
    fallback_report = by_type.get(fallback)
    selected = None
    reason = None
    if primary_report is not None and primary_report.get("ok"):
        selected = primary
        reason = "primary table passed every tied-row and cosine check"
    elif fallback_report is not None and fallback_report.get("ok"):
        selected = fallback
        reason = ("primary table failed or is absent; fallback passed every tied-row "
                  "and cosine check")
    else:
        reason = "neither table passed; do not deploy"
    return {
        "primary": primary,
        "fallback": fallback,
        "selected": selected,
        "reason": reason,
        "variants": {
            name: {
                "ok": bool(report.get("ok")),
                "cosine": report.get("slot_row_cosine"),
                "cosine_floor": report.get("cosine_floor"),
                "tied": report.get("tied"),
                "failures": report.get("failures", []),
            }
            for name, report in by_type.items() if report is not None
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="verify one GGUF")
    check.add_argument("--model", type=Path, required=True)
    check.add_argument("--slots", type=Path, required=True)
    check.add_argument("--expect-type", choices=("Q8_0", "Q6_K"), default="Q8_0")
    check.add_argument("--tokenize", type=Path, default=None)
    check.add_argument("--out", type=Path)
    choose = sub.add_parser("choose", help="select Q8_0 or the Q6_K fallback")
    choose.add_argument("--q8", type=Path, required=True)
    choose.add_argument("--q6", type=Path)
    choose.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.command == "check":
        vector = load_slot_vector(args.slots)
        report = verify_gguf(args.model, vector, expect_type=args.expect_type,
                             tokenize_exe=args.tokenize)
        if args.out:
            write_json(args.out, report)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
    else:
        reports = [read_json(args.q8)]
        if args.q6:
            reports.append(read_json(args.q6))
        result = choose_table(reports)
        if args.out:
            write_json(args.out, result)
        print(json.dumps(result, indent=2))
        if result["selected"] is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
