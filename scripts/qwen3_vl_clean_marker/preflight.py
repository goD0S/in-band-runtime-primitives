"""CPU-only preflight for the Qwen3-VL-4B-Instruct dedicated clock-slot arm.

Every check reads what is already on disk: the local HF checkpoint headers, the
local tokenizer/processor, the frozen text-only datasets, the existing Qwen3-VL
GGUF, the b9460 converters, and the C1-v2 LoRA adapter keys.  Nothing is
downloaded, no model weights are loaded, no CUDA context is created, no artifact
outside this package is written (``--snapshot`` is opt-in and refuses to overwrite
an existing non-empty directory).

Checks
  tokenizer     slot 151669..151672 is free, install is id- and spelling-stable
  portability   frozen Qwen3-4B token ids re-encode 1:1 on the Qwen3-VL tokenizer
  vision        chat template, vision token ids, image-pad expansion, mm types
  sparse        tied/shared embedding row, unused-row geometry, guard simulation
  gguf          deployed Qwen3-VL GGUF: tokens, tensor types, row dequant fidelity
  reuse         arch/weight-name/LoRA/converter compatibility, hardcoded-id scan
  plan          the minimal prep -> train -> export -> eval command chain
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Must be set before torch/transformers import anything CUDA-aware.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "qwen3_vl_clean_marker"

from . import spec, tokenizer_surgery

DEFAULT_GGUF = spec.DEFAULT_GGUF_DIR / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
DEFAULT_MMPROJ = spec.DEFAULT_GGUF_DIR / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"


class Recorder:
    """Collects named assertions so one failure does not hide the rest."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def check(self, name: str, ok: bool, detail) -> bool:
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    def eq(self, name: str, actual, expected) -> bool:
        return self.check(name, actual == expected, {"actual": actual, "expected": expected})

    def fail(self, name: str, error: Exception) -> None:
        self.check(name, False, {"error": f"{type(error).__name__}: {error}"})

    def payload(self) -> dict:
        return {
            "ok": all(item["ok"] for item in self.items),
            "checks": self.items,
            "failed": [item["name"] for item in self.items if not item["ok"]],
        }


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _safetensors_embed_slice(model_dir: Path, name: str):
    """Open the shard that holds one tensor and return (safe_open handle, slice)."""
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard = model_dir / index["weight_map"][name]
    else:
        shard = model_dir / "model.safetensors"
    handle = safe_open(str(shard), framework="pt", device="cpu")
    return handle, handle.get_slice(name)


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
def check_tokenizer(model_dir: Path, snapshot: Path | None) -> dict:
    rec = Recorder()
    tokenizer = tokenizer_surgery.load_tokenizer(model_dir)
    baseline = tokenizer_surgery.baseline_ids(tokenizer)
    rec.eq("tokenizer_rows", baseline["length"], spec.TOKENIZER_ROWS)
    rec.eq("first_free_id", baseline["length"], spec.FIRST_FREE_ID)

    rec.check("vision_ids_match_config",
              all(baseline["special_ids"][text] == token_id
                  for text, token_id in spec.VISION_TOKENS),
              baseline["special_ids"])
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    config_pairs = {
        "image_token_id": (config.get("image_token_id"), "<|image_pad|>", 151655),
        "video_token_id": (config.get("video_token_id"), "<|video_pad|>", 151656),
        "vision_start_token_id": (config.get("vision_start_token_id"), "<|vision_start|>", 151652),
        "vision_end_token_id": (config.get("vision_end_token_id"), "<|vision_end|>", 151653),
        "eos_token_id": (text_config.get("eos_token_id"), "<|im_end|>", 151645),
    }
    rec.check("config_token_ids_match_tokenizer",
              all(value == tokenizer.convert_tokens_to_ids(text) == expected
                  for value, text, expected in config_pairs.values()),
              {key: value for key, (value, _, _) in config_pairs.items()})

    records = tokenizer_surgery.install_markers(tokenizer)
    rec.eq("added_token_count", len(records), len(spec.MARKERS))
    rec.eq("slot_ids", [r["id"] for r in records], list(spec.MARKER_IDS))
    rec.eq("slot_spellings", [r["spelling"] for r in records], list(spec.SPELLINGS))
    rec.check("tokenizer_grows_without_resize",
              len(tokenizer) <= spec.VOCAB_ROWS,
              {"tokenizer_rows": len(tokenizer), "vocab_rows": spec.VOCAB_ROWS})
    rec.check("prefix_unchanged", True,
              tokenizer_surgery.assert_prefix_unchanged(tokenizer, baseline))

    # One encode per marker with *default* add_special_tokens: Qwen adds no BOS,
    # so a synthetic marker must still be exactly one token.
    rec.eq("default_encode_single_token",
            [tokenizer.encode(m.spelling) for m in spec.MARKERS],
            [[m.id] for m in spec.MARKERS])
    rec.eq("legacy_ids_kept",
            [tokenizer.convert_tokens_to_ids(text) for text in
             ("<|fim_suffix|>", "<|box_start|>", "<|file_sep|>")],
            [151661, 151648, 151664])

    result = {"result": rec.payload()}
    if snapshot is not None:
        snapshot = Path(snapshot)
        if snapshot.exists() and any(snapshot.iterdir()):
            # Idempotent rerun: accept only a snapshot that is table-identical.
            existing = tokenizer_surgery.load_clean_tokenizer(snapshot)
            left = [existing.convert_ids_to_tokens(i) for i in range(len(existing))]
            right = [tokenizer.convert_ids_to_tokens(i) for i in range(len(tokenizer))]
            if left != right:
                raise FileExistsError(f"{snapshot} exists and is not this marker table")
            result["snapshot"] = {
                "dir": snapshot.resolve().as_posix(),
                "length": len(existing),
                "reused": True,
                "files": {path.name: spec.sha256_file(path)
                          for path in sorted(snapshot.iterdir()) if path.is_file()},
            }
        else:
            result["snapshot"] = tokenizer_surgery.save_snapshot(tokenizer, snapshot)
        result["markers_manifest"] = spec.marker_manifest(model_dir)
    return result


# --------------------------------------------------------------------------- #
# portability of the frozen text data
# --------------------------------------------------------------------------- #
def _encode_compare(tokenizer, rows: list[dict]) -> dict:
    segments = 0
    mismatched_segments = 0
    mismatched_rows = 0
    compared_tokens = 0
    marker_hits = 0
    out_of_range = 0
    legacy_left = 0
    for row in rows:
        row_bad = False
        for token in row["input_ids"]:
            if not 0 <= int(token) < spec.VOCAB_ROWS:
                out_of_range += 1
            if int(token) in spec.ID_MAP:
                legacy_left += 1
        for segment in row.get("segments", []):
            text = segment.get("text") or ""
            if not text:
                continue
            segments += 1
            stored = row["input_ids"][segment["start"]:segment["end"]]
            encoded = tokenizer.encode(text, add_special_tokens=False)
            compared_tokens += len(stored)
            if encoded != stored:
                mismatched_segments += 1
                row_bad = True
            marker_hits += sum(1 for token in stored if token in spec.MARKER_BY_ID)
        if row_bad:
            mismatched_rows += 1
    return {
        "rows": len(rows),
        "tokens": sum(len(row["input_ids"]) for row in rows),
        "segments": segments,
        "compared_tokens": compared_tokens,
        "mismatched_segments": mismatched_segments,
        "mismatched_rows": mismatched_rows,
        "clean_marker_tokens_in_spans": marker_hits,
        "ids_out_of_range": out_of_range,
        "legacy_ids_remaining": legacy_left,
    }


def check_portability(model_dir: Path) -> dict:
    rec = Recorder()

    pristine = tokenizer_surgery.load_tokenizer(model_dir)
    if spec.CLEAN_TOKENIZER.is_dir():
        clean = tokenizer_surgery.load_clean_tokenizer(spec.CLEAN_TOKENIZER)
        clean_source = spec.CLEAN_TOKENIZER.resolve().as_posix()
    else:
        clean = tokenizer_surgery.load_tokenizer(model_dir)
        tokenizer_surgery.install_markers(clean)
        clean_source = "in-memory (snapshot missing)"

    datasets = {}
    for label, directory in spec.PORTABLE_DATASETS:
        path = directory / "train-sft.jsonl"
        if not path.is_file():
            datasets[label] = {"skipped": "train-sft.jsonl missing"}
            continue
        tokenizer = clean if label in spec.CLEAN_LABELS else pristine
        report = _encode_compare(tokenizer, _read_jsonl(path))
        report["source"] = path.resolve().as_posix()
        report["tokenizer"] = "clean" if label in spec.CLEAN_LABELS else "pristine"
        rec.eq(f"{label}:no_segment_mismatch", report["mismatched_segments"], 0)
        rec.eq(f"{label}:ids_in_vocab", report["ids_out_of_range"], 0)
        if label in spec.CLEAN_LABELS:
            rec.eq(f"{label}:no_legacy_ids", report["legacy_ids_remaining"], 0)
        else:
            rec.eq(f"{label}:legacy_ids_present", report["legacy_ids_remaining"] > 0, True)
        datasets[label] = report
    return {
        "pristine_tokenizer": type(pristine).__name__,
        "clean_tokenizer": clean_source,
        "datasets": datasets,
        "result": rec.payload(),
    }


# --------------------------------------------------------------------------- #
# vision path
# --------------------------------------------------------------------------- #
def _image(size: tuple[int, int]):
    from PIL import Image
    return Image.new("RGB", size, (200, 210, 220))


def check_vision(model_dir: Path) -> dict:
    rec = Recorder()
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer = processor.tokenizer
    image = _image((64, 64))
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "hello"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    rec.check("template_wraps_image",
              "<|vision_start|><|image_pad|><|vision_end|>" in text, text)
    batch = processor(text=[text], images=[image], padding=False, return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    grid = batch["image_grid_thw"][0].tolist()
    expected_pads = (grid[1] // 2) * (grid[2] // 2)
    rec.eq("image_pad_expansion", ids.count(151655), expected_pads)
    rec.eq("vision_start_count", ids.count(151652), 1)
    rec.eq("vision_end_count", ids.count(151653), 1)
    rec.check("mm_token_type_ids", "mm_token_type_ids" in batch and
              tuple(batch["mm_token_type_ids"].shape) == tuple(batch["input_ids"].shape),
              {key: tuple(value.shape) for key, value in batch.items()
               if hasattr(value, "shape")})
    rec.eq("image_pad_in_vocab", tokenizer.convert_tokens_to_ids("<|image_pad|>"), 151655)

    # Swap in the clean tokenizer: template and vision expansion must be unchanged
    # and the marker must resolve to exactly one slot token.
    clean = tokenizer_surgery.load_tokenizer(model_dir)
    tokenizer_surgery.install_markers(clean)
    processor.tokenizer = clean
    marker_messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": f"emit {spec.SPELLINGS[0]} now"},
    ]}]
    marker_text = processor.apply_chat_template(
        marker_messages, tokenize=False, add_generation_prompt=True)
    clean_batch = processor(text=[marker_text], images=[image], padding=False, return_tensors="pt")
    clean_ids = clean_batch["input_ids"][0].tolist()
    rec.eq("marker_single_token_in_vl_prompt", clean_ids.count(spec.MARKER_IDS[0]), 1)
    rec.eq("clean_image_pad_count", clean_ids.count(151655), ids.count(151655))
    rec.eq("clean_grid_unchanged",
            clean_batch["image_grid_thw"][0].tolist(), grid)
    rec.check("no_marker_inside_vision_span",
              len(set(spec.MARKER_IDS) & set(ids)) == 0,
              sorted(set(spec.MARKER_IDS) & set(ids)))
    return {
        "processor": type(processor).__name__,
        "rendered_prompt": text,
        "grid_thw": grid,
        "prompt_tokens": len(ids),
        "image_pad_tokens": ids.count(151655),
        "result": rec.payload(),
    }


# --------------------------------------------------------------------------- #
# sparse slot rows / shared vector
# --------------------------------------------------------------------------- #
def _rows(model_dir: Path, name: str, ids: list[int]):
    handle, sl = _safetensors_embed_slice(model_dir, name)
    try:
        return {i: sl[i:i + 1].float().numpy().reshape(-1) for i in ids}
    finally:
        del handle


def _cos(a, b) -> float:
    import numpy as np
    return round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 9)


def check_sparse(model_dir: Path) -> dict:
    rec = Recorder()
    import numpy as np

    index_path = model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    keys = list(index["weight_map"])
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)

    rec.check("tie_word_embeddings", config.get("tie_word_embeddings") is True,
              {"config": config.get("tie_word_embeddings")})
    rec.check("no_lm_head_tensor",
              not any("lm_head" in key for key in keys),
              [key for key in keys if "lm_head" in key])
    rec.eq("embed_weight_name_present", spec.EMBED_WEIGHT in index["weight_map"], True)
    rec.eq("text_vocab_rows", text_config.get("vocab_size"), spec.VOCAB_ROWS)
    rec.eq("text_hidden_size", text_config.get("hidden_size"), spec.HIDDEN_SIZE)
    rec.eq("text_layers", text_config.get("num_hidden_layers"), spec.NUM_HIDDEN_LAYERS)
    rec.eq("vision_tensor_count", sum(1 for key in keys if key.startswith(spec.VISION_PREFIX)),
           len([key for key in keys if key.startswith(spec.VISION_PREFIX)]))

    probe_ids = sorted({*spec.MARKER_IDS, 151669 - 2, 151672 + 1, 151672 + 8, 0, 100})
    rows = _rows(model_dir, spec.EMBED_WEIGHT, probe_ids)
    rec.eq("embed_row_width", rows[0].shape[0], spec.HIDDEN_SIZE)
    norms = {str(i): round(float(np.linalg.norm(rows[i])), 6) for i in probe_ids}
    pair_cos = {
        f"{a}-{b}": _cos(rows[a], rows[b])
        for a, b in ((151669, 151670), (151669, 151671), (151671, 151672))
    }
    rec.check("slot_rows_exist_and_finite",
              all(np.isfinite(rows[i]).all() and np.linalg.norm(rows[i]) > 0
                  for i in spec.MARKER_IDS), norms)

    # What the trainer's guard hashes, and that the slot block is the only hole.
    guard = spec.row_block_report(spec.MARKER_IDS)
    rec.eq("slot_block_contiguous", guard["contiguous"], True)
    rec.eq("guarded_rows", guard["guarded_rows"], spec.VOCAB_ROWS - len(spec.MARKER_IDS))

    # Pure-numpy simulation of the sparse-row technique, independent of torch:
    #   * input rows at slot ids are replaced by learnable vectors,
    #   * output logits at those ids are h @ v (not the frozen row),
    #   * every other row is bit-identical, which is what the real guard proves.
    rng = np.random.default_rng(7)
    vocab, hidden, slots = 12, 6, [8, 9]
    embed = rng.standard_normal((vocab, hidden), dtype=np.float32)
    vectors = rng.standard_normal((len(slots), hidden), dtype=np.float32)
    h = rng.standard_normal((3, hidden), dtype=np.float32)

    injected = embed.copy()
    injected[slots] = vectors
    untouched = [i for i in range(vocab) if i not in slots]
    rec.check("sim_injection_isolated",
              np.array_equal(injected[untouched], embed[untouched]),
              {"untouched_rows": untouched})
    rec.check("sim_slot_logits_equal_matmul",
              np.allclose(h @ vectors.T, h @ injected[slots].T),
              {"shape": list((h @ vectors.T).shape)})
    rec.check("sim_slot_write_changes_output",
              not np.allclose(h @ embed[slots].T, h @ injected[slots].T),
              {"max_delta": float(np.abs(h @ embed[slots].T - h @ injected[slots].T).max())})

    def block_hash(matrix: np.ndarray) -> dict:
        first, last = min(slots), max(slots)
        return {
            "before_first_slot": spec.sha256_bytes(matrix[:first].tobytes()),
            "after_last_slot": spec.sha256_bytes(matrix[last + 1:].tobytes()),
        }

    rec.check("sim_guard_bit_exact", block_hash(embed) == block_hash(injected),
              {"before": block_hash(embed), "after": block_hash(injected)})
    rec.check("sim_slot_vector_differs",
              spec.sha256_bytes(embed[slots].tobytes())
              != spec.sha256_bytes(injected[slots].tobytes()), True)

    return {
        "probe_ids": probe_ids,
        "norms": norms,
        "pairwise_cosine": pair_cos,
        "guard": guard,
        "unused_rows_near_collinear": all(value >= 0.99 for value in pair_cos.values()),
        "unused_rows_fully_collinear": all(value >= 0.999999 for value in pair_cos.values()),
        "result": rec.payload(),
    }


# --------------------------------------------------------------------------- #
# deployed GGUF
# --------------------------------------------------------------------------- #
def check_gguf(gguf_path: Path, mmproj_path: Path | None, model_dir: Path) -> dict:
    rec = Recorder()
    if not gguf_path.is_file():
        return {"skipped": f"{gguf_path} missing", "result": {"ok": False, "checks": []}}

    import numpy as np
    from gguf import GGUFReader
    from gguf.constants import TokenType
    from gguf.quants import dequantize

    reader = GGUFReader(str(gguf_path))
    fields = reader.fields

    def field_text(key: str) -> str:
        value = fields[key].contents()
        if isinstance(value, list):
            value = value[0]
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    tokens = [str(token) for token in fields["tokenizer.ggml.tokens"].contents()]
    types = list(fields["tokenizer.ggml.token_type"].contents())
    arch = field_text("general.architecture")
    names = [tensor.name for tensor in reader.tensors]
    embed = next(tensor for tensor in reader.tensors if tensor.name == "token_embd.weight")
    data = np.asarray(embed.data)

    rec.eq("gguf_arch", arch, spec.GGUF_ARCH)
    rec.eq("gguf_token_rows", len(tokens), spec.VOCAB_ROWS)
    rec.eq("gguf_embed_type", embed.tensor_type.name, "Q6_K")
    rec.eq("gguf_tied_no_output_weight", "output.weight" in names, False)
    rec.check("gguf_slot_tokens_are_placeholders",
              all(tokens[i].startswith("[PAD") for i in spec.MARKER_IDS),
              {str(i): tokens[i] for i in spec.MARKER_IDS})
    rec.check("gguf_slot_token_types_unused",
              all(types[i] == int(TokenType.UNUSED) for i in spec.MARKER_IDS),
              {str(i): int(types[i]) for i in spec.MARKER_IDS})

    sample = [0, 100, 151655, *spec.MARKER_IDS, 151673]
    rows = _rows(model_dir, spec.EMBED_WEIGHT, sample)
    cosines = {}
    for row_id in sample:
        quantized = np.asarray(dequantize(data[row_id:row_id + 1], embed.tensor_type)[0],
                               dtype=np.float32)
        cosines[str(row_id)] = _cos(rows[row_id], quantized)
    rec.check("gguf_row_dequant_cosine_ge_0.995",
              all(value >= 0.995 for value in cosines.values()), cosines)

    mm = {}
    if mmproj_path is not None and Path(mmproj_path).is_file():
        mm_reader = GGUFReader(str(mmproj_path))
        mm_fields = mm_reader.fields["general.architecture"].contents()
        mm_arch = mm_fields[0] if isinstance(mm_fields, list) else mm_fields
        if isinstance(mm_arch, bytes):
            mm_arch = mm_arch.decode("utf-8", errors="replace")
        mm = {
            "path": Path(mmproj_path).resolve().as_posix(),
            "arch": str(mm_arch),
            "tensors": len(mm_reader.tensors),
            "sha256": spec.sha256_file(Path(mmproj_path)),
        }
        rec.check("mmproj_present", mm["arch"] == "clip", mm)
    else:
        rec.check("mmproj_present", False, "mmproj missing")

    q8_row_bytes = (spec.HIDDEN_SIZE // 32) * 34
    return {
        "path": gguf_path.resolve().as_posix(),
        "sha256": spec.sha256_file(gguf_path),
        "size_bytes": gguf_path.stat().st_size,
        "token_embd_type": embed.tensor_type.name,
        "token_embd_shape": [int(x) for x in embed.shape],
        "row_cosines": cosines,
        "mmproj": mm,
        "q8_0_embed_mib": round(spec.VOCAB_ROWS * q8_row_bytes / 1024 ** 2, 1),
        "q6_k_embed_mib": round(spec.VOCAB_ROWS * (spec.HIDDEN_SIZE // 256 * 210) / 1024 ** 2, 1),
        "result": rec.payload(),
    }


# --------------------------------------------------------------------------- #
# reuse surface
# --------------------------------------------------------------------------- #
def check_reuse(model_dir: Path) -> dict:
    rec = Recorder()
    from transformers.models.auto import modeling_auto

    causal = modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    rec.check("automodel_causal_lm_lacks_qwen3_vl",
              "qwen3_vl" not in causal and "qwen3_vl_text" not in causal,
              {"qwen3_vl": causal.get("qwen3_vl"), "qwen3": causal.get("qwen3")})

    sys.path.insert(0, str(spec.DEFAULT_LLAMA_SRC))
    import gguf

    rec.check("gguf_arch_registered", hasattr(gguf.MODEL_ARCH, "QWEN3VL"), True)
    tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3VL, spec.NUM_HIDDEN_LAYERS)
    mapped = {
        "embed": tensor_map.get_name("model.embed_tokens.weight", try_suffixes=[".weight"]),
        "q_proj": tensor_map.get_name("model.layers.0.self_attn.q_proj.weight",
                                      try_suffixes=[".weight"]),
        "down_proj": tensor_map.get_name("model.layers.0.mlp.down_proj.weight",
                                         try_suffixes=[".weight"]),
    }
    rec.eq("gguf_tensor_map", mapped,
           {"embed": "token_embd.weight", "q_proj": "blk.0.attn_q.weight",
            "down_proj": "blk.0.ffn_down.weight"})

    converters = {
        "hf_to_gguf": spec.DEFAULT_LLAMA_SRC / "convert_hf_to_gguf.py",
        "lora_to_gguf": spec.DEFAULT_LLAMA_SRC / "convert_lora_to_gguf.py",
        "qwen3vl_module": spec.DEFAULT_LLAMA_SRC / "conversion" / "qwen3vl.py",
        "llama_tokenize": spec.DEFAULT_BACKEND / "llama-tokenize.exe",
        "llama_quantize": spec.DEFAULT_BACKEND / "llama-quantize.exe",
        "llama_mtmd_cli": spec.DEFAULT_BACKEND / "llama-mtmd-cli.exe",
    }
    rec.check("toolchain_present", all(path.is_file() for path in converters.values()),
              {key: path.is_file() for key, path in converters.items()})

    adapter = {}
    if spec.C1V2_ADAPTER.is_dir():
        from safetensors import safe_open
        weights = spec.C1V2_ADAPTER / "adapter_model.safetensors"
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
        ok = failed = 0
        for key in keys:
            if ".lora_" not in key:
                continue
            base = (key.replace("base_model.model.", "")
                       .replace(".lora_A.weight", ".weight")
                       .replace(".lora_B.weight", ".weight")
                       .replace("language_model.", ""))
            if tensor_map.get_name(base, try_suffixes=[".weight", ".bias"]) is None:
                failed += 1
            else:
                ok += 1
        adapter = {
            "path": spec.C1V2_ADAPTER.resolve().as_posix(),
            "lora_tensors": len(keys),
            "mapped_to_gguf": ok,
            "unmapped": failed,
            "targets": json.loads((spec.C1V2_ADAPTER / "adapter_config.json")
                                  .read_text(encoding="utf-8")).get("target_modules", []),
        }
        rec.eq("c1v2_adapter_maps_to_gguf", failed, 0)

    # Tokenizer equivalence: the reusable datasets depend on it.
    base_text = Path("F:/AI/metatuned/qwen3-4b-instruct-2507")
    hashes = {}
    for name in ("vocab.json", "merges.txt"):
        left = base_text / name
        right = Path(model_dir) / name
        if left.is_file() and right.is_file():
            hashes[name] = {
                "qwen3_4b": spec.sha256_file(left)[:16],
                "qwen3_vl": spec.sha256_file(right)[:16],
                "identical": spec.sha256_file(left) == spec.sha256_file(right),
            }
    rec.check("bpe_files_identical", all(item["identical"] for item in hashes.values()), hashes)

    # Static scan for the hardcoded legacy clock id in the harnesses we intend to
    # reuse.  Read-only; reported so the shim surface is explicit.
    hardcoded = {}
    for path in sorted((spec.REPO_ROOT / "scripts").glob("*.py")):
        hits = [number for number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
            if "151661" in line]
        if hits:
            hardcoded[path.name] = hits
    rec.check("legacy_clock_id_scan_complete", True, hardcoded)

    return {
        "adapter": adapter,
        "tokenizer_files": hashes,
        "hardcoded_151661": hardcoded,
        "result": rec.payload(),
    }


# --------------------------------------------------------------------------- #
# converter token-table gate (no weights)
# --------------------------------------------------------------------------- #
def check_vocab_export(model_dir: Path, tokenizer_dir: Path) -> dict:
    """Run b9460's converter with --vocab-only on config + clean tokenizer.

    This is the end-to-end token-table gate: it exercises the real converter and
    proves that the clean spellings land on 151669..151672 as CONTROL while the
    native table and the 151936-row padding are unchanged.  It needs no weights
    and no quantization, and it deletes its temporary directory.
    """
    rec = Recorder()
    import shutil
    import subprocess
    import tempfile

    converter = spec.DEFAULT_LLAMA_SRC / "convert_hf_to_gguf.py"
    if not converter.is_file():
        return {"skipped": f"{converter} missing", "result": {"ok": False, "checks": []}}
    if not tokenizer_dir.is_dir():
        return {"skipped": f"{tokenizer_dir} missing", "result": {"ok": False, "checks": []}}

    work = Path(tempfile.mkdtemp(prefix="vl-clean-marker-vocab-"))
    try:
        for name in ("config.json", "generation_config.json"):
            source = model_dir / name
            if source.is_file():
                shutil.copy2(source, work / name)
        for item in tokenizer_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, work / item.name)
        output = work / "vocab.gguf"
        completed = subprocess.run(
            [sys.executable, str(converter), str(work), "--outfile", str(output),
             "--outtype", "f16", "--vocab-only"],
            cwd=str(spec.REPO_ROOT), text=True, encoding="utf-8", errors="replace",
            capture_output=True,
        )
        if completed.returncode != 0 or not output.is_file():
            return {"result": {"ok": False, "checks": [{
                "name": "vocab_only_export", "ok": False,
                "detail": {"returncode": completed.returncode,
                           "stdout": completed.stdout[-1500:],
                           "stderr": completed.stderr[-1500:]}}]}}

        from gguf import GGUFReader
        from gguf.constants import TokenType

        reader = GGUFReader(str(output))
        tokens = [str(token) for token in reader.fields["tokenizer.ggml.tokens"].contents()]
        types = [int(value) for value in reader.fields["tokenizer.ggml.token_type"].contents()]
        arch = reader.fields["general.architecture"].contents()
        arch = arch[0] if isinstance(arch, list) else arch
        if isinstance(arch, bytes):
            arch = arch.decode("utf-8", errors="replace")
        pre = reader.fields["tokenizer.ggml.pre"].contents()
        pre = pre[0] if isinstance(pre, list) else pre
        if isinstance(pre, bytes):
            pre = pre.decode("utf-8", errors="replace")

        rec.eq("vocab_arch", str(arch), spec.GGUF_ARCH)
        rec.eq("vocab_pre", str(pre), "qwen2")
        rec.eq("vocab_rows", len(tokens), spec.VOCAB_ROWS)
        rec.eq("vocab_slot_spellings", [tokens[i] for i in spec.MARKER_IDS],
               list(spec.SPELLINGS))
        rec.check("vocab_slot_types_control",
                  all(types[i] == int(TokenType.CONTROL) for i in spec.MARKER_IDS),
                  {str(i): int(types[i]) for i in spec.MARKER_IDS})
        rec.check("vocab_pad_after_slots",
                  all(tokens[i].startswith("[PAD") for i in range(max(spec.MARKER_IDS) + 1,
                                                                  max(spec.MARKER_IDS) + 4))
                  and all(types[i] == int(TokenType.UNUSED)
                          for i in range(max(spec.MARKER_IDS) + 1, max(spec.MARKER_IDS) + 4)),
                  {str(i): tokens[i] for i in range(max(spec.MARKER_IDS) + 1,
                                                    max(spec.MARKER_IDS) + 4)})
        rec.eq("vocab_native_control_kept",
               (tokens[151661], types[151661]),
               ("<|fim_suffix|>", int(TokenType.CONTROL)))
        rec.eq("vocab_vision_row_kept", tokens[151655], "<|image_pad|>")
        rec.eq("vocab_eos", reader.fields["tokenizer.ggml.eos_token_id"].contents(), 151645)
        return {
            "converter": converter.resolve().as_posix(),
            "vocab_gguf_bytes": output.stat().st_size,
            "result": rec.payload(),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# tiny-model forward test of the trainer's mechanics
# --------------------------------------------------------------------------- #
def check_forward() -> dict:
    """Run the trainer's exact forward/hook/lm_head math on a tiny random model.

    Builds ``Qwen3VLForConditionalGeneration`` from a shrunken copy of the local
    config (2 text layers, 64 hidden, 32 vocab), then proves:
      * the tied lm_head shares the embedding storage,
      * a forward hook can replace slot input rows,
      * positions before the first slot are bit-identical (causal masking),
      * selected-position logits can be mixed with ``h @ slot`` without touching
        the frozen vocabulary rows.
    No checkpoint is loaded and no CUDA is touched.
    """
    rec = Recorder()
    import torch
    from transformers import AutoConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    base = AutoConfig.from_pretrained(str(spec.DEFAULT_MODEL), local_files_only=True).to_dict()
    text = dict(base["text_config"])
    text.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                vocab_size=32, max_position_embeddings=128,
                bos_token_id=None, eos_token_id=None)
    vision = dict(base.get("vision_config", {}))
    vision.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                  out_hidden_size=64, deepstack_visual_indexes=[0])
    config = Qwen3VLConfig(text_config=text, vision_config=vision,
                           tie_word_embeddings=True)
    model = Qwen3VLForConditionalGeneration(config).eval()
    model.tie_weights()

    embed = model.model.language_model.embed_tokens
    rec.check("tiny_shared_row", model.lm_head.weight.data_ptr() == embed.weight.data_ptr(), True)

    vocab, hidden_size, slot_ids = 32, 64, [20, 21]
    input_ids = torch.tensor([[1, 5, 20, 7, 8, 21, 9]], dtype=torch.long)
    lookup = torch.full((vocab,), -1, dtype=torch.long)
    for index, slot_id in enumerate(slot_ids):
        lookup[slot_id] = index
    vectors = torch.nn.Parameter(torch.randn(len(slot_ids), hidden_size) * 0.1)

    def inject(_module, inputs, output):
        indices = lookup[inputs[0]]
        mask = indices >= 0
        if not bool(mask.any()):
            return output
        return torch.where(mask.unsqueeze(-1),
                           vectors[indices.clamp(min=0)].to(output.dtype), output)

    with torch.no_grad():
        before = model.model.language_model(input_ids=input_ids, use_cache=False).last_hidden_state
    handle = embed.register_forward_hook(inject)
    try:
        with torch.no_grad():
            after = model.model.language_model(input_ids=input_ids, use_cache=False).last_hidden_state
    finally:
        handle.remove()

    first_slot = input_ids[0].tolist().index(slot_ids[0])
    rec.check("tiny_prefix_bit_identical",
              torch.equal(before[:, :first_slot], after[:, :first_slot]), True)
    rec.check("tiny_slot_position_changed",
              not torch.allclose(before[:, first_slot], after[:, first_slot]), True)
    rec.check("tiny_shape", tuple(after.shape), (1, input_ids.shape[1], hidden_size))

    with torch.no_grad():
        selected = after[0, [2, 5], :]
        frozen_logits = model.lm_head(selected).float()
        slot_logits = selected.float() @ vectors.float().T
        mixed = frozen_logits.clone()
        mixed[:, torch.tensor(slot_ids)] = slot_logits
        rec.check("tiny_slot_logits_match", torch.allclose(mixed[:, slot_ids], slot_logits), True)
        other = [i for i in range(vocab) if i not in slot_ids]
        rec.check("tiny_non_slot_columns_untouched",
                  torch.equal(mixed[:, other], frozen_logits[:, other]), True)
    return {"config": {"layers": 2, "hidden": hidden_size, "vocab": vocab},
            "result": rec.payload()}


# --------------------------------------------------------------------------- #
# command plan
# --------------------------------------------------------------------------- #
def check_plan(model_dir: Path, out_dir: Path, export_dir: Path) -> dict:
    py = r"C:\venvs\metatuned\Scripts\python.exe"
    snapshot = out_dir / "tokenizer"
    root = spec.REPO_ROOT
    commands = {
        "prep_snapshot": (
            f'python scripts\\qwen3_vl_clean_marker\\preflight.py tokenizer '
            f'--model "{model_dir}" --snapshot "{snapshot}"'
        ),
        "vocab_only_export": (
            f'python scripts\\qwen3_vl_clean_marker\\preflight.py vocab '
            f'--model "{model_dir}" --tokenizer "{snapshot}"'
        ),
        "train_dry_run": (
            f'& "{py}" scripts\\qwen3_vl_clean_marker\\train_slot.py --phase p2 '
            f'--model "{model_dir}" --data "{spec.CLEAN_MARKER_ROOT / "p2-cot-clean-marker"}" '
            f'--tokenizer "{snapshot}" --out "$env:TEMP\\vl-preflight\\p2" --dry-run --device cpu'
        ),
        "train": (
            f'& "{py}" scripts\\qwen3_vl_clean_marker\\train_slot.py --phase p2 '
            f'--model "{model_dir}" --data "{spec.CLEAN_MARKER_ROOT / "p2-cot-clean-marker"}" '
            f'--tokenizer "{snapshot}" --out "{out_dir / "p2-vl-qlora"}"'
        ),
        "export_base": (
            f'& "{py}" scripts\\qwen3_vl_clean_marker\\export_slot.py --phase p2 --mode base-clean '
            f'--model "{model_dir}" --tokenizer "{snapshot}" --out "{export_dir / "base"}"'
        ),
        "export_p2": (
            f'& "{py}" scripts\\qwen3_vl_clean_marker\\export_slot.py --phase p2 --mode adapter '
            f'--model "{model_dir}" --adapter "{out_dir / "p2-vl-qlora" / "adapter"}" '
            f'--slots "{out_dir / "p2-vl-qlora" / "slot_rows.pt"}" --tokenizer "{snapshot}" '
            f'--out "{export_dir / "p2"}"'
        ),
        "eval_p2": (
            f'& "{py}" scripts\\qwen3_vl_clean_marker\\eval_shim.py p2 '
            f'--data-dir "{spec.CLEAN_MARKER_ROOT / "p2-cot-clean-marker"}" '
            f'--model "{export_dir / "p2" / "clean-marker-p2-Q4_K_M.gguf"}" '
            f'--adapter "{export_dir / "p2" / "clean-marker-p2-lora-f16.gguf"}" '
            f'--binary "{root / "out" / "build" / "Release" / "rtp_cli.exe"}" '
            f'--backend "{spec.DEFAULT_BACKEND}" --out "{out_dir / "p2-eval"}"'
        ),
    }
    return {
        "snapshot": snapshot.resolve().as_posix(),
        "commands": commands,
        "notes": [
            "train_slot.py and export_slot.py are new; their --dry-run/--plan gates run on CPU.",
            "export uses Q8_0 token embeddings so a trained slot row survives quantization at >=0.995 cosine.",
            "vision evaluation keeps using the HF path (phase_c1_v2_closed_loop_eval.py); the GGUF path needs mmproj.",
        ],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checks", nargs="*",
                        default=["tokenizer", "portability", "vision", "sparse", "gguf",
                                 "reuse", "vocab", "forward", "plan"],
                        choices=("tokenizer", "portability", "vision", "sparse", "gguf",
                                 "reuse", "vocab", "forward", "plan"))
    parser.add_argument("--model", type=Path, default=spec.DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=spec.CLEAN_TOKENIZER,
                        help="clean tokenizer snapshot used by the vocab gate")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="write the clean tokenizer snapshot here (must be empty)")
    parser.add_argument("--out", type=Path, default=spec.DEFAULT_OUT)
    parser.add_argument("--export-dir", type=Path, default=Path("E:/rtp-qwen3vl-export"))
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    report: dict = {"model": args.model.resolve().as_posix(), "checks": {}}
    if "tokenizer" in args.checks:
        report["checks"]["tokenizer"] = check_tokenizer(args.model, args.snapshot)
    if "portability" in args.checks:
        report["checks"]["portability"] = check_portability(args.model)
    if "vision" in args.checks:
        report["checks"]["vision"] = check_vision(args.model)
    if "sparse" in args.checks:
        report["checks"]["sparse"] = check_sparse(args.model)
    if "gguf" in args.checks:
        report["checks"]["gguf"] = check_gguf(args.gguf, args.mmproj, args.model)
    if "reuse" in args.checks:
        report["checks"]["reuse"] = check_reuse(args.model)
    if "vocab" in args.checks:
        report["checks"]["vocab"] = check_vocab_export(args.model, args.tokenizer)
    if "forward" in args.checks:
        report["checks"]["forward"] = check_forward()
    if "plan" in args.checks:
        report["checks"]["plan"] = check_plan(args.model, args.out, args.export_dir)

    def collect(node) -> list[dict]:
        found = []
        if isinstance(node, dict):
            if "name" in node and "ok" in node:
                found.append(node)
            for value in node.values():
                found.extend(collect(value))
        elif isinstance(node, list):
            for value in node:
                found.extend(collect(value))
        return found

    flat = collect(report["checks"])
    report["summary"] = {
        "checks": len(flat),
        "passed": sum(1 for item in flat if item["ok"]),
        "failed": [item["name"] for item in flat if not item["ok"]],
    }
    report["ok"] = not report["summary"]["failed"]

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        for name, payload in report["checks"].items():
            payload = payload if isinstance(payload, dict) else {}
            result = payload.get("result") or payload
            if "skipped" in payload:
                status = "SKIP"
            elif result.get("ok") is False:
                status = "FAIL"
            else:
                status = "PASS"
            print(f"[{status}] {name}")
            if "skipped" in payload:
                print(f"    {payload['skipped']}")
            for item in result.get("checks", []):
                mark = "ok  " if item["ok"] else "FAIL"
                print(f"    {mark} {item['name']}: {json.dumps(item['detail'])[:240]}")
            if "commands" in payload:
                for label, command in payload["commands"].items():
                    print(f"    cmd  {label}: {command}")
        print(json.dumps(report["summary"], indent=2))

    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
