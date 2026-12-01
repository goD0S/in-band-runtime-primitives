"""CPU-only tests for the Qwen3-4B clean-marker reproduction.

The core tests use only the standard library and the frozen JSONL artifacts.
The optional tokenizer test loads the local Qwen3 tokenizer (no model weights,
no CUDA).  Run from the repository root:

    python -m unittest discover -s tests -p "test_qwen3_clean_marker.py" -v
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qwen3_clean_marker import audit, rerender, spec  # noqa: E402

BASE_MODEL = spec.DEFAULT_MODEL


class MarkerRegistryTests(unittest.TestCase):
    def test_ids_are_contiguous_and_free(self):
        self.assertEqual([m.id for m in spec.MARKERS], [151669, 151670, 151671, 151672])
        self.assertEqual(spec.HIDDEN_SIZE, 2560)
        self.assertEqual(spec.VOCAB_ROWS, 151936)
        self.assertEqual(len(set(m.spelling for m in spec.MARKERS)), 4)
        pattern = re.compile(r"^<\|rt_[a-z0-9]+_[0-9]{6}\|>$")
        for marker in spec.MARKERS:
            self.assertRegex(marker.spelling, pattern)
            self.assertIn(str(marker.id), marker.spelling)
            for legacy in marker.legacy_ids:
                self.assertLess(legacy, spec.FIRST_FREE_ID)
                self.assertNotIn(legacy, spec.MARKER_IDS)

    def test_text_map_is_total(self):
        self.assertEqual(len(spec.TEXT_MAP), 8)
        text = " ".join(spec.TEXT_MAP)
        rewritten = spec.normalize_marker_text(text)
        for legacy in spec.TEXT_MAP:
            self.assertNotIn(legacy, rewritten)
        for marker in spec.MARKERS:
            self.assertIn(marker.spelling, rewritten)

    def test_base_config(self):
        config_path = BASE_MODEL / "config.json"
        if not config_path.is_file():
            self.skipTest("base Qwen3 checkpoint is not present")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertTrue(config["tie_word_embeddings"])
        self.assertEqual(config["hidden_size"], spec.HIDDEN_SIZE)
        self.assertEqual(config["vocab_size"], spec.VOCAB_ROWS)

    def test_base_tokenizer_ends_at_151668(self):
        path = BASE_MODEL / "tokenizer.json"
        if not path.is_file():
            self.skipTest("base tokenizer is not present")
        payload = json.loads(path.read_text(encoding="utf-8"))
        added = payload["added_tokens"]
        self.assertEqual(max(int(item["id"]) for item in added), 151668)
        self.assertFalse(any(int(item["id"]) >= spec.FIRST_FREE_ID for item in added))


class RewriteTests(unittest.TestCase):
    def test_rewrite_only_changes_markers(self):
        row = {
            "id": "synthetic",
            "input_ids": [1, 151661, 2, 151659, 3, 151648],
            "labels": [-100, 151661, -100, 151659, -100, -100],
            "segments": [
                {"start": 0, "end": 1, "source": "prompt", "text": "A"},
                {"start": 1, "end": 2, "source": "sampled", "text": "<|fim_suffix|>"},
                {"start": 2, "end": 3, "source": "injected", "text": "=1\n"},
                {"start": 3, "end": 4, "source": "sampled", "text": "<|fim_prefix|>"},
                {"start": 4, "end": 5, "source": "prompt", "text": "B"},
                {"start": 5, "end": 6, "source": "prompt", "text": "<|box_start|>"},
            ],
        }
        new, stats = rerender.remap_row(row)
        self.assertEqual(new["input_ids"], [1, 151669, 2, 151672, 3, 151669])
        self.assertEqual(new["labels"], [-100, 151669, -100, 151672, -100, -100])
        self.assertEqual(stats["changed_tokens"], 3)
        self.assertEqual(new["segments"][1]["text"], "<|rt_clock_151669|>")
        self.assertEqual(new["segments"][3]["text"], "<|rt_rand5_151672|>")
        self.assertEqual(new["segments"][5]["text"], "<|rt_clock_151669|>")
        rerender.validate_pair(row, new)

    def test_rewrite_rejects_non_marker_change(self):
        old = {"id": "x", "input_ids": [1, 2], "labels": [-100, 2],
               "segments": [{"start": 0, "end": 2, "source": "prompt", "text": ""}]}
        bad = {"id": "x", "input_ids": [1, 3], "labels": [-100, 3],
               "segments": [{"start": 0, "end": 2, "source": "prompt", "text": ""}]}
        with self.assertRaises(AssertionError):
            rerender.validate_pair(old, bad)

    def test_rewrite_rejects_mask_change(self):
        row = {
            "id": "y", "input_ids": [151661, 5], "labels": [-100, 5],
            "segments": [{"start": 0, "end": 1, "source": "sampled", "text": "<|fim_suffix|>"},
                         {"start": 1, "end": 2, "source": "sampled", "text": "5"}],
        }
        with self.assertRaises(AssertionError):
            rerender.remap_row(row)


class ArtifactTests(unittest.TestCase):
    def test_offline_audit(self):
        if not (spec.DEFAULT_OUT / "markers.json").is_file():
            self.skipTest("clean-marker artifacts were not prepared")
        report = audit.audit_offline(spec.DEFAULT_OUT)
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["datasets"]), {"p1", "p2", "p3a", "p3v2"})

    def test_eval_prompts_match_rendered_rows(self):
        if not (spec.DEFAULT_OUT / "p1-atomic-clean-marker").is_dir():
            self.skipTest("clean-marker artifacts were not prepared")
        from qwen3_clean_marker import evaluate
        import random

        p1, _ = evaluate.patch_p1()
        rows = {row["id"]: row for row in rerender.read_jsonl(
            spec.DEFAULT_OUT / "p1-atomic-clean-marker" / "train-sft.jsonl")}
        for case in p1.make_train_cases(random.Random(p1.SEED))[:100]:
            prompt = rows[case["id"]]["segments"][0]["text"]
            self.assertEqual(p1.build_prompt(case), prompt)

        p2, _ = evaluate.patch_p2()
        rows = {row["id"]: row for row in rerender.read_jsonl(
            spec.DEFAULT_OUT / "p2-cot-clean-marker" / "train-sft.jsonl")}
        for case in p2.make_train_cases(random.Random(p2.SEED))[:100]:
            prompt = rows[case["id"]]["segments"][0]["text"]
            self.assertEqual(p2.build_prompt(case), prompt)


    def test_rendered_dataset_keeps_masks(self):
        directory = spec.DEFAULT_OUT / "p1-atomic-clean-marker"
        if not directory.is_dir():
            self.skipTest("clean-marker artifacts were not prepared")
        rows = rerender.read_jsonl(directory / "train-sft.jsonl")
        self.assertEqual(len(rows), 1024)
        for row in rows:
            for segment in row["segments"]:
                want = row["input_ids"][segment["start"]:segment["end"]] \
                    if segment["source"] == "sampled" else [-100] * (segment["end"] - segment["start"])
                self.assertEqual(row["labels"][segment["start"]:segment["end"]], want)


class TrainingPrimitiveTests(unittest.TestCase):
    def test_q8_0_slot_cosine_stays_high(self):
        try:
            import numpy as np
            from gguf import GGMLQuantizationType
            from gguf.quants import dequantize, quantize
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"gguf/numpy unavailable: {exc}")
        vectors = np.random.default_rng(7).normal(size=(2, spec.HIDDEN_SIZE)).astype(np.float32)
        quantized = quantize(vectors, GGMLQuantizationType.Q8_0)
        restored = dequantize(quantized[1:2], GGMLQuantizationType.Q8_0)[0]
        cosine = float(np.dot(vectors[1], restored) / (
            np.linalg.norm(vectors[1]) * np.linalg.norm(restored) + 1e-12))
        self.assertGreaterEqual(cosine, 0.995)

    def test_slot_write_does_not_change_other_block_hashes(self):
        import torch
        from qwen3_clean_marker import train
        weight = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
        ids = [2, 3]
        before = train._block_hashes(weight, ids)
        weight[2] = 99.0
        weight[3] = -7.0
        self.assertEqual(train._block_hashes(weight, ids), before)
        weight[1, 0] += 1.0
        self.assertNotEqual(train._block_hashes(weight, ids), before)

    def test_chunked_cosine_skips_slot_rows(self):
        import torch
        from qwen3_clean_marker import train
        weight = torch.eye(4)
        best = train._chunked_max_cosine(weight, {2: torch.tensor([0.0, 0.0, 1.0, 0.0])})
        self.assertEqual(best, 0.0)

    def test_load_and_validate_prepared_dataset(self):
        from qwen3_clean_marker import train
        directory = spec.DEFAULT_OUT / "p1-atomic-clean-marker"
        if not directory.is_dir():
            self.skipTest("clean-marker artifacts were not prepared")
        rows, digest, manifest = train.load_and_validate(
            directory / "train-sft.jsonl", directory / "dataset-manifest.json")
        self.assertEqual(len(rows), 1024)
        self.assertEqual(digest, manifest["sha256"]["train-sft.jsonl"])

    def test_resolve_device(self):
        from qwen3_clean_marker import train
        self.assertEqual(train.resolve_device("cuda:0", None), ("0", 0))
        self.assertEqual(train.resolve_device("cuda:1", None), ("1", 0))
        self.assertEqual(train.resolve_device("cuda:1", "0,1"), (None, 1))
        self.assertEqual(train.resolve_device("cpu", None), ("", "cpu"))
        with self.assertRaises(ValueError):
            train.resolve_device("cuda:-1", None)


class EntrypointTests(unittest.TestCase):
    """Guards the CPU-only CLI plumbing that a GPU run depends on."""

    def test_dry_run_frozen_schedule(self):
        import contextlib
        import io
        from qwen3_clean_marker import train
        directory = spec.DEFAULT_OUT / "p1-atomic-clean-marker"
        if not directory.is_dir() or not (spec.DEFAULT_OUT / "tokenizer").is_dir():
            self.skipTest("clean-marker artifacts were not prepared")
        buffer = io.StringIO()
        original = sys.argv
        try:
            sys.argv = [
                "train.py", "--phase", "p1", "--data", str(directory),
                "--tokenizer", str(spec.DEFAULT_OUT / "tokenizer"),
                "--out", str(spec.DEFAULT_OUT / "_dryrun_should_not_write"),
                "--dry-run", "--device", "cpu",
            ]
            with contextlib.redirect_stdout(buffer):
                train.main()
        finally:
            sys.argv = original
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["steps"], 128)
        self.assertEqual(payload["config"]["warmup_steps"], 8)
        self.assertEqual(payload["config"]["data_order"], "randperm(seed+epoch)")
        self.assertEqual(payload["config"]["learning_rate"], 0.0002)
        self.assertEqual(len(payload["config"]["slots"]), 4)

    def test_evaluate_does_not_forward_phase_token(self):
        from qwen3_clean_marker import evaluate
        seen = {}

        class FakeModule:
            @staticmethod
            def main():
                seen["argv"] = list(sys.argv)

        original_patch = evaluate.patch_p1
        original = sys.argv
        evaluate.patch_p1 = lambda: (None, FakeModule)
        try:
            sys.argv = ["evaluate.py", "p1", "--cases", "x", "--out", "y"]
            evaluate.main()
        finally:
            evaluate.patch_p1 = original_patch
            sys.argv = original
        self.assertEqual(seen["argv"], ["evaluate.py", "--cases", "x", "--out", "y"])

    def test_quantize_argv_options_before_positionals(self):
        from qwen3_clean_marker import export
        base = export.build_quantize_command(
            Path("llama-quantize.exe"), Path("in-f16.gguf"), Path("out-Q4_K_M.gguf"),
            "Q4_K_M", "Q8_0", "Q8_0")
        # b9460 reads everything after the ftype as nthreads.
        self.assertLess(base.index("--token-embedding-type"), len(base) - 3)
        self.assertLess(base.index("--output-tensor-type"), len(base) - 3)
        self.assertEqual(base[-3:], ["in-f16.gguf", "out-Q4_K_M.gguf", "Q4_K_M"])
        minimal = export.build_quantize_command(
            Path("llama-quantize.exe"), Path("in.gguf"), Path("out.gguf"), "Q4_K_M", "Q8_0")
        self.assertNotIn("--output-tensor-type", minimal)
        self.assertEqual(minimal[-3:], ["in.gguf", "out.gguf", "Q4_K_M"])

    def test_export_base_plan_needs_no_slots(self):
        import contextlib
        import io
        from qwen3_clean_marker import export
        snapshot = spec.DEFAULT_OUT / "tokenizer"
        if not snapshot.is_dir() or not BASE_MODEL.is_dir():
            self.skipTest("tokenizer/model snapshot is not present")
        buffer = io.StringIO()
        original = sys.argv
        try:
            sys.argv = [
                "export.py", "--phase", "p1", "--mode", "base",
                "--model", str(BASE_MODEL), "--tokenizer", str(snapshot),
                "--out", str(spec.DEFAULT_OUT / "_plan_should_not_write"), "--plan",
            ]
            with contextlib.redirect_stdout(buffer):
                export.main()
        finally:
            sys.argv = original
        plan = json.loads(buffer.getvalue())
        self.assertEqual(plan["config"]["slot_rows_written"], False)
        self.assertIsNone(plan["config"]["adapter"])
        self.assertTrue(plan["deploy_gguf"].endswith("clean-marker-base-Q4_K_M.gguf"))
        self.assertIsNone(plan["lora_gguf"])


class TokenizerTests(unittest.TestCase):
    def test_real_tokenizer_roundtrip(self):
        try:
            from transformers import AddedToken, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"transformers unavailable: {exc}")
        if not (BASE_MODEL / "tokenizer.json").is_file():
            self.skipTest("base tokenizer is not present")
        tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
        tokenizer.add_tokens(
            [AddedToken(m.spelling, special=True, normalized=False) for m in spec.MARKERS],
            special_tokens=True,
        )
        for marker in spec.MARKERS:
            self.assertEqual(tokenizer.encode(marker.spelling, add_special_tokens=False), [marker.id])
            self.assertEqual(tokenizer.decode([marker.id]), marker.spelling)


if __name__ == "__main__":
    unittest.main(verbosity=2)
