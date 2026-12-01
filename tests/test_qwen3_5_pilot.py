"""CPU-only tests for the Qwen3.5-4B clock-row pilot.

These tests never load the 9 GiB checkpoint and never use CUDA.  They validate
the migrated data, the text-only staging plan, the shared FP32 slot math, and
the Q8_0/Q6_K table-selection logic.  The real release index is read only for
its tensor names and config.

    python -m unittest discover -s tests -p "test_qwen3_5_pilot.py" -v
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qwen3_5_clock_token import gguf_checks, pilot_checks, spec, text_model, train  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - torch is present in the pilot env
    torch = None


class DataTests(unittest.TestCase):
    def test_migrated_data_validates(self):
        rows, digest, manifest = train.load_and_validate(spec.DEFAULT_OUT)
        self.assertEqual(len(rows), 1024)
        self.assertEqual(digest, manifest["sha256"]["train-sft.jsonl"])
        self.assertEqual(manifest["train_by_kind"],
                         {"cot_clock": 640, "auto_clock": 192, "direct_evidence": 192})
        self.assertEqual(max(len(row["input_ids"]) for row in rows), 419)
        self.assertEqual(sum(spec.CLOCK_ID in row["labels"] for row in rows), 640)

    def test_plan_steps(self):
        self.assertEqual(train.plan_steps(1024, 1, 8, 0)["steps"], 128)
        self.assertEqual(train.plan_steps(1024, 1, 8, 32)["steps"], 4)
        self.assertEqual(train.plan_steps(1024, 2, 8, 0)["warmup_steps"], 25)


@unittest.skipIf(torch is None, "torch is required for slot math")
class SlotTests(unittest.TestCase):
    def test_initial_vector_is_deterministic_and_fp32(self):
        first = train.slot_initial_vector(261126)
        second = train.slot_initial_vector(261126)
        other = train.slot_initial_vector(261127)
        self.assertEqual(first.dtype, torch.float32)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))
        self.assertAlmostEqual(float(first.norm().item()), 0.85, places=6)

    def test_shared_input_output_row_math(self):
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        vector = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
        frozen = torch.arange(10, dtype=torch.float32).reshape(2, 5)
        row_logits = train.slot_logits(hidden, vector)
        combined = train.apply_slot_logits(frozen, row_logits, 4)
        self.assertTrue(torch.equal(combined[:, :4], frozen[:, :4]))
        self.assertTrue(torch.equal(combined[:, 4], torch.tensor([2.0, 3.0])))

    def test_slot_vector_receives_gradient(self):
        hidden = torch.randn(3, 4)
        vector = torch.randn(1, 4, requires_grad=True)
        train.slot_logits(hidden, vector).sum().backward()
        self.assertIsNotNone(vector.grad)
        self.assertGreater(float(vector.grad.abs().sum()), 0.0)

    def test_block_hashes_ignore_only_the_slot_row(self):
        weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        before = train.block_hashes(weight, 2)
        weight[2] = torch.tensor([99.0, 99.0])
        self.assertEqual(before, train.block_hashes(weight, 2))
        weight[1] = torch.tensor([-1.0, -1.0])
        self.assertNotEqual(before, train.block_hashes(weight, 2))


class TextPlanTests(unittest.TestCase):
    @unittest.skipIf(not (spec.DEFAULT_MODEL / "config.json").is_file(),
                     "Qwen3.5-4B release is not present")
    def test_text_config_is_text_only(self):
        config = text_model.read_json(spec.DEFAULT_MODEL / "config.json")
        text = text_model.text_config_payload(config)
        self.assertEqual(text["architectures"], [spec.TEXT_ARCH])
        self.assertEqual(text["model_type"], spec.TEXT_MODEL_TYPE)
        self.assertTrue(text["tie_word_embeddings"])
        self.assertEqual(text["mtp_num_hidden_layers"], 0)
        self.assertEqual(text["vocab_size"], spec.VOCAB_ROWS)
        self.assertEqual(text["hidden_size"], spec.HIDDEN_SIZE)
        for key in ("vision_config", "image_token_id", "video_token_id"):
            self.assertNotIn(key, text)

    @unittest.skipIf(not (spec.DEFAULT_MODEL / "model.safetensors.index.json").is_file(),
                     "Qwen3.5-4B release index is not present")
    def test_release_tensor_plan_drops_vision_and_mtp(self):
        plan = text_model.tensor_plan(spec.DEFAULT_MODEL)
        self.assertEqual(plan["tensor_count"], 426)
        self.assertEqual(plan["skipped"], {"vision": 297, "mtp": 15, "tied_lm_head": 0})
        self.assertEqual(plan["embedding_shape"], [spec.VOCAB_ROWS, spec.HIDDEN_SIZE])
        keys = [key for shard in plan["shards"] for key in shard["keys"]]
        self.assertIn("model.embed_tokens.weight", keys)
        self.assertIn("model.norm.weight", keys)
        self.assertIn("model.layers.31.self_attn.q_proj.weight", keys)
        self.assertFalse(any(key.startswith("model.visual.") for key in keys))
        self.assertFalse(any(key.startswith("mtp.") for key in keys))
        self.assertFalse(any(key == "lm_head.weight" for key in keys))

    @unittest.skipIf(not (spec.DEFAULT_MODEL / "config.json").is_file(),
                     "Qwen3.5-4B release is not present")
    def test_validate_rejects_the_multimodal_release(self):
        with self.assertRaises(ValueError):
            text_model.validate_text_checkpoint(spec.DEFAULT_MODEL)

    @unittest.skipIf(not (spec.DEFAULT_MODEL / "config.json").is_file(),
                     "Qwen3.5-4B release is not present")
    def test_validate_accepts_a_planned_text_index(self):
        plan = text_model.tensor_plan(spec.DEFAULT_MODEL)
        with tempfile.TemporaryDirectory(prefix="qwen35-text-") as temporary:
            directory = Path(temporary)
            text_model.write_json(directory / "config.json", plan["text_config"])
            weight_map = {}
            for shard in plan["shards"]:
                for target in shard["keys"]:
                    weight_map[target] = shard["source"]
            text_model.write_json(directory / "model.safetensors.index.json", {
                "metadata": {"total_size": 0}, "weight_map": weight_map})
            for item in (spec.DEFAULT_OUT / "tokenizer").iterdir():
                if item.is_file():
                    shutil.copy2(item, directory / item.name)
            summary = text_model.validate_text_checkpoint(directory)
            self.assertEqual(summary["tensor_count"], 426)
            self.assertEqual(summary["full_attention_layers"], spec.FULL_ATTENTION_LAYERS)
            self.assertEqual(summary["linear_attention_layers"],
                             spec.NUM_HIDDEN_LAYERS - spec.FULL_ATTENTION_LAYERS)
            self.assertEqual(summary["clock_id"], spec.CLOCK_ID)


class StageTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is required to write fake safetensors")
    @unittest.skipIf(not (spec.DEFAULT_MODEL / "config.json").is_file(),
                     "Qwen3.5-4B release is not present")
    def test_stage_copies_only_the_planned_text_keys(self):
        from safetensors.torch import save_file
        config = text_model.read_json(spec.DEFAULT_MODEL / "config.json")
        with tempfile.TemporaryDirectory(prefix="qwen35-stage-src-") as source_tmp, \
                tempfile.TemporaryDirectory(prefix="qwen35-stage-out-") as out_tmp:
            source = Path(source_tmp)
            text_model.write_json(source / "config.json", config)
            keys = ["model.language_model.embed_tokens.weight",
                    "model.language_model.norm.weight",
                    "model.language_model.layers.0.mlp.down_proj.weight"]
            for index in range(spec.NUM_HIDDEN_LAYERS):
                keys += [f"model.language_model.layers.{index}.input_layernorm.weight",
                         f"model.language_model.layers.{index}.post_attention_layernorm.weight"]
            keys += ["model.visual.patch_embed.proj.weight", "mtp.norm.weight"]
            tensors = {name: torch.zeros(2, dtype=torch.bfloat16) for name in keys}
            save_file(tensors, str(source / "model.safetensors"))
            text_model.write_json(source / "model.safetensors.index.json", {
                "metadata": {"total_size": 2 * len(keys)},
                "weight_map": {name: "model.safetensors" for name in keys},
            })
            manifest = text_model.stage_text_checkpoint(
                source, Path(out_tmp) / "text-base", spec.DEFAULT_OUT / "tokenizer")
            self.assertEqual(manifest["skipped"], {"vision": 1, "mtp": 1, "tied_lm_head": 0})
            self.assertEqual(manifest["tensor_count"], 67)
            index = text_model.read_json(Path(out_tmp) / "text-base" / "model.safetensors.index.json")
            self.assertIn("model.embed_tokens.weight", index["weight_map"])
            self.assertNotIn("model.visual.patch_embed.proj.weight", index["weight_map"])
            self.assertEqual(manifest["validation"]["clock_id"], spec.CLOCK_ID)


class HarnessTests(unittest.TestCase):
    def test_patch_uses_clock_row_and_text_only_chat(self):
        data, evaluation = pilot_checks.patch_harness()
        self.assertEqual(data.CLOCK_ID, spec.CLOCK_ID)
        self.assertEqual(evaluation.CLOCK_ID, spec.CLOCK_ID)
        self.assertIn(spec.CLOCK_SPELLING, data.SYSTEM)
        self.assertNotIn("<|box_start|>", data.SYSTEM)
        prompt = pilot_checks.qwen35_chat(data.SYSTEM, "user")
        self.assertNotIn("<think>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_table_selection_prefers_q8_and_falls_back(self):
        q8_bad = {"expected_type": "Q8_0", "ok": False, "failures": ["cosine"],
                  "slot_row_cosine": 0.9, "tied": True}
        q6_good = {"expected_type": "Q6_K", "ok": True, "failures": [],
                   "slot_row_cosine": 0.997, "tied": True}
        self.assertEqual(gguf_checks.choose_table([q8_bad, q6_good])["selected"], "Q6_K")
        q8_good = dict(q8_bad, ok=True, failures=[], slot_row_cosine=0.999)
        self.assertEqual(gguf_checks.choose_table([q8_good, q6_good])["selected"], "Q8_0")
        self.assertIsNone(gguf_checks.choose_table([q8_bad])["selected"])


if __name__ == "__main__":
    unittest.main()
