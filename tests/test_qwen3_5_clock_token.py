"""CPU-only tests for the Qwen3.5-4B clock-token (248077) migration.

Core tests use the standard library only and a stub tokenizer, so they run
without the Qwen3.5 checkpoint.  The artifact test loads the local Qwen3.5
tokenizer snapshot (no weights, no CUDA) and re-runs the full read-only audit.

    python -m unittest discover -s tests -p "test_qwen3_5_clock_token.py" -v
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qwen3_5_clock_token import migrate, spec, verify  # noqa: E402


class CharTokenizer:
    """Deterministic per-character stub with the two methods the migrator uses."""

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def synthetic_row(clock_source: str = "sampled") -> dict:
    segments = [
        {"source": "prompt", "text": "Call <|fim_suffix|> then answer.\n"},
        {"source": clock_source, "text": "<|fim_suffix|>"},
        {"source": "injected", "text": "=765\n"},
        {"source": "sampled", "text": "ACTION READY"},
    ]
    ids: list[int] = []
    labels: list[int] = []
    for segment in segments:
        encoded = [ord(c) for c in segment["text"]]
        segment["start"] = len(ids)
        segment["end"] = len(ids) + len(encoded)
        ids.extend(encoded)
        labels.extend(encoded if segment["source"] == "sampled" else [-100] * len(encoded))
    return {"id": "synthetic-0", "kind": "cot_clock", "input_ids": ids,
            "labels": labels, "segments": segments}


class SpecTests(unittest.TestCase):
    def test_clock_row_is_free_and_fits_the_embedding(self):
        self.assertEqual(spec.CLOCK_ID, 248077)
        self.assertEqual(spec.TOKENIZER_ROWS, 248077)
        self.assertEqual(spec.CLOCK_SPELLING, "<|rtp_clock|>")
        self.assertEqual(spec.LEGACY_CLOCK_ID, 151661)
        self.assertEqual(spec.LEGACY_CLOCK_TEXT, "<|fim_suffix|>")
        self.assertLessEqual(spec.CLOCK_ID + 1, spec.VOCAB_ROWS)
        self.assertNotIn(spec.CLOCK_ID, [value for _, value in spec.NATIVE_TOKENS])

    def test_native_fim_tokens_do_not_collide(self):
        native = dict(spec.NATIVE_TOKENS)
        self.assertEqual(native["<|fim_suffix|>"], 248062)
        self.assertNotIn(spec.CLOCK_ID, native.values())

    def test_rewrite_replaces_only_the_clock_literal(self):
        text = "a <|fim_suffix|> b <|fim_suffix|>"
        rewritten, count = spec.rewrite_marker_text(text)
        self.assertEqual(count, 2)
        self.assertEqual(rewritten.count(spec.CLOCK_SPELLING), 2)
        self.assertNotIn(spec.LEGACY_CLOCK_TEXT, rewritten)
        self.assertEqual(
            rewritten.replace(spec.CLOCK_SPELLING, spec.LEGACY_CLOCK_TEXT), text)

    def test_rewrite_rejects_foreign_control_tokens(self):
        with self.assertRaises(AssertionError):
            spec.rewrite_marker_text("oops <|fim_prefix|>")


class RowTests(unittest.TestCase):
    def test_mask_and_text_are_preserved(self):
        row = synthetic_row()
        new_row, stats = migrate.build_row(row, CharTokenizer())
        self.assertEqual(stats["marker_literals"], 2)
        self.assertEqual(stats["marker_by_source"], {"prompt": 1, "sampled": 1})
        self.assertEqual(new_row["id"], row["id"])
        self.assertEqual([s["source"] for s in new_row["segments"]],
                         [s["source"] for s in row["segments"]])
        for old_seg, new_seg in zip(row["segments"], new_row["segments"]):
            restored = new_seg["text"].replace(spec.CLOCK_SPELLING, spec.LEGACY_CLOCK_TEXT)
            self.assertEqual(restored, old_seg["text"])
            span = new_row["input_ids"][new_seg["start"]:new_seg["end"]]
            self.assertEqual(
                new_row["labels"][new_seg["start"]:new_seg["end"]],
                span if new_seg["source"] == "sampled" else [-100] * len(span))
        marker_delta = sum(
            segment["text"].count(spec.LEGACY_CLOCK_TEXT)
            * (len(spec.CLOCK_SPELLING) - len(spec.LEGACY_CLOCK_TEXT))
            for segment in row["segments"] if segment["source"] == "sampled")
        self.assertEqual(sum(1 for x in new_row["labels"] if x != -100),
                         sum(1 for x in row["labels"] if x != -100) + marker_delta)

    def test_clock_token_inside_injected_span_is_rejected(self):
        row = synthetic_row(clock_source="injected")
        # Source audit must refuse a clock token in a host-injected span.
        with self.assertRaises(AssertionError):
            migrate.audit_source_row({
                "id": "bad", "kind": "cot_clock",
                "input_ids": [151661], "labels": [-100],
                "segments": [{"start": 0, "end": 1, "source": "injected",
                              "text": "<|fim_suffix|>"}],
            })

    def test_mask_mismatch_in_source_is_rejected(self):
        row = synthetic_row()
        row["labels"][0] = row["input_ids"][0]
        with self.assertRaises(AssertionError):
            migrate.build_row(row, CharTokenizer())


class ArtifactTests(unittest.TestCase):
    def test_migrated_artifacts_verify_read_only(self):
        if not (spec.DEFAULT_OUT / "migration-report.json").is_file():
            self.skipTest("Qwen3.5 clock-token migration has not been run")
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers is not installed")
        result = verify.verify(spec.DEFAULT_OUT, spec.SOURCE_DATASET)
        self.assertTrue(result["ok"])
        self.assertEqual(result["dataset"]["rows"], 1024)
        self.assertEqual(result["dataset"]["clock_in_sampled_tokens"], 640)
        self.assertEqual(result["dataset"]["clock_in_prompt_tokens"], 1024)
        self.assertEqual(result["dataset"]["clock_in_injected_tokens"], 0)
        manifest = json.loads((spec.DEFAULT_OUT / "dataset-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["clock_token"]["id"], spec.CLOCK_ID)


if __name__ == "__main__":
    unittest.main()
