# Qwen3-VL-4B-Instruct dedicated clock slot (clean-marker) — CPU preflight

Scope of this package: prove, on CPU only, that the clean markers
**151669–151672** used by the text-only study can be installed on
`Qwen3-VL-4B-Instruct`, that the frozen Qwen3-4B data is reusable unchanged, and
that the existing b9460 toolchain can carry the slot rows and LoRA into GGUF.
No weights are loaded, no CUDA context is created, no GGUF is exported, and the
frozen `qwen3-4b*` / `qwen3-vl-4b*` artifacts and `paper/` are not modified.

## What is verified (run on 2026-12-01)

`python scripts\qwen3_vl_clean_marker\preflight.py` → **85/85 checks pass**.

| Check | Evidence |
|---|---|
| tokenizer | 151669 rows before, 151673 after; every one of the 151669 existing spellings keeps its id (`prefix_table_sha256` stable); 4 markers encode/decode to exactly 151669–151672 |
| portability | Qwen3-VL re-encodes P1 (188,184 tokens / 3,456 segments) and P2 (362,386 / 3,968) with **0 mismatched segments**; P3-v2 has no segment text, all 494,655 ids are in range with no legacy id left; `vocab.json`/`merges.txt` are byte-identical to `qwen3-4b-instruct-2507` |
| vision | template emits `<|vision_start|><|image_pad|><|vision_end|>`; 64×64 image → 64 `image_pad` (grid 1×16×16); `mm_token_type_ids` present; clean tokenizer swaps in without changing the vision span |
| sparse | no `lm_head` tensor, `tie_word_embeddings=true`, one shared 151936×2560 row; unused rows 151669/151670 are collinear (cos 1.0) and 151671/151672 collinear, cross-pair cos 0.9962, norms 0.3611/0.3583 |
| gguf | deployed Q4_K_M is `qwen3vl`, 151936 tokens, `token_embd` Q6_K, no `output.weight`; slot rows are `[PAD…]`/`UNUSED`; HF↔GGUF row cosine ≥ 0.99976 |
| vocab (real converter) | `convert_hf_to_gguf.py --vocab-only` on the clean tokenizer emits 151936 rows, markers at 151669–151672 typed **CONTROL**, `<|fim_suffix|>` still CONTROL at 151661, PAD→UNUSED after 151672 |
| forward | tiny `Qwen3VLForConditionalGeneration` run: shared row, hook injection, causal prefix bit-identical, `h @ v` slot logits, non-slot logits untouched |
| reuse | `AutoModelForCausalLM` has no `qwen3_vl`; gguf `QWEN3VL` maps the LM tensors; all **504** C1-v2 LoRA tensors map to `blk.*` names |

Golden visual check (separate command):

```powershell
python scripts\qwen3_vl_clean_marker\eval_shim.py c1v2-golden
```

Regenerates the 320 C1-v2 rows with clean markers and diffs the frozen arm:
identical row ids, identical codes/TTLs/elapsed/actions, **320/320 byte-identical
PNGs**, zero legacy literals left. That is the proof that the visual arm changes
only the clock token, not the data.

## Files

| File | Purpose |
|---|---|
| `spec.py` | dependency-free registry: slots, vision ids, tie/arch facts, portable datasets, block-guard geometry |
| `tokenizer_surgery.py` | installs the four markers into a copy, verifies prefix stability, saves/reloads a snapshot |
| `preflight.py` | the CPU audit above (`tokenizer portability vision sparse gguf reuse vocab forward plan`) |
| `train_slot.py` | Qwen3-VL QLoRA + FP32 slot rows, bit-exact native-row guard; `--dry-run` is CPU-only |
| `export_slot.py` | `base-clean` / `adapter` / `merged` GGUF export; `--plan` validates inputs and prints commands |
| `eval_shim.py` | re-points the frozen harnesses at 151669 in memory (no edits); `c1v2-golden` diffs the visual set |

## Why the reuse works

`Qwen3-VL-4B-Instruct` and `Qwen3-4B-Instruct-2507` share `vocab.json` and
`merges.txt` byte-for-byte and both end at 151668, so the clean marker ids,
spellings, and every re-rendered dataset (`artifacts/research/qwen3-4b-clean-marker/*`)
apply unchanged. `token_embd` already has 151936 rows, so adding four tokens does
**not** resize the embedding matrix; `add_tokens()` simply fills rows that the
release already pads.

What does change:

1. the model class (`Qwen3VLForConditionalGeneration`; no `AutoModelForCausalLM`
   mapping), the decoder path `model.model.language_model`, and the embedding at
   `model.model.language_model.embed_tokens`;
2. LoRA target selection must exclude `visual` explicitly;
3. export and evaluation need the Qwen3-VL processor/mmproj, not the text-only path.

## Commands

```powershell
$Root = "F:\AI\metatuned\runtime-primitives-poc"
$Py   = "C:\venvs\metatuned\Scripts\python.exe"   # torch cu128 / transformers / peft / bnb / gguf
$Base = "F:\AI\metatuned\qwen3-vl-4b-instruct"
$Snap = "$Root\artifacts\research\qwen3-vl-4b\clean-marker\tokenizer"
$Data = "$Root\artifacts\research\qwen3-4b-clean-marker"   # read-only, reused as-is
$Exp  = "E:\rtp-qwen3vl-export"                            # F: cannot hold ~20 GiB/export

# 0. CPU gates (no weights)
python scripts\qwen3_vl_clean_marker\preflight.py --snapshot $Snap --json "$Root\artifacts\research\qwen3-vl-4b\clean-marker\preflight.json"
python scripts\qwen3_vl_clean_marker\eval_shim.py c1v2-golden
& $Py scripts\qwen3_vl_clean_marker\train_slot.py --phase p2 --model $Base `
  --data "$Data\p2-cot-clean-marker" --tokenizer $Snap `
  --out "$env:TEMP\vl-preflight\p2" --dry-run --device cpu

# 1. matched base arm (copies shards, no HF load) then per-phase adapter export
& $Py scripts\qwen3_vl_clean_marker\export_slot.py --phase p2 --mode base-clean `
  --model $Base --tokenizer $Snap --out "$Exp\base"

& $Py scripts\qwen3_vl_clean_marker\train_slot.py --phase p2 --model $Base `
  --data "$Data\p2-cot-clean-marker" --tokenizer $Snap `
  --out "$Root\artifacts\research\qwen3-vl-4b\clean-marker\p2-vl-qlora"

& $Py scripts\qwen3_vl_clean_marker\export_slot.py --phase p2 --mode adapter `
  --model $Base --adapter "$Root\artifacts\research\qwen3-vl-4b\clean-marker\p2-vl-qlora\adapter" `
  --slots "$Root\artifacts\research\qwen3-vl-4b\clean-marker\p2-vl-qlora\slot_rows.pt" `
  --tokenizer $Snap --out "$Exp\p2"

# 2. evaluation: the shim patches the frozen harness constants in memory
& $Py scripts\qwen3_vl_clean_marker\eval_shim.py p2 `
  --data-dir "$Data\p2-cot-clean-marker" `
  --model "$Exp\p2\clean-marker-p2-Q4_K_M.gguf" `
  --adapter "$Exp\p2\clean-marker-p2-lora-f16.gguf" `
  --binary "$Root\out\build\Release\rtp_cli.exe" --backend "F:\llamacpp" `
  --out "$Root\artifacts\research\qwen3-vl-4b\clean-marker\p2-eval"
```

`rtp_cli` already accepts `--atomic-clock-id 151669` (and rand3/4/5), so no C++
change is needed for the text arms.

## Gaps / risks (not covered by this dispatch)

1. **No GPU run.** `train_slot.py` and `export_slot.py` are written and their
   `--dry-run` / `--plan` gates pass, but the actual QLoRA step and the 20 GiB
   export are unexecuted. Expect ~4–6 GiB VRAM (C1-v2 measured 4.17 GiB) and two
   bf16 copies plus the F16 GGUF during export.
2. **Staged-embedding save cost.** `adapter`/`merged` export loads the full 8.9 GB
   checkpoint and re-saves it because one embedding row block changes. A shard-
   level patcher could avoid the extra copy; not implemented.
3. **Tokenizer snapshot provenance.** The Qwen3-VL snapshot is functionally
   identical to the text-only one (`token table identical`), but its
   `tokenizer.json` is a different file (11.4 MB vs 7.0 MB, different backend
   metadata). Keep one snapshot per arm to avoid silent drift.
4. **Slot init scale.** `train_slot.py` keeps the text-only study's init
   (`unit-randn × 0.85`), while the checkpoint's unused rows are ~0.36 in norm.
   That is deliberate for comparability; record it if the base arm is compared
   against a differently initialised slot.
5. **`p3-v2` has no segment text**, so its portability evidence is row/token-id
   based (no re-encode spans).
6. **Base-arm semantics.** In the pristine Qwen3-VL checkpoint the four unused
   rows are near-collinear (two exact pairs, cross-pair cos 0.9962), so the
   "clean base" control cannot distinguish the four markers before training.
   This is a property of the release, not of the export.
7. **`llama-tokenize` round-trip** is only exercised inside a real export (the
   vocab-only GGUF has no tensor data). The converter token table itself is
   verified by the `vocab` gate.
