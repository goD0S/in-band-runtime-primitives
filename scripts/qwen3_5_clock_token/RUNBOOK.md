# Qwen3.5-4B clock-row QLoRA pilot runbook (offline prep → WSL2 GPU Stage 1)

This is the operating contract for the P2-CoT-v2 clock-token pilot on
Qwen3.5-4B. The data under
`artifacts/research/qwen3.5-4b/p2-cot-v2-clock-token/` is already migrated and
verified. This dispatch implements the trainer, text-only loader, exporter,
GGUF checks, and matched evaluation; it does **not** start WSL, train, infer,
install packages, edit other workflows, or touch `paper/`. WSL2 Stage 1 owns
the GPU.

The pilot keeps the tied embedding table frozen, trains LoRA plus one FP32
vector for row **248077** (`<|rtp_clock|>`), and uses that same vector for both
input embeddings and output logits. The base is 4-bit NF4; forward is text-only.

## 1. CPU-only preflight (run now, no GPU, no weights)

From `F:\AI\metatuned\runtime-primitives-poc`, set the paths once per
PowerShell session:

```powershell
$Root   = "F:\AI\metatuned\runtime-primitives-poc"
$Data   = "$Root\artifacts\research\qwen3.5-4b\p2-cot-v2-clock-token"
$Pilot  = "$Root\artifacts\research\qwen3.5-4b\p2-cot-v2-pilot"
$Base   = "F:\AI\metatuned\qwen3.5-4b"
$Cli    = "$Root\out\build\Release\rtp_cli.exe"
$Backend= "F:\llamacpp"
```

```powershell
python -m unittest discover -s tests -p "test_qwen3_5_clock_token.py" -v
python -m unittest discover -s tests -p "test_qwen3_5_pilot.py" -v
python scripts\qwen3_5_clock_token\verify.py

# Validates the migrated data, hashes, masks, 1024/640 clock accounting,
# and prints the exact 128-step plan without importing torch.
python scripts\qwen3_5_clock_token\train.py --dry-run --data $Data

# Reads only config.json + model.safetensors.index.json (no tensors).
python scripts\qwen3_5_clock_token\text_model.py plan --model $Base
```

Expected: 1,024 rows, `max_train_tokens=419`, 640 supervised clock tokens,
1,024 prompt clock mentions, 128 optimizer steps at accumulation 8, 426 text
tensors after dropping 297 vision and 15 MTP tensors.

## 2. Stage the text-only checkpoint (CPU, once)

The release directory is a multimodal `Qwen3_5ForConditionalGeneration`.
Stage its `text_config` as a standalone `Qwen3_5ForCausalLM`; the source is
never modified.

```powershell
python scripts\qwen3_5_clock_token\text_model.py stage `
  --model $Base `
  --tokenizer "$Data\tokenizer" `
  --out "$Pilot\text-base"

python scripts\qwen3_5_clock_token\text_model.py validate --model "$Pilot\text-base"
```

This copies token tensors byte-for-byte (no dtype change), skips `model.visual.*`
and `mtp.*`, sets `mtp_num_hidden_layers=0`, and copies the verified clock
tokenizer. Disk: about 9 GiB for the staged text checkpoint; leave ~30 GiB free
for staging, the F16 GGUF, and both quantized variants, plus ~20 GiB free RAM
for the CPU export path.

## 3. Train (WSL2 GPU Stage 1 only)

One Python environment with CUDA torch, `transformers>=5.14`, `peft`,
`bitsandbytes`, `accelerate`, `safetensors`, and `gguf`. Check first:

```bash
ROOT=/mnt/f/AI/metatuned/runtime-primitives-poc
DATA="$ROOT/artifacts/research/qwen3.5-4b/p2-cot-v2-clock-token"
PILOT="$ROOT/artifacts/research/qwen3.5-4b/p2-cot-v2-pilot"

python -c "import torch,transformers,peft,bitsandbytes; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__, bitsandbytes.__version__)"
```

Actual run (1024 rows, 1 epoch, 128 steps, NF4 base + LoRA + FP32 row 248077):

```bash
cd "$ROOT"
python scripts/qwen3_5_clock_token/train.py \
  --model "$PILOT/text-base" \
  --data "$DATA" \
  --out "$PILOT/qwen3.5-4b-p2-clock-qlora" \
  --device cuda:0 \
  --epochs 1 --lr 2e-4 --slot-lr 5e-3 --grad-accum 8 \
  --seed 261126
```

For a short pilot, add `--limit 64` (8 steps) before the full run; the limit is
recorded in `training-config.json`.

Qwen3.5 alternates 24 GatedDeltaNet layers with 8 full-attention layers. If
`flash-linear-attention`/`causal-conv1d` are absent, the text model falls back to
pure PyTorch; record the measured `tokens_per_s` and do not compare it directly
with Qwen3 GQA timings.

What to inspect in `training-summary.json`:

- `steps=128`, finite `final_loss`, `loss_log[*].tokens_s`;
- `peak_vram_gib`, `peak_host_rss_gib`, `tokens_per_s`,
  `supervised_tokens_per_s`;
- `slot.dtype="float32"`, `slot.shared_input_output=true`, `slot.norm`,
  `slot.row_sha256`, `slot.max_cos_vs_vocab`;
- `native_rows_outside_slot_block_bit_exact=true`;
- `tied_embed_lm_head=true`, `text_only_forward=true`,
  `vision_tower_loaded=false`;
- `determinism` block and `checkpoint-sha256.json`.

Determinism check (second output directory, same command with
`--out "$Pilot/qwen3.5-4b-p2-clock-qlora-rerun"`):

```powershell
$a = (Get-Content "$Pilot\qwen3.5-4b-p2-clock-qlora\checkpoint-sha256.json" -Raw | ConvertFrom-Json).files
$b = (Get-Content "$Pilot\qwen3.5-4b-p2-clock-qlora-rerun\checkpoint-sha256.json" -Raw | ConvertFrom-Json).files
Compare-Object ($a.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) `
               ($b.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" })
```

The slot init hash and data order must match. bitsandbytes NF4 kernels may not
be bitwise reproducible; compare `checkpoint-sha256.json` before claiming
bitwise parity.

## 4. Export (CPU or GPU worker; adapter layout)

Primary table type is **Q8_0**; **Q6_K** is the memory-pressure fallback. Both
keep the table tied (no `output.weight`) and are checked by dequantizing row
248077.

Both variants in one command:

```powershell
python scripts\qwen3_5_clock_token\export.py `
  --model "$Pilot\text-base" `
  --adapter "$Pilot\qwen3.5-4b-p2-clock-qlora\adapter" `
  --slots "$Pilot\qwen3.5-4b-p2-clock-qlora\slot_rows.pt" `
  --tokenizer "$Data\tokenizer" `
  --out "$Pilot\export" `
  --quant Q4_K_M `
  --embed-types Q8_0 Q6_K
```

Q8_0 only (primary):

```powershell
python scripts\qwen3_5_clock_token\export.py `
  --model "$Pilot\text-base" `
  --adapter "$Pilot\qwen3.5-4b-p2-clock-qlora\adapter" `
  --slots "$Pilot\qwen3.5-4b-p2-clock-qlora\slot_rows.pt" `
  --tokenizer "$Data\tokenizer" `
  --out "$Pilot\export-q8" --quant Q4_K_M --embed-types Q8_0
```

Q6_K only (fallback):

```powershell
python scripts\qwen3_5_clock_token\export.py `
  --model "$Pilot\text-base" `
  --adapter "$Pilot\qwen3.5-4b-p2-clock-qlora\adapter" `
  --slots "$Pilot\qwen3.5-4b-p2-clock-qlora\slot_rows.pt" `
  --tokenizer "$Data\tokenizer" `
  --out "$Pilot\export-q6" --quant Q4_K_M --embed-types Q6_K
```

Outputs in `$Pilot\export`:

- `qwen3.5-4b-p2-clock-Q4_K_M-Q8_0.gguf` (primary deploy base)
- `qwen3.5-4b-p2-clock-Q4_K_M-Q6_K.gguf` (fallback deploy base)
- `qwen3.5-4b-p2-clock-lora-f16.gguf` (PEFT adapter)
- `export-manifest.json` with `table_selection`, slot cosine, and tied checks.

Raw llama.cpp equivalent (if the exporter is unavailable). The token table must
be selected with `--token-embedding-type`; do **not** pass
`--output-tensor-type`, which would create a separate untied output tensor.

```powershell
$Stage = "$Pilot\export\base-slot"
python vendor\llama.cpp-b9460\convert_hf_to_gguf.py $Stage `
  --outfile "$Pilot\export\qwen3.5-4b-p2-clock-f16.gguf" --outtype f16

F:\llamacpp\llama-quantize.exe "$Pilot\export\qwen3.5-4b-p2-clock-f16.gguf" `
  "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q8_0.gguf" Q4_K_M `
  --token-embedding-type Q8_0

F:\llamacpp\llama-quantize.exe "$Pilot\export\qwen3.5-4b-p2-clock-f16.gguf" `
  "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q6_K.gguf" Q4_K_M `
  --token-embedding-type Q6_K
```

Pristine base control (same tokenizer and table type, no trained slot row):

```powershell
New-Item -ItemType Directory -Force "$Pilot\pristine" | Out-Null
python vendor\llama.cpp-b9460\convert_hf_to_gguf.py "$Pilot\text-base" `
  --outfile "$Pilot\pristine\qwen3.5-4b-p2-pristine-f16.gguf" --outtype f16
F:\llamacpp\llama-quantize.exe "$Pilot\pristine\qwen3.5-4b-p2-pristine-f16.gguf" `
  "$Pilot\pristine\qwen3.5-4b-p2-pristine-Q8_0.gguf" Q4_K_M `
  --token-embedding-type Q8_0
```

If `table_selection.selected` is Q6_K, build the pristine control with
`--token-embedding-type Q6_K` and a matching filename; never compare a Q6_K
trained table against a Q8_0 base.

## 5. Verification

### 5.1 Tied table and clock row

```powershell
python scripts\qwen3_5_clock_token\gguf_checks.py check `
  --model "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q8_0.gguf" `
  --slots "$Pilot\qwen3.5-4b-p2-clock-qlora\slot_rows.pt" `
  --expect-type Q8_0 --tokenize F:\llamacpp\llama-tokenize.exe `
  --out "$Pilot\export\check-q8.json"

python scripts\qwen3_5_clock_token\gguf_checks.py check `
  --model "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q6_K.gguf" `
  --slots "$Pilot\qwen3.5-4b-p2-clock-qlora\slot_rows.pt" `
  --expect-type Q6_K --tokenize F:\llamacpp\llama-tokenize.exe `
  --out "$Pilot\export\check-q6.json"

python scripts\qwen3_5_clock_token\gguf_checks.py choose `
  --q8 "$Pilot\export\check-q8.json" `
  --q6 "$Pilot\export\check-q6.json" `
  --out "$Pilot\export\table-selection.json"
```

Hard requirements: `output.weight` absent; `token_embd.weight` is the requested
type; token 248077 is `<|rtp_clock|>`; `llama-tokenize` round-trips to `[248077]`;
row cosine ≥ **0.995** for Q8_0 and ≥ **0.990** for Q6_K. Q6_K is selected only
if Q8_0 is absent or fails. A Q6_K selection is a documented fallback, not the
primary result.

### 5.2 Sampled trigger smoke

```powershell
python scripts\qwen3_5_clock_token\pilot_checks.py trigger `
  --model "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q8_0.gguf" `
  --adapter "$Pilot\export\qwen3.5-4b-p2-clock-lora-f16.gguf" `
  --binary out\build\Release\rtp_cli.exe --backend F:\llamacpp `
  --out "$Pilot\eval\trigger.json"
```

Requires one real `calls[0].trigger_token_id == 248077`, no `151661`, no
`248062`.

### 5.3 Matched capability/trigger checks (80 held-out cases)

Run the same cases, seeds, budgets, hidden stalls, and prompt wrapper against
the pristine base and the trained slot-base + LoRA. Use the same table type for
both (the commands below assume `table_selection.selected == "Q8_0"`):

```powershell
python scripts\qwen3_5_clock_token\pilot_checks.py run `
  --model "$Pilot\pristine\qwen3.5-4b-p2-pristine-Q8_0.gguf" `
  --tag base --binary out\build\Release\rtp_cli.exe --backend F:\llamacpp `
  --out "$Pilot\eval\base.json"

python scripts\qwen3_5_clock_token\pilot_checks.py run `
  --model "$Pilot\export\qwen3.5-4b-p2-clock-Q4_K_M-Q8_0.gguf" `
  --adapter "$Pilot\export\qwen3.5-4b-p2-clock-lora-f16.gguf" `
  --tag trained --binary out\build\Release\rtp_cli.exe --backend F:\llamacpp `
  --out "$Pilot\eval\trained.json"

python scripts\qwen3_5_clock_token\pilot_checks.py compare `
  --base "$Pilot\eval\base.json" `
  --trained "$Pilot\eval\trained.json" `
  --out "$Pilot\eval\matched.json" --strict
```

`matched.json` gates:

- same case set and same `cases_sha256`;
- trained valid 248077 calls > 0, and every trained trigger id is 248077;
- zero forbidden trigger ids (151661, 248062);
- zero false calls on direct-evidence cases;
- trained direct-evidence correctness ≥ base;
- trained CoT correctness ≥ base;
- trained CoT valid-trigger count ≥ base.

Inspect `summary.cot_clock` and `summary.direct_evidence` for capability
(ACTION correctness) and trigger counts. A failed `--strict` gate is a preserved
negative result; do not retune on the 80 held-out cases.

## 6. Acceptance checklist

- [ ] `native_rows_outside_slot_block_bit_exact=true`
- [ ] `slot.dtype=float32`, one row, shared input/output
- [ ] `tied_embed_lm_head=true`, `text_only_forward=true`
- [ ] `peak_vram_gib` and `tokens_per_s` recorded
- [ ] `checkpoint-sha256.json` present; rerun slot hash matches
- [ ] Q8_0 cosine ≥ 0.995; Q6_K fallback ≥ 0.990
- [ ] `output.weight` absent in both deploy GGUFs
- [ ] `llama-tokenize` round-trip is `[248077]`
- [ ] sampled trigger uses 248077 only
- [ ] matched gates pass, or the failure is reported verbatim

## 7. Do not

- Do not start WSL, train, infer, or install packages in the offline dispatch.
- Do not modify `F:\AI\metatuned\qwen3.5-4b`, the migrated dataset, or
  `artifacts/research/qwen3-4b/`.
- Do not write `paper/` or other workflows.
- Do not use `--output-tensor-type` for the tied Qwen3.5 table.
- Do not compare different case sets, seeds, prompts, or table types as if they
  were matched.
