# Qwen3-4B clean-marker runbook (offline prep → future GPU worker)

This runbook is the operating contract for the clean-marker reproduction of the
Qwen3 rows in **Study 2** of the paper.  The current dispatch only prepares and
audits the data/tokenizer/scripts; it does **not** load model weights, train,
export, evaluate, use CUDA, start WSL, install packages, or edit the paper.

## 1. What is ready now

- Four unallocated Qwen3 vocabulary rows starting at **151669** are given
  explicit, safe spellings:

  | Name | ID | Spelling | Published legacy IDs |
  |---|---:|---|---|
  | clock | 151669 | `<|rt_clock_151669|>` | 151648, 151661 |
  | rand3 | 151670 | `<|rt_rand3_151670|>` | 151649, 151664 |
  | rand4 | 151671 | `<|rt_rand4_151671|>` | 151650, 151660 |
  | rand5 | 151672 | `<|rt_rand5_151672|>` | 151651, 151659 |

- A tokenizer snapshot at
  `artifacts/research/qwen3-4b-clean-marker/tokenizer/` that round-trips each
  spelling to exactly its ID.
- Re-rendered copies of the exact frozen examples, seeds, and orders for P1,
  P2, P3-adaptive (optional precursor), and P3-v2, under
  `artifacts/research/qwen3-4b-clean-marker/`.  Only marker token IDs and the
  matching marker literals change; every other token, label, segment range, and
  held-out case is byte-identical.
- Byte-identical staged P0 fixtures (`timing-v2-data` and
  `timing-v2-transfer-expanded`) under `p0-data/`.
- CPU-only tests, an offline audit, a slot-aware QLoRA trainer, an export tool
  with tokenizer/GGUF round-trip checks, an evaluation wrapper around the frozen
  harnesses, and a runtime sampled-trigger smoke test.

Expected counts:

| Dataset | Rows | Changed tokens | Rewritten text segments |
|---|---:|---:|---:|
| P1 | 1024 | 4800 | 1728 |
| P2 | 1024 | 1664 | 1664 |
| P3-v2 | 1280 | 2304 | 0 (legacy text is empty; IDs carry the text) |
| P3-adaptive (optional) | 1280 | 2240 | 0 |

## 2. Prerequisites

### 2.1 Already verified on this machine (prep/audit only)

- Windows + PowerShell 7.
- `python` (currently 3.14) with CPU `torch`, `transformers`, `safetensors`,
  and `gguf`.  No peft/bitsandbytes is needed for prep or offline audit.
- Base HF checkpoint: `F:\AI\metatuned\qwen3-4b-instruct-2507`
  (`config.json`: `tie_word_embeddings=true`, `hidden_size=2560`,
  `vocab_size=151936`; tokenizer ends at 151668).
- Base GGUF for evaluation: `F:\AI\metatuned\qwen3-4b-instruct-2507-Q4_K_M.gguf`.
- llama.cpp b9460 tools: `F:\llamacpp\llama-tokenize.exe`,
  `F:\llamacpp\llama-quantize.exe`.
- Repo build: `out\build\Release\rtp_cli.exe` and `rtp_timing.exe`.

### 2.2 Required for the future GPU worker

- One Python environment containing **all** of: CUDA `torch`
  (2.9.x+cu12x), `transformers>=4.51` (Qwen3 support; 5.x recommended),
  `peft>=0.10`, `bitsandbytes`, `accelerate`, `safetensors`, `gguf`.
  Check without installing:

  ```powershell
  & "C:\venvs\metatuned\Scripts\python.exe" -c "import torch,transformers,peft,bitsandbytes; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, bitsandbytes.__version__)"
  ```

  The existing `C:\Python311` has peft 0.10 but transformers 4.40.1, which does
  not support Qwen3; do not use it unchanged.  Do not install packages during
  this dispatch.

  **Installed-environment audit (2026-11-30).**  `C:\venvs\metatuned\Scripts\python.exe`
  (Python 3.11.5) already satisfies the whole requirement and matches the
  paper stack: `torch 2.9.1+cu128` (CUDA built), `transformers 5.24.1`,
  `peft 0.21.3`, `bitsandbytes 0.50.2`, `accelerate 1.15.0`,
  `safetensors 0.8.0`, `gguf` present.  Use this interpreter for training,
  export, and evaluation; no package installation is needed.  Gate (this only
  imports libraries and reads `torch.version.cuda`; it does not create a GPU
  context):

  ```powershell
  & "C:\venvs\metatuned\Scripts\python.exe" -c "import torch,transformers,peft,bitsandbytes,accelerate,safetensors,gguf; print(torch.__version__, torch.version.cuda, torch.backends.cuda.is_built(), transformers.__version__, peft.__version__, bitsandbytes.__version__, accelerate.__version__)"
  ```

  Expected: `2.9.1+cu128 12.8 True 5.24.1 0.21.3 0.50.2 1.15.0`.
- The RTX 3070 GPU worker must be exclusive.  Do not run two training or
  export jobs at once.
- Disk: about **18–20 GiB free per phase** during export (BF16 staging + F16
  GGUF + Q4_K_M GGUF).  Delete `merged/` or `base-slot/` and the F16 GGUF after
  a successful audit if space is tight.
- RAM: at least 20 GiB free for the CPU export path.

## 3. Offline prep and no-model gate (already run)

From `F:\AI\metatuned\runtime-primitives-poc`:

```powershell
python scripts\qwen3_clean_marker\prepare.py `
  --model F:\AI\metatuned\qwen3-4b-instruct-2507 `
  --out artifacts\research\qwen3-4b-clean-marker

python -m unittest discover -s tests -p "test_qwen3_clean_marker.py" -v

& $CpuPy scripts\qwen3_clean_marker\audit.py offline `
  --out-root artifacts\research\qwen3-4b-clean-marker
```

The test suite is CPU-only and never loads model weights (the tokenizer test
only exercises the local tokenizer).  The offline audit re-hashes every
dataset, re-runs the marker-only rewrite proof on all 4,608 rows, and checks the
staged P0 fixtures.

Before a GPU grant, re-run the CPU-only entrypoint gate (no model loads):

```powershell
$data = @{
  p1 = "p1-atomic-clean-marker"; p2 = "p2-cot-clean-marker"
  p3a = "p3-adaptive-clean-marker"; p3v2 = "p3-v2-clean-marker"
}
foreach ($p in $data.Keys) {
  & "C:\venvs\metatuned\Scripts\python.exe" scripts\qwen3_clean_marker\train.py --phase $p `
    --data "artifacts\research\qwen3-4b-clean-marker\$($data[$p])" `
    --tokenizer artifacts\research\qwen3-4b-clean-marker\tokenizer `
    --out "$env:TEMP\rtp-preflight\$p-qlora" --dry-run --device cpu
}

& "C:\venvs\metatuned\Scripts\python.exe" scripts\qwen3_clean_marker\export.py --phase p1 --mode base `
  --model F:\AI\metatuned\qwen3-4b-instruct-2507 `
  --tokenizer artifacts\research\qwen3-4b-clean-marker\tokenizer `
  --out "$env:TEMP\rtp-preflight\base-export" --plan
```

Frozen schedule used for all four trainable rows: 1 epoch, batch 1, gradient
accumulation 8, LoRA r=16/alpha=32 on all seven projections, LR 2e-4,
slot LR 5e-3, cosine with **8 warmup steps**, seed 261126, and a deterministic
per-epoch `torch.randperm(seed+epoch)` order (recorded as
`epoch_order_sha256` in `training-summary.json`).  Steps: P1/P2 128,
P3-adaptive/P3-v2 160.  The order policy intentionally replaces HF's
version-dependent `RandomSampler`; it is not claimed to be bit-identical to the
legacy optimization trajectory.

## 4. Future commands (GPU worker)

Set these once per PowerShell session:

```powershell
$Root    = "F:\AI\metatuned\runtime-primitives-poc"
$Out     = "$Root\artifacts\research\qwen3-4b-clean-marker"
$Base    = "F:\AI\metatuned\qwen3-4b-instruct-2507"
$BaseGguf= "F:\AI\metatuned\qwen3-4b-instruct-2507-Q4_K_M.gguf"
$Cli     = "$Root\out\build\Release\rtp_cli.exe"
$Timing  = "$Root\out\build\Release\rtp_timing.exe"
$Backend = "F:\llamacpp"
$Exp     = "E:\rtp-clean-marker-export"   # 101 GiB free; F: has only 5.8 GiB
$Py      = "C:\venvs\metatuned\Scripts\python.exe"   # torch 2.9.1+cu128 / tf 5.24.1 / peft / bnb / gguf
$CpuPy   = $Py                              # one env for train, export, eval
```

Exports are staged on `E:` because `F:` cannot hold the ~18.2 GiB per-export
peak.  Keep trained adapters and eval ledgers under `$Out`; point every
evaluation at the GGUF under `$Exp`.

### 4.0 Clean base (matched baseline, no GPU)

Export the pristine base once; every baseline arm reuses this file.  It has the
four clean spellings in its tokenizer, **no** slot write and **no** adapter, and
Q8_0 token embeddings so the only difference from a trained arm is the learned
slot/adapter.  This is CPU-only (about 18 GiB free disk, 20 GiB RAM); do it
before or in parallel with GPU training, never concurrently with an export.

```powershell
& "C:\venvs\metatuned\Scripts\python.exe" scripts\qwen3_clean_marker\export.py --phase p1 --mode base `
  --model $Base --tokenizer "$Out\tokenizer" --out "$Exp\base-export"

& $CpuPy scripts\qwen3_clean_marker\audit.py export --phase p1 `
  --export-dir "$Exp\base-export"
```

Output: `$Exp\base-export\clean-marker-base-Q4_K_M.gguf`
(+ `clean-marker-base-f16.gguf`).  Keep `clean-marker-base-f16.gguf` until the
audit passes, then delete `base-clean/` and the F16 file.  This is the first
real gate: if the base GGUF tokenizes all four markers to 151669–151672 and the
audit passes, the export toolchain is sound before any GPU time is spent.

### 4.1 P1 — atomic trigger (the first clean-marker result)

Train (1024 rows, 128 steps, QLoRA + 4 slot rows):

```powershell
& $Py scripts\qwen3_clean_marker\train.py --phase p1 `
  --model $Base `
  --data "$Out\p1-atomic-clean-marker" `
  --tokenizer "$Out\tokenizer" `
  --out "$Out\p1-qlora"
```

Expected: 128 steps, finite loss, ~4.6–5.5 GiB peak, and
`native_rows_outside_slot_block_bit_exact=true` in
`$Out\p1-qlora\training-summary.json`.

Export (slot-baked base + LoRA adapter; token embeddings Q8_0):

```powershell
& $CpuPy scripts\qwen3_clean_marker\export.py --phase p1 --mode adapter `
  --model $Base `
  --adapter "$Out\p1-qlora\adapter" `
  --slots "$Out\p1-qlora\slot_rows.pt" `
  --tokenizer "$Out\tokenizer" `
  --out "$Exp\p1-export"
```

Outputs:
`$Exp\p1-export\clean-marker-p1-Q4_K_M.gguf` and
`$Exp\p1-export\clean-marker-p1-lora-f16.gguf`.

Runtime sampled-trigger smoke (must see `trigger_token_id=151669`):

```powershell
& $CpuPy scripts\qwen3_clean_marker\smoke.py p1 `
  --model "$Exp\p1-export\clean-marker-p1-Q4_K_M.gguf" `
  --adapter "$Exp\p1-export\clean-marker-p1-lora-f16.gguf" `
  --data-dir "$Out\p1-atomic-clean-marker" `
  --binary $Cli --backend $Backend --out "$Out\p1-smoke"
```

Evaluate all four arms on the 180 held-out tasks:

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py p1 `
  --data-dir "$Out\p1-atomic-clean-marker" `
  --model "$Exp\p1-export\clean-marker-p1-Q4_K_M.gguf" `
  --adapter "$Exp\p1-export\clean-marker-p1-lora-f16.gguf" `
  --binary $Cli --backend $Backend `
  --out "$Out\p1-eval"
```

Audit:

```powershell
& $CpuPy scripts\qwen3_clean_marker\audit.py training --phase p1
& $CpuPy scripts\qwen3_clean_marker\audit.py export --phase p1 `
  --export-dir "$Exp\p1-export"
& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p1 `
  --data-dir "$Out\p1-atomic-clean-marker" `
  --eval-dir "$Out\p1-eval" `
  --gguf-model "$Exp\p1-export\clean-marker-p1-Q4_K_M.gguf" `
  --gguf-adapter "$Exp\p1-export\clean-marker-p1-lora-f16.gguf" `
  --binary $Cli --backend $Backend
```

Baseline arm for the same cases (pristine rows, no adapter; the published
baseline used only `active` + `none`, so restrict `--arms` here and in its
audit):

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py p1 `
  --data-dir "$Out\p1-atomic-clean-marker" --arms active none `
  --model "$Exp\base-export\clean-marker-base-Q4_K_M.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p1-base"

& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p1 `
  --data-dir "$Out\p1-atomic-clean-marker" --eval-dir "$Out\p1-base" `
  --gguf-model "$Exp\base-export\clean-marker-base-Q4_K_M.gguf" `
  --arms active none --binary $Cli --backend $Backend
```

### 4.2 P2 — free-form CoT + variable-stall sandbox

Train and export (same slot machinery, clock row 151669 only):

```powershell
& $Py scripts\qwen3_clean_marker\train.py --phase p2 `
  --model $Base --data "$Out\p2-cot-clean-marker" `
  --tokenizer "$Out\tokenizer" --out "$Out\p2-qlora"

& $CpuPy scripts\qwen3_clean_marker\export.py --phase p2 --mode adapter `
  --model $Base --adapter "$Out\p2-qlora\adapter" `
  --slots "$Out\p2-qlora\slot_rows.pt" --tokenizer "$Out\tokenizer" `
  --out "$Exp\p2-export"

& $CpuPy scripts\qwen3_clean_marker\audit.py training --phase p2
& $CpuPy scripts\qwen3_clean_marker\audit.py export --phase p2 `
  --export-dir "$Exp\p2-export"
```

Paired free-CoT evaluation (80 held-out: 60 paired + 20 direct):

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py p2 `
  --data-dir "$Out\p2-cot-clean-marker" --mode paired `
  --model "$Exp\p2-export\clean-marker-p2-Q4_K_M.gguf" `
  --adapter "$Exp\p2-export\clean-marker-p2-lora-f16.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p2-eval"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p2 `
  --data-dir "$Out\p2-cot-clean-marker" --mode paired `
  --model "$Exp\base-export\clean-marker-base-Q4_K_M.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p2-base-paired"

& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p2 --mode paired `
  --data-dir "$Out\p2-cot-clean-marker" --eval-dir "$Out\p2-eval" `
  --gguf-model "$Exp\p2-export\clean-marker-p2-Q4_K_M.gguf" `
  --gguf-adapter "$Exp\p2-export\clean-marker-p2-lora-f16.gguf" `
  --binary $Cli --backend $Backend
```

Variable-stall sandbox (24 pairs × 3 arms = 72 runs per model; the published
144-run row audits QLoRA 72 + base 72):

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py p2 `
  --data-dir "$Out\p2-cot-clean-marker" --mode sandbox `
  --sandbox-pairs 24 --sandbox-budget-ms 12000 `
  --model "$Exp\p2-export\clean-marker-p2-Q4_K_M.gguf" `
  --adapter "$Exp\p2-export\clean-marker-p2-lora-f16.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p2-sandbox"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p2 `
  --data-dir "$Out\p2-cot-clean-marker" --mode sandbox `
  --sandbox-pairs 24 --sandbox-budget-ms 12000 `
  --model "$Exp\base-export\clean-marker-base-Q4_K_M.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p2-sandbox-base"
```

The base arm must be the **pristine clean-tokenizer base**, not the slot-baked
P2 export: the latter would carry the trained clock vector and destroy the
causal control.

Audit the 144-run pair (72 + 72) with the independent Phase-B auditor; note
that `evaluate.py p2 --audit-only` intentionally does **not** audit the sandbox:

```powershell
& $CpuPy scripts\audit_phase_b.py b2 `
  --qlora "$Out\p2-sandbox" --base "$Out\p2-sandbox-base" `
  --out "$Out\p2-sandbox-audit.json"
```

### 4.3 P3 — step-aligned four-tier sandbox (64 runs)

```powershell
& $Py scripts\qwen3_clean_marker\train.py --phase p3v2 `
  --model $Base --data "$Out\p3-v2-clean-marker" `
  --tokenizer "$Out\tokenizer" --out "$Out\p3v2-qlora"

& $CpuPy scripts\qwen3_clean_marker\export.py --phase p3v2 --mode adapter `
  --model $Base --adapter "$Out\p3v2-qlora\adapter" `
  --slots "$Out\p3v2-qlora\slot_rows.pt" --tokenizer "$Out\tokenizer" `
  --out "$Exp\p3v2-export"

& $CpuPy scripts\qwen3_clean_marker\audit.py training --phase p3v2
& $CpuPy scripts\qwen3_clean_marker\audit.py export --phase p3v2 `
  --export-dir "$Exp\p3v2-export"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p3v2 `
  --model "$Exp\p3v2-export\clean-marker-p3v2-Q4_K_M.gguf" `
  --adapter "$Exp\p3v2-export\clean-marker-p3v2-lora-f16.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p3v2-sandbox" `
  --sandbox-pairs 16 --sandbox-budget-ms 24000

& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p3v2 `
  --data-dir "$Out\p3-v2-clean-marker" --eval-dir "$Out\p3v2-sandbox" `
  --gguf-model "$Exp\p3v2-export\clean-marker-p3v2-Q4_K_M.gguf" `
  --gguf-adapter "$Exp\p3v2-export\clean-marker-p3v2-lora-f16.gguf" `
  --binary $Cli --backend $Backend
```

### 4.4 Pertinent retention

Run the retention audit once per checkpoint.  Each trained checkpoint needs its
own slot-baked base (`--model`), while the control uses the pristine clean base:

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py retention `
  --model "$Exp\base-export\clean-marker-base-Q4_K_M.gguf" `
  --only base --binary $Cli --backend $Backend --out "$Out\retention-base"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py retention `
  --model "$Exp\p1-export\clean-marker-p1-Q4_K_M.gguf" `
  --extra-adapter clean-p1="$Exp\p1-export\clean-marker-p1-lora-f16.gguf" `
  --only clean-p1 `
  --binary $Cli --backend $Backend --out "$Out\retention-p1"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py retention `
  --model "$Exp\p2-export\clean-marker-p2-Q4_K_M.gguf" `
  --extra-adapter clean-p2="$Exp\p2-export\clean-marker-p2-lora-f16.gguf" `
  --only clean-p2 `
  --binary $Cli --backend $Backend --out "$Out\retention-p2"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py retention `
  --model "$Exp\p3v2-export\clean-marker-p3v2-Q4_K_M.gguf" `
  --extra-adapter clean-p3v2="$Exp\p3v2-export\clean-marker-p3v2-lora-f16.gguf" `
  --only clean-p3v2 `
  --binary $Cli --backend $Backend --out "$Out\retention-p3v2"
```

Do not point several phases at one trained base GGUF; each phase has its own
slot vectors baked into its base.  The `base` run must use the slot-free clean
base.  Audit each directory by replaying the identical invocation with
`--audit-only` and the same `--only`/`--extra-adapter`, for example:

```powershell
& $CpuPy scripts\qwen3_clean_marker\evaluate.py retention `
  --model "$Exp\p3v2-export\clean-marker-p3v2-Q4_K_M.gguf" `
  --extra-adapter clean-p3v2="$Exp\p3v2-export\clean-marker-p3v2-lora-f16.gguf" `
  --only clean-p3v2 --binary $Cli --backend $Backend `
  --out "$Out\retention-p3v2" --audit-only
```

### 4.5 P0 — dual checkpoint + four-domain OOD (unchanged protocol)

P0 has no atomic marker; it uses sampled `Q`/`W` letters and host clock units.
It is reproduced byte-identically from the staged fixtures with the frozen
trainer.  `--masked-head` is **required**: every published P0/P1 receipt was
produced with the sparse masked head (see `p1-atomic-v2-train.log`,
`timing-v2-train.log`), and omitting it silently changes the loss.

```powershell
& $Py scripts\train_qwen3_4b_qlora.py `
  --model $Base `
  --train "$Out\p0-data\main\train-sft.jsonl" `
  --masked-head `
  --out "$Out\p0-qlora"

& $CpuPy vendor\llama.cpp-b9460\convert_lora_to_gguf.py `
  "$Out\p0-qlora\adapter" `
  --base $Base `
  --outfile "$Out\p0-qlora\clean-marker-p0-lora-f16.gguf" `
  --outtype f16

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p0 `
  --fixtures "$Out\p0-data\main\heldout.jsonl" `
  --model $BaseGguf `
  --adapter "$Out\p0-qlora\clean-marker-p0-lora-f16.gguf" `
  --binary $Timing --backend $Backend `
  --out "$Out\p0-eval"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p0 `
  --fixtures "$Out\p0-data\transfer\transfer-expanded.jsonl" `
  --model $BaseGguf `
  --adapter "$Out\p0-qlora\clean-marker-p0-lora-f16.gguf" `
  --binary $Timing --backend $Backend `
  --out "$Out\p0-ood"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p0 `
  --fixtures "$Out\p0-data\transfer\transfer-expanded.jsonl" `
  --model $BaseGguf --binary $Timing --backend $Backend `
  --out "$Out\p0-ood-base"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p0 `
  --fixtures "$Out\p0-data\main\heldout.jsonl" `
  --model $BaseGguf --binary $Timing --backend $Backend `
  --out "$Out\p0-base"

& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p0 `
  --fixtures "$Out\p0-data\main\heldout.jsonl" --eval-dir "$Out\p0-eval" `
  --gguf-model $BaseGguf `
  --gguf-adapter "$Out\p0-qlora\clean-marker-p0-lora-f16.gguf" `
  --binary $Timing --backend $Backend

& $CpuPy scripts\qwen3_clean_marker\audit.py eval --phase p0 `
  --fixtures "$Out\p0-data\transfer\transfer-expanded.jsonl" --eval-dir "$Out\p0-ood" `
  --gguf-model $BaseGguf `
  --gguf-adapter "$Out\p0-qlora\clean-marker-p0-lora-f16.gguf" `
  --binary $Timing --backend $Backend

& $CpuPy scripts\audit_phase_b.py b1 `
  --fixtures "$Out\p0-data\transfer\transfer-expanded.jsonl" `
  --qlora "$Out\p0-ood" --base "$Out\p0-ood-base" `
  --out "$Out\p0-ood-audit.json"
```

`evaluate.py p0` already supplies the Qwen3 chat wrapper; pass `--modes` only
if a subset is wanted.

### 4.6 Optional P3-adaptive precursor

`p3-adaptive-clean-marker` is prepared for lineage completeness but is not a
separate row in the published Study 2 table.  It can be trained/evaluated with
`--phase p3a` and `evaluate.py p3a`, for example:

```powershell
& $Py scripts\qwen3_clean_marker\train.py --phase p3a `
  --model $Base --data "$Out\p3-adaptive-clean-marker" `
  --tokenizer "$Out\tokenizer" --out "$Out\p3a-qlora"

& $CpuPy scripts\qwen3_clean_marker\export.py --phase p3a --mode adapter `
  --model $Base --adapter "$Out\p3a-qlora\adapter" `
  --slots "$Out\p3a-qlora\slot_rows.pt" --tokenizer "$Out\tokenizer" `
  --out "$Exp\p3a-export"

& $CpuPy scripts\qwen3_clean_marker\evaluate.py p3a `
  --data-dir "$Out\p3-adaptive-clean-marker" --mode both `
  --model "$Exp\p3a-export\clean-marker-p3a-Q4_K_M.gguf" `
  --adapter "$Exp\p3a-export\clean-marker-p3a-lora-f16.gguf" `
  --binary $Cli --backend $Backend --out "$Out\p3a-eval" `
  --sandbox-pairs 24 --sandbox-budget-ms 14000
```

### 4.7 Frozen legacy P1-v2 comparator (read-only)

Re-runs the published pretrained-FIM row on this machine so it can be compared
with the clean-marker arm under one binary.  Nothing under
`artifacts\research\qwen3-4b\` is written; every output goes to the separate
`qwen3-4b-legacy-bridge` namespace.  Verified 2026-11-30:

| Item | Path (repo-relative unless absolute) | SHA-256 |
|---|---|---|
| Base GGUF | `F:\AI\metatuned\qwen3-4b-instruct-2507-Q4_K_M.gguf` | `0f5e5250018ea2e4384e8b440f3a51fd1fff31d6694906e63fca3b5abd8a9a28` |
| Adapter (PEFT) | `artifacts\research\qwen3-4b\p1-atomic-v2-qlora\adapter` | `12af10a4cc1ff22b2fdbbab8f24ff237a30b8f2cc8bfb39cbbe350ba53d5d086` |
| Adapter GGUF | `artifacts\research\qwen3-4b\p1-atomic-v2-qlora\p1-atomic-v2-f16.gguf` | `7caa2891bd973dc15bcea2830a4416f4aa57435429ebdec6cf16aecdc8f06f6b` |
| Held-out cases | `artifacts\research\qwen3-4b\p1-atomic-v2-data\heldout-cases.jsonl` | `f22737b16d475480e96c5ebff64286a32b623a7085aa23f2707e61120dc083c5` |

The last hash is identical to the clean-marker copy, so case identity, prompts,
cohorts and per-case seeds match by construction.  The published ledger used
`out\build-q4-2a\Release\rtp_cli.exe` (`4dfc7613…`); today's
`out\build\Release\rtp_cli.exe` is `d4b6c76b…`.  Pin the former here and use the
same binary for the clean arm, or the two legs differ by runtime build.

```powershell
$Legacy  = "artifacts\research\qwen3-4b"
$Bridge  = "artifacts\research\qwen3-4b-legacy-bridge"
$LegBase = "F:\AI\metatuned\qwen3-4b-instruct-2507-Q4_K_M.gguf"
$LegLora = "$Legacy\p1-atomic-v2-qlora\p1-atomic-v2-f16.gguf"
$LegBin  = "out\build-q4-2a\Release\rtp_cli.exe"

& $CpuPy scripts\eval_qwen3_4b.py p1 `
  --atomic-tokens "$Legacy\atomic-tokens-v2.json" `
  --cases "$Legacy\p1-atomic-v2-data\heldout-cases.jsonl" `
  --model $LegBase --adapter $LegLora --binary $LegBin --backend $Backend `
  --arms active scheduled none sham --out "$Bridge\p1-legacy-eval"

& $CpuPy scripts\eval_qwen3_4b.py p1 `
  --atomic-tokens "$Legacy\atomic-tokens-v2.json" `
  --cases "$Legacy\p1-atomic-v2-data\heldout-cases.jsonl" `
  --model $LegBase --adapter $LegLora --binary $LegBin --backend $Backend `
  --arms active scheduled none sham --out "$Bridge\p1-legacy-eval" --audit-only

& $CpuPy scripts\eval_qwen3_4b.py p1 `
  --atomic-tokens "$Legacy\atomic-tokens-v2.json" `
  --cases "$Legacy\p1-atomic-v2-data\heldout-cases.jsonl" `
  --model $LegBase --binary $LegBin --backend $Backend `
  --arms active none --out "$Bridge\p1-legacy-base"

& $CpuPy scripts\eval_qwen3_4b.py p1 `
  --atomic-tokens "$Legacy\atomic-tokens-v2.json" `
  --cases "$Legacy\p1-atomic-v2-data\heldout-cases.jsonl" `
  --model $LegBase --binary $LegBin --backend $Backend `
  --arms active none --out "$Bridge\p1-legacy-base" --audit-only
```

Expect 600 records for `p1-legacy-eval` and 360 for `p1-legacy-base`, matching
`$Legacy\p1-atomic-v2-eval\summary.json` and
`$Legacy\p1-atomic-v2-base\summary.json`.  Do **not** compare against the
`-original-runtime` directories: those were produced by the older
`e7da2086…` binary and disagree on the `active`/`rand` cell (40/60 vs 60/60).

Quantization bridge (CPU, ~11 GiB transient, never concurrent with an export).
The published base stores `token_embd.weight` as **Q6_K** with no
`output.weight` (tied head); the clean export forces **Q8_0** embeddings.  To
separate that single variable, build both plans from one F16 conversion:

```powershell
& $CpuPy vendor\llama.cpp-b9460\convert_hf_to_gguf.py `
  F:\AI\metatuned\qwen3-4b-instruct-2507 `
  --outfile "$Exp\legacy-base-f16.gguf" --outtype f16

& "F:\llamacpp\llama-quantize.exe" "$Exp\legacy-base-f16.gguf" `
  "$Bridge\legacy-base-embedQ6K-Q4_K_M.gguf" Q4_K_M
& "F:\llamacpp\llama-quantize.exe" --token-embedding-type Q8_0 `
  "$Exp\legacy-base-f16.gguf" "$Bridge\legacy-base-embedQ8_0-Q4_K_M.gguf" Q4_K_M
```

Re-run the two blocks above against each bridge base (they differ from the
published file only in `token_embd.weight` if the recipe is reproduced).  The
clean arm already uses Q8_0, so `legacy-embedQ8_0` vs clean is the matched pair.

## 5. Export details and the quantized-slot guarantee

The slot vectors are trained in FP32 while the base is 4-bit NF4 QLoRA.  The
embedding tensor is not quantized by bitsandbytes, so the slot is independent of
the quantized linears.  For deployment:

- `--mode adapter` bakes the slot rows into a **base-only** GGUF and converts
  the language adapter separately.  Evaluation uses
  `--model <slot-base>.gguf --adapter <lora>.gguf`, which matches the published
  harness layout.
- `--mode base` emits the matched baseline: the same clean tokenizer and Q8_0
  embeddings, no slot write and no adapter.  It needs no trained payload and is
  exported once into `$Exp\base-export`.
- Quantization keeps token embeddings at **Q8_0** (`--embed-type Q8_0`), while
  the rest is Q4_K_M.  Without this, the low-norm slot row can be visibly
  distorted by Q4_K block quantization.
- The export audit dequantizes row 151669 (and 151670–151672 for P1) and
  requires cosine ≥ **0.995** against the trained FP32 vector.  It also proves
  every other embedding row is bit-identical to the pristine safetensors file.
- The tokenizer snapshot always defines all four clean spellings so that P1 and
  the P3-v2 replay prompt share one tokenizer.  P2, P3-adaptive, and P3-v2 train
  and arm **only the clock row 151669**; rows 151670–151672 remain pristine
  padding rows in those phase bases.
- For a quantization-sensitivity check only, export with
  `--embed-type Q4_K` and compare `slot_row_cosine` in
  `export-manifest.json`.  Do not use that variant for the primary
  clean-marker result unless the audit stays ≥ 0.995.

## 6. Known boundaries / do-not

- Do not modify `src/`; all runtime switches are existing CLI flags
  (`--atomic-clock-id`, `--atomic-rand3-id`, etc.).
- Do not modify or overwrite `artifacts/research/qwen3-4b/` (the frozen legacy
  datasets, FIM baseline, and checkpoints) or `paper/`,
  `paper/versions/frozen-2026-11-29/`, `paper/versions/revised-2026-11-29/`.
- Do not write Qwen3.5 or Phase G files.
- No Git operations in this dispatch.
- No WSL boot and no package installation.
- The clean-marker GGUF intentionally differs from the published Q4_K_M
  baseline by using Q8_0 token embeddings; state this in any comparison against
  the legacy FIM row.
- P3-v2 reuses `P3Session` from `p3_adaptive_eval.py`; `evaluate.py` patches its
  `CLOCK_ID` before import.  Do not run `p3_v2_sandbox_eval.py` directly with
  the legacy module constants.
