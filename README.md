# In-Band Runtime Primitives for Time-Sensitive Autoregressive Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24721087.svg)](https://doi.org/10.5281/zenodo.24721087)

> **Archive Notice:** This repository is a **completed, archived research snapshot** accompanying the technical report *"In-Band Runtime Primitives for Time-Sensitive Autoregressive Inference: State Acquisition, Dispatch Cost, and Deadline-Constrained Decisions"* (December 2026). It is preserved in read-only form for reproducibility and reference; no active maintenance, issues, or pull requests are planned.

- **Preprint DOI (Zenodo):** [10.5281/zenodo.24721087](https://doi.org/10.5281/zenodo.24721087)
- **Paper (English PDF, 23 pages):** [`paper/main.pdf`](paper/main.pdf)
- **Paper LaTeX Source:** [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib)
- **Latest Trained LoRA Adapters & Slot Vectors (`v1.0` Release):** [`in-band-runtime-primitives-latest-lora-slots.zip`](https://github.com/goD0S/in-band-runtime-primitives/releases/tag/v1.0) (`Qwen3-VL-4B` Visual-TTL slot `151669` + `LFM3-Omni-2B` flagship `a5_rpi` slot `125033`, 215.6 MB)
- **Licenses:** Code & scripts under [MIT](LICENSE); paper, figures, and audit tables under [CC BY 4.0](LICENSE-PAPER).

---

## What This Study Evaluates

When an autoregressive model needs fresh local state mid-decode (such as remaining wall-clock budget or an exogenous alert snapshot), an engine can expose that state via deterministic host rules, pre-prefill prompt injection, post-prefill KV push, standard multi-token `<tool_call>` syntax, or a **Runtime Primitive Interface (RPI)** that intercepts a single control token inside the generation loop and fuses the trigger with its payload in one forward pass.

Rather than collapsing these choices into a single aggregate speedup, the study decomposes evaluation across **six ordered questions (Q1–Q6)** on a single RTX 3070 workstation (`llama.cpp b9460` + PyTorch):

| Question | Core Empirical Finding |
| :--- | :--- |
| **Q1. Representability** | On weight-tied checkpoints, frozen-head near-duplicate clusters stall during QLoRA (`0/120` on `Qwen3-4B`). Replacing unused tail rows with tied-head logit alignment (`Qwen3-VL-4B`, `60/60` clock triggers) or sparse-unfreezing one unallocated physical row (`LFM3-Omni-2B`, `8 KiB`, `6/6` zero-shot spoken barge-ins) avoids native modality-token collapse while keeping untouched native rows bit-identical before quantization. |
| **Q2. Learnability** | Learned triggers reach `80/80` on held-out gated timing and `160/160` label accuracy (`158/160` strict on-time) across four zero-retrain transfer domains, with counterfactual Sham controls confirming causal reliance (`120/120` dynamic cases). |
| **Q3. Execution Efficiency** | Under matched KV caches on `Qwen3-VL-4B`, in-band dispatch saves only `0.060–0.080 ms` in pre-forward preparation over local IPC (`480/480` first-token agreement). Practical deadline gains come from **compacting 13-token XML tool calls to 3 tokens** (`402.4 ms` paired median saving; `24/24` vs. `0/24` at `D900`) and **fusing trigger + payload into one forward pass** (`1.83×` cell-median / `1.82×` paired injection speedup in a fixed-weight `2×2` microbenchmark). |
| **Q4. Compatibility** | Sparse-unfrozen slot `125033` on `LFM3-Omni-2B` transfers zero-shot from text transcripts to spoken `.wav` + vision duplex (`6/6`), preserves `127,999` native rows bit-for-bit, retains `24 kHz` audio I/O, and matches full recomputation on `6/6` hybrid Conv+Attention cache states. |
| **Q5. Decision Utility** | On unseen spoken `LFM3-Omni-2B` alerts, 1-token in-band RPI commits `21/24` actions by `900 ms` vs. `0/24` native XML tool calls. On expiring `Qwen3-VL-4B` visual cards, live reads resolve `36/36` trials when decode crosses the safety margin (vs. `25/36` issue-time prompt snapshots), matching a zero-latency deterministic host rule when fields are pre-known (`36/36`). |
| **Q6. Policy Utility** | Over a `24 s` multi-step sandbox on `Qwen3-VL-4B`, active querying (`11.5875` utility) beats calibrated `token-rate` (`8.8000`, `p = 0.000244`) and `static` (`8.0625`, `p = 0.000244`), trails per-step prompt-injected `auto` (`12.60625`, `p = 0.023438`), and issues `0/48` step-0 queries at shorter `7.7–15.4 s` budgets below its `20–28 s` training prompt range. |

### Practical Boundary Summary

- **Pre-known structured rule** → Use **deterministic host code** (`20/20` in Track E1, `36/36` in visual TTL).
- **Known always-relevant stream** → Use **host push** (`24/24` at `D700` for post-prefill KV push `A2`; highest `24 s` sandbox utility `12.61` for per-step prompt injection `auto`), noting context growth under unfiltered streams and staleness when VLM decode crosses TTL.
- **On-demand alert (`D900`)** → **3-token compact tool calling (`A4-Compact`)** captures `75.6%` of A5's saving (`24/24` at `D900`) with zero engine kernel edits.
- **On-demand alert (`D700`) / mid-decode semantic selection** → **1-token fused in-band RPI** eliminates the second forward pass, subject to prompt/acoustic trigger recall boundaries.

---

## Repository Structure

```text
├── paper/                      # Canonical compiled PDF, LaTeX source, and bibliography
│   ├── main.pdf
│   ├── main.tex
│   ├── references.bib
│   └── main.bbl
├── src/                        # C++ llama.cpp b9460 in-band RPI engine & CLI (Trigger-Payload Fusion + EOG-Priority)
├── tests/                      # C++ unit test suite (120/120 deterministic tests) & paired timing harness
├── scripts/                    # Experiment runners, data generators, and fail-closed CPU audit scripts
├── artifacts/research/         # Lightweight JSON/JSONL/summary audit ledgers cited in the paper (7.3 MB)
├── CMakeLists.txt              # C++ build configuration (targets llama.cpp b9460 headers & DLLs)
├── CITATION.cff                # Citation metadata
├── LICENSE                     # MIT License (code & scripts)
└── LICENSE-PAPER               # CC BY 4.0 License (paper, figures, and audit tables)
```

> **Excluded from this Git archive:** Large model checkpoints (`.safetensors`, `.gguf`, `.pt`), raw audio `.wav` recordings (including private single-speaker microphone captures), rendered PNG dumps, and external `$VL_ROOT` per-trial ledgers indexed by SHA-256 in Table 14 of `paper/main.pdf`.

---

## Building the C++ Core & Running Audits

### 1. Build & Run C++ Core Unit Tests (120/120)

The C++ core targets `llama.cpp` release **`b9460`** (`de6f727aaec7dc477629946d80c803a0bb7af0a1`). Unpack the `b9460` source under `vendor/llama.cpp-b9460/` and supply matching `llama.cpp` binaries:

```powershell
& .\scripts\build.ps1 -LlamaDir 'F:\llamacpp'
$env:PATH = 'F:\llamacpp;' + $env:PATH
.\out\build\Release\rtp_tests.exe --out artifacts\verification\selftest.json
```

### 2. Fail-Closed CPU Audits on Archived Ledgers

See Appendix A of [`paper/main.pdf`](paper/main.pdf) for the complete list of fail-closed audit commands and Table 14 SHA-256 manifests. Pure-CPU audits on the repository ledgers include:

```powershell
# Exhaustive 12,288-case A3+ oracle completeness proof (stdlib only)
python scripts/phase_e_world_and_a3plus.py --audit-only

# Suite-level fail-closed audits (require the project Python env with torch/peft/audio-header packages)
$PYTHON scripts/phase_f_time_sensitivity_showdown.py --mode audit
$PYTHON scripts/phase_f_fusion_2x2_microbench.py --audit-only
$PYTHON scripts/phase_f_human_bargein_eval.py --audit-only
$PYTHON scripts/phase_e_v6_blind_suite.py --mode audit-all
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{goD0S2026inband,
  author       = {goD0S},
  title        = {In-Band Runtime Primitives for Time-Sensitive Autoregressive Inference: State Acquisition, Dispatch Cost, and Deadline-Constrained Decisions},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.24721087},
  url          = {https://doi.org/10.5281/zenodo.24721087},
  howpublished = {\url{https://github.com/goD0S/in-band-runtime-primitives}},
}
```
