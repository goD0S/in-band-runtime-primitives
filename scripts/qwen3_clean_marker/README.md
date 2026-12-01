# Qwen3-4B clean-marker reproduction

Self-contained scripts and artifacts for replacing Qwen3-4B's pretrained
vision/FIM control tokens with dedicated unallocated rows **151669–151672**,
mirroring the LFM3 single-row sparse-unfreezing technique.

- `prepare.py` — CPU-only tokenizer surgery and marker-only dataset re-render.
- `train.py` — 4-bit QLoRA + FP32 slot rows, bit-exact native-row guard.
- `export.py` — slot-baked GGUF + LoRA GGUF, matched clean base (`--mode base`),
  tokenizer and Q8_0 row audit.
- `evaluate.py` — wrappers around the frozen Study 2 harnesses.
- `smoke.py` — proves the deployed model *samples* token 151669.
- `audit.py` — offline/training/export/eval gates.
- `RUNBOOK.md` — exact offline and future GPU-worker commands.
- `spec.py` — marker registry and frozen artifact layout.

Start with `RUNBOOK.md`.  Artifacts live in
`artifacts/research/qwen3-4b-clean-marker/`; the legacy
`artifacts/research/qwen3-4b/` tree and `paper/` are read-only.
