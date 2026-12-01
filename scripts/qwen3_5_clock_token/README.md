# Qwen3.5-4B clock-token migration (P2-CoT-v2 → id 248077)

Migrates the frozen 1,024-row P2-CoT-v2 SFT set from Qwen3-4B (clock marker
`<|fim_suffix|>`, id 151661) onto Qwen3.5-4B's dedicated row 248077, spelled
`<|rtp_clock|>`.

Qwen3.5-4B reuses `<|fim_suffix|>` as a *native* FIM token (248062), so the
marker must move to a free row. The tokenizer ends at 248076, and the model
allocates 248320 embedding rows with tied input/output weights, so adding one
token needs no matrix resize.

Unlike a pure ID remap, this migration re-tokenizes every segment with the
Qwen3.5 tokenizer: Qwen3-4B token IDs are not valid on the Qwen3.5 vocabulary.

## Commands (CPU only)

```powershell
Set-Location <repo>
python scripts\qwen3_5_clock_token\migrate.py   # writes artifacts/research/qwen3.5-4b/p2-cot-v2-clock-token/
python scripts\qwen3_5_clock_token\verify.py    # read-only; writes nothing
python -m unittest discover -s tests -p "test_qwen3_5_clock_token.py" -v
```

## Preserved invariants

* row `id`, `kind`, order, and count (1,024; 640 / 192 / 192 by kind),
* every segment's text up to the marker literal (checked by exact inverse swap),
* segment source and order, so a token is supervised iff its segment is sampled,
* prompt and host-`injected` spans stay at -100,
* exactly 640 supervised clock tokens and 1,024 masked prompt mentions,
* no legacy id 151661 and no native FIM token 248062 in any sample,
* `heldout-cases.jsonl` is byte-identical to the Qwen3-4B source.

## Non-goals

No training, no weight edits, no GGUF export, no GPU. The slot vector and
embedding/output row for 248077 are created by the training step, not here.

## Pilot

`train.py`, `text_model.py`, `export.py`, `gguf_checks.py`, and `pilot_checks.py`
implement the offline Qwen3.5-4B QLoRA pilot (NF4 base, text-only forward, one
FP32 shared row at 248077). See [RUNBOOK.md](RUNBOOK.md) for the exact stage,
train, export (Q8_0 primary / Q6_K fallback), and matched capability/trigger
commands. CPU-only checks:

```powershell
python -m unittest discover -s tests -p "test_qwen3_5_pilot.py" -v
python scripts\qwen3_5_clock_token\train.py --dry-run
```
