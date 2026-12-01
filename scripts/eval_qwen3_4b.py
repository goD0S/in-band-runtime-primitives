"""Unified Qwen3-4B-Instruct-2507 evaluator for P0 (timing), P1 (atomic), and P2 (free-CoT + sandbox).

Reuses the exact audited grading, summarization, and sandbox worker implementations from
research_timing.py, p1_atomic_eval.py, and p2_cot_deadline_eval.py, switching only:
  1. Chat template -> Qwen3-4B native (ends with '<|im_start|>assistant\\n', no '<think>').
  2. Atomic token IDs -> loaded from artifacts/research/qwen3-4b/atomic-tokens.json (151648..151651).
  3. Default GGUF model -> F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("F:/AI/metatuned/qwen3-4b-instruct-2507-Q4_K_M.gguf")
DEFAULT_BACKEND = Path("F:/llamacpp")
ATOMIC_JSON = ROOT / "artifacts/research/qwen3-4b/atomic-tokens.json"


def qwen3_chat(system, user, examples=()):
    text = f"<|im_start|>system\n{system}<|im_end|>\n"
    for question, response in examples:
        text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{response}\n"
    return text + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def load_qwen3_atomic_tokens(path=ATOMIC_JSON):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data["atomic_tokens"]
    return {k: {"id": int(v["id"]), "text": v["text"]} for k, v in raw.items()}


def remap_system(system_text, tokens):
    return (
        system_text
        .replace("<|box_start|>", tokens["clock"]["text"])
        .replace("<|box_end|>", tokens["rand3"]["text"])
        .replace("<|quad_start|>", tokens["rand4"]["text"])
        .replace("<|quad_end|>", tokens["rand5"]["text"])
    )


def pop_atomic_tokens_arg(rest):
    path = ATOMIC_JSON
    cleaned = []
    i = 0
    while i < len(rest):
        if rest[i] == "--atomic-tokens" and i + 1 < len(rest):
            path = Path(rest[i + 1])
            i += 2
        else:
            cleaned.append(rest[i])
            i += 1
    return path, cleaned


def run_timing(rest):
    import prelora_data
    import research_timing_data
    import research_timing

    prelora_data.chat = qwen3_chat
    research_timing_data.chat = qwen3_chat

    if "--model" not in rest:
        rest = ["--model", str(DEFAULT_MODEL)] + rest
    sys.argv = ["eval_qwen3_4b.py timing"] + rest
    research_timing.main()


def run_p1(rest):
    import prelora_data
    import p1_atomic_data
    import p1_atomic_eval

    tok_path, rest = pop_atomic_tokens_arg(rest)
    tokens = load_qwen3_atomic_tokens(tok_path)
    prelora_data.chat = qwen3_chat
    p1_atomic_data.chat = qwen3_chat
    p1_atomic_data.SYSTEM = remap_system(p1_atomic_data.SYSTEM, tokens)
    p1_atomic_data.ATOMIC_TOKENS.clear()
    p1_atomic_data.ATOMIC_TOKENS.update(tokens)
    p1_atomic_eval.ATOMIC_TOKENS = p1_atomic_data.ATOMIC_TOKENS
    p1_atomic_eval.TOKEN_KEYS = {token["id"]: key for key, token in tokens.items()}

    if "--model" not in rest:
        rest = ["--model", str(DEFAULT_MODEL)] + rest
    sys.argv = ["eval_qwen3_4b.py p1"] + rest
    p1_atomic_eval.main()


def run_p2(rest):
    import prelora_data
    import p1_atomic_data
    import p2_cot_deadline_data
    import p2_cot_deadline_eval

    tok_path, rest = pop_atomic_tokens_arg(rest)
    tokens = load_qwen3_atomic_tokens(tok_path)
    clock_id = tokens["clock"]["id"]
    clock_text = tokens["clock"]["text"]

    prelora_data.chat = qwen3_chat
    p1_atomic_data.chat = qwen3_chat
    p2_cot_deadline_data.chat = qwen3_chat
    p2_cot_deadline_eval.chat = qwen3_chat
    p2_cot_deadline_data.SYSTEM = remap_system(p2_cot_deadline_data.SYSTEM, tokens)
    p2_cot_deadline_eval.SYSTEM = p2_cot_deadline_data.SYSTEM
    p2_cot_deadline_data.CLOCK_ID = clock_id
    p2_cot_deadline_data.CLOCK_TEXT = clock_text
    p2_cot_deadline_eval.CLOCK_ID = clock_id

    if "--model" not in rest:
        rest = ["--model", str(DEFAULT_MODEL)] + rest
    sys.argv = ["eval_qwen3_4b.py p2"] + rest
    p2_cot_deadline_eval.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("subcommand", choices=("timing", "p1", "p2"))
    args, rest = parser.parse_known_args()
    if args.subcommand == "timing":
        run_timing(rest)
    elif args.subcommand == "p1":
        run_p1(rest)
    else:
        run_p2(rest)


if __name__ == "__main__":
    main()
