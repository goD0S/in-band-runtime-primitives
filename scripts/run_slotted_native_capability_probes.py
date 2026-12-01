"""Run matched native-capability probes on pristine stock vs deployed slotted GGUF+LoRA checkpoints.

Resolves Audit Issue #5 by binding every Table 10 row to an exact model GGUF,
exact LoRA adapter, exact input file, exact CLI command, and verbatim output log.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LL = Path("F:/llamacpp")
MMPROJ = Path("F:/AI/metatuned/qwen3-vl-4b-gguf/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")
STOCK_GGUF = Path("F:/AI/metatuned/qwen3-vl-4b-gguf/Qwen3VL-4B-Instruct-Q4_K_M.gguf")
P1_GGUF = Path("D:/rtp-export/p1-export/clean-marker-p1-Q4_K_M.gguf")
P1_LORA = Path("D:/rtp-export/p1-export/clean-marker-p1-lora-f16.gguf")
C1B_GGUF = Path("D:/rtp-export/c1b-export/clean-marker-p2-Q4_K_M.gguf")
C1B_LORA = Path("D:/rtp-export/c1b-export/clean-marker-p2-lora-f16.gguf")
IMG_GROUNDING = Path("E:/rtp-qwen3-vl4b-migration-20261201/native-capability-20261201/grounding-card.png")
IMG_VISION = Path("E:/rtp-qwen3-vl4b-migration-20261201/native-capability-20261201/vision-card.png")

OUT_DIR = ROOT / "artifacts/research/qwen3-vl-4b/audit-fixes-20261201/native-capability-slotted"

FIM_PROMPT = "<|fim_prefix|>def add(a, b):\n    <|fim_suffix|>\n    return a + b\n<|fim_middle|>"
CHAT_PROMPT = (
    "<|im_start|>system\nYou are a terse assistant.<|im_end|>\n"
    "<|im_start|>user\nReply with exactly the word READY.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
TOOL_PROMPT = (
    "<|im_start|>system\nYou can call tools. Use the tool call syntax when a tool is needed.<|im_end|>\n"
    "<|im_start|>user\nWhat is the live clock reading? Use a tool call.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
VIS_GROUNDING_PROMPT = "Read the 6-character code on this card. Then give its location as <|box_start|>x1, y1, x2, y2<|box_end|>."
VIS_CARD_PROMPT = "Read the 6-character code and TTL_MS on this card. Then give the card location as <|box_start|>x1, y1, x2, y2<|box_end|>."


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str]) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    log_path.write_text(
        f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\nWALL_MS: {ms}\n"
        f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
        encoding="utf-8",
    )
    # Extract clean generated body from stdout (fallback stderr if mtmd writes there)
    stdout_clean = proc.stdout.strip()
    return {
        "cmd": cmd,
        "exit_code": proc.returncode,
        "wall_ms": ms,
        "log_file": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        "stdout": stdout_clean,
        "stderr_tail": proc.stderr.strip()[-400:],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = str(LL) + os.pathsep + env.get("PATH", "")

    deployments = [
        ("stock_base", STOCK_GGUF, None),
        ("deployed_p1_slot_lora", P1_GGUF, P1_LORA),
        ("deployed_c1b_slot_lora", C1B_GGUF, C1B_LORA),
    ]

    inputs_meta = {
        "grounding_card_png": {"path": str(IMG_GROUNDING), "sha256": sha256_short(IMG_GROUNDING), "true_code": "SDHCEE"},
        "vision_card_png": {"path": str(IMG_VISION), "sha256": sha256_short(IMG_VISION), "true_code": "7K3M9Q", "true_ttl_ms": 8500},
    }

    summary = {
        "schema": "rtp-qwen3-vl4b-native-capability-audit-fix-v1",
        "mmproj": str(MMPROJ),
        "inputs": inputs_meta,
        "deployments": {},
    }

    for dep_name, gguf, lora in deployments:
        print(f"\n=== Running native capability probes for {dep_name} ===", flush=True)
        dep_dir = OUT_DIR / dep_name
        dep_dir.mkdir(parents=True, exist_ok=True)
        lora_args = ["--lora", str(lora)] if lora is not None else []
        dep_res = {
            "model_gguf": str(gguf),
            "lora_gguf": str(lora) if lora is not None else None,
            "probes": {},
        }

        # 1. FIM
        cmd_fim = [
            str(LL / "llama-completion.exe"), "-m", str(gguf), *lora_args,
            "-p", FIM_PROMPT, "-n", "24", "--temp", "0", "-ngl", "99",
            "--no-display-prompt", "--simple-io", "-no-cnv",
        ]
        r_fim = run_cmd(cmd_fim, dep_dir / "fim.log", env)
        dep_res["probes"]["fim"] = r_fim
        print(f"  [fim] exit={r_fim['exit_code']} out={r_fim['stdout'][:120]!r}", flush=True)

        # 2. ChatML
        cmd_chat = [
            str(LL / "llama-completion.exe"), "-m", str(gguf), *lora_args,
            "-p", CHAT_PROMPT, "-n", "8", "--temp", "0", "-ngl", "99",
            "--no-display-prompt", "--simple-io", "-no-cnv",
        ]
        r_chat = run_cmd(cmd_chat, dep_dir / "chat.log", env)
        dep_res["probes"]["chat"] = r_chat
        print(f"  [chat] exit={r_chat['exit_code']} out={r_chat['stdout'][:120]!r}", flush=True)

        # 3. Tool call smoke
        cmd_tool = [
            str(LL / "llama-completion.exe"), "-m", str(gguf), *lora_args,
            "-p", TOOL_PROMPT, "-n", "48", "--temp", "0", "-ngl", "99",
            "--no-display-prompt", "--simple-io", "-no-cnv",
        ]
        r_tool = run_cmd(cmd_tool, dep_dir / "tool.log", env)
        dep_res["probes"]["tool"] = r_tool
        print(f"  [tool] exit={r_tool['exit_code']} out={r_tool['stdout'][:120]!r}", flush=True)

        # 4. Vision grounding-card.png (SDHCEE)
        cmd_vg = [
            str(LL / "llama-mtmd-cli.exe"), "-m", str(gguf), *lora_args,
            "--mmproj", str(MMPROJ), "--image", str(IMG_GROUNDING),
            "--image-min-tokens", "1024", "-p", VIS_GROUNDING_PROMPT, "-n", "64", "--temp", "0",
        ]
        r_vg = run_cmd(cmd_vg, dep_dir / "vision_grounding.log", env)
        dep_res["probes"]["vision_grounding_sdhcee"] = r_vg
        print(f"  [vision_grounding] exit={r_vg['exit_code']} out={r_vg['stdout'][:140]!r}", flush=True)

        # 5. Vision vision-card.png (7K3M9Q / 8500)
        cmd_vc = [
            str(LL / "llama-mtmd-cli.exe"), "-m", str(gguf), *lora_args,
            "--mmproj", str(MMPROJ), "--image", str(IMG_VISION),
            "--image-min-tokens", "1024", "-p", VIS_CARD_PROMPT, "-n", "64", "--temp", "0",
        ]
        r_vc = run_cmd(cmd_vc, dep_dir / "vision_card_7k3m9q.log", env)
        dep_res["probes"]["vision_card_7k3m9q"] = r_vc
        print(f"  [vision_card_7k3m9q] exit={r_vc['exit_code']} out={r_vc['stdout'][:140]!r}", flush=True)

        summary["deployments"][dep_name] = dep_res

    out_json = OUT_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved native capability audit summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
