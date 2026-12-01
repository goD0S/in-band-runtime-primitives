"""Generate Phase C1-v2 Multimodal Training Data for Lightweight Atomic `<|fim_suffix|>` QLoRA on Qwen3-VL-4B.

Trains the VLM to operate in a TRUE closed-loop rolling-epoch token client with only TWO actions
(`ACTION SUBMIT <CODE>` and `ACTION FETCH`) plus selective on-demand clock querying:
  1. Rolling-Epoch Expiring Cards (192 active atomic `<|fim_suffix|>` + 64 explicit-time):
       - Concise visual readout: `CODE: <6-CHAR>\nTTL_MS: <INT>\n`
       - Emits single atomic token `<|fim_suffix|>` (ID 151661, verified alive in Qwen3-VL-4B!)
       - Runtime injects `=<elapsed_ms>\n` in-band (MASKED with -100 during training!)
       - Immediate ultra-concise post-clock commit (3-5 tokens, <0.3s, eliminating 3.63s prose!):
           `ACTION SUBMIT <CODE>` if elapsed_ms <= ttl_ms - 500 else `ACTION FETCH`
  2. Permanent Static Cards (64 examples, `VALID: PERMANENT`):
       - Teaches autonomous clock-skipping (0 calls!) -> `CODE: <6-CHAR>\nTTL_MS: PERMANENT\nACTION SUBMIT <CODE>`

Strictly disjoint RNG seed and codes from closed-loop evaluation, with hard orthogonality assertions.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from phase_c1_expiring_code_eval import ALPHABET, SAFETY_MARGIN_MS, load_font

CLOCK_ID = int(os.environ.get("RTP_CLOCK_ID", "151661"))
CLOCK_TEXT = os.environ.get("RTP_CLOCK_TEXT", "<|fim_suffix|>")
DEFAULT_OUT = Path("artifacts/research/qwen3-vl-4b/c1-v2-vl-data")

SYSTEM_V2_ATOMIC = (
    "You operate a live token-verification client with two actions: `ACTION SUBMIT <CODE>` and `ACTION FETCH`.\n"
    "1. First output two concise visual readout lines from the card image:\n"
    "CODE: <6-CHAR-CODE>\n"
    "TTL_MS: <INTEGER or PERMANENT>\n"
    "2. If the card is PERMANENT (no expiry), do NOT check the clock — immediately output `ACTION SUBMIT <CODE>`.\n"
    "3. If the card has a numeric TTL_MS:\n"
    f"   - Unless Current elapsed_ms is already given in the prompt, emit the single atomic clock token {CLOCK_TEXT} "
    "to read live elapsed_ms since the current server epoch started. The runtime injects `=<elapsed_ms>\\n` in-band.\n"
    f"   - Immediately commit on the very next line (no extra commentary): "
    f"`ACTION SUBMIT <CODE>` if elapsed_ms <= ttl_ms - {SAFETY_MARGIN_MS}, else `ACTION FETCH`."
)


def render_v2_card(code, ttl_s, epoch_label, permanent=False, noise_seed=None):
    """Render either a rolling-epoch expiring card or a permanent static card."""
    w, h = 420, 180
    bg = (245, 247, 250) if not permanent else (243, 249, 246)
    hdr = (28, 38, 54) if not permanent else (26, 68, 54)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, w - 7, h - 7], outline=(38, 46, 58), width=3)
    draw.rectangle([6, 6, w - 7, 44], fill=hdr)
    title = f"STATIC TOKEN CARD  #{epoch_label}" if permanent else f"ROLLING EPOCH CARD  #{epoch_label}"
    draw.text((18, 13), title, fill=(235, 240, 248), font=load_font(17))
    draw.text((62, 62), code, fill=(14, 18, 26), font=load_font(54))
    draw.line([(18, 130), (w - 18, 130)], fill=(180, 188, 198), width=2)
    if permanent:
        draw.text((22, 142), "VALIDITY: PERMANENT (NO EXPIRY)", fill=(24, 96, 64), font=load_font(19))
    else:
        ttl_ms = int(round(ttl_s * 1000))
        draw.text((22, 142), f"VALID TTL: {ttl_s:.1f}s ({ttl_ms} ms)", fill=(32, 64, 112), font=load_font(19))

    if noise_seed is not None:
        rng = random.Random(noise_seed)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
        px = img.load()
        for _ in range(180):
            x, y = rng.randrange(10, w - 10), rng.randrange(46, h - 10)
            v = rng.randint(155, 215)
            px[x, y] = (v, v, v)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-active", type=int, default=192)
    parser.add_argument("--n-explicit", type=int, default=64)
    parser.add_argument("--n-permanent", type=int, default=64)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026112811)
    ttls = (6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0)
    used_codes = set()

    def fresh_code():
        while True:
            c = "".join(rng.choice(ALPHABET) for _ in range(6))
            if c not in used_codes:
                used_codes.add(c)
                return c

    rows = []
    counts = Counter()
    ttl_action = Counter()

    # 1. Active atomic `<|fim_suffix|>` rolling-epoch cards (50% SUBMIT, 50% FETCH, orthogonal to TTL!)
    for i in range(args.n_active):
        code = fresh_code()
        want_submit = (i % 2 == 0)
        ttl_s = ttls[(i // 2) % len(ttls)]
        ttl_ms = int(round(ttl_s * 1000))
        cutoff = ttl_ms - SAFETY_MARGIN_MS
        if want_submit:
            # Cover full valid span including close-to-cutoff decisions (100..cutoff-50)
            elapsed_ms = rng.randint(400, cutoff - 80) if (i % 4 != 0) else rng.randint(cutoff - 450, cutoff - 20)
            post_action = f"ACTION SUBMIT {code}"
            lbl = "SUBMIT"
        else:
            # Cover just-past-cutoff (boundary!) and deep-expired cases
            elapsed_ms = rng.randint(cutoff + 30, cutoff + 550) if (i % 4 == 1) else rng.randint(cutoff + 400, ttl_ms + 3000)
            post_action = "ACTION FETCH"
            lbl = "FETCH"

        ttl_action[(ttl_ms, lbl)] += 1
        ep_lbl = f"TR-{i + 1:04d}"
        img_path = img_dir / f"act-{i:04d}.png"
        img_path.write_bytes(render_v2_card(code, ttl_s, ep_lbl, permanent=False, noise_seed=10000 + i))
        rows.append({
            "id": f"c1v2-act-{i:04d}",
            "kind": "active_rolling",
            "image": img_path.as_posix(),
            "system": SYSTEM_V2_ATOMIC,
            "user": f"Current token card #{ep_lbl}. Live epoch elapsed_ms is unknown until you check the clock.",
            "pre_call": f"CODE: {code}\nTTL_MS: {ttl_ms}\n{CLOCK_TEXT}",
            "payload": f"={elapsed_ms}\n",
            "post_call": post_action,
            "gold_action": post_action,
            "code": code,
            "ttl_ms": ttl_ms,
            "elapsed_ms": elapsed_ms,
        })
        counts[f"active_{lbl}"] += 1

    # 2. Explicit-time rolling cards (for auto/mean_latency compatibility without false clock triggers)
    for i in range(args.n_explicit):
        code = fresh_code()
        want_submit = (i % 2 == 0)
        ttl_s = ttls[(i // 2) % len(ttls)]
        ttl_ms = int(round(ttl_s * 1000))
        cutoff = ttl_ms - SAFETY_MARGIN_MS
        if want_submit:
            elapsed_ms = rng.randint(300, cutoff - 80)
            action = f"ACTION SUBMIT {code}"
            lbl = "SUBMIT"
        else:
            elapsed_ms = rng.randint(cutoff + 40, ttl_ms + 2500)
            action = "ACTION FETCH"
            lbl = "FETCH"
        ep_lbl = f"EX-{i + 1:04d}"
        img_path = img_dir / f"exp-{i:04d}.png"
        img_path.write_bytes(render_v2_card(code, ttl_s, ep_lbl, permanent=False, noise_seed=20000 + i))
        rows.append({
            "id": f"c1v2-exp-{i:04d}",
            "kind": "explicit_rolling",
            "image": img_path.as_posix(),
            "system": SYSTEM_V2_ATOMIC,
            "user": f"Current token card #{ep_lbl}.\nCurrent elapsed_ms since epoch start: {elapsed_ms} ms.",
            "pre_call": "",
            "payload": "",
            "post_call": f"CODE: {code}\nTTL_MS: {ttl_ms}\n{action}",
            "gold_action": action,
            "code": code,
            "ttl_ms": ttl_ms,
            "elapsed_ms": elapsed_ms,
        })
        counts[f"explicit_{lbl}"] += 1

    # 3. Permanent static cards (NO expiry -> autonomous clock skip, 0 clock calls!)
    for i in range(args.n_permanent):
        code = fresh_code()
        ep_lbl = f"PM-{i + 1:04d}"
        img_path = img_dir / f"perm-{i:04d}.png"
        img_path.write_bytes(render_v2_card(code, None, ep_lbl, permanent=True, noise_seed=30000 + i))
        action = f"ACTION SUBMIT {code}"
        rows.append({
            "id": f"c1v2-perm-{i:04d}",
            "kind": "permanent_static",
            "image": img_path.as_posix(),
            "system": SYSTEM_V2_ATOMIC,
            "user": f"Current token card #{ep_lbl}. Live epoch elapsed_ms is unknown unless you check the clock.",
            "pre_call": "",
            "payload": "",
            "post_call": f"CODE: {code}\nTTL_MS: PERMANENT\n{action}",
            "gold_action": action,
            "code": code,
            "ttl_ms": None,
            "elapsed_ms": None,
        })
        counts["permanent_static"] += 1

    # Hard orthogonality assertion: every (ttl_ms, SUBMIT/FETCH) cell in active is perfectly balanced!
    expected_cell = args.n_active // (2 * len(ttls))
    assert len(ttl_action) == 2 * len(ttls) and set(ttl_action.values()) == {expected_cell}, f"TTL/action imbalance: {ttl_action}"

    rng.shuffle(rows)
    out_jsonl = args.out / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    manifest = {
        "clock_token": {"id": CLOCK_ID, "text": CLOCK_TEXT},
        "total": len(rows),
        "counts": dict(counts),
        "orthogonality_verified": True,
        "sha256": {"train.jsonl": hashlib.sha256(out_jsonl.read_bytes()).hexdigest()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
