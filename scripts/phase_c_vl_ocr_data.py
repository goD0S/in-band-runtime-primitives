"""Generate Phase C benign multimodal dataset: Synthetic Noisy Industrial Serial-Label / Shipping-SKU OCR.

Each parcel item has:
  - A ground-truth alphanumeric warehouse code (e.g., 'LOT-7K4M-92', avoiding ambiguous 0/O/1/I).
  - A degraded 'preview' PNG (tilted, low contrast, scan-line/speckle noise, mild blur) used by FAST_OCR.
  - A clean high-resolution 'zoom' PNG (high contrast, centered label) fetched on demand by DEEP_OCR
    under simulated variable network latency.

Completely benign industrial/warehouse OCR benchmark (no CAPTCHAs or anti-bot challenges).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_OUT = Path("artifacts/research/qwen3-vl-4b/ocr-labels-data")
PREFIXES = ("LOT", "SKU", "TAG", "BOX", "BIN", "WAF")
ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
BAYS = ("BAY-A1", "BAY-B4", "BAY-C2", "BAY-D7", "DOCK-03", "LINE-09")


def load_font(size):
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_code(rng):
    prefix = rng.choice(PREFIXES)
    mid = "".join(rng.choice(ALPHABET) for _ in range(4))
    tail = "".join(rng.choice("23456789") for _ in range(2))
    return f"{prefix}-{mid}-{tail}"


def render_clean_label(code, bay, weight_kg, rng):
    """High-resolution clean warehouse shipping label for DEEP_OCR."""
    w, h = 448, 224
    img = Image.new("RGB", (w, h), (248, 249, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, w - 9, h - 9], outline=(35, 40, 48), width=3)
    draw.rectangle([8, 8, w - 9, 50], fill=(30, 45, 70))

    font_hdr = load_font(20)
    font_big = load_font(44)
    font_sub = load_font(18)

    draw.text((22, 16), f"WAREHOUSE PARCEL MANIFEST   {bay}", fill=(255, 255, 255), font=font_hdr)
    draw.text((28, 82), code, fill=(12, 16, 24), font=font_big)
    draw.line([(22, 148), (w - 22, 148)], fill=(150, 158, 168), width=2)
    draw.text((24, 164), f"WT: {weight_kg:.1f} KG   QA: OK", fill=(55, 65, 78), font=font_sub)

    # Decorative non-data linear barcode bars at bottom right
    x = 292
    for i in range(26):
        bw = 2 if (i + rng.randint(0, 1)) % 2 == 0 else 4
        if x + bw < w - 20:
            draw.rectangle([x, 158, x + bw - 1, 198], fill=(25, 28, 34))
        x += bw + 2
    return img


def render_noisy_preview(clean_img, rng):
    """Degraded low-res / tilted / noisy camera snapshot for FAST_OCR."""
    # Aggressive downsample simulates fast low-bandwidth warehouse scanner thumbnail
    small = clean_img.resize((152, 76), resample=Image.Resampling.BILINEAR)
    img = small.resize((384, 192), resample=Image.Resampling.BILINEAR)

    # Camera tilt & dim lighting
    angle = rng.uniform(-7.0, 7.0)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(205, 202, 196))

    # Motion/focus blur + sensor noise + diagonal glare streak
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.3, 1.9)))
    px = img.load()
    w, h = img.size
    dim = rng.uniform(0.72, 0.88)
    glare_y0 = rng.randint(40, 120)
    for y in range(h):
        scan_bias = -16 if (y % 5 == 0) else 0
        for x in range(w):
            r, g, b = px[x, y]
            glare = 22 if abs((y - glare_y0) - int(0.12 * x)) < 10 else 0
            noise = rng.randint(-24, 24) + scan_bias + glare
            px[x, y] = (
                max(0, min(255, int(r * dim) + noise)),
                max(0, min(255, int(g * dim) + noise)),
                max(0, min(255, int(b * dim) + noise)),
            )
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026112750)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    items = []
    used = set()
    for idx in range(args.count):
        code = make_code(rng)
        while code in used:
            code = make_code(rng)
        used.add(code)
        bay = BAYS[idx % len(BAYS)]
        weight = round(rng.uniform(1.2, 28.5), 1)

        clean = render_clean_label(code, bay, weight, rng)
        noisy = render_noisy_preview(clean, rng)

        clean_path = img_dir / f"parcel-{idx:03d}-deep.png"
        noisy_path = img_dir / f"parcel-{idx:03d}-fast.png"
        clean.save(clean_path)
        noisy.save(noisy_path)

        # Simulated random network fetch latencies (ms) for fetching high-res deep crop vs fast preview
        net_profile = ("low", "medium", "spike")[idx % 3]
        if net_profile == "low":
            fast_fetch_ms = rng.randint(150, 350)
            deep_fetch_ms = rng.randint(500, 950)
        elif net_profile == "medium":
            fast_fetch_ms = rng.randint(300, 650)
            deep_fetch_ms = rng.randint(1200, 2100)
        else:
            fast_fetch_ms = rng.randint(450, 900)
            deep_fetch_ms = rng.randint(2400, 3800)

        items.append({
            "id": f"parcel-{idx:03d}",
            "code": code,
            "bay": bay,
            "weight_kg": weight,
            "net_profile": net_profile,
            "fast_fetch_ms": fast_fetch_ms,
            "deep_fetch_ms": deep_fetch_ms,
            "fast_image": str(noisy_path.as_posix()),
            "deep_image": str(clean_path.as_posix()),
        })

    jsonl_path = args.out / "parcels.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, separators=(",", ":")) + "\n")

    manifest = {
        "task": "benign_industrial_serial_label_ocr",
        "count": len(items),
        "seed": args.seed,
        "sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
