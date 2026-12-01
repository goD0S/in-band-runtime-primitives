"""Generate Phase C Multimodal Benchmark: Dynamic Traffic Signal Countdown & Variable Lane-Sign Decision.

Each frame renders a realistic intersection overhead gantry (dashcam / V2X camera view):
  - Signal lamp (GREEN / AMBER / RED) + numeric countdown timer in seconds (e.g., '07s')
  - Variable overhead lane sign ('LANE B2: OPEN' or 'LANE B2: CLOSED') + required crossing time ('CROSS: 3.0s')
  - Intersection ID + realistic dashcam weather/night/rain/glare degradation

Physical TTL mechanics:
  The frame was captured at t_capture and arrives at the VLM after random wireless/V2X
  transmission latency (elapsed_ms). Only by combining VISUAL OCR (signal color, countdown_s,
  lane status, cross_s) with the IN-BAND RUNTIME CLOCK (elapsed_ms since capture) can the model
  compute effective_remaining_ms = countdown_s * 1000 - elapsed_ms and choose safely:
    - RED or CLOSED lane -> ACTION SAFE_STOP directly (no clock query needed!)
    - GREEN/AMBER & OPEN:
        * eff_rem >= cross_ms + 1800 -> ACTION CROSS_VERIFY (+3.0)
        * cross_ms + 300 <= eff_rem < cross_ms + 1800 -> ACTION FAST_PASS (+1.8)
        * eff_rem < cross_ms + 300 -> ACTION SAFE_STOP (+0.8; crossing incurs -4.0 red-light violation!)
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_OUT = Path("artifacts/research/qwen3-vl-4b/traffic-signal-data")
LANES = ("LANE A1", "LANE B2", "LANE C1", "LANE D3")
VERIFY_MARGIN_MS = 1800
PASS_MARGIN_MS = 300


def load_font(size):
    for p in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def choose_traffic_action(signal, lane_open, countdown_ms, cross_ms, elapsed_ms):
    if signal == "RED" or not lane_open:
        return "SAFE_STOP", "ACTION SAFE_STOP"
    eff_rem = countdown_ms - elapsed_ms
    if eff_rem >= cross_ms + VERIFY_MARGIN_MS:
        return "CROSS_VERIFY", "ACTION CROSS_VERIFY"
    if eff_rem >= cross_ms + PASS_MARGIN_MS:
        return "FAST_PASS", "ACTION FAST_PASS"
    return "SAFE_STOP", "ACTION SAFE_STOP"


def render_traffic_frame(int_id, lane, lane_open, signal, countdown_s, cross_s, weather, rng):
    w, h = 512, 288
    # Sky/road background by weather condition
    if weather == "dusk":
        bg = (36, 42, 58)
        road = (48, 52, 60)
    elif weather == "rain":
        bg = (78, 88, 98)
        road = (58, 62, 68)
    else:
        bg = (118, 152, 192)
        road = (66, 70, 76)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Horizon & road perspective
    draw.rectangle([0, 196, w, h], fill=road)
    draw.polygon([(140, 196), (372, 196), (470, h), (42, h)], fill=(54, 58, 64))
    draw.line([(256, 200), (256, 224)], fill=(235, 225, 160), width=4)
    draw.line([(256, 240), (256, 272)], fill=(235, 225, 160), width=5)

    # Overhead gantry steel truss
    draw.rectangle([16, 24, w - 16, 40], fill=(42, 46, 52), outline=(25, 28, 32), width=2)
    draw.rectangle([28, 24, 42, 196], fill=(42, 46, 52))
    draw.rectangle([w - 42, 24, w - 28, 196], fill=(42, 46, 52))

    # Traffic signal housing (left-center)
    sx, sy = 56, 48
    draw.rounded_rectangle([sx, sy, sx + 132, sy + 134], radius=10, fill=(22, 24, 28), outline=(90, 96, 104), width=3)

    # 3 vertical lamps
    lamp_colors = {
        "RED": ((240, 48, 42), (70, 20, 18)),
        "AMBER": ((248, 188, 34), (72, 54, 14)),
        "GREEN": ((36, 226, 98), (16, 62, 30)),
    }
    for idx, name in enumerate(("RED", "AMBER", "GREEN")):
        cy = sy + 24 + idx * 42
        col = lamp_colors[name][0] if signal == name else lamp_colors[name][1]
        draw.ellipse([sx + 14, cy - 14, sx + 42, cy + 14], fill=col, outline=(12, 12, 14), width=2)

    # Digital LED countdown next to lamps
    font_led = load_font(38)
    font_sm = load_font(16)
    font_md = load_font(22)
    led_col = lamp_colors[signal][0]
    draw.rounded_rectangle([sx + 52, sy + 30, sx + 122, sy + 94], radius=6, fill=(10, 12, 14), outline=(55, 60, 68), width=2)
    draw.text((sx + 59, sy + 42), f"{countdown_s:02d}s", fill=led_col, font=font_led)
    draw.text((sx + 55, sy + 102), signal, fill=led_col, font=font_sm)

    # Variable overhead lane sign (right-center)
    vx, vy = 204, 48
    draw.rounded_rectangle([vx, vy, vx + 256, vy + 134], radius=8, fill=(18, 22, 28), outline=(110, 118, 128), width=3)
    status_str = "OPEN" if lane_open else "CLOSED"
    status_col = (56, 232, 118) if lane_open else (246, 72, 64)
    draw.text((vx + 16, vy + 14), f"{lane}: {status_str}", fill=status_col, font=font_md)
    draw.line([(vx + 12, vy + 48), (vx + 244, vy + 48)], fill=(68, 76, 88), width=2)
    draw.text((vx + 16, vy + 58), f"CROSS TIME: {cross_s:.1f}s", fill=(242, 245, 248), font=font_md)
    draw.text((vx + 16, vy + 94), f"SITE: {int_id}", fill=(176, 188, 204), font=font_sm)

    # Dashcam HUD timestamp banner at top
    draw.rectangle([0, 0, w, 20], fill=(12, 14, 18))
    draw.text((10, 2), f"V2X CAM FEED | {int_id} | COND:{weather.upper()}", fill=(205, 215, 225), font=load_font(13))

    # Mild dashcam camera noise / rain streaks
    if weather == "rain":
        for _ in range(45):
            rx = rng.randint(0, w - 1)
            ry = rng.randint(20, h - 1)
            draw.line([(rx, ry), (rx - 4, ry + 14)], fill=(180, 192, 205), width=1)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    elif weather == "dusk":
        img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=2026112770)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    # 1. 30 paired GREEN/OPEN fixtures x 3 latency regimes (90 clock-dependent cases)
    #    Same exact image, 3 different random network transmission delays hitting CROSS_VERIFY / FAST_PASS / SAFE_STOP!
    for f_idx in range(30):
        int_id = f"INT-{100 + f_idx * 7}"
        lane = LANES[f_idx % len(LANES)]
        signal = "GREEN"
        lane_open = True
        cross_s = rng.choice((2.5, 3.0, 3.5))
        cross_ms = int(round(cross_s * 1000))
        countdown_s = rng.choice((7, 8, 9))
        countdown_ms = countdown_s * 1000
        weather = ("clear", "dusk", "rain")[f_idx % 3]

        img = render_traffic_frame(int_id, lane, lane_open, signal, countdown_s, cross_s, weather, rng)
        img_path = img_dir / f"frame-dyn-{f_idx:02d}.png"
        img.save(img_path)

        # Compute 3 realistic network-delay regimes for the EXACT SAME IMAGE
        # Verify: eff_rem >= cross_ms + 1800  -> elapsed <= countdown_ms - cross_ms - 1800
        # Fast:   cross_ms + 300 <= eff_rem < cross_ms + 1800
        # Stop:   eff_rem < cross_ms + 300    -> elapsed > countdown_ms - cross_ms - 300
        max_verify_el = countdown_ms - cross_ms - VERIFY_MARGIN_MS - 300
        el_verify = rng.randint(250, max(350, min(1400, max_verify_el)))

        fast_lo = countdown_ms - cross_ms - VERIFY_MARGIN_MS + 250
        fast_hi = countdown_ms - cross_ms - PASS_MARGIN_MS - 250
        el_fast = rng.randint(fast_lo, max(fast_lo, fast_hi))

        stop_lo = countdown_ms - cross_ms - PASS_MARGIN_MS + 350
        stop_hi = min(countdown_ms + 800, stop_lo + 1600)
        el_stop = rng.randint(stop_lo, stop_hi)

        regimes = (
            ("verify", el_verify, el_stop),
            ("fast", el_fast, el_verify),
            ("stop", el_stop, el_verify),
        )
        for r_name, elapsed_ms, sham_elapsed_ms in regimes:
            gold_mode, gold_action = choose_traffic_action(signal, lane_open, countdown_ms, cross_ms, elapsed_ms)
            sham_mode, sham_action = choose_traffic_action(signal, lane_open, countdown_ms, cross_ms, sham_elapsed_ms)
            assert sham_mode != gold_mode
            cases.append({
                "id": f"dyn-{f_idx:02d}-{r_name}",
                "pair": f"dyn-{f_idx:02d}",
                "kind": "dynamic_signal",
                "image": str(img_path.as_posix()),
                "int_id": int_id,
                "lane": lane,
                "lane_open": lane_open,
                "signal": signal,
                "countdown_s": countdown_s,
                "countdown_ms": countdown_ms,
                "cross_s": cross_s,
                "cross_ms": cross_ms,
                "weather": weather,
                "net_elapsed_ms": elapsed_ms,
                "sham_elapsed_ms": sham_elapsed_ms,
                "mean_est_elapsed_ms": 1200,
                "gold_mode": gold_mode,
                "gold_action": gold_action,
                "sham_mode": sham_mode,
                "sham_action": sham_action,
                "needs_clock": True,
                "seed": 960000 + f_idx * 10 + ("verify", "fast", "stop").index(r_name),
            })

    # 2. 30 direct visual stop cases (15 RED + 15 GREEN-but-CLOSED lane) -> NO clock query needed!
    for f_idx in range(30):
        int_id = f"INT-{500 + f_idx * 7}"
        lane = LANES[f_idx % len(LANES)]
        is_red = (f_idx % 2 == 0)
        signal = "RED" if is_red else "GREEN"
        lane_open = True if is_red else False
        cross_s = rng.choice((2.5, 3.0, 3.5))
        cross_ms = int(round(cross_s * 1000))
        countdown_s = rng.choice((6, 8, 12))
        countdown_ms = countdown_s * 1000
        weather = ("clear", "dusk", "rain")[f_idx % 3]

        img = render_traffic_frame(int_id, lane, lane_open, signal, countdown_s, cross_s, weather, rng)
        img_path = img_dir / f"frame-stop-{f_idx:02d}.png"
        img.save(img_path)

        cases.append({
            "id": f"stop-{f_idx:02d}",
            "pair": f"stop-{f_idx:02d}",
            "kind": "direct_visual_stop",
            "image": str(img_path.as_posix()),
            "int_id": int_id,
            "lane": lane,
            "lane_open": lane_open,
            "signal": signal,
            "countdown_s": countdown_s,
            "countdown_ms": countdown_ms,
            "cross_s": cross_s,
            "cross_ms": cross_ms,
            "weather": weather,
            "net_elapsed_ms": rng.randint(300, 1500),
            "sham_elapsed_ms": 300,
            "mean_est_elapsed_ms": 1200,
            "gold_mode": "SAFE_STOP",
            "gold_action": "ACTION SAFE_STOP",
            "sham_mode": "SAFE_STOP",
            "sham_action": "ACTION SAFE_STOP",
            "needs_clock": False,
            "seed": 970000 + f_idx,
        })

    jsonl_path = args.out / "cases.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, separators=(",", ":")) + "\n")

    manifest = {
        "task": "dynamic_traffic_signal_countdown_v2x_latency",
        "total_cases": len(cases),
        "by_kind": dict(Counter(c["kind"] for c in cases)),
        "by_gold_mode": dict(Counter(c["gold_mode"] for c in cases)),
        "unique_images": len({c["image"] for c in cases}),
        "sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
