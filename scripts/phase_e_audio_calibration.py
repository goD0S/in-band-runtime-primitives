#!/usr/bin/env python3
"""
Phase E Step 1: Real Windows WASAPI Audio Clock & Impulse Calibration Probe.

Measures true playback->capture round-trip latency, PortAudio `outputBufferDacTime` /
`inputBufferAdcTime` prediction residual (p50/p95/max), clock drift (ppm), and
inter-bus channel isolation across two separated Windows WASAPI audio routes:
  - Route 1 (Assistant Playback Bus): VoiceMeeter Input -> VoiceMeeter Output (WASAPI)
  - Route 2 (User Barge-In Bus):      Voicemod Line     -> Voicemod Mic       (WASAPI)

Directly satisfies Astra's calibration requirement:
  - Never assume `<10 ms` hardware clock precision without measuring impulse residuals.
  - Keep system playback and user barge-in on strictly separated routes so echo-cancel
    reference contains ONLY system playback.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "research" / "phase-e"


def find_wasapi_device(substr: str, kind: str) -> tuple[int, dict]:
    """Locate a Windows WASAPI input or output device by substring."""
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        api_name = hostapis[dev["hostapi"]]["name"]
        if "WASAPI" not in api_name:
            continue
        if substr.lower() not in dev["name"].lower():
            continue
        if kind == "out" and dev["max_output_channels"] >= 1:
            return idx, dev
        if kind == "in" and dev["max_input_channels"] >= 1:
            return idx, dev
    raise RuntimeError(f"Could not find WASAPI {kind} device matching {substr!r}")


def make_chirp_pulse(sr: int, dur_s: float = 0.025, f0: float = 800.0, f1: float = 4200.0) -> np.ndarray:
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr
    phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * (t ** 2) / dur_s)
    win = np.hanning(n)
    sig = 0.45 * np.sin(phase) * win
    return sig.astype(np.float32)


def calibrate_route(
    out_idx: int,
    in_idx: int,
    sr: int,
    label: str,
    n_pulses: int = 16,
    interval_s: float = 0.55,
    block_ms: int = 20,
) -> dict:
    """Stream a coded chirp train over WASAPI OutputStream while capturing on WASAPI InputStream."""
    blocksize = int(round(sr * block_ms / 1000.0))
    pulse = make_chirp_pulse(sr)
    pulse_len = len(pulse)
    interval_samples = int(round(sr * interval_s))
    lead_in_samples = int(round(sr * 0.30))
    tail_samples = int(round(sr * 0.40))

    pulse_starts = [lead_in_samples + k * interval_samples for k in range(n_pulses)]
    total_out_samples = pulse_starts[-1] + pulse_len + tail_samples
    tx_buf = np.zeros(total_out_samples, dtype=np.float32)
    for st in pulse_starts:
        tx_buf[st : st + pulse_len] = pulse

    # Track output callback timing anchored to monotonic clock
    out_cursor = {"pos": 0}
    out_blocks = []  # (start_sample, mono_s, current_time, dac_time)
    in_blocks = []   # (start_sample, mono_s, current_time, adc_time, chunk)
    in_cursor = {"pos": 0}
    status_flags = {"out_underflow": 0, "in_overflow": 0}

    def cb_out(outdata, frames, time_info, status):
        now_m = time.perf_counter()
        if status:
            status_flags["out_underflow"] += 1
        pos = out_cursor["pos"]
        out_blocks.append((pos, now_m, float(time_info.currentTime), float(time_info.outputBufferDacTime)))
        end = min(pos + frames, total_out_samples)
        n_copy = max(0, end - pos)
        outdata.fill(0.0)
        if n_copy > 0:
            mono_slice = tx_buf[pos:end]
            outdata[:n_copy, 0] = mono_slice
            if outdata.shape[1] > 1:
                outdata[:n_copy, 1] = mono_slice
        out_cursor["pos"] = pos + frames

    def cb_in(indata, frames, time_info, status):
        now_m = time.perf_counter()
        if status:
            status_flags["in_overflow"] += 1
        pos = in_cursor["pos"]
        mono = indata[:, 0].copy()
        in_blocks.append((pos, now_m, float(time_info.currentTime), float(time_info.inputBufferAdcTime), mono))
        in_cursor["pos"] = pos + frames

    with sd.InputStream(
        device=in_idx, samplerate=sr, channels=2, dtype="float32", blocksize=blocksize, callback=cb_in
    ), sd.OutputStream(
        device=out_idx, samplerate=sr, channels=2, dtype="float32", blocksize=blocksize, callback=cb_out
    ):
        while out_cursor["pos"] < total_out_samples + blocksize * 4:
            time.sleep(0.01)
        time.sleep(0.15)

    rx_mono = np.concatenate([b[4] for b in in_blocks], axis=0)
    # Matched-filter correlation (normalized)
    pulse_norm = float(np.linalg.norm(pulse))
    corr = np.correlate(rx_mono.astype(np.float64), pulse.astype(np.float64), mode="valid")

    # Helper: map sample index -> wall-clock monotonic time using enclosing callback block
    def sample_to_out_times(sample_idx: int) -> tuple[float, float]:
        """Returns (callback_queued_mono_s, dac_predicted_mono_s) for output sample."""
        blk = None
        for b in out_blocks:
            if b[0] <= sample_idx:
                blk = b
            else:
                break
        if blk is None:
            blk = out_blocks[0]
        s0, mono_s, cur_t, dac_t = blk
        dt_in_blk = (sample_idx - s0) / float(sr)
        dac_offset_s = dac_t - cur_t
        return mono_s + dt_in_blk, mono_s + dac_offset_s + dt_in_blk

    def sample_to_in_times(sample_idx: int) -> tuple[float, float]:
        """Returns (callback_received_mono_s, adc_predicted_mono_s) for input sample."""
        blk = None
        for b in in_blocks:
            if b[0] <= sample_idx:
                blk = b
            else:
                break
        if blk is None:
            blk = in_blocks[0]
        s0, mono_s, cur_t, adc_t, _ = blk
        dt_in_blk = (sample_idx - s0) / float(sr)
        adc_offset_s = adc_t - cur_t
        return mono_s + dt_in_blk, mono_s + adc_offset_s + dt_in_blk

    # Find each pulse peak in expected search window around emitted time
    pulse_records = []
    # Map first pulse roughly using global argmax around expected region
    for k, st in enumerate(pulse_starts):
        q_mono, dac_mono = sample_to_out_times(st)
        # Find rx sample index closest to q_mono
        approx_in_sample = None
        for s0, mono_s, _, _, _ in in_blocks:
            if mono_s >= q_mono:
                approx_in_sample = s0
                break
        if approx_in_sample is None:
            raise RuntimeError(f"Pulse {k} emitted after capture ended!")
        win_lo = max(0, approx_in_sample - int(0.15 * sr))
        win_hi = min(len(corr), approx_in_sample + int(0.35 * sr))
        sub = corr[win_lo:win_hi]
        rel_peak = int(np.argmax(sub))
        rx_sample = win_lo + rel_peak
        peak_val = float(sub[rel_peak])
        seg = rx_mono[rx_sample : rx_sample + pulse_len]
        seg_norm = float(np.linalg.norm(seg)) + 1e-12
        norm_corr = peak_val / (pulse_norm * seg_norm)

        rx_cb_mono, adc_mono = sample_to_in_times(rx_sample)
        measured_cb_rt_ms = (rx_cb_mono - q_mono) * 1000.0
        # If DAC and ADC timestamps are perfectly aligned to acoustic truth, adc_mono == dac_mono!
        dac_adc_residual_ms = (adc_mono - dac_mono) * 1000.0
        dac_buffer_ms = (dac_mono - q_mono) * 1000.0
        adc_buffer_ms = (rx_cb_mono - adc_mono) * 1000.0
        pulse_records.append({
            "pulse_idx": k,
            "tx_sample": st,
            "rx_sample": rx_sample,
            "norm_corr": round(norm_corr, 5),
            "measured_cb_roundtrip_ms": round(measured_cb_rt_ms, 3),
            "pa_dac_buffer_ms": round(dac_buffer_ms, 3),
            "pa_adc_buffer_ms": round(adc_buffer_ms, 3),
            "dac_vs_adc_residual_ms": round(dac_adc_residual_ms, 3),
        })

    # Clock drift estimation from inter-pulse rx_sample spacing vs expected interval_samples
    rx_starts = np.array([p["rx_sample"] for p in pulse_records], dtype=np.float64)
    tx_starts = np.array([p["tx_sample"] for p in pulse_records], dtype=np.float64)
    slope, intercept = np.polyfit(tx_starts - tx_starts[0], rx_starts - rx_starts[0], 1)
    drift_ppm = (slope - 1.0) * 1e6

    # Jitter of inter-pulse measured arrival relative to constant offset
    cb_rts = [p["measured_cb_roundtrip_ms"] for p in pulse_records]
    resids = [p["dac_vs_adc_residual_ms"] for p in pulse_records]
    abs_centered = sorted([abs(r - statistics.median(resids)) for r in resids])
    p95_idx = min(len(abs_centered) - 1, int(round(0.95 * (len(abs_centered) - 1))))

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 3)

    return {
        "label": label,
        "out_device_index": out_idx,
        "out_device_name": sd.query_devices(out_idx)["name"],
        "in_device_index": in_idx,
        "in_device_name": sd.query_devices(in_idx)["name"],
        "sample_rate_hz": sr,
        "block_ms": block_ms,
        "n_pulses": n_pulses,
        "status_flags": status_flags,
        "min_norm_corr": round(min(p["norm_corr"] for p in pulse_records), 5),
        "measured_cb_roundtrip_ms_p50": round(statistics.median(cb_rts), 3),
        "measured_cb_roundtrip_ms_p95": _p95(cb_rts),
        "pa_dac_buffer_ms_p50": round(statistics.median(p["pa_dac_buffer_ms"] for p in pulse_records), 3),
        "pa_adc_buffer_ms_p50": round(statistics.median(p["pa_adc_buffer_ms"] for p in pulse_records), 3),
        "dac_vs_adc_residual_ms_p50": round(statistics.median(resids), 3),
        "dac_vs_adc_residual_ms_p95": _p95([abs(r) for r in resids]),
        "centered_jitter_ms_p95": round(abs_centered[p95_idx], 3),
        "centered_jitter_ms_max": round(max(abs_centered), 3),
        "clock_drift_ppm": round(float(drift_ppm), 2),
        "pulses": pulse_records,
    }


def check_channel_isolation(out1: int, in1: int, sr1: int, out2: int, in2: int, sr2: int) -> dict:
    """Verify playing on Bus 1 produces zero crosstalk on Bus 2 (and vice versa)."""
    def _measure_crosstalk(tx_dev, tx_sr, rx_dev, rx_sr) -> float:
        t = np.arange(int(tx_sr * 0.35)) / tx_sr
        tone = (0.4 * np.sin(2 * np.pi * 1200.0 * t)).astype(np.float32)
        tone2 = np.stack([tone, tone], axis=1)
        rec = []
        def _cb(indata, frames, ti, st):
            rec.append(indata[:, 0].copy())
        with sd.InputStream(device=rx_dev, samplerate=rx_sr, channels=2, dtype="float32", callback=_cb):
            time.sleep(0.05)
            sd.play(tone2, samplerate=tx_sr, device=tx_dev, blocking=True)
            time.sleep(0.05)
        if not rec:
            raise RuntimeError(f"Empty audio capture during crosstalk measurement on rx_dev={rx_dev}")
        arr = np.concatenate(rec, axis=0)
        if arr.size == 0:
            raise RuntimeError(f"Zero samples captured during crosstalk measurement on rx_dev={rx_dev}")
        return round(float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))), 7)

    def _flush_rx(rx_dev, rx_sr, dur_s: float = 0.25) -> None:
        with sd.InputStream(device=rx_dev, samplerate=rx_sr, channels=2, dtype="float32", callback=lambda d, f, t, s: None):
            time.sleep(dur_s)

    _flush_rx(in1, sr1)
    _flush_rx(in2, sr2)
    b1_to_b2 = _measure_crosstalk(out1, sr1, in2, sr2)
    # Drain bus 1 kernel ring buffer before measuring bus 2 -> bus 1 isolation!
    _flush_rx(in1, sr1)
    b2_to_b1 = _measure_crosstalk(out2, sr2, in1, sr1)
    _flush_rx(in2, sr2)
    return {
        "bus1_to_bus2_rms": b1_to_b2,
        "bus2_to_bus1_rms": b2_to_b1,
        "strictly_isolated": bool(b1_to_b2 < 1e-4 and b2_to_b1 < 1e-4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "audio_clock_calibration.json")
    ap.add_argument("--n-pulses", type=int, default=16)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    if args.audit_only:
        data = json.loads(args.out.read_text(encoding="utf-8"))
        for key in ("assistant_bus", "user_bus"):
            r = data[key]
            assert r["n_pulses"] == len(r["pulses"]) and r["n_pulses"] >= 10
            assert r["min_norm_corr"] >= 0.90, f"Low impulse correlation on {key}: {r['min_norm_corr']}"
            assert r["centered_jitter_ms_p95"] <= 15.0, f"High clock jitter on {key}: {r['centered_jitter_ms_p95']}"
        assert data["isolation"]["strictly_isolated"] is True
        print(f"Audited Phase E audio clock calibration OK ({args.out})", flush=True)
        return

    vm_out, vm_out_info = find_wasapi_device("VoiceMeeter Input", "out")
    vm_in, vm_in_info = find_wasapi_device("VoiceMeeter Output", "in")
    usr_out, usr_out_info = find_wasapi_device("SteelSeries Sonar - Microphone", "out")
    usr_in, usr_in_info = find_wasapi_device("SteelSeries Sonar - Microphone", "in")

    sr_vm = int(vm_out_info["default_samplerate"])
    sr_usr = int(usr_out_info["default_samplerate"])

    print(f"[cal] Assistant Bus (VoiceMeeter): out=[{vm_out}] -> in=[{vm_in}] @ {sr_vm} Hz", flush=True)
    r_asst = calibrate_route(vm_out, vm_in, sr_vm, "assistant_voicemeeter_wasapi", n_pulses=args.n_pulses)
    time.sleep(0.40)
    print(f"[cal] User Bus (Sonar Mic Bus):    out=[{usr_out}] -> in=[{usr_in}] @ {sr_usr} Hz", flush=True)
    r_user = calibrate_route(usr_out, usr_in, sr_usr, "user_sonar_wasapi", n_pulses=args.n_pulses)
    time.sleep(0.40)
    print("[cal] Measuring inter-bus isolation (ensuring AEC reference never sees user speech)...", flush=True)
    iso = check_channel_isolation(vm_out, vm_in, sr_vm, usr_out, usr_in, sr_usr)

    report = {
        "assistant_bus": r_asst,
        "user_bus": r_user,
        "isolation": iso,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        k: {
            "sr": v["sample_rate_hz"],
            "min_norm_corr": v["min_norm_corr"],
            "cb_roundtrip_p50_ms": v["measured_cb_roundtrip_ms_p50"],
            "pa_dac_buf_p50_ms": v["pa_dac_buffer_ms_p50"],
            "dac_vs_adc_resid_p50_ms": v["dac_vs_adc_residual_ms_p50"],
            "centered_jitter_p95_ms": v["centered_jitter_ms_p95"],
            "drift_ppm": v["clock_drift_ppm"],
            "underflow_overflow": v["status_flags"],
        }
        for k, v in [("assistant_bus", r_asst), ("user_bus", r_user)]
    }
    summary["isolation"] = iso
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
