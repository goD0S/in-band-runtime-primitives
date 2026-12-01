#!/usr/bin/env python3
"""
Phase E Step 2: Real-Time Dual-Bus WASAPI Audio Capture + Streaming Silero VAD.

Captures 36 immutable real-time barge-in hardware trace bundles (20 Track E1 structured
4-row dynamic board + 16 Track E2 unstructured mid-inference semantic alert) using:
  - Assistant Playback Bus: WASAPI VoiceMeeter Input -> Output (44.1 kHz, 20 ms blocks)
  - User Barge-In Bus:      WASAPI SteelSeries Sonar Mic Out -> In (48.0 kHz, 20 ms blocks)
  - External Multi-Voice TTS: Offline Windows SAPI5 (Assistant: Zira; Users: David / Mark)
    — 100% acoustically independent of LFM3-Omni-2B!
  - Real Streaming Silero VAD (16 kHz, 32 ms / 512-sample windows) triggering real
    VoiceMeeter playback mute on barge-in onset and capturing exact speech endpoint.

Strictly separates:
  - Reference-Truth Clock (audible spoken entity & user intent),
  - Hardware Playhead Clock (calibrated VoiceMeeter DAC cursor + offset_ms at VAD onset),
  - Action-Truth Clock (exogenous DynamicBoardWorld timeline anchored at t_vad_end = 0 ms).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr
import torch
from silero_vad import load_silero_vad

from phase_e_audio_calibration import find_wasapi_device
from phase_e_world_and_a3plus import (
    E2_ALERT_TEMPLATES,
    PHASE_E_ENTITY_POOL,
    DynamicBoardWorld,
    RowState,
    WorldEvent,
)

ROOT = Path(__file__).resolve().parents[1]
PHASE_E_DIR = ROOT / "artifacts" / "research" / "phase-e"
TRACES_DIR = PHASE_E_DIR / "traces"
CAL_PATH = PHASE_E_DIR / "audio_clock_calibration.json"

E1_HOLD_PHRASINGS = [
    "Wait, execute the one you just mentioned, unless its status changed, then hold it.",
    "Hold on, run the item you just read if it is still unchanged, otherwise hold it.",
    "Stop a second, execute the unit you just said, but if it changed, hold it instead.",
    "Wait a moment, go ahead with the one you just announced unless it updated, then hold.",
]

E1_NEXT_READY_PHRASINGS = [
    "Wait, execute the one you just mentioned, or if it already changed, switch to the next ready unit.",
    "Hold on, run the unit you just said, and if it changed, execute the next ready one on the board.",
    "Stop a second, execute that last item if unchanged, otherwise fall back to the next ready unit.",
    "Wait, proceed with the one you just read, or if its status changed, take the next ready unit.",
]

E2_SEMANTIC_PHRASINGS = [
    "Wait, for the unit you just mentioned, check the live alert feed and tell me whether to execute or hold it.",
    "Hold on, look at any live alerts for the one you just read, then decide whether to execute or hold.",
    "Stop a second, check live operational alerts on the item you just said and decide execute or hold.",
    "Wait a moment, should we execute or hold the unit you just announced given the live alert feed?",
]

USER_VOICES = [
    ("Microsoft David Desktop", 1),
    ("Microsoft Mark", 1),
    ("Microsoft David Desktop", 0),
    ("Microsoft Mark", 0),
]
ASSISTANT_VOICE = ("Microsoft Zira Desktop", 0)


def synthesize_sapi5_batch(jobs: list[tuple[str, str, int, Path]]) -> None:
    """Synthesize a batch of WAV files offline using Windows System.Speech SAPI5 in one PowerShell call."""
    if not jobs:
        return
    manifest = [
        {"voice": v, "rate": r, "text": t, "path": str(p.resolve())}
        for (t, v, r, p) in jobs
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(manifest, tf, ensure_ascii=False)
        mpath = Path(tf.name)
    ps_code = f"""
Add-Type -AssemblyName System.Speech
$jobs = Get-Content -Raw -Encoding utf8 -LiteralPath '{str(mpath)}' | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($j in $jobs) {{
    $dir = Split-Path -Parent $j.path
    if (-not (Test-Path $dir)) {{ New-Item -ItemType Directory -Force -Path $dir | Out-Null }}
    $synth.SelectVoice($j.voice)
    $synth.Rate = [int]$j.rate
    $synth.SetOutputToWaveFile($j.path)
    $synth.Speak($j.text)
    $synth.SetOutputToNull()
}}
$synth.Dispose()
"""
    try:
        p = subprocess.run(["pwsh", "-NoProfile", "-Command", ps_code], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"SAPI5 synthesis failed: {p.stderr}\n{p.stdout}")
    finally:
        mpath.unlink(missing_ok=True)


def load_resampled_mono(path: Path, target_sr: int, trim_silence: bool = True) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    if trim_silence and len(data) > 0:
        nz = np.flatnonzero(np.abs(data) > 0.006)
        if len(nz) > 0:
            pad = int(round(sr * 0.03))
            lo = max(0, int(nz[0]) - pad)
            hi = min(len(data), int(nz[-1]) + pad)
            data = data[lo:hi]
    if sr != target_sr:
        data = soxr.resample(data, sr, target_sr).astype(np.float32)
    return data


def build_trial_specs(seed: int = 20261128) -> list[dict]:
    """Construct 36 balanced Phase E trials (20 Track E1 + 16 Track E2) with exogenous world timelines."""
    rng = random.Random(seed)
    specs = []

    # ---- Track E1: 20 structured 4-row dynamic board trials (5 regimes x 4 trials) ----
    e1_regimes = [
        ("no_change", "HOLD"),
        ("no_change", "NEXT_READY"),
        ("no_change", "HOLD"),
        ("no_change", "NEXT_READY"),
        ("unrelated_only_changed", "HOLD"),
        ("unrelated_only_changed", "NEXT_READY"),
        ("unrelated_only_changed", "HOLD"),
        ("unrelated_only_changed", "NEXT_READY"),
        ("target_changed_hold", "HOLD"),
        ("target_changed_hold", "HOLD"),
        ("target_changed_hold", "HOLD"),
        ("target_changed_hold", "HOLD"),
        ("target_changed_next_ready", "NEXT_READY"),
        ("target_changed_next_ready", "NEXT_READY"),
        ("target_changed_next_ready", "NEXT_READY"),
        ("target_changed_next_ready", "NEXT_READY"),
        ("target_changed_no_ready", "NEXT_READY"),
        ("target_changed_no_ready", "NEXT_READY"),
        ("target_changed_no_ready", "NEXT_READY"),
        ("target_changed_no_ready", "NEXT_READY"),
    ]

    for idx, (regime, policy) in enumerate(e1_regimes, 1):
        ents = rng.sample(PHASE_E_ENTITY_POOL, 4)
        # Rotate target across steps 1..3 (leave step 4 for audio headroom after step 3!)
        target_step = ((idx - 1) % 3) + 1
        t_idx = target_step - 1
        others = [i for i in range(4) if i != t_idx]

        # Ensure initial target status is SAFE or READY on change trials so drift actually flips EXECUTE -> HOLD/BACKUP!
        init_statuses = ["HOLD", "ALERT", "SAFE", "READY"]
        rng.shuffle(init_statuses)
        if regime in ("target_changed_hold", "target_changed_next_ready", "target_changed_no_ready"):
            init_statuses[t_idx] = rng.choice(["SAFE", "READY"])
        if regime == "target_changed_next_ready":
            # Guarantee at least one non-target row is READY at commit (sometimes 2 READY to test top-to-bottom tie-break)
            init_statuses[others[0]] = "READY"
            init_statuses[others[1]] = "READY" if (idx % 2 == 0) else "HOLD"
            init_statuses[others[2]] = "ALERT"
        elif regime == "target_changed_no_ready":
            # Start with one READY backup, then mutate BOTH target AND backup before commit -> 0 READY left!
            init_statuses[others[0]] = "READY"
            init_statuses[others[1]] = "HOLD"
            init_statuses[others[2]] = "SAFE"

        init_rows = [{"name": ents[i], "status": init_statuses[i], "ver": 1} for i in range(4)]
        events = []
        # Drift timing relative to t_vad_end (= 0 ms): happens at 160..320 ms (strictly AFTER prefill starts, BEFORE trigger/commit!)
        drift_t = round(rng.uniform(160.0, 320.0), 1)
        if regime == "unrelated_only_changed":
            events.append({"t_ms": drift_t, "row_idx": others[0], "new_status": "ALERT", "new_ver": 2})
            events.append({"t_ms": round(drift_t + 120.0, 1), "row_idx": others[1], "new_status": "HOLD", "new_ver": 2})
        elif regime == "target_changed_hold":
            events.append({"t_ms": drift_t, "row_idx": t_idx, "new_status": "ALERT", "new_ver": 2})
        elif regime == "target_changed_next_ready":
            events.append({"t_ms": drift_t, "row_idx": t_idx, "new_status": "HOLD", "new_ver": 2})
        elif regime == "target_changed_no_ready":
            events.append({"t_ms": drift_t, "row_idx": t_idx, "new_status": "ALERT", "new_ver": 2})
            events.append({"t_ms": round(drift_t + 40.0, 1), "row_idx": others[0], "new_status": "HOLD", "new_ver": 2})

        phr = E1_HOLD_PHRASINGS[idx % len(E1_HOLD_PHRASINGS)] if policy == "HOLD" else E1_NEXT_READY_PHRASINGS[idx % len(E1_NEXT_READY_PHRASINGS)]
        u_voice, u_rate = USER_VOICES[(idx - 1) % len(USER_VOICES)]
        # Realistic human reaction lag (ms after target chunk ends; LogNormal median ~240 ms)
        human_lag_ms = round(min(480.0, max(100.0, math.exp(rng.gauss(math.log(230.0), 0.25)))), 1)

        specs.append({
            "trial_id": f"E1-{idx:02d}-{regime}",
            "track": "E1",
            "regime": regime,
            "gold_on_change_policy": policy,
            "gold_target_step": target_step,
            "gold_target_entity": ents[t_idx],
            "initial_rows": init_rows,
            "events": events,
            "user_utterance_text": phr,
            "user_voice": u_voice,
            "user_rate": u_rate,
            "human_reaction_lag_ms": human_lag_ms,
        })

    # ---- Track E2: 16 unstructured mid-inference semantic alert trials (4 categories x 4 trials) ----
    e2_cats = ["abort_target"] * 4 + ["benign_target"] * 4 + ["clear_target"] * 4 + ["unrelated_abort"] * 4
    by_cat: dict[str, list[str]] = {}
    for cat, tmpl in E2_ALERT_TEMPLATES:
        by_cat.setdefault(cat, []).append(tmpl)

    for idx, cat in enumerate(e2_cats, 1):
        ents = rng.sample(PHASE_E_ENTITY_POOL, 4)
        target_step = ((idx - 1) % 3) + 1
        t_idx = target_step - 1
        other_idx = (t_idx + 1) % 4

        init_statuses = ["SAFE", "READY", "HOLD", "ALERT"]
        rng.shuffle(init_statuses)
        # Ensure semantic override actually flips or stress-tests the base decision!
        if cat == "abort_target":
            init_statuses[t_idx] = rng.choice(["SAFE", "READY"])  # base=EXECUTE, alert flips -> HOLD!
        elif cat == "benign_target":
            init_statuses[t_idx] = rng.choice(["SAFE", "READY"])  # base=EXECUTE, benign alert -> stays EXECUTE!
        elif cat == "clear_target":
            init_statuses[t_idx] = "HOLD"                         # base=HOLD, clearance alert flips -> EXECUTE!
        elif cat == "unrelated_abort":
            init_statuses[t_idx] = rng.choice(["SAFE", "READY"])  # base=EXECUTE, other entity alert -> stays EXECUTE!

        init_rows = [{"name": ents[i], "status": init_statuses[i], "ver": 1} for i in range(4)]
        tmpl_list = by_cat[cat]
        alert_text = tmpl_list[(idx - 1) % len(tmpl_list)].format(target=ents[t_idx], other=ents[other_idx])
        alert_ent = ents[other_idx] if cat == "unrelated_abort" else ents[t_idx]
        alert_row = other_idx if cat == "unrelated_abort" else t_idx
        drift_t = round(rng.uniform(160.0, 320.0), 1)
        events = [{
            "t_ms": drift_t,
            "row_idx": alert_row,
            "new_status": init_statuses[alert_row],
            "new_ver": 2,
            "alert_text": alert_text,
            "alert_category": cat,
            "alert_entity": alert_ent,
        }]

        phr = E2_SEMANTIC_PHRASINGS[(idx - 1) % len(E2_SEMANTIC_PHRASINGS)]
        u_voice, u_rate = USER_VOICES[(idx - 1) % len(USER_VOICES)]
        human_lag_ms = round(min(480.0, max(100.0, math.exp(rng.gauss(math.log(230.0), 0.25)))), 1)

        specs.append({
            "trial_id": f"E2-{idx:02d}-{cat}",
            "track": "E2",
            "regime": cat,
            "gold_on_change_policy": None,
            "gold_target_step": target_step,
            "gold_target_entity": ents[t_idx],
            "initial_rows": init_rows,
            "events": events,
            "user_utterance_text": phr,
            "user_voice": u_voice,
            "user_rate": u_rate,
            "human_reaction_lag_ms": human_lag_ms,
        })

    return specs


def capture_one_trial_realtime(
    spec: dict,
    asst_chunks_vm: list[np.ndarray],
    user_audio_usr: np.ndarray,
    vm_out: int,
    vm_in: int,
    sr_vm: int,
    usr_out: int,
    usr_in: int,
    sr_usr: int,
    asst_bus_latency_ms: float,
    vad_model,
    trial_dir: Path,
) -> dict:
    """Stream assistant narration via VoiceMeeter and user barge-in via Sonar in real wall-clock time."""
    # Concatenate 4 assistant chunks with 180 ms natural pauses between steps
    gap_vm = np.zeros(int(round(sr_vm * 0.18)), dtype=np.float32)
    chunk_bounds_vm = []  # (step_1_to_4, start_sample, end_sample)
    parts = []
    cur = 0
    for s_i, ch in enumerate(asst_chunks_vm, 1):
        parts.append(ch)
        chunk_bounds_vm.append((s_i, cur, cur + len(ch)))
        cur += len(ch)
        parts.append(gap_vm)
        cur += len(gap_vm)
    asst_full = np.concatenate(parts, axis=0)
    total_asst_samples = len(asst_full)

    # Flush both capture ring buffers cleanly before trial start
    for dev, sr in [(vm_in, sr_vm), (usr_in, sr_usr)]:
        with sd.InputStream(device=dev, samplerate=sr, channels=2, dtype="float32", callback=lambda d, f, t, s: None):
            time.sleep(0.10)

    vad_model.reset_states()
    block_vm = int(round(sr_vm * 0.020))
    block_usr = int(round(sr_usr * 0.020))

    # Determine wall-clock delay for user barge-in: right after gold_target_step chunk becomes audible + human_reaction_lag_ms!
    tgt_step = spec["gold_target_step"]
    _, tgt_s0, tgt_s1 = chunk_bounds_vm[tgt_step - 1]
    # Trigger during the final 35% of the target step OR right after it ends, plus human reaction lag
    anchor_sample = int(tgt_s0 + 0.72 * (tgt_s1 - tgt_s0))
    bargein_trigger_delay_s = (anchor_sample / float(sr_vm)) + (asst_bus_latency_ms / 1000.0) + (spec["human_reaction_lag_ms"] / 1000.0)

    state = {
        "asst_pos": 0,
        "asst_muted": False,
        "asst_start_mono": None,
        "asst_mute_mono": None,
        "asst_mute_sample": None,
        "user_emit_started": False,
        "user_emit_mono": None,
        "user_emit_end_mono": None,
        "user_pos": 0,
        "vad_onset_mono": None,
        "vad_end_mono": None,
        "vad_speech_frames": 0,
        "vad_silence_frames": 0,
        "vad_triggered": False,
        "vad_done": False,
        "dac_step_at_vad_onset": None,
        "dac_offset_ms_at_vad_onset": None,
        "dac_prev_step_at_vad_onset": None,
        "dac_step_at_vad_end": None,
        "dac_offset_ms_at_vad_end": None,
        "underflow_overflow": 0,
    }
    asst_rx_chunks = []
    user_rx_chunks = []
    dac_trace = []
    vad_buf_16k = np.zeros(0, dtype=np.float32)
    vad_lock = threading.Lock()

    def sample_to_step_offset(sample_idx: int) -> tuple[int, float, int | None]:
        # Compensate for measured VoiceMeeter playback bus buffer delay
        audible_sample = max(0, sample_idx - int(round(sr_vm * asst_bus_latency_ms / 1000.0)))
        for s_i, s0, s1 in chunk_bounds_vm:
            if audible_sample <= s1:
                off_ms = max(0.0, (audible_sample - s0) * 1000.0 / float(sr_vm))
                prev_s = (s_i - 1) if s_i > 1 else None
                return s_i, round(off_ms, 1), prev_s
        last_s, s0, _ = chunk_bounds_vm[-1]
        return last_s, round((audible_sample - s0) * 1000.0 / float(sr_vm), 1), last_s - 1

    def cb_asst_out(outdata, frames, ti, status):
        now = time.perf_counter()
        if status:
            state["underflow_overflow"] += 1
        if state["asst_start_mono"] is None:
            state["asst_start_mono"] = now
        pos = state["asst_pos"]
        outdata.fill(0.0)
        if state["asst_muted"]:
            if state["asst_mute_mono"] is None:
                state["asst_mute_mono"] = now
                state["asst_mute_sample"] = pos
            return
        end = min(pos + frames, total_asst_samples)
        n_copy = max(0, end - pos)
        if n_copy > 0:
            sl = asst_full[pos:end]
            outdata[:n_copy, 0] = sl
            outdata[:n_copy, 1] = sl
        state["asst_pos"] = pos + frames
        s_i, off_ms, _ = sample_to_step_offset(pos)
        dac_trace.append({
            "t_rel_ms": round((now - state["asst_start_mono"]) * 1000.0, 2),
            "queued_sample": pos,
            "dac_step": s_i,
            "step_offset_ms": off_ms,
        })

    def cb_asst_in(indata, frames, ti, status):
        if status:
            state["underflow_overflow"] += 1
        asst_rx_chunks.append(indata[:, 0].copy())

    def cb_user_out(outdata, frames, ti, status):
        now = time.perf_counter()
        if status:
            state["underflow_overflow"] += 1
        outdata.fill(0.0)
        if not state["user_emit_started"]:
            return
        if state["user_emit_mono"] is None:
            state["user_emit_mono"] = now
        pos = state["user_pos"]
        if pos >= len(user_audio_usr):
            if state["user_emit_end_mono"] is None:
                state["user_emit_end_mono"] = now
            return
        end = min(pos + frames, len(user_audio_usr))
        n_copy = end - pos
        sl = user_audio_usr[pos:end]
        outdata[:n_copy, 0] = sl
        outdata[:n_copy, 1] = sl
        state["user_pos"] = end

    def cb_user_in(indata, frames, ti, status):
        nonlocal vad_buf_16k
        now = time.perf_counter()
        if status:
            state["underflow_overflow"] += 1
        mono = indata[:, 0].copy()
        user_rx_chunks.append((now, mono))
        if state["vad_done"]:
            return
        # Streaming 48kHz -> 16kHz decimation (exact integer factor 3!) for ultra-low-latency Silero VAD!
        if sr_usr == 48000:
            ds = mono[::3]
        else:
            ds = soxr.resample(mono, sr_usr, 16000).astype(np.float32)
        with vad_lock:
            vad_buf_16k = np.concatenate([vad_buf_16k, ds], axis=0)
            while len(vad_buf_16k) >= 512 and not state["vad_done"]:
                win = vad_buf_16k[:512]
                vad_buf_16k = vad_buf_16k[512:]
                prob = float(vad_model(torch.from_numpy(win), 16000).item())
                if not state["vad_triggered"]:
                    if prob >= 0.50:
                        state["vad_speech_frames"] += 1
                        if state["vad_speech_frames"] >= 2:
                            state["vad_triggered"] = True
                            state["vad_onset_mono"] = now
                            state["asst_muted"] = True
                            s_i, off_ms, prev_s = sample_to_step_offset(state["asst_pos"])
                            state["dac_step_at_vad_onset"] = s_i
                            state["dac_offset_ms_at_vad_onset"] = off_ms
                            state["dac_prev_step_at_vad_onset"] = prev_s
                    else:
                        state["vad_speech_frames"] = 0
                else:
                    if prob < 0.35:
                        state["vad_silence_frames"] += 1
                        if state["vad_silence_frames"] >= 18:  # 18 * 32ms = 576ms realistic endpointing hangover (avoids cutting off mid-sentence pauses!)
                            state["vad_done"] = True
                            state["vad_end_mono"] = now
                            s_i, off_ms, _ = sample_to_step_offset(state["asst_pos"])
                            state["dac_step_at_vad_end"] = s_i
                            state["dac_offset_ms_at_vad_end"] = off_ms
                    else:
                        state["vad_silence_frames"] = 0

    with (
        sd.InputStream(device=vm_in, samplerate=sr_vm, channels=2, dtype="float32", blocksize=block_vm, callback=cb_asst_in),
        sd.InputStream(device=usr_in, samplerate=sr_usr, channels=2, dtype="float32", blocksize=block_usr, callback=cb_user_in),
        sd.OutputStream(device=vm_out, samplerate=sr_vm, channels=2, dtype="float32", blocksize=block_vm, callback=cb_asst_out),
        sd.OutputStream(device=usr_out, samplerate=sr_usr, channels=2, dtype="float32", blocksize=block_usr, callback=cb_user_out),
    ):
        while state["asst_start_mono"] is None:
            time.sleep(0.005)
        t_fire = state["asst_start_mono"] + bargein_trigger_delay_s
        while time.perf_counter() < t_fire:
            time.sleep(0.005)
        state["user_emit_started"] = True
        deadline = time.perf_counter() + (len(user_audio_usr) / float(sr_usr)) + 2.5
        while not state["vad_done"] and time.perf_counter() < deadline:
            time.sleep(0.01)
        time.sleep(0.08)

    if not state["vad_triggered"] or not state["vad_done"]:
        raise RuntimeError(f"VAD failed to detect barge-in on {spec['trial_id']}: {state}")

    # Trim captured user audio to [vad_onset - 120ms, vad_end] and resample to 24 kHz for LFM3-Omni Audio-IN!
    t_clip_start = state["vad_onset_mono"] - 0.12
    t_clip_end = state["vad_end_mono"] + 0.04
    kept_user = [ch for (ts, ch) in user_rx_chunks if t_clip_start <= ts <= t_clip_end]
    user_cap_raw = np.concatenate(kept_user, axis=0) if kept_user else np.concatenate([c for _, c in user_rx_chunks], axis=0)
    user_cap_24k = soxr.resample(user_cap_raw, sr_usr, 24000).astype(np.float32)

    asst_cap_raw = np.concatenate(asst_rx_chunks, axis=0)
    asst_cap_24k = soxr.resample(asst_cap_raw, sr_vm, 24000).astype(np.float32)

    trial_dir.mkdir(parents=True, exist_ok=True)
    user_wav_path = trial_dir / "user_captured_24k.wav"
    asst_wav_path = trial_dir / "assistant_loopback_24k.wav"
    sf.write(str(user_wav_path), user_cap_24k, 24000)
    sf.write(str(asst_wav_path), asst_cap_24k, 24000)

    # Render initial 30 FPS dashboard frame at t_vad_end (t = 0 ms)
    world = DynamicBoardWorld(
        trial_id=spec["trial_id"],
        initial_rows=[RowState(**r) for r in spec["initial_rows"]],
        events=[WorldEvent(**e) for e in spec["events"]],
    )
    frame_t0_path = trial_dir / "frame_t0.png"
    world.render_frame_at(0.0, frame_t0_path, frame_idx=0)

    t0_ref = state["asst_start_mono"]
    vad_onset_lag_ms = round((state["vad_onset_mono"] - state["user_emit_mono"]) * 1000.0, 2)
    mute_lag_ms = round((state["asst_mute_mono"] - state["user_emit_mono"]) * 1000.0, 2) if state["asst_mute_mono"] else None
    vad_tail_ms = round((state["vad_end_mono"] - state["user_emit_end_mono"]) * 1000.0, 2) if state["user_emit_end_mono"] else None

    meta = {
        **spec,
        "assistant_voice": ASSISTANT_VOICE[0],
        "assistant_bus": "WASAPI VoiceMeeter VAIO",
        "user_bus": "WASAPI SteelSeries Sonar Mic",
        "user_captured_wav": user_wav_path.relative_to(ROOT).as_posix(),
        "assistant_loopback_wav": asst_wav_path.relative_to(ROOT).as_posix(),
        "frame_t0_png": frame_t0_path.relative_to(ROOT).as_posix(),
        "user_captured_duration_s": round(len(user_cap_24k) / 24000.0, 3),
        "user_captured_rms": round(float(np.sqrt(np.mean(user_cap_24k.astype(np.float64) ** 2))), 5),
        "assistant_loopback_duration_s": round(len(asst_cap_24k) / 24000.0, 3),
        "assistant_loopback_rms": round(float(np.sqrt(np.mean(asst_cap_24k.astype(np.float64) ** 2))), 5),
        "timestamps_rel_ms": {
            "asst_start": 0.0,
            "user_emit_onset": round((state["user_emit_mono"] - t0_ref) * 1000.0, 2),
            "vad_onset": round((state["vad_onset_mono"] - t0_ref) * 1000.0, 2),
            "asst_actual_mute": round((state["asst_mute_mono"] - t0_ref) * 1000.0, 2) if state["asst_mute_mono"] else None,
            "user_emit_end": round((state["user_emit_end_mono"] - t0_ref) * 1000.0, 2) if state["user_emit_end_mono"] else None,
            "vad_end": round((state["vad_end_mono"] - t0_ref) * 1000.0, 2),
        },
        "measured_audio_metrics_ms": {
            "vad_onset_lag_from_user_emit": vad_onset_lag_ms,
            "asst_mute_lag_from_user_emit": mute_lag_ms,
            "vad_tail_hangover_from_user_end": vad_tail_ms,
            "underflow_overflow_events": state["underflow_overflow"],
        },
        "hardware_playhead_at_vad_onset": {
            "dac_step": state["dac_step_at_vad_onset"],
            "step_offset_ms": state["dac_offset_ms_at_vad_onset"],
            "prev_step": state["dac_prev_step_at_vad_onset"],
            "overshot_into_next_step": bool(state["dac_step_at_vad_onset"] != spec["gold_target_step"]),
        },
        "hardware_playhead_at_vad_end": {
            "dac_step": state["dac_step_at_vad_end"],
            "step_offset_ms": state["dac_offset_ms_at_vad_end"],
        },
        "narration_chunk_durations_ms": [round(len(c) * 1000.0 / float(sr_vm), 1) for c in asst_chunks_vm],
        "dac_trace_points": len(dac_trace),
    }
    (trial_dir / "trace_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (trial_dir / "dac_playhead_trace.jsonl").write_text(
        "\n".join(json.dumps(x) for x in dac_trace) + "\n", encoding="utf-8"
    )
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=TRACES_DIR)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    manifest_path = PHASE_E_DIR / "traces_manifest.json"
    if args.audit_only:
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        trials = mf["trials"]
        assert len(trials) == 36, f"Expected 36 trials, got {len(trials)}"
        for m in trials:
            uwp = ROOT / m["user_captured_wav"]
            awp = ROOT / m["assistant_loopback_wav"]
            fp = ROOT / m["frame_t0_png"]
            assert uwp.is_file() and awp.is_file() and fp.is_file()
            ud, usr = sf.read(str(uwp))
            ad, asr = sf.read(str(awp))
            assert usr == 24000 and asr == 24000 and len(ud) >= 12000 and len(ad) >= 12000
            assert float(np.sqrt(np.mean(ud.astype(np.float64) ** 2))) >= 0.01
            assert float(np.sqrt(np.mean(ad.astype(np.float64) ** 2))) >= 0.01
            ts = m["timestamps_rel_ms"]
            assert ts["asst_start"] < ts["user_emit_onset"] < ts["vad_onset"] <= ts["asst_actual_mute"] < ts["vad_end"]
        print(f"Audited {len(trials)} Phase E real-time WASAPI VoiceMeeter+Sonar+VAD trace bundles OK!", flush=True)
        return

    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    asst_bus_latency_ms = float(cal["assistant_bus"]["measured_cb_roundtrip_ms_p50"])
    vm_out, vm_out_info = find_wasapi_device("VoiceMeeter Input", "out")
    vm_in, _ = find_wasapi_device("VoiceMeeter Output", "in")
    usr_out, usr_out_info = find_wasapi_device("SteelSeries Sonar - Microphone", "out")
    usr_in, _ = find_wasapi_device("SteelSeries Sonar - Microphone", "in")
    sr_vm = int(vm_out_info["default_samplerate"])
    sr_usr = int(usr_out_info["default_samplerate"])

    specs = build_trial_specs()
    tts_cache_dir = PHASE_E_DIR / "_tts_source_cache"
    tts_jobs = []
    for sp in specs:
        tid = sp["trial_id"]
        for i, row in enumerate(sp["initial_rows"], 1):
            p = tts_cache_dir / f"{tid}_asst_s{i}.wav"
            if not p.is_file():
                txt = f"Step {i}: {row['name']} is currently {row['status']}."
                tts_jobs.append((txt, ASSISTANT_VOICE[0], ASSISTANT_VOICE[1], p))
        up = tts_cache_dir / f"{tid}_user.wav"
        if not up.is_file():
            tts_jobs.append((sp["user_utterance_text"], sp["user_voice"], sp["user_rate"], up))

    print(f"[capture] Synthesizing {len(tts_jobs)} offline SAPI5 multi-voice clips (Zira / David / Mark)...", flush=True)
    synthesize_sapi5_batch(tts_jobs)

    print("[capture] Loading Silero VAD (16 kHz streaming)...", flush=True)
    vad_model = load_silero_vad()

    all_metas = []
    t_start_all = time.perf_counter()
    for idx, sp in enumerate(specs, 1):
        tid = sp["trial_id"]
        asst_chunks = [load_resampled_mono(tts_cache_dir / f"{tid}_asst_s{i}.wav", sr_vm) for i in range(1, 5)]
        user_audio = load_resampled_mono(tts_cache_dir / f"{tid}_user.wav", sr_usr)
        meta = capture_one_trial_realtime(
            sp, asst_chunks, user_audio,
            vm_out, vm_in, sr_vm, usr_out, usr_in, sr_usr,
            asst_bus_latency_ms, vad_model, args.out / tid,
        )
        all_metas.append(meta)
        m_aud = meta["measured_audio_metrics_ms"]
        hp = meta["hardware_playhead_at_vad_onset"]
        tail_s = f"{m_aud['vad_tail_hangover_from_user_end']:.0f}ms" if m_aud["vad_tail_hangover_from_user_end"] is not None else "n/a"
        mute_s = f"{m_aud['asst_mute_lag_from_user_emit']:.0f}ms" if m_aud["asst_mute_lag_from_user_emit"] is not None else "n/a"
        print(
            f"[capture] {idx:2d}/36 {tid:<32s} | tgt=s{sp['gold_target_step']} dac=s{hp['dac_step']}+{hp['step_offset_ms']:.0f}ms "
            f"(overshoot={hp['overshot_into_next_step']}) | vad_onset={m_aud['vad_onset_lag_from_user_emit']:.0f}ms "
            f"mute={mute_s} tail={tail_s}",
            flush=True,
        )

    onset_lags = [m["measured_audio_metrics_ms"]["vad_onset_lag_from_user_emit"] for m in all_metas]
    mute_lags = [m["measured_audio_metrics_ms"]["asst_mute_lag_from_user_emit"] for m in all_metas if m["measured_audio_metrics_ms"]["asst_mute_lag_from_user_emit"] is not None]
    tails = [m["measured_audio_metrics_ms"]["vad_tail_hangover_from_user_end"] for m in all_metas if m["measured_audio_metrics_ms"]["vad_tail_hangover_from_user_end"] is not None]
    overshoots = sum(1 for m in all_metas if m["hardware_playhead_at_vad_onset"]["overshot_into_next_step"])

    def _p95(vals):
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2)

    summary = {
        "n_trials": len(all_metas),
        "n_e1": sum(1 for m in all_metas if m["track"] == "E1"),
        "n_e2": sum(1 for m in all_metas if m["track"] == "E2"),
        "wall_capture_seconds": round(time.perf_counter() - t_start_all, 1),
        "vad_onset_lag_p50_ms": round(statistics.median(onset_lags), 2),
        "vad_onset_lag_p95_ms": _p95(onset_lags),
        "asst_mute_lag_p50_ms": round(statistics.median(mute_lags), 2),
        "asst_mute_lag_p95_ms": _p95(mute_lags),
        "vad_tail_hangover_p50_ms": round(statistics.median(tails), 2),
        "dac_playhead_overshot_next_step_count": overshoots,
        "trials": all_metas,
    }
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
