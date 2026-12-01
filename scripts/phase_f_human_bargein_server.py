#!/usr/bin/env python3
"""Local capture server for the 12-trial real-human microphone barge-in suite.

Serves the recording UI, exposes the frozen trial manifest, hands out board frames
and assistant narration WAVs, and persists each human take as

    artifacts/research/phase-f/human-bargein/traces/<trial_id>/user_human_24k.wav
    artifacts/research/phase-f/human-bargein/traces/<trial_id>/meta.json

The server re-derives speech boundaries with Silero VAD at 16 kHz so the saved
trace never trusts the browser's onset estimate blindly.

Run:
    C:\\venvs\\metatuned\\Scripts\\python.exe scripts\\phase_f_human_bargein_server.py
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import mimetypes
import sys
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = (ROOT / "artifacts" / "research" / "phase-f" / "human-bargein").resolve()
MANIFEST_PATH = HUMAN_DIR / "design_manifest.json"
TRACES_DIR = HUMAN_DIR / "traces"
UI_PATH = Path(__file__).resolve().with_name("human_bargein_ui.html")

HOST = "127.0.0.1"
PORT = 8765
TARGET_SR = 24_000
VAD_SR = 16_000
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_CLIP_SECONDS = 90.0
AUDIO_SUFFIXES = {".wav": "audio/wav"}

if not MANIFEST_PATH.is_file():
    raise SystemExit(f"Missing design manifest: {MANIFEST_PATH}")

DESIGN = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
TRIALS: list[dict] = list(DESIGN.get("trials", []))
TRIAL_BY_ID: dict[str, dict] = {t["trial_id"]: t for t in TRIALS}
TOTAL_COUNT = len(TRIALS)

_VAD_MODEL = None
_VAD_LOCK = threading.Lock()
_SAVE_LOCK = threading.Lock()


class ApiError(Exception):
    """Client-visible request failure."""

    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.message = message
        self.status = int(status)


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #

def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample mono float32 with a windowed-sinc anti-alias prefilter."""
    audio = np.asarray(x, dtype=np.float32).reshape(-1)
    if audio.size == 0 or sr_in == sr_out:
        return audio.copy()

    if sr_out < sr_in:
        # Cut just under the new Nyquist to keep aliasing out of the 24 kHz take.
        ratio = float(sr_out) / float(sr_in)
        fc = 0.5 * ratio * 0.92
        taps = 101
        k = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
        kernel = (np.sinc(2.0 * fc * k) * np.hamming(taps)).astype(np.float32)
        kernel /= float(kernel.sum())
        audio = np.convolve(audio, kernel, mode="same").astype(np.float32)

    n_out = max(1, int(round(audio.size * float(sr_out) / float(sr_in))))
    t_out = np.arange(n_out, dtype=np.float64) / float(sr_out)
    t_in = np.arange(audio.size, dtype=np.float64) / float(sr_in)
    return np.interp(t_out, t_in, audio).astype(np.float32)


def _get_vad_model():
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad

        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


def _silero_metrics(audio_24k: np.ndarray) -> dict:
    """Run Silero VAD (16 kHz) and return clip-relative speech boundaries."""
    duration_ms = round(1000.0 * audio_24k.size / TARGET_SR, 2)
    rms = float(np.sqrt(np.mean(np.square(audio_24k, dtype=np.float64)))) if audio_24k.size else 0.0

    metrics: dict = {
        "duration_ms": duration_ms,
        "rms": round(rms, 6),
        "vad_speech_detected": False,
        "vad_speech_onset_ms": None,
        "vad_speech_end_ms": None,
    }
    if audio_24k.size == 0:
        return metrics

    try:
        import torch
        from silero_vad import get_speech_timestamps

        audio_16k = _resample(audio_24k, TARGET_SR, VAD_SR)
        with _VAD_LOCK:
            model = _get_vad_model()
            with torch.no_grad():
                segments = get_speech_timestamps(
                    torch.from_numpy(audio_16k),
                    model,
                    sampling_rate=VAD_SR,
                    threshold=0.5,
                    min_speech_duration_ms=100,
                    min_silence_duration_ms=150,
                    speech_pad_ms=30,
                    return_seconds=False,
                )
    except Exception as exc:  # keep the human take even if VAD is unavailable
        metrics["vad_error"] = f"{type(exc).__name__}: {exc}"
        return metrics

    if segments:
        onset_ms = round(1000.0 * segments[0]["start"] / VAD_SR, 2)
        end_ms = round(1000.0 * segments[-1]["end"] / VAD_SR, 2)
        metrics.update(
            vad_speech_detected=True,
            vad_speech_onset_ms=onset_ms,
            vad_speech_end_ms=end_ms,
            vad_n_segments=len(segments),
            vad_speech_segments_ms=[
                {
                    "start_ms": round(1000.0 * s["start"] / VAD_SR, 2),
                    "end_ms": round(1000.0 * s["end"] / VAD_SR, 2),
                }
                for s in segments
            ],
        )
    else:
        metrics["vad_n_segments"] = 0
    return metrics


def _decode_uploaded_wav(wav_b64: str) -> tuple[np.ndarray, int]:
    if not isinstance(wav_b64, str) or not wav_b64.strip():
        raise ApiError("wav_base64 is required")
    payload = wav_b64.strip()
    if payload.startswith("data:"):
        comma = payload.find(",")
        if comma < 0:
            raise ApiError("malformed data URL in wav_base64")
        payload = payload[comma + 1:]

    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ApiError(f"wav_base64 is not valid base64: {exc}") from exc
    if len(raw) < 44:
        raise ApiError("decoded WAV is too short")

    try:
        with sf.SoundFile(io.BytesIO(raw)) as handle:
            sr_in = int(handle.samplerate)
            channels = int(handle.channels)
            frames = int(len(handle))
            if sr_in <= 0:
                raise ApiError("uploaded WAV has an invalid sample rate")
            if frames <= 0:
                raise ApiError("uploaded WAV contains no audio frames")
            if frames / float(sr_in) > MAX_CLIP_SECONDS:
                raise ApiError(f"uploaded clip exceeds {MAX_CLIP_SECONDS:.0f}s")
            audio = handle.read(dtype="float32", always_2d=True)
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(f"could not decode uploaded WAV: {exc}") from exc

    if channels > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return audio, sr_in


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #

_HUMAN_MARKER = "human-bargein/"


def _human_rel(path_value: str) -> str:
    """Normalise a repo-relative manifest path to a path under HUMAN_DIR."""
    text = unquote(str(path_value)).replace("\\", "/").strip().lstrip("/")
    idx = text.find(_HUMAN_MARKER)
    if idx >= 0:
        text = text[idx + len(_HUMAN_MARKER):]
    return text


def _file_url(path_value: str) -> str:
    return "/files/" + _human_rel(path_value)


def _resolve_human_file(rel: str) -> Path | None:
    rel = _human_rel(rel)
    if not rel:
        return None
    target = (HUMAN_DIR / rel).resolve()
    try:
        target.relative_to(HUMAN_DIR)
    except ValueError:
        return None
    return target


def _count_saved() -> int:
    return sum(1 for t in TRIALS if (TRACES_DIR / t["trial_id"] / "meta.json").is_file())


def _read_recording_summary(trial_id: str) -> dict | None:
    meta_path = TRACES_DIR / trial_id / "meta.json"
    if not meta_path.is_file():
        return None
    summary: dict = {"audio_url": f"/files/traces/{trial_id}/user_human_24k.wav"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return summary
    metrics = meta.get("silero_vad_metrics") or {}
    summary.update(
        saved_at=meta.get("saved_at"),
        duration_ms=metrics.get("duration_ms"),
        rms=metrics.get("rms"),
        vad_speech_detected=metrics.get("vad_speech_detected"),
        vad_speech_onset_ms=metrics.get("vad_speech_onset_ms"),
        vad_speech_end_ms=metrics.get("vad_speech_end_ms"),
        user_spoken_note=meta.get("user_spoken_note") or "",
        hardware_playhead_at_vad_onset=meta.get("hardware_playhead_at_vad_onset"),
    )
    return summary


def _trials_payload() -> dict:
    items = []
    saved_count = 0
    for trial in TRIALS:
        item = dict(trial)
        summary = _read_recording_summary(trial["trial_id"])
        if summary is not None:
            saved_count += 1
        item["recorded"] = summary is not None
        item["recording"] = summary
        item["frame_url"] = _file_url(trial.get("frame_t0_png", ""))
        item["step_wav_urls"] = [_file_url(p) for p in trial.get("step_wavs", [])]
        items.append(item)
    return {
        "ok": True,
        "suite": DESIGN.get("suite"),
        "n_trials": TOTAL_COUNT,
        "saved_count": saved_count,
        "total_count": TOTAL_COUNT,
        "trials": items,
    }


# --------------------------------------------------------------------------- #
# Trial save
# --------------------------------------------------------------------------- #

def _optional_int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return None


def _save_trial(payload: dict) -> dict:
    trial_id = str(payload.get("trial_id") or "").strip()
    trial = TRIAL_BY_ID.get(trial_id)
    if trial is None:
        raise ApiError(f"unknown trial_id: {trial_id!r}", HTTPStatus.NOT_FOUND)

    client_sample_rate = _optional_int(payload.get("sample_rate"))
    client_timestamps = payload.get("client_timestamps_ms")
    if not isinstance(client_timestamps, dict):
        client_timestamps = {}
    user_note = str(payload.get("user_spoken_note") or "").strip()[:2000]

    audio_in, sr_in = _decode_uploaded_wav(payload.get("wav_base64"))
    audio_24k = _resample(audio_in, sr_in, TARGET_SR)
    audio_24k = np.clip(audio_24k, -1.0, 1.0)
    metrics = _silero_metrics(audio_24k)

    out_dir = TRACES_DIR / trial_id
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / "user_human_24k.wav"
    meta_path = out_dir / "meta.json"

    with _SAVE_LOCK:
        sf.write(wav_out, audio_24k, TARGET_SR, subtype="PCM_16", format="WAV")
        try:
            captured_rel = wav_out.relative_to(ROOT).as_posix()
        except ValueError:  # only if the traces dir was relocated outside the repo
            captured_rel = wav_out.as_posix()
        meta = {
            "schema": "phase_f_human_bargein_capture_v1",
            "trial_id": trial_id,
            "idx": trial.get("idx"),
            "regime": trial.get("regime"),
            "gold_target_step": trial.get("gold_target_step"),
            "gold_target_entity": trial.get("gold_target_entity"),
            "gold_action_preview": trial.get("gold_action_preview"),
            "trial_spec": trial,
            "user_captured_wav": captured_rel,
            "client_sample_rate": client_sample_rate,
            "hardware_playhead_at_vad_onset": {
                "dac_step": _optional_int(payload.get("played_step_at_onset")),
                "prev_step": _optional_int(payload.get("prev_step")),
                "step_offset_ms": _optional_float(payload.get("step_offset_ms")),
            },
            "client_timestamps_ms": client_timestamps,
            "silero_vad_metrics": metrics,
            "user_spoken_note": user_note,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        tmp_path = meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(meta_path)
        saved_count = _count_saved()

    return {
        "ok": True,
        "trial_id": trial_id,
        "duration_ms": metrics["duration_ms"],
        "rms": metrics["rms"],
        "vad_speech_detected": metrics["vad_speech_detected"],
        "vad_speech_onset_ms": metrics["vad_speech_onset_ms"],
        "vad_speech_end_ms": metrics["vad_speech_end_ms"],
        "saved_count": saved_count,
        "total_count": TOTAL_COUNT,
    }


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    server_version = "PhaseFHumanBargeIn/1.0"
    protocol_version = "HTTP/1.1"

    # -- low level writers -------------------------------------------------- #

    def log_message(self, fmt: str, *args) -> None:
        request = args[0] if args else ""
        if "/files/" in str(request):
            return
        sys.stderr.write(f"[human-ui] {self.address_string()} {fmt % args}\n")

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK,
                    extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"ok": False, "error": message}, status)

    # -- GET ---------------------------------------------------------------- #

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = unquote(urlsplit(self.path).path)

        if path in ("/", "/index.html"):
            if not UI_PATH.is_file():
                self._send_error_json(f"missing UI file: {UI_PATH.name}", HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_bytes(UI_PATH.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/trials":
            self._send_json(_trials_payload())
            return

        if path == "/api/health":
            self._send_json({"ok": True, "total_count": TOTAL_COUNT, "saved_count": _count_saved()})
            return

        if path.startswith("/files/"):
            self._serve_file(path[len("/files/"):])
            return

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self._send_error_json(f"not found: {path}", HTTPStatus.NOT_FOUND)

    def _serve_file(self, rel: str) -> None:
        target = _resolve_human_file(rel)
        if target is None or not target.is_file():
            self._send_error_json("file not found", HTTPStatus.NOT_FOUND)
            return

        suffix = target.suffix.lower()
        content_type = AUDIO_SUFFIXES.get(suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        size = target.stat().st_size

        start, end, partial = 0, size - 1, False
        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes=") and size > 0:
            spec = range_header[len("bytes="):].split(",")[0].strip()
            if "-" in spec:
                first, last = spec.split("-", 1)
                try:
                    if first == "":
                        length = int(last)
                        if length <= 0:
                            raise ValueError
                        start, end = max(0, size - length), size - 1
                    else:
                        start = int(first)
                        end = int(last) if last != "" else size - 1
                    end = min(end, size - 1)
                    if start >= size or start > end:
                        raise ValueError
                    partial = True
                except ValueError:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

        with target.open("rb") as handle:
            handle.seek(start)
            body = handle.read(end - start + 1) if size > 0 else b""

        headers = {"Accept-Ranges": "bytes"}
        if partial:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._send_bytes(body, content_type,
                         HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK,
                         headers)

    # -- POST --------------------------------------------------------------- #

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = unquote(urlsplit(self.path).path)
        if path != "/api/save_trial":
            self._send_error_json(f"not found: {path}", HTTPStatus.NOT_FOUND)
            return

        length_header = self.headers.get("Content-Length")
        try:
            length = int(length_header or 0)
        except ValueError:
            self._send_error_json("invalid Content-Length", HTTPStatus.BAD_REQUEST)
            return
        if length <= 0:
            self._send_error_json("empty request body", HTTPStatus.BAD_REQUEST)
            return
        if length > MAX_BODY_BYTES:
            self._send_error_json("request body too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        body = b""
        try:
            while len(body) < length:
                chunk = self.rfile.read(length - len(body))
                if not chunk:
                    break
                body += chunk
        except (ConnectionResetError, BrokenPipeError):
            return

        try:
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ApiError("JSON body must be an object")
            result = _save_trial(payload)
        except ApiError as exc:
            self._send_error_json(exc.message, exc.status)
            return
        except json.JSONDecodeError as exc:
            self._send_error_json(f"invalid JSON: {exc}", HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:  # pragma: no cover - defensive
            self.log_message("save_trial failed: %s", exc)
            self._send_error_json(f"save failed: {type(exc).__name__}: {exc}",
                                  HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json(result)


def main() -> None:
    if not UI_PATH.is_file():
        raise SystemExit(f"Missing UI file: {UI_PATH}")

    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[human-ui] manifest : {MANIFEST_PATH} ({TOTAL_COUNT} trials)", flush=True)
    print(f"[human-ui] traces   : {TRACES_DIR}", flush=True)
    try:
        _get_vad_model()
        print("[human-ui] silero VAD: ready", flush=True)
    except Exception as exc:
        print(f"[human-ui] silero VAD: NOT READY ({type(exc).__name__}: {exc})", flush=True)

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"[human-ui] open http://{HOST}:{PORT}/ in Chrome or Edge", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[human-ui] stopping", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
