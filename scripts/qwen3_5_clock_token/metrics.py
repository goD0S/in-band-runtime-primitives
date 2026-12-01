"""Small, dependency-light process metrics for the Qwen3.5 pilot trainer."""
from __future__ import annotations

import ctypes
import os
import sys
from typing import Any


def peak_rss_gib() -> float | None:
    """Peak resident set size for this process, in GiB, if the OS exposes it."""
    if os.name == "nt":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / 1024 ** 3, 3)
        except (AttributeError, OSError):
            return None
        return None
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2
        return round(value / divisor, 3)
    except (ImportError, OSError):
        return None


def current_rss_gib() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1024 ** 3, 3)
    except ImportError:
        return None


def gpu_peak_gib(torch_module: Any) -> float | None:
    if not torch_module.cuda.is_available():
        return None
    return round(torch_module.cuda.max_memory_allocated() / 1024 ** 3, 3)


def gpu_allocated_gib(torch_module: Any) -> float | None:
    if not torch_module.cuda.is_available():
        return None
    return round(torch_module.cuda.memory_allocated() / 1024 ** 3, 3)


def tokens_per_second(tokens: int, seconds: float) -> float | None:
    if seconds <= 0:
        return None
    return round(tokens / seconds, 2)


def summarize_memory(torch_module: Any) -> dict:
    return {
        "peak_vram_gib": gpu_peak_gib(torch_module),
        "peak_host_rss_gib": peak_rss_gib(),
    }
