"""Device helpers shared by the benchmark and the web UI: pick cuda / mps / cpu, synchronise, sample memory.

Import this before torch is used anywhere: it sets PYTORCH_ENABLE_MPS_FALLBACK=1 (Ditto's 3D grid_sample has no
MPS kernel) and, if DITTO_DEVICE is not set, the device that core/atomic_components/cfg.py will pick.
"""
from __future__ import annotations

import os
import platform
import statistics as st
import threading
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch  # noqa: E402


def pick_device(device: str | None = None) -> str:
    """Explicit argument > DITTO_DEVICE > cuda > mps > cpu. Also exports DITTO_DEVICE so the Ditto cfg uses it."""
    device = device or os.environ.get("DITTO_DEVICE")
    if not device:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    os.environ["DITTO_DEVICE"] = device
    return device


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(0)
    if device == "mps":
        try:
            import subprocess
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except Exception:
            chip = platform.processor()
        return f"{chip or 'Apple silicon'} (MPS)"
    return f"{platform.processor() or platform.machine()} (CPU)"


def reset_peak(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def torch_mem_gb(device: str) -> dict:
    """Memory held by torch on the device (cuda: peak since reset_peak; mps: current)."""
    if device.startswith("cuda"):
        return {"peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}
    if device == "mps":
        return {"allocated_gb": torch.mps.current_allocated_memory() / 2**30,
                "driver_gb": torch.mps.driver_allocated_memory() / 2**30}
    return {}


def env_info(device: str) -> dict:
    d = {"device": device, "gpu": device_name(device), "torch": torch.__version__, "python": platform.python_version(),
         "platform": platform.platform()}
    if device.startswith("cuda"):
        d["cuda"] = torch.version.cuda
    return d


class Monitor:
    """Background sampler. cuda: whole-GPU utilisation + memory via NVML (the GPU may be shared).
    mps/cpu: no utilisation counter without sudo, so it records process RSS and torch's MPS memory."""

    def __init__(self, device: str, period: float = 0.1):
        self.device, self.period = device, period
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._t = None
        self.nv = None
        if device.startswith("cuda"):
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nv = pynvml
                self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self.nv = None
        try:
            import psutil
            self.proc = psutil.Process()
        except Exception:
            self.proc = None

    def snapshot(self) -> dict:
        s = {}
        if self.nv:
            s["util"] = self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu
            s["gpu_mem_gb"] = self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 2**30
        if self.device == "mps":
            s["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 2**30
        if self.proc:
            s["rss_gb"] = self.proc.memory_info().rss / 2**30
        return s

    def start(self):
        self.samples.clear()
        self._stop.clear()

        def run():
            while not self._stop.is_set():
                self.samples.append(self.snapshot())
                time.sleep(self.period)

        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._t:
            self._t.join()
        out = {}
        for key in ("util", "gpu_mem_gb", "mps_driver_gb", "rss_gb"):
            v = [s[key] for s in self.samples if key in s]
            if v:
                if key == "util":
                    out["util_mean"], out["util_max"] = st.mean(v), max(v)
                else:
                    out[f"{key}_max"] = max(v)
        return out
