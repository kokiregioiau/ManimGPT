import sys
import threading
import time
from dataclasses import dataclass
from subprocess import Popen

import psutil

from manimgpt.config import ManimGPTError

MIB = 2**20


@dataclass(frozen=True)
class MemoryPolicy:
    preferred_available_mib: int
    minimum_available_mib: int
    emergency_available_mib: int
    pressure_seconds: float
    sample_interval_seconds: float
    sanity_allocation_mib: int

    def __post_init__(self):
        if not 0 < self.emergency_available_mib <= self.minimum_available_mib <= self.preferred_available_mib:
            raise ManimGPTError("Expected positive emergency, minimum and preferred reserves in ascending order")
        if not 0 < self.sample_interval_seconds <= self.pressure_seconds:
            raise ManimGPTError("Memory sample interval must be positive and at most the pressure duration")
        if self.sanity_allocation_mib <= 0:
            raise ManimGPTError("Sanity allocation must be positive")

    def admit(self, additional_bytes: int = 0) -> None:
        available = psutil.virtual_memory().available
        remaining = available - additional_bytes
        if remaining < self.minimum_available_mib * MIB:
            raise ManimGPTError(f"Memory admission stopped: {available / MIB:.0f} MiB available, "
                                f"{self.minimum_available_mib} MiB minimum reserve")
        if remaining < self.preferred_available_mib * MIB:
            print(f"Memory warning: below the preferred {self.preferred_available_mib} MiB reserve "
                  f"({available / MIB:.0f} MiB currently available)", file=sys.stderr)


def snapshot(backend: psutil.Process | None = None) -> dict:
    physical = psutil.virtual_memory()
    swap = psutil.swap_memory()
    client = psutil.Process().memory_info()
    server_rss = 0
    server_os_peak = None
    if backend is not None:
        try:
            info = backend.memory_info()
            server_rss = info.rss
            server_os_peak = getattr(info, "peak_wset", None)
        except psutil.NoSuchProcess:
            pass
    return {
        "total_physical_bytes": physical.total,
        "available_physical_bytes": physical.available,
        "system_physical_used_bytes": physical.total - physical.available,
        "client_working_set_bytes": client.rss,
        "client_os_peak_working_set_bytes": getattr(client, "peak_wset", None),
        "backend_working_set_bytes": server_rss,
        "backend_os_peak_working_set_bytes": server_os_peak,
        "combined_working_set_bytes": client.rss + server_rss,
        "system_swap_used_bytes": swap.used,
        "system_swap_total_bytes": swap.total,
        "system_swap_in_bytes": swap.sin if sys.platform != "win32" else None,
        "system_swap_out_bytes": swap.sout if sys.platform != "win32" else None,
    }


class MemoryWatch:
    def __init__(self, process: Popen, policy: MemoryPolicy):
        self.process = process
        self.backend = psutil.Process(process.pid)
        self.policy = policy
        self.reason = None
        self.below_floor_since = None
        self.deadline = None
        self.stats = None
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def begin(self, timeout: float) -> None:
        with self.lock:
            self.check()
            self.deadline = time.monotonic() + timeout
            self.stats = {
                "samples": 0,
                "peak_backend_working_set_bytes": 0,
                "peak_combined_working_set_bytes": 0,
                "peak_system_physical_used_bytes": 0,
                "peak_system_swap_used_bytes": 0,
                "backend_os_peak_working_set_bytes": None,
                "min_available_physical_bytes": None,
            }
            self._take_sample()

    def end(self) -> dict:
        with self.lock:
            self._take_sample()
            result, self.stats = self.stats, None
            self.deadline = None
            return result or {}

    def check(self) -> None:
        if self.reason:
            raise ManimGPTError(self.reason)

    def close(self) -> None:
        self.done.set()
        self.thread.join()

    def _take_sample(self) -> dict:
        now = time.monotonic()
        reading = snapshot(self.backend)
        available = reading["available_physical_bytes"]
        if self.stats is not None:
            self.stats["samples"] += 1
            low = self.stats["min_available_physical_bytes"]
            self.stats["min_available_physical_bytes"] = available if low is None else min(low, available)
            for key in ("backend_working_set_bytes", "combined_working_set_bytes",
                        "system_physical_used_bytes", "system_swap_used_bytes"):
                peak = f"peak_{key}"
                self.stats[peak] = max(self.stats[peak], reading[key])
            os_peak = reading["backend_os_peak_working_set_bytes"]
            if os_peak is not None:
                self.stats["backend_os_peak_working_set_bytes"] = os_peak
        if available < self.policy.emergency_available_mib * MIB:
            self.reason = f"Backend stopped at the emergency physical RAM floor ({available / MIB:.0f} MiB available)"
        elif available < self.policy.minimum_available_mib * MIB:
            if self.below_floor_since is None:
                self.below_floor_since = now
            if now - self.below_floor_since >= self.policy.pressure_seconds:
                self.reason = (f"Backend stopped after sustained physical RAM pressure "
                               f"({available / MIB:.0f} MiB available)")
        else:
            self.below_floor_since = None
        if self.deadline is not None and now >= self.deadline and not self.reason:
            self.reason = "Backend stopped after the configured operation timeout"
        return reading

    def _watch(self) -> None:
        while not self.done.wait(self.policy.sample_interval_seconds):
            with self.lock:
                try:
                    self._take_sample()
                except (OSError, psutil.Error) as exc:
                    self.reason = f"Memory monitoring failed: {exc}"
                if self.reason:
                    self.process.kill()
                    return
