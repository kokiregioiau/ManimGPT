import ctypes
import importlib.metadata
import json
import mmap
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import psutil

from manimgpt.config import ManimGPTError
from manimgpt.hardware.monitor import MIB, MemoryPolicy, snapshot


def _windows_system(root: Path) -> dict:
    drive = root.drive.rstrip(":")
    if len(drive) != 1 or not drive.isascii() or not drive.isalpha():
        return {"query_error": "Workspace volume has no local drive letter"}
    command = (
        "$ErrorActionPreference = 'Stop'\n"
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name\n"
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object -ExpandProperty Caption\n"
        "$gpus = @(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name)\n"
        f"$partition = Get-Partition -DriveLetter {drive}\n"
        "$disk = $partition | Get-Disk\n"
        "$media = Get-PhysicalDisk | Where-Object UniqueId -eq $disk.UniqueId | Select-Object -First 1\n"
        "@{cpu=$cpu; os=$os; gpus=$gpus; disk=@{model=$disk.FriendlyName; bus=$disk.BusType; "
        "media=$media.MediaType; physical_size_bytes=$disk.Size}} | ConvertTo-Json -Depth 4 -Compress"
    )
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                check=True, capture_output=True, encoding="utf-8", timeout=20)
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        return {"query_error": str(exc)}


def diagnose(root: Path, backend: Path, policy: MemoryPolicy) -> dict:
    initial = snapshot()
    system = _windows_system(root) if sys.platform == "win32" else {}
    features = {}
    if sys.platform == "win32":
        query = ctypes.windll.kernel32.IsProcessorFeaturePresent
        features = {name: bool(query(index)) for name, index in
                    {"SSE4.2": 38, "AVX": 39, "AVX2": 40, "AVX512F": 41}.items()}
    try:
        package_version = importlib.metadata.version("manim")
    except importlib.metadata.PackageNotFoundError:
        package_version = None
    run = {"path": str(backend), "available": False, "exit_code": None}
    if backend.is_file():
        try:
            result = subprocess.run([str(backend), "--version"], capture_output=True, text=True, timeout=10)
            run.update(available=result.returncode == 0, exit_code=result.returncode,
                       version=(result.stdout + result.stderr).strip())
        except (OSError, subprocess.SubprocessError) as exc:
            run["error"] = str(exc)
    sanity = {"requested_bytes": policy.sanity_allocation_mib * MIB, "passed": False}
    try:
        policy.admit(sanity["requested_bytes"])
        with mmap.mmap(-1, sanity["requested_bytes"]) as block:
            for index in range(0, len(block), mmap.PAGESIZE):
                block[index] = 0x5A
            sanity.update(touched_pages=len(range(0, len(block), mmap.PAGESIZE)),
                          during=snapshot(), passed=block[-mmap.PAGESIZE] == 0x5A)
    except (ManimGPTError, MemoryError, OSError) as exc:
        sanity["error"] = str(exc)
    volume = shutil.disk_usage(root)
    return {
        "platform": system.get("os") or platform.platform(),
        "cpu": {"name": system.get("cpu") or os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
                "architecture": platform.machine(), "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(), "instruction_support": features},
        "gpus": system.get("gpus"), "hardware_query_error": system.get("query_error"),
        "storage": {"location": str(root), "free_bytes": volume.free, "volume_size_bytes": volume.total,
                    **system.get("disk", {})},
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "manim": {"python_package_version": package_version, "cli_on_path": shutil.which("manim")},
        "backend": run, "memory_policy": asdict(policy), "initial_memory": initial,
        "sanity_allocation": sanity, "final_memory": snapshot(),
    }
