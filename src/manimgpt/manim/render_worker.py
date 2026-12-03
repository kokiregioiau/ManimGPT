import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from manimgpt.config import ManimGPTError, write_json
from manimgpt.dataset.schema import Example
from manimgpt.hardware.monitor import MIB, MemoryPolicy, MemoryWatch
from manimgpt.hardware.windows_job import limited_job
from manimgpt.manim.latex import LatexBroker


HOSTED_RENDER_ENV = frozenset({
    "APPDATA", "COMSPEC", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PATHEXT",
    "PROGRAMDATA", "PROGRAMFILES", "SYSTEMDRIVE", "SYSTEMROOT", "USERPROFILE", "WINDIR",
})


@dataclass(frozen=True)
class RenderSettings:
    pixel_width: int
    pixel_height: int
    frame_rate: int
    wall_seconds_per_group: int
    cpu_seconds_per_group: int
    process_commit_limit_mib: int
    cpu_cores: int

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ManimGPTError("Render settings must be positive integers")
        if self.pixel_width % 2 or self.pixel_height % 2:
            raise ManimGPTError("Render dimensions must be even for MP4 encoding")


def render_group(examples: list[Example], run: Path, settings: RenderSettings, policy: MemoryPolicy) -> dict:
    return render_sources([asdict(example) for example in examples], examples[0].construction,
                          examples[0].manim_version, run, settings, policy)


def render_sources(fixtures: list[dict], group: str, manim_version: str, run: Path, settings: RenderSettings,
                   policy: MemoryPolicy) -> dict:
    """Render sources in the Job Object worker. Callers decide what may run: trusted fixtures, or a source the user
    explicitly approved by hash. Each dict needs id and source; scene_class defaults to Fixture."""
    if sys.platform != "win32":
        raise ManimGPTError("Controlled fixture rendering requires the Windows Job Object worker")
    policy.admit()
    artifact = run / group
    artifact.mkdir(parents=True)
    started = time.perf_counter()
    report = {"construction": group, "cases": [], "stdout": str(artifact / "stdout.log"),
              "stderr": str(artifact / "stderr.log"), "error": None}
    with TemporaryDirectory(prefix="manimgpt-render-") as directory:
        temp = Path(directory).resolve()
        latex = LatexBroker(temp, run.parent / ".tex-cache")
        write_json(temp / "request.json", {"fixtures": fixtures, "manim_version": manim_version,
                                           "video": {key: getattr(settings, key) for key in
                                                     ("pixel_width", "pixel_height", "frame_rate")}})
        worker = Path(__file__).with_name("_render_child.py")
        # Use the base interpreter to avoid the Windows venv launcher creating a second process.
        args = [str(Path(sys.base_prefix) / "python.exe"), "-I", str(worker), sysconfig.get_path("purelib")]
        env = dict(os.environ)
        if env.get("GITHUB_ACTIONS") == "true":
            env = {name: value for name, value in env.items() if name.upper() in HOSTED_RENDER_ENV}
        env.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
        env.update(TEMP=str(temp), TMP=str(temp))
        with Path(report["stdout"]).open("wb") as stdout, Path(report["stderr"]).open("wb") as stderr:
            process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env, cwd=temp,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            watch = None
            try:
                with limited_job(process.pid, settings.cpu_seconds_per_group, settings.process_commit_limit_mib * MIB):
                    child = psutil.Process(process.pid)
                    affinity = child.cpu_affinity()[:settings.cpu_cores]
                    child.cpu_affinity(affinity)
                    report["cpu_affinity"] = affinity
                    watch = MemoryWatch(process, policy)
                    watch.begin(settings.wall_seconds_per_group)
                    # The renderer begins importing or running source after resource controls are attached.
                    process.stdin.write(b"1")
                    process.stdin.close()
                    deadline = time.monotonic() + settings.wall_seconds_per_group
                    while process.poll() is None:
                        watch.check()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ManimGPTError("The renderer exceeded its wall-time limit")
                        latex.serve_one(remaining)
                        try:
                            process.wait(timeout=min(0.05, remaining))
                        except subprocess.TimeoutExpired:
                            pass
                    watch.check()
                    if process.returncode:
                        report["error"] = f"Renderer exited with status {process.returncode}"
            except (ManimGPTError, OSError, psutil.Error, subprocess.SubprocessError) as exc:
                report["error"] = str(exc)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                process.stdin.close()
                if watch:
                    watch.close()
                    report["memory"] = watch.end()
                report["exit_code"] = process.returncode
                if latex.requests:
                    report["latex"] = {"requests": latex.requests, "compiled": latex.compiled, "cache_hits": latex.cached,
                                       "service_seconds": latex.service_seconds, "compile_seconds": latex.compile_seconds}

        expected = {fixture["id"] for fixture in fixtures}
        results = temp / "results.jsonl"
        if results.is_file():
            # The child may be interrupted during the final write. Only keep complete records.
            for line in results.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if row["id"] not in expected:
                    raise ManimGPTError(f"Unexpected or repeated renderer result {row['id']}")
                expected.remove(row["id"])
                if row.get("video"):
                    source = (temp / row["video"]).resolve()
                    if not source.is_relative_to(temp) or not source.is_file():
                        raise ManimGPTError("Renderer returned an invalid output path")
                    target = artifact / f"{row['id']}.mp4"
                    shutil.copyfile(source, target)
                    row["video"] = str(target)
                for frame in row.get("visual_review", {}).get("frames", []):
                    source = (temp / frame["path"]).resolve()
                    if source.is_relative_to(temp) and source.is_file():
                        target = artifact / source.name
                        shutil.copyfile(source, target)
                        frame["path"] = str(target)
                    else:
                        frame["path"] = None
                report["cases"].append(row)
        for fixture_id in sorted(expected):
            report["cases"].append({"id": fixture_id, "status": "not_run", "import_passed": None,
                                    "broken_verified": None, "error": report["error"] or "Missing renderer result"})
    report["seconds"] = time.perf_counter() - started
    return report
