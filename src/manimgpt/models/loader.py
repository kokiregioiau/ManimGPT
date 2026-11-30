import os
import re
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from http.client import HTTPException
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.hardware.monitor import MemoryPolicy, MemoryWatch, snapshot
from manimgpt.models.inference import request_json
from manimgpt.models.registry import Model


GENERATION_BUDGETS = ("standard", "long")


@dataclass(frozen=True)
class Settings:
    backend: str
    backend_release: str
    backend_archive_sha256: str
    context_tokens: int
    max_tokens: int
    threads: int
    batch_tokens: int
    repack_weights: bool
    seed: int
    temperature: float
    startup_timeout_seconds: float
    request_timeout_seconds: float
    manim_version: str

    def __post_init__(self):
        if not 0 < self.max_tokens < self.context_tokens:
            raise ManimGPTError("max_tokens must be positive and strictly less than context_tokens")
        if not 0 < self.batch_tokens <= self.context_tokens or self.threads < 1:
            raise ManimGPTError("Invalid batch size or thread count")
        if not self.temperature >= 0 or not min(self.startup_timeout_seconds, self.request_timeout_seconds) > 0:
            raise ManimGPTError("Invalid temperature or timeout")

    def for_budget(self, budget: str):
        if budget == "standard":
            return self
        if budget == "long":
            return replace(self, context_tokens=max(self.context_tokens, 8192),
                           max_tokens=max(self.max_tokens, 3072),
                           request_timeout_seconds=max(self.request_timeout_seconds, 300))
        raise ManimGPTError("Choose the Standard or Long generation budget.")


LOCK_HOLDER = Path(".runtime", "inference.lock.json")


@contextmanager
def heavy_work_lock(project: Path, purpose: str | None = None):
    path = project / ".runtime" / "inference.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    holder = project / LOCK_HOLDER
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ManimGPTError("Another inference, rendering, or training task holds the project lock") from exc
        # Advisory record of the holder for status displays; the byte-range lock above stays authoritative.
        write_json(holder, {"pid": os.getpid(), "purpose": purpose or " ".join(sys.argv[1:4]) or "python",
                            "started": time.time()})
        try:
            yield
        finally:
            holder.unlink(missing_ok=True)


def lock_status(project: Path) -> dict:
    """Read the lock holder without touching the lock itself, so polling can never make a job fail to acquire it."""
    import json

    import psutil

    holder = project / LOCK_HOLDER
    try:
        record = json.loads(holder.read_bytes())
    except (OSError, ValueError):
        return {"held": False}
    if not isinstance(record, dict) or not psutil.pid_exists(int(record.get("pid", -1))):
        return {"held": False, "stale_record": True}
    return {"held": True, **record}


class Backend:
    def __init__(self, project: Path, model: Model, settings: Settings, policy: MemoryPolicy, run: Path,
                 extra_args: tuple[str, ...] = ()):
        self.project = project
        self.model = model
        self.settings = settings
        self.policy = policy
        self.run = run
        self.extra_args = tuple(extra_args)
        self.log_path = run / "llama-server.log"
        self.key = secrets.token_urlsafe(32)
        self.process = None
        self.watch = None
        self.report = {"model": model.metadata(project), "settings": asdict(settings),
                       "memory_policy": asdict(policy), "requests": [], "status": "starting"}

    def start(self) -> None:
        self.report["before_loading"] = snapshot()
        self.policy.admit()
        exe = (self.project / self.settings.backend).resolve()
        if not exe.is_file():
            raise ManimGPTError(f"llama-server not found at {exe}. See the README for setup.")
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=False, timeout=10)
        self.report["backend_version"] = (version.stdout + version.stderr).strip()
        if version.returncode or f"build {self.settings.backend_release.removeprefix('b')}," not in self.report["backend_version"]:
            raise ManimGPTError(f"Expected llama.cpp {self.settings.backend_release} at {exe}")
        verifying = time.perf_counter()
        model_path = self.model.verify(self.project)
        self.report["model_verification_seconds"] = time.perf_counter() - verifying
        self.policy.admit()
        self.report["model_sha256_verified"] = True
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        profile = load_config(self.project, "models").get("inference_profiles", {}).get(self.model.name, {})
        profile_args = []
        if cache_type := profile.get("kv_cache_type"):
            profile_args.extend(("--cache-type-k", cache_type, "--cache-type-v", cache_type))
        if profile.get("warmup") is False:
            profile_args.append("--no-warmup")
        args = [str(exe), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(self.port),
                "--offline", "--no-ui", "--no-agent", "--no-webui-mcp-proxy", "--parallel", "1",
                "--n-gpu-layers", "0", "--load-mode", "mmap", "--jinja", "--no-context-shift",
                "--no-cache-prompt", "--cache-ram", "0", "--no-cache-idle-slots", "--log-verbosity", "4",
                "--ctx-size", str(self.settings.context_tokens),
                "--threads", str(self.settings.threads), "--threads-batch", str(self.settings.threads),
                "--batch-size", str(self.settings.batch_tokens), "--ubatch-size", str(self.settings.batch_tokens),
                "--repack" if self.settings.repack_weights else "--no-repack",
                "--threads-http", "2", *profile_args, *self.extra_args, "--api-key", self.key]
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}
        self.report["command"] = args[:-1] + ["[ephemeral local key]"]
        started = time.perf_counter()
        with self.log_path.open("wb") as log:
            self.process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                            cwd=exe.parent, env=env,
                                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        self.watch = MemoryWatch(self.process, self.policy)
        self.watch.begin(self.settings.startup_timeout_seconds)
        try:
            while self.process.poll() is None:
                self.watch.check()
                try:
                    health = request_json(self, "/health", timeout=1, accept_loading=True)
                    if health.get("status") == "ok":
                        props = request_json(self, "/props", timeout=3)
                        if props.get("chat_template"):
                            self.report["chat_template"] = props["chat_template"]
                            self.report["at_ready"] = snapshot(self.watch.backend)
                            break
                except (OSError, HTTPException):
                    pass
                time.sleep(0.1)
            else:
                self.watch.check()
                raise ManimGPTError(f"llama-server exited during startup (code {self.process.returncode}); see {self.log_path}")
        finally:
            self.report["initialization"] = self.watch.end()
            self.report["initialization_seconds"] = time.perf_counter() - started
        self.watch.check()
        self.report["status"] = "ready"

    def stop(self) -> None:
        if self.watch:
            self.watch.close()
            self.report["before_unloading"] = snapshot(self.watch.backend)
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
            self.report["backend_return_code"] = self.process.wait(timeout=10)
        self.report["after_unloading"] = snapshot()
        if self.log_path.is_file():
            log = self.log_path.read_text(encoding="utf-8", errors="replace")
            self.report["kv_buffers"] = [
                {"device": device, "reported_mib": float(size)} for device, size in
                re.findall(r"(\S+) KV buffer size\s*=\s*([\d.]+) MiB", log)
            ]
            self.report["kv_reported_bytes"] = (round(sum(item["reported_mib"] for item in self.report["kv_buffers"]) * 2**20)
                                                if self.report["kv_buffers"] else None)
        write_json(self.run / "session.json", self.report)


@contextmanager
def load_backend(project: Path, model: Model, settings: Settings, policy: MemoryPolicy, run: Path,
                 extra_args: tuple[str, ...] = (), lock_held: bool = False):
    """Start llama-server under the shared heavy-work lock (or inside a caller that already holds it)."""
    with nullcontext() if lock_held else heavy_work_lock(project, f"llama-server {model.name} · {run.name}"):
        backend = Backend(project, model, settings, policy, run, extra_args)
        try:
            backend.start()
            yield backend
            backend.report["status"] = "completed"
        except BaseException as exc:
            backend.report.update(status="failed", error=str(exc) or type(exc).__name__)
            raise
        finally:
            backend.stop()
