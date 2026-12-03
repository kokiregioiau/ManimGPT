"""Local web UI server: stdlib only, bound to 127.0.0.1, guarded by a per-launch token.

Heavy work goes through the same entry points as the CLI. Generation and rendering run in this process (they hold the
shared heavy-work lock themselves); training and comparison jobs run the `manimgpt` CLI as a child process, so the CLI's
admission checks, Job Objects, and reports apply unchanged.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import secrets
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from manimgpt.config import ManimGPTError, load_config
from manimgpt.models.loader import lock_status
from manimgpt.ui import data

STATIC = Path(__file__).with_name("static")
MAX_BODY = 64 * 1024
HEAVY = {"generate", "recode", "render-fixture", "render-approved", "train-domain", "train-adapter", "compare"}


class Job:
    def __init__(self, kind: str, label: str):
        self.id = secrets.token_hex(4)
        self.kind, self.label = kind, label
        self.state = "queued"
        self.phase = "waiting for the heavy-work lock"
        self.run = None
        self.started, self.ended = time.time(), None
        self.result, self.error = None, None
        self.fragments: list[str] = []
        self.cancelled = False
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.command: list[str] | None = None
        self.log: Path | None = None
        self.mutex = threading.Lock()

    def view(self, since: int | None = None, *, include_live_log: bool = True) -> dict:
        with self.mutex:
            body = {"id": self.id, "kind": self.kind, "label": self.label, "state": self.state, "phase": self.phase,
                    "run": self.run, "started": self.started, "ended": self.ended, "error": self.error,
                    "result": self.result, "command": self.command, "fragment_count": len(self.fragments)}
            if since is not None:
                body["fragments"] = self.fragments[since:]
            log = self.log
        if log is not None and (body["state"] in {"failed", "stopped"}
                                or include_live_log and body["state"] in {"running", "done"}):
            body["log_tail"] = _tail(log)
        return body

    @property
    def active(self) -> bool:
        return self.state in {"queued", "running"}


def _tail(path: Path, lines: int = 30) -> list[str]:
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            stream.seek(max(0, end - 16384))
            text = stream.read(16384).decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


class Stopped(ManimGPTError):
    pass


class Jobs:
    def __init__(self, project: Path):
        self.project = project
        self.items: dict[str, Job] = {}
        self.mutex = threading.Lock()

    def list(self) -> list[dict]:
        with self.mutex:
            jobs = sorted(self.items.values(), key=lambda job: job.started, reverse=True)
        return [job.view(include_live_log=False) for job in jobs[:20]]

    def get(self, job_id: str) -> Job:
        job = self.items.get(job_id)
        if job is None:
            raise LookupError("Unknown job")
        return job

    def active_runs(self) -> set[str]:
        names = {job.run for job in self.items.values() if job.active and job.run}
        holder = lock_status(self.project)
        if holder.get("held"):
            purpose = str(holder.get("purpose", ""))
            if "· " in purpose:
                names.add(purpose.rsplit("· ", 1)[1].strip())
        return names

    def busy(self) -> Job | None:
        return next((job for job in self.items.values() if job.active and job.kind in HEAVY), None)

    def _register(self, job: Job) -> Job:
        with self.mutex:
            other = self.busy()
            if other is not None:
                raise ManimGPTError(f"{other.label} is still {other.state}; one heavy job runs at a time")
            self.items[job.id] = job
        return job

    def _wait_for_lock(self, job: Job) -> None:
        while lock_status(self.project).get("held"):
            if job.cancelled:
                raise Stopped("Stopped while waiting for the heavy-work lock")
            holder = lock_status(self.project)
            with job.mutex:
                job.state, job.phase = "queued", f"waiting for lock · {holder.get('purpose', 'another task')}"
            time.sleep(1)
        with job.mutex:
            job.state = "running"

    # --- in-process jobs ---------------------------------------------------------------------------------------------

    def start_thread(self, kind: str, label: str, work, *, needs_lock: bool = True) -> Job:
        job = self._register(Job(kind, label))

        def body():
            try:
                if needs_lock:
                    self._wait_for_lock(job)
                else:
                    with job.mutex:
                        job.state = "running"
                result = work(job)
                with job.mutex:
                    job.result, job.state = result, "done"
            except Stopped as exc:
                with job.mutex:
                    job.state, job.error = "stopped", str(exc)
            except ManimGPTError as exc:
                with job.mutex:
                    job.state, job.error = ("stopped" if job.cancelled else "failed"), str(exc)
            except Exception as exc:  # noqa: BLE001 - a background job must report every failure to the UI
                traceback.print_exc()
                with job.mutex:
                    job.state, job.error = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                with job.mutex:
                    job.ended = time.time()

        job.thread = threading.Thread(target=body, name=f"job-{job.id}", daemon=True)
        job.thread.start()
        return job

    # --- CLI jobs ------------------------------------------------------------------------------------------------------

    def start_cli(self, kind: str, label: str, arguments: list[str], prefix: str) -> Job:
        holder = lock_status(self.project)
        if holder.get("held"):
            raise ManimGPTError(f"The heavy-work lock is held by {holder.get('purpose', 'another task')}")
        job = self._register(Job(kind, label))
        folder = self.project / ".runtime" / "ui-jobs"
        folder.mkdir(parents=True, exist_ok=True)
        job.log = folder / f"{job.id}.log"
        job.command = ["manimgpt", *arguments]
        runs = self.project / "runs"
        before = {path.name for path in runs.iterdir()} if runs.is_dir() else set()
        with job.log.open("wb") as log:
            job.process = subprocess.Popen(
                [sys.executable, "-m", "manimgpt", "--project", str(self.project), *arguments], cwd=self.project,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        job.state, job.phase = "running", "starting"

        def watch():
            while job.process.poll() is None:
                if job.run is None and runs.is_dir():
                    fresh = [path for path in runs.iterdir()
                             if path.name not in before and path.name.startswith(prefix) and path.is_dir()]
                    if fresh:
                        with job.mutex:
                            job.run = max(fresh, key=lambda path: path.stat().st_ctime).name
                            job.phase = "running"
                time.sleep(0.5)
            code = job.process.returncode
            if job.run is None and runs.is_dir():
                fresh = [path for path in runs.iterdir() if path.name not in before and path.name.startswith(prefix)]
                job.run = fresh[0].name if fresh else None
            with job.mutex:
                job.ended = time.time()
                job.result = {"exit_code": code}
                if job.cancelled:
                    job.state, job.error = "stopped", "Stopped by user"
                elif code == 0:
                    job.state = "done"
                else:
                    job.state = "failed"
                    job.error = {2: "Blocked at memory admission"}.get(code, f"Exited with code {code}")

        job.thread = threading.Thread(target=watch, name=f"job-{job.id}", daemon=True)
        job.thread.start()
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        job.cancelled = True
        if job.process is not None and job.process.poll() is None:
            # Killing the CLI closes its Job Object handle, which ends its training workers with it.
            job.process.kill()
        return job

    def shutdown(self, wait_seconds: float = 20) -> None:
        for job in list(self.items.values()):
            if job.active and job.process is None:
                job.cancelled = True
        deadline = time.time() + wait_seconds
        for job in list(self.items.values()):
            if job.thread is not None and job.process is None:
                job.thread.join(max(0.0, deadline - time.time()))


# --- job definitions ---------------------------------------------------------------------------------------------------

def start_job(project: Path, jobs: Jobs, body: dict) -> Job:
    kind = body.get("kind")
    if kind == "recode":
        from manimgpt.manim.recode import METHODS, recode_scene
        from manimgpt.manim.visual_workflow import recode_parent

        source, method = body.get("source"), body.get("method", "fix")
        instruction = body.get("instruction", "")
        if not isinstance(source, str) or not isinstance(instruction, str) or not isinstance(method, str) or method not in METHODS:
            raise ManimGPTError("Provide scene source and a supported recode method.")
        parent = recode_parent(project, body.get("visual_repair"), source)

        def work(job: Job):
            with job.mutex:
                job.phase = "rewriting selected lines" if method == "rewrite" else "checking scene source"

            def on_fragment(text: str):
                if job.cancelled:
                    raise Stopped("Stopped by user")
                with job.mutex:
                    job.fragments.append(text)

            def on_run(run: Path):
                with job.mutex:
                    job.run = run.name

            result = recode_scene(project, source, method, instruction, body.get("start"), body.get("end"),
                                  body.get("model"), on_fragment, on_run, visual_parent=parent,
                                  budget=body.get("budget", "standard"))
            return {"run": Path(result["run"]).name, "passed": result["passed"]}

        return jobs.start_thread("recode", "recode scene", work, needs_lock=method == "rewrite")
    if kind == "generate":
        from manimgpt.studio import generate_scene, local_scene_plan

        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            raise ManimGPTError("Enter a scene prompt.")
        variant = body.get("variant") if body.get("variant") in {"baseline", "improved", "verified", "composed"} else "improved"
        model = body.get("model") or None
        approach = body.get("storyboard_approach")
        if approach is not None and (variant != "composed" or approach not in
                                     ("head_to_tail", "parallelogram", "two_routes")):
            raise ManimGPTError("Choose a supported vector storyboard approach in Composed mode.")
        local = local_scene_plan(prompt, variant, storyboard_approach=approach) is not None

        def work(job: Job):
            with job.mutex:
                job.phase = "checking request" if local else "loading model"

            def on_fragment(text: str):
                if job.cancelled:
                    raise Stopped("Stopped by user")
                with job.mutex:
                    job.fragments.append(text)
                    job.phase = "streaming"

            def on_run(run: Path):
                with job.mutex:
                    job.run = run.name

            result = generate_scene(project, prompt, model, variant, on_fragment=on_fragment, on_run=on_run,
                                    budget=body.get("budget", "standard"), storyboard_approach=approach)
            result.pop("reply", None)
            return {"run": Path(result["run"]).name, "passed": result["passed"]}

        return jobs.start_thread("generate", f"generate · {prompt[:40]}", work, needs_lock=not local)
    if kind == "render-fixture":
        from manimgpt.studio import render_fixture

        fixture = str(body.get("fixture", ""))
        if fixture not in {row["id"] for row in data.fixtures()}:
            raise ManimGPTError("Unknown trusted fixture")

        def work(job: Job):
            with job.mutex:
                job.phase = "rendering trusted fixture"
            result = render_fixture(project, fixture)
            video = (result.get("render") or {}).get("video")
            with job.mutex:
                job.run = result["run"]
            return {"passed": result["passed"], "video": _media_path(project, video),
                    "render_run": result["run"],
                    "error": (result.get("render") or {}).get("error") or result["report"].get("error")}

        return jobs.start_thread("render-fixture", f"render · {fixture}", work)
    if kind == "render-approved":
        from manimgpt.studio import RENDER_QUALITIES, render_approved

        run = data._run_path(project, str(body.get("run", "")))
        sha = str(body.get("sha256", ""))
        scene = str(body.get("scene_class", ""))
        quality = body.get("quality", "preview")
        if quality not in RENDER_QUALITIES:
            raise ManimGPTError("Choose preview, layout or 720p render quality.")
        if body.get("acknowledged") is not True or body.get("typed_scene_class") != scene:
            raise ManimGPTError("Approval needs the acknowledgement and the scene class typed exactly")

        def work(job: Job):
            with job.mutex:
                job.phase = f"rendering {scene}"

            def on_phase(phase: str):
                with job.mutex:
                    job.phase = phase

            result = render_approved(project, run, sha, scene, quality=quality,
                                     vision_review_requested=body.get("vision_review") is True, on_phase=on_phase)
            with job.mutex:
                job.run = Path(result["run"]).name
            return _studio_render_result(project, Path(result["run"]).name)

        return jobs.start_thread("render-approved", f"render · {scene}", work)
    options = body.get("options") or {}
    if kind == "train-domain":
        overrides = data.training_overrides("domain", options)
        arguments = ["train", "domain"]
        flags = {"domain_expert": "--expert", "domain_epochs": "--epochs", "domain_learning_rate": "--lr",
                 "rank": "--rank", "alpha": "--alpha"}
        for key, flag in flags.items():
            if key in overrides:
                arguments += [flag, str(overrides[key])]
        if "target_layers" in overrides:
            arguments += ["--layer", str(overrides["target_layers"][0])]
        return jobs.start_cli("train-domain", f"domain · {overrides['domain_expert']}", arguments, "domain-")
    if kind == "train-adapter":
        arguments = ["train", "adapter", "--dry-run"]
        if options.get("streamed", True):
            arguments.append("--streamed")
        if options.get("precision") == "BF16":
            arguments += ["--precision", "bfloat16"]
        elif options.get("precision") == "FP32":
            arguments += ["--precision", "float32"]
        prefix = "adapter-gate-"
        if options.get("pipeline"):
            arguments.append("--pipeline-check")
            prefix = "adapter-smoke-"
        return jobs.start_cli("train-adapter", "LoRA gate", arguments, prefix)
    if kind == "compare":
        selected = [str(item) for item in body.get("runs") or []]
        checks = data.provenance_checks(project, selected)
        if not checks["ok"]:
            raise ManimGPTError(checks["reason"])
        arguments = ["train", "compare", "--adapters", *[f"runs/{name}" for name in checks["domain"]]]
        if checks["control"]:
            arguments += ["--control", f"runs/{checks['control']}"]
        return jobs.start_cli("compare", "compare adapters", arguments, "compare-")
    raise ManimGPTError("Unknown job kind")


def _media_path(project: Path, video: str | None) -> str | None:
    if not video:
        return None
    path = Path(video).resolve()
    root = (project / "runs").resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else None


def _visual_comparison(project, repair, after):
    if not repair:
        return None
    from manimgpt.manim.visual_workflow import render_report

    _, report = render_report(project, repair["before"])
    before = report.get("visual_review", {})
    issue = next((item for item in before.get("issues", []) if item["id"] == repair["issue"]), None)
    if issue is None:
        return None
    frames = before.get("frames", [])
    index = issue.get("frame")
    old = frames[index] if type(index) is int and 0 <= index < len(frames) else {}
    new_frames = after.get("frames", [])
    index = after.get("comparison_frame")
    new = new_frames[index] if type(index) is int and 0 <= index < len(new_frames) else {}
    if not new:
        new = min(new_frames, key=lambda frame: abs(frame["timestamp_s"] - issue["timestamp_s"]), default={})
    return repair | {"before_media": _media_path(project, old.get("path")), "after_media": new.get("media"),
                     "before_time": old.get("timestamp_s"), "after_time": new.get("timestamp_s")}


def _studio_render_result(project, run_id):
    from manimgpt.manim.visual_workflow import release_status, render_report, report_video

    directory, report = render_report(project, run_id)
    worker = report.get("worker", {})
    cases = worker.get("cases", [])
    case = cases[0] if cases else {}
    review = report.get("vision_review") or {}
    audit = report.get("visual_review") or {}
    for section in (review, audit):
        for frame in section.get("frames", []):
            frame["media"] = _media_path(project, frame.pop("path", None))
    release = release_status(report)
    if release != "draft":
        try:
            report_video(directory, report)
        except ManimGPTError as exc:
            release = "draft"
            audit = audit | {"status": "partial", "error": str(exc), "coverage": "partial"}
    return {"passed": case.get("status") == "passed" and not worker.get("error"),
            "video": _media_path(project, case.get("video")), "error": worker.get("error") or case.get("error"),
            "render_run": run_id, "quality": report.get("quality"), "vision_review": review,
            "visual_review": audit, "release_status": release,
            "visual_repair": _visual_comparison(project, report.get("visual_repair"), audit)}


# --- HTTP -----------------------------------------------------------------------------------------------------------------

def make_handler(project: Path, token: str, jobs: Jobs, allowed_hosts: set[str]):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ManimGPT-UI"
        sys_version = ""

        def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
            if "/api/state" not in (args[0] if args else ""):
                message = (format % args).replace(token, "[session token]")
                sys.stderr.write(f"{self.log_date_time_string()} {message}\n")

        def _headers(self, status: int, content_type: str, length: int, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
                             "base-uri 'none'; form-action 'none'")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()

        def _json(self, payload, status: int = 200):
            body = json.dumps(payload, allow_nan=False, default=str).encode("utf-8")
            self._headers(status, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def _error(self, status: int, message: str):
            self._json({"error": message}, status)

        def _host_ok(self) -> bool:
            if self.headers.get("Host", "") not in allowed_hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin.removeprefix("http://") in allowed_hosts

        def _token_ok(self, query: dict) -> bool:
            supplied = self.headers.get("X-ManimGPT-Token") or (query.get("t") or [""])[0]
            return hmac.compare_digest(supplied.encode(), token.encode())

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ManimGPTError("Request body too large")
            if self.headers.get_content_type() != "application/json":
                raise ManimGPTError("Expected application/json")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ManimGPTError("Expected a JSON object")
            return payload

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_HEAD(self):
            self._error(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed")

        def _handle(self, method: str):
            if not self._host_ok():
                return self._error(HTTPStatus.FORBIDDEN, "Unexpected Host or Origin")
            parts = urlsplit(self.path)
            query = parse_qs(parts.query)
            path = parts.path
            try:
                if method == "GET" and not path.startswith(("/api/", "/media/")):
                    return self._static(path)
                if not self._token_ok(query):
                    return self._error(HTTPStatus.UNAUTHORIZED, "Missing or wrong session token; reopen the URL "
                                                                "printed by `manimgpt ui`")
                if path.startswith("/media/"):
                    return self._media(path.removeprefix("/media/"))
                payload = self._body() if method == "POST" else {}
                result = self._route(method, path, query, payload)
                if result is None:
                    return self._error(HTTPStatus.NOT_FOUND, "Not found")
                return self._json(result)
            except LookupError as exc:
                return self._error(HTTPStatus.NOT_FOUND, str(exc.args[0] if exc.args else exc))
            except (ManimGPTError, ValueError) as exc:
                return self._error(HTTPStatus.CONFLICT, str(exc))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return None
            except Exception as exc:  # noqa: BLE001 - report unexpected failures to the page, keep serving
                traceback.print_exc()
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

        def _route(self, method: str, path: str, query: dict, body: dict):
            arg = lambda name, default="": (query.get(name) or [default])[0]  # noqa: E731
            if method == "GET":
                if path == "/api/state":
                    return {"ram": data.memory_now(project), "lock": lock_status(project), "jobs": jobs.list(),
                            "time": time.time()}
                if path == "/api/host":
                    return data.system_status(project)
                if path == "/api/history":
                    return data.history(project, arg("q"))
                if path.startswith("/api/generation/"):
                    return data.generation(project, path.rsplit("/", 1)[1])
                if path == "/api/route":
                    return data.route_preview(project, arg("prompt")[:4000])
                if path == "/api/runs":
                    return data.runs(project, jobs.active_runs())
                if path.startswith("/api/runs/") and path.endswith("/sha"):
                    run_id = path.removeprefix("/api/runs/").removesuffix("/sha")
                    return {"sha256": data.artifact_hash(project, run_id, arg("path"))}
                if path.startswith("/api/runs/"):
                    return data.run_detail(project, path.removeprefix("/api/runs/"), jobs.active_runs())
                if path == "/api/adapters":
                    return data.adapters(project)
                if path == "/api/evaluation":
                    return data.evaluation(project, arg("source", "real"))
                if path == "/api/data":
                    return data.data_overview(project)
                if path == "/api/fixtures":
                    return data.fixtures()
                if path == "/api/visual/rules":
                    from manimgpt.manim.visual_workflow import memory_items

                    return {"rules": memory_items(project)}
                if path.startswith("/api/visual/render/"):
                    return _studio_render_result(project, path.removeprefix("/api/visual/render/"))
                if path == "/api/train/defaults":
                    return data.training_defaults(project)
                if path.startswith("/api/jobs/"):
                    since = arg("since")
                    return jobs.get(path.removeprefix("/api/jobs/")).view(int(since) if since else None)
            if method == "POST":
                if path.startswith("/api/visual/"):
                    from manimgpt.manim.visual_workflow import confirm_repair, finalize_render, prepare_repair, set_rule_enabled

                    run = str(body.get("run", ""))
                    if path == "/api/visual/repair":
                        return prepare_repair(project, run, str(body.get("issue", "")))
                    if path == "/api/visual/confirm":
                        return confirm_repair(project, run)
                    if path == "/api/visual/release":
                        return finalize_render(project, run, body.get("reason"), body.get("dismissed"))
                    if path == "/api/visual/rule":
                        return set_rule_enabled(project, str(body.get("id", "")), body.get("enabled"))
                if path == "/api/preflight":
                    return data.preflight(project, str(body.get("kind")), body.get("options") or {})
                if path == "/api/vision-feedback":
                    from manimgpt.manim.vision_critic import save_feedback

                    return save_feedback(project, str(body.get("run", "")), str(body.get("feedback", "")))
                if path == "/api/provenance":
                    return data.provenance_checks(project, [str(item) for item in body.get("runs") or []])
                if path == "/api/jobs":
                    return start_job(project, jobs, body).view(0)
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    return jobs.cancel(path.removeprefix("/api/jobs/").removesuffix("/cancel")).view()
            return None

        def _static(self, path: str):
            name = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
            target = (STATIC / name).resolve()
            if not target.is_relative_to(STATIC.resolve()) or not target.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            body = target.read_bytes()
            kind = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                    ".svg": "image/svg+xml"}.get(target.suffix, "application/octet-stream")
            self._headers(200, f"{kind}; charset=utf-8" if kind.startswith("text") else kind, len(body))
            self.wfile.write(body)

        def _media(self, relative: str):
            root = (project / "runs").resolve()
            target = (root / relative).resolve()
            suffix = target.suffix.lower()
            images = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
            if not target.is_relative_to(root) or suffix not in {".mp4", *images} or not target.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            size = target.stat().st_size
            if suffix in images:
                self._headers(HTTPStatus.OK, images[suffix], size)
                with target.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        self.wfile.write(chunk)
                return
            start, end = 0, size - 1
            status = HTTPStatus.OK
            ranged = self.headers.get("Range", "")
            if ranged.startswith("bytes="):
                first, _, last = ranged.removeprefix("bytes=").split(",")[0].partition("-")
                try:
                    if first:
                        start, end = int(first), int(last) if last else size - 1
                    else:
                        start, end = max(0, size - int(last)), size - 1
                except ValueError:
                    start, end = 0, size - 1
                end = min(end, size - 1)
                if start > end:
                    self._headers(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "text/plain", 0,
                                  {"Content-Range": f"bytes */{size}"})
                    return None
                status = HTTPStatus.PARTIAL_CONTENT
            with target.open("rb") as stream:
                stream.seek(start)
                body = stream.read(end - start + 1)
            extra = {"Accept-Ranges": "bytes"}
            if status == HTTPStatus.PARTIAL_CONTENT:
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._headers(status, mimetypes.types_map.get(".mp4", "video/mp4"), len(body), extra)
            self.wfile.write(body)
            return None

    return Handler


def serve(project: Path, port: int = 0, open_browser: bool = True) -> int:
    load_config(project, "memory")  # fail early outside a project
    token = secrets.token_urlsafe(24)
    jobs = Jobs(project)
    server = ThreadingHTTPServer(("127.0.0.1", port), None)
    server.daemon_threads = True
    bound = server.server_address[1]
    allowed = {f"127.0.0.1:{bound}", f"localhost:{bound}"}
    server.RequestHandlerClass = make_handler(project, token, jobs, allowed)
    url = f"http://127.0.0.1:{bound}/#{token}"
    print(f"ManimGPT UI: {url}\nServing {project} on 127.0.0.1 only. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Stopping: cancelling in-process jobs (training started from the UI keeps running).", flush=True)
    finally:
        jobs.shutdown()
        server.server_close()
    return 0
