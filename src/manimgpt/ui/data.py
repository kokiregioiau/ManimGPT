"""Read-only views of the real project state for the local UI. Nothing here starts heavy work."""

import json
import os
import platform
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path

import psutil
import yaml

from manimgpt.config import ManimGPTError, load_config
from manimgpt.hardware.monitor import MIB, MemoryPolicy
from manimgpt.manim.render_check import render_issues
from manimgpt.manim.verified import verify_request
from manimgpt.models.loader import GENERATION_BUDGETS, Settings, lock_status
from manimgpt.models.registry import registry

KINDS = {"adapter-gate": "lora-gate", "adapter-smoke": "pipeline-check", "domain": "domain-adapter",
         "domain-smoke": "domain-pipeline", "compare": "compare", "reference": "reference", "gguf": "gguf-check",
         "adapter-gen": "generation-eval", "generate": "generate", "inference": "inference", "bench": "benchmark",
         "dataset": "dataset", "router": "router", "render": "render"}
EXIT = {"PASSED": 0, "FAILED": 1, "BLOCKED": 2}


def _read(path: Path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# --- system -------------------------------------------------------------------------------------------------------

def memory_now(project: Path) -> dict:
    memory = psutil.virtual_memory()
    return {"available_mib": memory.available / MIB, "total_mib": memory.total / MIB}


def system_status(project: Path) -> dict:
    policy = MemoryPolicy(**load_config(project, "memory"))
    server = Settings(**load_config(project, "inference"))
    budgets = {}
    for budget in GENERATION_BUDGETS:
        settings = server.for_budget(budget)
        budgets[budget] = {"context_tokens": settings.context_tokens, "max_tokens": settings.max_tokens}
    memory = psutil.virtual_memory()
    default, models = registry(project)
    listed = []
    for model in models.values():
        if model.status not in {"inference", "adapter-base"}:
            continue
        path = model.local_path(project)
        listed.append({"name": model.name, "quantization": model.quantization, "status": model.status,
                       "size_bytes": model.size_bytes, "present": bool(path and path.is_file()),
                       "file": model.filename, "default": model.name == default})
    return {"ram": {"total_mib": memory.total / MIB, "available_mib": memory.available / MIB,
                    "thresholds": {"preferred": policy.preferred_available_mib,
                                   "minimum": policy.minimum_available_mib,
                                   "emergency": policy.emergency_available_mib}},
            "lock": lock_status(project), "backend": {"release": server.backend_release, "threads": server.threads,
                                                      "present": (project / server.backend).is_file()},
            "host": {"cpu": _cpu_name(project), "logical_cores": psutil.cpu_count(), "platform": platform.platform()},
            "decoding": budgets["standard"] | {"budgets": budgets},
            "models": listed, "default_model": default, "render": load_config(project, "render")}


def _cpu_name(project: Path) -> str:
    report = _read(project / "runs" / "hardware.json")
    if isinstance(report, dict) and isinstance(report.get("cpu"), dict) and report["cpu"].get("name"):
        return str(report["cpu"]["name"]).strip()
    return platform.processor() or "CPU"


# --- history ------------------------------------------------------------------------------------------------------

def history(project: Path, query: str = "") -> list[dict]:
    rows = []
    for run in sorted((project / "runs").glob("generate-*"), key=_mtime, reverse=True):
        record = _read(run / "generation.json")
        session = _read(run / "session.json") or {}
        if record is None and not session:
            continue
        messages = session.get("messages") or []
        prompt = (record or {}).get("prompt") or next((m["content"] for m in messages if m.get("role") == "user"), "")
        if query and query.lower() not in prompt.lower():
            continue
        variant = (record or {}).get("variant") or session.get("variant") or (
            "improved" if any(m.get("role") == "system" for m in messages) else "baseline")
        if record is None:
            state = "fail"
        else:
            checks = record.get("checks") or {}
            ok = bool(checks.get("syntax_valid") and checks.get("scene_classes"))
            state = "pass" if ok and not record.get("token_limit_reached") else ("warn" if ok else "fail")
        if (record or {}).get("render_issues") and state == "pass":
            state = "warn"
        rows.append({"id": run.name, "prompt": prompt, "variant": variant, "state": state,
                     "model": (record or {}).get("model") or (session.get("model") or {}).get("name"),
                     "time": _mtime(run)})
    return rows


def generation(project: Path, run_id: str) -> dict:
    run = _run_path(project, run_id)
    if not run.name.startswith("generate-"):
        raise ManimGPTError("Not a generation run")
    record = _read(run / "generation.json") or {}
    session = _read(run / "session.json") or {}
    messages = session.get("messages") or []
    raw = (run / "scene.raw.txt").read_text(encoding="utf-8") if (run / "scene.raw.txt").is_file() else ""
    source = (run / "scene.py").read_text(encoding="utf-8") if (run / "scene.py").is_file() else None
    inference = record.get("inference") or {}
    timings = inference.get("backend_timings") or {}
    prompt = record.get("prompt") or next((m["content"] for m in messages if m.get("role") == "user"), "")
    decision = record.get("decision")
    recode = record.get("recode")
    last_render = _read(run / "last-render.json") or {}
    source_sha = sha256(source.encode("utf-8")).hexdigest() if source is not None else None
    if recode is not None:
        recode = recode | {"diff": (run / "changes.diff").read_text(encoding="utf-8")
                           if (run / "changes.diff").is_file() else ""}
    return {"id": run.name, "prompt": prompt,
            "variant": record.get("variant") or ("improved" if any(m.get("role") == "system" for m in messages)
                                                 else "baseline"),
            "model": record.get("model") or (session.get("model") or {}).get("name"), "raw": raw, "source": source,
            "source_sha256": source_sha,
            "last_render": last_render.get("run") if last_render.get("source_sha256") == source_sha else None,
            "checks": record.get("checks"), "token_limit_reached": record.get("token_limit_reached"),
            "decision": decision, "techniques": record.get("techniques", []), "recode": recode,
            "budget": record.get("budget") or "standard",
            "visual_rules": record.get("visual_rules", []), "scene_spec": record.get("scene_spec"),
            "render_issues": render_issues(source) if source else [],
            "verified_available": not decision and verify_request(prompt)["status"] == "verified",
            "error": session.get("error") if not record else None,
            "timing": {"prompt_ms": timings.get("prompt_ms"), "tokens_per_second": inference.get("tokens_per_second"),
                       "wall_seconds": record.get("wall_seconds"), "completion_tokens": inference.get("completion_tokens"),
                       "input_tokens": inference.get("input_tokens"),
                       "context_tokens": inference.get("context_tokens"),
                       "max_tokens": inference.get("effective_max_tokens") or
                       (session.get("settings") or {}).get("max_tokens")}}


# --- routing preview ------------------------------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _router(path: str, stamp: float):
    from manimgpt.routing.prompt_router import PromptRouter

    return PromptRouter.load(Path(path))


def route_preview(project: Path, prompt: str) -> dict:
    from manimgpt.routing.baselines import PATTERNS, RULES
    from manimgpt.routing.prompt_router import ARTIFACT_PATH

    artifact = project / ARTIFACT_PATH
    learned, known = [], 0
    if prompt.strip() and artifact.is_file():
        probabilities, known = _router(str(artifact), _mtime(artifact)).predict(prompt)
        ranked = sorted(probabilities, key=lambda expert: (-probabilities[expert], expert))
        learned = [{"expert": expert, "score": probabilities[expert]} for expert in ranked[:2]]
    rules = []
    for order, label in enumerate(RULES, start=1):
        match = PATTERNS[label].search(prompt)
        if match:
            rules.append({"expert": label, "keyword": match.group(0), "order": order})
    return {"learned": learned, "known_terms": known, "rules": rules[:2], "rules_matched": len(rules),
            "fallback": "manim-api" if not rules else None, "router_present": artifact.is_file()}


# --- runs -----------------------------------------------------------------------------------------------------------

def _run_path(project: Path, run_id: str) -> Path:
    root = (project / "runs").resolve()
    path = (root / run_id).resolve()
    if path.parent != root or not path.is_dir():
        raise ManimGPTError(f"Unknown run {run_id}")
    return path


def _prefix(name: str) -> str:
    return name.rsplit("-", 1)[0]


def _workers(report: dict | None) -> list[dict]:
    return [worker for worker in (report or {}).get("workers", []) if isinstance(worker, dict)]


def _peak(report: dict | None, run: Path) -> float | None:
    values = [(w.get("sampled_memory") or {}).get("peak_backend_working_set_bytes") for w in _workers(report)]
    worker = (report or {}).get("worker") or {}
    if worker:
        values.append((worker.get("memory") or {}).get("peak_backend_working_set_bytes"))
    for session in [run / "session.json", *run.glob("*/session.json"), *run.glob("server*/session.json")]:
        data = _read(session)
        if isinstance(data, dict):
            values.append((data.get("initialization") or {}).get("peak_backend_working_set_bytes"))
    values = [value for value in values if value]
    return max(values) / MIB if values else None


_SUMMARIES: dict[Path, tuple[tuple, dict]] = {}


def run_summary(project: Path, run: Path, active: set[str] = frozenset()) -> dict:
    stamp = (_mtime(run), *(_mtime(run / name) for name in (
        "report.json", "generation.json", "session.json", "validation.json", "benchmark.json")))
    cached = _SUMMARIES.get(run)
    if cached and cached[0] == stamp and run.name not in active and cached[1]["status"] not in {"INCOMPLETE", "RUNNING"}:
        return cached[1]
    summary = _run_summary(project, run, active)
    _SUMMARIES[run] = (stamp, summary)
    return summary


def _run_summary(project: Path, run: Path, active: set[str]) -> dict:
    prefix = _prefix(run.name)
    report, status, seconds, error = None, None, None, None
    if prefix in {"generate"}:
        record = _read(run / "generation.json")
        session = _read(run / "session.json")
        if record:
            status = "PASSED" if record.get("passed", bool((record.get("checks") or {}).get("scene_classes"))
                                                      and not record.get("token_limit_reached")) else "FAILED"
            seconds = record.get("wall_seconds")
        elif session:
            status = "FAILED"
    elif prefix == "inference":
        session = _read(run / "session.json")
        if session:
            status = "PASSED" if session.get("status") == "completed" else "FAILED"
    elif prefix == "bench":
        bench = _read(run / "benchmark.json")
        if bench:
            status = "FAILED" if any("error" in entry for entry in bench.get("runs", [])) else "PASSED"
    elif prefix == "dataset":
        report = _read(run / "validation.json")
        if report:
            status = "FAILED" if report.get("error") or report.get("passed") is False else "PASSED"
    else:
        report = _read(run / "report.json")
        if isinstance(report, dict):
            status = str(report.get("status", "passed")).upper()
            seconds = report.get("seconds")
            if prefix == "render" and isinstance(worker := report.get("worker"), dict):
                cases = worker.get("cases") or []
                failed = next((case for case in cases if case.get("status") != "passed"), None)
                error = worker.get("error") or (failed or {}).get("error")
                seconds = seconds if seconds is not None else worker.get("seconds")
                if failed is not None or error:
                    status = "FAILED"
                elif not cases and "status" not in report:
                    status = "INCOMPLETE"
    if run.name in active:
        status = "RUNNING"
    elif status is None:
        status = "INCOMPLETE"
    created = run.stat().st_ctime
    if seconds is None:
        latest = max((_mtime(path) for path in run.rglob("*") if path.is_file()), default=created)
        seconds = max(0.0, latest - created)
    return {"id": run.name, "kind": KINDS.get(prefix, prefix), "status": status, "exit": EXIT.get(status),
            "seconds": seconds, "peak_mib": _peak(report, run), "started": created,
            "synthetic": prefix == "reference", "experiment": (report or {}).get("experiment"),
            "error": error or (report or {}).get("error")}


def runs(project: Path, active: set[str] = frozenset()) -> list[dict]:
    root = project / "runs"
    if not root.is_dir():
        return []
    rows = [run_summary(project, run, active) for run in root.iterdir() if run.is_dir() and "-" in run.name]
    return sorted(rows, key=lambda row: row["started"], reverse=True)


def _events(path: Path) -> list[dict]:
    try:
        lines = path.read_bytes().splitlines(keepends=True)
    except OSError:
        return []
    return [json.loads(line) for line in lines if line.endswith(b"\n")]


def run_detail(project: Path, run_id: str, active: set[str] = frozenset()) -> dict:
    run = _run_path(project, run_id)
    summary = run_summary(project, run, active)
    report = _read(run / "report.json") if summary["kind"] not in {"generate", "inference", "benchmark", "dataset"} \
        else None
    workers = _workers(report)
    worker_dirs = sorted([path.parent for path in run.glob("*/stages.jsonl")], key=lambda p: _mtime(p / "stages.jsonl"))
    if not workers and worker_dirs:
        # A live run: read stage events as the workers write them.
        workers = [{"operation": path.name, "stages": _events(path / "stages.jsonl"), "live": True,
                    "stage_memory": {}} for path in worker_dirs]
    elif report and summary["status"] == "RUNNING":
        known = {Path(str(w.get("result", {}).get("checkpoint", ""))).parent for w in workers}
        workers = workers + [{"operation": path.name, "stages": _events(path / "stages.jsonl"), "live": True,
                              "stage_memory": {}} for path in worker_dirs[len(workers):] if path not in known]
    stages, trace, progress, offset = [], [], [], 0.0
    for worker in workers:
        open_stage, first_t = None, None
        for event in worker.get("stages", []) or []:
            if event.get("event") == "progress":
                progress.append({key: value for key, value in event.items() if key not in {"event"}})
                continue
            memory = event.get("memory") or {}
            if event.get("event") == "start":
                open_stage = {"worker": worker.get("operation"), "name": event.get("stage"), "start": offset,
                              "state": "running", "seconds": None, "available_mib": None}
                stages.append(open_stage)
            elif open_stage is not None and event.get("stage") == open_stage["name"]:
                open_stage["seconds"] = float(event.get("seconds") or 0.0)
                open_stage["state"] = "done" if event["event"] == "end" else "failed"
                if event.get("error"):
                    open_stage["error"] = event["error"]
                offset += open_stage["seconds"]
                open_stage = None
            if memory.get("available_physical_bytes"):
                trace.append({"t": offset, "available_mib": memory["available_physical_bytes"] / MIB,
                              "child_ws_mib": (memory.get("client_working_set_bytes") or 0) / MIB})
        peaks = worker.get("stage_memory") or {}
        for stage in stages:
            if stage["worker"] == worker.get("operation") and stage["name"] in peaks:
                stage["peak_mib"] = peaks[stage["name"]].get("peak_child_working_set_bytes", 0) / MIB
        if open_stage is not None and summary["status"] not in {"RUNNING"}:
            open_stage["state"] = "stopped"
    admission = None
    if report:
        attempts = report.get("attempts") or []
        source = report.get("admission") and report or (attempts[-1] if attempts else None)
        if source and source.get("admission"):
            entry, budget = source["admission"], source.get("budget") or report.get("budget") or {}
            admission = {"precision": source.get("precision") or report.get("precision"),
                         "available_mib": entry.get("available_physical_bytes", 0) / MIB,
                         "required_mib": entry.get("required_available_bytes", 0) / MIB,
                         "admitted": entry.get("admitted"), "first_blocked_stage": entry.get("first_blocked_stage"),
                         "mode": budget.get("mode") or report.get("mode"),
                         "stages": {name: value.get("required_available_bytes", 0) / MIB
                                    for name, value in (budget.get("stages") or {}).items()}}
    log = []
    for worker in workers:
        for event in worker.get("stages", []) or []:
            if event.get("event") == "end":
                log.append(f"{worker.get('operation', ''):<14} stage_end   {event.get('stage')} "
                           f"{event.get('seconds', 0):.2f}s")
            elif event.get("event") == "failed":
                log.append(f"{worker.get('operation', ''):<14} FAILED      {event.get('stage')} · {event.get('error')}")
        if worker.get("exit_code") is not None:
            log.append(f"{worker.get('operation', ''):<14} exit {worker.get('exit_code')}")
        for line in worker.get("stderr_tail") or []:
            log.append(line)
    if summary.get("error"):
        log.append(f"ERROR {summary['error']}")
    if summary["kind"] == "render":
        stderr = ((report or {}).get("worker") or {}).get("stderr")
        if stderr and (path := Path(stderr).resolve()).is_relative_to(run):
            try:
                with path.open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, os.SEEK_END) - 16_384))
                    log.extend(stream.read().decode("utf-8", "replace").splitlines()[-30:])
            except OSError:
                pass
    artifacts = []
    for path in sorted(run.rglob("*")):
        if path.is_file() and len(artifacts) < 60:
            artifacts.append({"path": path.relative_to(run).as_posix(), "bytes": path.stat().st_size})
    return {"summary": summary, "stages": stages, "trace": trace, "progress": progress, "admission": admission,
            "log": log[-80:], "artifacts": artifacts, "command": reproduce_command(run, report),
            "scope": (report or {}).get("scope"), "error": summary.get("error")}


def artifact_hash(project: Path, run_id: str, relative: str) -> str:
    run = _run_path(project, run_id)
    path = (run / relative).resolve()
    if not path.is_relative_to(run) or not path.is_file():
        raise ManimGPTError("Unknown artifact")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


_DOMAIN_FLAGS = {"domain_expert": "--expert", "domain_epochs": "--epochs", "domain_learning_rate": "--lr",
                 "rank": "--rank", "alpha": "--alpha", "target_layers": "--layer"}


def _reproduce_profile(run: Path, overrides: dict, flags) -> str | None:
    """Match the saved overrides a command cannot express directly to a named profile."""
    unavailable = {key: value for key, value in overrides.items() if key not in flags}
    if not unavailable:
        return None
    try:
        profiles = load_config(run.parent.parent, "training-profiles")
    except ManimGPTError:
        return None
    for name, values in profiles.items():
        if isinstance(values, dict) and values.keys() <= overrides.keys() and unavailable == {
            key: value for key, value in values.items() if key not in flags
        }:
            return name
    return None


def reproduce_command(run: Path, report: dict | None) -> str:
    base = "uv run --offline --no-sync manimgpt"
    prefix = _prefix(run.name)
    report = report or {}
    overrides = report.get("configuration_overrides") or {}
    if prefix in {"adapter-gate", "adapter-smoke"}:
        flags = ["--dry-run"]
        if report.get("mode") == "layer-streamed":
            flags.append("--streamed")
        if report.get("mode") == "offloaded-prefix":
            flags.append("--offload-frozen")
        if prefix == "adapter-smoke":
            flags.append("--pipeline-check")
        attempts = report.get("attempts") or []
        if attempts and len(attempts) == 1 and attempts[0].get("precision") == "bfloat16":
            flags += ["--precision", "bfloat16"]
        return f"{base} train adapter {' '.join(flags)}"
    if prefix in {"domain", "domain-smoke"}:
        flags = ["--pipeline-check"] if prefix == "domain-smoke" else []
        supported = _DOMAIN_FLAGS
        if "target_layers" in overrides and len(overrides["target_layers"]) != 1:
            supported = {key: flag for key, flag in _DOMAIN_FLAGS.items() if key != "target_layers"}
        if profile := _reproduce_profile(run, overrides, supported):
            flags += ["--profile", profile]
        if report.get("expert") and "domain_expert" not in overrides:
            flags += ["--expert", str(report["expert"])]
        for key, flag in supported.items():
            if key in overrides:
                value = overrides[key][0] if key == "target_layers" else overrides[key]
                flags += [flag, str(value)]
        if report.get("precision") == "bfloat16":
            flags += ["--precision", "bfloat16"]
        return f"{base} train domain {' '.join(flags)}".rstrip()
    if prefix == "compare":
        runs_ = " ".join(f"runs/{Path(a['run']).name}" for a in report.get("adapters") or [])
        control = report.get("control")
        command = f"{base} train compare --adapters {runs_}".rstrip()
        if control:
            command += f" --control runs/{Path(control['run']).name}"
        if profile := _reproduce_profile(run, overrides, ()):
            command += f" --profile {profile}"
        if report.get("precision") in {"float32", "bfloat16"}:
            command += f" --precision {report['precision']}"
        return command
    if prefix == "reference":
        steps = overrides.get("reference_router_steps")
        return f"{base} train reference" + (f" --router-steps {steps}" if steps else "")
    if prefix == "gguf":
        runs_ = " ".join(f"runs/{Path(a['run']).name}" for a in report.get("adapters") or [])
        extra = " ".join(f"--{key.replace('server_', '').replace('_', '-')} {value}"
                         for key, value in (report.get("configuration_overrides") or {}).items())
        return f"{base} adapters gguf --adapters {runs_} {extra}".rstrip()
    if prefix == "adapter-gen":
        return f"{base} adapters generate --adapters <calculus-run> <geometry-run> --control <control-run>"
    if prefix == "generate":
        record = _read(run / "generation.json") or {}
        prompt = (record.get("prompt") or "").replace("'", "''")
        return f"{base} generate '{prompt}' --variant {record.get('variant', 'improved')}"
    if prefix == "router":
        return f"{base} train router"
    if prefix == "bench":
        return f"{base} benchmark run"
    if prefix == "dataset":
        return f"{base} dataset build"
    return base


# --- adapters --------------------------------------------------------------------------------------------------------

def _snapshot_hashes(project: Path) -> dict | None:
    from manimgpt.training.assets import snapshot_path

    settings = load_config(project, "training")
    model = registry(project)[1][settings["backbone"]]
    provenance = _read(snapshot_path(project, model) / "provenance.json") or {}
    files = provenance.get("files") or {}
    return {name: entry.get("sha256") for name, entry in files.items()} or None


def adapters(project: Path) -> list[dict]:
    settings = load_config(project, "training")
    model = registry(project)[1][settings["backbone"]]
    current = _snapshot_hashes(project)
    cards = []
    for run in sorted((project / "runs").glob("domain-*"), key=_mtime, reverse=True):
        if run.name.startswith("domain-smoke"):
            continue
        report = _read(run / "report.json")
        if not isinstance(report, dict) or report.get("status") != "passed":
            continue
        fit = next((w["result"] for w in _workers(report) if w.get("operation") == "domain_fit"), None)
        if not fit:
            continue
        checkpoint = Path(fit["checkpoint"]).parent
        config = _read(checkpoint / "adapter_config.json") or {}
        weights = checkpoint / "adapter_model.safetensors"
        file_ok = weights.is_file() and weights.stat().st_size == fit.get("adapter_bytes")
        expert = report.get("expert")
        measurements = fit.get("measurements") or {}
        group = "all_test" if expert == "mixed-control" else "domain_test"
        delta = None
        if group in measurements:
            delta = measurements[group]["adapter"]["loss"] - measurements[group]["backbone"]["loss"]
        checks = {"revision": config.get("revision") == model.revision,
                  "base": config.get("base_model_name_or_path") == model.repo,
                  "snapshot": (report.get("provenance") or {}).get("snapshot_hashes") == current if current else None,
                  "file": file_ok}
        cards.append({"id": expert, "run": run.name, "role": "style control" if expert == "mixed-control"
                      else "domain expert", "sha256": fit.get("checkpoint_sha256"), "bytes": fit.get("adapter_bytes"),
                      "trainable": fit.get("trainable_parameters"), "backbone": f"{config.get('base_model_name_or_path')}"
                      f" @ {str(config.get('revision', ''))[:8]}", "match": all(v is not False for v in checks.values()),
                      "checks": checks, "constructions": (report.get("data") or {}).get("train_constructions") or [],
                      "delta": delta, "delta_group": group, "rank": config.get("r"), "alpha": config.get("lora_alpha"),
                      "targets": config.get("target_modules"), "started": run.stat().st_ctime})
    return cards


def provenance_checks(project: Path, run_ids: list[str]) -> dict:
    """The same refusal rules as `train compare`, reported one check at a time for the UI."""
    from manimgpt.training.assets import snapshot_path, verify_snapshot
    from manimgpt.training.settings import CONTROL_EXPERT, TrainingSettings
    from manimgpt.training.supervise import adapter_provenance

    settings = TrainingSettings(**load_config(project, "training"))
    model = registry(project)[1][settings.backbone]
    paths = [_run_path(project, run_id) for run_id in run_ids]
    domain = [p for p in paths if (_read(p / "report.json") or {}).get("expert") != CONTROL_EXPERT]
    control = [p for p in paths if p not in domain]
    rows = []
    try:
        files = verify_snapshot(snapshot_path(project, model))
        rows.append({"label": f"Backbone snapshot verified ({model.revision[:8]})", "ok": True})
    except ManimGPTError as exc:
        return {"ok": False, "rows": [{"label": "Backbone snapshot verified", "ok": False}], "reason": str(exc)}
    try:
        adapter_provenance(domain, model, files, settings)
        rows.append({"label": "Domain adapters: same backbone, data, and adapter configuration", "ok": True})
        rows.append({"label": "Domain adapters: distinct experts, disjoint training constructions", "ok": True})
        if control:
            adapter_provenance(control, model, files, settings)
            rows.append({"label": "Style control: same backbone, data, and adapter configuration", "ok": True})
        if len(domain) < 1:
            raise ManimGPTError("Select at least one domain adapter")
        rows.append({"label": "Adapter files match their recorded SHA-256", "ok": True})
        return {"ok": True, "rows": rows, "domain": [p.name for p in domain],
                "control": control[0].name if control else None}
    except ManimGPTError as exc:
        rows.append({"label": "Provenance and compatibility checks", "ok": False})
        return {"ok": False, "rows": rows, "reason": str(exc)}


# --- evaluation -------------------------------------------------------------------------------------------------------

def evaluation(project: Path, source: str = "real") -> dict:
    if source == "synthetic":
        return _synthetic_evaluation(project)
    candidates = []
    for run in (project / "runs").glob("compare-*"):
        report = _read(run / "report.json")
        if isinstance(report, dict) and report.get("status") == "passed":
            candidates.append((bool(report.get("control")), _mtime(run), run, report))
    if not candidates:
        return {"available": False}
    _, _, run, report = max(candidates, key=lambda item: (item[0], item[1]))
    result = next((w["result"] for w in _workers(report) if w.get("operation") == "compare_adapters"), {})
    conditions = result.get("conditions") or {}
    reference = "only-mixed-control" if "only-mixed-control" in conditions else "backbone"
    groups = ["all", "validation", "test", "in_domain", "off_domain"]
    sizes = result.get("groups") or {}
    rows = []
    for name, values in conditions.items():
        rows.append({"name": name, "reference": name == reference,
                     "cells": [{"loss": values[g]["loss"], "accuracy": values[g]["greedy_accuracy"],
                                "delta_loss": values[g]["loss"] - conditions[reference][g]["loss"],
                                "delta_accuracy": values[g]["greedy_accuracy"] - conditions[reference][g]["greedy_accuracy"]}
                               for g in groups]})
    forest = []
    for key, value in (result.get("paired_construction_bootstrap") or {}).items():
        suffix = f" - {reference} (all)"
        if key.endswith(suffix):
            forest.append({"name": key[:-len(suffix)], "mean": value["mean_difference"],
                           "low": value["interval_95"][0], "high": value["interval_95"][1],
                           "constructions": value["constructions"]})
    labels = _row_labels(project)
    decisions = result.get("routing_decisions") or {}
    available = result.get("available_adapters") or []
    routes = []
    for row_id, gold in labels.items():
        learned = (decisions.get("prompt-learned-top2") or {}).get(row_id) or {}
        rules = (decisions.get("prompt-rules-top1-abstain") or {}).get(row_id) or {}
        top = max(learned, key=learned.get) if learned else None
        routes.append({"id": row_id, "gold": gold if gold in available else "off-domain",
                       "learned": top, "p": learned.get(top) if top else None,
                       "rules": next(iter(rules), None)})
    routing = {name: (conditions.get(name) or {}).get("routing") for name in
               ("prompt-learned-top1", "prompt-rules-top1", "prompt-learned-top1-abstain", "prompt-rules-top1-abstain")}
    return {"available": True, "run": run.name, "reference": reference,
            "groups": [{"id": g, "n": sizes.get(g)} for g in groups], "rows": rows,
            "forest": sorted(forest, key=lambda item: item["mean"], reverse=True), "routes": routes,
            "routing": routing, "adapters": available, "scope": "teacher-forced held-out loss · not generation quality"}


def _row_labels(project: Path) -> dict[str, str]:
    from manimgpt.routing import data as routing_data

    labels = yaml.safe_load(Path(routing_data.__file__).with_name("labels.yaml").read_text(encoding="utf-8"))
    mapping = labels["construction_labels"]
    rows = {}
    for split in ("validation", "test"):
        path = project / "datasets" / "manim-v1" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                rows[record["id"]] = mapping[record["construction"]]
    return rows


def _synthetic_evaluation(project: Path) -> dict:
    candidates = [run for run in (project / "runs").glob("reference-*")
                  if (_read(run / "report.json") or {}).get("status") == "passed"
                  and not ((_read(run / "report.json") or {}).get("configuration_overrides"))]
    if not candidates:
        return {"available": False}
    run = max(candidates, key=_mtime)
    report = _read(run / "report.json")
    result = _workers(report)[0]["result"]
    held = result["held_out"]
    reference = "shared-adapter"
    columns = [("validation", None), ("test", None), ("test", "accuracy_mixed_sequences"),
               ("test", "accuracy_pure_sequences")]
    rows = []
    for name in held["test"]:
        cells = []
        for split, key in columns:
            value = held[split][name]
            base = held[split][reference]
            accuracy = value[key] if key else value["accuracy"]
            cells.append({"loss": value["loss"] if not key else None, "accuracy": accuracy,
                          "delta_loss": (value["loss"] - base["loss"]) if not key else None,
                          "delta_accuracy": accuracy - (base[key] if key else base["accuracy"])})
        rows.append({"name": name, "reference": name == reference, "cells": cells})
    return {"available": True, "synthetic": True, "run": run.name, "reference": reference,
            "groups": [{"id": "validation", "n": result["supervised_tokens"]["validation"]},
                       {"id": "test", "n": result["supervised_tokens"]["test"]},
                       {"id": "test mixed", "n": None}, {"id": "test pure", "n": None}],
            "rows": rows, "forest": [], "routes": [], "routing": {},
            "scope": "synthetic PyTorch reference · token accuracy"}


# --- data ---------------------------------------------------------------------------------------------------------------

def data_overview(project: Path) -> dict:
    from manimgpt.evaluation.suite import DEFAULT_SUITE, read_suite

    folder = project / "datasets" / "manim-v1"
    manifest = _read(folder / "manifest.json") or {}
    labels = _row_labels_all(project)
    splits = []
    for name, entry in (manifest.get("files") or {}).items():
        experts = Counter()
        for line in (folder / entry["filename"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                experts[labels[json.loads(line)["construction"]]] += 1
        splits.append({"name": name, "rows": entry["count"], "constructions": entry["constructions"],
                       "sha256": entry["sha256"], "experts": dict(sorted(experts.items()))})
    suite, digest = read_suite(project / "benchmarks" / DEFAULT_SUITE)
    families = Counter(case["family"] for case in suite["cases"])
    benches = sorted((project / "runs").glob("bench-*"), key=_mtime, reverse=True)
    last = None
    for bench in benches:
        record = _read(bench / "benchmark.json")
        if record:
            cases = [case for entry in record.get("runs", []) for variant in entry.get("variants", [])
                     for case in variant.get("cases", [])]
            errors = [entry.get("error") for entry in record.get("runs", []) if entry.get("error")]
            valid = sum(bool((case.get("checks") or {}).get("syntax_valid", case.get("syntax_valid"))) for case in cases)
            last = {"run": bench.name, "syntax_valid": valid,
                    "generations": len(cases), "errors": errors}
            break
    return {"dataset": manifest.get("dataset_version"), "recipe_sha256": manifest.get("recipe_sha256"),
            "splits": splits, "benchmark": {"name": suite["name"], "tasks": len(suite["cases"]), "sha256": digest,
                                            "families": dict(families), "last_run": last,
                                            "provenance": suite.get("provenance"),
                                            "manim_version": suite.get("manim_version")}}


def _row_labels_all(project: Path) -> dict[str, str]:
    from manimgpt.routing import data as routing_data

    labels = yaml.safe_load(Path(routing_data.__file__).with_name("labels.yaml").read_text(encoding="utf-8"))
    return labels["construction_labels"]


# --- fixtures -------------------------------------------------------------------------------------------------------------

def fixtures() -> list[dict]:
    from manimgpt.dataset.schema import load_corpus

    corpus = load_corpus()
    seen, rows = set(), []
    for example in corpus.examples:
        if example.construction in seen:
            continue
        seen.add(example.construction)
        rows.append({"id": example.id, "construction": example.construction, "family": example.family,
                     "split": example.split, "topic": example.topic})
    return rows


# --- preflight -------------------------------------------------------------------------------------------------------------

def preflight(project: Path, kind: str, options: dict) -> dict:
    """Stage budgets against current free RAM, using the same functions the supervisor admits with."""
    from manimgpt.training.assets import safetensors_header, snapshot_path, tensor_inventory
    from manimgpt.training.settings import TrainingSettings
    from manimgpt.training.supervise import assess, domain_rows, stage_budget, streamed_budget

    overrides = training_overrides(kind, options)
    settings = TrainingSettings(**(load_config(project, "training") | overrides))
    policy = MemoryPolicy(**load_config(project, "memory"))
    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise ManimGPTError("The training snapshot is missing; run scripts/fetch.py --training")
    inventory, header = tensor_inventory(weights), safetensors_header(weights)
    config = json.loads((folder / "config.json").read_bytes())
    precision = "bfloat16" if options.get("precision") == "BF16" else "float32"
    if kind == "domain":
        rows, _ = domain_rows(project, settings.domain_expert, settings.seed)
        cached = sum(len(values) for values in rows.values())
        budget = streamed_budget(inventory, header, config, precision, settings, policy,
                                 settings.domain_max_sequence_length, cached)
    elif options.get("pipeline"):
        headroom = settings.runtime_headroom_mib * MIB
        reserve = policy.minimum_available_mib * MIB
        budget = {"stages": {"pipeline_check (tiny random Qwen2)": {"required_available_bytes": headroom + reserve}},
                  "peak_required_available_bytes": headroom + reserve, "mode": "pipeline-check"}
    elif options.get("streamed", True):
        budget = streamed_budget(inventory, header, config, precision, settings, policy)
    else:
        budget = stage_budget(inventory, header, config, precision, settings, policy)
    admission = assess(budget)
    return {"precision": precision, "mode": budget.get("mode", "full-model"), "admitted": admission["admitted"],
            "available_mib": admission["available_physical_bytes"] / MIB,
            "required_mib": admission["required_available_bytes"] / MIB,
            "first_blocked_stage": admission["first_blocked_stage"],
            "stages": [{"name": name, "required_mib": value["required_available_bytes"] / MIB}
                       for name, value in budget["stages"].items()], "overrides": overrides}


def training_defaults(project: Path) -> dict:
    from manimgpt.experts.registry import EXPERTS
    from manimgpt.training.settings import CONTROL_EXPERT

    settings = load_config(project, "training")
    return {"expert": settings["domain_expert"], "epochs": settings["domain_epochs"],
            "lr": settings["domain_learning_rate"], "rank": settings["rank"], "alpha": settings["alpha"],
            "layer": settings["target_layers"][0], "modules": settings["target_modules"],
            "experts": sorted(EXPERTS), "control": CONTROL_EXPERT,
            "sequence_cap": settings["domain_max_sequence_length"]}


def training_overrides(kind: str, options: dict) -> dict:
    if kind != "domain":
        return {}
    overrides = {"domain_expert": str(options.get("expert") or "calculus")}
    numbers = {"epochs": ("domain_epochs", int), "lr": ("domain_learning_rate", float), "rank": ("rank", int),
               "alpha": ("alpha", int)}
    for name, (key, cast) in numbers.items():
        if options.get(name) not in (None, ""):
            try:
                overrides[key] = cast(options[name])
            except (TypeError, ValueError) as exc:
                raise ManimGPTError(f"{name} must be a number") from exc
    if options.get("layer") not in (None, ""):
        try:
            overrides["target_layers"] = [int(options["layer"])]
        except (TypeError, ValueError) as exc:
            raise ManimGPTError("layer must be an integer") from exc
    return overrides


def pid_alive(pid: int) -> bool:
    return psutil.pid_exists(pid) and pid != os.getpid()
