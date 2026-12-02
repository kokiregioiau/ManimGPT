"""Paired hosted storyboard trials with a separate, hash-bound render stage."""

import json
import os
import shutil
import subprocess
from collections import Counter, deque
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.evaluation.suite import read_suite
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim.generator import CODE_SAMPLING_ARGS
from manimgpt.models.loader import Settings, load_backend
from manimgpt.models.registry import registry
from manimgpt.studio import generate_scene


BENCHMARK_SUITE = "hosted-storyboard-v1.json"
FAMILIES = ("geometry", "algebra", "calculus", "code-repair")
CONDITIONS = {"python": "improved", "grounded": "grounded", "storyboard": "composed"}
COMPARISON_CONDITIONS = (*CONDITIONS, "storyboard-repair")
REQUEST_TIMEOUT = 90
DRAFT_FILES = ("generation.json", "scene.py", "scene.raw.txt", "storyboard.json")


def trial_prompt(case: dict) -> str:
    if "source" not in case:
        return case["prompt"]
    return case["prompt"] + "\n\nRepair this Manim draft:\n```python\n" + case["source"] + "\n```"


def _case_id(row: dict) -> str:
    return f"{row['id']}/{row['condition']}"


def _provenance(project, digest, family, model, settings, budget):
    from manimgpt.manim.visual_audit import AUDIT_VERSION

    return {"schema": 1, "suite_sha256": digest, "family": family,
            "git_sha": os.environ.get("GITHUB_SHA") or subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "model": asdict(model), "settings": asdict(settings), "budget": budget,
            "audit_version": AUDIT_VERSION, "conditions": list(COMPARISON_CONDITIONS),
            "sampling_arguments": list(CODE_SAMPLING_ARGS)}


def _draft_row(project, case, condition, backend, budget, output):
    started = perf_counter()
    request_count = len(backend.report["requests"])
    key = {"id": case["id"], "family": case["family"], "condition": condition}
    try:
        result = generate_scene(project, trial_prompt(case), backend.model.name, CONDITIONS[condition],
                                compile_verified=False, budget=budget, inference_settings=backend.settings,
                                shared_backend=backend)
    except (ManimGPTError, OSError, ValueError) as exc:
        error = str(exc)
        status = "model_timeout" if "operation timeout" in error.lower() else "generation_error"
        row = key | {"status": status, "error": error}
    else:
        source_dir = Path(result["run"])
        draft = output / "drafts" / case["id"] / condition
        draft.mkdir(parents=True)
        files = {}
        for name in DRAFT_FILES:
            path = source_dir / name
            if path.is_file():
                shutil.copyfile(path, draft / name)
                files[name] = sha256((draft / name).read_bytes()).hexdigest()
        inferred = result.get("inference") or {}
        decision = result.get("decision") or {}
        if result["passed"]:
            status = "draft"
        elif result.get("token_limit_reached"):
            status = "truncated"
        elif condition == "storyboard":
            status = decision.get("status") or "generation_error"
        else:
            status = "invalid_source"
        row = key | {"status": status, "files": files,
                     "source_sha256": result.get("source_sha256") or files.get("scene.py"),
                     "scene_classes": result.get("checks", {}).get("scene_classes", []),
                     "inference": inferred, "detail": (decision.get("reason") or
                         result.get("checks", {}).get("error") or "; ".join(result.get("render_issues", [])))}
    requests = backend.report["requests"][request_count:]
    return row | {"elapsed_seconds": perf_counter() - started, "requests": requests,
                  "input_tokens": sum(item.get("input_tokens", 0) for item in requests),
                  "output_tokens": (sum(item["completion_tokens"] for item in requests)
                                    if all("completion_tokens" in item for item in requests) else None),
                  "peak_inference_bytes": max((item.get("memory", {}).get("peak_backend_working_set_bytes", 0)
                                               for item in requests), default=0)}


def generate_trials(project: Path, family: str, name: str, budget: str = "standard") -> tuple[Path, dict]:
    if family not in FAMILIES or name != "coder-3b":
        raise ManimGPTError("Select a benchmark family and the pinned 3B Q4 model.")
    project = project.resolve()
    suite, digest = read_suite(project / "benchmarks" / BENCHMARK_SUITE)
    cases = [case for case in suite["cases"] if case["family"] == family]
    base = Settings(**load_config(project, "inference")).for_budget(budget)
    settings = replace(base, request_timeout_seconds=REQUEST_TIMEOUT if budget == "standard" else base.request_timeout_seconds)
    if suite["manim_version"] != settings.manim_version:
        raise ManimGPTError("Hosted benchmark and runtime Manim versions differ.")
    policy = MemoryPolicy(**load_config(project, "memory"))
    model = registry(project)[1][name]
    output = run_directory(project, "paired-drafts")
    manifest = _provenance(project, digest, family, model, settings, budget)
    report = {"manifest": manifest, "rows": [], "sessions": [], "planned_shots": len(cases)}
    pending = deque((case, condition) for case in cases for condition in CONDITIONS)
    started = perf_counter()
    while pending:
        session = output / f"backend-{len(report['sessions']) + 1}"
        session.mkdir()
        report["sessions"].append(session.name)
        entered = False
        try:
            with load_backend(project, model, settings, policy, session, extra_args=CODE_SAMPLING_ARGS) as backend:
                entered = True
                while pending:
                    case, condition = pending.popleft()
                    row = _draft_row(project, case, condition, backend, budget, output)
                    report["rows"].append(row)
                    write_json(output / "draft-report.json", report)
                    print(f"{_case_id(row)}: {row['status']}", flush=True)
                    if backend.process.poll() is not None or backend.watch.reason:
                        break
        except (ManimGPTError, OSError, subprocess.SubprocessError) as exc:
            if entered:
                report.setdefault("backend_shutdown_errors", []).append(str(exc))
            else:
                report["infrastructure_error"] = str(exc)
                break
    for case, condition in pending:
        report["rows"].append({"id": case["id"], "family": family, "condition": condition,
                               "status": "infrastructure_error"})
    report["generation_seconds"] = perf_counter() - started
    report["counts"] = dict(Counter(row["status"] for row in report["rows"]))
    write_json(output / "draft-report.json", report)
    return output, report
