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
from manimgpt.manim import composed, vector_storyboard
from manimgpt.manim.frame_evidence import decode_metadata
from manimgpt.manim.generator import CODE_SAMPLING_ARGS
from manimgpt.manim.storyboard_repair import repair_vector_preview
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.models.loader import Settings, load_backend
from manimgpt.models.registry import registry
from manimgpt.studio import generate_scene, render_approved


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


def _checked_batch(project, incoming, family, source_run):
    suite, digest = read_suite(project / "benchmarks" / BENCHMARK_SUITE)
    cases = {case["id"]: case for case in suite["cases"] if case["family"] == family}
    reports = list(incoming.rglob("draft-report.json"))
    if len(reports) != 1 or not cases:
        raise ManimGPTError("Download exactly one benchmark shard into this directory.")
    report = json.loads(reports[0].read_bytes())
    manifest = report["manifest"]
    if (manifest["schema"] != 1 or manifest["suite_sha256"] != digest or manifest["family"] != family
            or manifest.get("github_run_id") != source_run or manifest["model"]["name"] != "coder-3b"):
        raise ManimGPTError("The draft shard does not match the suite, requested run, family, or model.")
    rows = report["rows"]
    expected = {f"{case}/{condition}" for case in cases for condition in CONDITIONS}
    if len(rows) != len(expected) or {_case_id(row) for row in rows} != expected:
        raise ManimGPTError("The draft shard is missing cases or contains duplicate case records.")
    return reports[0].parent, cases, report


def _read_draft(folder, row):
    root = folder / "drafts" / row["id"] / row["condition"]
    files = row["files"]
    if not {"generation.json", "scene.py"}.issubset(files) or not set(files).issubset(DRAFT_FILES):
        raise ManimGPTError("The render candidate has missing or unexpected files.")
    for name, digest in files.items():
        path = root / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ManimGPTError(f"Draft artifact checksum mismatch for {name}.")
    source = (root / "scene.py").read_text(encoding="utf-8")
    source_hash = sha256(source.encode()).hexdigest()
    if source_hash != row["source_sha256"]:
        raise ManimGPTError("Draft source does not match its recorded approval hash.")
    return root, source, source_hash, json.loads((root / "generation.json").read_bytes())


def _checked_source(case, source, generation):
    """Require a plan compatible with the original request and byte-for-byte emission."""
    original, _ = composed.plan_request(case["prompt"])
    if original["status"] != "verified" or "source" in case:
        raise ManimGPTError("This request is outside the checked storyboard coverage.")
    proposed = generation["manim_ir"]
    canonical, facts = composed.validate(proposed)
    permitted = original["ir"]
    if canonical.get("family") == vector_storyboard.FAMILY and not original.get("approach_locked"):
        if permitted.get("family") != vector_storyboard.FAMILY:
            raise ManimGPTError("The submitted storyboard does not match the requested family.")
        u, v = (vector_storyboard.point(permitted["operands"][name]) for name in ("u", "v"))
        permitted = vector_storyboard.build(u, v, canonical["approach"], version=canonical["version"])
    if canonical != permitted or source != composed.emit_source(canonical):
        raise ManimGPTError("This source was not emitted by the checked compiler for the original request.")
    return facts


def _oracle_result(case, facts):
    oracle = case["oracle"]
    if case["family"] == "geometry":
        return "sum" in oracle and facts.get("sum") == oracle["sum"]
    values = {}
    for name in ("secant_limit", "riemann_sum"):
        values.update(facts.get(name, {}))
    expected = {key: oracle[key] for key in ("point", "slope", "sum", "integral") if key in oracle}
    return bool(expected) and all(values.get(key) == value for key, value in expected.items())


def _describe_video(project, result, seconds, math_ok):
    run = Path(result["run"])
    audit = result["visual_review"]
    report = json.loads((run / "report.json").read_bytes())
    worker = report["worker"]
    video = result["render"].get("video")
    played, error, decoded = result["passed"], result.get("error"), None
    if played:
        started = perf_counter()
        try:
            decoded = decode_metadata(Path(video))
            if (decoded["width"], decoded["height"], decoded["fps"]) != (640, 360, 12):
                raise ValueError("The MP4 does not match the 640×360, 12 fps trial profile.")
        except (OSError, TypeError, ValueError) as exc:
            played, error = False, str(exc)
        seconds += perf_counter() - started
    serious = [issue["kind"] for issue in audit["issues"] if issue["severity"] == "high"]
    return {"status": "rendered" if played else "render_failed",
            "error": error, "render_seconds": seconds, "decoded_video": decoded,
            "worker_seconds": worker.get("seconds"), "latex": worker.get("latex"),
            "peak_render_bytes": worker.get("memory", {}).get("peak_backend_working_set_bytes"),
            "run": run.relative_to(project).as_posix(),
            "video": Path(video).relative_to(project).as_posix() if video else None,
            "video_sha256": report.get("video_sha256"), "audit": audit["status"], "coverage": audit["coverage"],
            "serious_defects": serious, "math_correct": (math_ok and not any(name in {"math_label", "math_endpoint"}
                                                                              for name in serious)
                                                       if math_ok is not None and played else None)}


def _render_row(project, folder, case, row, approvals):
    condition = row["condition"]
    root, source, digest, generation = _read_draft(folder, row)
    checks = inspect_source(source)
    if condition == "storyboard":
        facts = _checked_source(case, source, generation)
        math_ok = _oracle_result(case, facts)
        scene_class, = checks["scene_classes"]
        # Do not run artifact-supplied render directives. Recreate trusted metadata
        # for the validated compiler output and leave unrelated Python unapproved.
        stage = run_directory(project, "generate")
        shutil.copyfile(root / "scene.py", stage / "scene.py")
        write_json(stage / "generation.json", {"variant": "composed", "prompt": case["prompt"],
                   "source_sha256": digest, "manim_ir": generation["manim_ir"],
                   "decision": {"ir": generation["manim_ir"], "facts": facts, "status": "verified"}})
    else:
        approval = approvals.get(_case_id(row))
        if approval is None:
            return {"status": "needs_source_review"}, None, None
        if approval["sha256"] != digest or approval["scene"] not in checks["scene_classes"]:
            raise ManimGPTError("The independently supplied approval does not match this scene and hash.")
        math_ok, scene_class = None, approval["scene"]
        stage = run_directory(project, "generate")
        shutil.copyfile(root / "scene.py", stage / "scene.py")
        write_json(stage / "generation.json", {"variant": "improved", "prompt": case["prompt"],
                   "source_sha256": digest, "token_limit_reached": generation.get("token_limit_reached", False)})
    started = perf_counter()
    result = render_approved(project, stage, digest, scene_class, quality="layout", reuse_checked=False)
    metrics = _describe_video(project, result, perf_counter() - started, math_ok)
    return metrics, result, stage


def _repair_row(project, metrics, result, stage):
    if result is None or metrics["status"] != "rendered":
        return metrics | {"repair": "not_attempted"}
    started = perf_counter()
    evidence = repair_vector_preview(project, stage, result)
    if evidence is None:
        return metrics | {"repair": "no_supported_finding"}
    run = Path(evidence["after"]["run"])
    report = json.loads((run / "report.json").read_bytes())
    case = report["worker"]["cases"][0]
    revised = {**result, "passed": case["status"] == "passed" and not report["worker"]["error"],
               "run": str(run), "render": case, "visual_review": report["visual_review"],
               "error": report["worker"]["error"] or case.get("error")}
    repaired = _describe_video(project, revised, perf_counter() - started, metrics["math_correct"])
    verified = evidence["status"] == "verified" and repaired["status"] == "rendered"
    chosen = repaired if verified else metrics
    return chosen | {"repair": "verified" if verified else "unresolved", "repair_run": repaired["run"],
                     "render_seconds": metrics["render_seconds"] + repaired["render_seconds"],
                     "peak_render_bytes": max(metrics["peak_render_bytes"] or 0, repaired["peak_render_bytes"] or 0)}


def render_trials(project: Path, incoming: Path, family: str, source_run: str, approvals: dict) -> dict:
    project = project.resolve()
    folder, cases, generation = _checked_batch(project, incoming, family, source_run)
    if not isinstance(approvals, dict) or not set(approvals).issubset(
            {_case_id(row) for row in generation["rows"] if row["condition"] != "storyboard" and row["status"] == "draft"}):
        raise ManimGPTError("The approval list must name only pending model-written scenes in this shard.")
    if any(not isinstance(entry, dict) or set(entry) != {"sha256", "scene"} for entry in approvals.values()):
        raise ManimGPTError("Each source approval needs a sha256 and scene class.")
    output = run_directory(project, "paired-results")
    report = {"manifest": generation["manifest"], "render_run_id": os.environ.get("GITHUB_RUN_ID"),
              "planned": {condition: len(cases) for condition in COMPARISON_CONDITIONS},
              "rows": [], "review_basis": "layout preview and compiler evidence; human scores reported separately"}
    started = perf_counter()
    for row in generation["rows"]:
        metrics, result, stage = {"status": row["status"]}, None, None
        if row["status"] == "draft":
            try:
                metrics, result, stage = _render_row(project, folder, cases[row["id"]], row, approvals)
            except (ManimGPTError, OSError, ValueError, TypeError, KeyError) as exc:
                metrics = {"status": "render_error", "error": str(exc)}
        draft_metrics = {key: row.get(key) for key in (
            "id", "family", "condition", "input_tokens", "output_tokens", "elapsed_seconds",
            "peak_inference_bytes", "source_sha256")}
        report["rows"].append(draft_metrics | metrics | {"first_pass": metrics["status"] == "rendered"})
        if row["condition"] == "storyboard":
            try:
                revised = _repair_row(project, metrics, result, stage)
            except (ManimGPTError, OSError, ValueError, TypeError, KeyError) as exc:
                revised = metrics | {"repair": "repair_error", "repair_error": str(exc)}
            report["rows"].append(draft_metrics | revised | {"condition": "storyboard-repair",
                                                            "first_pass": metrics["status"] == "rendered"})
        write_json(output / "comparison.json", report)
        print(f"{_case_id(row)}: {metrics['status']}", flush=True)
    report["render_seconds"] = perf_counter() - started
    write_json(output / "comparison.json", report)
    return report
