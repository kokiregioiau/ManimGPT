"""Paired evaluation of the checked compiler, constrained planner and Python drafting."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.manim import composed
from manimgpt.manim.visual_workflow import read_json, render_report, report_video
from manimgpt.models.loader import Settings
from manimgpt.models.registry import registry
from manimgpt.studio import generate_scene, render_approved


CONDITIONS = ("compiler", "constrained", "direct_python")
MODEL = "coder-0.5b"
QUALITY = "layout"


def expected_facts(spec):
    """Independent SymPy oracle. Only the frozen reference operands enter here."""
    from sympy import Rational, diff, integrate, symbols

    x = symbols("x")
    graph = spec["graph"]
    function = Rational(graph["coefficient"]) * x ** graph["degree"]
    facts = {}
    for step in spec["steps"]:
        if step["kind"] == "secant_limit":
            point = Rational(step["point"])
            facts["secant_limit"] = {"point": [str(point), str(function.subs(x, point))],
                                     "slope": str(diff(function, x).subs(x, point))}
        else:
            left, right = map(Rational, step["interval"])
            count = step["count"]
            offset = {"left": 0, "midpoint": Rational(1, 2), "right": 1}[step["method"]]
            width = (right - left) / count
            samples = [left + (i + offset) * width for i in range(count)]
            heights = [function.subs(x, sample) for sample in samples]
            facts["riemann_sum"] = {"width": str(width), "samples": list(map(str, samples)),
                                    "heights": list(map(str, heights)), "sum": str(sum(heights) * width),
                                    "integral": str(integrate(function, (x, left, right)))}
    return facts


def _peak(*measurements):
    return max((item.get("peak_backend_working_set_bytes", 0) for item in measurements), default=0) or None


def _generation(project, row, condition, settings):
    try:
        result = generate_scene(project, row["prompt"], MODEL,
                                "improved" if condition == "direct_python" else "composed",
                                compile_verified=False if condition == "direct_python" else True,
                                inference_settings=settings,
                                composed_planner="always" if condition == "constrained" else "never")
    except ManimGPTError as exc:
        return {"status": "generation_failed", "error": str(exc), "math_pass": None, "render_pass": None}
    path = Path(result["run"])
    timing = result.get("inference", {})
    session = read_json(path / "session.json")
    entry = {"generation": path.name, "math_pass": None, "render_pass": None, "visual_pass": None,
             "structure_pass": bool(result["checks"].get("syntax_valid") and result["checks"].get("scene_classes")
                                    and not result["token_limit_reached"]),
             "input_tokens": timing.get("input_tokens", 0), "output_tokens": timing.get("completion_tokens", 0),
             "peak_inference_bytes": _peak(session.get("initialization", {}), timing.get("memory", {})),
             "generation_seconds": result["wall_seconds"]}
    if condition == "direct_python":
        entry["status"] = "awaiting_source_approval" if result["passed"] else "static_failure"
        if (path / "scene.py").is_file():
            entry["source_sha256"] = sha256((path / "scene.py").read_text(encoding="utf-8").encode()).hexdigest()
        return entry
    selected = result["decision"]
    entry["decision"] = selected["status"]
    if row["expected_status"] != "verified":
        entry.update(status="expected_decline" if selected["status"] == row["expected_status"] else "unexpected_decision",
                     math_pass=selected["status"] == row["expected_status"])
        return entry
    actual = selected.get("facts", {})
    oracle = row["oracle"]
    matched = selected.get("ir") == row["expected"] and all(
        actual.get(kind, {}).get(key) == value for kind, fields in oracle.items() for key, value in fields.items())
    entry.update(status="awaiting_fixture_render" if matched else "math_or_plan_failure", math_pass=matched)
    if matched:
        entry["source_sha256"] = result["source_sha256"]
    return entry


def _render_result(project, run_id, entry):
    run, report = render_report(project, run_id)
    if (report.get("quality") != QUALITY or Path(report.get("generation", "")).name != entry["generation"]
            or report.get("source_sha256") != entry["source_sha256"]):
        return None
    worker = report["worker"]
    cases = worker["cases"]
    passed = bool(cases and cases[0]["status"] == "passed" and not worker["error"])
    if passed:
        report_video(run, report)
    audit = report.get("visual_review", {})
    serious = [issue["kind"] for issue in audit.get("issues", []) if issue["severity"] == "high"]
    return {"render": run_id, "render_pass": passed, "visual_findings": serious,
            "visual_pass": not serious if passed and audit.get("coverage") == "checked" else None,
            "render_seconds": worker.get("seconds"), "peak_render_bytes": _peak(worker.get("memory", {})),
            "video_sha256": report.get("video_sha256")}


def _collect_direct_render(project, entry):
    generation = project / "runs" / entry["generation"]
    run_id = read_json(generation / "last-render.json").get("run")
    if run_id:
        try:
            measured = _render_result(project, run_id, entry)
        except ManimGPTError:
            return
        if measured is not None:
            entry.update(measured, status="awaiting_semantic_review" if measured["render_pass"] else "render_failed")


def _bind_reviews(report, path):
    reviews = read_json(path)
    if not reviews:
        raise ManimGPTError("Supply a JSON map of case IDs to review decisions.")
    for case_id, review in reviews.items():
        entry = report["cases"].get(case_id, {}).get("conditions", {}).get("direct_python", {})
        if (not isinstance(review, dict) or not entry.get("render_pass")
                or entry.get("source_sha256") != review.get("source_sha256")
                or entry.get("video_sha256") != review.get("video_sha256")
                or any(type(review.get(key)) is not bool for key in ("math_pass", "visual_pass"))):
            raise ManimGPTError(f"The review for {case_id} must match the approved source and video hashes.")
        entry.update(math_pass=review["math_pass"], visual_pass=review["visual_pass"], status="reviewed")


def compare_composed(project: Path, resume: Path | None = None, reviews: Path | None = None):
    if reviews is not None and resume is None:
        raise ManimGPTError("Use --resume to add reviews to an existing pilot.")
    source = Path(__file__).resolve().parents[1]
    suite = project / "benchmarks" / "composed-pilot-v1.json"
    data = suite.read_bytes()
    cases = json.loads(data)["cases"]
    digest = sha256(data).hexdigest()
    if digest != suite.with_suffix(".sha256").read_text().split()[0]:
        raise ManimGPTError("The composed pilot does not match the frozen checksum.")
    methods = ("evaluation/composed_pilot.py", "manim/composed.py", "manim/advanced.py", "manim/visual_audit.py",
               "manim/verified.py", "manim/latex.py", "manim/render_worker.py", "manim/generator.py",
               "models/inference.py", "models/loader.py", "studio.py")
    settings = replace(Settings(**load_config(project, "inference")), context_tokens=2048, max_tokens=768)
    manifest = {"suite_sha256": digest, "settings": asdict(settings), "quality": QUALITY,
                "render": load_config(project, "render"), "memory": load_config(project, "memory"),
                "model": asdict(registry(project)[1][MODEL]), "ir_schema": composed.PLAN_SCHEMA,
                "methods": {path: sha256((source / path).read_bytes()).hexdigest() for path in methods}}
    run = resume.resolve() if resume else run_directory(project, "composed-pilot").resolve()
    if run.parent != (project / "runs").resolve() or not run.name.startswith("composed-pilot-"):
        raise ManimGPTError("Choose a composed pilot run under this project's runs directory.")
    path = run / "report.json"
    if resume:
        report = read_json(path)
        if report.get("manifest") != manifest:
            raise ManimGPTError("The pilot suite or implementation changed. Start a fresh run.")
    else:
        report = {"manifest": manifest, "status": "incomplete", "cases": {}}
        write_json(path, report)
    for row in cases:
        if row["expected_status"] == "verified":
            row["oracle"] = expected_facts(row["expected"])
        entry = report["cases"].setdefault(row["id"], row | {"conditions": {}})
        outcomes = entry["conditions"]
        for condition in CONDITIONS:
            if condition not in outcomes:
                outcomes[condition] = _generation(project, row, condition, settings)
                write_json(path, report)
            current = outcomes[condition]
            if current["status"] == "awaiting_fixture_render":
                canonical = outcomes["compiler"]
                if condition == "constrained" and canonical.get("render") and (
                        canonical["source_sha256"] == current["source_sha256"]):
                    current.update({key: canonical[key] for key in ("render_pass", "visual_pass", "visual_findings",
                                                                   "video_sha256")}, status=canonical["status"],
                                   shared_fixture_render=canonical["render"])
                else:
                    result = render_approved(project, project / "runs" / current["generation"],
                                             current["source_sha256"], "ComposedScene", quality=QUALITY)
                    measured = _render_result(project, Path(result["run"]).name, current)
                    current.update(measured, status="rendered" if measured["render_pass"] else "render_failed")
                write_json(path, report)
            elif condition == "direct_python" and current["status"] == "awaiting_source_approval":
                _collect_direct_render(project, current)
    if reviews is not None:
        _bind_reviews(report, reviews)
    report["status"] = "generated"
    summary = {}
    for condition in CONDITIONS:
        allowed = [case["conditions"][condition] for case in report["cases"].values()
                   if case["expected_status"] == "verified"]
        invalid = [case["conditions"][condition] for case in report["cases"].values()
                   if case["expected_status"] != "verified"]
        summary[condition] = {
            "supported_total": len(allowed), "math_pass": sum(x.get("math_pass") is True for x in allowed),
            "render_pass": sum(x.get("render_pass") is True for x in allowed),
            "locally_checked_render": sum(x.get("visual_pass") is True for x in allowed),
            "end_to_end_pass": sum(all(x.get(key) is True for key in ("math_pass", "render_pass", "visual_pass"))
                                   for x in allowed),
            "expected_declines": sum(x["status"] == "expected_decline" for x in invalid),
            "unreviewed": sum(x["status"].startswith("awaiting_") for x in allowed + invalid),
        }
    report["summary"] = summary
    write_json(path, report)
    return run, summary
