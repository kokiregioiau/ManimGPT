"""Compare generation costs while preserving source approval for freeform Python."""

from pathlib import Path

from manimgpt.config import ManimGPTError, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.evaluation.verified_fixtures import FIXTURES
from manimgpt.evaluation.visual_fixtures import VISUAL_FIXTURES
from manimgpt.manim.visual_workflow import read_json
from manimgpt.studio import generate_scene, render_approved


def compare_visual_generation(project: Path, model: str | None):
    run = run_directory(project, "visual-efficiency")
    report = {"status": "incomplete", "model": model, "scope": "matched generation; freeform renders require review",
              "rows": []}
    for name in VISUAL_FIXTURES:
        prompt = FIXTURES[name]
        compiled = generate_scene(project, prompt, model)
        result = render_approved(project, Path(compiled["run"]), compiled["source_sha256"], "VerifiedScene", quality="720p",
                                 reuse_checked=False)
        worker = result["render"]
        render_memory = read_json(Path(result["run"]) / "report.json").get("worker", {}).get("memory", {})
        row = {"name": name, "prompt": prompt, "structured": {"generated_tokens": 0, "input_tokens": 0,
               "generation_seconds": compiled["wall_seconds"], "render_seconds": worker.get("seconds"),
               "generation_run": compiled["run"], "render_run": result["run"],
               "peak_worker_bytes": render_memory.get("peak_backend_working_set_bytes"),
               "accepted": result["release_status"] == "checked"}}
        report["rows"].append(row)
        write_json(run / "report.json", report)
        try:
            freeform = generate_scene(project, prompt, model, compile_verified=False)
        except ManimGPTError:
            row["freeform"] = {"status": "generation_unavailable", "accepted": None}
        else:
            timing = freeform["inference"]
            session = read_json(Path(freeform["run"]) / "session.json")
            memory = [section.get("peak_backend_working_set_bytes")
                      for section in (session.get("initialization", {}), timing.get("memory", {}))]
            row["freeform"] = {"generation_run": freeform["run"], "generation_seconds": freeform["wall_seconds"],
                               "input_tokens": timing.get("input_tokens"), "generated_tokens": timing.get("completion_tokens"),
                               "peak_worker_bytes": max((value for value in memory if value is not None), default=None),
                               "status": "awaiting_source_approval" if freeform["passed"] else "static_failure",
                               "accepted": None if freeform["passed"] else False}
        write_json(run / "report.json", report)
    report["status"] = "measured"
    report["comparison_complete"] = all(row["freeform"]["accepted"] is not None for row in report["rows"])
    write_json(run / "report.json", report)
    return run
