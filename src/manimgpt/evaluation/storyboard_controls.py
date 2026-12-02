"""Render authored vector controls that exercise defect detection and repair."""

from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim import composed
from manimgpt.manim.render_worker import RenderSettings, render_sources
from manimgpt.manim.storyboard_repair import repair_vector_preview
from manimgpt.models.loader import heavy_work_lock
from manimgpt.studio import generate_scene, render_approved


PROMPT = "Show planar vector addition for u=(2,1) and v=(1,2)."


def _preview(project, draft):
    return render_approved(project, Path(draft["run"]), draft["source_sha256"], "VectorAdditionScene",
                           quality="layout", reuse_checked=False)


def run_storyboard_controls(project: Path) -> dict:
    clean = generate_scene(project, PROMPT, variant="composed", storyboard_approach="head_to_tail")
    clean_result = _preview(project, clean)
    clean_ok = clean_result["passed"] and clean_result["visual_review"]["status"] == "passed"

    clipped = generate_scene(project, PROMPT, variant="composed", storyboard_approach="head_to_tail",
                             layout_hints={"equation": "right_margin"})
    clipped_result = _preview(project, clipped)
    repair = repair_vector_preview(project, Path(clipped["run"]), clipped_result)

    # A deliberately wrong endpoint still compiles and renders. Keep the correct
    # contract so the frame auditor must detect the discrepancy in the video.
    original = (Path(clean["run"]) / "scene.py").read_text(encoding="utf-8")
    expected = "result = Arrow(plane.c2p(0.0, 0.0), plane.c2p(3.0, 3.0)"
    if original.count(expected) != 1:
        raise ManimGPTError("Update the authored endpoint control for the current emitter.")
    wrong = original.replace(expected, expected.replace("3.0, 3.0", "3.0, 2.0"))
    run = run_directory(project, "render")
    write_text(run / "incorrect-endpoint.py", wrong)
    fixture = {"id": "wrong-endpoint", "source": wrong, "scene_class": "VectorAdditionScene",
               "expected_error": None, "audit": composed.visual_contract(clean["manim_ir"])}
    settings = RenderSettings(**(load_config(project, "render") | {"pixel_width": 640, "pixel_height": 360}))
    with heavy_work_lock(project, "storyboard endpoint control"):
        worker = render_sources([fixture], fixture["id"], load_config(project, "inference")["manim_version"],
                                run, settings, MemoryPolicy(**load_config(project, "memory")))
    wrong_case = worker["cases"][0]
    caught = wrong_case["status"] == "passed" and any(
        issue["kind"] == "math_endpoint" and issue["objects"] == ["result"]
        for issue in wrong_case.get("visual_review", {}).get("issues", ()))
    write_json(run / "report.json", worker)
    result = {"passed": bool(clean_ok and repair and repair["status"] == "verified" and caught),
              "clean_intentional_hold": {"passed": clean_ok, "run": clean_result["run"]},
              "equation_clipping_repair": repair,
              "wrong_math_rendered": {"detected": caught, "run": str(run)}}
    write_json(project / "runs" / "storyboard-controls.json", result)
    return result
