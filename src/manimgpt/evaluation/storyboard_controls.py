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
    moving = "self.play(TransformFromCopy(v, v_copy), run_time=0.9)"
    if original.count(moving) != 1:
        raise ManimGPTError("Update the authored motion control for the current emitter.")
    frozen = original.replace(moving, "self.add(v_copy)\n        self.play(Animation(v_copy), run_time=0.9)")
    contract = composed.visual_contract(clean["manim_ir"])
    settings = RenderSettings(**(load_config(project, "render") | {"pixel_width": 640, "pixel_height": 360}))
    manim = load_config(project, "inference")["manim_version"]
    policy = MemoryPolicy(**load_config(project, "memory"))
    controls = {}
    for name, source, kinds, role in (("wrong_math_rendered", wrong, ("math_endpoint",), "result"),
                                      ("frozen_motion_rendered", frozen, ("frozen_motion", "missing_motion"), "v_copy")):
        run = run_directory(project, "render")
        write_text(run / f"{name}.py", source)
        fixture = {"id": name, "source": source, "scene_class": "VectorAdditionScene",
                   "expected_error": None, "audit": contract}
        with heavy_work_lock(project, f"storyboard {name} control"):
            worker = render_sources([fixture], name, manim, run, settings, policy)
        case = worker["cases"][0]
        findings = {issue["kind"]: issue for issue in case.get("visual_review", {}).get("issues", ())
                    if issue["kind"] in kinds and role in issue["objects"] and issue.get("frame") is not None
                    and issue.get("intervals") and issue.get("source")}
        controls[name] = {"detected": case["status"] == "passed" and len(findings) == len(kinds),
                          "finding": findings.get(kinds[0]), "findings": findings, "run": str(run)}
        write_json(run / "report.json", worker)
    result = {"passed": bool(clean_ok and repair and repair["status"] == "verified"
                             and all(control["detected"] for control in controls.values())),
              "clean_intentional_hold": {"passed": clean_ok, "run": clean_result["run"]},
              "clipping_draft": {"run": clipped["run"], "source_sha256": clipped["source_sha256"]},
              "equation_clipping_repair": repair, **controls}
    write_json(project / "runs" / "storyboard-controls.json", result)
    return result
