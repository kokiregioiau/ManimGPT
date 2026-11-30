"""Render fixed developer-authored inputs through the Verified emitters."""

from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim.render_worker import RenderSettings, render_sources
from manimgpt.manim.verified import emit_source, verify_request
from manimgpt.models.loader import heavy_work_lock

FIXTURES = {
    "power": "Graph y = -2x^3 over [-2, 2] and mark its stationary point.",
    "reflection": "Reflect point (2, -3) across the x-axis.",
    "factorization": "Animate x^2 - 7^2 transforming into its factors.",
    "counter": "Display 4, then increase it by 7 and hold.",
    "derivative": "Animate differentiation of f(x)=x^2",
    "secant-limit": "Animate a secant becoming a tangent for f(x)=x^2 at x=1.",
    "linear-grid": "Animate a linear transformation with matrix [[2, 1], [0, 1]].",
    "riemann-sum": "Animate y=x^2 from x=0 to x=2 and show four left Riemann rectangles.",
    "discrete-convolution": "Animate the discrete convolution of [1, 2, -1] with [2, 1, -2].",
    "latex-integral": r"Typeset LaTeX: \int_0^1 x\,dx=\frac{1}{2}",
}


def render_verified_fixtures(project: Path) -> tuple[Path, bool]:
    run = run_directory(project, "verified-fixtures")
    settings = RenderSettings(**load_config(project, "render"))
    policy = MemoryPolicy(**load_config(project, "memory"))
    version = load_config(project, "inference")["manim_version"]
    report = {"status": "incomplete", "fixtures": {}}
    try:
        with heavy_work_lock(project, "render verified fixtures"):
            for name, prompt in FIXTURES.items():
                source = emit_source(verify_request(prompt))
                item = {"id": name, "source": source, "scene_class": "VerifiedScene", "expected_error": None}
                worker = render_sources([item], name, version, run, settings, policy)
                report["fixtures"][name] = worker
                write_json(run / "report.json", report)
            report["status"] = "passed" if all(
                not entry["error"] and entry["cases"] and entry["cases"][0]["status"] == "passed"
                for entry in report["fixtures"].values()) else "failed"
    except ManimGPTError as exc:
        report.update(status="blocked", error=str(exc))
    finally:
        write_json(run / "report.json", report)
    return run, report["status"] == "passed"
