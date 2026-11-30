"""Internal child process for developer-authored fixtures. The parent releases a startup gate."""

import json
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    if sys.stdin.buffer.read(1) != b"1":
        return 1
    sys.path.insert(0, sys.argv[1])
    sys.path.insert(0, str(Path(__file__).parent))
    from manim import __version__, tempconfig
    from latex import install_worker_latex

    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    if __version__ != request["manim_version"]:
        raise RuntimeError(f"Expected Manim {request['manim_version']}, got {__version__}")
    install_worker_latex(Path.cwd())

    def render(source, name, row, scene_class="Fixture", audit=None, comparison_at=None):
        settings = request["video"] | {
            "renderer": "cairo", "media_dir": str(Path.cwd() / name), "output_file": name,
            "disable_caching": True, "progress_bar": "none", "verbosity": "WARNING",
            "write_to_movie": True, "format": "mp4", "preview": False,
        }
        with tempconfig(settings):
            namespace = {"__name__": "trusted_fixture"}
            exec(compile(source, name + ".py", "exec"), namespace)
            row["import_passed"] = True
            scene = namespace[scene_class]()
            review = None
            if audit is not None:
                from visual_audit import FrameReview

                review = FrameReview(scene, Path(name + "-review"), audit, comparison_at=comparison_at)
                review.install()
            scene.render()
            if review is not None:
                row["visual_review"] = review.result()
            output = Path(scene.renderer.file_writer.movie_file_path)
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError("Manim produced no video")
            return output.relative_to(Path.cwd()).as_posix()

    with Path("results.jsonl").open("w", encoding="utf-8") as results:
        for fixture in request["fixtures"]:
            started = time.perf_counter()
            name = fixture["id"]
            row = {"id": name, "import_passed": False, "status": "failed", "broken_verified": None}
            try:
                row["video"] = render(fixture["source"], name, row, fixture.get("scene_class") or "Fixture",
                                      fixture.get("audit"), fixture.get("comparison_at"))
                row["status"] = "passed"
                if fixture["expected_error"]:
                    try:
                        render(fixture["broken_source"], name + "-negative", {})
                    except Exception as exc:
                        row["broken_verified"] = (type(exc).__name__ == fixture["expected_error"]
                                                  and fixture["error_contains"] in str(exc))
                        row["observed_error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        row["broken_verified"] = False
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            row["seconds"] = time.perf_counter() - started
            results.write(json.dumps(row) + "\n")
            results.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
