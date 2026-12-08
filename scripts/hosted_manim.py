"""Run bounded ManimGPT tasks on a GitHub-hosted Windows runner."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from xml.etree import ElementTree

from fetch import fetch_backend
from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import benchmark, run_directory
from manimgpt.hardware.monitor import MIB, MemoryPolicy
from manimgpt.manim.frame_evidence import decode_metadata
from manimgpt.manim.latex import _compile, validate_formula
from manimgpt.models.loader import GENERATION_BUDGETS, Settings
from manimgpt.models.registry import registry
from manimgpt.studio import generate_scene, render_approved

PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("coder-3b", "coder-3b-q3", "coder-3b-q2")
COMPARE_TIMEOUT_SECONDS = 120


def summary(text: str) -> None:
    print(text, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")


def model_cache(name: str) -> None:
    model = registry(PROJECT)[1][name]
    path = model.local_path(PROJECT)
    # Checkout leaves LFS pointer files. Only discard the exact expected pointer.
    if path.is_file() and path.stat().st_size < 1024:
        pointer = (f"version https://git-lfs.github.com/spec/v1\n"
                   f"oid sha256:{model.sha256}\nsize {model.size_bytes}\n")
        if path.read_text(encoding="ascii") == pointer:
            path.unlink()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.write(f"path={path.relative_to(PROJECT).as_posix()}\nsha={model.sha256}\n")


def fetch(name: str) -> None:
    model = registry(PROJECT)[1][name]
    target = model.local_path(PROJECT)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < model.size_bytes:
            raise ManimGPTError(f"Insufficient disk space for {model.filename}")
        with TemporaryDirectory(dir=target.parent) as directory:
            temporary = Path(directory) / target.name
            from manimgpt.training.assets import verify_asset

            subprocess.run(["curl.exe", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "3", "--retry-all-errors", "--connect-timeout", "30",
                            "--max-time", "300", "--output", str(temporary),
                            model.download_url], check=True)
            verify_asset(temporary, size=model.size_bytes, upstream_hash=model.sha256)
            temporary.replace(target)
    else:
        model.verify(PROJECT)
    fetch_backend(PROJECT)


def compare(name: str, budget: str) -> int:
    import json

    model = registry(PROJECT)[1][name]
    settings = replace(Settings(**load_config(PROJECT, "inference")).for_budget(budget),
                       request_timeout_seconds=COMPARE_TIMEOUT_SECONDS)
    policy = MemoryPolicy(**load_config(PROJECT, "memory"))
    run, failed = benchmark(PROJECT, [model], settings, policy,
                            PROJECT / "benchmarks" / "hosted-inference.json", ["improved"])
    entry = json.loads((run / "benchmark.json").read_bytes())["runs"][0]
    timed_out = failed and entry.get("error") == "Backend stopped after the configured operation timeout"
    if failed and not timed_out:
        raise ManimGPTError(entry.get("error", "Benchmark did not finish. See the run artifact."))
    variant = entry["variants"][0]
    cases = variant["cases"]
    session = json.loads(Path(entry["session_file"]).read_bytes())
    readings = [session["initialization"], *(request["memory"] for request in session["requests"])]
    peak = max(item["peak_backend_working_set_bytes"] for item in readings) / MIB
    available = min(item["min_available_physical_bytes"] for item in readings) / MIB
    rate = f"{median(row['inference']['tokens_per_second'] for row in cases):.1f} tokens/s" if cases else "unavailable"
    passed = sum(row["static_pass"] for row in cases)
    limited = sum(row["token_limit"] for row in cases)
    planned = variant["planned_cases"]
    status = (f"Timed out after {COMPARE_TIMEOUT_SECONDS} s on one prompt. "
              f"Completed {len(cases)}/{planned} prompts before the backend stopped."
              if timed_out else f"Completed all {planned} prompts.")
    summary(f"### {model.quantization} · {budget}\n\n"
            f"Peak model working set **{peak:.0f} MiB**. Minimum available RAM **{available:.0f} MiB**. "
            f"Median decode **{rate}**. Static passes **{passed}/{planned}**. "
            f"Truncated outputs **{limited}**. {status}\n\n"
            "| Prompt | Static check | Wall time | Output tokens |\n"
            "| --- | --- | ---: | ---: |\n" +
            "\n".join(f"| {row['id']} | {'pass' if row['static_pass'] else 'fail'} | "
                      f"{row['seconds']:.1f} s | {row['inference']['completion_tokens']} |" for row in cases))
    return 0


def export_draft(run: Path, draft: Path) -> Path:
    draft.mkdir()
    for filename in ("scene.py", "generation.json", "scene.raw.txt", "storyboard.json", "session.json"):
        if (run / filename).is_file():
            shutil.copyfile(run / filename, draft / filename)
    return draft


def generate(name: str, budget: str) -> int:
    prompt = os.environ["MANIM_PROMPT"]
    if not prompt.strip():
        raise ManimGPTError("Enter a prompt for generate mode.")
    modes = {"storyboard": "composed", "python": "improved", "python_grounded": "grounded"}
    variant = modes[os.environ.get("MANIM_GENERATION_MODE", "python")]
    approach = os.environ.get("MANIM_APPROACH", "auto")
    if approach != "auto" and variant != "composed":
        raise ManimGPTError("Choose storyboard mode to override its approach.")
    result = generate_scene(PROJECT, prompt, name, variant, compile_verified=False, budget=budget,
                            storyboard_approach=approach if approach != "auto" else None)
    draft = export_draft(Path(result["run"]), PROJECT / "hosted-draft")
    if not result["passed"]:
        reason = result.get("decision", {}).get("reason")
        raise ManimGPTError(reason or "The draft failed static checks or reached its token limit. See the draft artifact.")
    digest = sha256((draft / "scene.py").read_bytes()).hexdigest()
    classes = ", ".join(result["checks"]["scene_classes"])
    inference = result.get("inference") or {}
    if inference:
        summary(f"Generation used {inference['input_tokens']} input and {inference['completion_tokens']} output tokens.")
    storyboard = result.get("manim_ir") or {}
    if selected := storyboard.get("approach"):
        summary(f"Storyboard approach: **{selected.replace('_', ' ')}**.")
    summary(f"Review the Python in the **manim-draft** artifact.\n\n"
            f"Render inputs for this draft\n\n"
            f"- Generation run ID: `{os.environ['GITHUB_RUN_ID']}`\n"
            f"- Scene class: `{classes}`\n"
            f"- Source SHA-256: `{digest}`")
    return 0


def tex_preflight() -> None:
    tools = {name: shutil.which(name) for name in ("latex", "dvisvgm")}
    for name, executable in tools.items():
        if executable is None:
            raise ManimGPTError(f"LaTeX preflight could not find {name}.")
    expression = r"\begin{aligned} A &= \begin{pmatrix}1&\frac{1}{2}\\0&1\end{pmatrix}\end{aligned}"
    validate_formula(expression, "align*")
    started = perf_counter()
    with TemporaryDirectory(prefix="manimgpt-tex-check-") as directory:
        svg = _compile(expression, "align*", directory, tools["latex"], tools["dvisvgm"], 30)
    document = ElementTree.fromstring(svg)
    if not any(element.tag.rsplit("}", 1)[-1] == "path" for element in document.iter()):
        raise ManimGPTError("LaTeX preflight found no glyphs in the converted SVG.")
    summary(f"LaTeX preflight passed with a fraction and nested matrix ({perf_counter() - started:.2f} s).")


def stage_reviewed_draft(project: Path, digest: str) -> Path:
    incoming = project / "hosted-draft"
    source = (incoming / "scene.py").read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ManimGPTError("The downloaded draft changed after approval. Supply the reviewed SHA-256.")
    record = json.loads((incoming / "generation.json").read_bytes())
    if not isinstance(record, dict) or record.get("source_sha256") != digest:
        raise ManimGPTError("The downloaded metadata does not match the reviewed scene.")
    run = run_directory(project, "generate")
    (run / "scene.py").write_bytes(source)
    # A new runner cannot re-open the previous job's local comparison. The
    # archived evidence stays with that run and the current approval still binds the bytes.
    record.pop("visual_repair", None)
    write_json(run / "generation.json", record)
    return run


def render(smoke: bool, quality: str) -> int:
    if smoke:
        draft = generate_scene(PROJECT, "Reflect point (1/3, 4) across the x-axis.", variant="verified")
        run = Path(draft["run"])
        scene_class, = draft["checks"]["scene_classes"]
        digest = draft["source_sha256"]
    else:
        scene_class = os.environ["MANIM_SCENE"]
        digest = os.environ["MANIM_SHA256"]
        run = stage_reviewed_draft(PROJECT, digest)
    result = render_approved(PROJECT, run, digest, scene_class, quality=quality, reuse_checked=False)
    result_path = PROJECT / "runs" / "hosted-render-result.json"
    write_json(result_path, result)
    if not result["passed"]:
        raise ManimGPTError(result["error"] or "Manim render failed.")
    video = Path(result["render"]["video"])
    metadata = decode_metadata(video)
    write_json(result_path, result | {"decoded_video": metadata})
    summary(f"Rendered **{video.name}** ({video.stat().st_size:,} bytes). Decoded {metadata['frames']} frames "
            f"at {metadata['fps']:g} fps in {metadata['seconds']:.2f} s.")
    if quality == "layout" and not smoke and os.environ.get("MANIM_REPAIR_LAYOUT") == "true":
        from manimgpt.manim.storyboard_repair import repair_vector_preview

        evidence = repair_vector_preview(PROJECT, run, result)
        if evidence and evidence["status"] == "verified":
            export_draft(Path(evidence["generation_run"]), PROJECT / "hosted-revision")
            summary(f"Verified layout repair. Review the revised **manim-draft** and use run "
                    f"`{os.environ['GITHUB_RUN_ID']}`, scene `VectorAdditionScene`, "
                    f"SHA-256 `{evidence['after']['source_sha256']}` for final rendering.")
        elif evidence:
            summary("The layout revision needs further review. See storyboard-repair.json.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("model-cache", "fetch", "compare", "generate", "tex-preflight",
                                         "smoke", "render", "storyboard-controls", "paired-drafts", "paired-render"))
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--budget", choices=GENERATION_BUDGETS, default="long")
    parser.add_argument("--quality", choices=("preview", "layout", "720p"), default="720p")
    parser.add_argument("--family", choices=("geometry", "algebra", "calculus", "code-repair"))
    args = parser.parse_args()
    try:
        if args.task == "model-cache":
            model_cache(args.model)
        elif args.task == "fetch":
            fetch(args.model)
        elif args.task == "compare":
            return compare(args.model, args.budget)
        elif args.task == "generate":
            return generate(args.model, args.budget)
        elif args.task == "tex-preflight":
            tex_preflight()
        elif args.task == "paired-drafts":
            from manimgpt.evaluation.storyboard_benchmark import generate_trials

            run, report = generate_trials(PROJECT, args.family, args.model, args.budget)
            summary(f"Paired {args.family} drafts in {run.name}. {report['counts']}")
            if report.get("infrastructure_error"):
                raise ManimGPTError(report["infrastructure_error"])
        elif args.task == "paired-render":
            from manimgpt.evaluation.storyboard_benchmark import render_trials

            report = render_trials(PROJECT, PROJECT / "paired-input", args.family, os.environ["GENERATION_RUN"],
                                   json.loads(os.environ.get("MANIM_BATCH_APPROVALS") or "{}"))
            summary(f"Recorded {len(report['rows'])} outcomes across all four conditions for {args.family}.")
        elif args.task == "storyboard-controls":
            from manimgpt.evaluation.storyboard_controls import run_storyboard_controls

            result = run_storyboard_controls(PROJECT)
            if not result["passed"]:
                raise ManimGPTError("Storyboard controls failed. See the uploaded report and renders.")
            summary("Storyboard controls passed: planned hold accepted, clipping repaired, frozen motion and wrong math detected.")
            control = result["clipping_draft"]
            export_draft(Path(control["run"]), PROJECT / "hosted-revision")
            summary("The **manim-draft** artifact contains the deliberately clipped control. "
                    f"To replay the hosted layout repair, approve `VectorAdditionScene` with SHA-256 `{control['source_sha256']}`.")
        else:
            return render(args.task == "smoke", args.quality)
    except (ManimGPTError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Hosted ManimGPT: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
