"""Generation and rendering operations shared by the CLI and the local UI.

Execution boundary: trusted fixtures render by ID. Model-generated source renders only through ``render_approved``,
which re-reads the generation from disk and requires the exact SHA-256 and scene class the user approved. Both run in
the same Job Object worker under the shared heavy-work lock and the physical-RAM guard.
"""

import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory, save_generation
from manimgpt.hardware.monitor import MemoryPolicy, snapshot
from manimgpt.manim.generator import CODE_SAMPLING_ARGS, generation_passed, reached_token_limit, scene_messages
from manimgpt.manim import composed, vector_storyboard
from manimgpt.manim.advanced import facts_from_spec, scene_spec, visual_contract
from manimgpt.manim.knowledge import api_examples, prompt_guidance, techniques_for
from manimgpt.manim.render_check import pinned_api_issues, render_issues
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.manim.verified import VERSION, emit_source, verify_request
from manimgpt.manim.visual_audit import AUDIT_VERSION
from manimgpt.manim.visual_workflow import (checked_cache_key, learned_layout, release_status, remember_checked_worker,
                                          render_report, repair_guidance, reuse_checked_worker, video_digest)
from manimgpt.models.inference import complete
from manimgpt.models.loader import GENERATION_BUDGETS, Settings, heavy_work_lock, load_backend
from manimgpt.models.registry import registry


RENDER_QUALITIES = ("preview", "layout", "720p")


def local_scene_plan(prompt: str, variant: str, *, storyboard_approach=None) -> dict | None:
    if variant == "composed":
        result, requires_model = composed.plan_request(prompt, storyboard_approach)
        return None if requires_model else result
    if variant not in {"improved", "verified"}:
        return None
    result = verify_request(prompt)
    return result if variant == "verified" or result["status"] == "verified" else None


def generate_scene(project: Path, prompt: str, model_name: str | None = None, variant: str = "improved",
                   on_fragment=None, on_run=None, *, layout_hints=None, compile_verified=True,
                   inference_settings=None, composed_planner="auto", budget="standard", storyboard_approach=None,
                   shared_backend=None) -> dict:
    """Generate one scene, save the raw reply and extracted source, and statically check it (never executed)."""
    if budget not in GENERATION_BUDGETS:
        raise ManimGPTError("Choose the Standard or Long generation budget.")
    run = run_directory(project, "generate")
    if on_run is not None:
        on_run(run)
    started = perf_counter()
    if variant == "composed":
        result, requires_model = composed.plan_request(prompt, storyboard_approach)
        selected_model, reply, timing = None, "", {}
        if result["status"] == "verified" and (composed_planner == "always"
                                              or composed_planner == "auto" and requires_model):
            settings = (inference_settings or Settings(**load_config(project, "inference"))).for_budget(budget)
            policy = MemoryPolicy(**load_config(project, "memory"))
            default, models = registry(project)
            model = models[model_name or default]
            session = (nullcontext(shared_backend) if shared_backend is not None else
                       load_backend(project, model, settings, policy, run))
            with session as backend:
                result, reply, timing = composed.model_plan(backend, prompt, result, on_fragment)
            selected_model = model.name
            write_text(run / "scene.raw.txt", reply)
        ir = result.get("ir")
        checks, digest = {}, None
        storyboard = {}
        if ir is not None:
            path = run / "scene.py"
            if ir.get("family") == vector_storyboard.FAMILY:
                learned, rules = learned_layout(project, vector_storyboard.FAMILY)
                explicit = (layout_hints or {}).get("equation")
                position = explicit or learned.get("label_equation")
                if position in vector_storyboard.LAYOUTS and position != ir["layout"]["equation"]:
                    u, v = (vector_storyboard.point(ir["operands"][name]) for name in ("u", "v"))
                    ir, facts = vector_storyboard.validate(vector_storyboard.build(
                        u, v, ir["approach"], position, version=ir["version"]))
                    result = result | {"ir": ir, "facts": facts}
                source, source_map = vector_storyboard.compile_source(ir)
                storyboard = {"source_map": source_map, "visual_rules": [] if explicit else rules}
                write_json(run / "storyboard.json", {"plan": ir, "source_map": source_map})
            else:
                source = composed.emit_source(ir)
            checks = inspect_source(source, path.name) | {"source_file": str(path)}
            if not generation_passed(checks, False):
                raise ManimGPTError("The Composed emitter produced invalid source.")
            write_text(path, source)
            digest = sha256(source.encode()).hexdigest()
        data = {"prompt": prompt, "variant": variant, "model": selected_model, "decision": result, "budget": budget,
                "manim_ir": ir, "checks": checks, "source_sha256": digest, "inference": timing,
                "review_required": ir is not None, "passed": ir is not None,
                "token_limit_reached": bool(timing and reached_token_limit(timing)),
                "wall_seconds": perf_counter() - started, **storyboard}
        write_json(run / "generation.json", data)
        return data | {"run": str(run), "reply": reply}
    techniques = techniques_for(prompt) if variant != "baseline" else []
    result = local_scene_plan(prompt, variant) if compile_verified else None
    if result is not None:
        spec = scene_spec(result)
        if spec is not None:
            result = result | {"facts": facts_from_spec(spec)}
        learned, rules = learned_layout(project, result.get("operation"))
        layout = (layout_hints or {}) | learned
        source = emit_source(result, layout=layout) if result["status"] == "verified" else None
        checks = {}
        digest = None
        if source is not None:
            path = run / "scene.py"
            checks = inspect_source(source, path.name) | {"source_file": str(path)}
            if not generation_passed(checks, False):
                raise ManimGPTError(f"Verified emitter produced invalid source. Run directory: {run}")
            write_text(path, source)
            digest = sha256(source.encode("utf-8")).hexdigest()
        data = {"prompt": prompt, "model": None, "variant": variant, "verified_version": VERSION,
                "decision": result, "techniques": techniques, "checks": checks, "review_required": source is not None,
                "layout": layout, "visual_rules": rules, "scene_spec": spec,
                "source_sha256": digest, "wall_seconds": perf_counter() - started,
                "token_limit_reached": False, "passed": source is not None, "budget": budget}
        write_json(run / "generation.json", data)
        return data | {"run": str(run), "reply": ""}
    settings = (inference_settings or Settings(**load_config(project, "inference"))).for_budget(budget)
    policy = MemoryPolicy(**load_config(project, "memory"))
    default, models = registry(project)
    model = models[model_name or default]
    python_mode = variant in {"improved", "grounded"}
    messages = scene_messages(prompt, settings.manim_version, "improved" if python_mode else variant)
    rules = []
    examples = api_examples(prompt, settings.manim_version) if variant == "grounded" else []
    if python_mode:
        messages[0]["content"] += (
            " Use only Manim and Python's math module. Reuse helpers for repeated visual elements. "
            "Hold the final frame. For differentiation, plot the exact derivative as a separate lambda."
        )
        messages[0]["content"] += prompt_guidance(techniques)
        rules, guidance = repair_guidance(project, prompt, techniques)
        messages[0]["content"] += guidance
    if examples:
        messages[0]["content"] += "\nPinned Manim CE API examples:\n" + "\n".join(card["example"] for card in examples)
    try:
        sampling = CODE_SAMPLING_ARGS if python_mode and inference_settings is None else ()
        session = (nullcontext(shared_backend) if shared_backend is not None else
                   load_backend(project, model, settings, policy, run, extra_args=sampling))
        with session as backend:
            backend.report.update(messages=messages, variant=variant)
            reply, timing = complete(backend, messages, "completion", on_fragment=on_fragment,
                                     fit_context=inference_settings is None or shared_backend is not None)
    except ManimGPTError as exc:
        raise ManimGPTError(f"{exc}\nRun directory: {run}") from exc
    checks = save_generation(reply, run, "scene")
    truncated = reached_token_limit(timing)
    source = (run / "scene.py").read_text(encoding="utf-8") if checks["source_file"] else ""
    issues = render_issues(source)
    if variant == "grounded":
        issues.extend(pinned_api_issues(source))
    session_run = shared_backend.run if shared_backend is not None else run
    data = {"session": str(session_run / "session.json"), "inference": timing, "wall_seconds": perf_counter() - started,
            "prompt": prompt, "variant": variant, "model": model.name, "checks": checks, "review_required": True,
            "budget": budget,
            "token_limit_reached": truncated, "render_issues": issues, "techniques": techniques, "visual_rules": rules,
            "api_examples": examples, "passed": generation_passed(checks, truncated) and not issues}
    write_json(run / "generation.json", data)
    return data | {"run": str(run), "reply": reply}


def render_fixture(project: Path, fixture_id: str) -> dict:
    from manimgpt.dataset.validate import run_dataset

    summary, passed = run_dataset(project, "render", fixture_id)
    report_path = Path(summary["report"])
    report = json.loads(report_path.read_bytes())
    row = report.get("examples", {}).get(fixture_id, {})
    return {"passed": passed, "fixture": fixture_id, "render": row.get("render"), "report": report,
            "run": report_path.parent.name}


def render_approved(project: Path, generation_run: Path, approved_sha256: str, scene_class: str, *,
                    quality: str = "preview", vision_review_requested: bool = False, on_phase=None,
                    reuse_checked: bool = True, comparison_at: float | None = None) -> dict:
    """Render a generated scene only if the saved source still matches the approved hash and scene class."""
    from manimgpt.manim.render_worker import RenderSettings, render_sources

    record = generation_run / "generation.json"
    source_file = generation_run / "scene.py"
    if not record.is_file() or not source_file.is_file():
        raise ManimGPTError("No extracted source exists for this generation")
    source = source_file.read_text(encoding="utf-8")
    digest = sha256(source.encode("utf-8")).hexdigest()
    if digest != approved_sha256:
        raise ManimGPTError("The source changed after approval; approve the new hash")
    checks = inspect_source(source, source_file.name)
    if not checks["syntax_valid"] or scene_class not in checks["scene_classes"]:
        raise ManimGPTError(f"{scene_class} is not a Manim scene class in the approved source")
    issues = render_issues(source)
    if issues:
        raise ManimGPTError(" ".join(issues))
    generation = json.loads(record.read_bytes())
    if generation.get("token_limit_reached"):
        raise ManimGPTError("This draft reached the token limit. Generate a complete scene before rendering.")
    settings = Settings(**load_config(project, "inference"))
    render = RenderSettings(**load_config(project, "render"))
    if quality == "720p":
        render = replace(render, pixel_width=1280, pixel_height=720, frame_rate=24)
    elif quality == "layout":
        render = replace(render, pixel_width=640, pixel_height=360, frame_rate=12)
    elif quality != "preview":
        raise ManimGPTError("Choose preview, layout or 720p render quality.")
    policy = MemoryPolicy(**load_config(project, "memory"))
    run = run_directory(project, "render")
    contract = {}
    original_verified_source = None
    if generation.get("source_sha256") == digest and generation.get("verified_version") == VERSION:
        contract = visual_contract(generation.get("decision") or {}, layout=generation.get("layout"))
        if contract:
            original_verified_source = emit_source(generation["decision"], layout=generation.get("layout"))
    if generation.get("variant") == "composed" and generation.get("manim_ir") and generation.get("source_sha256") == digest:
        ir = generation["manim_ir"]
        original_verified_source = composed.emit_source(ir)
        contract = composed.visual_contract(ir)
    item = {"id": f"approved-{digest[:12]}", "source": source, "scene_class": scene_class, "expected_error": None,
            "audit": contract}
    if comparison_at is not None:
        item["comparison_at"] = comparison_at
    report = {"kind": "approved generated render", "generation": str(generation_run), "source_sha256": digest,
              "scene_class": scene_class, "quality": quality, "render_settings": asdict(render), "before": snapshot()}
    report["visual_repair"] = generation.get("visual_repair")
    report["scene_spec"] = generation.get("scene_spec")
    if generation.get("variant") == "composed":
        report["manim_ir"] = generation.get("manim_ir")
    repair = report["visual_repair"]
    prior_run = prior = None
    if repair:
        try:
            prior_run, prior = render_report(project, repair["before"])
            finding = next((i for i in prior["visual_review"]["issues"] if i["id"] == repair["issue"]), None)
            if finding is not None:
                item["comparison_at"] = finding["timestamp_s"]
        except (KeyError, ManimGPTError):
            pass
    if (contract and quality == "720p" and reuse_checked and not vision_review_requested and not repair
            and comparison_at is None
            and source == original_verified_source):
        profile = asdict(render) | {"manim_version": settings.manim_version}
        report["cache_key"] = checked_cache_key(digest, scene_class, profile, AUDIT_VERSION)
    with heavy_work_lock(project, f"render {scene_class}"):
        worker = reuse_checked_worker(project, run, report["cache_key"]) if report.get("cache_key") else None
        if worker is None:
            worker = render_sources([item], item["id"], settings.manim_version, run, render, policy)
    report.update(worker=worker, after=snapshot())
    case = worker["cases"][0] if worker["cases"] else {}
    passed = case.get("status") == "passed" and not worker["error"]
    report["visual_review"] = case.get("visual_review") or {
        "status": "partial", "coverage": "partial", "frames": [], "issues": [], "error": worker["error"]}
    if contract and source != original_verified_source:
        report["visual_review"] = report["visual_review"] | {"coverage": "partial"}
        if report["visual_review"]["status"] == "passed":
            report["visual_review"]["status"] = "partial"
    if passed and Path(case["video"]).is_file():
        report["video_sha256"] = video_digest(Path(case["video"]))
    revision = None
    if prior_run is not None and repair.get("family") == vector_storyboard.FAMILY:
        from manimgpt.manim.storyboard_repair import revision_evidence

        try:
            revision = revision_evidence(project, prior_run, prior, run, report)
        except (KeyError, OSError, ValueError, ManimGPTError) as exc:
            revision = {"status": "unresolved", "error": str(exc)}
        write_json(run / "storyboard-repair.json", revision)
        repair["verified"] = revision["status"] == "verified"
    report["release_status"] = release_status(report)
    vision_review = {"status": "disabled", "frames": [], "issues": [], "summary": "", "error": None}
    if passed and vision_review_requested:
        from manimgpt.manim.vision_critic import critique_video

        vision_settings = load_config(project, "vision-critic")
        if (project / "configs" / "vision-critic.local.yaml").is_file():
            vision_settings.update(load_config(project, "vision-critic.local"))
        if vision_settings.get("enabled", True):
            if on_phase is not None:
                on_phase("splitting the rendered video for Vision Critic")
            vision_review = critique_video(project, Path(case["video"]), str(json.loads(record.read_bytes()).get("prompt", "")),
                                           run / "vision-critic", vision_settings, on_phase=on_phase,
                                           local_review=report["visual_review"])
    report["vision_review"] = vision_review
    write_json(run / "report.json", report)
    remember_checked_worker(project, run, report)
    if passed:
        write_json(generation_run / "last-render.json", {"run": run.name, "source_sha256": digest})
    return {"passed": passed, "render": case, "vision_review": vision_review,
            "visual_review": report["visual_review"], "release_status": report["release_status"],
            "visual_repair": report["visual_repair"], "storyboard_repair": revision,
            "run": str(run), "error": worker["error"] or case.get("error")}
