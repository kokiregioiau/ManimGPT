"""One evidence-driven layout revision for a compiler-owned vector preview."""

from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.manim import vector_storyboard as vectors
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.manim.visual_workflow import _source_run, read_json, video_digest


REPAIRABLE = {"clipping", "layout_region", "label_overlap", "guide_overlap"}


def repair_candidate(spec, issues):
    plan, facts = vectors.validate(spec)
    finding = next((issue for issue in issues if issue["kind"] in REPAIRABLE
                    and "label_equation" in issue.get("objects", ())
                    and issue.get("settled") and issue.get("frame") is not None), None)
    if finding is None:
        return None
    old_position = plan["layout"]["equation"]
    new_position = "upper_right" if old_position == "right" else "right"
    u, v = (vectors.point(plan["operands"][name]) for name in ("u", "v"))
    revision, revised_facts = vectors.validate(vectors.build(u, v, plan["approach"], new_position,
                                                            version=plan["version"]))
    if facts != revised_facts or plan["beats"] != revision["beats"] or plan["objects"] != revision["objects"]:
        raise ManimGPTError("The layout revision changed the scene's math, beats, or objects.")
    return revision, finding, {"field": "layout.equation", "before": old_position, "after": new_position}


def _finding_key(issue):
    return issue["kind"], tuple(issue.get("objects", ())), issue.get("step")


def verify_revision(before, after, finding):
    target = _finding_key(finding)
    remaining = [_finding_key(issue) for issue in after["issues"] if _finding_key(issue) == target]
    old_serious = {_finding_key(issue) for issue in before["issues"] if issue["severity"] == "high"}
    new_serious = [_finding_key(issue) for issue in after["issues"] if issue["severity"] == "high"
                   and _finding_key(issue) not in old_serious]
    index = after.get("comparison_frame")
    matching_frame = (index is not None and index < len(after["frames"])
                      and abs(after["frames"][index]["timestamp_s"] - finding["timestamp_s"]) <= 1 / 12)
    verified = (after["coverage"] == "checked" and not after.get("error")
                and not remaining and not new_serious and matching_frame
                and not any(issue["kind"] in {"math_endpoint", "math_label"} for issue in after["issues"]))
    return {"verified": verified, "target_remaining": bool(remaining), "new_serious": new_serious,
            "matching_frame": matching_frame,
            "unresolved": [issue["id"] for issue in after["issues"]]}


def prepare_vector_repair(project, draft, before_run, report, issues):
    generation = read_json(draft / "generation.json")
    spec = generation.get("manim_ir") or {}
    if spec.get("family") != vectors.FAMILY or not report.get("video_sha256"):
        return None
    expected_source = vectors.compile_source(spec)[0]
    before_hash = sha256(expected_source.encode()).hexdigest()
    source = (draft / "scene.py").read_text(encoding="utf-8")
    if (source != expected_source or report.get("source_sha256") != before_hash
            or report.get("visual_review", {}).get("coverage") != "checked"):
        return None
    candidate = repair_candidate(spec, issues)
    if candidate is None:
        return None

    revision, finding, patch = candidate
    source, source_map = vectors.compile_source(revision)
    digest = sha256(source.encode()).hexdigest()
    run = run_directory(project, "generate")
    write_text(run / "scene.py", source)
    write_json(run / "storyboard.json", {"plan": revision, "source_map": source_map})
    repair = {"before": before_run.name, "issue": finding["id"], "family": vectors.FAMILY,
              "role": "label_equation", "kind": finding["kind"], "offset": patch["after"]}
    write_json(run / "generation.json", {**generation, "manim_ir": revision, "source_sha256": digest,
               "checks": inspect_source(source, "scene.py") | {"source_file": str(run / "scene.py")},
               "decision": generation["decision"] | {"ir": revision},
               "source_map": source_map, "review_required": True, "visual_repair": repair})
    return run, digest


def _frame_evidence(run, review, index):
    frames = review.get("frames", [])
    if type(index) is not int or not 0 <= index < len(frames):
        return None
    frame = frames[index]
    path = Path(frame.get("path") or "").resolve()
    if not path.is_relative_to(run.resolve()) or not path.is_file():
        return None
    return frame | {"sha256": video_digest(path)}


def revision_evidence(project, before_run, before, after_run, after):
    """Recompute proof from the exact compiler plans, renders and evidence images."""
    before_run, after_run = before_run.resolve(), after_run.resolve()
    before_draft, original = _source_run(project, before)
    after_draft, revised = _source_run(project, after)
    before_review, after_review = before["visual_review"], after["visual_review"]
    repair = after["visual_repair"]
    target = [issue for issue in before_review["issues"] if issue["id"] == repair["issue"]]
    spec = read_json(before_draft / "generation.json").get("manim_ir")
    candidate = repair_candidate(spec, target)
    if candidate is None:
        raise ManimGPTError("No measured vector layout finding matches this correction.")
    plan, finding, patch = candidate
    if (vectors.compile_source(spec)[0] != original or vectors.compile_source(plan)[0] != revised
            or read_json(after_draft / "generation.json").get("manim_ir") != plan
            or repair["offset"] != patch["after"]):
        raise ManimGPTError("The correction must match the compiler's equation placement change.")
    comparison = verify_revision(before_review, after_review, finding)
    old_frame = _frame_evidence(before_run, before_review, finding["frame"])
    new_frame = _frame_evidence(after_run, after_review, after_review.get("comparison_frame"))
    verified = (comparison["verified"] and old_frame is not None and new_frame is not None
                and before.get("render_settings") == after.get("render_settings")
                and before.get("video_sha256") and after.get("video_sha256")
                and old_frame["step"] == new_frame["step"] == finding["step"])
    return {"status": "verified" if verified else "unresolved", "patch": patch, "finding": finding,
            "checks": comparison,
            "before": {"source_sha256": before["source_sha256"], "video_sha256": before.get("video_sha256"),
                       "run": str(before_run), "frame": old_frame},
            "after": {"source_sha256": after["source_sha256"], "video_sha256": after.get("video_sha256"),
                      "run": str(after_run), "frame": new_frame},
            "generation_run": str(after_draft)}


def repair_vector_preview(project: Path, draft: Path, initial: dict) -> dict | None:
    """Rerender one compiler-emitted layout correction after a measured finding."""
    from manimgpt.studio import render_approved

    if not initial["passed"]:
        return None
    before_run = Path(initial["run"])
    report = read_json(before_run / "report.json")
    if report.get("quality") != "layout":
        return None
    prepared = prepare_vector_repair(project, draft, before_run, report, initial["visual_review"]["issues"])
    if prepared is None:
        return None
    run, digest = prepared
    corrected = render_approved(project, run, digest, "VectorAdditionScene", quality="layout", reuse_checked=False)
    return corrected["storyboard_repair"]
