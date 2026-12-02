"""One evidence-driven layout revision for a compiler-owned vector preview."""

import json
from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.manim import vector_storyboard as vectors
from manimgpt.manim.syntax_check import inspect_source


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
                and not remaining and not new_serious and matching_frame)
    return {"verified": verified, "target_remaining": bool(remaining), "new_serious": new_serious,
            "matching_frame": matching_frame,
            "unresolved": [issue["id"] for issue in after["issues"]]}


def repair_vector_preview(project: Path, draft: Path, initial: dict) -> dict | None:
    """Rerender one compiler-emitted layout correction after a measured finding."""
    from manimgpt.studio import render_approved

    generation = json.loads((draft / "generation.json").read_bytes())
    spec = generation.get("manim_ir") or {}
    if spec.get("family") != vectors.FAMILY or not initial["passed"]:
        return None
    expected_source = vectors.compile_source(spec)[0]
    before_hash = sha256(expected_source.encode()).hexdigest()
    source = (draft / "scene.py").read_text(encoding="utf-8")
    report = json.loads((Path(initial["run"]) / "report.json").read_bytes())
    if (source != expected_source or report.get("source_sha256") != before_hash
            or report.get("quality") != "layout"):
        return None
    before = initial["visual_review"]
    candidate = repair_candidate(spec, before["issues"])
    if candidate is None:
        return None

    revision, finding, patch = candidate
    source, source_map = vectors.compile_source(revision)
    digest = sha256(source.encode()).hexdigest()
    run = run_directory(project, "generate")
    write_text(run / "scene.py", source)
    write_json(run / "storyboard.json", {"plan": revision, "source_map": source_map})
    write_json(run / "generation.json", {**generation, "manim_ir": revision, "source_sha256": digest,
               "checks": inspect_source(source, "scene.py") | {"source_file": str(run / "scene.py")},
               "decision": generation["decision"] | {"ir": revision},
               "source_map": source_map, "review_required": True})
    corrected = render_approved(project, run, digest, "VectorAdditionScene", quality="layout", reuse_checked=False,
                                comparison_at=finding["timestamp_s"])
    after = corrected["visual_review"]
    comparison = verify_revision(before, after, finding)
    after_report = json.loads((Path(corrected["run"]) / "report.json").read_bytes())
    evidence = {"status": "verified" if corrected["passed"] and comparison["verified"] else "unresolved",
                "patch": patch, "finding": finding, "checks": comparison,
                "before": {"source_sha256": before_hash, "video_sha256": report.get("video_sha256"),
                           "run": initial["run"], "frame": before["frames"][finding["frame"]]},
                "after": {"source_sha256": digest, "video_sha256": after_report.get("video_sha256"),
                          "run": corrected["run"], "frame": (
                              after["frames"][after["comparison_frame"]]
                              if after.get("comparison_frame") is not None else None)},
                "generation_run": str(run)}
    write_json(Path(corrected["run"]) / "storyboard-repair.json", evidence)
    return evidence
