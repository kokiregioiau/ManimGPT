"""Durable approval, repair provenance and confirmed layout preferences."""

import ast
from copy import deepcopy
import json
import os
import re
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile, which
from threading import Lock

from manimgpt.config import ManimGPTError, write_json, write_text


FAMILY_TECHNIQUES = {"secant_limit": "secant-tangent", "linear_grid": "linear-grid",
                     "riemann_sum": "riemann", "discrete_convolution": "convolution"}
CAPTION_RULE = ("caption", "shared_slot", "label_overlap")
CAPTION_ADVICE = "For a shared caption position, use Succession(FadeOut(old), FadeIn(new))."
ANCHORS = {
    CAPTION_RULE: "serial_fade",
    ("discrete_convolution", "label_kernel", "guide_overlap"): 0.0,
    ("discrete_convolution", "label_kernel", "clipping"): 0.0,
    ("discrete_convolution", "label_result", "clipping"): 0.3,
    ("discrete_convolution", "label_result", "small_text"): "wrap",
    ("riemann_sum", "label_result", "small_text"): "wrap",
    ("secant_limit", "label_result", "clipping"): 0.25,
    ("linear_grid", "label_result", "clipping"): 0.25,
    ("riemann_sum", "label_result", "clipping"): 0.25,
}
_lock = Lock()


def read_json(path):
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def memory_path(project):
    return project / "runs" / "visual-repairs.json"


def memory_items(project):
    items = read_json(memory_path(project)).get("items", [])
    return [item for item in items if isinstance(item, dict)
            and {"id", "family", "role", "kind", "offset", "enabled"}.issubset(item)] if isinstance(items, list) else []


def set_rule_enabled(project, rule_id, enabled):
    if type(enabled) is not bool:
        raise ManimGPTError("Choose whether the rule is enabled.")
    with _lock:
        rules = memory_items(project)
        rule = next((item for item in rules if item["id"] == rule_id), None)
        if rule is None:
            raise ManimGPTError("Unknown visual repair rule.")
        rule["enabled"] = enabled
        write_json(memory_path(project), {"version": 1, "items": rules})
        return rule


def rules_for(project, family, role=None):
    return [item for item in reversed(memory_items(project))
            if item["family"] == family and item["enabled"] and (role is None or item["role"] == role)][:2]


def learned_layout(project, family):
    rules = rules_for(project, family)
    layout = {}
    for rule in rules:
        layout.setdefault(rule["role"], rule["offset"])
    return layout, rules


def repair_guidance(project, instruction, techniques, *, source=""):
    cards = {card["id"] for card in techniques}
    words = (instruction + " " + source).casefold()
    aliases = {"label_kernel": "kernel label", "label_result": "result label"}
    rules = [rule for family, technique in FAMILY_TECHNIQUES.items() if technique in cards
             for rule in rules_for(project, family)
             if rule["role"] in words or aliases.get(rule["role"], rule["role"]) in words]
    if re.search(r"\bcaptions?\b", words):
        rules.extend(rules_for(project, CAPTION_RULE[0], CAPTION_RULE[1]))
    advice = {"label_kernel": "Keep the kernel label below the kernel row and outside the overlap guides.",
              "label_result": "Keep the result label within the frame with a readable bottom margin."}
    return rules[:2], "".join("\n" + (
        "Wrap the result label across two lines and keep a readable size." if rule["offset"] == "wrap"
        else CAPTION_ADVICE if rule["offset"] == "serial_fade" else advice[rule["role"]]) for rule in rules[:2])


def render_report(project, run_id):
    root = (project / "runs").resolve()
    run = (root / run_id).resolve()
    if run.parent != root or not run.name.startswith("render-"):
        raise ManimGPTError("Choose a Studio render.")
    report = read_json(run / "report.json")
    if not report:
        raise ManimGPTError("The render report is unavailable.")
    return run, report


def report_video(run, report):
    cases = report.get("worker", {}).get("cases", [])
    if report.get("worker", {}).get("error") or not cases or cases[0]["status"] != "passed":
        raise ManimGPTError("A successful render is required.")
    video = Path(cases[0]["video"]).resolve()
    if not video.is_relative_to(run) or not video.is_file():
        raise ManimGPTError("The rendered video is unavailable.")
    if report.get("video_sha256") != video_digest(video):
        raise ManimGPTError("The reviewed video changed. Render it again.")
    return video


def video_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def release_status(report):
    if report.get("quality") != "720p":
        return "draft"
    if report.get("manual_visual_approval"):
        return "reviewed"
    return "checked" if report.get("visual_review", {}).get("status") == "passed" else "draft"


def checked_cache_key(digest, scene_class, settings, audit_version):
    fonts = []
    for variable, folder in (("WINDIR", "Fonts"), ("LOCALAPPDATA", "Microsoft/Windows/Fonts")):
        root = os.environ.get(variable)
        if root:
            for font in sorted((Path(root) / folder).glob("*")):
                try:
                    stat = font.stat()
                except OSError:
                    continue
                if font.is_file():
                    fonts.append((font.name, stat.st_size, stat.st_mtime_ns))
    dependencies = [version(name) for name in ("manim", "manimpango", "pycairo", "av", "numpy", "pillow")]
    tex_tools = []
    for name in ("latex", "dvisvgm"):
        path = which(name)
        if path:
            try:
                tex_tools.append((path, Path(path).stat().st_mtime_ns))
            except OSError:
                continue
    key = [digest, scene_class, settings, "cairo", dependencies, fonts, audit_version, tex_tools]
    return sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def reuse_checked_worker(project, run, key):
    index = read_json(project / "runs" / ".visual-cache" / (key + ".json"))
    if not index:
        return None
    try:
        previous, report = render_report(project, index["render"])
        if release_status(report) != "checked" or report.get("cache_key") != key:
            return None
        original = report_video(previous, report)
        case = deepcopy(report["worker"]["cases"][0])
        frames = case["visual_review"]["frames"]
        originals = [Path(frame["path"]).resolve() for frame in frames]
        if any(not path.is_relative_to(previous) or not path.is_file() for path in originals):
            return None
    except (ManimGPTError, OSError, KeyError, TypeError):
        return None
    output = run / case["id"]
    output.mkdir()
    for source in [original, *originals]:
        copyfile(source, output / source.name)
    for frame, source in zip(frames, originals):
        frame["path"] = str(output / source.name)
    case["video"] = str(output / original.name)
    case["seconds"] = 0.0
    return {"cases": [case], "error": None, "reused_from": previous.name, "seconds": 0.0}


def remember_checked_worker(project, run, report):
    key = report.get("cache_key")
    if key and release_status(report) == "checked":
        write_json(project / "runs" / ".visual-cache" / (key + ".json"), {"render": run.name})


def finalize_render(project, run_id, reason, dismissed):
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000 or not isinstance(dismissed, list):
        raise ManimGPTError("Explain your manual review and identify any false findings.")
    with _lock:
        run, report = render_report(project, run_id)
        if report.get("quality") != "720p":
            raise ManimGPTError("Review the final 720p file.")
        report_video(run, report)
        severe = [item["id"] for item in report.get("visual_review", {}).get("issues", [])
                  if item["severity"] == "high"]
        if any(issue not in dismissed for issue in severe):
            raise ManimGPTError("Resolve or explicitly dismiss each serious finding after reviewing the clip.")
        report["manual_visual_approval"] = {"reason": reason.strip(), "dismissed": severe,
                                            "video_sha256": report["video_sha256"]}
        report["release_status"] = release_status(report)
        write_json(run / "report.json", report)
        return {"release_status": report["release_status"]}


def _source_run(project, report):
    path = Path(report["generation"]).resolve()
    if path.parent != (project / "runs").resolve() or not path.name.startswith("generate-"):
        raise ManimGPTError("The source generation is unavailable.")
    source = (path / "scene.py").read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != report["source_sha256"]:
        raise ManimGPTError("The original source changed. Render the current version first.")
    return path, source


def _selection(source, role):
    names = {"label_kernel": {"kernel_label"}, "label_result": {"summary", "caption", "final", "exact", "after"}}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names.get(role, {role}) for target in node.targets
        ):
            return [node.lineno, node.end_lineno]
    return []


def _caption_swap(source, labels):
    """Serialize just the two known caption animations in an approved source."""
    if len(labels) != 2 or len(set(labels)) != 2:
        return None
    tree = ast.parse(source)
    imported = {item.name for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module == "manim" and not node.level
                for item in node.names if item.asname is None}
    if "*" not in imported and not {"FadeIn", "FadeOut", "Succession"}.issubset(imported):
        return None
    definition = {}
    counts = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            counts[node.id] = counts.get(node.id, 0) + 1
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {"Succession", "FadeIn", "FadeOut"}:
            return None
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        call = node.value
        while isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            call = call.func.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in {"Text", "MathTex", "Tex"}
                and call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value in labels):
            definition[node.targets[0].id] = call.args[0].value
    if any(name in counts for name in ("Succession", "FadeIn", "FadeOut")):
        return None
    lines = source.encode().splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    candidates = []
    original = b"".join(lines)
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "play"
                or not isinstance(node.func.value, ast.Name) or node.func.value.id != "self"):
            continue
        for first, second in zip(node.args, node.args[1:]):
            pair = (first, second)
            if not all(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and len(call.args) == 1
                       and isinstance(call.args[0], ast.Name) and counts.get(call.args[0].id) == 1 for call in pair):
                continue
            by_name = {call.func.id: call for call in pair}
            if set(by_name) != {"FadeOut", "FadeIn"} or {definition.get(call.args[0].id) for call in pair} != set(labels):
                continue
            start = offsets[first.lineno - 1] + first.col_offset
            end = offsets[second.end_lineno - 1] + second.end_col_offset
            first_end = offsets[first.end_lineno - 1] + first.end_col_offset
            second_start = offsets[second.lineno - 1] + second.col_offset
            if original[first_end:second_start].strip() != b",":
                continue
            args = [ast.get_source_segment(source, by_name[name]) for name in ("FadeOut", "FadeIn")]
            replacement = f"Succession({args[0]}, {args[1]})".encode()
            candidates.append((original[:start] + replacement + original[end:]).decode())
    return candidates[0] if len(candidates) == 1 else None


def prepare_repair(project, run_id, issue_id):
    from manimgpt.evaluation.benchmark import run_directory
    from manimgpt.manim.verified import emit_source

    run, report = render_report(project, run_id)
    source_run, source = _source_run(project, report)
    issue = next((item for item in report.get("visual_review", {}).get("issues", []) if item["id"] == issue_id), None)
    if issue is None:
        raise ManimGPTError("The finding is unavailable.")
    record = read_json(source_run / "generation.json")
    from manimgpt.manim import vector_storyboard

    if (record.get("manim_ir") or {}).get("family") == vector_storyboard.FAMILY:
        from manimgpt.manim.storyboard_repair import prepare_vector_repair

        prepared = prepare_vector_repair(project, source_run, run, report, [issue])
        if prepared is not None:
            return {"generation": prepared[0].name, "quality": report["quality"]}
    decision = record.get("decision") or {}
    role = next(iter(issue["objects"]), "")
    family = decision.get("operation")
    action = ANCHORS.get((family, role, issue["kind"]))
    provenance = {"before": run.name, "issue": issue_id, "family": family, "role": role,
                  "kind": issue["kind"], "offset": action}
    layout = record.get("layout", {}) | {role: action} if action is not None else {}
    patch = _caption_swap(source, issue.get("labels", [])) if issue["kind"] == "label_overlap" else None
    if (action is not None and decision and record.get("source_sha256") == report["source_sha256"]
            and source == emit_source(decision, layout=record.get("layout"))):
        patch = emit_source(decision, layout=layout)
    elif patch:
        provenance.update(family=CAPTION_RULE[0], role=CAPTION_RULE[1], offset="serial_fade")
    if patch and patch != source:
        from difflib import unified_diff
        from manimgpt.manim.syntax_check import inspect_source

        target = run_directory(project, "generate")
        write_text(target / "original.py", source)
        write_text(target / "scene.py", patch)
        diff = "".join(unified_diff(source.splitlines(keepends=True), patch.splitlines(keepends=True),
                                   fromfile="original.py", tofile="scene.py"))
        write_text(target / "changes.diff", diff)
        write_json(target / "generation.json", record | {
            "variant": "recode", "layout": layout or record.get("layout", {}), "visual_repair": provenance,
            "source_sha256": sha256(patch.encode()).hexdigest(), "checks": inspect_source(patch, "scene.py"),
            "recode": {"method": "layout", "notes": [issue["detail"]], "changed": True}})
        return {"generation": target.name}
    technique = FAMILY_TECHNIQUES.get(family, "scene").replace("-", " ")
    label = f"{technique} · {issue['step']} · {', '.join(issue['objects'])}"
    return {"source": source, "range": _selection(source, role), "instruction":
            f"Resolve the visual defect at {label}. {issue['detail']} Preserve the requested mathematics.",
            "repair": {"before": run.name, "issue": issue_id}}


def recode_parent(project, request, source):
    if not isinstance(request, dict):
        return None
    run, report = render_report(project, str(request.get("before", "")))
    source_run, original = _source_run(project, report)
    if source != original or not any(item["id"] == request.get("issue")
                                    for item in report.get("visual_review", {}).get("issues", [])):
        raise ManimGPTError("Start the visual repair again from the original finding and source.")
    prior = read_json(source_run / "generation.json")
    return {"decision": prior.get("decision"), "layout": prior.get("layout", {}),
            "visual_repair": {"before": run.name, "issue": request["issue"]}}


def confirm_repair(project, run_id):
    from manimgpt.manim import vector_storyboard

    with _lock:
        after_run, after = render_report(project, run_id)
        report_video(after_run, after)
        repair = after.get("visual_repair") or {}
        before_run, before = render_report(project, repair.get("before", ""))
        report_video(before_run, before)
        before_review = before.get("visual_review", {})
        after_review = after.get("visual_review", {})
        if before.get("render_settings") != after.get("render_settings"):
            raise ManimGPTError("Compare both renders at the same quality.")
        issue = next((item for item in before_review.get("issues", []) if item["id"] == repair.get("issue")), None)
        key = (repair.get("family"), repair.get("role"), repair.get("kind"))
        offset = ANCHORS.get(key)

        def signature(item):
            if item["kind"] == "label_overlap" and len(item.get("labels", [])) == 2:
                return item["kind"], tuple(sorted(item["labels"]))
            return (item["id"],)

        old = {signature(item) for item in before_review.get("issues", [])}
        new = {signature(item) for item in after_review.get("issues", []) if item["severity"] == "high"}
        covered = after_review.get("coverage") == "checked"
        if key == CAPTION_RULE:
            covered = False
            if (issue and issue["kind"] == "label_overlap"
                    and before_review.get("timeline", {}).get("complete")
                    and after_review.get("timeline", {}).get("complete")):
                _, original = _source_run(project, before)
                _, revised = _source_run(project, after)
                covered = _caption_swap(original, issue.get("labels", [])) == revised
        if key[0] == vector_storyboard.FAMILY and key[1] == "label_equation" and issue and key[2] == issue["kind"]:
            from manimgpt.manim.storyboard_repair import revision_evidence

            evidence = revision_evidence(project, before_run, before, after_run, after)
            covered = (evidence["status"] == "verified"
                       and evidence == read_json(after_run / "storyboard-repair.json"))
            if covered:
                offset = evidence["patch"]["after"]
        if (issue is None or not covered
                or signature(issue) in new or new - old or before["source_sha256"] == after["source_sha256"]
                or before["video_sha256"] == after["video_sha256"]):
            raise ManimGPTError("The rerender must resolve the finding without introducing a new serious defect.")
        if offset is None or offset != repair.get("offset"):
            raise ManimGPTError("This correction has no reusable layout rule.")
        rule = {"id": "/".join(key), "family": key[0], "role": key[1], "kind": key[2],
                "offset": offset, "enabled": True, "before": before_run.name, "after": after_run.name}
        if key[0] == vector_storyboard.FAMILY:
            rule["evidence"] = {label: {"source_sha256": evidence[label]["source_sha256"],
                                        "video_sha256": evidence[label]["video_sha256"],
                                        "frame_sha256": evidence[label]["frame"]["sha256"]}
                                for label in ("before", "after")}
        rules = [item for item in memory_items(project) if item["id"] != rule["id"]]
        write_json(memory_path(project), {"version": 1, "items": [*rules, rule]})
        return rule
