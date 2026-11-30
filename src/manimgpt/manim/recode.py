"""Bounded source edits for Studio. Inspect and rewrite text without executing it."""

import ast
from collections import Counter
from dataclasses import replace
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
from textwrap import dedent, indent
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim.generator import extract_source, generation_passed, reached_token_limit
from manimgpt.manim.knowledge import prompt_guidance, techniques_for
from manimgpt.manim.render_check import render_issues
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.models.inference import complete
from manimgpt.models.loader import Settings, load_backend
from manimgpt.models.registry import registry

MAX_SOURCE_BYTES = 30_000
MAX_LINES = 2000
MAX_SELECTION = 80
METHODS = {"fix", "rewrite", "check"}
MOBJECTS = {"Arrow", "Circle", "Dot", "Line", "MathTex", "Polygon", "Rectangle", "Square", "Tex", "Text", "Triangle", "VGroup"}
MOTIONS = {"move_to", "shift", "scale", "rotate"}


def _plain_import(node, source_lines, used_names):
    if isinstance(node, ast.Import) and len(node.names) == 1:
        item = node.names[0]
        module, names = item.name, [item.asname or item.name.split(".")[0]]
    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
        module, names = node.module, [item.asname or item.name for item in node.names]
    else:
        return False
    if module.split(".")[0] != "matplotlib" or "*" in names or used_names.intersection(names):
        return False
    line = source_lines[node.lineno - 1]
    remainder = line.encode("utf-8")[node.end_col_offset:].strip()
    return (node.lineno == node.end_lineno and node.col_offset == 0
            and (not remainder or remainder.startswith(b"#")))


def _mobject_names(tree, method):
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "manim" and not node.level:
            for item in node.names:
                if item.name == "*":
                    imported.update(MOBJECTS)
                elif item.name in MOBJECTS:
                    imported.add(item.asname or item.name)
    rebound = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    rebound.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef)))
    rebound.update(node.arg for node in ast.walk(method) if isinstance(node, ast.arg))
    for node in tree.body:
        if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom) and node.module != "manim":
            rebound.update(item.asname or item.name.split(".")[0] for item in node.names)
    imported.difference_update(rebound)
    counts = Counter(node.id for node in ast.walk(method) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    collected = {}
    for node in method.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and counts[node.targets[0].id] == 1 and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id in imported):
            collected[node.targets[0].id] = node.lineno
    return collected


def _method_calls(method):
    pending = list(method.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        pending.extend(ast.iter_child_nodes(node))


def compatibility_edits(source: str) -> tuple[str, list[str]]:
    """Fix two unambiguous common draft errors. Keep every other source line."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source, []
    lines = source.splitlines(keepends=True)
    used_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    edits = []
    if not used_names.intersection({"eval", "exec", "globals", "locals", "__import__"}):
        for node in tree.body:
            if _plain_import(node, lines, used_names):
                edits.append((node.lineno - 1, 0, "", f"Line {node.lineno}: removed unused matplotlib import."))
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef) or method.name != "construct":
                continue
            names = _mobject_names(tree, method)
            for call in _method_calls(method):
                func = call.func
                if not (isinstance(func, ast.Attribute) and func.attr == "play"
                        and isinstance(func.value, ast.Name) and func.value.id == "self"):
                    continue
                for argument in call.args:
                    action = argument.func if isinstance(argument, ast.Call) else None
                    if (isinstance(action, ast.Attribute) and action.attr in MOTIONS and isinstance(action.value, ast.Name)
                            and names.get(action.value.id, call.lineno) < call.lineno):
                        node = action.value
                        edits.append((node.end_lineno - 1, node.end_col_offset, ".animate",
                                      f"Line {call.lineno}: animate {node.id}.{action.attr} inside self.play."))
    for line, col, text, _ in sorted(edits, reverse=True):
        if text:
            encoded = lines[line].encode("utf-8")
            lines[line] = (encoded[:col] + text.encode() + encoded[col:]).decode("utf-8")
        else:
            lines[line] = ""
    return "".join(lines), [note for _, _, _, note in sorted(edits)]


def _selection(source: str, start: int | None, end: int | None) -> tuple[list[str], str]:
    lines = source.splitlines(keepends=True)
    if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
        raise ManimGPTError(f"Enter a valid inclusive line range between 1 and {len(lines)}.")
    if end - start + 1 > MAX_SELECTION:
        raise ManimGPTError(f"Select at most {MAX_SELECTION} lines for model rewriting.")
    section = "".join(lines[start - 1:end])
    if not section.strip():
        raise ManimGPTError("Select a block that contains Python source.")
    return lines, section


def _single_assignment(replacement: str, section: str) -> str:
    """Recover an edit to one assignment when the model echoes surrounding source."""
    if len(section.splitlines()) != 1:
        return replacement

    def target(node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id
        return None

    try:
        original = ast.parse(dedent(section)).body
    except SyntaxError:
        return replacement
    name = target(original[0]) if len(original) == 1 else None
    if name is None:
        return replacement
    edited = dedent(replacement)
    try:
        candidates = [line for line in ast.parse(edited).body if target(line) == name]
    except SyntaxError as exc:
        raise ManimGPTError(f"The model returned invalid Python for {name}. Try one explicit edit.") from exc
    if len(candidates) != 1:
        raise ManimGPTError(f"The model did not return a unique replacement for {name}. Try one explicit edit.")
    return ast.get_source_segment(edited, candidates[0]) + "\n"


def _rewrite(project, run, source, instruction, start, end, model_name, on_fragment, budget):
    lines, section = _selection(source, start, end)
    settings = Settings(**load_config(project, "inference")).for_budget(budget)
    settings = replace(settings, context_tokens=max(4096, settings.context_tokens),
                       max_tokens=max(768, settings.max_tokens))
    policy = MemoryPolicy(**load_config(project, "memory"))
    default, models = registry(project)
    model = models[model_name or default]
    label = f"lines {start}-{end}"
    from manimgpt.manim.visual_workflow import repair_guidance

    techniques = techniques_for(instruction)
    rules, learned = repair_guidance(project, instruction, techniques, source=section)
    guidance = prompt_guidance(techniques) + learned
    messages = [
        {"role": "system", "content": f"Edit only the marked region of Manim Community Edition {settings.manim_version} Python. "
         "Return only the replacement Python, in a single fenced python block. Preserve names used elsewhere, "
         "relative indentation, and the requested mathematics. Use MathTex raw strings for equations. "
         "Do not repeat context or add imports unless selected."
         + guidance},
        {"role": "user", "content": f"Change: {instruction}\n"
         f"Context before: {''.join(lines[max(0, start - 7):start - 1])}\n"
         f"Selected {label}:\n{section}\nContext after: {''.join(lines[end:end + 6])}"},
    ]
    with load_backend(project, model, settings, policy, run) as backend:
        backend.report.update(variant="recode")
        reply, timing = complete(backend, messages, "rewrite-selection", on_fragment=on_fragment, fit_context=True)
    write_text(run / "scene.raw.txt", reply)
    if reached_token_limit(timing):
        raise ManimGPTError("The rewrite reached its token budget. Choose Long or rewrite a smaller block.")
    replacement = _single_assignment(extract_source(reply), section)
    if not replacement.strip():
        raise ManimGPTError("The model returned an empty replacement.")
    common_indent = next((line[:len(line) - len(line.lstrip(" \t"))]
                          for line in section.splitlines() if line.strip()), "")
    replacement = indent(dedent(replacement), common_indent)
    return "".join(lines[:start - 1]) + replacement + "".join(lines[end:]), timing, model.name, rules


def recode_scene(project: Path, source: str, method: str = "fix", instruction: str = "",
                 start: int | None = None, end: int | None = None, model_name: str | None = None,
                 on_fragment=None, on_run=None, *, visual_parent=None, budget="standard") -> dict:
    if method not in METHODS:
        raise ManimGPTError("Choose compatibility fixes, selected rewrite, or check source.")
    if not source.strip() or len(source.encode("utf-8")) > MAX_SOURCE_BYTES or len(source.splitlines()) > MAX_LINES:
        raise ManimGPTError(f"Provide one Python scene up to {MAX_SOURCE_BYTES:,} UTF-8 bytes and {MAX_LINES:,} lines.")
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    if not source.endswith("\n"):
        source += "\n"
    instruction = instruction.strip()
    if method == "rewrite" and not 0 < len(instruction) <= 1200:
        raise ManimGPTError("Enter a rewrite instruction of up to 1,200 characters.")
    run = run_directory(project, "generate")
    started = perf_counter()
    if on_run is not None:
        on_run(run)
    write_text(run / "original.py", source)
    rewritten, timing, model, notes, rules = source, {}, None, [], []
    if method == "fix":
        rewritten, notes = compatibility_edits(source)
    if method == "rewrite":
        rewritten, timing, model, rules = _rewrite(project, run, source, instruction, start, end, model_name,
                                                   on_fragment, budget)
        notes = [f"Model rewrote lines {start}-{end}. Review the replacement and its assumptions."]
    target = run / "scene.py"
    checks = inspect_source(rewritten, target.name) | {"source_file": str(target)}
    issues = render_issues(rewritten)
    diff = "".join(unified_diff(source.splitlines(keepends=True), rewritten.splitlines(keepends=True),
                                fromfile="original.py", tofile="scene.py"))
    write_text(target, rewritten)
    write_text(run / "changes.diff", diff)
    result = {"variant": "recode", "prompt": instruction or ("Recode scene" if method == "fix" else "Check scene source"),
              "model": model, "inference": timing, "checks": checks, "render_issues": issues, "visual_rules": rules,
              "budget": budget,
              "wall_seconds": perf_counter() - started, "review_required": True, "token_limit_reached": False,
              "recode": {"method": method, "notes": notes, "changed": bool(diff), "start": start, "end": end},
              "source_sha256": sha256(rewritten.encode()).hexdigest(),
              "passed": generation_passed(checks, False) and not issues}
    if visual_parent:
        result.update(visual_parent)
    write_json(run / "generation.json", result)
    return result | {"run": str(run)}
