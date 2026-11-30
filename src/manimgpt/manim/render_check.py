"""Identify unavailable direct imports without executing scene source."""

import ast
import sys
import sysconfig
from importlib.machinery import PathFinder


def render_issues(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # The syntax checker reports this separately.
    issues = {}
    search_path = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    available = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.level:
            issues.setdefault("relative", f"Line {statement.lineno}: use absolute imports for standalone scenes.")
            continue
        if isinstance(statement, ast.Import):
            names = [item.name for item in statement.names]
        elif isinstance(statement, ast.ImportFrom) and statement.module:
            names = [statement.module]
        else:
            continue
        for name in names:
            root = name.split(".", 1)[0]
            if root in {"manimlib", "manim_imports_ext"}:
                issues.setdefault(root, f"Line {statement.lineno}: {root} targets ManimGL. "
                                      "Use Manim Community Edition and translate custom helpers before rendering.")
                continue
            if root not in available:
                available[root] = root in sys.stdlib_module_names or PathFinder.find_spec(root, search_path) is not None
            if not available[root]:
                hint = " Use Manim Axes.plot for graphs." if root == "matplotlib" else ""
                issues.setdefault(root, f"Line {statement.lineno}: {root} is unavailable in the renderer.{hint}")
    return list(issues.values())
