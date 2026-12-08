"""Identify known Manim compatibility issues without executing scene source."""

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


def pinned_api_issues(source: str) -> list[str]:
    """Flag verified bad keywords on direct NumberPlane calls in Manim CE 0.21."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names, modules = set(), set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == "manim")
        if isinstance(node, ast.ImportFrom) and node.module == "manim" and node.level == 0:
            names.update(alias.asname or ("NumberPlane" if alias.name == "*" else alias.name)
                         for alias in node.names if alias.name in {"*", "NumberPlane"})
    shadowed = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    shadowed.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
    shadowed.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    bad = {"grid_unit_size": "use the third item of x_range and y_range as the step",
           "grid_unit": "use the third item of x_range and y_range as the step",
           "shift": "call .shift(...) on the plane after construction"}
    issues = []
    for call in sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)), key=lambda node: node.lineno):
        function = call.func
        direct = isinstance(function, ast.Name) and function.id in names - shadowed
        qualified = (isinstance(function, ast.Attribute) and function.attr == "NumberPlane"
                     and isinstance(function.value, ast.Name) and function.value.id in modules - shadowed)
        if direct or qualified:
            issues.extend(f"Line {keyword.lineno}: NumberPlane has no {keyword.arg} keyword in Manim CE 0.21; "
                          f"{bad[keyword.arg]}." for keyword in call.keywords if keyword.arg in bad)
    return issues
