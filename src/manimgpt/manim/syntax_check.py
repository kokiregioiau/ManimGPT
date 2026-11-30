import ast

SCENE_BASES = {"Scene", "MovingCameraScene", "ThreeDScene", "ZoomedScene", "VectorScene", "LinearTransformationScene"}


def inspect_source(source: str, filename: str = "<generated>") -> dict:
    result = {"syntax_valid": False, "manim_import_declared": False, "scene_classes": [], "error": None}
    try:
        tree = ast.parse(source, filename=filename)
        # ast.parse alone accepts invalid constructs such as top-level return.
        compile(tree, filename, "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as exc:
        result["error"] = str(exc)
        return result

    result["syntax_valid"] = True
    modules = set()
    bases = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "manim":
                    modules.add(alias.asname or alias.name)
        if isinstance(node, ast.ImportFrom) and node.module == "manim" and node.level == 0:
            result["manim_import_declared"] = True
            for alias in node.names:
                if alias.name == "*":
                    bases.update(SCENE_BASES)
                if alias.name in SCENE_BASES:
                    bases.add(alias.asname or alias.name)

    result["manim_import_declared"] |= bool(modules)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            (isinstance(base, ast.Name) and base.id in bases)
            or (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                and base.value.id in modules and base.attr in SCENE_BASES)
            for base in node.bases
        ) and any(isinstance(method, ast.FunctionDef) and method.name == "construct" for method in node.body):
            result["scene_classes"].append(node.name)
    return result
