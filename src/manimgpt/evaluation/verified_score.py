"""Independent assertions about source emitted for the frozen scene challenge."""

import ast
import json
import math
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from manimgpt.config import ManimGPTError
from manimgpt.evaluation.suite import read_suite


def _path(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_path(node.value)}.{node.attr}"
    return ""


def check_scene(source: str, operation: str, facts: dict) -> bool:
    """Check the geometry and animation calls in the emitted source without executing it."""
    try:
        tree = ast.parse(source)
        body = next(method.body for item in tree.body if isinstance(item, ast.ClassDef)
                    for method in item.body if isinstance(method, ast.FunctionDef) and method.name == "construct")
        assigned = {item.targets[0].id: item.value for item in body if isinstance(item, ast.Assign)
                    and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name)}
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        plays = [node for node in calls if _path(node.func) == "self.play"]

        def animated(name, *args):
            return any(_path(call.func) == name and tuple(map(_path, call.args)) == args
                       for play in plays for call in play.args if isinstance(call, ast.Call))

        def point(call, coordinates):
            return (_path(call.func) == "axes.c2p"
                    and tuple(map(ast.literal_eval, call.args)) == tuple(float(Fraction(x)) for x in coordinates))

        if operation == "stationary_power":
            plot = assigned["curve"]
            product = plot.args[0].body
            coefficient, power = product.left, product.right
            x_range = next(kw.value for kw in plot.keywords if kw.arg == "x_range")
            return (_path(plot.func) == "axes.plot" and isinstance(product.op, ast.Mult)
                    and isinstance(coefficient.op, ast.Div) and isinstance(power.op, ast.Pow)
                    and Fraction(ast.literal_eval(coefficient.left), ast.literal_eval(coefficient.right))
                    == Fraction(facts["coefficient"]) and _path(power.left) == "x"
                    and ast.literal_eval(power.right) == facts["exponent"]
                    and ast.literal_eval(x_range) == [float(Fraction(x)) for x in facts["interval"]]
                    and point(assigned["marker"].args[0], facts["stationary_point"])
                    and animated("Create", "curve") and animated("FadeIn", "marker"))
        if operation == "reflect_point":
            mirror = assigned["mirror"].func.value
            steps = [action for play in plays for action in play.args if isinstance(action, ast.Call)]
            return (_path(mirror.func) == f"axes.{facts['axis']}_axis.copy"
                    and point(assigned["point"].args[0], facts["point"])
                    and animated("Create", "mirror") and animated("FadeIn", "point")
                    and any(_path(action.func) == "point.animate.move_to" and point(action.args[0], facts["result"])
                            for action in steps))
        if operation == "factor_difference":
            difference = ast.literal_eval(assigned["expression"].args[0])
            factors = [int(ast.literal_eval(assigned[name].args[0])[2:-1]) for name in ("left", "right")]
            group = assigned["factors"].func.value
            formulas = {f"x² − {facts['a']}²", f"x^2 - {facts['a']}^2"}
            return (difference in formulas and sorted(factors) == sorted(facts["factors"])
                    and sum(factors) == 0 and factors[0] * factors[1] == facts["constant"]
                    and _path(group.func) == "VGroup" and list(map(_path, group.args)) == ["left", "right"]
                    and animated("Write", "expression") and animated("ReplacementTransform", "expression", "factors"))
        if operation == "increment_integer":
            counter = assigned["counter"]
            return (_path(counter.func) == "Integer" and ast.literal_eval(counter.args[0]) == facts["start"]
                    and all(kw.arg != "mob_class" or _path(kw.value) in {"Text", "MathTex"} for kw in counter.keywords)
                    and animated("Write", "counter")
                    and any(_path(action.func) == "ChangeDecimalToValue" and _path(action.args[0]) == "counter"
                            and ast.literal_eval(action.args[1]) == facts["end"]
                            for play in plays for action in play.args if isinstance(action, ast.Call))
                    and _path(body[-1].value.func) == "self.wait"
                    and ast.literal_eval(body[-1].value.args[0]) == facts["hold_seconds"])
    except (AttributeError, IndexError, KeyError, StopIteration, SyntaxError, TypeError, ValueError, ZeroDivisionError):
        return False
    return False


def _paired_rules_and_model(rules: dict, model: dict) -> dict | None:
    good = {"correct_scene", "correct_decline"}
    differences = []
    for group, rule_rows in rules["groups"].items():
        model_rows = model["groups"].get(group, {})
        if model_rows.keys() == rule_rows.keys():
            differences.append(sum((model_rows[key] in good) - (label in good)
                                   for key, label in rule_rows.items()) / len(rule_rows))
    if not differences:
        return None
    rng = random.Random(42)
    resamples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(2000))
    return {"complete_groups": len(differences), "model_minus_rules": sum(differences) / len(differences),
            "interval_95": [resamples[50], resamples[1949]]}


def score_verified_run(run: Path, suite_path: Path) -> dict:
    suite, digest = read_suite(suite_path)
    report = json.loads((run / "benchmark.json").read_bytes())
    if report["suite_sha256"] != digest:
        raise ManimGPTError("Benchmark report and review suite do not match")
    cases = {case["id"]: case for case in suite["cases"]}
    results, paired = {}, {}
    for model in report["runs"]:
        directory = run / model["model"]
        for variant in model["variants"]:
            counts = Counter()
            groups = {}
            timings = []
            memory = []
            name = variant["variant"]
            for row in variant["cases"]:
                case = cases[row["id"]]
                expected = case["expected"]
                actual = row.get("decision", {})
                path = directory / f"{name}-{row['id']}.py"
                timings.append(row["seconds"])
                measurements = [row.get("inference", {})] + [item["timing"] for item in actual.get("attempts", [])]
                memory.extend((item.get("memory") or {}).get("peak_backend_working_set_bytes", 0) for item in measurements)
                if not actual:
                    result = "needs_source_review" if row["static_pass"] else "structure_failed"
                elif expected["status"] == "verified":
                    if actual["status"] != "verified":
                        result = "missed_supported"
                    elif (row["static_pass"] and actual["operation"] == expected["operation"]
                          and all(actual["facts"].get(key) == value for key, value in expected["facts"].items())
                          and path.is_file() and check_scene(path.read_text(encoding="utf-8"),
                                                            expected["operation"], expected["facts"])):
                        result = "correct_scene"
                    else:
                        result = "incorrect_acceptance"
                elif actual["status"] == "verified":
                    result = "incorrect_acceptance"
                elif actual["status"] == expected["status"] and not path.exists():
                    result = "correct_decline"
                else:
                    result = "incorrect_decline"
                counts[result] += 1
                groups.setdefault(case["group"], {})[row["id"]] = result
            results[f"{model['model']}/{name}"] = {
                "completed": len(variant["cases"]), "outcomes": dict(counts), "groups": groups,
                "median_seconds": median(timings) if timings else None,
                "p95_seconds": sorted(timings)[math.ceil(0.95 * len(timings)) - 1] if timings else None,
                "peak_backend_bytes": max(memory, default=0),
                "passes_gate": (len(variant["cases"]) == len(cases) and counts["correct_scene"] >= 44
                                and counts["correct_decline"] == 16 and not counts["incorrect_acceptance"]),
            }
        rules = results.get(f"{model['model']}/verified")
        planner = results.get(f"{model['model']}/verified-model")
        if rules and planner:
            paired[model["model"]] = _paired_rules_and_model(rules, planner)
    return {"suite_sha256": digest, "benchmark": str(run), "results": results, "paired": paired}
