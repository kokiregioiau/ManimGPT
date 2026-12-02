"""Checked planar vector storyboards for Manim Community Edition."""

import re
from fractions import Fraction

from manimgpt.manim.latex import fraction_latex


FAMILY = "vector_addition"
VERSION = 2
APPROACHES = ("head_to_tail", "parallelogram", "two_routes")
LAYOUTS = {"right": (3.2, 0.0), "upper_right": (3.2, 1.8), "right_margin": (5.4, 0.0)}
ORIGIN = (Fraction(0), Fraction(0))
LIMIT = 8
NUMBER = r"[+-]?\d{1,3}(?:/\d{1,3})?"
PAIR = rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)"
OPERANDS = re.compile(rf"\bu\s*=\s*{PAIR}\s*,?\s*(?:and\s+)?v\s*=\s*{PAIR}", re.I)
ANSWER = re.compile(rf"\bu\s*\+\s*v\s*=\s*{PAIR}", re.I)
REQUEST = re.compile(r"\b(?:add(?:ition|ing)?|sum|u\s*\+\s*v)\b", re.I)
UNSUPPORTED = re.compile(r"\b(?:3d|three-dimensional|three vectors|cross product|dot product|"
                         r"subtract(?:ion)?|rotation|rotate|scale (?:u|v|both|each|the vectors?)|camera)\b", re.I)


def point(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("A planar vector needs two coordinates.")
    if any(not isinstance(value, str) or not re.fullmatch(NUMBER, value) for value in values):
        raise ValueError("Use integer or fraction coordinates.")
    coordinates = tuple(map(Fraction, values))
    if any(abs(value) > LIMIT for value in coordinates):
        raise ValueError(f"Use vector components between -{LIMIT} and {LIMIT}.")
    return coordinates


def add(u, v):
    return tuple(a + b for a, b in zip(u, v))


def _pair(values):
    return [str(value) for value in values]


def _latex(values):
    return r"\left(" + ",".join(fraction_latex(value) for value in values) + r"\right)"


def parse_operands(prompt):
    """Return None for unrelated requests and reject inconsistent vector requests."""
    if not REQUEST.search(prompt) or not re.search(r"\bvectors?\b|\bu\s*=", prompt, re.I):
        return None
    if len(prompt) > 4000 or UNSUPPORTED.search(prompt):
        raise ValueError("This storyboard supports addition of two planar vectors on a fixed grid.")
    match = OPERANDS.search(prompt)
    if match is None:
        return None
    u, v = point(match.groups()[:2]), point(match.groups()[2:])
    answer = ANSWER.search(prompt)
    if answer is not None and tuple(map(Fraction, answer.groups())) != add(u, v):
        raise ValueError("The stated result does not match the sum of the two vectors.")
    if re.search(r"\bu\s*\+\s*v\s*=", prompt, re.I) and answer is None:
        raise ValueError("Write the requested sum as a pair of integer or fraction coordinates.")
    return u, v


def requested_approach(prompt):
    selected = []
    if re.search(r"\bparallelogram\b", prompt, re.I):
        selected.append("parallelogram")
    if re.search(r"\b(?:commutativity|commutative|both orders|reverse(?: the)? order|two routes)\b", prompt, re.I):
        selected.append("two_routes")
    if re.search(r"\bhead[- ]to[- ]tail\b|tail meets the head", prompt, re.I):
        selected.append("head_to_tail")
    if len(selected) > 1:
        raise ValueError("Choose one visual approach for this storyboard.")
    return selected[0] if selected else None


def build(u, v, approach, layout="right", *, version=VERSION):
    if approach not in APPROACHES or layout not in LAYOUTS:
        raise ValueError("Unknown vector storyboard approach or equation position.")
    total = add(u, v)
    objects = {
        "grid": {"kind": "grid", "role": "reference"},
        "label_title": {"kind": "text", "role": "heading",
                        "text": {"head_to_tail": "Head to tail", "parallelogram": "Parallelogram",
                                 "two_routes": "Two routes, one sum"}[approach]},
        "label_equation": {"kind": "math", "role": "equation",
                           "text": _latex(u) + "+" + _latex(v) + "=" + _latex(total)},
    }

    def arrow(name, start, end, color, role, *, guide=False):
        kind = "point" if start == end else "guide" if guide else "arrow"
        objects[name] = {"kind": kind, "role": role, "start": _pair(start), "end": _pair(end), "color": color}

    arrow("u", ORIGIN, u, "BLUE", "first_operand")
    arrow("v", ORIGIN, v, "RED", "second_operand")
    arrow("result", ORIGIN, total, "GREEN", "sum")
    if approach == "parallelogram":
        arrow("v_guide", u, total, "RED", "second_operand_copy", guide=True)
        arrow("u_guide", v, total, "BLUE", "first_operand_copy", guide=True)
    else:
        arrow("v_copy", u, total, "RED", "second_operand_copy")
        if approach == "two_routes":
            arrow("u_copy", v, total, "BLUE", "first_operand_copy")

    beats = []
    visible = {"grid", "label_title"}

    def beat(name, purpose, operations, duration, hold=0.25):
        before = sorted(visible)
        for operation in operations:
            if operation["kind"] == "remove":
                visible.remove(operation["object"])
            else:
                visible.add(operation["object"])
        beats.append({"id": name, "purpose": purpose, "seconds": duration, "hold": hold,
                      "before": before, "after": sorted(visible), "operations": operations})

    def show(name):
        return {"kind": "show", "object": name}

    beat("operands", "Establish the two vectors on the same grid.", [show("u"), show("v")], 0.8)
    if approach == "parallelogram":
        beat("opposite_sides", "Show the two translated sides without moving the operands.",
             [show("u_guide"), show("v_guide")], 0.8)
    else:
        beat("first_route", "Move a copy of v to the tip of u.",
             [{"kind": "translate_copy", "object": "v_copy", "source": "v"}], 0.9)
    equation = {"kind": "reveal", "object": "label_equation"} if version >= 2 else show("label_equation")
    beat("sum", "Connect the common origin to the endpoint and explain the coordinate sum.",
         [show("result"), equation], 0.8, 1.0)
    if approach == "two_routes":
        beat("reverse_route", "Reverse the order while keeping the resultant fixed.",
             [{"kind": "remove", "object": "v_copy"},
              {"kind": "translate_copy", "object": "u_copy", "source": "u"}], 0.9, 1.0)
    return {"version": version, "family": FAMILY, "approach": approach,
            "objective": "Explain planar vector addition as a geometric construction.",
            "operands": {"u": _pair(u), "v": _pair(v)}, "layout": {"equation": layout},
            "regions": {"diagram": [-6.4, -2.8, -0.2, 2.8], "equation": [0.2, -2.6, 6.4, 2.6],
                        "heading": [-6.4, 3.1, 6.4, 3.8]},
            "objects": objects, "beats": beats, "invariants": {"sum": _pair(total),
                "same_axis_scale": True, "preserve_operands": ["u", "v"]}}


def validate(spec):
    if not isinstance(spec, dict) or type(spec.get("version")) is not int or spec.get("version") not in (1, VERSION):
        raise ValueError("Unsupported vector storyboard version.")
    try:
        operands, layout = spec["operands"], spec["layout"]
        u, v = point(operands["u"]), point(operands["v"])
        expected = build(u, v, spec["approach"], layout["equation"], version=spec["version"])
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("Incomplete or invalid vector storyboard.") from exc
    if spec != expected:
        raise ValueError("Vector storyboard objects, beats, or facts differ from the checked plan.")
    return expected, {"u": _pair(u), "v": _pair(v), "sum": expected["invariants"]["sum"]}


def _cartesian(values):
    return "plane.c2p(" + ", ".join(repr(float(Fraction(value))) for value in values) + ")"


def compile_source(spec):
    spec, _ = validate(spec)
    objects = spec["objects"]
    limit = max(2, 1 + max(abs(float(Fraction(value))) for item in objects.values()
                           for value in item.get("end", ())))
    step = 1 if limit <= 5 else 2 if limit <= 10 else 4
    lines = ["from manim import *", "", "", "class VectorAdditionScene(Scene):", "    def construct(self):"]
    source_map = {"objects": {}, "beats": {}}

    def append(line):
        lines.append("        " + line)

    append(f"plane = NumberPlane(x_range=[-{limit}, {limit}, {step}], y_range=[-{limit}, {limit}, {step}],"
           " x_length=5.3, y_length=5.3, axis_config={'stroke_opacity': 0.65},"
           " background_line_style={'stroke_opacity': 0.35}).shift(LEFT * 3.25)")
    source_map["objects"]["grid"] = len(lines)
    for name, item in objects.items():
        kind = item["kind"]
        if kind == "grid":
            continue
        source_map["objects"][name] = len(lines) + 1
        if kind == "text":
            append(f"{name} = Text({item['text']!r}, font_size=33).to_edge(UP, buff=0.28)")
        elif kind == "math":
            x, y = LAYOUTS[spec["layout"]["equation"]]
            append(f"{name} = MathTex({item['text']!r}, font_size=39).move_to([{x}, {y}, 0])")
            append(f"if {name}.width > 5.25: {name}.scale_to_fit_width(5.25)")
        else:
            start, end = _cartesian(item["start"]), _cartesian(item["end"])
            color = item["color"]
            if kind == "point":
                append(f"{name} = Dot({end}, radius=0.085, color={color})")
            elif kind == "guide":
                append(f"{name} = DashedLine({start}, {end}, color={color}, stroke_width=3)")
            else:
                append(f"{name} = Arrow({start}, {end}, buff=0, color={color}, stroke_width=5)")

    roles = ", ".join(f"{name}={'plane' if name == 'grid' else name}" for name in objects)
    append(f"self._mg_roles = dict({roles})")
    append("self.add(plane, label_title)")
    for beat in spec["beats"]:
        start = len(lines) + 1
        append(f"self._mg_step = {beat['id']!r}")
        animations = []
        for operation in beat["operations"]:
            name = operation["object"]
            if operation["kind"] == "translate_copy":
                animations.append(f"TransformFromCopy({operation['source']}, {name})")
            elif operation["kind"] == "remove":
                animations.append(f"FadeOut({name})")
            elif operation["kind"] == "reveal":
                append(f"self.add({name})")
            else:
                verb = {"arrow": "GrowArrow", "point": "FadeIn", "guide": "Create", "math": "Write"}[
                    objects[name]["kind"]]
                animations.append(f"{verb}({name})")
        animations = ", ".join(animations)
        append(f"self.play({animations}, run_time={beat['seconds']})")
        append(f"self.wait({beat['hold']})")
        source_map["beats"][beat["id"]] = {"start_line": start, "end_line": len(lines)}
    return "\n".join(lines) + "\n", source_map


def visual_contract(spec):
    spec, _ = validate(spec)
    beats = spec["beats"]
    return {"family": FAMILY, "required": {beat["id"]: beat["after"] for beat in beats},
            "text": {beat["id"]: {"label_equation": spec["objects"]["label_equation"]["text"]}
                     for beat in beats if "label_equation" in beat["after"]},
            "absent": {beat["id"]: [operation["object"] for operation in beat["operations"]
                                   if operation["kind"] == "remove"] for beat in beats},
            "motion": {beat["id"]: [operation["object"] for operation in beat["operations"]
                                   if operation["kind"] == "translate_copy" and
                                   any(Fraction(value) for value in (
                                       spec["operands"]["u"] if operation["object"] == "v_copy"
                                       else spec["operands"]["v"]))]
                       for beat in beats},
            "endpoints": {name: {"kind": item["kind"], "start": item["start"], "end": item["end"]}
                          for name, item in spec["objects"].items() if "end" in item},
            "regions": {"label_equation": spec["regions"]["equation"], "label_title": spec["regions"]["heading"]},
            "instant_labels": ["label_equation"] if spec["version"] >= 2 else [],
            "source_map": compile_source(spec)[1],
            "transitions": [beat["id"] for beat in beats]}
