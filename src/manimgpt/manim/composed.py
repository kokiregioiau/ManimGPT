"""Checked scene plans and deterministic Manim source generation."""

import json
import re
from fractions import Fraction
from textwrap import indent

from manimgpt.manim import advanced, vector_storyboard
from manimgpt.manim.generator import reached_token_limit
from manimgpt.manim.latex import monomial_latex
from manimgpt.manim.verified import Request, decision, parse_request
from manimgpt.models.inference import complete

VERSION = 1
GRAPH = "f"
COMPOSITION = (
    rf"(?:animate|show|visualize) (?:a |the )?secant(?: line)? (?:becoming|approaching|to) "
    rf"(?:a |the )?tangent(?: line)? for {advanced.MONOMIAL} at x\s*=\s*({advanced.FRACTION})"
    rf",? then show {advanced.COUNT} (left|right|midpoint) riemann rectangles "
    rf"(?:on|over) \[\s*({advanced.FRACTION})\s*,\s*({advanced.FRACTION})\s*\]"
    r"(?: on the same axes)?"
)
PARAPHRASE = (
    rf"for {advanced.MONOMIAL},? (?:show|draw|animate) the tangent at x\s*=\s*({advanced.FRACTION})"
    rf" (?:using|from) a secant,? then (?:show|draw|use) {advanced.COUNT} (left|right|midpoint)"
    rf" (?:riemann )?rectangles (?:on|over) \[\s*({advanced.FRACTION})\s*,\s*({advanced.FRACTION})\s*\]"
    r"(?: on the same axes)?"
)


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


_RATIONAL = {"type": "string", "pattern": f"^{advanced.FRACTION}$"}
_GRAPH_ID = {"type": "string", "enum": [GRAPH]}
PLAN_SCHEMA = _object(
    version={"type": "integer", "enum": [VERSION]},
    graph=_object(id=_GRAPH_ID, coefficient=_RATIONAL, degree={"type": "integer", "minimum": 1, "maximum": 5}),
    steps={"type": "array", "minItems": 1, "maxItems": 2, "items": {"anyOf": [
        _object(kind={"type": "string", "enum": ["secant_limit"]}, graph=_GRAPH_ID, point=_RATIONAL),
        _object(kind={"type": "string", "enum": ["riemann_sum"]}, graph=_GRAPH_ID,
                interval={"type": "array", "items": _RATIONAL, "minItems": 2, "maxItems": 2},
                count={"type": "integer", "minimum": 1, "maximum": 16},
                method={"type": "string", "enum": ["left", "right", "midpoint"]}),
    ]}},
)

# The native /completion endpoint applies GBNF directly. Keep the fixed field
# order in sync with the prompt so a small model spends tokens on the operands.
PLAN_GRAMMAR = r"""
root ::= "{" ws "\"version\"" ws ":" ws "1" sep "\"graph\"" ws ":" ws graph sep "\"steps\"" ws ":" ws steps ws "}" ws
graph ::= "{" ws "\"id\"" ws ":" ws "\"f\"" sep "\"coefficient\"" ws ":" ws rational sep "\"degree\"" ws ":" ws [1-5] ws "}"
steps ::= "[" ws (secant (sep riemann)? | riemann) ws "]"
secant ::= "{" ws "\"kind\"" ws ":" ws "\"secant_limit\"" sep "\"graph\"" ws ":" ws "\"f\"" sep "\"point\"" ws ":" ws rational ws "}"
riemann ::= "{" ws "\"kind\"" ws ":" ws "\"riemann_sum\"" sep "\"graph\"" ws ":" ws "\"f\"" sep "\"interval\"" ws ":" ws "[" ws rational sep rational ws "]" sep "\"count\"" ws ":" ws ("1" [0-6] | [1-9]) sep "\"method\"" ws ":" ws ("\"left\"" | "\"right\"" | "\"midpoint\"") ws "}"
rational ::= "\"" [+-]? [0-9]{1,3} ("/" [0-9]{1,3})? "\""
sep ::= ws "," ws
ws ::= [ \t\r\n]{0,8}
"""

VECTOR_GRAMMAR = r"""
root ::= "{" ws "\"version\"" ws ":" ws "1" ws "," ws "\"approach\"" ws ":" ws approach ws "}" ws
approach ::= "\"head_to_tail\"" | "\"parallelogram\"" | "\"two_routes\""
ws ::= [ \t\r\n]{0,8}
"""


def _fraction(value):
    if not isinstance(value, str) or not re.fullmatch(advanced.FRACTION, value):
        raise ValueError("Use a rational literal such as -3/2.")
    return Fraction(value)


def _keys(record, *keys):
    if not isinstance(record, dict) or record.keys() != set(keys):
        raise ValueError("The scene plan has missing or unknown fields.")


def validate(spec):
    """Recompute the facts from data. Model output cannot supply answers or source."""
    if isinstance(spec, dict) and spec.get("family") == vector_storyboard.FAMILY:
        return vector_storyboard.validate(spec)
    _keys(spec, "version", "graph", "steps")
    if type(spec["version"]) is not int or spec["version"] != VERSION:
        raise ValueError("Unsupported ManimIR version.")
    graph = spec["graph"]
    _keys(graph, "id", "coefficient", "degree")
    if graph["id"] != GRAPH or type(graph["degree"]) is not int or not 1 <= graph["degree"] <= 5:
        raise ValueError("Specify one power function with degree 1 to 5.")
    coefficient, degree = _fraction(graph["coefficient"]), graph["degree"]
    steps = spec["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 2:
        raise ValueError("Specify a secant, Riemann rectangles, or both in that order.")
    normalized, facts = [], {}
    for step in steps:
        if not isinstance(step, dict) or step.get("graph") != GRAPH:
            raise ValueError("Each step must refer to the shared graph.")
        kind = step.get("kind")
        common = (str(coefficient), str(degree))
        if kind == "secant_limit" and not facts:
            _keys(step, "kind", "graph", "point")
            point = _fraction(step["point"])
            facts[kind] = advanced.secant_plan((*common, str(point)))
            normalized.append(step | {"point": str(point)})
        elif kind == "riemann_sum" and kind not in facts:
            _keys(step, "kind", "graph", "interval", "count", "method")
            interval = step["interval"]
            if (not isinstance(interval, list) or len(interval) != 2 or type(step["count"]) is not int
                    or step["method"] not in ("left", "right", "midpoint")):
                raise ValueError("Specify two endpoints, an integer rectangle count, and a sampling method.")
            left, right = map(_fraction, interval)
            facts[kind] = advanced.riemann_plan((*common, str(left), str(right), str(step["count"]), step["method"]))
            if "secant_limit" in facts and not left <= point <= right:
                raise ValueError("Place the tangent point inside the rectangle interval.")
            normalized.append(step | {"interval": [str(left), str(right)]})
        else:
            raise ValueError("Use each supported operation once, with the secant first if both are requested.")
    return {"version": VERSION, "graph": graph | {"coefficient": str(coefficient)}, "steps": normalized}, facts


def _spec(coefficient, degree, steps):
    return {"version": VERSION, "graph": {"id": GRAPH, "coefficient": coefficient, "degree": int(degree)},
            "steps": [step | {"graph": GRAPH} for step in steps]}


def _secant(point):
    return {"kind": "secant_limit", "point": point}


def _riemann(left, right, count, method):
    count = advanced.COUNTS.index(count) + 1 if count in advanced.COUNTS else int(count)
    return {"kind": "riemann_sum", "interval": [left, right], "count": count, "method": method}


def plan_request(prompt, approach=None):
    """Return the locally bound request and whether its form uses the optional planner."""
    try:
        operands = vector_storyboard.parse_operands(prompt)
        if operands is not None:
            selected = approach or vector_storyboard.requested_approach(prompt)
            spec, facts = vector_storyboard.validate(vector_storyboard.build(*operands, selected or "head_to_tail"))
            return decision("verified", "The two operands and their sum were checked.",
                            operation="composed", ir=spec, facts=facts, approach_locked=selected is not None), selected is None
        if approach is not None:
            raise ValueError("A storyboard approach requires two named vectors u and v.")
    except (ValueError, ZeroDivisionError) as exc:
        return decision("needs_clarification", str(exc), operation="composed"), False
    request = parse_request(prompt)
    text = re.sub(r"\s+", " ", prompt.strip().removesuffix(".")).lower()
    text = text.removeprefix("please ")
    exact = re.fullmatch(COMPOSITION, text)
    match = exact or re.fullmatch(PARAPHRASE, text)
    try:
        if isinstance(request, Request) and request.operation in ("secant_limit", "riemann_sum"):
            coefficient, degree, *operands = request.evidence
            step = _secant(*operands) if request.operation == "secant_limit" else _riemann(*operands)
            spec, facts = validate(_spec(coefficient, degree, [step]))
        elif match and len(prompt) <= 4000:
            coefficient, degree, superscript, point, count, method, left, right = match.groups()
            coefficient, degree = advanced._monomial(coefficient, degree, superscript)
            spec, facts = validate(_spec(coefficient, degree, [_secant(point), _riemann(left, right, count, method)]))
        else:
            if isinstance(request, dict) and request["status"] == "needs_clarification":
                return request, False
            return decision("unsupported", "Use one power function, a secant at an explicit x, and/or Riemann rectangles "
                            "with an explicit count, method and interval."), False
    except (ValueError, ZeroDivisionError) as exc:
        return decision("needs_clarification", str(exc) if isinstance(exc, ValueError)
                        else "Use a nonzero denominator."), False
    return decision("verified", "The operations and operands match the request.",
                    operation="composed", ir=spec, facts=facts), match is not None and exact is None


def model_plan(backend, prompt, expected, on_fragment=None):
    spec = expected["ir"]
    if spec.get("family") == vector_storyboard.FAMILY:
        return _model_vector_plan(backend, prompt, expected, on_fragment)
    instruction = (
        'Copy the requested math into the constrained JSON. The graph coefficient is the signed multiplier of x '
        '(default 1) and degree is the exponent (default 1). A secant needs the x after "at". '
        'Rectangles need both endpoints from the written interval, the rectangle count, and left/right/midpoint. '
        'Use the requested steps in order. Do not calculate new numbers.'
    )
    reply, timing = complete(backend, [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}],
                             "composed-plan", {"grammar": PLAN_GRAMMAR}, on_fragment)
    try:
        proposal, _ = validate(json.loads(reply))
        if reached_token_limit(timing) or proposal != expected["ir"]:
            raise ValueError("The proposal does not match the requested operations and operands.")
    except (ValueError, ZeroDivisionError, RecursionError):
        return decision("needs_clarification", "The local planner could not confirm this request. "
                        "Restate the operations and exact operands explicitly.", operation="composed"), reply, timing
    return expected, reply, timing


def _model_vector_plan(backend, prompt, expected, on_fragment):
    instruction = (
        'Choose one teaching approach for adding the two vectors. Return version 1 and approach. '
        'Use head_to_tail for moving one arrow to the tip of the other, parallelogram to show both translated sides, '
        'or two_routes to teach why the order can be reversed. Output only the JSON decision.'
    )
    reply, timing = complete(backend, [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}],
                             "vector-storyboard", {"grammar": VECTOR_GRAMMAR}, on_fragment,
                             max_tokens=min(512, backend.settings.max_tokens), fit_context=True)
    spec = expected["ir"]
    try:
        proposal = json.loads(reply)
        _keys(proposal, "version", "approach")
        if (type(proposal["version"]) is not int or proposal["version"] != vector_storyboard.VERSION
                or proposal["approach"] not in vector_storyboard.APPROACHES or reached_token_limit(timing)):
            raise ValueError("Invalid storyboard decision.")
        u = vector_storyboard.point(spec["operands"]["u"])
        v = vector_storyboard.point(spec["operands"]["v"])
        selected = spec["approach"] if expected["approach_locked"] else proposal["approach"]
        plan, facts = vector_storyboard.validate(vector_storyboard.build(u, v, selected))
    except (ValueError, RecursionError):
        return decision("needs_clarification", "Choose a vector storyboard approach explicitly.",
                        operation="composed"), reply, timing
    return expected | {"ir": plan, "facts": facts, "suggested_approach": proposal["approach"]}, reply, timing


def emit_source(spec):
    if spec.get("family") == vector_storyboard.FAMILY:
        return vector_storyboard.compile_source(spec)[0]
    ir, facts = validate(spec)
    secant, riemann = facts.get("secant_limit"), facts.get("riemann_sum")
    graph = ir["graph"]
    coefficient, degree = Fraction(graph["coefficient"]), graph["degree"]
    x_values = list(map(Fraction, riemann["interval"])) if riemann else []
    if secant:
        x0, y0 = map(Fraction, secant["point"])
        x_values.extend([x0 - Fraction(3, 4), x0 + Fraction(3, 2)])
    left, right = min(x_values), max(x_values)
    y_values = [coefficient * left**degree, coefficient * right**degree, Fraction(0)]
    if secant:
        slope = Fraction(secant["slope"])
        half = min(Fraction(12, 25), (right - left) / 8)
        y_values.extend([y0 - slope * half, y0 + slope * half])
        secant = secant | {"tangent_half": float(half)}
    low, high = min(y_values), max(y_values)
    pad = max((high - low) / 10, Fraction(1, 5))
    label = "f(x)=" + monomial_latex(coefficient, degree)
    title = "Slope and signed area" if secant and riemann else "From secant to tangent" if secant else "Riemann rectangles"
    chunks = [f"""def f(x):
    return ({coefficient.numerator} / {coefficient.denominator}) * x ** {degree}

title = Text({title!r}, font_size=36).to_edge(UP, buff=0.34)
legend = MathTex({label!r}, font_size=32, color=BLUE).next_to(title, DOWN, buff=0.18)
axes = Axes(x_range=[{float(left)!r}, {float(right)!r}, {float((right-left)/4)!r}],
    y_range=[{float(low-pad)!r}, {float(high+pad)!r}, {float((high-low+2*pad)/4)!r}],
    x_length=8.4, y_length=3.7, tips=False).shift(DOWN * 0.15)
curve = axes.plot(f, x_range=[{float(left)!r}, {float(right)!r}, {float((right-left)/120)!r}], color=BLUE)
self._mg_roles = dict(label_title=title, label_function=legend, axes=axes, curve=curve)
self._mg_step = "plot_function"
self.play(FadeIn(title), FadeIn(legend), Create(axes), Create(curve))"""]
    if secant:
        chunks.extend([f"x0, y0 = {float(x0)!r}, {float(y0)!r}", advanced._secant_overlay(secant),
                       "self._mg_roles.update(label_instruction=message, base=base, moving=moving)",
                       advanced._secant_animation(secant, serial=True, label_role="label_tangent")])
    if secant and riemann:
        chunks.append('self._mg_step = "clear_tangent"\n'
                      'self.play(FadeOut(base), FadeOut(tangent), FadeOut(exact))\n'
                      'self.wait(0.2)')
    if riemann:
        chunks.extend([advanced._riemann_overlay(riemann | {"layout": {"label_result": "wrap"}}),
                       "self._mg_roles.update(label_result=summary, points=points, rectangles=rectangles)",
                       advanced._riemann_animation()])
    return "from manim import *\n\n\nclass ComposedScene(Scene):\n    def construct(self):\n" + indent("\n".join(chunks), "        ") + "\n"


def visual_contract(spec):
    if spec.get("family") == vector_storyboard.FAMILY:
        return vector_storyboard.visual_contract(spec)
    _, facts = validate(spec)
    required, text, motion, absent = {}, {}, {}, {}
    shared = ["axes", "curve", "label_title", "label_function"]
    if "secant_limit" in facts:
        required["show_exact_tangent"] = [*shared, "tangent", "label_tangent"]
        text["show_exact_tangent"] = {"label_tangent": advanced._secant_answer(facts["secant_limit"])}
        motion["shrink_secant_interval"] = ["moving"]
    if "riemann_sum" in facts:
        required["compare_sum_with_integral"] = [*shared, "rectangles", "points", "label_result"]
        text["compare_sum_with_integral"] = {"label_result": advanced._riemann_summary(facts["riemann_sum"], wrap=True)}
        if "secant_limit" in facts:
            required["clear_tangent"] = shared
            absent["clear_tangent"] = ["base", "tangent", "label_tangent"]
    return {"family": "composed", "required": required, "text": text, "motion": motion, "absent": absent}
