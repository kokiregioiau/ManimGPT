"""Interpret a bounded request and compile it with fixed Manim emitters."""

import json
import re
from dataclasses import dataclass
from fractions import Fraction
from textwrap import indent

from manimgpt.manim import advanced
from manimgpt.manim.generator import reached_token_limit
from manimgpt.manim.latex import fraction_latex, monomial_latex, validate_formula
from manimgpt.models.inference import complete

VERSION = "verified-v7"
NUMBER = r"[+-]?\d{1,3}(?:/\d{1,3})?"
INTEGER = r"[+-]?\d{1,3}"
POINT = rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)"
RANGE = rf"\[\s*({NUMBER})\s*,\s*({NUMBER})\s*\]"
AXIS = r"(horizontal|vertical|[xy]-axis)(?: axis)?"
POWER = rf"(?:y\s*=\s*)?({NUMBER})\s*(?:\*\s*|times\s+)?x\s*(?:\*\*|\^)\s*(\d{{1,2}})"
SQUARE = r"(?:\^2|\*\*2|²)"
DERIVATIVE_POWER = (rf"(?:(?:f\(x\)|y)\s*=\s*)?([+-]?)\s*"
                    rf"((?:\d{{1,3}}(?:/\d{{1,3}})?)?)(?:\s*\*\s*|\s+times\s+|\s*)x"
                    r"(?:\s*(?:\*\*|\^)\s*(\d{1,2})|([²³]))?")

# These forms consume the whole request. A second instruction cannot silently
# disappear after a successful match.
FORMS = {
    "latex_formula": (
        r"(?:typeset|render|display|show) (?:this )?latex\s*:\s*([\s\S]+)",
        r"(?:(?:typeset|render|display|show) (?:the )?(?:latex|equation|formula)\s+)?\$\$([\s\S]+?)\$\$",
        r"(?:(?:typeset|render|display|show) (?:the )?(?:latex|equation|formula)\s+)?\\\[([\s\S]+?)\\\]",
        r"(?:(?:typeset|render|display|show) (?:the )?(?:latex|equation|formula)\s+)?\\\(([\s\S]+?)\\\)",
        r"(?:typeset|render|display|show) (?:the )?(?:latex|equation|formula)\s+\$([^$]+)\$",
    ),
    "stationary_power": (
        rf"(?:graph|plot) {POWER} (?:on|over) {RANGE} and (?:mark|label|highlight) "
        r"(?:its |the )?stationary point(?: at x\s*=\s*0)?",
        rf"(?:mark|label|highlight) (?:the )?stationary point of {POWER} and (?:graph|plot) (?:it )?(?:on|over) {RANGE}",
    ),
    "reflect_point": (
        rf"(?:reflect|animate the reflection of) (?:the )?point {POINT} (?:across|over) (?:the )?{AXIS}",
        rf"(?:across|over) (?:the )?{AXIS},?\s+reflect (?:the )?point {POINT}",
    ),
    "factor_difference": (
        rf"(?:animate factoring|factor|show the factorization of) x{SQUARE}\s*-\s*({INTEGER}){SQUARE}",
        rf"(?:animate|show) x{SQUARE}\s*-\s*({INTEGER}){SQUARE} (?:changing|transforming) into (?:its|the) factors",
    ),
    "increment_integer": (
        rf"(?:display|show) ({INTEGER})(?: in the cent(?:er|re))?,?\s+(?:then )?"
        rf"(?:increase it by|add) ({INTEGER})(?: to it)?(?:,?\s+and hold(?: the result)?)?",
        rf"(?:animate|show) ({INTEGER}) (?:increasing by|plus) ({INTEGER})(?:,?\s+and hold(?: the result)?)?",
    ),
    "power_derivative": (
        rf"(?:animate|show|visualize) (?:the )?(?:differentiation|derivative) of {DERIVATIVE_POWER}"
        rf"(?: (?:on|over) {RANGE})?",
    ),
    **advanced.FORMS,
}
QUESTIONS = {
    "stationary_power": "What interval [left, right] should the graph show around zero?",
    "reflect_point": "Should I reflect across the horizontal x-axis or the vertical y-axis?",
    "factor_difference": "Which positive integer should be squared in x^2 minus that square?",
    "increment_integer": "What integer should I add to the displayed number?",
    "secant_limit": "Which power function and value of x should the secant approach?",
    "linear_grid": "Which 2 by 2 matrix should transform the grid?",
    "discrete_convolution": "Which two integer lists should I convolve?",
}
MISSING_FORMS = {
    "stationary_power": rf"(?:graph|plot) {POWER} and (?:mark|label|highlight) (?:its |the )?stationary point",
    "reflect_point": rf"(?:reflect|animate the reflection of) (?:the )?point {POINT}"
                     rf"(?: across (?:the )?{AXIS} or (?:the )?{AXIS})?",
    "factor_difference": rf"(?:factor|animate factoring) x{SQUARE}\s*-\s*(?:a square|a{SQUARE})",
    "increment_integer": rf"(?:display|show) ({INTEGER})(?:,?\s+(?:then )?increase it)?",
    "secant_limit": r"(?:animate|show|visualize)(?: how)? (?:a |the )?secant(?: line)? "
                    r"(?:becoming|approaching|approaches|to) (?:a |the )?tangent(?: line)?",
    "linear_grid": r"(?:animate|show|visualize) (?:a |the )?linear transformation",
    "discrete_convolution": r"(?:animate|show|visualize) (?:the )?(?:discrete )?convolution",
}


@dataclass(frozen=True)
class Request:
    operation: str
    evidence: tuple[str, ...]


def decision(status: str, reason: str, **details) -> dict:
    return {"status": status, "reason": reason, **details}


def parse_request(prompt: str) -> Request | dict:
    if len(prompt) > 4000:
        return decision("unsupported", "Use a single request of at most 4,000 characters.")
    text = prompt.strip().removesuffix(".")
    text = re.sub(r"^please\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    for operation, forms in FORMS.items():
        for index, form in enumerate(forms):
            match = re.fullmatch(form, text, flags=re.IGNORECASE)
            if match:
                evidence = match.groups()
                if operation == "latex_formula":
                    # Re-match the original input so pasted TeX retains spacing and line breaks.
                    original = re.sub(r"^please\s+", "", prompt.strip().removesuffix("."), flags=re.IGNORECASE)
                    match = re.fullmatch(form, original, flags=re.IGNORECASE)
                    formula = (match[1] if match else evidence[0]).strip()
                    for opening, closing in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
                        if formula.startswith(opening) and formula.endswith(closing):
                            formula = formula[len(opening):-len(closing)].strip()
                            break
                    evidence = (formula,)
                elif operation == "reflect_point" and index == 1:
                    axis, x, y = evidence
                    evidence = (x, y, axis)
                elif operation == "power_derivative":
                    sign, coefficient, exponent, superscript, left, right = evidence
                    evidence = (sign + (coefficient or "1"), exponent or {"²": "2", "³": "3"}.get(superscript, "1"),
                                left or "-2", right or "2")
                elif operation == "secant_limit":
                    evidence = advanced.normalize_secant(evidence)
                elif operation == "riemann_sum":
                    evidence = advanced.normalize_riemann(evidence, index)
                return Request(operation, evidence)
    for operation, form in MISSING_FORMS.items():
        if re.fullmatch(form, text, flags=re.IGNORECASE):
            return decision("needs_clarification", QUESTIONS[operation], operation=operation)
    return decision("unsupported", "Use a power graph or derivative, a point reflection, "
                    "a difference of squares, an integer increment, a secant limit, a 2 by 2 grid transformation, "
                    "a Riemann sum, a discrete convolution, or `Typeset LaTeX: …`.")


def _number(text: str) -> Fraction:
    value = Fraction(text)
    if abs(value) > 100:
        raise ValueError("Use values between -100 and 100.")
    return value


def make_plan(request: Request) -> dict:
    op, evidence = request.operation, request.evidence
    if op == "latex_formula":
        validate_formula(evidence[0], "align*")
        if "$" in evidence[0].replace(r"\$", ""):
            raise ValueError("Use one LaTeX math expression without embedded dollar delimiters.")
        return {"latex": evidence[0], "steps": ["typeset_supplied_expression", "hold"]}
    if op in advanced.PLANNERS:
        return advanced.PLANNERS[op](evidence)
    if op == "stationary_power":
        coefficient, exponent, left, right = map(_number, evidence)
        if coefficient == 0 or exponent not in range(2, 9) or not -10 <= left < 0 < right <= 10:
            raise ValueError("Use a nonzero coefficient, exponent 2–8, and an interval within [-10, 10] around zero.")
        extreme = max(abs(left), abs(right))
        height = abs(coefficient) * extreme ** int(exponent)
        if height > 10000:
            raise ValueError("Choose an interval that keeps the curve between -10000 and 10000.")
        return {"coefficient": str(coefficient), "exponent": int(exponent), "interval": [str(left), str(right)],
                "stationary_point": [0, 0], "steps": ["draw_axes", "draw_curve", "mark_stationary_point"]}
    if op == "reflect_point":
        x, y = map(_number, evidence[:2])
        horizontal = evidence[2].lower() in {"horizontal", "x-axis"}
        end = (x, -y) if horizontal else (-x, y)
        return {"point": [str(x), str(y)], "axis": "x" if horizontal else "y", "result": list(map(str, end)),
                "steps": ["draw_axes", "highlight_axis", "show_point", "move_to_reflection"]}
    if op == "factor_difference":
        a = int(_number(evidence[0]))
        if a <= 0:
            raise ValueError("Use a positive integer in the difference of squares.")
        return {"a": a, "constant": -a**2, "factors": [-a, a], "steps": ["show_difference", "transform_to_factors"]}
    if op == "power_derivative":
        coefficient, degree, left, right = map(_number, evidence)
        if not 1 <= degree <= 8 or not -10 <= left < right <= 10:
            raise ValueError("Use a power from 1 to 8 and an increasing interval within [-10, 10].")
        derivative = coefficient * degree
        samples = (left, right, 0) if left < 0 < right else (left, right)
        if max(abs(value) for x in samples
               for value in (coefficient * x**degree, derivative * x**(degree - 1))) > 10000:
            raise ValueError("Choose a smaller interval so both curves stay between -10000 and 10000.")
        return {"coefficient": str(coefficient), "exponent": int(degree), "interval": [str(left), str(right)],
                "derivative_coefficient": str(derivative), "derivative_exponent": int(degree - 1),
                "steps": ["draw_function", "show_power_rule", "draw_derivative"]}
    start, delta = map(int, map(_number, evidence))
    return {"start": start, "delta": delta, "end": start + delta, "hold_seconds": 1,
            "steps": ["show_start", "transform_to_result", "hold"]}


PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": [*FORMS, "unknown"]},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    },
    "required": ["operation", "evidence"],
    "additionalProperties": False,
}
PROPOSAL_PROMPT = (
    'Return only {"operation": "...", "evidence": ["..."]}. Copy each value literally from the request. '
    "Operations and evidence order: stationary_power [coefficient, exponent, interval left, interval right]; "
    "reflect_point [x, y, axis word]; factor_difference [number being squared]; increment_integer [start, amount]. "
    "power_derivative [signed coefficient, exponent, interval left, interval right], defaults 1, 1, -2, 2 when omitted. "
    "secant_limit [coefficient, exponent, base x]; linear_grid [matrix entries in row order]. "
    "riemann_sum [coefficient, exponent, interval left, interval right, count, sampling method]. "
    "discrete_convolution [first list contents without brackets, second list contents without brackets]. "
    "latex_formula [the literal LaTeX expression without display delimiters]. "
    "For other requests use unknown and an empty array. Do not solve the math."
)


def _proposal(backend, prompt: str) -> tuple[dict | None, list[dict]]:
    attempts = []
    for index in range(2):
        system = PROPOSAL_PROMPT
        if index:
            system += " The previous response was incomplete or invalid. Return one small JSON object."
        reply, timing = complete(backend, [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                 f"plan-{index + 1}", {"json_schema": PROPOSAL_SCHEMA},
                                 max_tokens=min(256, backend.settings.max_tokens))
        attempts.append({"reply": reply, "timing": timing})
        try:
            proposal = json.loads(reply)
        except ValueError:
            continue
        if (not reached_token_limit(timing) and isinstance(proposal, dict)
                and set(proposal) == {"operation", "evidence"}
                and proposal["operation"] in (*FORMS, "unknown")
                and isinstance(proposal["evidence"], list) and len(proposal["evidence"]) <= 6
                and all(isinstance(item, str) for item in proposal["evidence"])):
            return proposal, attempts
    return None, attempts


def verify_request(prompt: str, backend=None) -> dict:
    request = parse_request(prompt)
    if isinstance(request, dict):
        return request
    audit = {"operation": request.operation, "evidence": list(request.evidence)}
    if backend is not None:
        proposal, attempts = _proposal(backend, prompt)
        audit.update(proposal=proposal, attempts=attempts)
        if proposal is None:
            return decision("unsupported", "The planner did not produce a complete proposal.", **audit)
        observed, expected = proposal["evidence"], list(request.evidence)
        if request.operation != "latex_formula":
            observed, expected = [value.casefold() for value in observed], [value.casefold() for value in expected]
        if proposal["operation"] != request.operation or observed != expected:
            return decision("needs_clarification", "Please restate the operation and its inputs explicitly.", **audit)
    try:
        plan = make_plan(request)
    except (ValueError, ZeroDivisionError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "Use a nonzero denominator."
        return decision("needs_clarification", reason, **audit)
    reason = ("The supplied expression is accepted for typesetting." if request.operation == "latex_formula"
              else "The request matches the checked operation and inputs.")
    return decision("verified", reason, **audit, facts=plan)


def _power_scene(facts: dict) -> str:
    a, n = Fraction(facts["coefficient"]), facts["exponent"]
    left, right = map(Fraction, facts["interval"])
    endpoints = [0, float(a * left**n), float(a * right**n)]
    y_step = max(max(endpoints) - min(endpoints), 0.01) / 4
    x_step = float(right - left) / 4
    return f"""axes = Axes(x_range=[{float(left)!r}, {float(right)!r}, {x_step!r}],
    y_range=[{min(endpoints) - y_step!r}, {max(endpoints) + y_step!r}, {y_step!r}], x_length=8, y_length=4)
curve = axes.plot(lambda x: ({a.numerator} / {a.denominator}) * x**{n},
    x_range=[{float(left)!r}, {float(right)!r}], color=BLUE)
marker = Dot(axes.c2p(0, 0), color=YELLOW)
label = Tex("Stationary point $(0,0)$", font_size=30).next_to(marker, UP)
self.play(Create(axes))
self.play(Create(curve))
self.play(FadeIn(marker), Write(label))
self.wait(1)"""


def _reflection_scene(facts: dict) -> str:
    x, y = map(Fraction, facts["point"])
    end_x, end_y = map(Fraction, facts["result"])
    axis = facts["axis"]
    span = max(2, abs(float(x)), abs(float(y))) * 1.25
    source_point = f"P=({fraction_latex(x)},{fraction_latex(y)})"
    destination = f"P'=({fraction_latex(end_x)},{fraction_latex(end_y)})"
    return f"""axes = Axes(x_range=[{-span!r}, {span!r}, {span/4!r}],
    y_range=[{-span!r}, {span!r}, {span/4!r}], x_length=7, y_length=5)
mirror = axes.{axis}_axis.copy().set_color(YELLOW)
point = Dot(axes.c2p({float(x)!r}, {float(y)!r}), color=BLUE)
original = MathTex({source_point!r}, font_size=31).to_corner(UL)
reflected = MathTex({destination!r}, font_size=31).to_corner(UR)
self.play(Create(axes), Create(mirror))
self.play(FadeIn(point), Write(original))
self.play(point.animate.move_to(axes.c2p({float(end_x)!r}, {float(end_y)!r})), Write(reflected))
self.wait(1)"""


def _factor_scene(facts: dict) -> str:
    a = facts["a"]
    left, right = facts["factors"]
    return f"""expression = MathTex({f'x^2 - {a}^2'!r}, font_size=52)
left = MathTex({f'(x {left:+d})'!r}, font_size=52, color=BLUE)
right = MathTex({f'(x {right:+d})'!r}, font_size=52, color=YELLOW)
factors = VGroup(left, right).arrange(RIGHT)
self.play(Write(expression))
self.play(ReplacementTransform(expression, factors))
self.wait(1)"""


def _counter_scene(facts: dict) -> str:
    return f"""counter = Integer({facts['start']})
self.play(Write(counter))
self.play(ChangeDecimalToValue(counter, {facts['end']}))
self.wait({facts['hold_seconds']})"""


def _derivative_scene(facts: dict) -> str:
    a, b = Fraction(facts["coefficient"]), Fraction(facts["derivative_coefficient"])
    n, m = facts["exponent"], facts["derivative_exponent"]
    left, right = map(Fraction, facts["interval"])
    samples = (left, right, 0) if left < 0 < right else (left, right)
    y_values = [float(y) for x in samples for y in (a * x**n, b * x**m)]
    bottom, top = min(0.0, *y_values), max(0.0, *y_values)
    y_step = max(top - bottom, 1.0) / 4
    x_step = float(right - left) / 4
    function_label = f"f(x) = {monomial_latex(a, n)}"
    derivative_label = f"f'(x) = {monomial_latex(b, m)}"
    return f"""rule = Text("Power rule: multiply by the exponent, then subtract 1 from it", font_size=25).to_edge(UP)
labels = VGroup(MathTex({function_label!r}, font_size=34, color=BLUE),
    MathTex({derivative_label!r}, font_size=34, color=YELLOW)).arrange(RIGHT, buff=1.4).to_edge(DOWN)
axes = Axes(x_range=[{float(left)!r}, {float(right)!r}, {x_step!r}],
    y_range=[{bottom - y_step!r}, {top + y_step!r}, {y_step!r}], x_length=8, y_length=4)
interval = [{float(left)!r}, {float(right)!r}, {float(right - left) / 100!r}]
function = axes.plot(lambda x: ({a.numerator} / {a.denominator}) * x**{n}, x_range=interval, color=BLUE)
derivative = axes.plot(lambda x: ({b.numerator} / {b.denominator}) * x**{m}, x_range=interval, color=YELLOW)
self.play(Create(axes), Create(function), Write(labels[0]))
self.play(Write(rule))
self.play(Create(derivative), Write(labels[1]))
self.wait(2)"""


EMITTERS = {"stationary_power": _power_scene, "reflect_point": _reflection_scene,
            "factor_difference": _factor_scene, "increment_integer": _counter_scene,
            "power_derivative": _derivative_scene, **advanced.EMITTERS}


def _formula_scene(facts: dict) -> str:
    return f"""formula = MathTex({facts['latex']!r}, font_size=56)
if formula.width > 12:
    formula.scale_to_fit_width(12)
if formula.height > 6:
    formula.scale_to_fit_height(6)
self._mg_roles = dict(label_result=formula)
self._mg_step = "typeset_supplied_expression"
self.play(Write(formula))
self._mg_step = "hold"
self.wait(2)"""


EMITTERS["latex_formula"] = _formula_scene


def emit_source(result: dict, *, layout=None) -> str:
    if result["status"] != "verified":
        raise ValueError("Only verified plans can be emitted.")
    facts = result["facts"] | {"layout": layout} if layout else result["facts"]
    body = EMITTERS[result["operation"]](facts)
    return "from manim import *\n\n\nclass VerifiedScene(Scene):\n    def construct(self):\n" + indent(body, "        ") + "\n"
