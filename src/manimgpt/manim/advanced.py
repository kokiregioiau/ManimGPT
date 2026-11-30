"""Checked facts and original Community Edition emitters for advanced scenes."""

from fractions import Fraction

from manimgpt.manim.latex import fraction_latex, monomial_latex

FRACTION = r"[+-]?\d{1,3}(?:/\d{1,3})?"
COEFFICIENT = r"([+-]?(?:\d{1,3}(?:/\d{1,3})?)?)"
MATRIX = r"\[\s*\[\s*([+-]?\d{1,2})\s*,\s*([+-]?\d{1,2})\s*\]\s*,\s*\[\s*([+-]?\d{1,2})\s*,\s*([+-]?\d{1,2})\s*\]\s*\]"
COUNTS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
COUNT = rf"(\d{{1,2}}|{'|'.join(COUNTS)})"
MONOMIAL = rf"(?:(?:y|f\(x\))\s*=\s*)?{COEFFICIENT}\s*\*?\s*x(?:\s*(?:\*\*|\^)\s*([1-5])|([²³⁴⁵]))?"
SEQUENCE = r"\[\s*([+-]?\d{1,3}(?:\s*,\s*[+-]?\d{1,3})*)\s*\]"
FORMS = {
    "secant_limit": (
        rf"(?:animate|show|visualize)(?: how)? (?:a |the )?secant(?: line)? "
        rf"(?:becoming|approaching|approaches|to) (?:a |the )?tangent(?: line)?"
        rf" (?:for|of|to) (?:(?:f\(x\)|y)\s*=\s*)?{COEFFICIENT}\s*\*?\s*x"
        rf"(?:\s*(?:\*\*|\^)\s*([2-5])|([²³⁴⁵])) at x\s*=\s*({FRACTION})",
    ),
    "linear_grid": (
        rf"(?:animate|show|visualize) (?:a |the )?linear transformation (?:with|by) (?:the )?matrix {MATRIX}",
        rf"(?:animate|show|visualize) how (?:the )?matrix {MATRIX} transforms (?:the |a )?grid",
        rf"apply (?:the )?matrix {MATRIX} to (?:the |a )?grid",
    ),
    "riemann_sum": (
        rf"(?:animate|show|visualize) {MONOMIAL} from (?:x\s*=\s*)?({FRACTION}) to (?:x\s*=\s*)?({FRACTION})"
        rf" and show {COUNT} (left|right|midpoint) riemann rectangles",
        rf"(?:animate|show|visualize) {COUNT} (left|right|midpoint) riemann rectangles"
        rf" for {MONOMIAL} on \[\s*({FRACTION})\s*,\s*({FRACTION})\s*\]",
    ),
    "discrete_convolution": (
        rf"(?:animate|show|visualize) (?:the )?(?:discrete )?convolution of {SEQUENCE} (?:with|and) {SEQUENCE}",
        rf"convolve {SEQUENCE} (?:with|and) {SEQUENCE}",
    ),
}


def normalize_secant(fields: tuple) -> tuple[str, ...]:
    coefficient, degree, unicode_degree, point = fields
    return (*_monomial(coefficient, degree, unicode_degree), point)


def _monomial(coefficient, degree, unicode_degree) -> tuple[str, str]:
    return (coefficient + "1" if coefficient in {"", "+", "-"} else coefficient,
            degree or {"²": "2", "³": "3", "⁴": "4", "⁵": "5"}.get(unicode_degree, "1"))


def normalize_riemann(fields: tuple, index: int) -> tuple[str, ...]:
    if index == 0:
        coefficient, degree, unicode_degree, left, right, count, method = fields
    else:
        count, method, coefficient, degree, unicode_degree, left, right = fields
    count = count.casefold()
    if count in COUNTS:
        count = str(COUNTS.index(count) + 1)
    return (*_monomial(coefficient, degree, unicode_degree), left, right, count, method.casefold())


def secant_plan(evidence: tuple[str, ...]) -> dict:
    coefficient, degree, x0 = Fraction(evidence[0]), int(evidence[1]), Fraction(evidence[2])
    if not 2 <= degree <= 5 or not 0 < abs(coefficient) <= 6 or abs(x0) > 3:
        raise ValueError("Use a power from 2 to 5, a nonzero coefficient from -6 to 6, and x between -3 and 3.")
    slope = coefficient * degree * x0 ** (degree - 1)
    return {"coefficient": str(coefficient), "degree": degree, "point": [str(x0), str(coefficient * x0**degree)],
            "slope": str(slope), "initial_offset": "5/4", "last_secant_offset": "1/8",
            "steps": ["plot_function", "mark_base_and_moving_point", "shrink_secant_interval", "show_exact_tangent"]}


def grid_plan(evidence: tuple[str, ...]) -> dict:
    a, b, c, d = map(int, evidence)
    if max(map(abs, (a, b, c, d))) > 3:
        raise ValueError("Use a 2 by 2 matrix with integer entries between -3 and 3.")
    return {"matrix": [[a, b], [c, d]], "basis_images": [[a, c], [b, d]], "determinant": a*d - b*c,
            "steps": ["draw_original_grid", "mark_basis_vectors", "transform_grid", "show_basis_images"]}


def riemann_plan(evidence: tuple[str, ...]) -> dict:
    coefficient, degree = Fraction(evidence[0]), int(evidence[1])
    left, right, count, method = Fraction(evidence[2]), Fraction(evidence[3]), int(evidence[4]), evidence[5]
    if abs(coefficient) > 6 or not -4 <= left < right <= 4 or not 1 <= count <= 16 or not 1 <= degree <= 5:
        raise ValueError("Use powers 1 to 5, a coefficient from -6 to 6, an interval within [-4, 4], and 1 to 16 rectangles.")
    width = (right - left) / count
    offset = {"left": Fraction(0), "midpoint": width/2, "right": width}[method]
    samples = [left + index*width + offset for index in range(count)]
    heights = [coefficient * x**degree for x in samples]
    integral = coefficient * (right**(degree + 1) - left**(degree + 1)) / (degree + 1)
    return {"coefficient": str(coefficient), "degree": degree, "interval": [str(left), str(right)],
            "count": count, "method": method, "width": str(width), "samples": list(map(str, samples)),
            "heights": list(map(str, heights)), "sum": str(sum(heights) * width), "integral": str(integral),
            "steps": ["plot_function", "mark_sample_points", "build_signed_rectangles", "compare_sum_with_integral"]}


def convolution_plan(evidence: tuple[str, ...]) -> dict:
    signal, kernel = [[int(value) for value in sequence.split(",")] for sequence in evidence]
    if max(len(signal), len(kernel)) > 6 or any(abs(value) > 9 for value in signal + kernel):
        raise ValueError("Use two lists with 1 to 6 integers each, between -9 and 9.")
    overlaps = [
        [[i, output_index - i, value * kernel[output_index - i]]
         for i, value in enumerate(signal) if 0 <= output_index - i < len(kernel)]
        for output_index in range(len(signal) + len(kernel) - 1)
    ]
    return {"signal": signal, "kernel": kernel, "overlaps": overlaps,
            "result": [sum(product for _, _, product in pairs) for pairs in overlaps],
            "steps": ["show_input_sequences", "flip_kernel", "slide_and_multiply", "reveal_output"]}


def _secant_answer(facts):
    return rf"\text{{Tangent slope}}={fraction_latex(facts['slope'])}"


def _secant_scene(facts: dict) -> str:
    coefficient, degree = Fraction(facts["coefficient"]), facts["degree"]
    x0, y0 = map(Fraction, facts["point"])
    left, right = x0 - Fraction(3, 4), x0 + Fraction(3, 2)
    y_values = [coefficient * x**degree for x in (left, x0, right)]
    if left <= 0 <= right:
        y_values.append(Fraction(0))
    padding = max((max(y_values) - min(y_values)) / 6, Fraction(1, 5))
    bottom, top = float(min(y_values) - padding), float(max(y_values) + padding)
    heading = rf"From secant to tangent at $x={fraction_latex(x0)}$"
    function = f"f(x)={monomial_latex(coefficient, degree)}"
    return f"""x0, y0 = {float(x0)!r}, {float(y0)!r}
def f(x):
    return ({coefficient.numerator} / {coefficient.denominator}) * x ** {degree}

title = Tex({heading!r}, font_size=40).to_edge(UP, buff=0.45)
axes = Axes(x_range=[{float(left)!r}, {float(right)!r}, 0.5],
    y_range=[{bottom!r}, {top!r}, {(top-bottom)/4!r}], x_length=8.4, y_length=4.1,
    tips=False, axis_config={{"include_ticks": False}}).shift(DOWN * 0.22)
curve = axes.plot(f, x_range=[{float(left)!r}, {float(right)!r}, 0.025], color=BLUE)
legend = MathTex({function!r}, font_size=34, color=BLUE).next_to(title, DOWN, buff=0.22)
{_secant_overlay(facts)}
self._mg_roles = dict(label_title=title, label_function=legend, label_instruction=message,
                      curve=curve, base=base, moving=moving)
self._mg_step = "plot_function"
self.play(Write(title), FadeIn(legend), Create(axes), Create(curve))
{_secant_animation(facts)}"""


def _secant_overlay(facts):
    """Construct the moving secant on the supplied axes and curve."""
    return f"""base = Dot(axes.c2p(x0, y0), color=WHITE)
h = ValueTracker({float(Fraction(facts['initial_offset']))!r})
moving = Dot(color=YELLOW)
moving.add_updater(lambda dot: dot.move_to(axes.c2p(x0 + h.get_value(), f(x0 + h.get_value()))))
moving.update()
secant = Line(base.get_center(), moving.get_center(), color=YELLOW)
secant.add_updater(lambda line: line.put_start_and_end_on(base.get_center(), moving.get_center()))
message = Text("Slide the second point toward the first", font_size=27, color=YELLOW).to_edge(DOWN)"""


def _secant_animation(facts, *, serial=False, label_role="label_result"):
    slope = Fraction(facts["slope"])
    footer = facts.get("layout", {}).get("label_result", 0)
    half = facts.get("tangent_half", 0.48)
    label_transition = ("Succession(FadeOut(message), FadeIn(exact))" if serial
                        else "ReplacementTransform(message, exact)")
    return f"""self._mg_step = "mark_base_and_moving_point"
self.play(FadeIn(base), FadeIn(moving), FadeIn(secant), Write(message))
self._mg_step = "shrink_secant_interval"
self.play(h.animate.set_value({float(Fraction(facts['last_secant_offset']))!r}), run_time=2.5)
moving.clear_updaters()
secant.clear_updaters()
half = {half!r}
m = {slope.numerator} / {slope.denominator}
tangent = Line(axes.c2p(x0 - half, y0 - m*half), axes.c2p(x0 + half, y0 + m*half), color=GREEN)
exact = MathTex({_secant_answer(facts)!r}, font_size=37, color=GREEN).to_edge(DOWN, buff={0.5 + footer!r})
self._mg_roles.update({label_role}=exact, tangent=tangent)
self._mg_step = "show_exact_tangent"
self.play(ReplacementTransform(secant, tangent), FadeOut(moving), {label_transition})
self.wait(1.6)"""


def _grid_labels(facts):
    (a, c), (b, d) = facts["basis_images"]
    final = rf"\det A={facts['determinant']}"
    if facts["determinant"] == 0:
        final += r"\quad\text{area collapses}"
    return rf"e_1\mapsto({a},{c})", rf"e_2\mapsto({b},{d})", final


def _grid_scene(facts: dict) -> str:
    (a, b), (c, d) = facts["matrix"]
    scale = 1.35 / max(1, abs(a) + abs(b), abs(c) + abs(d))
    matrix_label = rf"A=\begin{{pmatrix}}{a}&{b}\\{c}&{d}\end{{pmatrix}}"
    first_label, second_label, final = _grid_labels(facts)
    footer = facts.get("layout", {}).get("label_result", 0)
    return f"""title = Text("How a matrix transforms a grid", font_size=37).to_edge(UP, buff=0.42)
header = MathTex({matrix_label!r}, font_size=32).next_to(title, DOWN, buff=0.18)
scale = {scale!r}
origin = DOWN * 0.31
plane = NumberPlane(x_range=[-2, 2, 1], y_range=[-2, 2, 1],
    x_length=scale * 4, y_length=scale * 4, background_line_style={{"stroke_opacity": 0.38}})
plane.move_to(origin)
ghost = plane.copy().set_opacity(0.23)
first = Arrow(origin, origin + RIGHT * scale, buff=0, color=BLUE, stroke_width=7)
second = Arrow(origin, origin + UP * scale, buff=0, color=YELLOW, stroke_width=7)
before = Text("Track the two basis vectors", font_size=28).to_edge(DOWN)
after = VGroup(MathTex({first_label!r}, font_size=35, color=BLUE),
               MathTex({second_label!r}, font_size=35, color=YELLOW),
               MathTex({final!r}, font_size=35, color=WHITE)).arrange(RIGHT, buff=0.6).to_edge(DOWN, buff={0.5 + footer!r})
self._mg_roles = dict(label_title=title, label_matrix=header, grid=plane,
                      label_basis_first=after[0], label_basis_second=after[1], label_result=after[2])
self._mg_step = "draw_original_grid"
self.play(Write(title), FadeIn(header), Create(plane))
self.add(ghost)
self._mg_step = "mark_basis_vectors"
self.play(GrowArrow(first), GrowArrow(second), Write(before))
transformable = VGroup(plane, first, second)
self._mg_step = "transform_grid"
self.play(transformable.animate.apply_matrix([[{a}, {b}], [{c}, {d}]], about_point=origin), run_time=2.1)
self._mg_step = "show_basis_images"
self.play(ReplacementTransform(before, after))
self.wait(1.6)"""


def _riemann_summary(facts, wrap=False):
    left, right = map(fraction_latex, facts["interval"])
    total = rf"\text{{Rectangle sum}}={fraction_latex(facts['sum'])}"
    exact = rf"\int_{{{left}}}^{{{right}}} f(x)\,dx={fraction_latex(facts['integral'])}"
    if wrap:
        return rf"\begin{{gathered}}{total}\\{exact}\end{{gathered}}"
    return rf"{total}\qquad {exact}"


def _riemann_scene(facts: dict) -> str:
    coefficient, degree = Fraction(facts["coefficient"]), facts["degree"]
    left, right = map(Fraction, facts["interval"])
    width = Fraction(facts["width"])
    bound = [float(coefficient*x**degree) for x in (left, right)] + [0.0]
    ymin, ymax = min(bound), max(bound)
    pad = max((ymax-ymin)/6, 0.25)
    title = f"{facts['count']} {facts['method']} Riemann rectangles"
    return f"""title = Text({title!r}, font_size=37).to_edge(UP, buff=0.45)
axes = Axes(x_range=[{float(left)!r}, {float(right)!r}, {float(width)!r}],
    y_range=[{ymin-pad!r}, {ymax+pad!r}, {pad!r}], x_length=8.5, y_length=4.3, tips=False)
curve = axes.plot(lambda x: ({coefficient.numerator} / {coefficient.denominator})*x**{degree},
    x_range=[{float(left)!r}, {float(right)!r}, {float(right-left)/100!r}], color=BLUE)
{_riemann_overlay(facts)}
self._mg_roles = dict(label_title=title, label_result=summary, curve=curve, points=points, rectangles=rectangles)
self._mg_step = "plot_function"
self.play(Write(title), Create(axes), Create(curve))
{_riemann_animation()}"""


def _riemann_overlay(facts):
    left = Fraction(facts["interval"][0])
    width = Fraction(facts["width"])
    bars = [(float(left + i*width), float(left + (i+1)*width), float(Fraction(x)), float(Fraction(y)))
            for i, (x, y) in enumerate(zip(facts["samples"], facts["heights"]))]
    footer = facts.get("layout", {}).get("label_result", 0)
    summary = _riemann_summary(facts, wrap=footer == "wrap")
    footer = 0 if footer == "wrap" else footer
    return f"""rectangles, points = VGroup(), VGroup()
for a, b, x, y in {bars!r}:
    color = TEAL if y >= 0 else RED
    if y == 0:
        rectangles.add(Line(axes.c2p(a, 0), axes.c2p(b, 0), color=color))
    else:
        shape = Polygon(axes.c2p(a, 0), axes.c2p(b, 0), axes.c2p(b, y), axes.c2p(a, y),
                        color=color, fill_opacity=0.38, stroke_width=2)
        rectangles.add(shape)
    points.add(Dot(axes.c2p(x, y), color=YELLOW, radius=0.065))
summary = MathTex({summary!r}, font_size=34).to_edge(DOWN, buff={0.48 + footer!r})"""


def _riemann_animation():
    return """self._mg_step = "mark_sample_points"
self.play(LaggedStart(*(FadeIn(dot) for dot in points), lag_ratio=0.17))
self._mg_step = "build_signed_rectangles"
self.play(LaggedStart(*(Create(bar) for bar in rectangles), lag_ratio=0.18))
self.bring_to_front(curve, points)
self._mg_step = "compare_sum_with_integral"
self.play(Write(summary))
self.wait(1.7)"""


def _convolution_labels(facts, wrap=False):
    signal, kernel, result = facts["signal"], facts["kernel"], facts["result"]
    equations = []
    for index, pairs in enumerate(facts["overlaps"]):
        factors = [rf"({signal[i]})\times({kernel[j]})" for i, j, _ in pairs]
        if wrap and len(factors) > 2:
            split = (len(factors) + 1) // 2
            first, last = " + ".join(factors[:split]), " + ".join(factors[split:])
            equation = rf"\begin{{aligned}}y[{index}]&={first}\\&\quad+{last}={result[index]}\end{{aligned}}"
        else:
            equation = f"y[{index}] = {' + '.join(factors)} = {result[index]}"
        equations.append(equation)
    return equations, rf"x*h=\left[{', '.join(map(str, result))}\right]"


def _convolution_scene(facts: dict) -> str:
    signal, kernel, result = facts["signal"], facts["kernel"], facts["result"]
    layout = facts.get("layout", {})
    kernel_label_y = -0.56 + layout.get("label_kernel", 0)
    offset = layout.get("label_result", 0)
    equations, result_tex = _convolution_labels(facts, wrap=offset == "wrap")
    offset = 0 if offset == "wrap" else offset
    result_y = -3.07 + offset
    return f"""signal, kernel, result = {signal!r}, {kernel!r}, {result!r}
overlaps, equations = {facts['overlaps']!r}, {equations!r}
spacing = min(1.0, 11.2 / (len(result) + len(kernel) - 1))
first_slot = (len(kernel) - len(result)) * spacing / 2

def point(index, height):
    return RIGHT * (first_slot + index * spacing) + UP * height

def tile(value, index, height, color):
    box = RoundedRectangle(width=spacing * 0.86, height=0.52, corner_radius=0.10,
                           color=color, stroke_width=2, fill_opacity=0.14)
    label = MathTex(str(value), font_size=29, color=color)
    return VGroup(box, label).move_to(point(index, height))

title = Text("Discrete convolution", font_size=42).to_edge(UP, buff=0.38)
signal_label = Tex("Signal $x[i]$", color=BLUE, font_size=32).move_to(UP * 2.25)
kernel_label = Tex("Kernel $h[i]$", color=YELLOW, font_size=32).move_to(UP * {kernel_label_y!r})
output_label = Tex("Output $y[k]$", color=GREEN, font_size=32).move_to(DOWN * 1.25)
tags = VGroup(*(MathTex(str(i), font_size=22, color=GREY_B).move_to(point(i, 1.84))
                for i in range(1 - len(kernel), len(result))))
signal_row = VGroup(*(tile(value, i, 1.45, BLUE) for i, value in enumerate(signal)))
kernel_row = VGroup(*(tile(value, j, 0.11, YELLOW) for j, value in enumerate(kernel)))
output_slots = VGroup(*(tile(r"\\cdot", k, -1.9, GREY_C) for k in range(len(result))))
caption = Tex("Flip the kernel around index $0$", font_size=32).move_to(UP * {result_y!r})
self._mg_roles = dict(label_title=title, label_signal=signal_label, label_kernel=kernel_label,
                      label_output=output_label, label_result=caption, signal=signal_row, kernel=kernel_row,
                      output=output_slots)
self._mg_step = "show_input_sequences"
self.play(Write(title), FadeIn(signal_label), FadeIn(tags), FadeIn(signal_row),
          FadeIn(kernel_label), FadeIn(kernel_row))
self.play(FadeIn(caption), FadeIn(output_label), FadeIn(output_slots))
flipped = Tex("Flipped kernel $h[k-i]$", color=YELLOW, font_size=32).move_to(kernel_label)
self._mg_step = "flip_kernel"
self.play(*(cell.animate.move_to(point(-j, 0.11)) for j, cell in enumerate(kernel_row)),
          Transform(kernel_label, flipped), run_time=0.85)
for k, pairs in enumerate(overlaps):
    self._mg_step = f"slide_and_multiply_{{k}}"
    if k:
        self.play(kernel_row.animate.shift(RIGHT * spacing), run_time=0.35)
    guides = VGroup(*(DashedLine(point(i, 1.16), point(i, 0.4),
                                 color=GREY_B, stroke_width=2) for i, _, _ in pairs))
    self._mg_roles["guides"] = guides
    selected = VGroup(*(SurroundingRectangle(cell, color=WHITE, buff=0.045, stroke_width=2)
                        for i, j, _ in pairs for cell in (signal_row[i], kernel_row[j])))
    equation = MathTex(equations[k], font_size=33).move_to(caption)
    if equation.width > 12:
        equation.scale_to_fit_width(12)
    answer = tile(result[k], k, -1.9, GREEN)
    self.play(FadeIn(guides), FadeIn(selected), Succession(FadeOut(caption), FadeIn(equation)), run_time=0.32)
    caption = self._mg_roles["label_result"] = equation
    self.wait(0.55 if len(result) <= 5 else 0.4)
    self.play(Transform(output_slots[k], answer), FadeOut(guides), FadeOut(selected), run_time=0.28)
    self.wait(0.18)
self._mg_step = "reveal_output"
final = MathTex({result_tex!r}, color=GREEN, font_size=37).move_to(caption)
self._mg_roles["label_result"] = final
self.play(Succession(FadeOut(caption), FadeIn(final)), run_time=0.5)
self.wait(1.65)"""


PLANNERS = {"secant_limit": secant_plan, "linear_grid": grid_plan, "riemann_sum": riemann_plan,
            "discrete_convolution": convolution_plan}
EMITTERS = {"secant_limit": _secant_scene, "linear_grid": _grid_scene, "riemann_sum": _riemann_scene,
            "discrete_convolution": _convolution_scene}


def visual_contract(plan: dict, *, layout=None) -> dict:
    operation = plan.get("operation")
    if plan.get("status") == "verified" and operation == "latex_formula":
        return {"family": operation, "required": {"hold": ["label_result"]},
                "text": {"hold": {"label_result": plan["facts"]["latex"]}}}
    if plan.get("status") != "verified" or operation not in EMITTERS:
        return {}
    facts = plan["facts"]
    wrap = (layout or {}).get("label_result") == "wrap"
    if operation == "secant_limit":
        step, roles, expected = "show_exact_tangent", ["curve", "base", "tangent"], _secant_answer(facts)
    elif operation == "linear_grid":
        step, roles = "show_basis_images", ["grid", "label_basis_first", "label_basis_second"]
        expected = _grid_labels(facts)[2]
    elif operation == "riemann_sum":
        step, roles = "compare_sum_with_integral", ["curve", "rectangles", "points"]
        expected = _riemann_summary(facts, wrap)
    else:
        step, roles, expected = "reveal_output", ["signal", "kernel", "output"], _convolution_labels(facts, wrap)[1]
    required = {step: ["label_title", "label_result", *roles]}
    if operation == "discrete_convolution":
        required.update({f"slide_and_multiply_{index}": ["label_kernel", "label_result"]
                         for index in range(len(facts["result"]))})
    text = {step: {"label_result": expected}}
    motion = {"shrink_secant_interval": ["moving"]} if operation == "secant_limit" else {}
    if operation == "linear_grid":
        first, second, _ = _grid_labels(facts)
        text[step].update(label_basis_first=first, label_basis_second=second)
    if operation == "discrete_convolution":
        text.update({f"slide_and_multiply_{index}": {"label_result": equation}
                     for index, equation in enumerate(_convolution_labels(facts, wrap)[0])})
        if len(facts["kernel"]) > 1:
            motion["flip_kernel"] = ["kernel"]
        motion.update({f"slide_and_multiply_{index}": ["kernel"]
                       for index in range(1, len(facts["result"]))})
    return {"family": operation, "required": required, "text": text, "motion": motion}


def scene_spec(plan: dict) -> dict | None:
    if plan.get("status") != "verified" or plan.get("operation") not in PLANNERS:
        return None
    family = plan["operation"]
    facts = plan["facts"]
    parameters = {
        "secant_limit": ("coefficient", "degree", "point"),
        "linear_grid": ("matrix",),
        "riemann_sum": ("coefficient", "degree", "interval", "count", "method"),
        "discrete_convolution": ("signal", "kernel"),
    }[family]
    operands = {key: facts[key] for key in parameters}
    if family == "secant_limit":
        operands["point"] = facts["point"][0]
    return {"version": 1, "operation": family, "parameters": operands,
            "beats": facts["steps"], "component": family}


def facts_from_spec(spec: dict) -> dict:
    operation, args = spec["operation"], spec["parameters"]
    if spec["version"] != 1 or operation != spec["component"] or operation not in PLANNERS:
        raise ValueError("Unsupported scene specification.")
    if operation == "secant_limit":
        operands = (args["coefficient"], args["degree"], args["point"])
    elif operation == "linear_grid":
        operands = tuple(value for row in args["matrix"] for value in row)
    elif operation == "riemann_sum":
        operands = (args["coefficient"], args["degree"], *args["interval"], args["count"], args["method"])
    else:
        operands = tuple(",".join(map(str, args[key])) for key in ("signal", "kernel"))
    facts = PLANNERS[operation](tuple(map(str, operands)))
    if facts["steps"] != spec["beats"]:
        raise ValueError("The requested beats do not match the checked construction.")
    return facts
