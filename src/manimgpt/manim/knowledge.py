"""Original Manim CE notes organized by mathematical visualization technique."""

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Technique:
    id: str
    title: str
    cues: tuple[str, ...]
    beats: str
    api: str


API_VERSION = "0.21.0"
API_SOURCE = "https://github.com/ManimCommunity/manim/tree/v0.21.0"
API_CARDS = (
    ("vectors", r"\bvectors?\b|\bnumberplane\b|\bgrid_unit_size\b|\bcoordinate plane\b",
     "NumberPlane(x_range=[-4,4,1], y_range=[-4,4,1], x_length=6, y_length=6).shift(LEFT*2). "
     "Arrow(start=plane.c2p(0,0), end=plane.c2p(2,1), buff=0). Use the third range item for the step. "
     "Compute vector sums numerically. TransformFromCopy(v, target) keeps the original arrow."),
    ("graphs", r"\bplots?\b|\bgraphs?\b|\bsecants?\b|\bderivativ\w*\b|\btangents?\b",
     "axes = Axes(x_range=[-3,3,1], y_range=[-2,8,2]); curve = axes.plot(lambda x: x*x). "
     "Put a point on the graph as Dot(axes.c2p(x, f(x))). Use explicit coordinates and a numeric derivative."),
    ("equations", r"\blatex\b|\bequations?\b|\bmathtex\b|\bexpan\w*\b|\bmatrix\b|\bfactor\w*\b",
     r'eq = MathTex(r"\frac{1}{2}+\frac{1}{2}=1").to_edge(UP); self.play(Write(eq)). '
     "Place the equation before its reveal. Use TransformMatchingTex(old, new) for corresponding LaTeX parts."),
    ("camera", r"\bzoom\b|\bcamera\b|\bclose[- ]up\b",
     "Use MovingCameraScene for a moving camera. Save self.camera.frame first, animate its scale and position, "
     "then restore it with Restore(self.camera.frame)."),
)


TECHNIQUES = (
    Technique("secant-tangent", "A parameter drives the secant",
              (r"secants?", r"tangents?", r"derivativ\w*", r"differentiation"),
              "Plot the function, anchor one point, move a second point toward it, then reveal the exact tangent.",
              "Use Axes.plot, Axes.c2p and ValueTracker. Compute the final derivative exactly."),
    Technique("linear-grid", "Read a linear map from its basis vectors",
              (r"linear transformation", r"matrix", r"basis vectors?", r"shear", r"determinant"),
              "Keep the original grid faint. Highlight the two basis vectors, transform them with the grid, then label their images.",
              "Use NumberPlane(x_range=[min, max, step], y_range=[min, max, step]) and Create for animations. "
              "Pass a numeric array or nested list to apply_matrix with about_point=plane.c2p(0, 0). "
              "Use the Matrix mobject only to display entries. The basis images are the matrix columns."),
    Technique("convolution", "Slide, multiply, accumulate",
              (r"convolution", r"kernel", r"sliding dot product", r"impulse response"),
              "Flip the kernel before sliding it. Highlight matching indices, show their products, then reveal the sum at the current output index.",
              "Use a VGroup for the kernel and animate.shift for sliding. For linear convolution use h[k-i] and len(x)+len(h)-1 outputs."),
    Technique("epicycles", "Connect rotating vectors tip to tail",
              (r"fourier", r"epicycles?", r"rotating (?:vectors?|arrows?)", r"complex coefficients?"),
              "Animate a common time parameter. Keep each vector's tail attached to the previous tip, and trace the final tip.",
              "Use ValueTracker, line updaters and TracedPath. Keep the number of paths small."),
    Technique("riemann", "Compare area and its sampled approximation",
              (r"riemann", r"rectangles? under", r"area under", r"definite integral"),
              "Draw the function on the requested interval. Mark the sample points and reveal the requested rectangles.",
              "Pass the plotted graph to axes.get_riemann_rectangles(graph, x_range=[a, b], dx=step). Match the requested sampling."),
    Technique("algebra-rewrite", "Reveal the invariant across expressions",
              (r"factor\w*", r"expansion", r"expand", r"algebraic identity", r"complete the square"),
              "Show the initial expression, color the terms that correspond, and pause after each equality-preserving step.",
              "Use MathTex for expressions, VGroup for layout and ReplacementTransform between steps."),
    Technique("iteration", "Make one iteration visible before repeating",
              (r"newton(?:'s|’s)?", r"iteration", r"iterative", r"fixed point", r"convergence"),
              "Mark the current estimate, show the rule geometrically, reveal the next value, then repeat.",
              "Use Axes.c2p, Dot and Line. Derive the next value from the same quantities used for the geometry."),
    Technique("focus", "Establish context before zooming",
              (r"camera", r"zoom", r"pan", r"close.up"),
              "Show the overall layout first, move the camera to one object, then return to the establishing frame.",
              "Use MovingCameraScene, self.camera.frame.save_state(), frame.animate and Restore."),
)


def techniques_for(prompt: str) -> list[dict]:
    ranked = []
    for card in TECHNIQUES:
        matches = sum(bool(re.search(rf"\b(?:{cue})\b", prompt, re.IGNORECASE)) for cue in card.cues)
        if matches:
            ranked.append((matches, card))
    ranked.sort(key=lambda entry: -entry[0])
    return [{key: value for key, value in asdict(card).items() if key != "cues"}
            for _, card in ranked[:2]]


def prompt_guidance(cards: list[dict]) -> str:
    if not cards:
        return ""
    return "\nManim CE techniques for this task:\n" + "\n".join(
        f"- {card['beats']} {card['api']}" for card in cards)


def api_examples(prompt: str, version: str) -> list[dict]:
    if version != API_VERSION:
        return []
    ranked = [(len(re.findall(pattern, prompt, re.I)), name, example) for name, pattern, example in API_CARDS]
    ranked.sort(key=lambda card: -card[0])
    return [{"id": name, "example": example, "source": API_SOURCE}
            for count, name, example in ranked[:2] if count]
