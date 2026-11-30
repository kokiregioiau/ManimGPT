import re

from manimgpt.experts.registry import EXPERTS

# Intent rules have explicit precedence. Scene construction is the fallback for a prompt with no match.
RULES = {
    "repair": r"\b(repair|debug|fix|correct|unclosed|indentation|traceback|\w*error|unavailable)\b",
    "proof": r"\b(proof|prove|storyboard|contradiction|inductive)\b",
    "latex": r"(?:\\(?:frac|cdot|begin|sqrt|sum)\b|\b(?:latex|mathtex|tex|typeset|subscript|summation|numerator)\b)",
    "calculus": r"\b(derivative|integral|limits?|secant|stationary|tangent slope|instantaneous|product rule)\b",
    "sequencing": r"\b(stagger\w*|caption|crossfade|transition|delay|synchroniz\w*|fade it in|lay out|exchange)\b",
    "geometry": r"\b(bisector|orthocenter|perpendicular|polygon|triangle|trapezoid|reflection|quadrilateral|vertices|central angle|\w+-gon)\b",
    "algebra": r"\b(number line|ratio|equation|factor\w*|tens|polynomial|inequality|logarithm|exponent|quadratic)\b",
}
PATTERNS = {label: re.compile(pattern, re.IGNORECASE) for label, pattern in RULES.items()}


def rule_rank(prompt: str) -> list[str]:
    matches = [label for label, pattern in PATTERNS.items() if pattern.search(prompt)]
    return matches + ["manim-api"] + [label for label in EXPERTS if label not in matches and label != "manim-api"]
