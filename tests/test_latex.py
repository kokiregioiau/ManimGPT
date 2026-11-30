import unittest

from manimgpt.manim.latex import fraction_latex, monomial_latex, validate_formula
from manimgpt.manim.verified import emit_source, verify_request


class LatexTests(unittest.TestCase):
    def test_direct_paste_preserves_latex_and_uses_mathtex(self):
        expression = r"\int_0^1 x\,dx=\frac{1}{2}"
        for prompt in (f"Typeset LaTeX: {expression}", f"$${expression}$$", rf"Show formula \[{expression}\]"):
            result = verify_request(prompt)
            self.assertEqual(result["facts"]["latex"], expression)
            self.assertIn("MathTex", emit_source(result))
        self.assertEqual(fraction_latex("-3/2"), r"-\frac{3}{2}")
        self.assertEqual(monomial_latex(-1, 4), "-x^{4}")

    def test_allowlist_covers_nested_math_and_manim_glyph_groups(self):
        validate_formula(r"\begin{pmatrix}1&2\\3&4\end{pmatrix}", "align*")
        validate_formula(r"\left[\begin{array}{c}\quad \\\quad \\\end{array}\right.", "align*")
        validate_formula(r"\begin {array}{rr}1&2\\3&4\end {array}", "align*")
        groups = r"\special{dvisvgm:raw <g id='unique000'>}x\special{dvisvgm:raw </g>}"
        validate_formula(groups, "align*", manim_groups=True)
        with self.assertRaisesRegex(ValueError, "Unsupported LaTeX command"):
            validate_formula(groups, "align*")
        with self.assertRaisesRegex(ValueError, "Unsupported LaTeX command"):
            validate_formula(r"\input{other}", "align*")
        with self.assertRaisesRegex(ValueError, "Unsupported LaTeX environment document"):
            validate_formula(r"\begin{document}x\end{document}", "align*")
        with self.assertRaisesRegex(ValueError, "Unsupported LaTeX command"):
            validate_formula(r"\begin{array}{c}\input{other}\end{array}", "align*")
