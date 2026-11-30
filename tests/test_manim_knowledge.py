import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from manimgpt.config import load_config
from manimgpt.manim.knowledge import prompt_guidance, techniques_for
from manimgpt.manim.render_check import render_issues
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.manim.verified import emit_source, verify_request
from manimgpt.studio import generate_scene, render_approved


class ManimKnowledgeTests(unittest.TestCase):
    def test_matches_convolution_and_fourier_separately(self):
        cards = techniques_for("Explain convolution with a sliding kernel.")
        self.assertEqual([card["id"] for card in cards], ["convolution"])
        self.assertEqual(techniques_for("Explain Fourier epicycles.")[0]["id"], "epicycles")
        self.assertIn("Manim CE", prompt_guidance(cards))
        self.assertEqual(techniques_for("Draw a happy cat."), [])

    def test_secant_limit_uses_the_requested_point_and_exact_polynomial(self):
        result = verify_request("Show how a secant line approaches the tangent to -3/2*x³ at x=-1/2.")
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["facts"]["point"], ["-1/2", "3/16"])
        self.assertEqual(result["facts"]["slope"], "-9/8")
        source = emit_source(result)
        self.assertTrue(inspect_source(source)["scene_classes"])
        self.assertIn("m = -9 / 8", source)
        self.assertEqual(verify_request("Show a secant approaching a tangent")["status"], "needs_clarification")

    def test_grid_plans_basis_columns_and_negative_determinant(self):
        result = verify_request("Apply matrix [[2, 1], [3, 0]] to the grid.")
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["facts"]["basis_images"], [[2, 3], [1, 0]])
        self.assertEqual(result["facts"]["determinant"], -3)
        self.assertIn("apply_matrix([[2, 1], [3, 0]]", emit_source(result))

    def test_port_diagnostic_is_specific_to_manim_gl(self):
        for source in ("from manim_imports_ext import *", "import manimlib as ml"):
            self.assertIn("ManimGL", render_issues(source)[0])

    def test_asymmetric_convolution_uses_flipped_kernel_and_full_output(self):
        prompt = "Animate the discrete convolution of [1, 2, -1] with [2, 1, -2]."
        result = verify_request(prompt)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["facts"]["result"], [2, 5, -2, -5, 2])
        self.assertEqual(result["facts"]["overlaps"][2], [[0, 2, -2], [1, 1, 2], [2, 0, -2]])
        source = emit_source(result)
        self.assertIn("point(-j, 0.11)", source)
        self.assertIn(r"y[2] = (1)\\times(-2) + (2)\\times(1) + (-1)\\times(2) = -2", source)
        self.assertEqual(inspect_source(source)["scene_classes"], ["VerifiedScene"])
        self.assertEqual(verify_request(prompt[:-1] + " and zoom in.")["status"], "unsupported")
        self.assertEqual(verify_request("Visualize discrete convolution")["status"], "needs_clarification")
        self.assertEqual(verify_request("Convolve [10] with [1]")["status"], "needs_clarification")
        self.assertEqual(verify_request("Convolve [0] with [1, -2]")["facts"]["result"], [0, 0])

    def test_riemann_sum_verifies_count_sampling_and_signed_integral(self):
        result = verify_request("Animate y=x^2 from x=0 to x=2 and show four left Riemann rectangles.")
        facts = result["facts"]
        self.assertEqual(facts["samples"], ["0", "1/2", "1", "3/2"])
        self.assertEqual((facts["sum"], facts["integral"]), ("7/4", "8/3"))
        other = verify_request("Show 2 midpoint Riemann rectangles for -x² on [0, 2].")["facts"]
        self.assertEqual(other["samples"], ["1/2", "3/2"])
        self.assertEqual((other["sum"], other["integral"]), ("-5/2", "-8/3"))
        self.assertTrue(inspect_source(emit_source(result))["scene_classes"])

    def test_regular_render_does_not_call_the_cloud_critic(self):
        project_root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            project = Path(folder)
            generated = generate_scene(project, "Apply matrix [[1, 1], [0, 1]] to the grid.")
            response = {"error": None, "cases": [{"status": "passed", "video": str(project / "output.mp4")}]}
            with (patch("manimgpt.studio.load_config", side_effect=lambda _, name: load_config(project_root, name)),
                  patch("manimgpt.studio.render_issues", return_value=[]),
                  patch("manimgpt.manim.render_worker.render_sources", return_value=response),
                  patch("manimgpt.manim.vision_critic.critique_video") as critic):
                result = render_approved(project, Path(generated["run"]), generated["source_sha256"], "VerifiedScene")
                critic.assert_not_called()
                self.assertEqual(result["vision_review"]["status"], "disabled")
