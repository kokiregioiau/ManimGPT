import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from manimgpt.evaluation.suite import read_suite
from manimgpt.manim import composed, vector_storyboard as vectors
from manimgpt.manim.knowledge import api_examples
from manimgpt.manim.render_check import pinned_api_issues
from manimgpt.studio import generate_scene


PROMPT = ("Animate the addition of two planar vectors on a coordinate plane. "
          "Show u=(2,1), v=(1,2), and u+v=(3,3). Move a copy of v so its tail meets the head of u. "
          "Display the vector sum in MathTex and hold the final frame.")


class VectorStoryboardTests(TestCase):
    def test_frozen_geometry_prompts_match_the_independent_oracle(self):
        suite = Path(__file__).resolve().parents[1] / "benchmarks" / "hosted-storyboard-v1.json"
        data, _ = read_suite(suite)
        for case in data["cases"]:
            if case["family"] == "geometry":
                with self.subTest(case=case["id"]):
                    plan, _ = composed.plan_request(case["prompt"])
                    self.assertEqual(plan["facts"]["sum"], case["oracle"]["sum"])

    def test_previous_vector_plan_can_be_replayed(self):
        u, v = vectors.point(["2", "1"]), vectors.point(["1", "2"])
        old = vectors.build(u, v, "head_to_tail", version=1)
        self.assertIn("Write(label_equation)", composed.emit_source(json.loads(json.dumps(old))))
    def test_pinned_api_detects_bad_grid_keyword_in_generated_python(self):
        bad = "import manim as m\nplane = m.NumberPlane(grid_unit_size=1)"
        self.assertIn("grid_unit_size", pinned_api_issues(bad)[0])
        scoped = "from manim import *\ndef build(NumberPlane):\n    return NumberPlane(grid_unit_size=1)"
        self.assertEqual(pinned_api_issues(scoped), [])
        examples = api_examples("Animate vector addition on a coordinate plane.", "0.21.0")
        self.assertEqual([card["id"] for card in examples], ["vectors"])
        self.assertEqual(api_examples("Animate vector addition.", "0.22.1"), [])

    def test_all_approaches_match_math_and_compile(self):
        for approach in vectors.APPROACHES:
            with self.subTest(approach=approach):
                plan, needs_model = composed.plan_request(PROMPT, approach)
                self.assertFalse(needs_model)
                self.assertEqual(plan["facts"]["sum"], ["3", "3"])
                spec = plan["ir"]
                source, source_map = vectors.compile_source(json.loads(json.dumps(spec)))
                compile(source, "scene.py", "exec")
                self.assertEqual(spec["objects"]["result"]["end"], ["3", "3"])
                self.assertNotIn("grid_unit_size", source)
                self.assertIn("self.add(label_equation)\n        self.play(", source)
                self.assertEqual(set(source_map["beats"]), {beat["id"] for beat in spec["beats"]})
                self.assertIn("label_equation", composed.visual_contract(spec)["required"]["sum"])
                if approach == "head_to_tail":
                    self.assertEqual(spec["objects"]["v_copy"]["start"], ["2", "1"])
                    self.assertIn("v", spec["beats"][1]["after"])
                if approach == "two_routes":
                    self.assertEqual(spec["objects"]["u_copy"]["start"], ["1", "2"])
                    self.assertIn("v_copy", composed.visual_contract(spec)["absent"]["reverse_route"])

    def test_degenerate_exact_vectors_and_inconsistent_requests(self):
        prompt = "Show vector addition u=(-1/2,0) and v=(1/2,0)."
        plan, needs_model = composed.plan_request(prompt)
        self.assertTrue(needs_model)
        self.assertEqual(plan["ir"]["objects"]["result"]["kind"], "point")
        self.assertEqual(plan["facts"]["sum"], ["0", "0"])
        zero, _ = composed.plan_request("Show vector addition u=(0,0) and v=(-3,2).", "head_to_tail")
        self.assertEqual(zero["ir"]["objects"]["u"]["kind"], "point")
        self.assertEqual(composed.visual_contract(zero["ir"])["motion"]["first_route"], [])
        for invalid in (PROMPT.replace("3,3", "3,2"), prompt.replace("1/2", "1/0"),
                        prompt.replace("-1/2", "9")):
            with self.subTest(prompt=invalid):
                result, _ = composed.plan_request(invalid)
                self.assertEqual(result["status"], "needs_clarification")

    def test_modified_contract_is_rejected_and_studio_saves_a_storyboard(self):
        with TemporaryDirectory() as directory:
            result = generate_scene(Path(directory), PROMPT, variant="composed", storyboard_approach="head_to_tail")
            self.assertTrue(result["passed"])
            self.assertEqual(result["model"], None)
            artifact = json.loads((Path(result["run"]) / "storyboard.json").read_bytes())
            damaged = deepcopy(artifact["plan"])
            damaged["objects"]["result"]["end"] = ["2", "2"]
            with self.assertRaisesRegex(ValueError, "differ"):
                vectors.validate(damaged)
