import json
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from manimgpt.evaluation.composed_pilot import expected_facts
from manimgpt.manim import composed
from manimgpt.studio import generate_scene, local_scene_plan
from manimgpt.ui.data import generation


PROMPT = ("Animate a secant becoming a tangent for f(x)=x^2 at x=1, "
          "then show 4 left Riemann rectangles on [0, 2] on the same axes.")
PARAPHRASE = ("For f(x)=x^2, draw the tangent at x=1 using a secant, "
              "then draw four left rectangles over [0, 2] on the same axes.")


class ComposedTests(TestCase):
    def setUp(self):
        self.plan, _ = composed.plan_request(PROMPT)
        self.spec = self.plan["ir"]

    def test_studio_exposes_ir_and_facts_without_loading_the_model(self):
        with TemporaryDirectory() as tmp, patch("manimgpt.studio.load_backend") as backend:
            project = Path(tmp)
            result = generate_scene(project, PROMPT, variant="composed")
            backend.assert_not_called()
            self.assertTrue(result["passed"])
            saved = generation(project, Path(result["run"]).name)
            self.assertEqual(saved["decision"]["ir"], self.spec)
            self.assertEqual(saved["decision"]["facts"]["riemann_sum"]["sum"], "7/4")
            self.assertEqual(saved["checks"]["scene_classes"], ["ComposedScene"])

    def test_one_axes_and_two_checked_beats(self):
        source = composed.emit_source(self.spec)
        self.assertEqual(source.count("axes = Axes("), 1)
        self.assertEqual(source.count("curve = axes.plot("), 1)
        self.assertLess(source.index('self._mg_step = "clear_tangent"'),
                        source.index('self._mg_step = "mark_sample_points"'))
        self.assertIn("Succession(FadeOut(message), FadeIn(exact))", source)
        self.assertEqual(source, composed.emit_source(json.loads(json.dumps(self.spec))))
        contract = composed.visual_contract(self.spec)
        self.assertIn("label_tangent", contract["absent"]["clear_tangent"])
        self.assertEqual(contract["motion"]["shrink_secant_interval"], ["moving"])

    def test_rejects_invalid_version_reference_and_operands(self):
        fields = (
            (("version",), True), (("graph", "degree"), "2"), (("graph", "coefficient"), "1/0"),
            (("steps", 0, "graph"), "unknown"), (("steps", 0, "point"), "3"),
            (("steps", 1, "count"), True), (("steps", 1, "method"), "simpson"),
            (("steps", 1, "answer"), "8/3"),
        )
        for path, value in fields:
            invalid = deepcopy(self.spec)
            item = invalid
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.subTest(path=path), self.assertRaises((ValueError, ZeroDivisionError)):
                composed.validate(invalid)
        with self.assertRaisesRegex(ValueError, "secant first"):
            composed.validate(self.spec | {"steps": self.spec["steps"][::-1]})

    def test_model_is_constrained_and_wrong_answers_are_rejected(self):
        def planner(proposal):
            return patch("manimgpt.manim.composed.complete", return_value=(
                json.dumps(proposal), {"finish_reason": "eos", "context_truncated": False}))

        self.assertIsNone(local_scene_plan(PARAPHRASE, "composed"))
        self.assertIsNotNone(local_scene_plan(PROMPT, "composed"))
        with planner(self.spec) as mocked:
            accepted, _, _ = composed.model_plan(object(), PARAPHRASE, self.plan)
            self.assertEqual(accepted["ir"], self.spec)
            self.assertIn("grammar", mocked.call_args.args[3])
        changed = deepcopy(self.spec)
        changed["steps"][1]["method"] = "right"
        with planner(changed):
            rejected, _, _ = composed.model_plan(object(), PARAPHRASE, self.plan)
            self.assertEqual(rejected["status"], "needs_clarification")
            self.assertNotIn("ir", rejected)

    @skipUnless(find_spec("sympy"), "symbolic verifier dependencies are optional")
    def test_pilot_reference_operands_and_independent_oracle(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "composed-pilot-v1.json"
        for row in json.loads(fixture.read_bytes())["cases"]:
            with self.subTest(case=row["id"]):
                actual, _ = composed.plan_request(row["prompt"])
                self.assertEqual(actual["status"], row["expected_status"])
                if "expected" in row:
                    self.assertEqual(actual["ir"], row["expected"])
                    for kind, facts in expected_facts(row["expected"]).items():
                        for key, expected in facts.items():
                            self.assertEqual(actual["facts"][kind][key], expected)
