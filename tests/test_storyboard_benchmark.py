import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from manimgpt.config import ManimGPTError
from manimgpt.evaluation.storyboard_benchmark import (
    _checked_source, _oracle_result, _render_row, trial_prompt,
)
from manimgpt.manim import composed


CASE = {"id": "vector", "family": "geometry", "prompt": "Show vector addition for u=(2,1) and v=(1,2).",
        "oracle": {"sum": ["3", "3"]}}


class StoryboardBenchmarkTests(TestCase):
    def test_prompt_includes_repair_source_without_oracle(self):
        case = CASE | {"source": "old_scene = None"}
        self.assertIn(case["source"], trial_prompt(case))
        self.assertNotIn("3,3", trial_prompt(case))
        self.assertNotIn("oracle", trial_prompt(case))

    def test_compiled_source_requires_exact_prompt_bound_plan_and_bytes(self):
        plan, _ = composed.plan_request(CASE["prompt"], "two_routes")
        source = composed.emit_source(plan["ir"])
        generation = {"manim_ir": plan["ir"]}
        facts = _checked_source(CASE, source, generation)
        self.assertTrue(_oracle_result(CASE, facts))
        self.assertFalse(_oracle_result(CASE, facts | {"sum": ["0", "0"]}))
        with self.assertRaises(ManimGPTError):
            _checked_source(CASE, "print('extra')\n" + source, generation)
        with self.assertRaises(ManimGPTError):
            _checked_source(CASE | {"prompt": CASE["prompt"].replace("(2,1)", "(2,2)")}, source, generation)

    def test_python_requires_separate_approval_and_refuses_stale_hash(self):
        source = "from manim import *\nclass Draft(Scene):\n    def construct(self):\n        pass\n"
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            draft = folder / "drafts" / CASE["id"] / "python"
            draft.mkdir(parents=True)
            (draft / "scene.py").write_bytes(source.encode())
            (draft / "generation.json").write_text(json.dumps({"variant": "improved"}), encoding="utf-8")
            digest = sha256(source.encode()).hexdigest()
            row = CASE | {"condition": "python", "source_sha256": digest,
                          "files": {name: sha256((draft / name).read_bytes()).hexdigest()
                                    for name in ("scene.py", "generation.json")}}
            with patch("manimgpt.evaluation.storyboard_benchmark.render_approved") as render:
                metrics, _, _ = _render_row(folder, folder, CASE, row, {})
                self.assertEqual(metrics["status"], "needs_source_review")
                with self.assertRaises(ManimGPTError):
                    _render_row(folder, folder, CASE, row, {"vector/python": {"sha256": "0" * 64, "scene": "Draft"}})
                render.assert_not_called()
