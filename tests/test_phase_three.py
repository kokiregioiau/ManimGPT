import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from manimgpt.config import ManimGPTError
from manimgpt.experts.registry import EXPERTS
from manimgpt.routing.baselines import rule_rank
from manimgpt.routing.data import load_routing_data
from manimgpt.routing.prompt_router import FEATURE_SCHEMA, FORMAT, PromptRouter


class RoutingDataTests(unittest.TestCase):
    def test_construction_disjoint_splits_and_all_experts(self):
        splits, provenance = load_routing_data()
        self.assertEqual({name: len(rows) for name, rows in splits.items()},
                         {"train": 64, "validation": 32, "test": 32, "challenge": 40})
        constructions = [{row.construction for row in rows} for rows in splits.values()]
        self.assertEqual(len(set.union(*constructions)), sum(map(len, constructions)))
        for rows in splits.values():
            self.assertEqual({row.label for row in rows}, set(EXPERTS))
        self.assertEqual(len(provenance["splits"]["train"]["sha256"]), 64)

    def test_rule_ranking_is_unique_with_explicit_precedence(self):
        ranks = rule_rank("Fix the MathTex NameError in my proof scene")
        self.assertEqual(ranks[:3], ["repair", "proof", "latex"])
        self.assertCountEqual(ranks, EXPERTS.keys())


class PortableRouterTests(unittest.TestCase):
    def payload(self):
        return {"format": FORMAT, "feature_schema": FEATURE_SCHEMA, "labels": sorted(EXPERTS),
                "terms": ["triangle"], "idf": [2.0], "intercept": [0.0] * len(EXPERTS),
                "coefficients": [[2.0 if expert == "geometry" else 0.0] for expert in sorted(EXPERTS)]}

    def test_load_and_rank_top_two(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "router.json"
            path.write_text(json.dumps(self.payload()), encoding="utf-8")
            router = PromptRouter.load(path)
            result = router.route("Triangle TRIANGLE", 2)
            self.assertEqual(result["known_terms"], 1)
            self.assertEqual([candidate["expert"] for candidate in result["candidates"]], ["geometry", "algebra"])
            self.assertAlmostEqual(sum(router.predict("triangle")[0].values()), 1.0)

    def test_unknown_prompt_reports_zero_feature_evidence(self):
        router = PromptRouter(self.payload())
        scores, evidence = router.predict("zzqqxx")
        self.assertEqual(evidence, 0)
        self.assertTrue(all(value == 1 / len(EXPERTS) for value in scores.values()))
        with self.assertRaisesRegex(ManimGPTError, "nonempty"):
            router.route("  ")

    def test_rejects_invalid_numeric_shapes_and_values(self):
        for data in ({"idf": [float("nan")]}, {"coefficients": [[1.0]]}, {"intercept": [True] * len(EXPERTS)}):
            with self.subTest(data=data), self.assertRaises(ManimGPTError):
                PromptRouter(self.payload() | data)
