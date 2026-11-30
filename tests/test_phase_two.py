import json
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from manimgpt.config import ManimGPTError
from manimgpt.dataset.schema import FAMILIES, load_corpus
from manimgpt.dataset.split import audit_splits
from manimgpt.evaluation.benchmark import benchmark
from manimgpt.evaluation.suite import DEFAULT_SUITE, read_suite
from manimgpt.manim.math_verify import verify_math


class CorpusTests(unittest.TestCase):
    def test_all_families_in_construction_disjoint_splits(self):
        splits = audit_splits(load_corpus().examples)
        self.assertEqual({name: len(items) for name, items in splits.items()},
                         {"train": 64, "validation": 32, "test": 32})
        for subcorpus in splits.values():
            self.assertEqual({row.family for row in subcorpus}, FAMILIES)

    def test_number_only_duplication_across_splits_fails(self):
        first, second, *_ = load_corpus().examples
        with self.assertRaisesRegex(ManimGPTError, 'normalized_source'):
            audit_splits((first, replace(second, construction="other", split="test")))


class MathTests(unittest.TestCase):
    def test_derivative_passes_and_wrong_derivative_fails(self):
        claim = {"operation": "derivative", "expression": "3*x**3", "expected": "9*x**2", "arguments": []}
        self.assertEqual(verify_math(claim)["status"], "passed")
        self.assertEqual(verify_math(claim | {"expected": "9*x"})["status"], "failed")

    def test_exact_integral_substitution_and_equation(self):
        checks = [("integral", "x/2", "1", ["0", "2"]), ("substitute", "(x+1)**2", "9", ["2"]),
                  ("equation", "3*x", "12", ["4"])]
        for operation, expression, expected, args in checks:
            with self.subTest(operation=operation):
                claim = {"operation": operation, "expression": expression, "expected": expected, "arguments": args}
                self.assertEqual(verify_math(claim)["status"], "passed")

    def test_unsupported_expression_and_large_powers_fail(self):
        for expression in ("f(x)", "x.real", "x**10", "1/(x+1)"):
            with self.subTest(expression=expression), self.assertRaises(ManimGPTError):
                verify_math({"operation": "identity", "expression": expression, "expected": "1", "arguments": []})


class SuiteTests(unittest.TestCase):
    def test_frozen_suite_and_smoke_compatibility(self):
        directory = Path(__file__).resolve().parents[1] / "benchmarks"
        frozen, digest = read_suite(directory / DEFAULT_SUITE)
        self.assertEqual(len(frozen["cases"]), 35)
        self.assertEqual(len(digest), 64)
        smoke, _ = read_suite(directory / "smoke-v1.json")
        self.assertEqual(len(smoke["cases"]), 5)

    def test_frozen_suite_rejects_modified_payload(self):
        source = Path(__file__).resolve().parents[1] / "benchmarks" / DEFAULT_SUITE
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / DEFAULT_SUITE
            path.write_bytes(source.read_bytes() + b" ")
            path.with_suffix(".sha256").write_bytes(source.with_suffix(".sha256").read_bytes())
            with self.assertRaisesRegex(ManimGPTError, "checksum mismatch"):
                read_suite(path)

    def test_frozen_suite_records_all_cases_without_sending_review_text(self):
        @contextmanager
        def backend(*_args, **_kwargs):
            yield None

        root = Path(__file__).resolve().parents[1]
        cases = root / "benchmarks" / DEFAULT_SUITE
        suite, _ = read_suite(cases)
        reply = "from manim import *\nclass Demo(Scene):\n    def construct(self): pass\n"
        timing = {"tokens_per_second": 1, "first_token_seconds": 1, "seconds": 1,
                  "finish_reason": "eos", "context_truncated": False}
        with (
            TemporaryDirectory() as temporary,
            patch("manimgpt.evaluation.benchmark.load_backend", backend),
            patch("manimgpt.evaluation.benchmark.complete", return_value=(reply, timing)) as completion,
        ):
            run, failed = benchmark(Path(temporary), [SimpleNamespace(name="mock")],
                                    SimpleNamespace(manim_version="0.21.0"), None, cases, ["baseline"])
            report = json.loads((run / "benchmark.json").read_bytes())
            self.assertFalse(failed)
            self.assertEqual(report["runs"][0]["variants"][0]["completed_cases"], 35)
            self.assertEqual([call.args[1][0]["content"] for call in completion.call_args_list],
                             [case["prompt"] for case in suite["cases"]])
            self.assertIsNone(report["render_success"])
