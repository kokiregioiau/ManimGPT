import json
import threading
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from manimgpt.config import ManimGPTError
from manimgpt.evaluation.benchmark import benchmark
from manimgpt.evaluation.suite import read_suite
from manimgpt.evaluation.verified_score import check_scene
from manimgpt.manim.render_check import render_issues
from manimgpt.manim.verified import emit_source, verify_request
from manimgpt.studio import generate_scene, render_approved
from manimgpt.ui.server import Jobs, make_handler

ROOT = Path(__file__).resolve().parents[1]
CHALLENGE = ROOT / "benchmarks" / "verified-scenes-v1.json"
TIMING = {"finish_reason": "eos", "context_truncated": False, "tokens_per_second": 1,
          "first_token_seconds": 1, "seconds": 1}


class VerifiedScenes(unittest.TestCase):
    def test_default_generation_uses_exact_power_derivative(self):
        with TemporaryDirectory() as temp, patch("manimgpt.studio.load_backend") as backend:
            result = generate_scene(Path(temp), "Animate differentiation of f(x)=x^2")
            backend.assert_not_called()
        self.assertTrue(result["passed"])
        self.assertEqual(result["decision"]["operation"], "power_derivative")
        self.assertEqual(result["decision"]["facts"]["derivative_coefficient"], "2")
        self.assertEqual(result["decision"]["facts"]["derivative_exponent"], 1)
        other = verify_request("Show the derivative of f(x) = -3/2*x^4 over [-1, 1].")
        self.assertEqual(other["facts"]["derivative_coefficient"], "-6")
        self.assertEqual(other["facts"]["derivative_exponent"], 3)

    def test_unavailable_import_is_reported_before_render(self):
        from hashlib import sha256

        source = "import no_such_manim_test_package\nfrom manim import Scene\nclass Test(Scene):\n def construct(self): pass\n"
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scene.py").write_text(source, encoding="utf-8")
            (root / "generation.json").write_text("{}", encoding="utf-8")
            self.assertIn("unavailable in the renderer", render_issues(source)[0])
            with self.assertRaisesRegex(ManimGPTError, "no_such_manim_test_package is unavailable"):
                render_approved(root, root, sha256(source.encode()).hexdigest(), "Test")
        self.assertEqual(render_issues("import math\n"), [])

    def test_frozen_challenge_and_independent_source_checks(self):
        suite, _ = read_suite(CHALLENGE)
        for row in suite["cases"]:
            with self.subTest(row=row["id"]):
                expected = row["expected"]
                result = verify_request(row["prompt"])
                self.assertEqual(result["status"], expected["status"])
                if result["status"] == "verified":
                    self.assertEqual(result["operation"], expected["operation"])
                    self.assertTrue(check_scene(emit_source(result), expected["operation"], expected["facts"]))

    def test_near_misses_fail_source_review(self):
        mutations = [
            ("Graph y = 2x^4 on [-1, 2] and mark its stationary point.", "x**4", "x**2"),
            ("Reflect point (2, 3) across the x-axis.", "axes.x_axis.copy", "axes.y_axis.copy"),
            ("Factor x^2 - 7^2.", "(x +7)", "(x -7)"),
            ("Display 7, then increase it by 3 and hold.", "counter, 10", "counter, 11"),
        ]
        for prompt, good, bad in mutations:
            with self.subTest(prompt=prompt):
                result = verify_request(prompt)
                source = emit_source(result)
                self.assertIn(good, source)
                self.assertFalse(check_scene(source.replace(good, bad), result["operation"], result["facts"]))

    def test_paraphrase_preserves_facts_and_operand_updates_consequence(self):
        first = verify_request("Reflect point (2, 3) across the x-axis.")
        same = verify_request("Across the horizontal axis, reflect the point (2,3).")
        changed = verify_request("Reflect point (2, 4) across the x-axis.")
        self.assertEqual(first["facts"], same["facts"])
        self.assertEqual(first["facts"]["result"], ["2", "-3"])
        self.assertEqual(changed["facts"]["result"], ["2", "-4"])

    def test_incomplete_plan_retries_and_cannot_change_the_checked_math(self):
        backend = SimpleNamespace(settings=SimpleNamespace(max_tokens=768))
        proposal = json.dumps({"operation": "reflect_point", "evidence": ["2", "3", "y-axis"]})
        with patch("manimgpt.manim.verified.complete", side_effect=[
            ("{}", TIMING | {"finish_reason": "limit"}), (proposal, TIMING),
        ]) as completion:
            result = verify_request("Reflect point (2, 3) across the x-axis.", backend)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(completion.call_count, 2)
        self.assertTrue(all(call.kwargs["max_tokens"] == 256 for call in completion.call_args_list))

    def test_studio_saves_source_only_after_verification(self):
        with TemporaryDirectory() as temp:
            project = Path(temp)
            supported = generate_scene(project, "Factor x^2 - 7^2.", variant="verified")
            unclear = generate_scene(project, "Factor x^2 - a square.", variant="verified")
            self.assertTrue(supported["passed"])
            self.assertTrue(supported["source_sha256"])
            self.assertTrue(supported["review_required"])
            self.assertEqual(unclear["decision"]["status"], "needs_clarification")
            self.assertFalse((Path(unclear["run"]) / "scene.py").exists())

    def test_studio_api_exposes_clarification_without_scene_source(self):
        with TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), None) as server:
            project = Path(temp)
            port = server.server_address[1]
            jobs = Jobs(project)
            server.RequestHandlerClass = make_handler(project, "token", jobs, {f"127.0.0.1:{port}"})
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def request(method, path, payload=None):
                connection = HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    connection.request(method, path, json.dumps(payload) if payload else None,
                                       {"X-ManimGPT-Token": "token", "Content-Type": "application/json"})
                    reply = connection.getresponse()
                    return reply.status, json.loads(reply.read())
                finally:
                    connection.close()

            try:
                status, job = request("POST", "/api/jobs", {
                    "kind": "generate", "prompt": "Reflect point (2, 3).", "variant": "verified",
                })
                self.assertEqual(status, 200)
                for _ in range(10):
                    _, row = request("GET", f"/api/jobs/{job['id']}")
                    if row["state"] == "done":
                        break
                    threading.Event().wait(0.05)
                self.assertEqual(row["state"], "done")
                status, record = request("GET", f"/api/generation/{row['result']['run']}")
                self.assertEqual(status, 200)
                self.assertEqual(record["decision"]["status"], "needs_clarification")
                self.assertIsNone(record["source"])
                self.assertIsNone(record["source_sha256"])
            finally:
                server.shutdown()
                thread.join()


class ResumableBenchmark(unittest.TestCase):
    def test_resume_skips_completed_rows_and_detects_changed_artifacts(self):
        @contextmanager
        def backend(*args, **kwargs):
            yield None

        model = SimpleNamespace(name="mock")
        settings = SimpleNamespace(manim_version="0.21.0")
        output = "from manim import Scene\nclass Fixture(Scene):\n    def construct(self): pass\n"
        with TemporaryDirectory() as temp, patch("manimgpt.evaluation.benchmark.load_backend", backend):
            project = Path(temp)
            path = project / "suite.json"
            path.write_text(json.dumps({"name": "Test", "cases": [
                {"id": "one", "family": "test", "prompt": "First"},
                {"id": "two", "family": "test", "prompt": "Second"},
            ]}), encoding="utf-8")
            with patch("manimgpt.evaluation.benchmark.complete", side_effect=[
                (output, TIMING | {"finish_reason": "limit"}), ManimGPTError("Memory admission stopped"),
            ]):
                run, failed = benchmark(project, [model], settings, None, path, ["improved"])
            self.assertTrue(failed)
            with patch("manimgpt.evaluation.benchmark.complete", return_value=(output, TIMING)) as complete:
                _, failed = benchmark(project, [model], settings, None, path, ["improved"], resume=run)
            self.assertFalse(failed)
            self.assertEqual(complete.call_count, 1)
            report = json.loads((run / "benchmark.json").read_bytes())
            self.assertEqual(report["runs"][0]["variants"][0]["static_scene_pct"], 50.0)
            with self.assertRaisesRegex(ManimGPTError, "manifest mismatch"):
                benchmark(project, [model], settings, None, path, ["baseline"], resume=run)
            (run / model.name / "improved-one.py").write_text("pass\n", encoding="utf-8")
            with self.assertRaisesRegex(ManimGPTError, "manifest or artifacts"):
                benchmark(project, [model], settings, None, path, ["improved"], resume=run)
