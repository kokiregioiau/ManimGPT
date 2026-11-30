import http.client
import json
import tempfile
import threading
import time
import unittest
from hashlib import sha256
from http.server import ThreadingHTTPServer
from pathlib import Path

from manimgpt.config import ManimGPTError, write_json
from manimgpt.models.loader import heavy_work_lock, lock_status
from manimgpt.studio import generation_passed, render_approved
from manimgpt.ui import data
from manimgpt.ui.server import Jobs, make_handler

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = "from manim import *\n\nclass CircleScene(Scene):\n    def construct(self):\n        self.play(Create(Circle()))\n"


class LockRecordTests(unittest.TestCase):
    def test_holder_record_exists_only_while_held(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            self.assertFalse(lock_status(project)["held"])
            with heavy_work_lock(project, "unit test · run-x"):
                status = lock_status(project)
                self.assertTrue(status["held"])
                self.assertEqual(status["purpose"], "unit test · run-x")
                with self.assertRaises(ManimGPTError):
                    with heavy_work_lock(project):
                        pass
            self.assertFalse(lock_status(project)["held"])

    def test_stale_record_is_not_reported_as_held(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            write_json(project / ".runtime" / "inference.lock.json", {"pid": 2**30, "purpose": "gone"})
            self.assertFalse(lock_status(project)["held"])


class ApprovalTests(unittest.TestCase):
    def generation(self, folder: Path) -> Path:
        run = folder / "runs" / "generate-test"
        run.mkdir(parents=True)
        (run / "scene.py").write_text(SOURCE, encoding="utf-8")
        write_json(run / "generation.json", {"checks": {"syntax_valid": True, "scene_classes": ["CircleScene"]}})
        return run

    def test_render_refuses_a_changed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.generation(Path(folder))
            with self.assertRaisesRegex(ManimGPTError, "changed after approval"):
                render_approved(Path(folder), run, "0" * 64, "CircleScene")

    def test_render_refuses_an_unknown_scene_class(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.generation(Path(folder))
            digest = sha256(SOURCE.encode()).hexdigest()
            with self.assertRaisesRegex(ManimGPTError, "not a Manim scene class"):
                render_approved(Path(folder), run, digest, "os")

    def test_generation_needs_syntax_scene_and_no_truncation(self):
        checks = {"syntax_valid": True, "scene_classes": ["A"]}
        self.assertTrue(generation_passed(checks, False))
        self.assertFalse(generation_passed(checks, True))
        self.assertFalse(generation_passed({"syntax_valid": True, "scene_classes": []}, False))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = "test-token"
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), None)
        cls.port = cls.server.server_address[1]
        allowed = {f"127.0.0.1:{cls.port}", f"localhost:{cls.port}"}
        cls.server.RequestHandlerClass = make_handler(PROJECT, cls.token, Jobs(PROJECT), allowed)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None, token=True):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        sent = {"Host": f"127.0.0.1:{self.port}"} | (headers or {})
        if token:
            sent["X-ManimGPT-Token"] = self.token
        if body is not None and "Content-Type" not in sent:
            sent["Content-Type"] = "application/json"
        payload = json.dumps(body).encode() if isinstance(body, dict) else body
        connection.request(method, path, body=payload, headers=sent)
        response = connection.getresponse()
        data_ = response.read()
        connection.close()
        return response.status, data_

    def test_api_requires_the_token(self):
        self.assertEqual(self.request("GET", "/api/state", token=False)[0], 401)
        status, body = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertIn("available_mib", json.loads(body)["ram"])

    def test_visual_review_png_uses_the_authenticated_media_route(self):
        (PROJECT / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT / "runs") as directory:
            frame = Path(directory) / "frame-01.png"
            png = b"\x89PNG\r\n\x1a\n"
            frame.write_bytes(png)
            path = f"/media/{frame.parent.name}/{frame.name}"
            self.assertEqual(self.request("GET", path, token=False)[0], 401)
            self.assertEqual(self.request("GET", path + f"?t={self.token}"), (200, png))

    def test_foreign_host_and_origin_are_refused(self):
        self.assertEqual(self.request("GET", "/api/state", headers={"Host": f"evil.test:{self.port}"})[0], 403)
        self.assertEqual(self.request("GET", "/api/state", headers={"Origin": "http://evil.test"})[0], 403)

    def test_paths_stay_inside_static_and_runs(self):
        self.assertEqual(self.request("GET", "/../server.py", token=False)[0], 404)
        self.assertEqual(self.request("GET", "/media/../configs/models.yaml")[0], 404)
        self.assertEqual(self.request("GET", "/api/runs/..%2Fconfigs")[0], 409)
        self.assertEqual(self.request("GET", "/", token=False)[0], 200)

    def test_posts_must_be_json(self):
        status, body = self.request("POST", "/api/jobs", body=b"kind=generate",
                                    headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(status, 409)
        self.assertIn("application/json", json.loads(body)["error"])

    def test_render_needs_acknowledgement_and_typed_class(self):
        body = {"kind": "render-approved", "run": "missing", "sha256": "0", "scene_class": "A",
                "typed_scene_class": "A", "acknowledged": False}
        self.assertEqual(self.request("POST", "/api/jobs", body=body)[0], 409)

    def test_composed_preview_generation_route(self):
        prompt = ("Animate a secant becoming a tangent for f(x)=x^2 at x=1, "
                  "then show 4 left Riemann rectangles on [0, 2].")
        status, body = self.request("POST", "/api/jobs", {"kind": "generate", "variant": "composed", "prompt": prompt})
        self.assertEqual(status, 200)
        job = json.loads(body)
        deadline = time.monotonic() + 10
        while job["state"] not in {"done", "error", "stopped"} and time.monotonic() < deadline:
            time.sleep(0.05)
            status, body = self.request("GET", f"/api/jobs/{job['id']}")
            self.assertEqual(status, 200)
            job = json.loads(body)
        self.assertEqual(job["state"], "done", job)
        self.assertTrue(job["result"]["passed"])
        status, body = self.request("GET", f"/api/generation/{job['result']['run']}")
        self.assertEqual(status, 200)
        saved = json.loads(body)
        self.assertEqual(saved["variant"], "composed")
        self.assertEqual(saved["decision"]["facts"]["riemann_sum"]["integral"], "8/3")
        self.assertIn("class ComposedScene", saved["source"])


class ReproduceTests(unittest.TestCase):
    def test_domain_command_names_the_expert(self):
        run = Path("runs") / "domain-abc"
        command = data.reproduce_command(run, {"expert": "geometry", "configuration_overrides": {}})
        self.assertIn("train domain --expert geometry", command)
        command = data.reproduce_command(run, {"expert": "calculus",
                                               "configuration_overrides": {"domain_expert": "calculus",
                                                                           "domain_epochs": 3}})
        self.assertEqual(command.count("--expert"), 1)
        self.assertIn("--epochs 3", command)


if __name__ == "__main__":
    unittest.main()
