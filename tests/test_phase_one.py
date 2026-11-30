import hashlib
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from manimgpt.config import ManimGPTError, write_text
from manimgpt.hardware.monitor import MIB, MemoryPolicy, MemoryWatch
from manimgpt.manim.generator import extract_source, reached_token_limit
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.models.inference import complete
from manimgpt.models.registry import Model


class ReportWriteTests(unittest.TestCase):
    def test_atomic_write_retries_a_transient_windows_reader_lock(self):
        replace = os.replace
        locked = PermissionError("report is open")
        locked.winerror = 5
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text("old", encoding="utf-8")
            with patch("manimgpt.config.os.replace") as replacement:
                def retry(source, destination):
                    if replacement.call_count == 1:
                        raise locked
                    replace(source, destination)

                replacement.side_effect = retry
                write_text(path, "new")
                self.assertEqual(replacement.call_count, 2)
            self.assertEqual(path.read_text(encoding="utf-8"), "new")
            self.assertEqual(list(path.parent.iterdir()), [path])


class CompletionBudgetTests(unittest.TestCase):
    def setUp(self):
        self.backend = SimpleNamespace(
            settings=SimpleNamespace(max_tokens=1536, context_tokens=4096, request_timeout_seconds=10,
                                     seed=42, temperature=0.0),
            report={"requests": []}, policy=Mock(), watch=Mock(reason=None),
        )
        self.stream = nullcontext([
            b'data: {"content":"pass","stop":true,"stop_type":"eos","truncated":false,'
            b'"timings":{"predicted_n":1,"predicted_per_second":10}}',
        ])

    def test_interactive_budget_fits_exact_prompt_tokens(self):
        with patch("manimgpt.models.inference.request_json",
                   side_effect=[{"prompt": "templated"}, {"tokens": list(range(3650))}]), \
                patch("manimgpt.models.inference._request", return_value=self.stream) as request:
            _, result = complete(self.backend, [], "draft", fit_context=True)
            self.assertEqual(request.call_args.args[2]["n_predict"], 445)
        self.assertEqual(result["input_tokens"], 3650)
        self.assertEqual(result["requested_max_tokens"], 1536)
        self.assertEqual(result["effective_max_tokens"], 445)

    def test_fixed_budget_or_overfull_context_is_rejected_before_decoding(self):
        for prompt_size, fit in ((3650, False), (3950, True)):
            with self.subTest(prompt_size=prompt_size), patch("manimgpt.models.inference.request_json",
                    side_effect=[{"prompt": "templated"}, {"tokens": list(range(prompt_size))}]), \
                    patch("manimgpt.models.inference._request") as request:
                with self.assertRaisesRegex(ManimGPTError, "Shorten the input or choose more context"):
                    complete(self.backend, [], "draft", fit_context=fit)
                request.assert_not_called()


class SourceTests(unittest.TestCase):
    def test_inspection_does_not_execute_source(self):
        result = inspect_source("raise RuntimeError('would execute')\n"
                                "import manim as m\nclass Demo(m.Scene):\n    def construct(self): pass\n")
        self.assertEqual(result["scene_classes"], ["Demo"])

    def test_compile_rejects_top_level_return(self):
        self.assertFalse(inspect_source("return 2")["syntax_valid"])

    def test_missing_manim_import_does_not_pass_scene_check(self):
        result = inspect_source("class Demo(Scene):\n    def construct(self): pass\n")
        self.assertTrue(result["syntax_valid"])
        self.assertEqual(result["scene_classes"], [])

    def test_extracts_single_python_fence(self):
        self.assertEqual(extract_source("Here it is:\n```python\nfrom manim import Scene\n```"),
                         "from manim import Scene\n")

    def test_rejects_ambiguous_or_incomplete_fences(self):
        for source in ("```python\npass", "```py\npass\n```\n```python\nother()\n```"):
            with self.subTest(source=source), self.assertRaises(ManimGPTError):
                extract_source(source)

    def test_detects_token_limit_even_for_valid_prefix(self):
        self.assertTrue(reached_token_limit({"finish_reason": "limit", "context_truncated": False}))


class RegistryTests(unittest.TestCase):
    def test_pinned_model_rejects_same_size_tampering(self):
        payload = b"weights"
        model = Model("test", "example/model", "revision", "MIT", "GGUF", "embedded", "inference",
                      "test.gguf", len(payload), hashlib.sha256(payload).hexdigest(), "Q4_K_M")
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            path = project / "models" / "test.gguf"
            path.parent.mkdir()
            path.write_bytes(payload)
            self.assertEqual(model.verify(project), path)
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ManimGPTError, "SHA-256"):
                model.verify(project)


class MemoryTests(unittest.TestCase):
    @patch("manimgpt.hardware.monitor.psutil.virtual_memory")
    def test_admission_uses_available_physical_ram(self, virtual_memory):
        policy = MemoryPolicy(1024, 512, 256, 2.0, 0.1, 16)
        virtual_memory.return_value = Mock(available=520 * MIB)
        with self.assertRaisesRegex(ManimGPTError, "Memory admission stopped"):
            policy.admit(additional_bytes=16 * MIB)

    @patch("manimgpt.hardware.monitor.time.monotonic", side_effect=[1.0, 2.0, 3.1])
    @patch("manimgpt.hardware.monitor.snapshot", return_value={"available_physical_bytes": 480 * MIB})
    @patch("manimgpt.hardware.monitor.threading.Thread")
    @patch("manimgpt.hardware.monitor.psutil.Process")
    def test_sustained_pressure_sets_stop_reason(self, _process, _thread, _snapshot, _time):
        watch = MemoryWatch(Mock(pid=1), MemoryPolicy(1024, 512, 256, 2.0, 0.1, 16))
        watch._take_sample()
        watch._take_sample()
        self.assertIsNone(watch.reason)
        watch._take_sample()
        with self.assertRaisesRegex(ManimGPTError, "sustained physical RAM pressure"):
            watch.check()

    @patch("manimgpt.hardware.monitor.snapshot", return_value={"available_physical_bytes": 250 * MIB})
    @patch("manimgpt.hardware.monitor.threading.Thread")
    @patch("manimgpt.hardware.monitor.psutil.Process")
    def test_emergency_pressure_sets_immediate_stop_reason(self, _process, _thread, _snapshot):
        watch = MemoryWatch(Mock(pid=1), MemoryPolicy(1024, 512, 256, 2.0, 0.1, 16))
        watch._take_sample()
        with self.assertRaisesRegex(ManimGPTError, "emergency physical RAM floor"):
            watch.check()
