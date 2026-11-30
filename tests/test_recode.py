import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from manimgpt.config import ManimGPTError
from manimgpt.manim.recode import _single_assignment, compatibility_edits
from manimgpt.ui.data import generation
from manimgpt.ui.server import Jobs, start_job


SOURCE = """import matplotlib.pyplot as plt
from manim import Dot, Scene, UP

class Example(Scene):
    def construct(self):
        marker = Dot()
        self.play(marker.shift(UP))
"""


class RecodeTests(unittest.TestCase):
    def test_fixes_only_identified_compatibility_errors(self):
        corrected, notes = compatibility_edits(SOURCE)
        self.assertEqual(len(notes), 2)
        self.assertEqual(corrected, SOURCE.replace("import matplotlib.pyplot as plt\n", "")
                         .replace("marker.shift", "marker.animate.shift"))
        self.assertEqual(compatibility_edits(corrected), (corrected, []))
        active_import = SOURCE.replace("        marker = Dot()\n", "        plt.figure()\n        marker = Dot()\n")
        self.assertTrue(compatibility_edits(active_import)[0].startswith("import matplotlib.pyplot"))

    def test_model_echo_does_not_add_surrounding_code_to_single_line(self):
        edited = "import numpy\nother = 3\nmarker = Dot(radius=0.12)\n"
        self.assertEqual(_single_assignment(edited, "        marker = Dot()\n"), "marker = Dot(radius=0.12)\n")
        with self.assertRaisesRegex(ManimGPTError, "unique"):
            _single_assignment(edited + "marker = Dot()\n", "        marker = Dot()\n")
        self.assertEqual(_single_assignment(edited, "marker = Dot()\nother = 3\n"), edited)

    def test_recode_job_exposes_diff_and_preserves_original(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            job = start_job(project, Jobs(project), {"kind": "recode", "source": SOURCE})
            job.thread.join(5)
            self.assertEqual(job.view()["state"], "done")
            run = project / "runs" / job.result["run"]
            self.assertEqual((run / "original.py").read_text(encoding="utf-8"), SOURCE)
            record = generation(project, run.name)
            self.assertTrue(record["recode"]["changed"])
            self.assertIn("+        self.play(marker.animate.shift(UP))", record["recode"]["diff"])
            self.assertTrue(record["source_sha256"])
