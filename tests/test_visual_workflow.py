import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from manimgpt.config import ManimGPTError, write_json
from manimgpt.manim.frame_evidence import MotionTimeline
from manimgpt.manim.storyboard_repair import revision_evidence
from manimgpt.manim.visual_audit import line_crosses
from manimgpt.manim.vision_critic import _normalize_issues
from manimgpt.manim.visual_workflow import (_caption_swap, confirm_repair, finalize_render, learned_layout, prepare_repair,
                                          release_status, set_rule_enabled)
from manimgpt.studio import generate_scene


PROMPT = "Convolve [1, 2, -1] with [2, 1, -2]."
ISSUE = {
    "id": "guide_overlap-label_kernel", "kind": "guide_overlap", "severity": "high",
    "objects": ["label_kernel"], "step": "slide_and_multiply_0", "detail": "A guide crosses the kernel label.",
}


def saved_render(project, run, generation, findings=(), *, quality="720p", coverage="checked"):
    folder = project / "runs" / run
    folder.mkdir()
    video = folder / "clip.mp4"
    video.write_bytes(run.encode())
    report = {
        "source_sha256": generation["source_sha256"], "generation": generation["run"], "quality": quality,
        "render_settings": {"quality": quality}, "video_sha256": sha256(video.read_bytes()).hexdigest(),
        "visual_review": {"issues": list(findings), "coverage": coverage,
                          "status": "findings" if findings else "passed" if coverage == "checked" else "partial"},
        "visual_repair": generation.get("visual_repair"),
        "worker": {"error": None, "cases": [{"status": "passed", "video": str(video)}]},
    }
    write_json(folder / "report.json", report)
    return report, video


class VisualWorkflowTests(unittest.TestCase):
    def test_repeated_frames_are_only_frozen_during_expected_motion(self):
        class Pixels:
            shape = (4, 4)

            def __getitem__(self, key):
                return self

            def tobytes(self):
                return b"identical pixels"

        frames = MotionTimeline()
        pixels = Pixels()
        frames.observe(pixels, 0.0, 1.0)
        frames.observe(pixels, 1.0, 1.3, "first_route")
        frames.observe(pixels, 1.3, 1.7, "first_route")
        evidence = frames.observe(pixels, 1.7, 3.0)
        self.assertEqual(evidence, {"step": "first_route", "start_s": 1.0, "end_s": 1.7})
        self.assertEqual(frames.result(), [evidence])

    def test_vector_memory_binds_compiler_and_both_evidence_frames(self):
        prompt = "Show planar vector addition for u=(2,1) and v=(1,2)."
        issue = {"id": "equation-clipping", "kind": "clipping", "severity": "high", "step": "sum",
                 "settled": True, "objects": ["label_equation"], "frame": 0, "timestamp_s": 2.4}
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            initial = generate_scene(project, prompt, variant="composed", composed_planner="never",
                                     layout_hints={"equation": "right_margin"})
            before, old_clip = saved_render(project, "render-before", initial, [issue], quality="layout")
            old_frame = old_clip.with_suffix(".png")
            old_frame.write_bytes(b"before frame")
            frame = {"timestamp_s": 2.4, "step": "sum", "path": str(old_frame)}
            before["visual_review"]["frames"] = [frame]
            write_json(old_clip.parent / "report.json", before)

            name = prepare_repair(project, "render-before", issue["id"])["generation"]
            draft = project / "runs" / name
            generation = json.loads((draft / "generation.json").read_bytes()) | {"run": str(draft)}
            after, new_clip = saved_render(project, "render-after", generation, quality="layout")
            new_frame = new_clip.with_suffix(".png")
            new_frame.write_bytes(b"after frame")
            after["visual_review"].update(frames=[frame | {"path": str(new_frame)}], comparison_frame=0)
            write_json(new_clip.parent / "report.json", after)
            alternate_spelling = old_clip.parent / ".." / old_clip.parent.name
            proof = revision_evidence(project, alternate_spelling, before, new_clip.parent, after)
            self.assertEqual(proof["status"], "verified")
            write_json(new_clip.parent / "storyboard-repair.json", proof)
            self.assertEqual(learned_layout(project, "vector_addition"), ({}, []))

            rule = confirm_repair(project, "render-after")
            self.assertEqual(rule["evidence"]["before"]["frame_sha256"], sha256(b"before frame").hexdigest())
            suggested = generate_scene(project, prompt, variant="composed", composed_planner="never")
            self.assertEqual(suggested["visual_rules"], [rule])
            self.assertEqual(suggested["manim_ir"]["invariants"], initial["manim_ir"]["invariants"])
            self.assertEqual(suggested["manim_ir"]["layout"]["equation"], "right")
            explicit = generate_scene(project, prompt, variant="composed", composed_planner="never",
                                      layout_hints={"equation": "upper_right"})
            self.assertEqual(explicit["manim_ir"]["layout"]["equation"], "upper_right")
            self.assertEqual(explicit["visual_rules"], [])

            set_rule_enabled(project, rule["id"], False)
            self.assertEqual(learned_layout(project, "vector_addition"), ({}, []))
            self.assertEqual(set_rule_enabled(project, rule["id"], True), rule)
            self.assertEqual(learned_layout(project, "vector_addition")[0], {"label_equation": "right"})
            new_frame.write_bytes(b"frame changed after verification")
            with self.assertRaisesRegex(ManimGPTError, "must resolve"):
                confirm_repair(project, "render-after")

    def test_archived_black_opening_claim_is_bound_to_sampled_frame_and_measured_duration(self):
        frames = [{"index": 1, "timestamp_s": 0.0}]
        local = {"timeline": {"complete": True, "near_black": [{"start_s": 0, "end_s": 0.167, "duration_s": 0.167}]}}
        black = {"frame": 1, "timestamp_s": 17, "start_s": 0, "end_s": 17, "defect": "17-second black opening"}
        findings = _normalize_issues([black, black | {"frame": 9}], frames, local)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["timestamp_s"], 0.0)
        self.assertEqual(findings[0]["grounding"], "contradicted")
        self.assertIn("0.17 s", findings[0]["local_evidence"])

    def test_motion_claim_needs_the_measured_role_and_interval(self):
        frames = [{"index": 2, "timestamp_s": 2.5}]
        motion = {"role": "kernel", "step": "flip", "start_s": 2, "end_s": 3, "movement_px": 24.0, "moved": True}
        local = {"timeline": {"complete": True, "motion": [motion]}}
        claim = {"frame": 2, "role": "kernel", "kind": "missing_motion", "start_s": 2, "end_s": 3,
                 "defect": "The kernel does not move."}
        claims = [claim, claim | {"role": "signal"}, claim | {"start_s": 2.4}]
        self.assertEqual([i["grounding"] for i in _normalize_issues(claims, frames, local)],
                         ["contradicted", "unverified", "unverified"])
        motion.update(movement_px=0, moved=False)
        broad = claim | {"start_s": 0, "end_s": 5}
        self.assertEqual([i["grounding"] for i in _normalize_issues([claim, broad], frames, local)],
                         ["supported", "unverified"])

    def test_caption_edit_changes_only_the_identified_animation_pair(self):
        from manimgpt.evaluation.visual_fixtures import CAPTION_TRANSITION

        source = CAPTION_TRANSITION.replace("field grows", "field: wächst")
        labels = ["The field: wächst", "The field reverses"]
        expected = source.replace("FadeOut(before), FadeIn(after)", "Succession(FadeOut(before), FadeIn(after))")
        self.assertEqual(_caption_swap(source, labels), expected)
        self.assertIsNone(_caption_swap(source, ["The field: wächst", "A different label"]))
        self.assertIsNone(_caption_swap(source.replace("after = Text", "after = None\n        after = Text"), labels))

    def test_line_through_label_and_intentional_edge_contact(self):
        box = (0, 0, 2, 1)
        self.assertTrue(line_crosses(((-1, .5), (3, .5)), box))
        self.assertFalse(line_crosses(((-1, 0), (3, 0)), box))
        self.assertFalse(line_crosses(((-2, 1), (-1, 3)), box))

    def test_repair_must_be_rerendered_and_verified_before_it_changes_new_scenes(self):
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            generated = generate_scene(project, PROMPT, layout_hints={"label_kernel": 1.36})
            saved_render(project, "render-before", generated, [ISSUE])
            repaired = project / "runs" / prepare_repair(project, "render-before", ISSUE["id"])["generation"]
            generation = json.loads((repaired / "generation.json").read_text(encoding="utf-8")) | {"run": str(repaired)}
            self.assertNotEqual(generation["source_sha256"], generated["source_sha256"])
            self.assertEqual(learned_layout(project, "discrete_convolution"), ({}, []))
            _, video = saved_render(project, "render-after", generation)
            self.assertEqual(confirm_repair(project, "render-after")["role"], "label_kernel")
            revised = generate_scene(project, "Convolve [2, -1] with [1, 2].", layout_hints={"label_kernel": 1.36})
            self.assertEqual(revised["layout"]["label_kernel"], 0.0)
            self.assertEqual(revised["scene_spec"]["parameters"], {"signal": [2, -1], "kernel": [1, 2]})
            set_rule_enabled(project, revised["visual_rules"][0]["id"], False)
            self.assertEqual(learned_layout(project, "discrete_convolution"), ({}, []))
            video.write_bytes(b"edited")
            with self.assertRaisesRegex(ManimGPTError, "changed"):
                confirm_repair(project, "render-after")

    def test_manual_review_is_bound_to_artifact_and_dismisses_explicit_findings(self):
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            generated = generate_scene(project, PROMPT)
            report, _ = saved_render(project, "render-review", generated, [ISSUE])
            self.assertEqual(release_status(report), "draft")
            with self.assertRaisesRegex(ManimGPTError, "dismiss"):
                finalize_render(project, "render-review", "Reviewed the overlap.", [])
            result = finalize_render(project, "render-review", "Intentional alignment in this clip.", [ISSUE["id"]])
            self.assertEqual(result["release_status"], "reviewed")
            saved_render(project, "render-preview", generated, quality="preview")
            with self.assertRaisesRegex(ManimGPTError, "720p"):
                finalize_render(project, "render-preview", "Checked the preview.", [])
