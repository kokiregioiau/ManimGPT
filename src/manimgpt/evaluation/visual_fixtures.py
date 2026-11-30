"""Render authored controls and isolated mutations through the production audit."""

from pathlib import Path
from shutil import copyfile

from manimgpt.config import load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.evaluation.verified_fixtures import FIXTURES
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim import composed
from manimgpt.manim.advanced import visual_contract
from manimgpt.manim.render_worker import RenderSettings, render_sources
from manimgpt.manim.verified import emit_source, verify_request
from manimgpt.models.loader import heavy_work_lock


VISUAL_FIXTURES = ("secant-limit", "linear-grid", "riemann-sum", "discrete-convolution")

CAPTION_TRANSITION = """from manim import *

class VerifiedScene(Scene):
    def construct(self):
        dot = Dot().shift(UP)
        before = Text('The field grows').to_edge(DOWN)
        after = Text('The field reverses').to_edge(DOWN)
        self._mg_roles = {'label_before': before, 'label_after': after, 'dot': dot}
        self._mg_step = 'opening'
        self.wait(0.25)
        self.add(dot, before)
        self.wait(0.5)
        self._mg_step = 'transition'
        self.play(FadeOut(before), FadeIn(after), dot.animate.shift(RIGHT), run_time=0.6)
        self.wait(0.5)
"""


def cases():
    for name in VISUAL_FIXTURES:
        plan = verify_request(FIXTURES[name])
        clean = emit_source(plan)
        contract = visual_contract(plan)
        yield name + "-clean", clean, contract, None
        expected = next(iter(contract["text"].values()))["label_result"]
        wrong = clean.replace(repr(expected), repr("Result = 9999"), 1)
        assert wrong != clean
        yield name + "-math", wrong, contract, "math_label"
        missing = clean.replace("        self.wait(1.6", "        self.remove(self._mg_roles['label_result'])\n        self.wait(1.6")
        if missing == clean:
            missing = clean.replace("        self.wait(1.7", "        self.remove(self._mg_roles['label_result'])\n        self.wait(1.7")
        assert missing != clean
        yield name + "-missing", missing, contract, "missing_object"
        if name == "discrete-convolution":
            transition = "Succession(FadeOut(caption), FadeIn(equation)), run_time=0.32)"
            motion = clean.replace(transition, transition + "\n"
                                   "            self.play(kernel_label.animate(rate_func=there_and_back).shift(UP*1.36), run_time=0.5)")
            assert motion != clean
            yield name + "-motion", motion, contract, "guide_overlap"
        else:
            yield name + "-clip", emit_source(plan, layout={"label_result": -1.25}), contract, "clipping"
    contract = {"required": {}, "text": {}, "motion": {"transition": ["dot"]}}
    serial = CAPTION_TRANSITION.replace("FadeOut(before), FadeIn(after)", "Succession(FadeOut(before), FadeIn(after))")
    yield "caption-crossfade", CAPTION_TRANSITION, contract, "label_overlap"
    yield "caption-serialized", serial, contract, None
    yield "extended-dark-opening", serial.replace("self.wait(0.25)", "self.wait(1.5)"), contract, "dark_interval"
    yield "frozen-expected-object", serial.replace(", dot.animate.shift(RIGHT)", ""), contract, "missing_motion"
    prompt = ("Animate a secant becoming a tangent for f(x)=x^2 at x=1, "
              "then show 4 left Riemann rectangles on [0, 2].")
    plan, _ = composed.plan_request(prompt)
    contract = composed.visual_contract(plan["ir"])
    scene = composed.emit_source(plan["ir"]).replace("class ComposedScene", "class VerifiedScene", 1)
    yield "composed-clean", scene, contract, None
    kept_tangent = scene.replace(", FadeOut(tangent)", "", 1)
    assert kept_tangent != scene
    yield "composed-stale-tangent", kept_tangent, contract, "stale_object"
    expected = contract["text"]["show_exact_tangent"]["label_tangent"]
    wrong_tangent = scene.replace(repr(expected), repr("Tangent slope = 999"), 1)
    assert wrong_tangent != scene
    yield "composed-incorrect-slope", wrong_tangent, contract, "math_label"
    matrix_source = """from manim import *

class VerifiedScene(Scene):
    def construct(self):
        matrix = Matrix([[2, 1], [1, 2]]).scale(2)
        self._mg_roles = {"label_matrix": matrix}
        self._mg_step = "show_matrix"
        self.play(FadeIn(matrix))
        self.wait(0.5)
"""
    yield "matrix-brackets", matrix_source, {"required": {"show_matrix": ["label_matrix"]}, "text": {}}, None


def render_visual_fixtures(project: Path):
    run = run_directory(project, "visual-fixtures")
    settings = RenderSettings(**load_config(project, "render"))
    policy = MemoryPolicy(**load_config(project, "memory"))
    version = load_config(project, "inference")["manim_version"]
    report = {"status": "incomplete", "cases": {}}
    with heavy_work_lock(project, "render visual audit fixtures"):
        for name, source, contract, expected in cases():
            item = {"id": name, "source": source, "scene_class": "VerifiedScene", "expected_error": None, "audit": contract}
            worker = render_sources([item], name, version, run, settings, policy)
            case = worker["cases"][0]
            audit = case.get("visual_review", {})
            kinds = {finding["kind"] for finding in audit.get("issues", [])}
            accepted = (not worker["error"] and case["status"] == "passed" and audit.get("error") is None
                        and (audit.get("status") == "passed" if expected is None else expected in kinds))
            report["cases"][name] = {"passed": accepted, "expected": expected, "observed": sorted(kinds), "worker": worker}
            write_json(run / "report.json", report)
    passed = all(item["passed"] for item in report["cases"].values())
    report["status"] = "passed" if passed else "failed"
    write_json(run / "report.json", report)
    return run, passed


def measure_layout_learning(project: Path):
    from manimgpt.manim.visual_workflow import confirm_repair, prepare_repair, read_json, set_rule_enabled
    from manimgpt.studio import generate_scene, render_approved

    run = run_directory(project, "visual-learning")
    lab = run / "workspace"
    configs = lab / "configs"
    configs.mkdir(parents=True)
    for name in ("inference", "memory", "render"):
        copyfile(project / "configs" / f"{name}.yaml", configs / f"{name}.yaml")

    def render(generation):
        return render_approved(lab, Path(generation["run"]), generation["source_sha256"],
                               "VerifiedScene", quality="preview")

    def generate_with_hint(prompt):
        return generate_scene(lab, prompt, layout_hints={"label_kernel": 1.36})

    def defects(rendered):
        audit = rendered["visual_review"]
        if not rendered["passed"] or audit.get("coverage") != "checked":
            raise RuntimeError(f"Visual learning could not review {rendered['run']}: {audit}")
        return {item["id"] for item in audit["issues"] if item["severity"] == "high"}

    report = {"status": "incomplete", "scope": "injected kernel placement defect on held-out convolution inputs",
              "pairs": []}
    with heavy_work_lock(project, "evaluate local visual repair memory"):
        before = render(generate_with_hint(FIXTURES["discrete-convolution"]))
        defect = "guide_overlap-label_kernel"
        assert defect in defects(before)
        proposal = prepare_repair(lab, Path(before["run"]).name, defect)["generation"]
        generation = lab / "runs" / proposal
        after = render(read_json(generation / "generation.json") | {"run": str(generation)})
        assert not defects(after)
        rule = confirm_repair(lab, Path(after["run"]).name)
        report["seed"] = {"before": before["run"], "after": after["run"], "rule": rule}
        for index in range(12):
            prompt = f"Convolve [{index % 6 - 3}, {index // 6 + 1}] with [{index % 4 + 1}]."
            set_rule_enabled(lab, rule["id"], False)
            off = render(generate_with_hint(prompt))
            set_rule_enabled(lab, rule["id"], True)
            generation = generate_with_hint(prompt)
            assert any(item["id"] == rule["id"] for item in generation["visual_rules"])
            on = render(generation)
            report["pairs"].append({"prompt": prompt, "without": off["run"], "with": on["run"],
                                    "without_defects": sorted(defects(off)), "with_defects": sorted(defects(on))})
            write_json(run / "report.json", report)
    without = sum(defect in row["without_defects"] for row in report["pairs"])
    with_rule = sum(defect in row["with_defects"] for row in report["pairs"])
    passed = without > 0 and 2 * with_rule <= without and all(
        not set(row["with_defects"]) - set(row["without_defects"]) for row in report["pairs"])
    report.update(status="passed" if passed else "failed", without_recurrences=without, with_recurrences=with_rule)
    write_json(run / "report.json", report)
    return run, passed
