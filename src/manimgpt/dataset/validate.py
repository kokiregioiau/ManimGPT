import json
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.dataset.schema import load_corpus
from manimgpt.dataset.split import audit_splits
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MemoryPolicy, snapshot
from manimgpt.manim.math_verify import verify_math
from manimgpt.manim.render_worker import RenderSettings, render_group
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.models.loader import heavy_work_lock


def _installed_manim(expected: str) -> None:
    try:
        installed = version("manim")
    except PackageNotFoundError:
        installed = "missing"
    if installed != expected:
        raise ManimGPTError(f"Expected Manim {expected} (installed: {installed}); sync the manim extra")


def run_dataset(project: Path, action: str, fixture_id: str | None = None) -> tuple[dict, bool]:
    corpus = load_corpus()
    splits = audit_splits(corpus.examples)
    examples = [example for example in corpus.examples if fixture_id is None or example.id == fixture_id]
    if not examples:
        raise ManimGPTError(f"Unknown trusted fixture ID: {fixture_id}")

    rows = {}
    for example in examples:
        syntax = inspect_source(example.source, f"{example.id}.py")
        rows[example.id] = {"syntax": syntax, "math": verify_math(example.math_claim),
                            "render": {"status": "not_run", "import_passed": None, "broken_verified": None}}
    valid = all(row["syntax"]["syntax_valid"] and row["syntax"]["scene_classes"] == ["Fixture"]
                and row["math"]["status"] != "failed" for row in rows.values())
    run = run_directory(project, "dataset")
    report = {"dataset_version": corpus.version, "recipe_sha256": corpus.recipe_sha256,
              "manim_version": corpus.manim_version, "action": action, "examples": rows, "worker_runs": [],
              "error": None, "split_counts": {name: len(items) for name, items in splits.items()}}
    renders = action in {"build", "render"}
    if renders and valid:
        _installed_manim(corpus.manim_version)
        policy = MemoryPolicy(**load_config(project, "memory"))
        settings = RenderSettings(**load_config(project, "render"))
        report.update(memory_policy=asdict(policy), render_settings=asdict(settings), before_render=snapshot())
        try:
            with heavy_work_lock(project, f"render · {run.name}"):
                for key, group in groupby(examples, key=lambda item: item.construction):
                    worker = render_group(list(group), run, settings, policy)
                    report["worker_runs"].append(worker)
                    for result in worker["cases"]:
                        rows[result["id"]]["render"] = result
                    write_json(run / "validation.json", report)
                    if worker["error"]:
                        raise ManimGPTError(f"{key}: {worker['error']}")
        except ManimGPTError as exc:
            report["error"] = str(exc)
            print(f"Dataset rendering stopped: {exc}", file=sys.stderr)
            valid = False
        finally:
            report["after_render"] = snapshot()
    if renders:
        valid &= all(row["render"]["status"] == "passed" and row["render"]["broken_verified"] is not False
                     for row in rows.values())
    report["passed"] = valid
    report["summary"] = {
        "examples": len(rows),
        "syntax_passed": sum(row["syntax"]["syntax_valid"] for row in rows.values()),
        "math_passed": sum(row["math"]["status"] == "passed" for row in rows.values()),
        "math_not_applicable": sum(row["math"]["status"] == "not_applicable" for row in rows.values()),
        "imports_passed": sum(row["render"]["import_passed"] is True for row in rows.values()),
        "renders_passed": sum(row["render"]["status"] == "passed" for row in rows.values()),
        "broken_errors_verified": sum(row["render"]["broken_verified"] is True for row in rows.values()),
    }
    write_json(run / "validation.json", report)
    summary = {"report": str(run / "validation.json"), "passed": valid, **report["summary"]}
    if valid and action == "build":
        folder = project / "datasets" / corpus.version
        files = {}
        for split, items in splits.items():
            records = []
            for example in items:
                result = rows[example.id]
                records.append(asdict(example) | {"source_sha256": sha256(example.source.encode("utf-8")).hexdigest(),
                                                  "syntax_validation": result["syntax"],
                                                  "mathematical_validation": result["math"],
                                                  "render_validation": {key: result["render"][key] for key in
                                                                        ("status", "import_passed", "broken_verified")}})
            lines = "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in records)
            filename = f"{split}.jsonl"
            write_text(folder / filename, lines)
            files[split] = {"filename": filename, "sha256": sha256(lines.encode("utf-8")).hexdigest(),
                            "count": len(records), "constructions": len({item.construction for item in items})}
        write_json(folder / "manifest.json", {"dataset_version": corpus.version, "manim_version": corpus.manim_version,
                                               "recipe_sha256": corpus.recipe_sha256,
                                               "renderer": "cairo", "render_settings": report["render_settings"],
                                               "files": files})
        summary["manifest"] = str(folder / "manifest.json")
    return summary, valid
