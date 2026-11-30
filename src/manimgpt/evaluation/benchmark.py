import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter

from manimgpt.config import ManimGPTError, write_json, write_text
from manimgpt.evaluation.suite import read_suite
from manimgpt.hardware.monitor import MemoryPolicy
from manimgpt.manim.generator import extract_source, generation_passed, reached_token_limit, scene_messages
from manimgpt.manim.syntax_check import inspect_source
from manimgpt.manim.verified import VERSION, emit_source, verify_request
from manimgpt.models.inference import complete
from manimgpt.models.loader import Settings, heavy_work_lock, load_backend
from manimgpt.models.registry import Model


def run_directory(project: Path, prefix: str) -> Path:
    root = project / "runs"
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{prefix}-", dir=root))


def save_generation(reply: str, run: Path, stem: str) -> dict:
    write_text(run / f"{stem}.raw.txt", reply)
    try:
        source = extract_source(reply)
    except ManimGPTError as exc:
        return {"syntax_valid": False, "manim_import_declared": False, "scene_classes": [],
                "error": str(exc), "source_file": None}
    artifact = run / f"{stem}.py"
    write_text(artifact, source)
    return {**inspect_source(source, artifact.name), "source_file": str(artifact)}


def _manifest(digest: str, models: list[Model], settings: Settings, variants: list[str]) -> dict:
    source = Path(__file__).resolve().parents[1]
    methods = ("evaluation/benchmark.py", "evaluation/suite.py", "manim/advanced.py", "manim/generator.py", "manim/syntax_check.py",
               "manim/latex.py", "manim/verified.py", "models/inference.py", "models/loader.py")
    return {"schema": 2, "suite_sha256": digest, "variants": variants,
            "models": [vars(model) for model in models], "settings": vars(settings), "verified_version": VERSION,
            "methods": {name: sha256((source / name).read_bytes()).hexdigest() for name in methods}}


def _artifact_hashes(directory: Path, label: str) -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in (directory / f"{label}.raw.txt", directory / f"{label}.py") if p.is_file()}


def _case(directory: Path, case: dict, variant: str, backend, manifest_id: str, version: str) -> dict:
    label = f"{variant}-{case['id']}"
    started = perf_counter()
    row = {"id": case["id"], "family": case["family"], "manifest_sha256": manifest_id}
    if variant in {"verified", "verified-model"}:
        result = verify_request(case["prompt"], backend)
        row["decision"] = result
        source = emit_source(result) if result["status"] == "verified" else None
        if source is not None:
            write_text(directory / f"{label}.py", source)
        row["checks"] = inspect_source(source) if source is not None else {}
        row["static_pass"] = generation_passed(row["checks"], False)
        row["token_limit"] = any(reached_token_limit(a["timing"]) for a in result.get("attempts", []))
    else:
        messages = scene_messages(case["prompt"], version, variant)
        reply, timing = complete(backend, messages, label)
        check = save_generation(reply, directory, label)
        limited = reached_token_limit(timing)
        row.update(messages=messages, checks=check, inference=timing, token_limit=limited,
                   static_pass=generation_passed(check, limited))
    row["seconds"] = perf_counter() - started
    row["artifacts"] = _artifact_hashes(directory, label)
    write_json(directory / f"{label}.json", row)
    return row


def _summary(group: dict, planned: int) -> None:
    rows = group["cases"]
    count = len(rows)
    inference = [row["inference"] for row in rows if "inference" in row]
    group.update(completed_cases=count, planned_cases=planned,
                 syntax_valid_pct=100 * sum(bool(row["checks"].get("syntax_valid")) for row in rows) / count
                 if count else None,
                 static_scene_pct=100 * sum(row["static_pass"] for row in rows) / count if count else None,
                 token_limit_cases=sum(row["token_limit"] for row in rows),
                 decision_counts=dict(Counter(row["decision"]["status"] for row in rows if "decision" in row)))
    if inference:
        group["median_tokens_per_second"] = median(row["tokens_per_second"] for row in inference)
        group["median_first_token_seconds"] = median(row["first_token_seconds"] for row in inference)
        group["median_response_seconds"] = median(row["seconds"] for row in inference)


def _load_rows(directory: Path, cases: list[dict], variant: str, manifest_id: str) -> dict:
    rows = {}
    for case in cases:
        label = f"{variant}-{case['id']}"
        record = directory / f"{label}.json"
        if not record.is_file():
            # These files can survive an interruption before the atomic record commit.
            for suffix in (".raw.txt", ".py"):
                (directory / f"{label}{suffix}").unlink(missing_ok=True)
            continue
        row = json.loads(record.read_bytes())
        if (row["manifest_sha256"] != manifest_id or row["id"] != case["id"] or row["family"] != case["family"]
                or row["artifacts"] != _artifact_hashes(directory, label)):
            raise ManimGPTError(f"Saved benchmark case does not match its manifest or artifacts: {record}")
        rows[case["id"]] = row
    return rows


def benchmark(project: Path, models: list[Model], settings: Settings, policy: MemoryPolicy,
              cases_path: Path, variants: list[str], resume: Path | None = None) -> tuple[Path, bool]:
    suite, digest = read_suite(cases_path)
    cases = suite["cases"]
    if suite.get("manim_version", settings.manim_version) != settings.manim_version:
        raise ManimGPTError("Benchmark and inference Manim versions differ")
    manifest = _manifest(digest, models, settings, variants)
    manifest_id = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["sha256"] = manifest_id
    with heavy_work_lock(project, "benchmark"):
        if resume is None:
            run = run_directory(project, "bench")
            write_json(run / "suite.json", suite)
            write_json(run / "manifest.json", manifest)
        else:
            run = resume.resolve()
            if run.parent != (project / "runs").resolve() or not run.name.startswith("bench-"):
                raise ManimGPTError("Resume requires a benchmark directory under this project's runs directory")
            if not (run / "manifest.json").is_file() or json.loads((run / "manifest.json").read_bytes()) != manifest:
                raise ManimGPTError("Resume manifest mismatch. Repeat the original suite, model, settings and variants.")
        failed = _run_cases(project, models, settings, policy, cases, variants, run, suite, digest, manifest_id)
    return run, failed


def _run_cases(project, models, settings, policy, cases, variants, run, suite, digest, manifest_id) -> bool:
    report = {"suite": suite["name"], "suite_sha256": digest,
              "planned_families": dict(Counter(case["family"] for case in cases)),
              "metrics_scope": "Python compile and Manim scene structure (static only)",
              "runtime_import_success": None, "render_success": None, "math_score": None,
              "instruction_adherence": None, "visual_quality": None, "manifest_sha256": manifest_id, "runs": []}
    failed = False
    for model in models:
        directory = run / model.name
        directory.mkdir(exist_ok=True)
        sessions = sorted(directory.glob("session-*/session.json"))
        entry = {"model": model.name, "session_file": str(sessions[-1]) if sessions else None, "variants": []}
        report["runs"].append(entry)
        pending = {}
        for variant in variants:
            rows = _load_rows(directory, cases, variant, manifest_id)
            group = {"variant": variant, "cases": list(rows.values())}
            entry["variants"].append(group)
            pending[variant] = [case for case in cases if case["id"] not in rows]
        try:
            with ExitStack() as stack:
                backend = None
                loaded = False
                for group in entry["variants"]:
                    variant = group["variant"]
                    if variant != "verified" and pending[variant] and not loaded:
                        session = Path(mkdtemp(prefix="session-", dir=directory))
                        entry["session_file"] = str(session / "session.json")
                        backend = stack.enter_context(load_backend(project, model, settings, policy, session, lock_held=True))
                        loaded = True
                    for case in pending[variant]:
                        current_backend = None if variant == "verified" else backend
                        group["cases"].append(_case(directory, case, variant, current_backend,
                                                    manifest_id, settings.manim_version))
                        _summary(group, len(cases))
                        write_json(run / "benchmark.json", report)
        except ManimGPTError as exc:
            entry["error"] = str(exc)
            failed = True
        for group in entry["variants"]:
            _summary(group, len(cases))
        write_json(run / "benchmark.json", report)
    return failed
