"""Generation-level comparison of trained adapters and prompt routing through llama.cpp b12436.

Every condition uses the same held-out prompts, the same single-user-message format the adapters were trained with,
and the same greedy decoding (temperature 0, fixed seed, the inference token budget). Adapters are served as GGUF LoRA
on the training-derived Q4_K_M base and selected with per-request scales. Generated code is never executed: outputs are
scored statically (Python syntax, Manim import, a Scene subclass with construct, token-limit hits) and by similarity to
the developer-authored reference source. These are not render, correctness, or visual-quality measurements.
"""

import ast
import difflib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory, save_generation
from manimgpt.hardware.monitor import MIB, MemoryPolicy, snapshot
from manimgpt.hardware.power import keep_awake
from manimgpt.manim.generator import generation_passed, reached_token_limit
from manimgpt.models.inference import complete
from manimgpt.models.loader import Settings, heavy_work_lock, load_backend
from manimgpt.models.registry import registry
from manimgpt.routing.prompt_router import ARTIFACT_PATH, PromptRouter
from manimgpt.training.adapter_routing import condition_names, paired_bootstrap, route
from manimgpt.training.assets import snapshot_path, verify_snapshot
from manimgpt.training.gguf import Blocked, _convert, _require, _sha256, verify_converter
from manimgpt.training.settings import CONTROL_EXPERT, TrainingSettings
from manimgpt.training.supervise import EXIT_CODES, _execute, adapter_provenance, domain_rows

ADAPTER_BASE = "coder-0.5b-train-q4"
PRODUCTION_BASE = "coder-0.5b"
DETERMINISM_REPEATS = 4
METRICS = ("static_pass", "syntax_valid", "manim_import", "scene_class", "token_limit", "similarity", "api_jaccard")


def normalized_lines(source: str) -> str:
    return "\n".join(" ".join(line.split()) for line in source.splitlines() if line.strip())


def called_names(source: str) -> set[str] | None:
    """Names of called functions and methods, e.g. NumberLine, Dot, play. None when the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def static_metrics(checks: dict, reference: str, timing: dict) -> dict:
    source = Path(checks["source_file"]).read_text(encoding="utf-8") if checks.get("source_file") else ""
    generated, expected = called_names(source) if source else None, called_names(reference) or set()
    union = (generated or set()) | expected
    return {"static_pass": generation_passed(checks, reached_token_limit(timing)),
            "syntax_valid": bool(checks.get("syntax_valid")),
            "manim_import": bool(checks.get("manim_import_declared")),
            "scene_class": bool(checks.get("scene_classes")),
            "token_limit": reached_token_limit(timing),
            "similarity": (difflib.SequenceMatcher(None, normalized_lines(source), normalized_lines(reference),
                                                   autojunk=False).ratio() if source else 0.0),
            "api_jaccard": len((generated or set()) & expected) / len(union) if generated is not None and union else 0.0,
            "completion_tokens": timing.get("completion_tokens"), "tokens_per_second": timing.get("tokens_per_second")}


def summarize(records: dict, ids: list[str]) -> dict:
    values = {metric: sum(float(records[row][metric]) for row in ids) / len(ids) for metric in METRICS}
    return {"rows": len(ids), **values}


def _generate(backend, row: dict, vector: tuple, directory: Path, stem: str, manifest_sha256: str,
              reuse: Path | None = None, messages: list[dict] | None = None) -> dict:
    """Generate once, or copy a matching generation from an interrupted run with the same manifest."""
    previous = reuse / "generations" / f"{stem}.json" if reuse else None
    if previous is not None and previous.is_file():
        record = json.loads(previous.read_bytes())
        reply = (reuse / "generations" / f"{stem}.raw.txt").read_bytes().decode("utf-8")
        if record["manifest_sha256"] != manifest_sha256 or record["reply_sha256"] != _text_sha256(reply):
            raise ManimGPTError(f"Reused generation {stem} does not match this run's manifest")
        checks = save_generation(reply, directory, stem)
        output = {"reply": reply, "checks": checks, "timing": record["timing"], "reused_from": str(reuse)}
    else:
        messages = messages or [{"role": "user", "content": row["prompt"]}]
        lora = [{"id": index, "scale": scale} for index, scale in enumerate(vector)]
        reply, timing = complete(backend, messages, stem, {"lora": lora} if vector else None)
        checks = save_generation(reply, directory, stem)
        output = {"reply": reply, "checks": checks, "timing": {key: timing.get(key) for key in (
            "completion_tokens", "tokens_per_second", "finish_reason", "context_truncated", "seconds",
            "input_tokens")}}
    write_json(directory / f"{stem}.json", {"row": row["id"], "vector": list(vector), "manifest_sha256": manifest_sha256,
                                            "reply_sha256": _text_sha256(reply), "timing": output["timing"],
                                            "reused_from": output.get("reused_from")})
    return output


def _text_sha256(text: str) -> str:
    from hashlib import sha256

    return sha256(text.encode("utf-8")).hexdigest()


def _comparison(project: Path, run: Path, report: dict, adapter_runs: list[Path], control_run: Path,
                reuse: Path | None = None) -> str:
    settings = TrainingSettings(**load_config(project, "training"))
    policy = MemoryPolicy(**load_config(project, "memory"))
    server = Settings(**load_config(project, "inference"))
    config = load_config(project, "gguf")
    report["converter"] = verify_converter(project, config, server)
    models = registry(project)[1]
    backbone = models[settings.backbone]
    folder = snapshot_path(project, backbone)
    files = verify_snapshot(folder)
    adapters = adapter_provenance([path.resolve() for path in adapter_runs], model=backbone, snapshot_hashes=files,
                                  settings=settings)
    control = adapter_provenance([control_run.resolve()], backbone, files, settings)[0]
    if control["expert"] != CONTROL_EXPERT or any(adapter["expert"] == CONTROL_EXPERT for adapter in adapters):
        raise ManimGPTError(f"Pass domain adapters with --adapters and the {CONTROL_EXPERT} run with --control")
    served = adapters + [control]
    headroom = settings.runtime_headroom_mib * MIB
    for adapter in served:
        outfile = run / f"lora-{adapter['expert']}-{config['lora_outtype']}.gguf"
        adapter["gguf"] = str(outfile)
        adapter["gguf_conversion"] = _convert(
            project, run, f"convert-lora-{adapter['expert']}", "convert_lora_to_gguf.py",
            [adapter["checkpoint"], "--base", folder, "--outtype", config["lora_outtype"]], outfile, config, settings,
            policy, headroom, report)
    base = models[ADAPTER_BASE]
    base_path = base.verify(project)
    verify = _execute(project, run / "verify", {"settings": asdict(settings), "operation": "verify_gguf",
                                                "converter_root": str(project / config["converter_root"]),
                                                "base_gguf": None, "deployment_gguf": str(base_path),
                                                "snapshot": str(folder), "adapters": served},
                      settings, policy, headroom)
    report["workers"].append(verify)
    report["verification"] = _require(verify, "verify")
    if not report["verification"]["deployment_base"]["matches_training_checkpoint"]:
        raise ManimGPTError(f"{ADAPTER_BASE} does not match the training checkpoint; refusing to serve adapters on it")

    rows_by_split, data = domain_rows(project, adapters[0]["expert"])
    rows = rows_by_split["validation"] + rows_by_split["test"]
    router_path = project / ARTIFACT_PATH
    router = PromptRouter.load(router_path)
    available = [adapter["expert"] for adapter in adapters]
    names = condition_names(available) + [f"only-{CONTROL_EXPERT}"]
    order = available + [CONTROL_EXPERT]
    plans = {}
    for name in names:
        plans[name] = {}
        for row in rows:
            weights = ({CONTROL_EXPERT: 1.0} if name == f"only-{CONTROL_EXPERT}"
                       else route(name, row["prompt"], row["expert"], router, available))
            plans[name][row["id"]] = tuple(round(weights.get(expert, 0.0), 6) for expert in order)
    unique = sorted({(row_id, vector) for plan in plans.values() for row_id, vector in plan.items()})
    report.update(base=base.metadata(project), adapters=served, data=data, adapter_order=order,
                  router={"path": str(router_path), "sha256": _sha256(router_path)}, conditions=names,
                  distinct_generations=len(unique), decoding={"temperature": server.temperature, "seed": server.seed,
                                                              "max_tokens": server.max_tokens,
                                                              "context_tokens": server.context_tokens})
    catalog = {row["id"]: row for row in rows}
    production = models[PRODUCTION_BASE]
    # Everything that determines a greedy generation. A later run may reuse generations only under the same manifest.
    manifest = {"adapter_base_sha256": base.sha256, "production_sha256": production.sha256,
                "adapters": [{"expert": adapter["expert"], "peft_sha256": adapter["sha256"],
                              "gguf_sha256": adapter["gguf_conversion"]["sha256"]} for adapter in served],
                "router_sha256": report["router"]["sha256"], "server": asdict(server),
                "message_format": "single user message", "rows": [row["id"] for row in rows],
                "prompt_sha256": _text_sha256(json.dumps([row["prompt"] for row in rows])),
                "conditions": {name: {row: list(vector) for row, vector in plan.items()} for name, plan in plans.items()}}
    manifest_sha256 = _text_sha256(json.dumps(manifest, sort_keys=True))
    write_json(run / "manifest.json", manifest | {"manifest_sha256": manifest_sha256})
    report["manifest_sha256"] = manifest_sha256
    if reuse is not None:
        previous = json.loads((reuse / "manifest.json").read_bytes())
        if previous.get("manifest_sha256") != manifest_sha256:
            raise ManimGPTError(f"{reuse} was generated under a different manifest; nothing can be reused")
        report["reused_from"] = str(reuse)
    outputs = {}
    generations = run / "generations"
    generations.mkdir()
    policy.admit(base.size_bytes + headroom)
    started = perf_counter()
    extra = tuple(item for adapter in served for item in ("--lora", adapter["gguf"]))
    (run / "server-adapter-base").mkdir()
    with load_backend(project, base, server, policy, run / "server-adapter-base", extra, lock_held=True) as backend:
        loaded = sorted(backend_request_lora(backend), key=lambda item: item["id"])
        if [Path(item["path"]).resolve() for item in loaded] != [Path(adapter["gguf"]).resolve() for adapter in served]:
            raise ManimGPTError(f"llama-server loaded unexpected adapters: {loaded}")
        for row_id, vector in unique:
            stem = f"{row_id}--" + "_".join(f"{scale:g}" for scale in vector)
            outputs[(row_id, vector)] = _generate(backend, catalog[row_id], vector, generations, stem,
                                                  manifest_sha256, reuse)
        # Always regenerated live: with reuse, this also checks reproducibility across runs.
        repeats = []
        for row_id, vector in unique[::max(1, len(unique) // DETERMINISM_REPEATS)][:DETERMINISM_REPEATS]:
            again = _generate(backend, catalog[row_id], vector, generations, f"repeat-{row_id}--" +
                              "_".join(f"{scale:g}" for scale in vector), manifest_sha256)
            repeats.append({"row": row_id, "vector": list(vector),
                            "identical": again["reply"] == outputs[(row_id, vector)]["reply"],
                            "original_reused": "reused_from" in outputs[(row_id, vector)]})
    report["determinism"] = repeats
    report["reused_generations"] = sum("reused_from" in output for output in outputs.values())
    report["adapter_base_seconds"] = perf_counter() - started
    if not all(item["identical"] for item in repeats):
        raise ManimGPTError("Greedy generation was not reproducible; memoized conditions would be invalid")

    policy.admit(production.size_bytes + headroom)
    started = perf_counter()
    production_outputs = {}
    (run / "server-production").mkdir()
    with load_backend(project, production, server, policy, run / "server-production", lock_held=True) as backend:
        for row in rows:
            production_outputs[row["id"]] = _generate(backend, row, (), generations, f"{row['id']}--production",
                                                      manifest_sha256, reuse)
    report["production_seconds"] = perf_counter() - started

    records = {name: {} for name in [*names, "production-awq-backbone"]}
    for name in names:
        for row_id, vector in plans[name].items():
            output = outputs[(row_id, vector)]
            records[name][row_id] = static_metrics(output["checks"], catalog[row_id]["source"], output["timing"])
    for row_id, output in production_outputs.items():
        records["production-awq-backbone"][row_id] = static_metrics(output["checks"], catalog[row_id]["source"],
                                                                    output["timing"])
    groups = {"all": [row["id"] for row in rows],
              "validation": [row["id"] for row in rows_by_split["validation"]],
              "test": [row["id"] for row in rows_by_split["test"]],
              "in_domain": [row["id"] for row in rows if row["expert"] in available],
              "off_domain": [row["id"] for row in rows if row["expert"] not in available]}
    constructions = {row["id"]: row["construction"] for row in rows}
    results = {}
    for name, per_row in records.items():
        results[name] = {group: summarize(per_row, ids) for group, ids in groups.items()}
        for reference in ("backbone", f"only-{CONTROL_EXPERT}"):
            if name != reference:
                results[name][f"vs {reference}"] = {
                    metric: paired_bootstrap({row: {"loss": float(per_row[row][metric]), "tokens": 1}
                                              for row in groups["all"]},
                                             {row: {"loss": float(records[reference][row][metric]), "tokens": 1}
                                              for row in groups["all"]}, constructions, settings.seed)
                    for metric in ("static_pass", "similarity", "api_jaccard")}
        for reference in results[name]:
            if reference.startswith("vs "):
                for metric in results[name][reference]:
                    results[name][reference][metric].pop("per_construction", None)
    report["results"] = results
    write_json(run / "records.json", {"plans": {name: {row: list(vector) for row, vector in plan.items()}
                                                for name, plan in plans.items()},
                                      "records": records})
    return "passed"


def backend_request_lora(backend) -> list[dict]:
    from manimgpt.models.inference import request_json

    return request_json(backend, "/lora-adapters", timeout=30)


def run_generation_comparison(project: Path, adapter_runs: list[Path], control_run: Path,
                              reuse: Path | None = None) -> tuple[dict, int]:
    run = run_directory(project, "adapter-gen")
    report = {"status": "failed", "experiment": "adapter-generation-comparison",
              "scope": ("greedy generation on 64 held-out prompts, scored statically and by similarity to the reference "
                        "source; generated code is not executed, rendered, or checked for correctness"),
              "workers": [], "before": snapshot()}
    started = perf_counter()
    try:
        with heavy_work_lock(project, f"adapter generation · {run.name}"), keep_awake() as awake:
            report["keep_awake_granted"] = awake
            report["status"] = _comparison(project, run, report, adapter_runs, control_run,
                                           reuse.resolve() if reuse else None)
    except (ManimGPTError, OSError, KeyError) as exc:
        report["error"] = str(exc)
        if isinstance(exc, Blocked) or str(exc).startswith("Memory admission stopped"):
            report["status"] = "blocked"
    finally:
        report["seconds"] = perf_counter() - started
        report["after"] = snapshot()
        write_json(run / "report.json", report)
    result = {"status": report["status"], "report": str(run / "report.json")}
    if "error" in report:
        result["error"] = report["error"]
    return result, EXIT_CODES.get(report["status"], 1)
