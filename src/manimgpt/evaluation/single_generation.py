"""Generation-level test of single adapters against the backbone in two prompt formats (llama.cpp b12436).

Conditions on the 64 held-out prompts, all greedy (temperature 0, fixed seed, the inference token budget):

* ``backbone``: the adapter-serving base with every LoRA scale at zero, in the adapters' training format (one user
  message).
* ``backbone-improved-prompt``: the same base with the project's "improved" code-only system prompt.
* ``only-<adapter>``: one adapter at scale 1, in the training format.

Adapters are served as GGUF LoRA on the training-derived Q4_K_M base after the pinned converter, tensor-exact
verification, and the deployment-base provenance gate. Each adapter is checked on its own against the backbone and the
training settings; they are never combined. Generated code is never executed: outputs are scored statically.
"""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.adapter_generation import (ADAPTER_BASE, _generate, _text_sha256, backend_request_lora,
                                                    static_metrics, summarize)
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MIB, MemoryPolicy, snapshot
from manimgpt.hardware.power import keep_awake
from manimgpt.manim.generator import scene_messages
from manimgpt.models.loader import Settings, heavy_work_lock, load_backend
from manimgpt.models.registry import registry
from manimgpt.training.adapter_routing import paired_bootstrap
from manimgpt.training.assets import snapshot_path, verify_snapshot
from manimgpt.training.gguf import Blocked, _convert, _require, verify_converter
from manimgpt.training.settings import CONTROL_EXPERT, TrainingSettings
from manimgpt.training.supervise import EXIT_CODES, _execute, adapter_provenance, domain_rows

IMPROVED = "backbone-improved-prompt"
CODE_STARTS = ("from ", "import ", "class ", "```")


def _messages(condition: str, row: dict, server: Settings) -> list[dict] | None:
    return scene_messages(row["prompt"], server.manim_version, "improved") if condition == IMPROVED else None


def _evaluate(project: Path, run: Path, report: dict, adapter_runs: list[Path], overrides: dict,
              reuse: Path | None, server_overrides: dict | None = None) -> str:
    settings = TrainingSettings(**(load_config(project, "training") | overrides))
    policy = MemoryPolicy(**load_config(project, "memory"))
    # Generation budget overrides apply to this run only; configs/inference.yaml stays the project default.
    server = Settings(**(load_config(project, "inference") | (server_overrides or {})))
    report["server_overrides"] = server_overrides or {}
    config = load_config(project, "gguf")
    report["converter"] = verify_converter(project, config, server)
    models = registry(project)[1]
    backbone = models[settings.backbone]
    folder = snapshot_path(project, backbone)
    files = verify_snapshot(folder)
    served = [adapter_provenance([path.resolve()], backbone, files, settings)[0] for path in adapter_runs]
    labels = [adapter["expert"] for adapter in served]
    if len(set(labels)) != len(labels):
        raise ManimGPTError("Each adapter must have a distinct expert or row set")
    splits = {json.dumps(json.loads((Path(adapter["run"]) / "report.json").read_bytes())["data"]["split_sha256"],
                         sort_keys=True) for adapter in served}
    if len(splits) != 1:
        raise ManimGPTError("The adapters were trained against different dataset versions")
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

    rows_by_split, data = domain_rows(project, CONTROL_EXPERT, settings.seed)
    rows = rows_by_split["validation"] + rows_by_split["test"]
    zero = tuple(0.0 for _ in served)
    names = ["backbone", IMPROVED] + [f"only-{label}" for label in labels]
    vectors = {"backbone": zero, IMPROVED: zero}
    for index, label in enumerate(labels):
        vectors[f"only-{label}"] = tuple(1.0 if position == index else 0.0 for position in range(len(served)))
    report.update(base=base.metadata(project), adapters=served, data=data, adapter_order=labels, conditions=names,
                  configuration_overrides=overrides,
                  decoding={"temperature": server.temperature, "seed": server.seed, "max_tokens": server.max_tokens,
                            "context_tokens": server.context_tokens},
                  message_formats={"default": "single user message (the adapters' training format)",
                                   IMPROVED: "the project's improved system prompt plus the user message"})
    manifest = {"mode": "single", "adapter_base_sha256": base.sha256,
                "adapters": [{"expert": adapter["expert"], "peft_sha256": adapter["sha256"],
                              "gguf_sha256": adapter["gguf_conversion"]["sha256"]} for adapter in served],
                "server": asdict(server), "rows": [row["id"] for row in rows],
                "prompt_sha256": _text_sha256(json.dumps([row["prompt"] for row in rows])),
                "improved_system_prompt_sha256": _text_sha256(
                    json.dumps(scene_messages("x", server.manim_version, "improved")[0])),
                "conditions": {name: list(vectors[name]) for name in names}}
    manifest_sha256 = _text_sha256(json.dumps(manifest, sort_keys=True))
    write_json(run / "manifest.json", manifest | {"manifest_sha256": manifest_sha256})
    report["manifest_sha256"] = manifest_sha256
    if reuse is not None:
        previous = json.loads((reuse / "manifest.json").read_bytes())
        if previous.get("manifest_sha256") != manifest_sha256:
            raise ManimGPTError(f"{reuse} was generated under a different manifest; nothing can be reused")
        report["reused_from"] = str(reuse)
    generations = run / "generations"
    generations.mkdir()
    policy.admit(base.size_bytes + headroom)
    started = perf_counter()
    extra = tuple(item for adapter in served for item in ("--lora", adapter["gguf"]))
    (run / "server-adapter-base").mkdir()
    outputs = {}
    with load_backend(project, base, server, policy, run / "server-adapter-base", extra, lock_held=True) as backend:
        loaded = sorted(backend_request_lora(backend), key=lambda item: item["id"])
        if [Path(item["path"]).resolve() for item in loaded] != [Path(adapter["gguf"]).resolve() for adapter in served]:
            raise ManimGPTError(f"llama-server loaded unexpected adapters: {loaded}")
        for name in names:
            for row in rows:
                outputs[(name, row["id"])] = _generate(backend, row, vectors[name], generations,
                                                       f"{row['id']}--{name}", manifest_sha256, reuse,
                                                       _messages(name, row, server))
        # Regenerated live, one per condition: greedy decoding must be reproducible.
        repeats = []
        probe = rows[len(rows) // 2]
        for name in names:
            again = _generate(backend, probe, vectors[name], generations, f"repeat-{probe['id']}--{name}",
                              manifest_sha256, None, _messages(name, probe, server))
            repeats.append({"condition": name, "row": probe["id"],
                            "identical": again["reply"] == outputs[(name, probe["id"])]["reply"]})
    report["determinism"] = repeats
    report["reused_generations"] = sum("reused_from" in output for output in outputs.values())
    report["generation_seconds"] = perf_counter() - started
    if not all(item["identical"] for item in repeats):
        raise ManimGPTError("Greedy generation was not reproducible")

    records = {}
    for name in names:
        records[name] = {}
        for row in rows:
            output = outputs[(name, row["id"])]
            record = static_metrics(output["checks"], row["source"], output["timing"])
            record["starts_with_code"] = output["reply"].lstrip().startswith(CODE_STARTS)
            records[name][row["id"]] = record
    groups = {"all": [row["id"] for row in rows], "validation": [row["id"] for row in rows_by_split["validation"]],
              "test": [row["id"] for row in rows_by_split["test"]]}
    constructions = {row["id"]: row["construction"] for row in rows}
    results = {}
    for name in names:
        results[name] = {group: summarize(records[name], ids) for group, ids in groups.items()}
        results[name]["starts_with_code"] = sum(records[name][row]["starts_with_code"] for row in groups["all"]) / len(
            rows)
        for reference in ("backbone", IMPROVED):
            if name != reference:
                results[name][f"vs {reference}"] = {
                    metric: paired_bootstrap({row: {"loss": float(records[name][row][metric]), "tokens": 1}
                                              for row in groups["all"]},
                                             {row: {"loss": float(records[reference][row][metric]), "tokens": 1}
                                              for row in groups["all"]}, constructions, settings.seed)
                    for metric in ("static_pass", "syntax_valid", "similarity")}
    report["results"] = results
    write_json(run / "records.json", {"records": records})
    return "passed"


def run_single_generation(project: Path, adapter_runs: list[Path], overrides: dict | None = None,
                          reuse: Path | None = None, server_overrides: dict | None = None) -> tuple[dict, int]:
    run = run_directory(project, "adapter-gen")
    report = {"status": "failed", "experiment": "single-adapter-generation",
              "scope": ("greedy generation on 64 held-out prompts, scored statically; generated code is not executed, "
                        "rendered, or checked for correctness"),
              "workers": [], "before": snapshot()}
    started = perf_counter()
    try:
        with heavy_work_lock(project, f"adapter generation · {run.name}"), keep_awake() as awake:
            report["keep_awake_granted"] = awake
            report["status"] = _evaluate(project, run, report, adapter_runs, overrides or {},
                                         reuse.resolve() if reuse else None, server_overrides)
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
