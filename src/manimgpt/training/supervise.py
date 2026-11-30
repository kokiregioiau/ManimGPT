"""Supervised CPU research workers for the LoRA gate and the synthetic sparse-routing reference.

The parent holds the shared heavy-work lock, measures physical RAM, runs stage admission from the verified safetensors
header, and launches one Windows child at a time under a Job Object and the project memory guard. Each child exits before
the next starts, so a reload worker always loads a clean backbone.
"""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import psutil
import yaml

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MIB, MemoryPolicy, MemoryWatch, snapshot
from manimgpt.hardware.power import keep_awake
from manimgpt.hardware.windows_job import limited_job
from manimgpt.models.loader import heavy_work_lock
from manimgpt.models.registry import registry
from manimgpt.training.assets import safetensors_header, snapshot_path, tensor_inventory, verify_snapshot
from manimgpt.training.settings import (ALL_EXPERT_ROW_SETS, CONTROL_EXPERT, SHARED_EXPERT, TrainingSettings,
                                        target_paths)

BYTES_PER_PARAMETER = {"float32": 4, "bfloat16": 2}
STORED_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
VOCAB_CHUNK = 4096  # Matches manimgpt.training.streamed.VOCAB_CHUNK, which needs PyTorch to import.
WORKER_ADMISSION_EXIT = 2
EXIT_CODES = {"passed": 0, "failed": 1, "blocked": 2}


class StageWatch(MemoryWatch):
    """Project memory guard that also attributes each parent-side sample to the child's announced stage."""

    def __init__(self, process: subprocess.Popen, policy: MemoryPolicy, events: Path):
        self.events = events
        self.offset = 0
        self.stage = "startup"
        self.completed = []
        self.failure = None
        self.by_stage = {}
        super().__init__(process, policy)

    def _read_events(self) -> None:
        try:
            with self.events.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except FileNotFoundError:
            return
        complete = data[:data.rfind(b"\n") + 1]
        self.offset += len(complete)
        for line in complete.splitlines():
            event = json.loads(line)
            if event["event"] == "start":
                self.stage = event["stage"]
            elif event["event"] == "end":
                self.completed.append(event["stage"])
                self.stage = f"after {event['stage']}"
            elif event["event"] == "failed":
                self.failure = {"stage": event["stage"], "error": event.get("error")}

    def _take_sample(self) -> dict:
        reading = super()._take_sample()
        self._read_events()
        try:
            private = self.backend.memory_info().private
        except (psutil.Error, AttributeError):
            private = 0
        entry = self.by_stage.setdefault(self.stage, {"samples": 0, "peak_child_working_set_bytes": 0,
                                                      "peak_child_private_bytes": 0,
                                                      "min_available_physical_bytes": None})
        entry["samples"] += 1
        entry["peak_child_working_set_bytes"] = max(entry["peak_child_working_set_bytes"],
                                                    reading["backend_working_set_bytes"])
        entry["peak_child_private_bytes"] = max(entry["peak_child_private_bytes"], private)
        low = entry["min_available_physical_bytes"]
        available = reading["available_physical_bytes"]
        entry["min_available_physical_bytes"] = available if low is None else min(low, available)
        return reading


def _python_command(project: Path, request: Path) -> list[str]:
    if sys.platform != "win32":
        raise ManimGPTError("The supervised research environment targets Windows x64")
    env = project / "experiments" / "cpu" / ".venv"
    try:
        lines = (env / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
        home = next(line.split("=", 1)[1].strip() for line in lines if line.startswith("home ="))
    except (FileNotFoundError, StopIteration) as exc:
        raise ManimGPTError("Sync the Python 3.12 environment under experiments/cpu first") from exc
    # The base interpreter avoids the venv launcher's second process, so the Job Object holds exactly one process.
    executable = Path(home) / "python.exe"
    launcher = Path(__file__).with_name("_worker.py")
    purelib = env / "Lib" / "site-packages"
    return [str(executable), "-I", "-S", "-X", "faulthandler", str(launcher), str(purelib), str(launcher.parents[2]),
            str(request)]


def _execute(project: Path, directory: Path, request: dict, settings: TrainingSettings, policy: MemoryPolicy,
             admit_bytes: int = 0) -> dict:
    directory.mkdir()
    file = directory / "request.json"
    write_json(file, request | {"memory_policy": asdict(policy)})
    start = perf_counter()
    events = directory / "stages.jsonl"
    report = {"status": "failed", "operation": request["operation"], "before": snapshot(), "exit_code": None,
              "admission_bytes": admit_bytes}
    watch = None
    try:
        command = _python_command(project, file)
        policy.admit(admit_bytes)
        env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                            "OMP_NUM_THREADS": str(settings.threads), "MKL_NUM_THREADS": str(settings.threads)}
        with (directory / "stdout.log").open("wb") as out, (directory / "stderr.log").open("wb") as err:
            child = subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.PIPE, stdout=out, stderr=err,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                with limited_job(child.pid, settings.wall_seconds_per_worker * settings.threads,
                                 settings.process_commit_limit_mib * MIB):
                    watch = StageWatch(child, policy, events)
                    watch.begin(settings.wall_seconds_per_worker)
                    child.stdin.write(b"1")
                    child.stdin.close()
                    child.wait(timeout=settings.wall_seconds_per_worker + 3)
                    watch.check()
            finally:
                if child.poll() is None:
                    child.kill()
                report["exit_code"] = child.wait(timeout=10)
                child.stdin.close()
                if watch:
                    watch.close()
                    report["sampled_memory"] = watch.end()
        if report["exit_code"] == WORKER_ADMISSION_EXIT:
            report["status"] = "blocked"
            raise ManimGPTError("Worker refused a stage at memory admission")
        if report["exit_code"]:
            raise ManimGPTError(f"Worker returned {report['exit_code']}; see {directory / 'stderr.log'}")
        report["result"] = json.loads((directory / "result.json").read_bytes())
        report["status"] = "passed"
    except (OSError, subprocess.SubprocessError, ManimGPTError) as exc:
        report["error"] = str(exc)
        if str(exc).startswith("Memory admission stopped"):
            report["status"] = "blocked"
    except BaseException as exc:
        report["error"] = f"Interrupted: {type(exc).__name__}"
        raise
    finally:
        if watch:
            watch._read_events()
            report.update(last_completed_stage=watch.completed[-1] if watch.completed else None,
                          completed_stages=watch.completed, failed_stage=watch.failure, stage_memory=watch.by_stage)
        if events.is_file():
            report["stages"] = [json.loads(line) for line in events.read_bytes().splitlines(keepends=True)
                                if line.endswith(b"\n")]
        stderr = directory / "stderr.log"
        if report["status"] != "passed" and stderr.is_file():
            report["stderr_tail"] = stderr.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        report["seconds"] = perf_counter() - start
        report["after"] = snapshot()
        write_json(directory / "worker.json", report)
    return report


def minimum_training_bytes(inventory: dict, precision: str, runtime_mib: int, reserve_mib: int) -> int:
    return inventory["parameters"] * BYTES_PER_PARAMETER[precision] + (runtime_mib + reserve_mib) * MIB


def frozen_prefix_budget(inventory: dict, target_layers: list[int]) -> tuple[int, list[int]]:
    layers = inventory["layer_parameters"]
    prefix = [layer for layer in layers if layer < min(target_layers)]
    if not prefix or set(target_layers) - layers.keys():
        raise ManimGPTError("Frozen-prefix offloading needs blocks before the first valid LoRA target")
    # Layers at and after the first target need to stay resident for the backward pass.
    resident = inventory["parameters"] - sum(layers[layer] for layer in prefix)
    return resident + max(layers[layer] for layer in prefix), prefix


def target_shapes(header: dict, settings: TrainingSettings) -> dict[str, list[int]]:
    shapes = {}
    for name in target_paths(settings):
        entry = header.get(f"{name}.weight")
        if entry is None or len(entry["shape"]) != 2:
            raise ManimGPTError(f"The checkpoint has no two-dimensional weight for LoRA target {name}")
        shapes[name] = entry["shape"]
    return shapes


def stage_budget(inventory: dict, header: dict, model_config: dict, precision: str, settings: TrainingSettings,
                 policy: MemoryPolicy, resident_parameters: int | None = None) -> dict:
    """Bytes each gate stage needs, derived from the verified header plus documented runtime headroom and reserve."""
    parameters = inventory["parameters"] if resident_parameters is None else resident_parameters
    weights = parameters * BYTES_PER_PARAMETER[precision]
    headroom = settings.runtime_headroom_mib * MIB
    tokens = settings.max_sequence_length
    vocab, hidden, intermediate = (model_config[key] for key in ("vocab_size", "hidden_size", "intermediate_size"))
    # One-sample upper bound: FP32 logits, log-softmax, and their gradient at every position, plus saved attention
    # and MLP activations for each trainable block. Frozen blocks keep no autograd state.
    activations = 3 * tokens * vocab * 4 + len(settings.target_layers) * tokens * (16 * hidden + 3 * intermediate) * 4
    shapes = target_shapes(header, settings)
    lora_parameters = sum(settings.rank * (rows + columns) for rows, columns in shapes.values())
    optimizer = lora_parameters * 4 * 4  # parameter, gradient, and two AdamW moments
    stages = {
        "import_dependencies": headroom,
        "load_frozen_backbone": headroom + weights,
        "forward_backward": headroom + weights + activations,
        "optimizer_step": headroom + weights + activations + optimizer,
        "reload_and_compare": headroom + weights + tokens * vocab * 4,
    }
    reserve = policy.minimum_available_mib * MIB
    return {"precision": precision, "stored_dtypes": inventory["stored_dtypes"], "parameters_resident": parameters,
            "weight_bytes": weights, "runtime_headroom_bytes": headroom, "activation_estimate_bytes": activations,
            "lora_target_shapes": shapes, "lora_parameters": lora_parameters, "optimizer_state_bytes": optimizer,
            "physical_reserve_bytes": reserve, "worker_admission_bytes": weights + activations,
            "stages": {name: {"process_bytes": value, "required_available_bytes": value + reserve}
                       for name, value in stages.items()},
            "peak_required_available_bytes": max(stages.values()) + reserve}


def streamed_budget(inventory: dict, header: dict, model_config: dict, precision: str, settings: TrainingSettings,
                    policy: MemoryPolicy, tokens: int | None = None, cached_sequences: int = 0) -> dict:
    """Bytes per stage for the exact layer-streamed fit.

    Frozen prefix blocks are read and released one at a time. Target blocks are resident in the compute precision.
    The tied head stays in its stored dtype and is cast one vocabulary chunk at a time inside the loss.
    """
    per = BYTES_PER_PARAMETER[precision]
    stored = max(STORED_BYTES[dtype] for dtype in inventory["stored_dtypes"])
    head_key = "lm_head.weight" if "lm_head.weight" in header else "model.embed_tokens.weight"
    head_bytes = header[head_key]["data_offsets"][1] - header[head_key]["data_offsets"][0]
    layers = inventory["layer_parameters"]
    first = min(settings.target_layers)
    prefix = [layer for layer in layers if layer < first]
    resident = [layer for layer in layers if layer >= first]
    if not prefix or set(settings.target_layers) - set(resident):
        raise ManimGPTError("Layer streaming needs frozen blocks before the first valid LoRA target")
    hidden, intermediate = model_config["hidden_size"], model_config["intermediate_size"]
    tokens = tokens or settings.max_sequence_length
    headroom = settings.runtime_headroom_mib * MIB
    # Cached block inputs plus per-sequence causal masks, bounded by the sequence cap.
    cache = cached_sequences * (tokens * hidden * BYTES_PER_PARAMETER[precision] + tokens * tokens * 4)
    largest_prefix = max(layers[layer] for layer in prefix)
    resident_parameters = sum(layers[layer] for layer in resident)
    # One cast weight chunk plus FP32 logits, probabilities, and gradient rows for at most every position.
    head_chunk = VOCAB_CHUNK * hidden * 4 + 3 * tokens * VOCAB_CHUNK * 4
    activations = len(resident) * tokens * (16 * hidden + 3 * intermediate) * 4
    shapes = target_shapes(header, settings)
    lora_parameters = sum(settings.rank * (rows + columns) for rows, columns in shapes.values())
    optimizer = lora_parameters * 4 * 4
    stages = {
        "import_dependencies": headroom,
        "stream_frozen_prefix": headroom + largest_prefix * (per + stored) + 2 * tokens * hidden * 4 + cache,
        "fit_resident_tail": (headroom + head_bytes + resident_parameters * per + head_chunk + activations + optimizer
                              + cache),
        "reload_and_compare": headroom + head_bytes + resident_parameters * per + head_chunk + cache,
    }
    reserve = policy.minimum_available_mib * MIB
    peak = max(stages.values())
    return {"mode": "layer-streamed", "precision": precision, "stored_dtypes": inventory["stored_dtypes"],
            "sequence_cap": tokens, "cached_sequences": cached_sequences, "cache_bound_bytes": cache,
            "streamed_prefix_blocks": prefix, "resident_blocks": resident,
            "largest_streamed_block_parameters": largest_prefix, "resident_block_parameters": resident_parameters,
            "head_tensor": head_key, "head_stored_bytes": head_bytes, "weight_bytes": head_bytes + resident_parameters * per,
            "runtime_headroom_bytes": headroom, "activation_estimate_bytes": activations + head_chunk,
            "lora_target_shapes": shapes, "lora_parameters": lora_parameters, "optimizer_state_bytes": optimizer,
            "physical_reserve_bytes": reserve, "worker_admission_bytes": peak - headroom,
            "stages": {name: {"process_bytes": value, "required_available_bytes": value + reserve}
                       for name, value in stages.items()},
            "peak_required_available_bytes": peak + reserve}


def assess(budget: dict) -> dict:
    measured = snapshot()
    available = measured["available_physical_bytes"]
    shortfalls = {name: max(0, stage["required_available_bytes"] - available) for name, stage in budget["stages"].items()}
    blocked = [name for name, value in shortfalls.items() if value]
    return {"available_physical_bytes": available, "total_physical_bytes": measured["total_physical_bytes"],
            "required_available_bytes": budget["peak_required_available_bytes"],
            "shortfall_bytes": max(shortfalls.values()), "stage_shortfall_bytes": shortfalls,
            "first_blocked_stage": blocked[0] if blocked else None, "admitted": not blocked, "snapshot": measured}


def _fit_and_reload(project: Path, run: Path, request: dict, settings: TrainingSettings, policy: MemoryPolicy,
                    budget: dict, report: dict, streamed: bool = False) -> str:
    operations = ("streamed_fit", "streamed_reload") if streamed else ("fit", "reload")
    peak = max(stage["process_bytes"] for stage in budget["stages"].values())
    for operation in operations:
        outcome = _execute(project, run / f"{operation}-{request['precision']}", request | {"operation": operation},
                           settings, policy, peak)
        report["workers"].append(outcome)
        if outcome["status"] != "passed":
            report["gate_stage"] = (outcome.get("failed_stage") or {}).get("stage") or operation
            report["error"] = f"{operation}: {outcome['error']}"
            return outcome["status"]
    return "passed"


def _gate(project: Path, run: Path, settings: TrainingSettings, policy: MemoryPolicy, report: dict,
          precision: str | None, offload_frozen: bool, streamed: bool = False) -> str:
    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    started = perf_counter()
    files = verify_snapshot(folder)
    report["snapshot_verification_seconds"] = perf_counter() - started
    weights = folder / "model.safetensors"
    inventory = tensor_inventory(weights)
    header = safetensors_header(weights)
    model_config = json.loads((folder / "config.json").read_bytes())
    fixture_bytes = Path(__file__).with_name("gate_fixtures.yaml").read_bytes()
    metadata = {"backbone": model.repo, "revision": model.revision, "license": model.license,
                "snapshot_hashes": files, "fixture_sha256": sha256(fixture_bytes).hexdigest()}
    report.update(provenance=metadata, inventory=inventory, attempts=[],
                  mode="layer-streamed" if streamed else "offloaded-prefix" if offload_frozen else "full-model")
    resident = None
    request = {"settings": asdict(settings), "snapshot": str(folder), "fixtures": yaml.safe_load(fixture_bytes),
               "provenance": metadata}
    if offload_frozen:
        if inventory["stored_dtypes"] != ["BF16"]:
            raise ManimGPTError("Frozen-prefix offloading requires the verified BF16 training snapshot")
        resident, prefix = frozen_prefix_budget(inventory, settings.target_layers)
        request["offload_prefix"] = prefix
        report["offload_prefix"] = prefix
    status = "failed"
    for candidate in [precision] if precision else ["float32", "bfloat16"]:
        attempt = {"precision": candidate}
        report["attempts"].append(attempt)
        if candidate == "bfloat16":
            # Operator support first: a real-weight block probe needs only one block in memory.
            probe = _execute(project, run / "bf16-probe", request | {"operation": "precision_probe",
                                                                      "precision": "bfloat16"},
                             settings, policy, settings.runtime_headroom_mib * MIB)
            report["workers"].append(probe)
            attempt["operator_probe"] = {"status": probe["status"], "worker": str(run / "bf16-probe" / "worker.json")}
            if probe["status"] != "passed":
                attempt["status"] = "failed"
                report.update(gate_stage="bf16_operator_probe", error=f"BF16 probe: {probe.get('error')}")
                return "failed"
        if streamed:
            budget = streamed_budget(inventory, header, model_config, candidate, settings, policy)
        else:
            budget = stage_budget(inventory, header, model_config, candidate, settings, policy, resident)
        admission = assess(budget)
        attempt.update(budget=budget, admission=admission)
        if not admission["admitted"]:
            attempt["status"] = "blocked"
            status = "blocked"
            report.update(gate_stage="memory_admission", blocked_stage=admission["first_blocked_stage"],
                          error=(f"{candidate}: {admission['available_physical_bytes'] / MIB:.0f} MiB available, "
                                 f"{admission['required_available_bytes'] / MIB:.0f} MiB required "
                                 f"(shortfall {admission['shortfall_bytes'] / MIB:.0f} MiB)"))
            continue
        attempt_request = request | {"precision": candidate, "checkpoint": str(run / f"checkpoint-{candidate}"),
                                     "worker_admission_bytes": budget["worker_admission_bytes"]}
        status = _fit_and_reload(project, run, attempt_request, settings, policy, budget, report, streamed)
        attempt["status"] = status
        if status == "passed":
            report.pop("error", None)
            report.pop("gate_stage", None)
        return status
    return status


def _pipeline_check(project: Path, run: Path, settings: TrainingSettings, policy: MemoryPolicy, report: dict,
                    precision: str | None, streamed: bool = False) -> str:
    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    files = verify_snapshot(folder)
    fixture_bytes = Path(__file__).with_name("gate_fixtures.yaml").read_bytes()
    target = run / "random-qwen2"
    request = {"settings": asdict(settings)}
    outcome = _execute(project, run / "fixture", request | {"operation": "build_fixture", "source": str(folder),
                                                            "target": str(target)},
                       settings, policy, settings.runtime_headroom_mib * MIB)
    report["workers"].append(outcome)
    if outcome["status"] != "passed":
        report["error"] = f"synthetic fixture: {outcome['error']}"
        return outcome["status"]
    weights = target / "model.safetensors"
    inventory = tensor_inventory(weights)
    candidate = precision or "float32"
    budget_for = streamed_budget if streamed else stage_budget
    budget = budget_for(inventory, safetensors_header(weights), json.loads((target / "config.json").read_bytes()),
                        candidate, settings, policy)
    report["mode"] = "layer-streamed" if streamed else "full-model"
    metadata = {"backbone": "manimgpt/synthetic-qwen2", "revision": outcome["result"]["sha256"],
                "scope": outcome["result"]["scope"], "fixture_sha256": sha256(fixture_bytes).hexdigest(),
                "tokenizer_upstream_revision": model.revision, "tokenizer_upstream_sha256": files["tokenizer.json"]}
    report.update(provenance=metadata, inventory=inventory, budget=budget, admission=assess(budget),
                  precision=candidate)
    request.update(snapshot=str(target), fixtures=yaml.safe_load(fixture_bytes), provenance=metadata,
                   precision=candidate, checkpoint=str(run / f"checkpoint-{candidate}"),
                   worker_admission_bytes=budget["worker_admission_bytes"], compare_full_model=streamed)
    return _fit_and_reload(project, run, request, settings, policy, budget, report, streamed)


def domain_rows(project: Path, expert: str, seed: int = 42) -> tuple[dict, dict]:
    """Checksummed Phase 2 rows: the expert's training rows plus every validation and test row.

    For the mixed control, the training rows are one seeded row per expert, the same count as one expert's rows.
    """
    import random

    from manimgpt.routing import data as routing_data

    folder = project / "datasets" / "manim-v1"
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    labels_text = Path(routing_data.__file__).with_name("labels.yaml").read_text(encoding="utf-8")
    labels = yaml.safe_load(labels_text)["construction_labels"]
    if expert not in set(labels.values()) and expert not in ALL_EXPERT_ROW_SETS:
        raise ManimGPTError(f"No constructions are labeled {expert}")
    splits, hashes = {}, {}
    for split in ("train", "validation", "test"):
        entry = manifest["files"][split]
        payload = (folder / entry["filename"]).read_bytes()
        hashes[split] = sha256(payload).hexdigest()
        if hashes[split] != entry["sha256"]:
            raise ManimGPTError(f"{entry['filename']} does not match the dataset manifest")
        records = [json.loads(line) for line in payload.splitlines() if line.strip()]
        if len(records) != entry["count"]:
            raise ManimGPTError(f"{entry['filename']} has an unexpected row count")
        splits[split] = [{"id": row["id"], "construction": row["construction"], "expert": labels[row["construction"]],
                          "split": split, "prompt": row["instruction"], "source": row["source"]} for row in records]
    constructions = [{row["construction"] for row in rows} for rows in splits.values()]
    if sum(map(len, constructions)) != len(set().union(*constructions)):
        raise ManimGPTError("Dataset splits share a construction")
    if expert == CONTROL_EXPERT:
        rng = random.Random(seed)
        train = []
        for name in sorted(set(labels.values())):
            candidates = sorted((row for row in splits["train"] if row["expert"] == name), key=lambda row: row["id"])
            train.append(rng.choice(candidates))
        selection = "one seeded training row per expert"
    elif expert == SHARED_EXPERT:
        train = list(splits["train"])
        selection = "every training row from every expert"
    else:
        train = [row for row in splits["train"] if row["expert"] == expert]
        selection = "all training rows labeled with the expert"
    rows = {"train": train, "validation": splits["validation"], "test": splits["test"]}
    provenance = {"dataset": manifest["dataset_version"], "manifest_sha256": sha256(manifest_bytes).hexdigest(),
                  "split_sha256": hashes, "label_map_sha256": sha256(labels_text.encode("utf-8")).hexdigest(),
                  "expert": expert, "train_selection": selection, "train_rows": len(rows["train"]),
                  "train_row_ids": [row["id"] for row in rows["train"]],
                  "train_constructions": sorted({row["construction"] for row in rows["train"]}),
                  "domain_validation_constructions": sorted({row["construction"] for row in rows["validation"]
                                                             if row["expert"] == expert}),
                  "domain_test_constructions": sorted({row["construction"] for row in rows["test"]
                                                       if row["expert"] == expert}),
                  "held_out_benchmark": "ManimBench-Lite v1 not used"}
    return rows, provenance


def _domain(project: Path, run: Path, settings: TrainingSettings, policy: MemoryPolicy, report: dict,
            precision: str | None, pipeline: bool) -> str:
    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    files = verify_snapshot(folder)
    rows, data = domain_rows(project, settings.domain_expert, settings.seed)
    metadata = {"backbone": model.repo, "revision": model.revision, "license": model.license, "snapshot_hashes": files}
    snapshot_folder = folder
    if pipeline:
        target = run / "random-qwen2"
        outcome = _execute(project, run / "fixture", {"settings": asdict(settings), "operation": "build_fixture",
                                                      "source": str(folder), "target": str(target)},
                           settings, policy, settings.runtime_headroom_mib * MIB)
        report["workers"].append(outcome)
        if outcome["status"] != "passed":
            report["error"] = f"synthetic fixture: {outcome['error']}"
            return outcome["status"]
        snapshot_folder = target
        metadata = {"backbone": "manimgpt/synthetic-qwen2", "revision": outcome["result"]["sha256"],
                    "scope": outcome["result"]["scope"], "tokenizer_upstream_revision": model.revision}
    weights = snapshot_folder / "model.safetensors"
    inventory = tensor_inventory(weights)
    candidate = precision or "float32"
    cached = len(rows["train"]) + len(rows["validation"]) + len(rows["test"])
    budget = streamed_budget(inventory, safetensors_header(weights), json.loads((snapshot_folder / "config.json")
                                                                                .read_bytes()),
                             candidate, settings, policy, settings.domain_max_sequence_length, cached)
    admission = assess(budget)
    report.update(mode="layer-streamed domain adapter", expert=settings.domain_expert, precision=candidate,
                  provenance=metadata, data=data, inventory=inventory, budget=budget, admission=admission)
    if not admission["admitted"]:
        report.update(gate_stage="memory_admission", blocked_stage=admission["first_blocked_stage"],
                      error=(f"{candidate}: {admission['available_physical_bytes'] / MIB:.0f} MiB available, "
                             f"{admission['required_available_bytes'] / MIB:.0f} MiB required "
                             f"(shortfall {admission['shortfall_bytes'] / MIB:.0f} MiB)"))
        return "blocked"
    request = {"settings": asdict(settings), "snapshot": str(snapshot_folder), "rows": rows, "data_provenance": data,
               "provenance": metadata, "precision": candidate, "checkpoint": str(run / f"adapter-{candidate}"),
               "compare_full_model": pipeline}
    # Each worker is admitted for the work it does. The reload worker streams and caches only the held-out rows it
    # re-checks (the expert's own, or all of them for the control) and runs no optimizer.
    held_out = rows["validation"] + rows["test"]
    reload_rows = len(held_out) if settings.domain_expert in ALL_EXPERT_ROW_SETS else sum(
        row["expert"] == settings.domain_expert for row in held_out)
    reload_budget = streamed_budget(inventory, safetensors_header(weights),
                                    json.loads((snapshot_folder / "config.json").read_bytes()), candidate, settings,
                                    policy, settings.domain_max_sequence_length, reload_rows)
    report["reload_budget"] = reload_budget
    headroom = settings.runtime_headroom_mib * MIB
    admissions = {
        "domain_fit": max(budget["stages"][stage]["process_bytes"]
                          for stage in ("stream_frozen_prefix", "fit_resident_tail")),
        "domain_reload": max(reload_budget["stages"][stage]["process_bytes"]
                             for stage in ("stream_frozen_prefix", "reload_and_compare")),
    }
    for operation in ("domain_fit", "domain_reload"):
        worker_request = request | {"operation": operation, "worker_admission_bytes": admissions[operation] - headroom}
        outcome = _execute(project, run / operation, worker_request, settings, policy, admissions[operation])
        report["workers"].append(outcome)
        if outcome["status"] != "passed":
            report["gate_stage"] = (outcome.get("failed_stage") or {}).get("stage") or operation
            report["error"] = f"{operation}: {outcome['error']}"
            return outcome["status"]
    return "passed"


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def adapter_provenance(run_dirs: list[Path], model, snapshot_hashes: dict, settings: TrainingSettings) -> list[dict]:
    """Refuse to combine adapters unless they share the pinned backbone, data, and adapter configuration."""
    adapters, split_hashes = [], set()
    for run_dir in run_dirs:
        data = json.loads((run_dir / "report.json").read_bytes())
        if data.get("experiment") != "domain" or data.get("status") != "passed":
            raise ManimGPTError(f"{run_dir} is not a passed pretrained domain-adapter run")
        fit = next(worker for worker in data["workers"] if worker["operation"] == "domain_fit")["result"]
        checkpoint = Path(fit["checkpoint"]).parent
        config = json.loads((checkpoint / "adapter_config.json").read_bytes())
        digest = _file_sha256(checkpoint / "adapter_model.safetensors")
        if digest != fit["checkpoint_sha256"]:
            raise ManimGPTError(f"Adapter weights in {checkpoint} changed after training")
        if (config["base_model_name_or_path"], config["revision"]) != (model.repo, model.revision):
            raise ManimGPTError(f"{checkpoint} was trained on a different backbone")
        if data["provenance"]["snapshot_hashes"] != snapshot_hashes:
            raise ManimGPTError(f"{run_dir} used different backbone files")
        if (config["r"], config["lora_alpha"], sorted(config["target_modules"])) != (
                settings.rank, settings.alpha, sorted(target_paths(settings))):
            raise ManimGPTError(f"{checkpoint} uses a different adapter configuration")
        split_hashes.add(json.dumps(data["data"]["split_sha256"], sort_keys=True))
        adapters.append({"expert": data["expert"], "run": str(run_dir), "checkpoint": str(checkpoint),
                         "sha256": digest, "config_sha256": _file_sha256(checkpoint / "adapter_config.json"),
                         "r": config["r"], "alpha": config["lora_alpha"], "precision": data["precision"],
                         "train_constructions": data["data"]["train_constructions"]})
    experts = [adapter["expert"] for adapter in adapters]
    constructions = [set(adapter["train_constructions"]) for adapter in adapters]
    if len(set(experts)) != len(experts) or sum(map(len, constructions)) != len(set().union(*constructions)):
        raise ManimGPTError("Compared adapters must cover distinct experts with disjoint training constructions")
    if len(split_hashes) != 1:
        raise ManimGPTError("Compared adapters were trained on different dataset versions")
    return adapters


def _compare(project: Path, run: Path, settings: TrainingSettings, policy: MemoryPolicy, report: dict,
             precision: str | None, adapter_runs: list[Path], control_run: Path | None = None) -> str:
    from manimgpt.routing.prompt_router import ARTIFACT_PATH

    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    files = verify_snapshot(folder)
    adapters = adapter_provenance([path.resolve() for path in adapter_runs], model, files, settings)
    if any(adapter["expert"] == CONTROL_EXPERT for adapter in adapters):
        raise ManimGPTError("Pass the mixed control with --control, not as a routable adapter")
    control = None
    if control_run is not None:
        # Same backbone, data, and configuration checks; its rows intentionally span every expert.
        control = adapter_provenance([control_run.resolve()], model, files, settings)[0]
        if control["expert"] != CONTROL_EXPERT:
            raise ManimGPTError(f"--control must be a {CONTROL_EXPERT} run")
        control_hashes = json.loads((Path(control["run"]) / "report.json").read_bytes())["data"]["split_sha256"]
        expert_hashes = json.loads((Path(adapters[0]["run"]) / "report.json").read_bytes())["data"]["split_sha256"]
        if control_hashes != expert_hashes:
            raise ManimGPTError("The control was trained against a different dataset version")
    rows, data = domain_rows(project, adapters[0]["expert"])
    held_out = {"validation": rows["validation"], "test": rows["test"]}
    if json.dumps(data["split_sha256"], sort_keys=True) != json.dumps(
            json.loads((Path(adapters[0]["run"]) / "report.json").read_bytes())["data"]["split_sha256"],
            sort_keys=True):
        raise ManimGPTError("The current dataset differs from the one the adapters were trained against")
    router = project / ARTIFACT_PATH
    router_info = {"path": str(router), "sha256": _file_sha256(router)}
    candidate = precision or adapters[0]["precision"]
    weights = folder / "model.safetensors"
    inventory = tensor_inventory(weights)
    cached = len(held_out["validation"]) + len(held_out["test"])
    budget = streamed_budget(inventory, safetensors_header(weights), json.loads((folder / "config.json").read_bytes()),
                             candidate, settings, policy, settings.domain_max_sequence_length, cached)
    admission = assess(budget)
    metadata = {"backbone": model.repo, "revision": model.revision, "snapshot_hashes": files}
    report.update(mode="held-out adapter comparison", precision=candidate, adapters=adapters, control=control,
                  router=router_info, provenance=metadata, data=data, budget=budget, admission=admission)
    if not admission["admitted"]:
        report.update(gate_stage="memory_admission", blocked_stage=admission["first_blocked_stage"],
                      error=(f"{candidate}: {admission['available_physical_bytes'] / MIB:.0f} MiB available, "
                             f"{admission['required_available_bytes'] / MIB:.0f} MiB required"))
        return "blocked"
    request = {"settings": asdict(settings), "operation": "compare_adapters", "snapshot": str(folder),
               "rows": held_out, "adapters": adapters, "control": control, "router": router_info,
               "provenance": metadata,
               "data_provenance": data, "precision": candidate,
               "worker_admission_bytes": budget["worker_admission_bytes"]}
    peak = max(stage["process_bytes"] for stage in budget["stages"].values())
    outcome = _execute(project, run / "compare", request, settings, policy, peak)
    report["workers"].append(outcome)
    if outcome["status"] != "passed":
        report["error"] = f"compare: {outcome['error']}"
    return outcome["status"]


def _reference(project: Path, run: Path, settings: TrainingSettings, policy: MemoryPolicy, report: dict) -> str:
    request = {"settings": asdict(settings)}
    headroom = settings.runtime_headroom_mib * MIB
    outcome = _execute(project, run / "train", request | {"operation": "reference"}, settings, policy, headroom)
    report["workers"].append(outcome)
    if outcome["status"] != "passed":
        report["error"] = outcome["error"]
        return outcome["status"]
    # A fresh process rebuilds every module from the saved safetensors and reproduces the held-out outputs.
    reload = _execute(project, run / "reload", request | {"operation": "reference_reload",
                                                          "artifacts": str(run / "train")},
                      settings, policy, headroom)
    report["workers"].append(reload)
    if reload["status"] != "passed":
        report["error"] = f"reload: {reload['error']}"
    return reload["status"]


def run_experiment(project: Path, kind: str, precision: str | None = None, offload_frozen: bool = False,
                   overrides: dict | None = None, streamed: bool = False,
                   adapter_runs: list[Path] | None = None, control_run: Path | None = None,
                   on_run=None) -> tuple[dict, int]:
    settings = TrainingSettings(**(load_config(project, "training") | (overrides or {})))
    policy = MemoryPolicy(**load_config(project, "memory"))
    run = run_directory(project, kind)
    if on_run is not None:
        on_run(run)
    report = {"status": "failed", "experiment": kind, "configuration": asdict(settings),
              "configuration_overrides": overrides or {}, "memory_policy": asdict(policy), "workers": []}
    if kind == "adapter-smoke":
        report["scope"] = ("pipeline check on a randomly initialized tiny Qwen2 with the pinned tokenizer; "
                           "no pretrained weights are trained")
    elif kind == "reference":
        report["scope"] = "synthetic PyTorch reference"
    elif kind == "compare":
        report["scope"] = ("held-out teacher-forced comparison of pretrained domain adapters and prompt routing; "
                           "no generation, rendering, or GGUF measurement")
    elif kind == "domain-smoke":
        report["scope"] = ("pipeline check of cached-prefix domain training on a random tiny Qwen2 with the pinned "
                           "tokenizer, replayed on the full PEFT model; no pretrained weights are trained")
    started = perf_counter()
    try:
        with heavy_work_lock(project, f"{kind} · {run.name}"), keep_awake() as awake:
            report["keep_awake_granted"] = awake
            report["before"] = snapshot()
            if kind == "adapter-gate":
                report["status"] = _gate(project, run, settings, policy, report, precision, offload_frozen, streamed)
            elif kind == "adapter-smoke":
                report["status"] = _pipeline_check(project, run, settings, policy, report, precision, streamed)
            elif kind in {"domain", "domain-smoke"}:
                report["status"] = _domain(project, run, settings, policy, report, precision, kind == "domain-smoke")
            elif kind == "compare":
                report["status"] = _compare(project, run, settings, policy, report, precision, adapter_runs or [],
                                            control_run)
            else:
                report["status"] = _reference(project, run, settings, policy, report)
    except (ManimGPTError, OSError) as exc:
        report["error"] = str(exc)
    finally:
        report["seconds"] = perf_counter() - started
        report["after"] = snapshot()
        write_json(run / "report.json", report)
    result = {"status": report["status"], "report": str(run / "report.json")}
    for key in ("gate_stage", "blocked_stage", "error"):
        if key in report:
            result[key] = report[key]
    return result, EXIT_CODES.get(report["status"], 1)
