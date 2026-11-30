"""Verify LoRA conversion and per-request adapter scaling on the installed llama.cpp b12436 build.

Steps, all under the shared heavy-work lock:
1. Pin the converter source: archive SHA-256, the commit in its zip comment, the commit llama-server reports, and a
   byte comparison of the extracted converter files against the archive.
2. Convert the exact training checkpoint to a BF16 GGUF (cached) and each PEFT adapter to an F32 GGUF LoRA, in
   supervised workers.
3. Verify every base tensor against the training safetensors and every LoRA tensor and alpha against PEFT.
4. Compute streamed FP32 PyTorch log-probabilities for each adapter scale condition at sampled held-out positions.
5. Serve the BF16 base with both adapters and request next-token log-probabilities on the same token IDs with
   per-request LoRA scales, then compare against the declared criteria.
"""

import json
import math
import statistics
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MIB, MemoryPolicy, snapshot
from manimgpt.models.inference import request_json
from manimgpt.models.loader import Settings, heavy_work_lock, load_backend
from manimgpt.models.registry import registry
from manimgpt.training.assets import safetensors_header, snapshot_path, tensor_inventory, verify_snapshot
from manimgpt.training.settings import TrainingSettings
from manimgpt.training.supervise import (EXIT_CODES, _execute, adapter_provenance, assess, domain_rows,
                                         streamed_budget)

TREE = ("convert_hf_to_gguf.py", "convert_lora_to_gguf.py", "conversion/", "gguf-py/")


class Blocked(ManimGPTError):
    """A supervised step was refused at memory admission."""


def _require(outcome: dict, label: str) -> dict:
    if outcome["status"] == "blocked":
        raise Blocked(f"{label}: {outcome['error']}")
    if outcome["status"] != "passed":
        raise ManimGPTError(f"{label}: {outcome['error']}")
    return outcome["result"]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_converter(project: Path, config: dict, settings: Settings) -> dict:
    archive = project / config["converter_archive"]
    digest = _sha256(archive)
    if digest != config["converter_archive_sha256"]:
        raise ManimGPTError(f"Converter archive does not match the pinned SHA-256: {archive}")
    root = project / config["converter_root"]
    with zipfile.ZipFile(archive) as bundle:
        commit = bundle.comment.decode("ascii").strip()
        if commit != config["converter_commit"]:
            raise ManimGPTError(f"Converter archive commit {commit} differs from the pinned commit")
        members = {}
        for info in bundle.infolist():
            relative = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if not info.is_dir() and relative.startswith(TREE):
                members[relative] = info
        for relative, info in members.items():
            local = root / relative
            if not local.is_file() or local.read_bytes() != bundle.read(info):
                raise ManimGPTError(f"Extracted converter file differs from the archive: {local}")
    for folder in ("conversion", "gguf-py"):
        for path in (root / folder).rglob("*.py"):
            if path.relative_to(root).as_posix() not in members:
                raise ManimGPTError(f"Unexpected Python file in the converter tree: {path}")
    executable = project / settings.backend
    version = subprocess.run([str(executable), "--version"], capture_output=True, text=True, timeout=10, check=False)
    reported = version.stdout + version.stderr
    if f"commit {commit[:9]}" not in reported:
        raise ManimGPTError(f"llama-server reports a different commit: {reported.strip()}")
    return {"archive": str(archive), "archive_sha256": digest, "commit": commit,
            "server_version": reported.strip().splitlines()[0], "files_compared": len(members)}


@dataclass(frozen=True)
class ConvertedGGUF:
    """A locally converted GGUF verified by its recorded SHA-256 before serving."""

    name: str
    path: Path
    sha256: str
    size_bytes: int

    def metadata(self, project: Path) -> dict:
        return {"name": self.name, "path": str(self.path), "sha256": self.sha256, "size_bytes": self.size_bytes,
                "format": "GGUF", "origin": "converted from the pinned safetensors snapshot"}

    def verify(self, project: Path) -> Path:
        if not self.path.is_file() or self.path.stat().st_size != self.size_bytes or _sha256(self.path) != self.sha256:
            raise ManimGPTError(f"Converted GGUF changed after conversion: {self.path}")
        return self.path

    def local_path(self, project: Path) -> Path:
        return self.path


def _run_native(project: Path, run: Path, label: str, args: list, settings: TrainingSettings,
                policy: MemoryPolicy, admit_bytes: int) -> dict:
    """Run a native llama.cpp tool under the Job Object, the physical-RAM guard, and the worker wall timeout."""
    from manimgpt.hardware.monitor import MemoryWatch
    from manimgpt.hardware.windows_job import limited_job

    directory = run / label
    directory.mkdir()
    record = {"label": label, "command": [str(arg) for arg in args], "admission_bytes": admit_bytes,
              "before": snapshot(), "exit_code": None}
    started = perf_counter()
    policy.admit(admit_bytes)
    timeout = settings.wall_seconds_per_worker
    with (directory / "output.log").open("wb") as log:
        process = subprocess.Popen(record["command"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        watch = None
        try:
            with limited_job(process.pid, timeout * settings.threads, settings.process_commit_limit_mib * MIB):
                watch = MemoryWatch(process, policy)
                watch.begin(timeout)
                process.wait(timeout=timeout + 3)
                watch.check()
        finally:
            if process.poll() is None:
                process.kill()
            record["exit_code"] = process.wait(timeout=10)
            if watch:
                watch.close()
                record["sampled_memory"] = watch.end()
            record["seconds"] = perf_counter() - started
            record["after"] = snapshot()
            write_json(directory / "native.json", record)
    if record["exit_code"]:
        raise ManimGPTError(f"{label} exited with {record['exit_code']}; see {directory / 'output.log'}")
    return record


def _quantized_base(project, run, source: "ConvertedGGUF", config, server, settings, policy, report) -> "ConvertedGGUF":
    """Quantize the converted training-snapshot GGUF with the installed llama-quantize (cached with a sidecar)."""
    kind = config["quantize_type"]
    path = source.path.with_name(f"{source.path.stem}-{kind}.gguf")
    sidecar = path.with_suffix(".json")
    expected = {"source_sha256": source.sha256, "type": kind, "llama_build": server.backend_release}
    record = json.loads(sidecar.read_bytes()) if sidecar.is_file() else None
    if record is None or record["source"] != expected or not path.is_file() or _sha256(path) != record["sha256"]:
        executable = (project / server.backend).with_name("llama-quantize.exe")
        # The tool maps the input and writes one tensor at a time; admit the input size plus runtime headroom.
        report["quantize"] = _run_native(project, run, "quantize-base",
                                         [executable, source.path, path, kind, str(settings.threads)],
                                         settings, policy, source.size_bytes + settings.runtime_headroom_mib * MIB)
        record = {"sha256": _sha256(path), "bytes": path.stat().st_size, "source": expected}
        write_json(sidecar, record)
        report["base_quantization"] = "quantized"
    else:
        report["base_quantization"] = "reused verified cache"
    return ConvertedGGUF(path.stem, path, record["sha256"], record["bytes"])


def _check_rows(project: Path, experts: list[str], per_construction: int) -> tuple[list[dict], dict]:
    rows, data = domain_rows(project, experts[0])
    held_out = [row for split in ("validation", "test") for row in rows[split] if row["expert"] in experts]
    chosen, seen = [], {}
    for row in sorted(held_out, key=lambda item: item["id"]):
        if seen.get(row["construction"], 0) < per_construction:
            seen[row["construction"]] = seen.get(row["construction"], 0) + 1
            chosen.append(row)
    return chosen, data


def _pearson(xs: list[float], ys: list[float]) -> float:
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    spread = math.sqrt(sum((x - mean_x) ** 2 for x in xs) * sum((y - mean_y) ** 2 for y in ys))
    return covariance / spread if spread else float("nan")


def compare_logprobs(reference: dict, served: dict, conditions: list[str], config: dict) -> dict:
    """Agreement per condition and adapter-induced deltas relative to the zero-scale condition."""
    base = conditions[0]
    results = {}
    for condition in conditions:
        top1, errors, coverage, deltas = [], [], [], []
        for row_id, sample in reference.items():
            for index in range(len(sample["positions"])):
                torch_now = dict(zip(sample["conditions"][condition]["top_ids"][index],
                                     sample["conditions"][condition]["top_logprobs"][index]))
                llama_now = served[row_id][condition][index]
                top1.append(sample["conditions"][condition]["top_ids"][index][0]
                            == max(llama_now, key=lambda item: item[1])[0])
                shared = [(token, value) for token, value in llama_now if token in torch_now]
                coverage.append(len(shared) / len(llama_now))
                errors.extend(abs(value - torch_now[token]) for token, value in shared)
                if condition != base:
                    torch_base = dict(zip(sample["conditions"][base]["top_ids"][index],
                                          sample["conditions"][base]["top_logprobs"][index]))
                    llama_base = dict(served[row_id][base][index])
                    for token, value in llama_now:
                        if token in torch_now and token in torch_base and token in llama_base:
                            deltas.append((value - llama_base[token], torch_now[token] - torch_base[token]))
        errors.sort()
        item = {"positions": len(top1), "top1_agreement": sum(top1) / len(top1),
                "llama_top_tokens_found_in_reference": statistics.fmean(coverage),
                "logprob_abs_error": {"median": statistics.median(errors), "p95": errors[int(0.95 * (len(errors) - 1))],
                                      "max": errors[-1], "pairs": len(errors)}}
        if deltas:
            served_delta, reference_delta = [pair[0] for pair in deltas], [pair[1] for pair in deltas]
            slope = (sum(x * y for x, y in deltas) / sum(y * y for y in reference_delta)
                     if any(reference_delta) else float("nan"))
            item["delta_vs_zero_scale"] = {
                "pairs": len(deltas), "pearson": _pearson(served_delta, reference_delta),
                "slope_through_origin": slope,
                "median_abs_reference_delta": statistics.median(abs(y) for y in reference_delta),
                "median_abs_delta_error": statistics.median(abs(x - y) for x, y in deltas)}
        results[condition] = item
    low, high = config["delta_slope_range"]
    checks = {"base_top1_agreement": results[base]["top1_agreement"] >= config["min_base_top1_agreement"]}
    for condition in conditions[1:]:
        delta = results[condition].get("delta_vs_zero_scale", {})
        checks[f"{condition} pearson"] = delta.get("pearson", 0.0) >= config["min_delta_correlation"]
        checks[f"{condition} slope"] = low <= delta.get("slope_through_origin", 0.0) <= high
    return {"conditions": results, "checks": checks, "passed": all(checks.values())}


def _convert(project, run, label, script, args, outfile, config, settings, policy, admit_bytes, report) -> dict:
    request = {"settings": asdict(settings), "operation": "run_converter", "label": label, "script": script,
               "args": [str(arg) for arg in args], "outfile": str(outfile),
               "converter_root": str(project / config["converter_root"])}
    outcome = _execute(project, run / label, request, settings, policy, admit_bytes)
    report["workers"].append(outcome)
    return _require(outcome, label)


def _gguf_check(project: Path, run: Path, report: dict, adapter_runs: list[Path], overrides: dict,
                training: dict | None = None) -> str:
    settings = TrainingSettings(**(load_config(project, "training") | (training or {})))
    report["training_overrides"] = training or {}
    policy = MemoryPolicy(**load_config(project, "memory"))
    server = Settings(**load_config(project, "inference"))
    config = load_config(project, "gguf") | overrides
    report["configuration_overrides"] = overrides
    report["converter"] = verify_converter(project, config, server)
    model = registry(project)[1][settings.backbone]
    folder = snapshot_path(project, model)
    files = verify_snapshot(folder)
    adapters = adapter_provenance([path.resolve() for path in adapter_runs], model, files, settings)
    conditions = [",".join(f"{scale:g}" for scale in vector) for vector in config["conditions"]]
    if any(len(vector) != len(adapters) for vector in config["conditions"]) or any(config["conditions"][0]):
        raise ManimGPTError("Each condition needs one scale per adapter, and the first must be all zeros")
    inventory = tensor_inventory(folder / "model.safetensors")
    header = safetensors_header(folder / "model.safetensors")
    largest = max(math.prod(entry["shape"]) for entry in header.values())
    headroom = settings.runtime_headroom_mib * MIB

    base_path = None
    if config["server_base"] == "registry":
        base = registry(project)[1][config["server_base_model"]]
        if base.status != "inference":
            raise ManimGPTError(f"{base.name} has no pinned inference GGUF")
        report["base"] = base.metadata(project) | {"mode": "pinned deployment GGUF"}
    elif config["server_base"] in {"converted", "quantized"}:
        cache = project / "models" / "converted"
        cache.mkdir(parents=True, exist_ok=True)
        stem = f"{folder.name}-{config['base_outtype']}-{config['converter_commit'][:9]}"
        base_path, sidecar = cache / f"{stem}.gguf", cache / f"{stem}.json"
        expected_source = {"snapshot_hashes": files, "converter_commit": config["converter_commit"],
                           "outtype": config["base_outtype"]}
        record = json.loads(sidecar.read_bytes()) if sidecar.is_file() else None
        if (record is None or record["source"] != expected_source or not base_path.is_file()
                or _sha256(base_path) != record["sha256"]):
            # Whole-tensor conversion temporaries for the largest tensor plus the documented runtime headroom.
            transient = largest * config["conversion_bytes_per_parameter"][config["base_outtype"]]
            result = _convert(project, run, "convert-base", "convert_hf_to_gguf.py",
                              [folder, "--outtype", config["base_outtype"]], base_path, config, settings, policy,
                              headroom + transient, report)
            record = {"sha256": result["sha256"], "bytes": result["bytes"], "source": expected_source}
            write_json(sidecar, record)
            report["base_conversion"] = "converted"
        else:
            report["base_conversion"] = "reused verified cache"
        base = ConvertedGGUF(stem, base_path, record["sha256"], record["bytes"])
        report["base"] = base.metadata(project) | {"mode": "converted training snapshot"}
        if config["server_base"] == "quantized":
            base = _quantized_base(project, run, base, config, server, settings, policy, report)
            report["base"] = base.metadata(project) | {
                "mode": f"{config['quantize_type']} quantized by llama-quantize from the converted training snapshot",
                "source_gguf": str(base_path)}
    else:
        raise ManimGPTError("server_base must be registry, converted, or quantized")
    for adapter in adapters:
        outfile = run / f"lora-{adapter['expert']}-{config['lora_outtype']}.gguf"
        adapter["gguf"] = str(outfile)
        adapter["gguf_conversion"] = _convert(
            project, run, f"convert-lora-{adapter['expert']}", "convert_lora_to_gguf.py",
            [adapter["checkpoint"], "--base", folder, "--outtype", config["lora_outtype"]], outfile, config, settings,
            policy, headroom, report)
    verify = _execute(project, run / "verify", {"settings": asdict(settings), "operation": "verify_gguf",
                                                "converter_root": str(project / config["converter_root"]),
                                                "base_gguf": str(base_path) if base_path else None,
                                                "deployment_gguf": (str(base.local_path(project))
                                                                    if config["server_base"] in {"registry", "quantized"}
                                                                    else None),
                                                "snapshot": str(folder), "adapters": adapters},
                      settings, policy, headroom)
    report["workers"].append(verify)
    report["verification"] = _require(verify, "verify")

    rows, data = _check_rows(project, [adapter["expert"] for adapter in adapters], config["rows_per_construction"])
    report.update(rows=[row["id"] for row in rows], data=data)
    budget = streamed_budget(inventory, header, json.loads((folder / "config.json").read_bytes()), "float32",
                             settings, policy, settings.domain_max_sequence_length, len(rows))
    admission = assess(budget)
    report["reference_admission"] = admission
    if not admission["admitted"]:
        report["error"] = "Streamed reference blocked at memory admission"
        return "blocked"
    reference = _execute(project, run / "reference", {
        "settings": asdict(settings), "operation": "gguf_reference", "snapshot": str(folder), "rows": rows,
        "adapters": adapters, "conditions": config["conditions"], "positions_per_row": config["positions_per_row"],
        "reference_top_logprobs": config["reference_top_logprobs"],
        "worker_admission_bytes": budget["worker_admission_bytes"]},
        settings, policy, max(stage["process_bytes"] for stage in budget["stages"].values()))
    report["workers"].append(reference)
    samples = _require(reference, "reference")["samples"]

    # The server maps the base GGUF; admit its size plus documented context and compute headroom.
    policy.admit(base.size_bytes + headroom)
    extra = tuple(item for adapter in adapters for item in ("--lora", adapter["gguf"]))
    served = {row_id: {condition: [] for condition in conditions} for row_id in samples}
    server_dir = run / "server"
    server_dir.mkdir()
    started = perf_counter()
    with load_backend(project, base, server, policy, server_dir, extra, lock_held=True) as backend:
        loaded = request_json(backend, "/lora-adapters", timeout=30)
        paths = [Path(item["path"]).resolve() for item in sorted(loaded, key=lambda item: item["id"])]
        if paths != [Path(adapter["gguf"]).resolve() for adapter in adapters]:
            raise ManimGPTError(f"llama-server loaded unexpected adapters: {loaded}")
        report["server_adapters"] = loaded
        requests = 0
        for vector, condition in zip(config["conditions"], conditions, strict=True):
            for row_id, sample in samples.items():
                for position in sample["positions"]:
                    backend.watch.begin(server.request_timeout_seconds)
                    try:
                        response = request_json(backend, "/completion", {
                            "prompt": sample["ids"][:position + 1], "n_predict": 1,
                            "n_probs": config["server_top_logprobs"], "temperature": 0.0, "cache_prompt": False,
                            "post_sampling_probs": False, "seed": server.seed,
                            "lora": [{"id": index, "scale": scale} for index, scale in enumerate(vector)]},
                            timeout=server.request_timeout_seconds)
                    finally:
                        backend.watch.end()
                    backend.watch.check()
                    probabilities = response["completion_probabilities"][0]["top_logprobs"]
                    served[row_id][condition].append([(item["id"], item["logprob"]) for item in probabilities])
                    requests += 1
        report["server"] = {"requests": requests, "seconds": perf_counter() - started,
                            "session": str(server_dir / "session.json")}
    report["comparison"] = compare_logprobs(samples, served, conditions, config)
    # Provenance gate: adapters are deployable only on a base whose unquantized tensors equal the training weights.
    deployment = report["verification"].get("deployment_base")
    if deployment is not None:
        matches = deployment["matches_training_checkpoint"]
        report["comparison"]["checks"]["base_matches_training_checkpoint"] = matches
        report["comparison"]["passed"] = report["comparison"]["passed"] and matches
    report["adapters"] = adapters
    write_json(run / "served-logprobs.json", served)
    if config.get("diagnostic_dequantized_reference") and config["server_base"] in {"registry", "quantized"}:
        # Same streamed FP32 math on the dequantized deployment weights. This separates quantization of the base from
        # llama.cpp's LoRA application. It does not change the declared verdict above.
        diagnostic = _execute(project, run / "reference-dequantized", {
            "settings": asdict(settings), "operation": "gguf_reference", "snapshot": str(folder), "rows": rows,
            "adapters": adapters, "conditions": config["conditions"],
            "positions_per_row": config["positions_per_row"],
            "reference_top_logprobs": config["reference_top_logprobs"],
            "converter_root": str(project / config["converter_root"]),
            "base_gguf_weights": str(base.local_path(project)),
            "worker_admission_bytes": budget["worker_admission_bytes"]},
            settings, policy, max(stage["process_bytes"] for stage in budget["stages"].values()))
        report["workers"].append(diagnostic)
        try:
            result = _require(diagnostic, "dequantized reference")
            report["diagnostic_dequantized_base"] = compare_logprobs(result["samples"], served, conditions, config) | {
                "weights": result["weights"], "gguf_quantization": result["gguf_quantization"],
                "scope": "diagnostic only; the declared criteria compare against the training weights"}
        except ManimGPTError as exc:
            report["diagnostic_dequantized_base"] = {"error": str(exc)}
    return "passed" if report["comparison"]["passed"] else "failed"


def run_gguf_check(project: Path, adapter_runs: list[Path], overrides: dict | None = None,
                   training: dict | None = None) -> tuple[dict, int]:
    run = run_directory(project, "gguf")
    report = {"status": "failed", "experiment": "gguf-adapter-check",
              "scope": ("llama.cpp b12436 conversion and per-request LoRA scaling compared with streamed FP32 "
                        "PyTorch next-token log-probabilities; not a generation-quality measurement"),
              "workers": [], "before": snapshot()}
    started = perf_counter()
    try:
        with heavy_work_lock(project, f"gguf check · {run.name}"):
            report["status"] = _gguf_check(project, run, report, adapter_runs, overrides or {}, training)
    except (ManimGPTError, OSError, subprocess.SubprocessError, KeyError) as exc:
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
    elif "comparison" in report:
        result["checks"] = report["comparison"]["checks"]
    return result, EXIT_CODES.get(report["status"], 1)
