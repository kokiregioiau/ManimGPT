"""Supervised worker operations for the llama.cpp GGUF adapter check.

The converters and the GGUF reader come from the pinned llama.cpp b12436 source tree. Tensor data is compared with plain
offset reads so neither file is memory-mapped into the worker's working set.
"""

import math
import runpy
import sys
from hashlib import file_digest
from pathlib import Path

import torch

from manimgpt.config import ManimGPTError
from manimgpt.training.cpu_feasibility import encode_fixture
from manimgpt.training.streamed import VOCAB_CHUNK, SafetensorsReader, StreamedQwen2, _supervised, resident_targets


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _gguf(root: Path):
    sys.path.insert(0, str(root / "gguf-py"))
    import gguf

    return gguf


def run_converter(request: dict, settings, stage) -> dict:
    root = Path(request["converter_root"])
    script = root / request["script"]
    outfile = Path(request["outfile"])
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    previous = sys.argv
    with stage(request["label"]):
        sys.argv = [str(script), *request["args"], "--outfile", str(outfile)]
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise ManimGPTError(f"{script.name} exited with {exc.code}") from exc
        finally:
            sys.argv = previous
    if not outfile.is_file():
        raise ManimGPTError(f"{script.name} did not write {outfile}")
    return {"script": script.name, "arguments": request["args"], "outfile": str(outfile),
            "bytes": outfile.stat().st_size, "sha256": _sha256(outfile)}


def _read(path: Path, offset: int, count: int) -> bytes:
    with path.open("rb", buffering=0) as stream:
        stream.seek(offset)
        data = stream.read(count)
    if len(data) != count:
        raise ManimGPTError(f"Short read from {path}")
    return data


def _field(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    value = field.parts[field.data[0]]
    try:
        return bytes(value).decode("utf-8") if value.dtype.kind == "u" and value.dtype.itemsize == 1 else value.tolist()[0]
    except (AttributeError, IndexError):
        return value


def verify_gguf(request: dict, settings, stage) -> dict:
    """Base tensors must equal the training safetensors; LoRA tensors and alpha must equal the PEFT checkpoint."""
    import json

    gguf = _gguf(Path(request["converter_root"]))
    result = {}
    blocks = json.loads((Path(request["snapshot"]) / "config.json").read_bytes())["num_hidden_layers"]
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, blocks)
    if request.get("base_gguf"):
        result["base"] = _verify_base(gguf, names, blocks, request, stage)
    if request.get("deployment_gguf"):
        with stage("check_deployment_base_provenance"):
            result["deployment_base"] = _deployment_provenance(gguf, names, request)
    adapters = []
    for adapter in request["adapters"]:
        with stage(f"verify_lora_gguf_{adapter['expert']}"):
            adapters.append(_verify_lora(gguf, names, adapter))
    result["adapters"] = adapters
    return result


def _verify_base(gguf, names, blocks, request, stage) -> dict:
    with stage("verify_base_gguf"):
        path = Path(request["base_gguf"])
        reader = gguf.GGUFReader(path)
        source = SafetensorsReader(Path(request["snapshot"]) / "model.safetensors")
        if int(_field(reader, "qwen2.block_count")) != blocks:
            raise ManimGPTError("Converted base GGUF has a different block count")
        mapping = {}
        for key in source.tensors:
            target = names.get_name(key, try_suffixes=(".weight", ".bias"))
            if target is None:
                raise ManimGPTError(f"No GGUF name for {key}")
            mapping[target] = key
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        missing = sorted(set(mapping) - set(tensors))
        extra = sorted(set(tensors) - set(mapping))
        if missing:
            raise ManimGPTError(f"Base GGUF lacks tensors: {missing[:5]}")
        exact, upcast, types = 0, 0, {}
        f16_rounding = {"tensors": 0, "changed_values": 0, "max_abs_change": 0.0}
        widths = {"BF16": 2, "F16": 2, "F32": 4}
        for name, key in mapping.items():
            tensor = tensors[name]
            entry = source.tensors[key]
            kind = tensor.tensor_type.name
            types[kind] = types.get(kind, 0) + 1
            if kind not in widths or entry["dtype"] not in widths:
                raise ManimGPTError(f"Unexpected GGUF type {kind} for {name} ({entry['dtype']} source)")
            if kind != entry["dtype"] and not (entry["dtype"] == "BF16" and kind in {"F32", "F16"}):
                raise ManimGPTError(f"Unexpected GGUF type {kind} for {name} ({entry['dtype']} source)")
            # Compare in row chunks of at most 16 MiB of source data so memory stays bounded for any tensor size.
            count = math.prod(entry["shape"])
            rows = entry["shape"][0] if len(entry["shape"]) == 2 else 1
            per_row = count // rows
            step = max(1, (16 * 2**20) // (per_row * widths[entry["dtype"]]))
            start = entry["data_offsets"][0]
            for first in range(0, rows, step):
                last = min(rows, first + step)
                values = (last - first) * per_row
                expected = source._read(start + first * per_row * widths[entry["dtype"]],
                                        values * widths[entry["dtype"]])
                actual = _read(path, int(tensor.data_offset) + first * per_row * widths[kind], values * widths[kind])
                if kind == entry["dtype"]:
                    if actual != bytes(expected):
                        raise ManimGPTError(f"GGUF tensor {name} differs from {key}")
                    continue
                stored = torch.frombuffer(expected, dtype=torch.bfloat16).float()
                if kind == "F32":
                    if not torch.equal(stored, torch.frombuffer(bytearray(actual), dtype=torch.float32)):
                        raise ManimGPTError(f"GGUF tensor {name} is not the exact upcast of {key}")
                    continue
                # The converter's path: BF16 -> FP32 -> numpy float16 (round to nearest even).
                rounded = stored.numpy().astype("float16")
                if rounded.tobytes() != actual:
                    raise ManimGPTError(f"GGUF tensor {name} is not the converter's F16 rounding of {key}")
                written = torch.from_numpy(rounded.astype("float32"))
                f16_rounding["max_abs_change"] = max(f16_rounding["max_abs_change"],
                                                     float((written - stored).abs().max()))
                f16_rounding["changed_values"] += int((written != stored).sum())
            if kind == entry["dtype"]:
                exact += 1
            elif kind == "F32":
                upcast += 1
            else:
                f16_rounding["tensors"] += 1
        return {"path": str(path), "architecture": _field(reader, "general.architecture"),
                "blocks": blocks, "tensors": len(tensors), "matched": len(mapping),
                "byte_identical": exact, "exact_bf16_to_f32_upcasts": upcast,
                "exact_converter_f16_roundings": f16_rounding, "gguf_tensor_types": types,
                "unmatched_gguf_tensors": extra}


def _deployment_provenance(gguf, names, request) -> dict:
    """A quantized base can only carry these adapters if its unquantized tensors equal the training checkpoint.

    Norm weights and biases stay F32 in llama.cpp quantization, so they must be exact upcasts of the training BF16
    values. Activation-aware rescaling (AWQ) or a different checkpoint changes them.
    """
    path = Path(request["deployment_gguf"])
    reader = gguf.GGUFReader(path)
    source = SafetensorsReader(Path(request["snapshot"]) / "model.safetensors")
    lookup = {names.get_name(key, try_suffixes=(".weight", ".bias")): key for key in source.tensors}
    identical, different = 0, []
    for tensor in reader.tensors:
        if tensor.tensor_type.name != "F32" or tensor.name not in lookup:
            continue
        key = lookup[tensor.name]
        expected = source.tensor(key).float().flatten()
        written = torch.frombuffer(bytearray(_read(path, int(tensor.data_offset), int(tensor.n_bytes))),
                                   dtype=torch.float32)
        if written.numel() == expected.numel() and torch.equal(written, expected):
            identical += 1
        else:
            different.append({"tensor": tensor.name, "source": key,
                              "relative_difference": float((written - expected).norm() / expected.norm()),
                              "median_ratio": float((written / expected.where(expected != 0, torch.ones(1)))
                                                    .median())})
    metadata = {key: _field(reader, key) for key in ("general.name", "general.finetune", "general.basename")}
    return {"path": str(path), "metadata": metadata, "f32_tensors_compared": identical + len(different),
            "identical": identical, "different": len(different), "examples": different[:6],
            "matches_training_checkpoint": not different}


def _verify_lora(gguf, names, adapter) -> dict:
    path = Path(adapter["gguf"])
    reader = gguf.GGUFReader(path)
    meta = {"general.type": _field(reader, "general.type"), "adapter.type": _field(reader, "adapter.type"),
            "adapter.lora.alpha": _field(reader, "adapter.lora.alpha")}
    if meta["general.type"] != "adapter" or meta["adapter.type"] != "lora" or not math.isclose(
            float(meta["adapter.lora.alpha"]), adapter["alpha"]):
        raise ManimGPTError(f"Unexpected LoRA GGUF metadata in {path}: {meta}")
    peft = SafetensorsReader(Path(adapter["checkpoint"]) / "adapter_model.safetensors")
    expected_names = {}
    for key in peft.tensors:
        part = "a" if ".lora_A." in key else "b"
        hf_weight = key.removeprefix("base_model.model.").replace(f".lora_{part.upper()}.weight", ".weight")
        expected_names[f"{names.get_name(hf_weight, try_suffixes=('.weight',))}.lora_{part}"] = key
    compared = {}
    for tensor in reader.tensors:
        hf_name = expected_names.get(tensor.name)
        if hf_name is None:
            raise ManimGPTError(f"No PEFT tensor for {tensor.name}")
        expected = peft.tensor(hf_name).float()
        written = torch.frombuffer(bytearray(_read(path, int(tensor.data_offset), int(tensor.n_bytes))),
                                   dtype=torch.float32)
        if written.numel() != expected.numel() or not torch.equal(written, expected.flatten()):
            raise ManimGPTError(f"LoRA GGUF tensor {tensor.name} differs from {hf_name}")
        compared[tensor.name] = {"peft": hf_name, "shape": list(expected.shape),
                                 "gguf_type": tensor.tensor_type.name}
    if len(compared) != len(peft.tensors):
        raise ManimGPTError(f"LoRA GGUF has {len(compared)} tensors, PEFT has {len(peft.tensors)}")
    return {"expert": adapter["expert"], "path": str(path), "metadata": meta, "tensors_identical": compared}


class QuantizedRows:
    """A 2-D GGUF tensor kept in its raw quantized bytes; row slices are dequantized to FP32 on demand."""

    def __init__(self, gguf, raw, qtype, columns: int):
        self.gguf, self.raw, self.qtype = gguf, raw, qtype
        self.shape = (raw.shape[0], columns)

    def __getitem__(self, item: slice) -> torch.Tensor:
        rows = self.raw[item]
        values = self.gguf.quants.dequantize(rows, self.qtype).reshape(rows.shape[0], self.shape[1])
        return torch.from_numpy(values.astype("float32", copy=False))


class GGUFWeights:
    """SafetensorsReader-compatible view of a quantized GGUF, exposing Hugging Face tensor names.

    Block weights are dequantized when read. The output head stays quantized and is dequantized per vocabulary chunk.
    """

    def __init__(self, gguf, path: Path, blocks: int, hf_names: list[str]):
        import numpy

        self.gguf, self.numpy, self.path = gguf, numpy, Path(path)
        reader = gguf.GGUFReader(self.path)
        if int(_field(reader, "qwen2.block_count")) != blocks:
            raise ManimGPTError("GGUF block count differs from the snapshot configuration")
        names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, blocks)
        available = {tensor.name: tensor for tensor in reader.tensors}
        self.entries = {}
        for key in [*hf_names, "lm_head.weight"]:
            target = names.get_name(key, try_suffixes=(".weight", ".bias"))
            if target in available:
                tensor = available[target]
                shape = [int(value) for value in reversed(tensor.shape)]
                self.entries[key] = {"name": target, "type": tensor.tensor_type, "shape": shape,
                                     "offset": int(tensor.data_offset), "bytes": int(tensor.n_bytes)}
        self.tensors = {key: {"shape": entry["shape"]} for key, entry in self.entries.items()}
        self.quantization = {entry["name"]: entry["type"].name for entry in self.entries.values()}

    def _raw(self, entry):
        data = self.numpy.frombuffer(bytearray(_read(self.path, entry["offset"], entry["bytes"])), dtype=self.numpy.uint8)
        return data.reshape(entry["shape"][0], -1) if len(entry["shape"]) == 2 else data

    def _dense(self, entry) -> torch.Tensor:
        if entry["type"].name == "F32":
            values = self.numpy.frombuffer(bytearray(_read(self.path, entry["offset"], entry["bytes"])),
                                           dtype=self.numpy.float32)
        else:
            values = self.gguf.quants.dequantize(self._raw(entry), entry["type"])
        return torch.from_numpy(values.astype("float32", copy=False).reshape(entry["shape"]).copy())

    def tensor(self, key: str):
        # Whole 2-D tensors requested here (the output head, or the tied embedding serving as the head) stay quantized
        # and are dequantized per vocabulary chunk. Block weights go through block() and are dense.
        entry = self.entries[key]
        if entry["type"].name != "F32" and len(entry["shape"]) == 2:
            return QuantizedRows(self.gguf, self._raw(entry), entry["type"], entry["shape"][1])
        return self._dense(entry)

    def rows(self, key: str, indices: list[int]) -> torch.Tensor:
        entry = self.entries[key]
        row_bytes = entry["bytes"] // entry["shape"][0]
        raw = self.numpy.stack([self.numpy.frombuffer(bytearray(_read(self.path, entry["offset"] + index * row_bytes,
                                                                      row_bytes)), dtype=self.numpy.uint8)
                                for index in indices])
        values = self.gguf.quants.dequantize(raw, entry["type"]).reshape(len(indices), entry["shape"][1])
        return torch.from_numpy(values.astype("float32", copy=False).copy())

    def block(self, layer: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer}."
        return {key.removeprefix(prefix): self._dense(entry) for key, entry in self.entries.items()
                if key.startswith(prefix)}


def gguf_reference(request: dict, settings, stage) -> dict:
    """Streamed FP32 log-probabilities at sampled assistant positions for each adapter scale condition."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    folder = Path(request["snapshot"])
    rows = request["rows"]
    with stage("tokenize_rows"):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        encoded = {row["id"]: encode_fixture(tokenizer, {"id": row["id"], "prompt": row["prompt"],
                                                         "source": row["source"]},
                                             settings.domain_max_sequence_length) for row in rows}
    with stage("open_verified_snapshot", request.get("worker_admission_bytes")):
        weights = None
        if request.get("base_gguf_weights"):
            # Diagnostic: the same streamed FP32 math on the dequantized deployment GGUF weights.
            import json as _json

            gguf = _gguf(Path(request["converter_root"]))
            source = SafetensorsReader(folder / "model.safetensors")
            blocks = _json.loads((folder / "config.json").read_bytes())["num_hidden_layers"]
            weights = GGUFWeights(gguf, Path(request["base_gguf_weights"]), blocks, list(source.tensors))
            missing = sorted(set(source.tensors) - set(weights.tensors))
            if missing:
                raise ManimGPTError(f"Deployment GGUF lacks tensors for {missing[:5]}")
        model = StreamedQwen2(folder, "float32", settings, weights)
    cached, streaming = model.stream_prefix({row_id: batch[0] for row_id, batch in encoded.items()}, stage)
    with stage("load_tail_and_adapters"):
        layers, norm, head = model.build_tail()
        modules = resident_targets(layers, settings)
        base = {path: module.weight.detach().clone() for path, module in modules.items()}
        deltas = []
        for adapter in request["adapters"]:
            tensors = load_file(Path(adapter["checkpoint"]) / "adapter_model.safetensors")
            scale = adapter["alpha"] / adapter["r"]
            deltas.append({path: scale * (tensors[f"base_model.model.{path}.lora_B.weight"].float()
                                          @ tensors[f"base_model.model.{path}.lora_A.weight"].float())
                           for path in modules})
    for layer in layers.values():
        layer.eval()
    samples = {}
    for row_id, batch in encoded.items():
        supervised = batch[1].tolist()
        count = request["positions_per_row"]
        picks = [supervised[round(index * (len(supervised) - 1) / (count - 1))] for index in range(count)]
        samples[row_id] = {"ids": batch[0][0].tolist(), "positions": picks,
                           "targets": [int(batch[0][0, position + 1]) for position in picks], "conditions": {}}
    top = request["reference_top_logprobs"]
    with stage("reference_logprobs"):
        for condition in request["conditions"]:
            key = ",".join(f"{scale:g}" for scale in condition)
            with torch.no_grad():
                for path, module in modules.items():
                    merged = base[path].clone()
                    for scale, delta in zip(condition, deltas, strict=True):
                        merged += scale * delta[path]
                    module.weight.copy_(merged)
                for row_id, sample in samples.items():
                    final = model.tail_hidden(layers, norm, cached[row_id])[0, sample["positions"]]
                    logits = torch.cat([(final @ head[start:start + VOCAB_CHUNK].float().T)
                                        for start in range(0, head.shape[0], VOCAB_CHUNK)], dim=1)
                    logprobs = torch.log_softmax(logits, dim=-1)
                    values, ids = logprobs.topk(top, dim=-1)
                    targets = torch.tensor(sample["targets"])
                    sample["conditions"][key] = {
                        "top_ids": ids.tolist(), "top_logprobs": values.tolist(),
                        "target_logprob": logprobs.gather(1, targets[:, None])[:, 0].tolist()}
    return {"precision": "float32", "streaming": streaming, "rows": len(samples),
            "weights": ("dequantized deployment GGUF " + str(request["base_gguf_weights"])
                        if request.get("base_gguf_weights") else "training safetensors snapshot"),
            "gguf_quantization": weights.quantization if weights else None,
            "positions": sum(len(sample["positions"]) for sample in samples.values()), "samples": samples}
