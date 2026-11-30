"""Exact layer-streamed LoRA fit for a frozen Qwen2 prefix.

Only the target blocks carry LoRA tensors, so gradients never reach the blocks before the first target. This worker:

1. Reads each frozen prefix block from the verified safetensors file with plain offset reads (no memory mapping), runs
   the fixtures through it without autograd, and releases it before the next block.
2. Keeps resident only the target blocks (with PEFT LoRA), the final RMSNorm, and the tied embedding/LM head in its
   stored dtype.
3. Computes the masked next-token loss in vocabulary chunks with a custom autograd function, so full-vocabulary logits
   are never materialized. Chunks are cast from the stored BF16 weights to the compute dtype, which is exact for FP32.

The math is the full model's math: same weights, same eager causal attention, same rotary embeddings, same norm and tied
head. Floating-point summation order differs, so equivalence is verified at a declared tolerance against the full PEFT
model on the random pipeline model.
"""

import json
import math
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import torch

from manimgpt.config import ManimGPTError
from manimgpt.training.cpu_feasibility import encode_fixture
from manimgpt.training.settings import local_module, module_path

# Rows of the tied head cast per step of the chunked loss. Runs before 17 November 2026 used 16,384; 4,096 cuts the
# transient cast weights and logit buffers by about 80 MiB at a 288-token cap.
VOCAB_CHUNK = 4096
STORED_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
DROPOUT_SEED_OFFSET = 1
TOLERANCE = {"float32": {"loss": 1e-5, "logits": 1e-4, "gradient": 1e-5, "adapter": 1e-6},
             "bfloat16": {"loss": 5e-2, "logits": 0.5, "gradient": 5e-2, "adapter": 2e-4}}


class SafetensorsReader:
    """Read individual tensors or rows through ordinary file reads at offsets from the safetensors header."""

    def __init__(self, path: Path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with self.path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 2**24:
                raise ManimGPTError("Unexpected safetensors header length")
            header = json.loads(stream.read(length))
        self.base = 8 + length
        self.tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        for key, entry in self.tensors.items():
            start, end = entry["data_offsets"]
            if entry["dtype"] not in STORED_DTYPES or not 0 <= start <= end <= size - self.base:
                raise ManimGPTError(f"Unsupported or out-of-range safetensors entry {key}")
            if end - start != math.prod(entry["shape"]) * STORED_DTYPES[entry["dtype"]].itemsize:
                raise ManimGPTError(f"Safetensors entry {key} has an inconsistent byte length")

    def dtype(self, key: str) -> torch.dtype:
        return STORED_DTYPES[self.tensors[key]["dtype"]]

    def _read(self, offset: int, count: int) -> bytearray:
        buffer = bytearray(count)
        with self.path.open("rb", buffering=0) as stream:
            stream.seek(self.base + offset)
            if stream.readinto(buffer) != count:
                raise ManimGPTError(f"Short read from {self.path}")
        return buffer

    def tensor(self, key: str) -> torch.Tensor:
        entry = self.tensors[key]
        start, end = entry["data_offsets"]
        if start == end:
            return torch.empty(entry["shape"], dtype=self.dtype(key))
        return torch.frombuffer(self._read(start, end - start), dtype=self.dtype(key)).reshape(entry["shape"])

    def rows(self, key: str, indices: list[int]) -> torch.Tensor:
        entry = self.tensors[key]
        width = math.prod(entry["shape"][1:])
        row_bytes = width * self.dtype(key).itemsize
        rows = [torch.frombuffer(self._read(entry["data_offsets"][0] + index * row_bytes, row_bytes),
                                 dtype=self.dtype(key)) for index in indices]
        return torch.stack(rows).reshape(len(indices), *entry["shape"][1:])

    def block(self, layer: int) -> dict[str, torch.Tensor]:
        prefix = f"model.layers.{layer}."
        return {key.removeprefix(prefix): self.tensor(key) for key in self.tensors if key.startswith(prefix)}


class ChunkedTiedCrossEntropy(torch.autograd.Function):
    """Mean cross-entropy of ``hidden @ weight.T`` computed one vocabulary chunk at a time.

    Forward keeps a streaming log-sum-exp per row; backward recomputes each chunk's logits and accumulates the input
    gradient. The weight is frozen and receives no gradient. Logits are promoted to FP32 for the loss, as the full model
    does with ``logits.float()``.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, compute_dtype, chunk):
        rows = hidden.shape[0]
        running_max = torch.full((rows,), -math.inf)
        running_sum = torch.zeros(rows)
        target_logits = torch.zeros(rows)
        for start in range(0, weight.shape[0], chunk):
            logits = (hidden @ weight[start:start + chunk].to(compute_dtype).T).float()
            new_max = torch.maximum(running_max, logits.max(dim=1).values)
            running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(logits - new_max[:, None]).sum(1)
            running_max = new_max
            inside = (targets >= start) & (targets < start + logits.shape[1])
            target_logits[inside] = logits[inside, targets[inside] - start]
        logsumexp = running_max + torch.log(running_sum)
        ctx.save_for_backward(hidden, weight, targets, logsumexp)
        ctx.compute_dtype, ctx.chunk = compute_dtype, chunk
        return (logsumexp - target_logits).mean()

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, targets, logsumexp = ctx.saved_tensors
        scale = grad_output.float() / hidden.shape[0]
        grad = torch.zeros(hidden.shape, dtype=torch.float32)
        rows = torch.arange(hidden.shape[0])
        for start in range(0, weight.shape[0], ctx.chunk):
            chunk_weight = weight[start:start + ctx.chunk].to(ctx.compute_dtype)
            probabilities = torch.exp((hidden @ chunk_weight.T).float() - logsumexp[:, None])
            inside = (targets >= start) & (targets < start + probabilities.shape[1])
            probabilities[rows[inside], targets[inside] - start] -= 1.0
            grad += (probabilities * scale) @ chunk_weight.float()
        return grad.to(hidden.dtype), None, None, None, None


def chunked_logit_stats(hidden, weight, targets, compute_dtype, chunk=VOCAB_CHUNK) -> tuple[float, int, torch.Tensor]:
    """No-grad mean loss, greedy-correct count, and the last row's full FP32 logits in one pass over the vocabulary."""
    with torch.no_grad():
        rows = hidden.shape[0]
        running_max = torch.full((rows,), -math.inf)
        running_sum = torch.zeros(rows)
        target_logits = torch.zeros(rows)
        best_value = torch.full((rows,), -math.inf)
        best_index = torch.zeros(rows, dtype=torch.long)
        last = []
        for start in range(0, weight.shape[0], chunk):
            logits = (hidden @ weight[start:start + chunk].to(compute_dtype).T).float()
            value, index = logits.max(dim=1)
            new_max = torch.maximum(running_max, value)
            running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(logits - new_max[:, None]).sum(1)
            running_max = new_max
            inside = (targets >= start) & (targets < start + logits.shape[1])
            target_logits[inside] = logits[inside, targets[inside] - start]
            better = value > best_value
            best_value[better], best_index[better] = value[better], index[better] + start
            last.append(logits[-1])
        loss = float((running_max + torch.log(running_sum) - target_logits).mean())
        return loss, int((best_index == targets).sum()), torch.cat(last)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class StreamedQwen2:
    def __init__(self, folder: Path, precision: str, settings, reader=None):
        from transformers import AutoConfig
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

        self.folder = Path(folder)
        self.dtype = getattr(torch, precision)
        self.settings = settings
        self.config = AutoConfig.from_pretrained(self.folder, local_files_only=True, trust_remote_code=False)
        self.config._attn_implementation = "eager"
        if any(kind != "full_attention" for kind in self.config.layer_types):
            raise ManimGPTError("Layer streaming supports full-attention Qwen2 blocks only")
        # Any reader with the SafetensorsReader interface (tensors, tensor, rows, block) can supply the weights.
        self.reader = reader or SafetensorsReader(self.folder / "model.safetensors")
        self.head_key = "lm_head.weight" if "lm_head.weight" in self.reader.tensors else "model.embed_tokens.weight"
        self.first_target = min(settings.target_layers)
        self.resident_layers = list(range(self.first_target, self.config.num_hidden_layers))
        if self.first_target <= 0 or max(settings.target_layers) >= self.config.num_hidden_layers:
            raise ManimGPTError("Layer streaming needs at least one frozen block before the first LoRA target")
        self.rotary = Qwen2RotaryEmbedding(self.config)

    def _layer(self, index: int, weights: dict):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

        # Build on the meta device and allocate directly in the compute dtype; every tensor then comes from the file.
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(self.config, layer_idx=index)
        layer = layer.to(self.dtype).to_empty(device="cpu")
        layer.load_state_dict(weights, strict=True)
        return layer.eval().requires_grad_(False)

    def _inputs(self, length: int, reference: torch.Tensor):
        positions = torch.arange(length).unsqueeze(0)
        mask = torch.full((length, length), torch.finfo(self.dtype).min, dtype=self.dtype).triu(1)[None, None]
        return positions, mask, self.rotary(reference, positions)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.reader.rows("model.embed_tokens.weight", ids[0].tolist()).to(self.dtype).unsqueeze(0)

    def stream_prefix(self, sequences: dict[str, torch.Tensor], stage) -> tuple[dict[str, torch.Tensor], dict]:
        """Return the hidden states entering the first target block for each named sequence."""
        hidden = {name: self.embed(ids) for name, ids in sequences.items()}
        inputs = {name: self._inputs(value.shape[1], value) for name, value in hidden.items()}
        worker = None
        streamed = 0
        with stage("stream_frozen_prefix"):
            for index in range(self.first_target):
                weights = self.reader.block(index)
                if worker is None:
                    worker = self._layer(index, weights)
                else:
                    worker.load_state_dict(weights, strict=True)
                del weights
                with torch.no_grad():
                    for name in hidden:
                        positions, mask, rotary = inputs[name]
                        hidden[name] = worker(hidden[name], attention_mask=mask, position_ids=positions,
                                              position_embeddings=rotary)
                if not all(torch.isfinite(value).all() for value in hidden.values()):
                    raise ManimGPTError(f"Nonfinite hidden state after streamed block {index}")
                streamed += 1
            del worker
        return hidden, {"streamed_blocks": streamed, "block_parameters_each":
                        sum(math.prod(entry["shape"]) for key, entry in self.reader.tensors.items()
                            if key.startswith("model.layers.0."))}

    def build_tail(self):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

        layers = {index: self._layer(index, self.reader.block(index)) for index in self.resident_layers}
        with torch.device("meta"):
            norm = Qwen2RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        norm = norm.to(self.dtype).to_empty(device="cpu")
        norm.load_state_dict({"weight": self.reader.tensor("model.norm.weight")}, strict=True)
        norm.eval().requires_grad_(False)
        head = self.reader.tensor(self.head_key)  # Stored dtype; chunks are cast during the loss.
        return layers, norm, head

    def tail_hidden(self, layers, norm, hidden):
        positions, mask, rotary = self._inputs(hidden.shape[1], hidden)
        for index in self.resident_layers:
            hidden = layers[index](hidden, attention_mask=mask, position_ids=positions, position_embeddings=rotary)
        return norm(hidden)


def _lora_config(settings, module_paths, provenance=None, inference=False):
    from peft import LoraConfig

    config = LoraConfig(task_type="CAUSAL_LM", r=settings.rank, lora_alpha=settings.alpha,
                        lora_dropout=settings.dropout, bias="none", target_modules=module_paths,
                        inference_mode=inference)
    if provenance:
        config.base_model_name_or_path = provenance["backbone"]
        config.revision = provenance["revision"]
    return config


def resident_targets(layers, settings) -> dict:
    """Resident target projections keyed by their full model path."""
    return {module_path(index, module): layers[index].get_submodule(local_module(module))
            for index in settings.target_layers for module in settings.target_modules}


def target_dimensions(layers, settings) -> dict[str, list[int]]:
    return {path: [module.out_features, module.in_features]
            for path, module in resident_targets(layers, settings).items()}


def _attach_lora(layers, settings):
    from peft import LoraConfig, inject_adapter_in_model

    local = LoraConfig(r=settings.rank, lora_alpha=settings.alpha, lora_dropout=settings.dropout, bias="none",
                       target_modules=[local_module(module) for module in settings.target_modules])
    torch.manual_seed(settings.seed)
    trainable = {}
    for index in sorted(layers):
        if index not in settings.target_layers:
            continue
        layers[index] = inject_adapter_in_model(local, layers[index])
        layers[index].requires_grad_(False)
        for name, parameter in layers[index].named_parameters():
            if ".lora_" in name:
                parameter.requires_grad_(True)
                trainable[f"base_model.model.model.layers.{index}.{name.replace('.default', '')}"] = parameter
    return trainable


def _supervised(hidden, batch):
    _, positions, targets = batch
    return hidden[0, positions], targets[0]


def run_streamed_worker(request: dict, settings, stage) -> dict:
    with stage("import_pretrained_dependencies"):
        from safetensors.torch import load_file, save_file
        from transformers import AutoTokenizer

    folder = Path(request["snapshot"])
    precision = request["precision"]
    checkpoint = Path(request["checkpoint"])
    with stage("tokenize_fixtures"):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        keys = ("validation",) if request["operation"] == "streamed_reload" else ("train", "validation")
        batches = {key: encode_fixture(tokenizer, request["fixtures"][key], settings.max_sequence_length)
                   for key in keys}
    with stage("open_verified_snapshot", request.get("worker_admission_bytes")):
        model = StreamedQwen2(folder, precision, settings)
    hidden_in, streaming = model.stream_prefix({key: batch[0] for key, batch in batches.items()}, stage)
    with stage("load_resident_tail"):
        layers, norm, head = model.build_tail()
        dimensions = target_dimensions(layers, settings)
        trainable = _attach_lora(layers, settings)
        expected = sum(settings.rank * (rows + columns) for rows, columns in dimensions.values())
        if sum(parameter.numel() for parameter in trainable.values()) != expected:
            raise ManimGPTError("Unexpected trainable parameters in the streamed fit")
    resident = sum(parameter.numel() for layer in layers.values() for parameter in layer.parameters())
    result = {"mode": "layer-streamed exact fit", "precision": precision, "provenance": request["provenance"],
              "packages": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")},
              "weight_reader": "plain offset reads from the verified safetensors file (no memory mapping)",
              "streaming": streaming, "resident_blocks": model.resident_layers,
              "resident_block_parameters": resident, "resident_head_parameters": head.numel(),
              "resident_head_dtype": str(head.dtype), "vocab_chunk": VOCAB_CHUNK, "attention": "eager causal",
              "target_shapes": dimensions, "trainable_parameters": expected,
              "fixtures": {key: {"id": request["fixtures"][key]["id"], "tokens": int(batch[0].numel()),
                                 "assistant_tokens": int(batch[2].numel())} for key, batch in batches.items()}}

    def evaluate(batch_key):
        for layer in layers.values():
            layer.eval()
        with torch.no_grad():
            final = model.tail_hidden(layers, norm, hidden_in[batch_key])
            rows, targets = _supervised(final, batches[batch_key])
            loss, correct, last = chunked_logit_stats(rows, head, targets, model.dtype)
        if not math.isfinite(loss) or not torch.isfinite(last).all():
            raise ManimGPTError("Nonfinite streamed validation loss or logits")
        return loss, correct / targets.numel(), last

    weights_path = checkpoint / "adapter_model.safetensors"
    expected_path = checkpoint / "validation-output.safetensors"
    if request["operation"] == "streamed_reload":
        with stage("reload_adapter"):
            saved = load_file(weights_path)
            if saved.keys() != trainable.keys():
                raise ManimGPTError("Saved adapter names differ from the streamed targets")
            with torch.no_grad():
                for name, parameter in trainable.items():
                    parameter.copy_(saved[name])
            if any(not torch.equal(parameter.detach(), saved[name]) for name, parameter in trainable.items()):
                raise ManimGPTError("Loaded adapter tensors differ from the checkpoint")
            from peft import LoraConfig

            stored = LoraConfig.from_pretrained(checkpoint)
            if (stored.r, stored.lora_alpha, set(stored.target_modules)) != (settings.rank, settings.alpha,
                                                                             set(dimensions)):
                raise ManimGPTError("Saved PEFT adapter configuration differs from the run settings")
        with stage("compare_reloaded_output"):
            loss, accuracy, logits = evaluate("validation")
            reference = load_file(expected_path)["logits"]
            atol = 1e-5 if precision == "float32" else 1e-3
            torch.testing.assert_close(logits, reference, atol=atol, rtol=0)
        return result | {"checkpoint": str(weights_path), "checkpoint_sha256": _sha256(weights_path),
                         "tensor_equality": True, "validation_loss": loss, "validation_greedy_accuracy": accuracy,
                         "logit_max_abs_error": float((logits - reference).abs().max()), "logit_atol": atol}

    initial = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings.learning_rate, weight_decay=settings.weight_decay,
                                  foreach=False)
    with stage("validate_before_step"):
        validation_before, accuracy_before, initial_logits = evaluate("validation")
    for layer in layers.values():
        layer.train()
    with stage("forward"):
        torch.manual_seed(settings.seed + DROPOUT_SEED_OFFSET)  # Same LoRA dropout draws as the full-model reference.
        final = model.tail_hidden(layers, norm, hidden_in["train"])
        rows, targets = _supervised(final, batches["train"])
        loss = ChunkedTiedCrossEntropy.apply(rows, head, targets, model.dtype, VOCAB_CHUNK)
        if not torch.isfinite(loss):
            raise ManimGPTError("Nonfinite streamed forward loss")
    with stage("backward"):
        loss.backward()
        frozen = [parameter for layer in layers.values() for parameter in layer.parameters()
                  if not parameter.requires_grad] + list(norm.parameters())
        if any(parameter.grad is not None for parameter in frozen) or head.grad is not None:
            raise ManimGPTError("Frozen streamed weights received gradients")
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in trainable.values()):
            raise ManimGPTError("Missing or nonfinite adapter gradients")
        gradient_norms = {name: float(parameter.grad.norm()) for name, parameter in trainable.items()}
        if not any(gradient_norms.values()):
            raise ManimGPTError("Expected a nonzero adapter gradient")
        gradients = {name: parameter.grad.detach().clone() for name, parameter in trainable.items()}
    with stage("optimizer_step"):
        optimizer.step()
        changed = [name for name, parameter in trainable.items() if not torch.equal(parameter.detach(), initial[name])]
        gradient_updated = [name for name in changed if gradient_norms[name] > 0]
        if not gradient_updated or any(not torch.isfinite(parameter).all() for parameter in trainable.values()):
            raise ManimGPTError("No finite adapter update through a nonzero gradient")
        update_max_abs = {name: float((parameter.detach() - initial[name]).abs().max())
                          for name, parameter in trainable.items()}
    with stage("validate_after_step"):
        validation_after, accuracy_after, logits = evaluate("validation")
    with stage("save_adapter"):
        checkpoint.mkdir(parents=True, exist_ok=True)
        save_file({name: parameter.detach().contiguous() for name, parameter in trainable.items()}, weights_path,
                  metadata={"format": "pt"})
        _lora_config(settings, list(dimensions), request["provenance"], inference=True).save_pretrained(checkpoint)
        save_file({"logits": logits.contiguous()}, expected_path)
        save_file({name: value.contiguous() for name, value in initial.items()}, checkpoint / "initial-adapter.safetensors")
    result |= {"checkpoint": str(weights_path), "adapter_bytes": weights_path.stat().st_size,
               "checkpoint_sha256": _sha256(weights_path), "config_sha256": _sha256(checkpoint / "adapter_config.json"),
               "optimizer_steps": 1, "dropout_seed": settings.seed + DROPOUT_SEED_OFFSET,
               "optimizer": {"name": "AdamW", "lr": settings.learning_rate, "weight_decay": settings.weight_decay},
               "tensors_changed": changed, "tensors_changed_by_gradient": gradient_updated,
               "tensors_changed_by_weight_decay_only": sorted(set(changed) - set(gradient_updated)),
               "gradient_norms": gradient_norms, "update_max_abs": update_max_abs, "train_loss": float(loss.detach()),
               "validation_loss_before": validation_before, "validation_loss_after": validation_after,
               "validation_greedy_accuracy_before": accuracy_before,
               "validation_greedy_accuracy_after": accuracy_after,
               "validation_logit_update_max_abs": float((logits - initial_logits).abs().max())}
    if request.get("compare_full_model"):
        with stage("compare_with_full_peft_model"):
            result["full_model_equivalence"] = full_model_equivalence(
                request, settings, batches, initial, gradients, trainable, result, logits, checkpoint)
    return result


def full_model_equivalence(request, settings, batches, initial, gradients, trainable, streamed, logits, checkpoint):
    """Repeat the step on the fully loaded PEFT model and compare every gate quantity (pipeline model only)."""
    from peft import PeftModel, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    from manimgpt.training.cpu_feasibility import _logits, _loss, _validate

    precision = request["precision"]
    limits = TOLERANCE[precision]

    def load():
        model = AutoModelForCausalLM.from_pretrained(request["snapshot"], local_files_only=True, trust_remote_code=False,
                                                     use_safetensors=True, dtype=getattr(torch, precision),
                                                     attn_implementation="eager")
        model.requires_grad_(False)
        model.config.use_cache = False
        return model

    model = get_peft_model(load(), _lora_config(settings, list(streamed["target_shapes"])))
    set_peft_model_state_dict(model, initial)
    peft_trainable = {name.replace(".default", ""): parameter for name, parameter in model.named_parameters()
                      if parameter.requires_grad}
    if peft_trainable.keys() != trainable.keys():
        raise ManimGPTError("Streamed and full-model adapter names differ")
    optimizer = torch.optim.AdamW(peft_trainable.values(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay, foreach=False)
    before, _ = _validate(model, batches["validation"])
    model.train()
    torch.manual_seed(settings.seed + DROPOUT_SEED_OFFSET)
    loss = _loss(_logits(model, batches["train"]), batches["train"])
    loss.backward()
    gradient_error = {name: float((peft_trainable[name].grad - gradients[name]).abs().max()
                                  / gradients[name].abs().max().clamp_min(1e-30)) for name in gradients
                      if gradients[name].abs().max() > 0}
    optimizer.step()
    adapter_error = {name: float((peft_trainable[name].detach() - trainable[name].detach()).abs().max())
                     for name in trainable}
    after, full_logits = _validate(model, batches["validation"])
    fresh = PeftModel.from_pretrained(load(), checkpoint, is_trainable=False)
    _, reloaded_logits = _validate(fresh, batches["validation"])
    comparison = {
        "precision": precision, "tolerance": limits,
        "train_loss_abs_error": abs(float(loss) - streamed["train_loss"]),
        "validation_loss_before_abs_error": abs(before - streamed["validation_loss_before"]),
        "validation_loss_after_abs_error": abs(after - streamed["validation_loss_after"]),
        "gradient_max_relative_error": gradient_error, "updated_adapter_max_abs_error": adapter_error,
        "validation_logit_max_abs_error": float((full_logits - logits).abs().max()),
        "peft_from_pretrained_logit_max_abs_error": float((reloaded_logits - logits).abs().max())}
    failures = [key for key, limit in (("train_loss_abs_error", limits["loss"]),
                                       ("validation_loss_before_abs_error", limits["loss"]),
                                       ("validation_loss_after_abs_error", limits["loss"]),
                                       ("validation_logit_max_abs_error", limits["logits"]),
                                       ("peft_from_pretrained_logit_max_abs_error", limits["logits"]))
                if comparison[key] > limit]
    failures += [f"gradient {name}" for name, value in gradient_error.items() if value > limits["gradient"]]
    failures += [f"adapter {name}" for name, value in adapter_error.items() if value > limits["adapter"]]
    comparison["passed"] = not failures
    if failures:
        raise ManimGPTError(f"Streamed fit disagrees with the full PEFT model: {failures} {comparison}")
    return comparison
