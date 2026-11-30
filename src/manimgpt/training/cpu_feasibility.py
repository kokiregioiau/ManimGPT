import math
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from manimgpt.config import ManimGPTError
from manimgpt.training.settings import local_module, target_paths


def encode_fixture(tokenizer, fixture: dict, limit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    user = [{"role": "user", "content": fixture["prompt"]}]
    prefix = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": fixture["source"].strip()}],
                                         tokenize=True, add_generation_prompt=False)
    if not prefix or full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ManimGPTError(f"Chat template did not leave a maskable assistant target for {fixture['id']}")
    if len(full) > limit:
        raise ManimGPTError(f"{fixture['id']} needs {len(full)} tokens (limit {limit})")
    ids = torch.tensor([full], dtype=torch.long)
    positions = torch.arange(len(prefix) - 1, len(full) - 1)
    return ids, positions, ids.index_select(1, positions + 1)


def _logits(model, batch):
    ids, supervised_positions, _ = batch
    return model(input_ids=ids, logits_to_keep=supervised_positions, use_cache=False).logits.float()


def _loss(logits, batch):
    return F.cross_entropy(logits.flatten(0, 1), batch[2].flatten())


def _validate(model, batch) -> tuple[float, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        logits = _logits(model, batch)
        loss = float(_loss(logits, batch))
        if not math.isfinite(loss) or not torch.isfinite(logits).all():
            raise ManimGPTError("Nonfinite validation loss or logits")
        return loss, logits[0, -1].contiguous().clone()


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def build_synthetic_qwen2(source: Path, target: Path, stage) -> dict:
    """Tiny random Qwen2 model with the upstream tokenizer, for exercising PEFT integration.

    It keeps the upstream block count so the configured layer indices and module names resolve exactly.
    """
    with stage("build_random_qwen2_fixture"):
        from transformers import AutoConfig, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        upstream = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        config = Qwen2Config(vocab_size=152064, hidden_size=24, intermediate_size=48,
                             num_hidden_layers=upstream.num_hidden_layers, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True,
                             bos_token_id=upstream.bos_token_id, eos_token_id=upstream.eos_token_id)
        if len(tokenizer) > config.vocab_size:
            raise ManimGPTError("Tiny random Qwen2 fixture vocabulary does not cover the tokenizer")
        model = Qwen2ForCausalLM(config)
        model.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        path = target / "model.safetensors"
        return {"scope": f"randomly initialized {config.num_hidden_layers}-block width-24 Qwen2 integration fixture",
                "sha256": _sha256(path), "bytes": path.stat().st_size,
                "parameters": sum(parameter.numel() for parameter in model.parameters())}


def run_precision_probe(request: dict, settings, stage) -> dict:
    """Forward and backward through one real decoder block with LoRA in the requested precision.

    Only the target block's tensors and the embedding rows of the training fixture are read from the verified
    safetensors file. An FP32 copy of the same weights and adapter initialization provides the numerical reference.
    This establishes CPU operator support for the block. It does not admit the full model.
    """
    import copy

    with stage("import_pretrained_dependencies"):
        from peft import LoraConfig, inject_adapter_in_model
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    folder = Path(request["snapshot"])
    dtype = getattr(torch, request["precision"])
    layer_index = max(settings.target_layers)
    prefix = f"model.layers.{layer_index}."
    with stage("read_block_tensors"):
        config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        config._attn_implementation = "eager"
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        ids = encode_fixture(tokenizer, request["fixtures"]["train"], settings.max_sequence_length)[0][0]
        with safe_open(str(folder / "model.safetensors"), framework="pt") as weights:
            block = {key.removeprefix(prefix): weights.get_tensor(key) for key in weights.keys()
                     if key.startswith(prefix)}
            table = weights.get_slice("model.embed_tokens.weight")
            rows = torch.cat([table[token:token + 1] for token in ids.tolist()])
        stored = sorted({str(tensor.dtype) for tensor in block.values()})
        block_parameters = sum(tensor.numel() for tensor in block.values())
    with stage("build_block_and_adapter"):
        reference = Qwen2DecoderLayer(config, layer_idx=layer_index)
        reference.load_state_dict({key: value.float() for key, value in block.items()}, strict=True)
        torch.manual_seed(settings.seed)
        # Dropout is disabled here so the precision comparison is deterministic.
        lora = LoraConfig(r=settings.rank, lora_alpha=settings.alpha, lora_dropout=0.0, bias="none",
                          target_modules=[local_module(module) for module in settings.target_modules])
        reference = inject_adapter_in_model(lora, reference)
        reference.requires_grad_(False)
        for name, parameter in reference.named_parameters():
            parameter.requires_grad_(".lora_" in name)
        probe = copy.deepcopy(reference).to(dtype)
        trainable = {name: parameter for name, parameter in probe.named_parameters() if parameter.requires_grad}
        expected = sum(settings.rank * (module.in_features + module.out_features)
                       for name, module in reference.named_modules()
                       if name in {f"{local_module(m)}.base_layer" for m in settings.target_modules})
        if sum(parameter.numel() for parameter in trainable.values()) != expected or not trainable:
            raise ManimGPTError("Unexpected trainable parameters in the precision probe")
        rotary = Qwen2RotaryEmbedding(config)
        positions = torch.arange(len(ids)).unsqueeze(0)

    def forward(layer, hidden):
        mask = torch.full((len(ids), len(ids)), torch.finfo(hidden.dtype).min, dtype=hidden.dtype).triu(1)
        output = layer(hidden, attention_mask=mask[None, None], position_ids=positions,
                       position_embeddings=rotary(hidden, positions))
        output = output[0] if isinstance(output, tuple) else output
        return output, output.float().square().mean()

    with stage("reference_forward_backward_fp32"):
        reference_output, reference_loss = forward(reference, rows.float().unsqueeze(0))
        reference_loss.backward()
        reference_grads = {name: parameter.grad.detach().clone() for name, parameter in reference.named_parameters()
                           if parameter.requires_grad}
    with stage(f"probe_forward_backward_{request['precision']}"):
        output, loss = forward(probe, rows.to(dtype).unsqueeze(0))
        loss.backward()
        if not torch.isfinite(output).all() or not torch.isfinite(loss):
            raise ManimGPTError("Nonfinite probe output or loss")
        if any(parameter.grad is not None for parameter in probe.parameters() if not parameter.requires_grad):
            raise ManimGPTError("Frozen block weights received gradients")
        grads = {name: parameter.grad for name, parameter in trainable.items()}
        if any(grad is None or not torch.isfinite(grad).all() for grad in grads.values()):
            raise ManimGPTError("Missing or nonfinite adapter gradients")
        nonzero = sorted(name for name, grad in grads.items() if torch.count_nonzero(grad))
        if not nonzero:
            raise ManimGPTError("Expected a nonzero adapter gradient")
    with stage("probe_optimizer_step"):
        before = {name: parameter.detach().clone() for name, parameter in trainable.items()}
        optimizer = torch.optim.AdamW(trainable.values(), lr=settings.learning_rate,
                                      weight_decay=settings.weight_decay, foreach=False)
        optimizer.step()
        changed = sorted(name for name, parameter in trainable.items() if not torch.equal(parameter, before[name]))
        if not changed or any(not torch.isfinite(parameter).all() for parameter in trainable.values()):
            raise ManimGPTError("Expected a finite adapter update in the precision probe")
        optimizer.zero_grad(set_to_none=True)
        _, second_loss = forward(probe, rows.to(dtype).unsqueeze(0))
        second_loss.backward()
        second_nonzero = sorted(name for name, parameter in trainable.items()
                                if parameter.grad is not None and torch.count_nonzero(parameter.grad))

    def relative(actual, expected_value):
        return float((actual.float() - expected_value).norm() / expected_value.norm().clamp_min(1e-30))

    def cosine(actual, expected_value):
        return float(F.cosine_similarity(actual.float().flatten(), expected_value.flatten(), dim=0))

    return {"scope": f"one real decoder block (layer {layer_index}) with LoRA; full-model admission not implied",
            "precision": request["precision"], "stored_dtypes": stored, "block_parameters": block_parameters,
            "tokens": int(len(ids)), "input": "stored embedding rows of the training fixture",
            "attention": "eager with explicit causal mask", "packages": {name: version(name) for name in
                                                                         ("torch", "transformers", "peft",
                                                                          "safetensors")},
            "trainable_parameters": expected, "trainable_tensors": sorted(trainable),
            "loss": float(loss.detach()), "reference_fp32_loss": float(reference_loss.detach()),
            "output_relative_error_vs_fp32": relative(output.detach(), reference_output.detach()),
            "gradient_relative_error_vs_fp32": {name: relative(grads[name], reference_grads[name]) for name in nonzero},
            "gradient_cosine_vs_fp32": {name: cosine(grads[name], reference_grads[name]) for name in nonzero},
            "nonzero_gradients_first_step": nonzero,
            "zero_gradients_first_step": sorted(set(grads) - set(nonzero)),
            "tensors_changed_by_step": changed, "nonzero_gradients_second_step": second_nonzero,
            "second_loss": float(second_loss.detach())}


def run_gate_worker(request: dict, settings, stage) -> dict:
    with stage("import_pretrained_dependencies"):
        from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file, save_file
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    folder = request["snapshot"]
    checkpoint = Path(request["checkpoint"])
    prefix = request.get("offload_prefix", [])
    with stage("tokenize_fixtures"):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        batches = {key: encode_fixture(tokenizer, request["fixtures"][key], settings.max_sequence_length)
                   for key in ("train", "validation")}
    with stage("load_frozen_backbone", request.get("worker_admission_bytes")):
        # CPU is the execution device. Accelerate hooks fetch only the frozen prefix weights from disk.
        placement = {}
        if prefix:
            config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            placement["device_map"] = {
                **dict.fromkeys(("model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head"), "cpu"),
                **{f"model.layers.{layer}": "disk" if layer in prefix else "cpu"
                   for layer in range(config.num_hidden_layers)},
            }
        model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True, low_cpu_mem_usage=True,
                                                    dtype=getattr(torch, request["precision"]), attn_implementation="eager", **placement)
        model.requires_grad_(False)
        model.config.use_cache = False
        if any(param.device.type != "meta" for layer in prefix for param in model.model.layers[layer].parameters()):
            raise ManimGPTError("Accelerate did not release the expected frozen prefix tensors")

    inspected = {}
    for layer in settings.target_layers:
        for name, module in model.model.layers[layer].named_modules():
            if isinstance(module, torch.nn.Linear):
                inspected[f"model.layers.{layer}.{name}"] = [module.out_features, module.in_features]
    result = {"precision": request["precision"], "provenance": request["provenance"], "offloaded_layers": prefix,
              "packages": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")},
              "target_block_linear_modules": inspected, "use_cache": model.config.use_cache,
              "fixtures": {key: {"id": request["fixtures"][key]["id"], "tokens": int(batch[0].numel()),
                                 "assistant_tokens": int(batch[2].numel())} for key, batch in batches.items()}}
    weights = checkpoint / "adapter_model.safetensors"
    expected_path = checkpoint / "validation-output.safetensors"
    if request["operation"] == "reload":
        with stage("reload_adapter"):
            saved = load_file(weights)
            if prefix:
                # Reuse the clean base's frozen-prefix hooks and restore only the CPU-resident LoRA tensors.
                model = get_peft_model(model, LoraConfig.from_pretrained(checkpoint, local_files_only=True))
                set_peft_model_state_dict(model, saved)
                model.requires_grad_(False)
            else:
                model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False)
            actual = get_peft_model_state_dict(model)
            if saved.keys() != actual.keys() or any(not torch.equal(saved[name], actual[name]) for name in saved):
                raise ManimGPTError("Loaded adapter tensors differ from the checkpoint")
        with stage("compare_reloaded_output"):
            loss, logits = _validate(model, batches["validation"])
            expected = load_file(expected_path)["logits"]
            atol = 1e-5 if request["precision"] == "float32" else 1e-3
            torch.testing.assert_close(logits, expected, atol=atol, rtol=0)
        return result | {"checkpoint": str(weights), "checkpoint_sha256": _sha256(weights),
                         "tensor_equality": True, "validation_loss": loss,
                         "logit_max_abs_error": float((logits - expected).abs().max()), "logit_atol": atol}

    with stage("attach_adapters"):
        module_paths = target_paths(settings)
        dimensions = {}
        for path in module_paths:
            layer = model.get_submodule(path)
            if not isinstance(layer, torch.nn.Linear):
                raise ManimGPTError(f"Unsupported LoRA target {path}")
            dimensions[path] = [layer.out_features, layer.in_features]
        config = LoraConfig(task_type="CAUSAL_LM", r=settings.rank, lora_alpha=settings.alpha,
                            lora_dropout=settings.dropout, bias="none", target_modules=module_paths,
                            revision=request["provenance"]["revision"])
        model = get_peft_model(model, config)
        model.peft_config["default"].base_model_name_or_path = request["provenance"]["backbone"]
        trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        expected_count = sum(settings.rank * (out_dim + in_dim) for out_dim, in_dim in dimensions.values())
        if (sum(param.numel() for param in trainable.values()) != expected_count
                or any(".lora_" not in name for name in trainable)):
            raise ManimGPTError("Unexpected trainable parameters in the feasibility gate")
        before = {name: param.detach().clone() for name, param in trainable.items()}
        optimizer = torch.optim.AdamW(trainable.values(), lr=settings.learning_rate,
                                      weight_decay=settings.weight_decay, foreach=False)
    with stage("validate_before_step"):
        validation_before, initial_logits = _validate(model, batches["validation"])
    model.train()
    with stage("forward"):
        loss = _loss(_logits(model, batches["train"]), batches["train"])
        if not torch.isfinite(loss):
            raise ManimGPTError("Nonfinite forward loss")
    with stage("backward"):
        loss.backward()
        if any(param.grad is not None for param in model.parameters() if not param.requires_grad):
            raise ManimGPTError("Frozen backbone received gradients")
        gradients = [param.grad for param in trainable.values()]
        if any(grad is None or not torch.isfinite(grad).all() for grad in gradients) or not any(
                torch.count_nonzero(grad) for grad in gradients):
            raise ManimGPTError("Expected finite, nonzero adapter gradients")
        gradient_norms = {name: float(param.grad.norm()) for name, param in trainable.items()}
    with stage("optimizer_step"):
        optimizer.step()
        changed = [name for name, param in trainable.items() if not torch.equal(param.detach(), before[name])]
        if not changed or any(not torch.isfinite(param).all() for param in trainable.values()):
            raise ManimGPTError("Expected an actual finite adapter weight update")
        # LoRA B starts at zero, so A has a zero first-step gradient and moves only through decoupled weight decay.
        gradient_updated = [name for name in changed if gradient_norms[name] > 0]
        if not gradient_updated:
            raise ManimGPTError("No adapter tensor changed through a nonzero gradient")
        update_max_abs = {name: float((param.detach() - before[name]).abs().max()) for name, param in trainable.items()}
    with stage("validate_after_step"):
        validation_after, logits = _validate(model, batches["validation"])
    with stage("save_adapter"):
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        save_file({"logits": logits}, expected_path)
    return result | {"checkpoint": str(weights), "adapter_bytes": weights.stat().st_size,
                     "checkpoint_sha256": _sha256(weights), "config_sha256": _sha256(checkpoint / "adapter_config.json"),
                     "target_shapes": dimensions, "trainable_parameters": expected_count, "optimizer_steps": 1,
                     "optimizer": {"name": "AdamW", "lr": settings.learning_rate, "weight_decay": settings.weight_decay},
                     "tensors_changed": changed, "tensors_changed_by_gradient": gradient_updated,
                     "tensors_changed_by_weight_decay_only": sorted(set(changed) - set(gradient_updated)),
                     "gradient_norms": gradient_norms, "update_max_abs": update_max_abs,
                     "train_loss": float(loss.detach()),
                     "validation_loss_before": validation_before, "validation_loss_after": validation_after,
                     "validation_logit_update_max_abs": float((logits - initial_logits).abs().max())}
