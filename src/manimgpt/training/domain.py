"""Phase 5 domain adapter trained through the exact layer-streamed path with a cached frozen prefix.

LoRA lives only in the target block, so the hidden states entering it never change during training. Every row is
streamed through the frozen prefix once; training steps and evaluations then run only the resident target block, the
final norm, and the chunked tied head. Messages use the baseline instruction format (one user message, the template's
default system prompt) for training and every evaluation.

Held-out measurements are teacher-forced: mean masked next-token loss and greedy next-token accuracy on assistant
tokens of construction-disjoint validation and test rows. They are not generation, rendering, or Manim-quality results.
"""

import json
import math
from importlib.metadata import version
from pathlib import Path

import torch

from manimgpt.config import ManimGPTError, write_json
from manimgpt.training.cpu_feasibility import encode_fixture
from manimgpt.training.settings import ALL_EXPERT_ROW_SETS, CONTROL_EXPERT
from manimgpt.training.streamed import (DROPOUT_SEED_OFFSET, VOCAB_CHUNK, ChunkedTiedCrossEntropy, StreamedQwen2,
                                        _attach_lora, _lora_config, _sha256, _supervised, chunked_logit_stats,
                                        resident_targets, target_dimensions)

REPLAY_TOLERANCE = {"step_loss": 1e-4, "adapter": 1e-5, "held_out_loss": 1e-4}


def _groups(rows: dict, expert: str) -> dict[str, list[str]]:
    groups = {"domain_train": [row["id"] for row in rows["train"]]}
    for split in ("validation", "test"):
        if expert in ALL_EXPERT_ROW_SETS:
            groups[f"all_{split}"] = [row["id"] for row in rows[split]]
        else:
            groups[f"domain_{split}"] = [row["id"] for row in rows[split] if row["expert"] == expert]
            groups[f"other_{split}"] = [row["id"] for row in rows[split] if row["expert"] != expert]
    return groups


def _held_out_ids(groups: dict, expert: str) -> tuple[list[str], list[str]]:
    """Rows used for monitoring, reload checks, and reference logits: the expert's own, or all for the control."""
    prefix = "all" if expert in ALL_EXPERT_ROW_SETS else "domain"
    return groups[f"{prefix}_validation"], groups[f"{prefix}_test"]


def summarize(per_row: dict, ids: list[str]) -> dict:
    tokens = sum(per_row[row]["tokens"] for row in ids)
    return {"rows": len(ids), "tokens": tokens,
            "loss": sum(per_row[row]["loss"] * per_row[row]["tokens"] for row in ids) / tokens,
            "greedy_accuracy": sum(per_row[row]["correct"] for row in ids) / tokens}


def run_domain_worker(request: dict, settings, stage) -> dict:
    with stage("import_pretrained_dependencies"):
        from safetensors.torch import load_file, save_file
        from transformers import AutoTokenizer

    folder = Path(request["snapshot"])
    precision = request["precision"]
    checkpoint = Path(request["checkpoint"])
    expert = settings.domain_expert
    rows = request["rows"]
    groups = _groups(rows, expert)
    validation_ids, test_ids = _held_out_ids(groups, expert)
    reload = request["operation"] == "domain_reload"
    wanted = set(validation_ids + test_ids) if reload else None
    catalog = {row["id"]: row for split in ("train", "validation", "test") for row in rows[split]}
    with stage("tokenize_rows"):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        encoded = {row_id: encode_fixture(tokenizer, {"id": row_id, "prompt": row["prompt"], "source": row["source"]},
                                          settings.domain_max_sequence_length)
                   for row_id, row in catalog.items() if wanted is None or row_id in wanted}
    with stage("open_verified_snapshot", request.get("worker_admission_bytes")):
        model = StreamedQwen2(folder, precision, settings)
    cached, streaming = model.stream_prefix({row_id: batch[0] for row_id, batch in encoded.items()}, stage)
    with stage("load_resident_tail"):
        layers, norm, head = model.build_tail()
        dimensions = target_dimensions(layers, settings)
        trainable = _attach_lora(layers, settings)

    def evaluate(ids, keep_logits=()):
        for layer in layers.values():
            layer.eval()
        results, logits = {}, {}
        with torch.no_grad():
            for row_id in ids:
                final = model.tail_hidden(layers, norm, cached[row_id])
                hidden_rows, targets = _supervised(final, encoded[row_id])
                loss, correct, last = chunked_logit_stats(hidden_rows, head, targets, model.dtype)
                if not math.isfinite(loss):
                    raise ManimGPTError(f"Nonfinite held-out loss for {row_id}")
                results[row_id] = {"loss": loss, "correct": correct, "tokens": int(targets.numel())}
                if row_id in keep_logits:
                    logits[row_id] = last
        return results, logits

    references = [validation_ids[0], test_ids[0]]
    result = {"mode": "layer-streamed domain adapter with cached frozen prefix", "expert": expert,
              "precision": precision, "provenance": request["provenance"], "data": request["data_provenance"],
              "packages": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")},
              "message_format": "single user message (baseline); template default system prompt",
              "streaming": streaming, "cached_sequences": len(cached),
              "cached_tokens": sum(int(value.shape[1]) for value in cached.values()),
              "target_shapes": dimensions, "trainable_parameters": sum(p.numel() for p in trainable.values()),
              "vocab_chunk": VOCAB_CHUNK, "sequence_cap": settings.domain_max_sequence_length,
              "groups": {name: len(ids) for name, ids in groups.items()}}
    weights_path = checkpoint / "adapter_model.safetensors"

    if reload:
        with stage("reload_adapter"):
            saved = load_file(weights_path)
            if saved.keys() != trainable.keys():
                raise ManimGPTError("Saved domain adapter names differ from the streamed targets")
            with torch.no_grad():
                for name, parameter in trainable.items():
                    parameter.copy_(saved[name])
            if any(not torch.equal(parameter.detach(), saved[name]) for name, parameter in trainable.items()):
                raise ManimGPTError("Loaded domain adapter tensors differ from the checkpoint")
            from peft import LoraConfig

            stored = LoraConfig.from_pretrained(checkpoint)
            if (stored.r, stored.lora_alpha, set(stored.target_modules)) != (settings.rank, settings.alpha,
                                                                             set(dimensions)):
                raise ManimGPTError("Saved PEFT configuration differs from the run settings")
        with stage("compare_reloaded_held_out"):
            observed, logits = evaluate(sorted(wanted), references)
            expected = json.loads((checkpoint / "held-out-rows.json").read_bytes())["adapter"]
            reference_logits = load_file(checkpoint / "held-out-reference-logits.safetensors")
            atol = 1e-5 if precision == "float32" else 1e-3
            loss_error = max(abs(observed[row]["loss"] - expected[row]["loss"]) for row in observed)
            logit_error = max(float((logits[row] - reference_logits[row]).abs().max()) for row in references)
            if loss_error > atol or logit_error > atol or any(
                    observed[row]["correct"] != expected[row]["correct"] for row in observed):
                raise ManimGPTError(f"Reloaded domain adapter differs: loss {loss_error}, logits {logit_error}")
        return result | {"checkpoint_sha256": _sha256(weights_path), "tensor_equality": True,
                         "rows_compared": len(observed), "max_row_loss_abs_error": loss_error,
                         "reference_logit_max_abs_error": logit_error, "tolerance": atol,
                         "held_out_validation": summarize(observed, validation_ids),
                         "held_out_test": summarize(observed, test_ids)}

    if any(torch.count_nonzero(parameter) for name, parameter in trainable.items() if ".lora_B." in name):
        raise ManimGPTError("LoRA B must start at zero so the initial model equals the backbone")
    everything = sorted(cached)
    with stage("evaluate_backbone"):
        backbone, _ = evaluate(everything)
    initial = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings.domain_learning_rate,
                                  weight_decay=settings.weight_decay, foreach=False)
    train_ids = groups["domain_train"]
    history, epochs, schedule = [], [], []
    best = None
    progress = getattr(stage, "progress", None) or (lambda **_: None)
    progress(kind="plan", steps=settings.domain_epochs * len(train_ids), epochs=settings.domain_epochs,
             steps_per_epoch=len(train_ids),
             backbone_validation_loss=summarize(backbone, validation_ids)["loss"])
    with stage("train_domain_adapter"):
        step = 0
        for epoch in range(settings.domain_epochs):
            order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(settings.seed + epoch))
            for position in order.tolist():
                row_id = train_ids[position]
                for layer in layers.values():
                    layer.train()
                optimizer.zero_grad(set_to_none=True)
                torch.manual_seed(settings.seed + DROPOUT_SEED_OFFSET + step)
                final = model.tail_hidden(layers, norm, cached[row_id])
                hidden_rows, targets = _supervised(final, encoded[row_id])
                loss = ChunkedTiedCrossEntropy.apply(hidden_rows, head, targets, model.dtype, VOCAB_CHUNK)
                if not torch.isfinite(loss):
                    raise ManimGPTError(f"Nonfinite training loss at step {step}")
                loss.backward()
                if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
                       for parameter in trainable.values()):
                    raise ManimGPTError(f"Missing or nonfinite adapter gradient at step {step}")
                optimizer.step()
                history.append({"step": step, "epoch": epoch, "row": row_id, "train_batch_loss": float(loss.detach())})
                schedule.append(row_id)
                progress(kind="step", step=step + 1, epoch=epoch + 1, loss=float(loss.detach()))
                step += 1
            monitor, _ = evaluate(validation_ids)
            batch_losses = [entry["train_batch_loss"] for entry in history if entry["epoch"] == epoch]
            epochs.append({"epoch": epoch, "mean_train_batch_loss": sum(batch_losses) / len(batch_losses),
                           "domain_validation_loss": summarize(monitor, validation_ids)["loss"]})
            progress(kind="epoch", epoch=epoch + 1, step=step, validation_loss=epochs[-1]["domain_validation_loss"])
            if settings.domain_select_epoch and (best is None or epochs[-1]["domain_validation_loss"] < best[1]):
                best = (epoch, epochs[-1]["domain_validation_loss"],
                        {name: parameter.detach().clone() for name, parameter in trainable.items()})
        selection = {"rule": "last epoch", "selected_epoch": settings.domain_epochs - 1}
        if settings.domain_select_epoch:
            with torch.no_grad():
                for name, parameter in trainable.items():
                    parameter.copy_(best[2][name])
            selection = {"rule": "lowest validation loss; validation is no longer held out",
                         "selected_epoch": best[0], "selected_validation_loss": best[1],
                         "steps_at_selection": (best[0] + 1) * len(train_ids)}
    update = {name: float((parameter.detach() - initial[name]).abs().max()) for name, parameter in trainable.items()}
    if not any(value > 0 for name, value in update.items() if ".lora_B." in name):
        raise ManimGPTError("Training did not update LoRA B")
    with stage("evaluate_adapter"):
        adapted, logits = evaluate(everything, references)
        if settings.domain_select_epoch:
            # The restored tensors must reproduce the validation loss recorded at the selected epoch.
            restored = summarize(adapted, validation_ids)["loss"]
            selection["restored_validation_loss"] = restored
            if abs(restored - selection["selected_validation_loss"]) > 1e-5:
                raise ManimGPTError(f"Restored epoch {selection['selected_epoch']} gives validation loss {restored}, "
                                    f"not the recorded {selection['selected_validation_loss']}")
    with stage("save_domain_adapter"):
        checkpoint.mkdir(parents=True, exist_ok=True)
        save_file({name: parameter.detach().contiguous() for name, parameter in trainable.items()}, weights_path,
                  metadata={"format": "pt"})
        _lora_config(settings, list(dimensions), request["provenance"], inference=True).save_pretrained(checkpoint)
        save_file({row: value.contiguous() for row, value in logits.items()},
                  checkpoint / "held-out-reference-logits.safetensors")
        write_json(checkpoint / "held-out-rows.json", {"backbone": backbone, "adapter": adapted})
        save_file({name: value.contiguous() for name, value in initial.items()},
                  checkpoint / "initial-adapter.safetensors")
    measurements = {name: {"backbone": summarize(backbone, ids), "adapter": summarize(adapted, ids)}
                    for name, ids in groups.items()}
    by_expert = {}
    for split in ("validation", "test"):
        for row in rows[split]:
            by_expert.setdefault(split, {}).setdefault(row["expert"], []).append(row["id"])
    result |= {"checkpoint": str(weights_path), "adapter_bytes": weights_path.stat().st_size,
               "checkpoint_sha256": _sha256(weights_path), "config_sha256": _sha256(checkpoint / "adapter_config.json"),
               "optimizer": {"name": "AdamW", "lr": settings.domain_learning_rate,
                             "weight_decay": settings.weight_decay, "steps": len(history),
                             "epochs": settings.domain_epochs, "batch_size": 1},
               "dropout_seed_base": settings.seed + DROPOUT_SEED_OFFSET, "update_max_abs": update,
               "training_history": history, "epochs": epochs, "measurements": measurements,
               "held_out_by_expert": {split: {name: {"backbone": summarize(backbone, ids),
                                                     "adapter": summarize(adapted, ids)}
                                              for name, ids in sorted(experts.items())}
                                      for split, experts in by_expert.items()}}
    if request.get("compare_full_model"):
        with stage("replay_on_full_peft_model"):
            result["full_model_replay"] = replay_on_full_model(
                request, settings, list(dimensions), encoded, initial, schedule, history, trainable, adapted,
                references, selection.get("steps_at_selection", len(schedule)))
    result["epoch_selection"] = selection
    return result


def replay_on_full_model(request, settings, module_paths, encoded, initial, schedule, history, trainable, adapted,
                         references, selected_steps=None):
    """Repeat every optimizer step on the fully loaded PEFT model (pipeline model only) and compare."""
    from peft import get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    from manimgpt.training.cpu_feasibility import _logits, _loss

    model = AutoModelForCausalLM.from_pretrained(request["snapshot"], local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, dtype=getattr(torch, request["precision"]),
                                                 attn_implementation="eager")
    model.requires_grad_(False)
    model.config.use_cache = False
    model = get_peft_model(model, _lora_config(settings, module_paths))
    set_peft_model_state_dict(model, initial)
    parameters = {name.replace(".default", ""): parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad}
    if parameters.keys() != trainable.keys():
        raise ManimGPTError("Streamed and full-model adapter names differ")
    optimizer = torch.optim.AdamW(parameters.values(), lr=settings.domain_learning_rate,
                                  weight_decay=settings.weight_decay, foreach=False)
    step_errors = []
    selected_steps = selected_steps or len(schedule)
    snapshot = None
    for step, row_id in enumerate(schedule):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(settings.seed + DROPOUT_SEED_OFFSET + step)
        loss = _loss(_logits(model, encoded[row_id]), encoded[row_id])
        loss.backward()
        optimizer.step()
        step_errors.append(abs(float(loss.detach()) - history[step]["train_batch_loss"]))
        if step + 1 == selected_steps:
            snapshot = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    # With epoch selection, compare the tensors at the selected epoch, as the streamed worker restored them.
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(snapshot[name])
    adapter_error = {name: float((parameters[name].detach() - trainable[name].detach()).abs().max())
                     for name in trainable}
    model.eval()
    held_out_error = {}
    with torch.no_grad():
        for row_id in references:
            held_out_error[row_id] = abs(float(_loss(_logits(model, encoded[row_id]), encoded[row_id]))
                                         - adapted[row_id]["loss"])
    comparison = {"steps": len(schedule), "compared_after_step": selected_steps, "tolerance": REPLAY_TOLERANCE,
                  "max_step_loss_abs_error": max(step_errors), "updated_adapter_max_abs_error": adapter_error,
                  "held_out_loss_abs_error": held_out_error}
    failures = (comparison["max_step_loss_abs_error"] > REPLAY_TOLERANCE["step_loss"]
                or max(adapter_error.values()) > REPLAY_TOLERANCE["adapter"]
                or max(held_out_error.values()) > REPLAY_TOLERANCE["held_out_loss"])
    comparison["passed"] = not failures
    if failures:
        raise ManimGPTError(f"Cached-prefix training disagrees with the full PEFT model: {comparison}")
    return comparison


CROSS_RUN_TOLERANCE = 1e-4


def run_comparison_worker(request: dict, settings, stage) -> dict:
    """Held-out comparison of the backbone, single adapters, fixed mixing, and prompt routing.

    Adapters are applied by merging ``sum_e w_e * (alpha / r) * B_e A_e`` into each target weight for the row being
    evaluated. The frozen prefix is streamed once for all held-out rows.
    """
    with stage("import_pretrained_dependencies"):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from manimgpt.routing.prompt_router import PromptRouter
        from manimgpt.training.adapter_routing import condition_names, paired_bootstrap, route

    folder = Path(request["snapshot"])
    precision = request["precision"]
    rows = request["rows"]
    held_out = rows["validation"] + rows["test"]
    available = [adapter["expert"] for adapter in request["adapters"]]
    with stage("tokenize_rows"):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        encoded = {row["id"]: encode_fixture(tokenizer, {"id": row["id"], "prompt": row["prompt"],
                                                         "source": row["source"]},
                                             settings.domain_max_sequence_length) for row in held_out}
    with stage("open_verified_snapshot", request.get("worker_admission_bytes")):
        model = StreamedQwen2(folder, precision, settings)
    cached, streaming = model.stream_prefix({row_id: batch[0] for row_id, batch in encoded.items()}, stage)
    with stage("load_tail_adapters_and_router"):
        layers, norm, head = model.build_tail()
        modules = resident_targets(layers, settings)
        base = {path: module.weight.detach().clone() for path, module in modules.items()}
        deltas = {}
        control = request.get("control")
        loaded = request["adapters"] + ([control] if control else [])
        for adapter in loaded:
            path = Path(adapter["checkpoint"]) / "adapter_model.safetensors"
            if _sha256(path) != adapter["sha256"]:
                raise ManimGPTError(f"Adapter file changed since provenance checks: {path}")
            tensors = load_file(path)
            scale = adapter["alpha"] / adapter["r"]
            deltas[adapter["expert"]] = {
                module_path: scale * (tensors[f"base_model.model.{module_path}.lora_B.weight"].to(model.dtype)
                                      @ tensors[f"base_model.model.{module_path}.lora_A.weight"].to(model.dtype))
                for module_path in modules}
        router_path = Path(request["router"]["path"])
        if _sha256(router_path) != request["router"]["sha256"]:
            raise ManimGPTError("Prompt router artifact changed since provenance checks")
        router = PromptRouter.load(router_path)
    applied = [None]

    def apply(weights: dict):
        key = tuple(sorted(weights.items()))
        if applied[0] == key:
            return
        with torch.no_grad():
            for module_path, module in modules.items():
                merged = base[module_path].clone()
                for expert, weight in weights.items():
                    merged += weight * deltas[expert][module_path]
                module.weight.copy_(merged)
        applied[0] = key

    memo = {}

    def evaluate(row_id: str, weights: dict) -> dict:
        key = (row_id, tuple(sorted(weights.items())))
        if key not in memo:
            apply(weights)
            with torch.no_grad():
                final = model.tail_hidden(layers, norm, cached[row_id])
                hidden_rows, targets = _supervised(final, encoded[row_id])
                loss, correct, _ = chunked_logit_stats(hidden_rows, head, targets, model.dtype)
            if not math.isfinite(loss):
                raise ManimGPTError(f"Nonfinite comparison loss for {row_id}")
            memo[key] = {"loss": loss, "correct": correct, "tokens": int(targets.numel())}
        return memo[key]

    for layer in layers.values():
        layer.eval()
    control_condition = f"only-{CONTROL_EXPERT}"
    names = condition_names(available) + ([control_condition] if control else [])
    labels = {row["id"]: row["expert"] for row in held_out}
    groups = {"all": [row["id"] for row in held_out],
              "validation": [row["id"] for row in rows["validation"]], "test": [row["id"] for row in rows["test"]],
              "in_domain": [row["id"] for row in held_out if row["expert"] in available],
              "off_domain": [row["id"] for row in held_out if row["expert"] not in available]}
    for expert in available:
        groups[f"expert_{expert}"] = [row["id"] for row in held_out if row["expert"] == expert]
    results, decisions = {}, {}
    with stage("evaluate_conditions"):
        for name in names:
            if name == control_condition:
                plan = {row["id"]: {CONTROL_EXPERT: 1.0} for row in held_out}
            else:
                plan = {row["id"]: route(name, row["prompt"], row["expert"], router, available) for row in held_out}
            # Evaluate rows grouped by weight set so each merged weight set is applied once.
            for row_id, weights in sorted(plan.items(), key=lambda item: tuple(sorted(item[1].items()))):
                evaluate(row_id, weights)
            per_row = {row_id: evaluate(row_id, weights) for row_id, weights in plan.items()}
            def first_choice(weights):
                if not weights:
                    return "backbone"
                best = max(weights.values())
                leaders = [expert for expert, weight in weights.items() if weight == best]
                return leaders[0] if len(leaders) == 1 else "tie"

            top = {row_id: first_choice(weights) for row_id, weights in plan.items()}
            counts = {}
            for choice in top.values():
                counts[choice] = counts.get(choice, 0) + 1
            results[name] = {group: summarize(per_row, ids) for group, ids in groups.items()}
            results[name]["per_row"] = per_row
            results[name]["routing"] = {
                "first_choice_counts": counts,
                "in_domain_first_choice_correct": (sum(top[row] == labels[row] for row in groups["in_domain"])
                                                   / len(groups["in_domain"])),
                "off_domain_backbone_rate": (sum(top[row] == "backbone" for row in groups["off_domain"])
                                             / len(groups["off_domain"]))}
            decisions[name] = plan
    with stage("paired_construction_bootstrap"):
        constructions = {row["id"]: row["construction"] for row in held_out}
        in_domain = set(groups["in_domain"])

        def subset(name, ids):
            return {row: results[name]["per_row"][row] for row in ids}

        contrasts = {}
        for name in names:
            for reference in ("backbone", "fixed-equal-mix"):
                if name != reference:
                    contrasts[f"{name} - {reference} (all)"] = paired_bootstrap(
                        results[name]["per_row"], results[reference]["per_row"], constructions, settings.seed)
        for name in names:
            for reference in ("backbone", f"only-{available[0]}"):
                if name != reference:
                    contrasts[f"{name} - {reference} (in-domain)"] = paired_bootstrap(
                        subset(name, in_domain), subset(reference, in_domain), constructions, settings.seed)
        if control:
            # The decision test: does a domain adapter beat the style control on its own expert's rows?
            for expert in available:
                ids = groups[f"expert_{expert}"]
                contrasts[f"only-{expert} - {control_condition} (expert {expert} rows)"] = paired_bootstrap(
                    subset(f"only-{expert}", ids), subset(control_condition, ids), constructions, settings.seed)
            contrasts[f"oracle-top1-abstain - {control_condition} (in-domain)"] = paired_bootstrap(
                subset("oracle-top1-abstain", in_domain), subset(control_condition, in_domain), constructions,
                settings.seed)
            for name in names:
                if name != control_condition:
                    contrasts[f"{name} - {control_condition} (all)"] = paired_bootstrap(
                        results[name]["per_row"], results[control_condition]["per_row"], constructions, settings.seed)
    with stage("cross_check_training_runs"):
        checks = {}
        for adapter in loaded:
            saved = json.loads((Path(adapter["checkpoint"]) / "held-out-rows.json").read_bytes())
            backbone_error = max(abs(memo[(row, ())]["loss"] - saved["backbone"][row]["loss"])
                                 for row in groups["all"])
            single = ((adapter["expert"], 1.0),)
            adapter_error = max(abs(memo[(row, single)]["loss"] - saved["adapter"][row]["loss"])
                                for row in groups["all"])
            checks[adapter["expert"]] = {"backbone_max_abs_loss_error": backbone_error,
                                         "single_adapter_max_abs_loss_error": adapter_error,
                                         "tolerance": CROSS_RUN_TOLERANCE}
            if backbone_error > CROSS_RUN_TOLERANCE or adapter_error > CROSS_RUN_TOLERANCE:
                raise ManimGPTError(f"Comparison does not reproduce the {adapter['expert']} training run: "
                                    f"{checks[adapter['expert']]}")
    return {"mode": "held-out adapter comparison through the layer-streamed path", "precision": precision,
            "available_adapters": available, "adapters": request["adapters"], "control": control,
            "router": request["router"],
            "provenance": request["provenance"], "data": request["data_provenance"],
            "message_format": "single user message (baseline); teacher-forced, no decoding",
            "streaming": streaming, "cached_sequences": len(cached), "distinct_evaluations": len(memo),
            "groups": {name: len(ids) for name, ids in groups.items()}, "conditions": results,
            "paired_construction_bootstrap": contrasts, "routing_decisions": decisions, "cross_run_checks": checks,
            "packages": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")}}
