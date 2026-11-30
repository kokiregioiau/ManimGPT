"""Synthetic PyTorch reference for independently trained low-rank experts and sparse routing.

Every number produced here is a synthetic PyTorch reference measurement on a tiny seeded task. It says nothing about
Manim generation quality, the pretrained Qwen backbone, or GGUF deployment.

Task: each sequence is ``[BOS, tag_1, x_1, tag_2, x_2, tag_3, x_3]`` with a domain tag before every number ``x`` in
``0..7``. Domains are mixed within a sequence. The shared backbone is pretrained on the neutral label
``domain * 8 + x``. Three domains then require ``domain * 8 + f_domain(x)`` for an increment, a reflection, and an
affine map. Labels are read at the number positions.
"""

import json
import random
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from manimgpt.config import ManimGPTError, write_json
from manimgpt.routing.sparse_router import LowRankDelta, dense_masked_reference, dispatch, load_balance, topk_routes

SCOPE = "synthetic PyTorch reference"
DOMAINS = 3
VALUES = 8
BLOCKS = 3
LENGTH = 1 + 2 * BLOCKS
DOMAIN_NAMES = ["increment-mod-8", "reflect-around-7", "double-plus-one-mod-8"]
SPLIT_SIZES = {"train": 192, "validation": 64, "test": 96}
TOKEN_ROUTERS = {"token-k1": (1, False), "token-k2": (2, False),
                 "token-k1-balanced": (1, True), "token-k2-balanced": (2, True)}
LATENCY_REPEATS = 30


class Backbone(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.token = nn.Embedding(VALUES + DOMAINS + 1, width)
        self.position = nn.Parameter(torch.zeros(LENGTH, width))
        self.layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0, batch_first=True)
        self.output = nn.Linear(width, DOMAINS * VALUES)
        self.register_buffer("causal_mask", torch.triu(torch.ones(LENGTH, LENGTH, dtype=torch.bool), 1),
                             persistent=False)

    def encode(self, inputs):
        embedded = self.token(inputs) + self.position
        return self.layer(embedded, src_mask=self.causal_mask)[:, 2::2, :]


def transform(domain: int, number: int) -> int:
    return ((number + 1) % VALUES, VALUES - 1 - number, (2 * number + 1) % VALUES)[domain]


def make_dataset(seed: int):
    rng = random.Random(seed)
    total = sum(SPLIT_SIZES.values())
    # Sampling distinct indices keeps exact sequences disjoint across train, validation, and test.
    examples = rng.sample(range((DOMAINS * VALUES) ** BLOCKS), total)
    inputs, labels, base_labels, domains = [], [], [], []
    for index in examples:
        stream, row, targets, neutral = [VALUES + DOMAINS], [], [], []
        for _ in range(BLOCKS):
            index, part = divmod(index, DOMAINS * VALUES)
            domain, number = divmod(part, VALUES)
            stream.extend([VALUES + domain, number])
            row.append(domain)
            targets.append(domain * VALUES + transform(domain, number))
            neutral.append(domain * VALUES + number)
        inputs.append(stream)
        labels.append(targets)
        base_labels.append(neutral)
        domains.append(row)
    digest = sha256(json.dumps([inputs, labels], separators=(",", ":")).encode()).hexdigest()
    splits, start = {}, 0
    for name, size in SPLIT_SIZES.items():
        span = slice(start, start + size)
        start += size
        splits[name] = tuple(torch.tensor(values[span], dtype=torch.long)
                             for values in (inputs, labels, base_labels, domains))
    keys = {name: {tuple(row) for row in split[0].tolist()} for name, split in splits.items()}
    if sum(map(len, keys.values())) != len(set().union(*keys.values())):
        raise ManimGPTError("Synthetic splits share an exact input sequence")
    return splits, digest


def _batch(step, count, width=24):
    return (torch.arange(width) + step * width) % count


def _fit(module, loss_for_step, steps, learning_rate, weight_decay):
    module.train()
    trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
    initial = {key: value.detach().clone() for key, value in module.named_parameters()}
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay, foreach=False)
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for_step(step)
        if not torch.isfinite(loss):
            raise ManimGPTError("Nonfinite synthetic training loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    changed = {key: float((value.detach() - initial[key]).abs().max()) for key, value in module.named_parameters()}
    if not any(changed.values()) or any(not torch.isfinite(parameter).all() for parameter in module.parameters()):
        raise ManimGPTError("Expected finite synthetic weight updates")
    module.eval().requires_grad_(False)
    return {"steps": steps, "first_batch_loss": losses[0], "last_batch_loss": losses[-1],
            "update_max_abs": changed, "parameters": sum(param.numel() for param in module.parameters()),
            "loss_history": losses}


def _new_expert(settings):
    return LowRankDelta(settings.reference_width, settings.rank, settings.alpha, settings.dropout)


def _new_router(settings):
    return nn.Linear(settings.reference_width, DOMAINS, bias=False)


def _rule_routes(domains: torch.Tensor, k: int):
    """Prompt-level rules: rank the sequence's explicit domain tags by count, then first occurrence."""
    indices, weights = [], []
    for row in domains.tolist():
        counts = Counter(row)
        order = sorted(counts, key=lambda domain: (-counts[domain], row.index(domain)))
        chosen = (order + [domain for domain in range(DOMAINS) if domain not in order])[:k]
        total = sum(counts.get(domain, 0) for domain in chosen)
        indices.append(chosen)
        weights.append([counts.get(domain, 0) / total for domain in chosen])
    tokens = domains.shape[1]
    return (torch.tensor(indices).repeat_interleave(tokens, 0), torch.tensor(weights).repeat_interleave(tokens, 0),
            None)


def _majority(domains: torch.Tensor) -> torch.Tensor:
    return torch.tensor([sorted(Counter(row), key=lambda d: (-Counter(row)[d], row.index(d)))[0]
                         for row in domains.tolist()])


def conditions() -> dict:
    """Condition name -> (route kind, K). All conditions share the frozen backbone and the same trained experts."""
    table = {"frozen-base": ("none", 0), "shared-adapter": ("shared", 0)}
    table.update({f"fixed-{name}": ("fixed", 1) for name in DOMAIN_NAMES})
    table.update({"uniform-dense": ("uniform", DOMAINS), "random-k1": ("random", 1), "random-k2": ("random", 2),
                  "prompt-rules-k1": ("prompt-rules", 1), "prompt-rules-k2": ("prompt-rules", 2),
                  "prompt-learned-k1": ("prompt-learned", 1), "prompt-learned-k2": ("prompt-learned", 2)})
    table.update({name: ("token", k) for name, (k, _) in TOKEN_ROUTERS.items()})
    table["oracle-token-k1"] = ("oracle", 1)
    return table


def run_condition(name, modules, hidden, domains, seed, trace=None):
    """Return logits, selected experts, weights, and router probabilities for one held-out batch."""
    kind, k = conditions()[name]
    head = modules["backbone"].output
    experts = modules["experts"]
    flat = hidden.flatten(0, 1)
    tokens = len(flat)
    if kind == "none":
        return head(flat), None, None, None
    if kind == "shared":
        return head(flat + modules["shared-adapter"](flat)), None, None, None
    probabilities = None
    if kind == "fixed":
        expert = DOMAIN_NAMES.index(name.removeprefix("fixed-"))
        indices, weights = torch.full((tokens, 1), expert), torch.ones(tokens, 1)
    elif kind == "uniform":
        indices = torch.arange(DOMAINS).expand(tokens, DOMAINS)
        weights = torch.full((tokens, DOMAINS), 1 / DOMAINS)
    elif kind == "random":
        generator = torch.Generator().manual_seed(seed)
        indices = torch.rand((tokens, DOMAINS), generator=generator).topk(k, dim=1).indices
        weights = torch.full((tokens, k), 1 / k)
    elif kind == "prompt-rules":
        indices, weights, _ = _rule_routes(domains, k)
    elif kind == "prompt-learned":
        indices, weights, probabilities = topk_routes(modules["routers"]["prompt"](hidden.mean(dim=1)), k)
        indices, weights, probabilities = (value.repeat_interleave(hidden.shape[1], 0)
                                           for value in (indices, weights, probabilities))
    elif kind == "token":
        indices, weights, probabilities = topk_routes(modules["routers"][name](flat), k)
    else:
        indices, weights = domains.flatten().unsqueeze(1), torch.ones(tokens, 1)
    return head(dispatch(flat, experts, indices, weights, trace)), indices, weights, probabilities


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)


def evaluate(name, modules, split, seed) -> tuple[dict, torch.Tensor, torch.Tensor | None]:
    hidden, labels, domains, pure = split
    trace = {}
    logits, indices, weights, probabilities = run_condition(name, modules, hidden, domains, seed, trace)
    targets = labels.flatten()
    correct = logits.argmax(-1) == targets
    token_pure = pure.repeat_interleave(hidden.shape[1])
    item = {"loss": float(F.cross_entropy(logits, targets)), "accuracy": float(correct.float().mean()),
            "sequence_exact_match": float(correct.view(-1, hidden.shape[1]).all(1).float().mean()),
            "accuracy_pure_sequences": float(correct[token_pure].float().mean()),
            "accuracy_mixed_sequences": float(correct[~token_pure].float().mean()),
            "per_domain_accuracy": {DOMAIN_NAMES[i]: float(correct[domains.flatten() == i].float().mean())
                                    for i in range(DOMAINS)}}
    if indices is not None:
        k = indices.shape[1]
        slots = F.one_hot(indices, DOMAINS).sum(1)
        usage = slots.sum(0).float() / slots.sum()
        item.update({"k": k, "utilization_slots": slots.sum(0).tolist(), "utilization_fraction": usage.tolist(),
                     "utilization_entropy_nats": float(_entropy(usage)),
                     "true_domain_selected": float(slots.gather(1, domains.flatten().unsqueeze(1)).float().mean()),
                     "expert_trace": {DOMAIN_NAMES[i]: trace[i] for i in range(DOMAINS)},
                     "expert_rows_total": sum(entry["rows"] for entry in trace.values()),
                     "dense_rows_equivalent": len(targets) * DOMAINS})
        if item["expert_rows_total"] != len(targets) * k:
            raise ManimGPTError(f"{name}: dispatch processed {item['expert_rows_total']} rows, expected tokens x K")
        if probabilities is not None:
            item["router_entropy_nats"] = float(_entropy(probabilities).mean())
    timings = []
    with torch.no_grad():
        for _ in range(LATENCY_REPEATS):
            start = perf_counter_ns()
            run_condition(name, modules, hidden, domains, seed)
            timings.append((perf_counter_ns() - start) / 1_000)
    item["latency_us"] = {"median": median(timings), "p95": quantiles(timings, n=20)[-1],
                          "median_per_token": median(timings) / len(targets), "repeats": LATENCY_REPEATS,
                          "includes": "routing, sparse dispatch, and output head; excludes the shared backbone"}
    return item, logits, indices


def sparse_checks(modules, train_split, settings) -> dict:
    """Dense-reference agreement, skipped-expert call counts, and router gradients on trained modules."""
    hidden, labels, domains, _ = train_split
    experts = modules["experts"]
    flat = hidden[:24].flatten(0, 1)
    targets = labels[:24].flatten()
    checks = {}
    for name in ("token-k1", "token-k2"):
        k = TOKEN_ROUTERS[name][0]
        router = modules["routers"][name]
        router.requires_grad_(True)
        router.zero_grad(set_to_none=True)
        indices, weights, probabilities = topk_routes(router(flat), k)
        trace = {}
        sparse = dispatch(flat, experts, indices, weights, trace)
        dense = dense_masked_reference(flat, experts, indices, weights)
        loss = F.cross_entropy(modules["backbone"].output(sparse), targets)
        loss.backward()
        gradient = router.weight.grad
        router.requires_grad_(False)
        selected = F.one_hot(indices, DOMAINS).sum((0, 1))
        expected_rows = {DOMAIN_NAMES[i]: int(selected[i]) for i in range(DOMAINS)}
        observed_rows = {DOMAIN_NAMES[i]: trace[i]["rows"] for i in range(DOMAINS)}
        checks[name] = {"max_abs_error_vs_dense_masked": float((sparse - dense).detach().abs().max()),
                        "tolerance": 1e-6, "forward_weight_sum_max_deviation":
                            float((weights.detach().sum(-1) - 1).abs().max()),
                        "rows_per_expert": observed_rows, "selected_slots_per_expert": expected_rows,
                        "router_grad_l2": float(gradient.norm()), "router_grad_finite": bool(torch.isfinite(gradient).all())}
        if (checks[name]["max_abs_error_vs_dense_masked"] > 1e-6 or observed_rows != expected_rows
                or not checks[name]["router_grad_finite"] or not checks[name]["router_grad_l2"] > 0):
            raise ManimGPTError(f"Sparse dispatch verification failed for {name}: {checks[name]}")
    # Skipping: route every token to expert 0 and confirm the other experts are never called.
    trace = {}
    dispatch(flat, experts, torch.zeros(len(flat), 1, dtype=torch.long), torch.ones(len(flat), 1), trace)
    calls = {DOMAIN_NAMES[i]: trace[i]["calls"] for i in range(DOMAINS)}
    if calls != {DOMAIN_NAMES[0]: 1, DOMAIN_NAMES[1]: 0, DOMAIN_NAMES[2]: 0}:
        raise ManimGPTError(f"Unselected experts were called: {calls}")
    checks["unselected_experts_skipped"] = {"calls_when_all_tokens_choose_expert_0": calls}
    return checks


def _train_experts(modules, split, settings, stage) -> dict:
    hidden, labels, domains, _ = split
    h = hidden.flatten(0, 1)
    y = labels.flatten()
    d = domains.flatten()
    rate, decay, head = settings.reference_learning_rate, settings.weight_decay, modules["backbone"].output

    def train(expert, h_train, targets):
        def objective(step):
            batch = _batch(step, len(h_train))
            h_batch = h_train[batch]
            return F.cross_entropy(head(h_batch + expert(h_batch)), targets[batch])
        return _fit(expert, objective, settings.reference_expert_steps, rate, decay)

    fits = {"shared-adapter": train(modules["shared-adapter"], h, y) | {"training_tokens": len(h),
                                                                         "scope": "all domains"}}
    for index, expert in enumerate(modules["experts"]):
        with stage(f"fit_expert_{DOMAIN_NAMES[index]}"):
            chosen = d == index
            torch.manual_seed(settings.seed + 100 + index)
            fits[DOMAIN_NAMES[index]] = train(expert, h[chosen], y[chosen]) | {
                "training_tokens": int(chosen.sum()), "scope": f"tokens tagged {DOMAIN_NAMES[index]} only"}
    return fits


def _train_routers(modules, split, settings) -> dict:
    hidden, labels, domains, _ = split
    head, experts = modules["backbone"].output, modules["experts"]
    majority = _majority(domains)
    fits = {}
    torch.manual_seed(settings.seed + 9)
    prompt = modules["routers"]["prompt"]

    def prompt_objective(step):
        batch = _batch(step, len(hidden))
        return F.cross_entropy(prompt(hidden[batch].mean(dim=1)), majority[batch])

    fits["prompt"] = _fit(prompt, prompt_objective, settings.reference_router_steps,
                          settings.reference_learning_rate, settings.weight_decay) | {
        "objective": "supervised majority-domain classification of the mean hidden state"}
    for name, (k, balanced) in TOKEN_ROUTERS.items():
        router = modules["routers"][name]
        weight = settings.reference_balance_weight if balanced else 0.0

        def objective(step, router=router, k=k, weight=weight):
            batch = _batch(step, len(hidden))
            flat = hidden[batch].flatten(0, 1)
            indices, weights, probabilities = topk_routes(router(flat), k)
            loss = F.cross_entropy(head(dispatch(flat, experts, indices, weights)), labels[batch].flatten())
            return loss + weight * load_balance(probabilities, indices)

        fits[name] = _fit(router, objective, settings.reference_router_steps, settings.reference_learning_rate,
                          settings.weight_decay) | {"k": k, "balance_weight": weight,
                                                    "objective": "task loss through frozen experts (no domain labels)"}
    return fits


def build_modules(settings) -> dict:
    torch.manual_seed(settings.seed)
    backbone = Backbone(settings.reference_width)
    torch.manual_seed(settings.seed + 1)
    shared = _new_expert(settings)
    experts = nn.ModuleList(_new_expert(settings) for _ in range(DOMAINS))
    torch.manual_seed(settings.seed + 2)
    routers = {name: _new_router(settings) for name in ("prompt", *TOKEN_ROUTERS)}
    return {"backbone": backbone, "shared-adapter": shared, "experts": experts, "routers": routers}


def _named_modules(modules) -> dict[str, nn.Module]:
    named = {"backbone": modules["backbone"], "shared-adapter": modules["shared-adapter"]}
    named.update({f"expert-{name}": expert for name, expert in zip(DOMAIN_NAMES, modules["experts"], strict=True)})
    named.update({f"router-{name}": router for name, router in modules["routers"].items()})
    return named


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _encode_splits(modules, dataset):
    with torch.no_grad():
        return {name: (modules["backbone"].encode(inputs), labels, domains, (domains == domains[:, :1]).all(1))
                for name, (inputs, labels, _, domains) in dataset.items()}


def run_reference(settings, stage) -> dict:
    with stage("build_seeded_dataset"):
        dataset, digest = make_dataset(settings.seed)
        modules = build_modules(settings)
        model = modules["backbone"]
    with stage("pretrain_shared_transformer"):
        inputs, _, neutral, _ = dataset["train"]

        def pretrain(step):
            batch = _batch(step, len(inputs))
            return F.cross_entropy(model.output(model.encode(inputs[batch])).flatten(0, 1), neutral[batch].flatten())

        backbone_fit = _fit(model, pretrain, settings.reference_pretrain_steps, settings.reference_learning_rate,
                            settings.weight_decay)
        encoded = _encode_splits(modules, dataset)
        with torch.no_grad():
            neutral_accuracy = float((model.output(encoded["test"][0]).argmax(-1) == dataset["test"][2]).float().mean())
        frozen = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with stage("fit_independent_adapters"):
        adapter_fits = _train_experts(modules, encoded["train"], settings, stage)
    with stage("fit_prompt_and_token_routers"):
        router_fits = _train_routers(modules, encoded["train"], settings)
        if any(not torch.equal(tensor, frozen[name]) for name, tensor in model.state_dict().items()):
            raise ManimGPTError("The synthetic frozen backbone changed during adaptation")
    with stage("verify_sparse_dispatch"):
        checks = sparse_checks(modules, encoded["train"], settings)
    with stage("evaluate_held_out_ablations"):
        with torch.no_grad():
            start = perf_counter_ns()
            for _ in range(LATENCY_REPEATS):
                model.encode(dataset["test"][0])
            backbone_us = (perf_counter_ns() - start) / 1_000 / LATENCY_REPEATS
        metrics, outputs = {}, {}
        for split in ("validation", "test"):
            metrics[split] = {}
            for name in conditions():
                with torch.no_grad():
                    metrics[split][name], logits, indices = evaluate(name, modules, encoded[split], settings.seed)
                if split == "test":
                    outputs[f"{name}.logits"] = logits.contiguous()
                    if indices is not None:
                        outputs[f"{name}.indices"] = indices.contiguous()
    with stage("save_synthetic_checkpoints"):
        artifacts = {}
        for name, module in _named_modules(modules).items():
            file = Path(f"{name}.safetensors").resolve()
            save_file({key: value.contiguous() for key, value in module.state_dict().items()}, file)
            artifacts[name] = {"file": file.name, "bytes": file.stat().st_size, "sha256": _sha256(file),
                               "parameters": sum(value.numel() for value in module.state_dict().values())}
        outputs_file = Path("held-out-outputs.safetensors").resolve()
        save_file(outputs, outputs_file)
        manifest = {"scope": SCOPE, "seed": settings.seed, "dataset_sha256": digest,
                    "parameters": {"width": settings.reference_width, "rank": settings.rank, "alpha": settings.alpha,
                                   "dropout": settings.dropout},
                    "experts": DOMAIN_NAMES, "conditions": conditions(), "artifacts": artifacts,
                    "held_out_outputs": {"file": outputs_file.name, "sha256": _sha256(outputs_file)}}
        write_json(Path("synthetic-manifest.json"), manifest)
    per_expert = artifacts[f"expert-{DOMAIN_NAMES[0]}"]["parameters"]
    return {"scope": SCOPE, "torch": torch.__version__, "seed": settings.seed, "dataset_sha256": digest,
            "sequences": {name: len(rows[0]) for name, rows in dataset.items()},
            "supervised_tokens": {name: int(rows[1].numel()) for name, rows in dataset.items()},
            "pure_sequences": {name: int(split[3].sum()) for name, split in encoded.items()},
            "expert_domains": DOMAIN_NAMES,
            "weighting_convention": ("p = softmax(W_router h); selected weights p_e / stopgrad(sum selected p): "
                                     "forward weights sum to one, Top-1 backward is grad(log p_e)"),
            "parameter_counts": {"backbone": artifacts["backbone"]["parameters"], "per_expert": per_expert,
                                 "all_experts": per_expert * DOMAINS,
                                 "shared_adapter": artifacts["shared-adapter"]["parameters"],
                                 "token_router": artifacts["router-token-k1"]["parameters"]},
            "pretrained_neutral_test_accuracy": neutral_accuracy, "backbone_fit": backbone_fit,
            "backbone_encode_us_test_batch": backbone_us, "adapter_fits": adapter_fits, "router_fits": router_fits,
            "sparse_checks": checks, "held_out": metrics, "artifacts": artifacts, "manifest": "synthetic-manifest.json"}


def run_reference_reload(request, settings, stage) -> dict:
    folder = Path(request["artifacts"])
    with stage("verify_artifact_hashes"):
        manifest = json.loads((folder / "synthetic-manifest.json").read_bytes())
        for name, entry in manifest["artifacts"].items():
            if _sha256(folder / entry["file"]) != entry["sha256"]:
                raise ManimGPTError(f"Checksum mismatch for synthetic artifact {name}")
        outputs_file = folder / manifest["held_out_outputs"]["file"]
        if _sha256(outputs_file) != manifest["held_out_outputs"]["sha256"]:
            raise ManimGPTError("Checksum mismatch for saved held-out outputs")
    with stage("rebuild_modules_from_safetensors"):
        torch.manual_seed(settings.seed + 12345)  # Different initialization; every tensor must come from disk.
        modules = {"backbone": Backbone(manifest["parameters"]["width"]), "shared-adapter": _new_expert(settings),
                   "experts": nn.ModuleList(_new_expert(settings) for _ in range(DOMAINS)),
                   "routers": {name: _new_router(settings) for name in ("prompt", *TOKEN_ROUTERS)}}
        for name, module in _named_modules(modules).items():
            module.load_state_dict(load_file(folder / manifest["artifacts"][name]["file"]), strict=True)
            module.eval().requires_grad_(False)
    with stage("regenerate_held_out_inputs"):
        dataset, digest = make_dataset(manifest["seed"])
        if digest != manifest["dataset_sha256"]:
            raise ManimGPTError("Regenerated synthetic dataset differs from the manifest")
        test = _encode_splits(modules, {"test": dataset["test"]})["test"]
    with stage("reproduce_held_out_outputs"):
        expected = load_file(outputs_file)
        errors, selections = {}, {}
        with torch.no_grad():
            for name in manifest["conditions"]:
                logits, indices, _, _ = run_condition(name, modules, test[0], test[2], manifest["seed"])
                torch.testing.assert_close(logits, expected[f"{name}.logits"], atol=1e-6, rtol=0)
                errors[name] = float((logits - expected[f"{name}.logits"]).abs().max())
                if indices is not None:
                    selections[name] = bool(torch.equal(indices, expected[f"{name}.indices"]))
                    if not selections[name]:
                        raise ManimGPTError(f"Reloaded routing changed the selected experts for {name}")
    return {"scope": SCOPE, "conditions": len(errors), "max_abs_logit_error": max(errors.values()),
            "tolerance": 1e-6, "per_condition_max_abs_error": errors, "selections_identical": selections,
            "artifacts_verified": len(manifest["artifacts"]) + 1}
