"""Prompt-level selection over the implemented domain adapters (pure Python, no PyTorch).

Phase 3 ranks eight proposed experts; only some have trained adapters. Two policies map a ranking onto the available
set:

* restricted: rank only the available adapters. Learned Top-2 renormalizes the router probabilities over the
  selected adapters. The keyword rules carry no scores, so rules Top-2 uses equal weights.
* abstain: take the first expert of the full ranking. If it has no adapter, the row runs on the backbone alone.

With two adapters, Top-2 always selects both. Learned Top-2 then differs from the fixed equal mix only through its
weights, and rules Top-2 equals the fixed equal mix.
"""

import random

from manimgpt.routing.baselines import rule_rank


def condition_names(available: list[str]) -> list[str]:
    return (["backbone"] + [f"only-{expert}" for expert in available]
            + ["fixed-equal-mix", "prompt-learned-top1", "prompt-learned-top2", "prompt-learned-top1-abstain",
               "prompt-rules-top1", "prompt-rules-top2", "prompt-rules-top1-abstain", "oracle-top1-abstain"])


def route(condition: str, prompt: str, label: str, router, available: list[str]) -> dict[str, float]:
    """Return adapter weights for one prompt. An empty mapping means the untouched backbone."""
    if condition == "backbone":
        return {}
    if condition.startswith("only-"):
        expert = condition.removeprefix("only-")
        if expert not in available:
            raise ValueError(f"No adapter for {expert}")
        return {expert: 1.0}
    if condition == "fixed-equal-mix":
        return {expert: 1.0 / len(available) for expert in available}
    if condition == "oracle-top1-abstain":
        return {label: 1.0} if label in available else {}
    if condition.startswith("prompt-learned"):
        probabilities = router.predict(prompt)[0]
        ranking = sorted(probabilities, key=lambda expert: (-probabilities[expert], expert))
    elif condition.startswith("prompt-rules"):
        probabilities = None
        ranking = rule_rank(prompt)
    else:
        raise ValueError(f"Unknown adapter routing condition {condition}")
    if condition.endswith("abstain"):
        return {ranking[0]: 1.0} if ranking[0] in available else {}
    ordered = [expert for expert in ranking if expert in available]
    chosen = ordered[:1] if condition.endswith("top1") else ordered[:2]
    if len(chosen) == 1:
        return {chosen[0]: 1.0}
    if probabilities is None:
        return {expert: 1.0 / len(chosen) for expert in chosen}
    total = sum(probabilities[expert] for expert in chosen)
    return {expert: probabilities[expert] / total for expert in chosen}


def construction_losses(per_row: dict, constructions: dict[str, str]) -> dict[str, float]:
    """Token-weighted mean loss for each construction."""
    totals = {}
    for row_id, result in per_row.items():
        key = constructions[row_id]
        loss, tokens = totals.get(key, (0.0, 0))
        totals[key] = (loss + result["loss"] * result["tokens"], tokens + result["tokens"])
    return {key: loss / tokens for key, (loss, tokens) in totals.items()}


def paired_bootstrap(candidate: dict, reference: dict, constructions: dict[str, str], seed: int,
                     resamples: int = 2000) -> dict:
    """Mean per-construction loss difference (candidate - reference) with a seeded percentile interval.

    Constructions are the resampling unit because the four variants of one construction are not independent.
    """
    first, second = construction_losses(candidate, constructions), construction_losses(reference, constructions)
    keys = sorted(first)
    differences = [first[key] - second[key] for key in keys]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(differences) for _ in keys) / len(keys) for _ in range(resamples))
    return {"constructions": len(keys), "mean_difference": sum(differences) / len(keys),
            "interval_95": [means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]],
            "constructions_lower": sum(value < 0 for value in differences), "resamples": resamples,
            "per_construction": dict(zip(keys, differences))}
