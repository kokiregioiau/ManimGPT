import math
import random
from collections import Counter, defaultdict
from statistics import fmean, median, pstdev
from time import perf_counter_ns

from manimgpt.routing.baselines import rule_rank
from manimgpt.routing.data import RoutingExample
from manimgpt.routing.prompt_router import PromptRouter


def _measure(rows: list[RoutingExample], rankings: list[list[str]], labels: tuple[str, ...]) -> dict:
    correct_by_construction = defaultdict(list)
    confusion = {label: dict.fromkeys(labels, 0) for label in labels}
    top2_hits = 0
    for row, ranks in zip(rows, rankings, strict=True):
        predicted = ranks[0]
        confusion[row.label][predicted] += 1
        correct_by_construction[row.construction].append(row.label == predicted)
        top2_hits += row.label in ranks[:2]
    top1_hits = sum(confusion[label][label] for label in labels)
    f1 = []
    recalls = {}
    for label in labels:
        correct = confusion[label][label]
        actual = sum(confusion[label].values())
        predicted = sum(confusion[other][label] for other in labels)
        f1.append(2 * correct / (actual + predicted) if actual + predicted else 0.0)
        recalls[label] = correct / actual if actual else None
    return {"top1_correct": top1_hits, "top2_correct": top2_hits, "top1_accuracy": top1_hits / len(rows),
            "top2_accuracy": top2_hits / len(rows), "macro_f1": fmean(f1), "recall_by_expert": recalls,
            "top1_predictions_by_expert": dict(Counter(rank[0] for rank in rankings)),
            "mean_construction_top1_accuracy": fmean(fmean(values) for values in correct_by_construction.values()),
            "construction_top1_accuracy": {key: fmean(values) for key, values in correct_by_construction.items()},
            "confusion": confusion}


def compare_routes(rows: list[RoutingExample], router: PromptRouter, seed: int, trials: int) -> tuple[dict, list[dict]]:
    labels = router.labels
    rng = random.Random(seed)
    trained, deterministic, details, losses = [], [], [], []
    no_evidence = 0
    for row in rows:
        probabilities, known_terms = router.predict(row.prompt)
        trained.append(sorted(labels, key=lambda label: (-probabilities[label], label)))
        deterministic.append(rule_rank(row.prompt))
        losses.append(-math.log(max(probabilities[row.label], 1e-300)))
        no_evidence += known_terms == 0
        details.append({"id": row.id, "construction": row.construction, "expert": row.label,
                        "learned_top2": trained[-1][:2], "known_terms": known_terms,
                        "learned_probabilities": probabilities, "deterministic_top2": deterministic[-1][:2]})
    random_top1, random_top2, random_f1 = [], [], []
    for trial in range(trials):
        rankings = [rng.sample(labels, 2) for row in rows]
        data = _measure(rows, rankings, labels)
        random_top1.append(data["top1_accuracy"])
        random_top2.append(data["top2_accuracy"])
        random_f1.append(data["macro_f1"])
        if trial == 0:
            for row, rank in zip(details, rankings, strict=True):
                row["random_top2_first_trial"] = rank
    learned = _measure(rows, trained, labels) | {"log_loss": fmean(losses), "zero_feature_prompts": no_evidence}
    return {
        "prompts": len(rows), "constructions": len({row.construction for row in rows}),
        "learned": learned, "deterministic": _measure(rows, deterministic, labels),
        "random": {"seed": seed, "trials": trials, "top1_accuracy": fmean(random_top1),
                   "top2_accuracy": fmean(random_top2), "macro_f1": fmean(random_f1),
                   "top1_trial_sd": pstdev(random_top1), "top2_trial_sd": pstdev(random_top2),
                   "expected_top1_accuracy": 1 / len(labels), "expected_top2_accuracy": 2 / len(labels)},
    }, details


def measure_routing_latency(rows: list[RoutingExample], router: PromptRouter, seed: int) -> dict:
    rng = random.Random(seed)

    def sample(method):
        times = []
        for _ in range(16):
            for row in rows:
                started = perf_counter_ns()
                method(row.prompt)
                times.append(perf_counter_ns() - started)
        ordered = sorted(times)
        return {"samples": len(times), "median_us": median(times) / 1_000,
                "p95_us": ordered[math.ceil(len(times) * 0.95) - 1] / 1_000}

    return {"learned_top2": sample(lambda prompt: router.route(prompt, 2)),
            "deterministic_top2": sample(lambda prompt: rule_rank(prompt)[:2]),
            "random_top2": sample(lambda _prompt: rng.sample(router.labels, 2))}
