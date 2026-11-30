import math
import platform
from dataclasses import asdict, dataclass
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from manimgpt.config import ManimGPTError, load_config, write_json, write_text
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.hardware.monitor import MemoryPolicy, snapshot
from manimgpt.models.loader import heavy_work_lock
from manimgpt.routing.data import jsonl, load_routing_data
from manimgpt.routing.evaluate import compare_routes, measure_routing_latency
from manimgpt.routing.prompt_router import ARTIFACT_PATH, FEATURE_SCHEMA, FORMAT, PromptRouter, features


@dataclass(frozen=True)
class RouterSettings:
    seed: int
    regularization_c: float
    max_iterations: int
    threads: int
    random_trials: int

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ManimGPTError("Router seed must be an unsigned 32-bit integer")
        if not math.isfinite(self.regularization_c) or self.regularization_c <= 0:
            raise ManimGPTError("Router regularization_c must be positive and finite")
        if any(type(value) is not int or value < 1 for value in
               (self.max_iterations, self.threads, self.random_trials)):
            raise ManimGPTError("Router iterations, threads, and random trials must be positive integers")


def train_router(project: Path, output: Path | None = None) -> dict:
    settings = RouterSettings(**load_config(project, "routing"))
    policy = MemoryPolicy(**load_config(project, "memory"))
    output = (output or project / ARTIFACT_PATH).resolve()
    with heavy_work_lock(project, "train router"):
        policy.admit()
        return _train(project, output, settings, policy)


def _train(project: Path, output: Path, settings: RouterSettings, policy: MemoryPolicy) -> dict:
    started = perf_counter()
    before_imports = snapshot()
    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise ManimGPTError("Install the router extra to train with scikit-learn") from exc

    after_imports = snapshot()
    policy.admit()
    splits, provenance = load_routing_data()
    train = splits["train"]
    all_examples = [row for rows in splits.values() for row in rows]
    vectorizer = TfidfVectorizer(analyzer=features, norm="l2", smooth_idf=True, sublinear_tf=False)
    classifier = LogisticRegression(solver="lbfgs", C=settings.regularization_c, max_iter=settings.max_iterations,
                                    random_state=settings.seed)
    fit_started = perf_counter()
    with threadpool_limits(limits=settings.threads):
        matrix = vectorizer.fit_transform(row.prompt for row in train)
        classifier.fit(matrix, [row.label for row in train])
    fit_seconds = perf_counter() - fit_started
    iterations = int(classifier.n_iter_.max())
    if iterations >= settings.max_iterations:
        raise ManimGPTError("Router optimizer reached the configured iteration limit")
    coefficient_count = int(classifier.coef_.size + classifier.intercept_.size)
    if not np.any(classifier.coef_):
        raise ManimGPTError("Router fitting did not produce any nonzero coefficients")

    dependencies = {key: version(key) for key in ("scikit-learn", "numpy", "scipy", "threadpoolctl")}
    hyperparameters = asdict(settings) | {"solver": "lbfgs", "penalty": "l2", "tf_norm": "l2", "smooth_idf": True}
    payload = {"format": FORMAT, "feature_schema": FEATURE_SCHEMA, "labels": classifier.classes_.tolist(),
               "terms": vectorizer.get_feature_names_out().tolist(), "idf": vectorizer.idf_.tolist(),
               "coefficients": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist(),
               "training_sha256": provenance["splits"]["train"]["sha256"],
               "training_examples": len(train), "iterations": iterations, "configuration": hyperparameters,
               "dependencies": dependencies, "python": platform.python_version()}
    run = run_directory(project, "router")
    weights = run / "prompt-router.json"
    write_json(weights, payload)
    reload_started = perf_counter()
    router = PromptRouter.load(weights)
    reload_seconds = perf_counter() - reload_started
    with threadpool_limits(limits=settings.threads):
        expected = classifier.predict_proba(vectorizer.transform(row.prompt for row in all_examples))
    observed = np.asarray([list(router.predict(row.prompt)[0].values()) for row in all_examples])
    maximum_error = float(np.max(np.abs(expected - observed)))
    order_matches = np.array_equal(np.argsort(-expected, axis=1, kind="stable")[:, :2],
                                   np.argsort(-observed, axis=1, kind="stable")[:, :2])
    if maximum_error > 1e-12 or not order_matches:
        raise ManimGPTError(f"Reloaded router disagrees with fitted classifier; see {weights}")

    metrics, predictions = {}, {}
    for name, rows in splits.items():
        metrics[name], predictions[name] = compare_routes(rows, router, settings.seed, settings.random_trials)
    with weights.open("rb") as stream:
        weights_hash = file_digest(stream, "sha256").hexdigest()
    report = {"scope": "supervised prompt classification", "data": provenance, "configuration": hyperparameters,
              "dependencies": dependencies, "python": platform.python_version(), "artifact": str(weights),
              "artifact_sha256": weights_hash, "artifact_bytes": weights.stat().st_size,
              "features": len(payload["terms"]), "learned_parameters": coefficient_count, "optimizer_iterations": iterations,
              "reload_check": {"prompts": len(all_examples), "max_absolute_probability_error": maximum_error,
                               "tolerance": 1e-12, "top2_order_matches": bool(order_matches)},
              "fit_seconds": fit_seconds, "load_seconds": reload_seconds,
              "latency": measure_routing_latency(splits["challenge"], router, settings.seed), "metrics": metrics,
              "memory_policy": asdict(policy), "before_imports": before_imports, "after_imports": after_imports,
              "before_publish": snapshot(), "total_seconds": perf_counter() - started}
    write_text(run / "routing-examples.jsonl", jsonl(all_examples))
    write_json(run / "predictions.json", predictions)
    write_json(run / "report.json", report)
    if output != weights:
        write_text(output, weights.read_text(encoding="utf-8"))
    return {"report": str(run / "report.json"), "weights": str(output), "artifact_sha256": weights_hash,
            "training_prompts": len(train), "optimizer_iterations": iterations,
            "test_top1_accuracy": metrics["test"]["learned"]["top1_accuracy"],
            "challenge_top1_accuracy": metrics["challenge"]["learned"]["top1_accuracy"]}
