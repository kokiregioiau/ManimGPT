"""Held-out contrast between two trained adapters from their saved per-row results (pure Python).

Both runs must be passed `train domain` runs on the same backbone files and dataset version. Their backbone rows must
agree row for row, which shows the cached frozen prefix and evaluation were identical. The comparison is the
construction-level paired bootstrap used elsewhere in the project, on one split. Use the test split when either
adapter selected its epoch on validation.
"""

import json
from pathlib import Path

from manimgpt.config import ManimGPTError, write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.training.adapter_routing import paired_bootstrap

BACKBONE_TOLERANCE = 1e-4


def _load(run: Path) -> dict:
    report = json.loads((run / "report.json").read_bytes())
    if report.get("experiment") != "domain" or report.get("status") != "passed":
        raise ManimGPTError(f"{run} is not a passed `train domain` run")
    fit = next(worker for worker in report["workers"] if worker["operation"] == "domain_fit")["result"]
    rows = json.loads((Path(fit["checkpoint"]).parent / "held-out-rows.json").read_bytes())
    return {"run": str(run), "expert": report["expert"], "report": report, "fit": fit, "rows": rows}


def _summary(per_row: dict, ids: list[str]) -> dict:
    tokens = sum(per_row[row]["tokens"] for row in ids)
    return {"rows": len(ids), "tokens": tokens,
            "loss": sum(per_row[row]["loss"] * per_row[row]["tokens"] for row in ids) / tokens,
            "greedy_accuracy": sum(per_row[row]["correct"] for row in ids) / tokens}


def contrast(project: Path, first: Path, second: Path, split: str, seed: int) -> dict:
    from manimgpt.training.supervise import domain_rows

    a, b = _load(first.resolve()), _load(second.resolve())
    if a["report"]["provenance"]["snapshot_hashes"] != b["report"]["provenance"]["snapshot_hashes"]:
        raise ManimGPTError("The runs used different backbone files")
    if a["report"]["data"]["split_sha256"] != b["report"]["data"]["split_sha256"]:
        raise ManimGPTError("The runs used different dataset versions")
    rows, data = domain_rows(project, a["expert"], seed)
    if data["split_sha256"] != a["report"]["data"]["split_sha256"]:
        raise ManimGPTError("The current dataset differs from the one the runs were trained against")
    held_out = {row["id"]: row for row in rows["validation"] + rows["test"]}
    ids = [row["id"] for row in rows[split]]
    missing = [row for row in ids if row not in a["rows"]["adapter"] or row not in b["rows"]["adapter"]]
    if missing:
        raise ManimGPTError(f"{len(missing)} {split} rows are missing from a run's saved results")
    backbone_error = max(abs(a["rows"]["backbone"][row]["loss"] - b["rows"]["backbone"][row]["loss"]) for row in ids)
    if backbone_error > BACKBONE_TOLERANCE:
        raise ManimGPTError(f"Backbone rows differ by {backbone_error} between the runs; their results are not paired")
    constructions = {row: held_out[row]["construction"] for row in ids}
    first_rows = {row: a["rows"]["adapter"][row] for row in ids}
    second_rows = {row: b["rows"]["adapter"][row] for row in ids}
    backbone = {row: a["rows"]["backbone"][row] for row in ids}
    by_expert = {}
    for row in ids:
        by_expert.setdefault(held_out[row]["expert"], []).append(row)
    label_a, label_b = a["expert"], b["expert"]
    return {
        "split": split, "constructions": len(set(constructions.values())), "rows": len(ids),
        "runs": {label_a: a["run"], label_b: b["run"]},
        "epoch_selection": {label: run["fit"].get("epoch_selection") for label, run in ((label_a, a), (label_b, b))},
        "backbone_max_abs_loss_error_between_runs": backbone_error,
        "summary": {"backbone": _summary(backbone, ids), label_a: _summary(first_rows, ids),
                    label_b: _summary(second_rows, ids)},
        "by_expert": {expert: {"backbone": _summary(backbone, rows_), label_a: _summary(first_rows, rows_),
                               label_b: _summary(second_rows, rows_)} for expert, rows_ in sorted(by_expert.items())},
        "paired_bootstrap": {f"{label_a} - {label_b}": paired_bootstrap(first_rows, second_rows, constructions, seed),
                             f"{label_a} - backbone": paired_bootstrap(first_rows, backbone, constructions, seed),
                             f"{label_b} - backbone": paired_bootstrap(second_rows, backbone, constructions, seed)},
    }


def run_contrast(project: Path, first: Path, second: Path, split: str = "test", seed: int = 42) -> tuple[dict, int]:
    run = run_directory(project, "contrast")
    report = {"status": "failed", "experiment": "adapter-contrast",
              "scope": "teacher-forced held-out loss from saved per-row results; no new inference"}
    try:
        report.update(contrast(project, first, second, split, seed))
        report["status"] = "passed"
    except (ManimGPTError, OSError, KeyError) as exc:
        report["error"] = str(exc)
    write_json(run / "report.json", report)
    result = {"status": report["status"], "report": str(run / "report.json")}
    if "error" in report:
        result["error"] = report["error"]
    return result, 0 if report["status"] == "passed" else 1
