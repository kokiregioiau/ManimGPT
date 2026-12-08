"""Aggregate paired runner artifacts and prepare a blinded human review sample."""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath

from manimgpt.config import ManimGPTError, write_json
from manimgpt.evaluation.storyboard_benchmark import BENCHMARK_SUITE, COMPARISON_CONDITIONS
from manimgpt.evaluation.suite import read_suite


MATH_FINDINGS = {"math_label", "math_endpoint"}


def sha_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def collect(project, artifacts):
    suite, digest = read_suite(project / "benchmarks" / BENCHMARK_SUITE)
    families = {case["id"]: case["family"] for case in suite["cases"]}
    rows, runs = {}, {}
    for path in sorted(artifacts.rglob("comparison.json")):
        report = json.loads(path.read_bytes())
        manifest = report["manifest"]
        family = manifest["family"]
        if manifest["suite_sha256"] != digest or family in runs:
            raise ManimGPTError("Expected one result artifact per family from the frozen suite.")
        runs[family] = manifest | {"render_run_id": report["render_run_id"]}
        for row in report["rows"]:
            key = row["id"], row["condition"]
            if (families.get(row["id"]) != family or row["condition"] not in COMPARISON_CONDITIONS
                    or key in rows):
                raise ManimGPTError(f"Unexpected or duplicate trial {key}.")
            rows[key] = row | {"artifact_root": str(path.parent.parent)}
    provenance = {(run["github_run_id"], run["git_sha"], run["model"]["sha256"],
                   json.dumps(run["settings"], sort_keys=True)) for run in runs.values()}
    if len(provenance) > 1:
        raise ManimGPTError("Use shards from the same paired generation run and configuration.")
    missing = [(case, condition) for case in families for condition in COMPARISON_CONDITIONS
               if (case, condition) not in rows]
    return suite, runs, rows, missing


def read_reviews(csv_file, key_file):
    if csv_file is None:
        return {}
    if key_file is None:
        raise ManimGPTError("Review scores require the matching blind review key.")
    assignments = json.loads(key_file.read_bytes())
    reviews = {}
    with csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            if not any(entry[field] for field in ("math_correct", "teaching_clarity", "serious_defect")):
                continue
            assignment = assignments[entry["clip"]]
            digest = assignment["video_sha256"]
            if entry["video_sha256"] != digest:
                raise ManimGPTError("A review score refers to a different video.")
            answer = {"yes": True, "no": False, "": None}
            if entry["math_correct"] not in answer or entry["serious_defect"] not in answer:
                raise ManimGPTError("Use yes, no or blank for math_correct and serious_defect.")
            clarity = int(entry["teaching_clarity"]) if entry["teaching_clarity"] else None
            if clarity is not None and not 1 <= clarity <= 5:
                raise ManimGPTError("Teaching clarity must be between 1 and 5.")
            key = assignment["case"], digest
            if key in reviews:
                raise ManimGPTError("A clip has duplicate review scores.")
            reviews[key] = {"math_correct": answer[entry["math_correct"]],
                            "serious_defect": answer[entry["serious_defect"]], "teaching_clarity": clarity}
    return reviews


def combined_verdict(measured, reviewed):
    if measured is not None and reviewed is not None and measured != reviewed:
        return None
    return measured if measured is not None else reviewed


def direct_seconds(row):
    return (row.get("elapsed_seconds") or 0) + (row.get("render_seconds") or 0)


def runner_timing(runs, rows, root):
    ids = {str(value) for run in runs.values() for value in (run["github_run_id"], run["render_run_id"])}
    jobs = []
    for run in ids:
        report = json.loads((root / f"jobs-{run}.json").read_text(encoding="utf-8-sig"))
        for job in report["jobs"]:
            if str(job["run_id"]) != run or job["status"] != "completed":
                raise ManimGPTError("Expected final job records from the paired runs.")
            if job["conclusion"] == "skipped":
                continue
            steps = {step["name"]: (datetime.fromisoformat(step["completed_at"])
                                  - datetime.fromisoformat(step["started_at"])).total_seconds()
                     for step in job["steps"] if step["started_at"] and step["completed_at"]}
            started = datetime.fromisoformat(job["started_at"])
            jobs.append({"run": run, "name": job["name"], "steps": steps,
                         "queue_seconds": (started - datetime.fromisoformat(job["created_at"])).total_seconds(),
                         "runner_seconds": (datetime.fromisoformat(job["completed_at"]) - started).total_seconds()})
    runner_seconds = sum(job["runner_seconds"] for job in jobs)
    distinct = sum(direct_seconds(row) for (_, condition), row in rows.items() if condition != "storyboard-repair")
    distinct += sum(max(0, (row.get("render_seconds") or 0) - (rows[(case, "storyboard")].get("render_seconds") or 0))
                    for (case, condition), row in rows.items() if condition == "storyboard-repair")
    if distinct > runner_seconds:
        raise ManimGPTError("Measured trial times exceed the supplied runner job times.")
    return {"jobs": sorted(jobs, key=lambda job: (job["run"], job["name"])), "runner_seconds": runner_seconds,
            "distinct_trial_seconds": distinct, "shared_seconds": runner_seconds - distinct}


def metrics(suite, rows, reviews, overhead=None):
    results = {}
    for condition in COMPARISON_CONDITIONS:
        group = [row for (_, treatment), row in rows.items() if treatment == condition]
        judged = [reviews.get((row["id"], row.get("video_sha256"))) for row in group]
        measured_issues = [True if set(row.get("serious_defects", ())) - MATH_FINDINGS
                           else False if row.get("coverage") == "checked" else None for row in group]
        math = [combined_verdict(row.get("math_correct"), (review or {}).get("math_correct"))
                for row, review in zip(group, judged)]
        visual = [combined_verdict(defect, (review or {}).get("serious_defect"))
                  for defect, review in zip(measured_issues, judged)]
        passed = [row["status"] == "rendered" and right is True and defect is False
                  for row, right, defect in zip(group, math, visual)]
        accepted = sum(passed)
        input_tokens = sum(row.get("input_tokens") or 0 for row in group)
        output_tokens = sum(row.get("output_tokens") or 0 for row in group)
        tokens = input_tokens + output_tokens
        unknown = sum(row.get("output_tokens") is None and row.get("elapsed_seconds") is not None for row in group)
        seconds = sum(direct_seconds(row) for row in group)
        total = seconds + overhead[condition] if overhead is not None else None
        clear = [review["teaching_clarity"] for review in judged
                 if review is not None and review["teaching_clarity"] is not None]
        memory = [row[key] for row in group for key in ("peak_inference_bytes", "peak_render_bytes")
                  if row.get(key) is not None]
        accepted_memory = [row[key] for row, passed_trial in zip(group, passed) if passed_trial
                           for key in ("peak_inference_bytes", "peak_render_bytes") if row.get(key) is not None]
        results[condition] = {
            "planned": len(suite["cases"]), "collected": len(group),
            "statuses": dict(Counter(row["status"] for row in group)),
            "first_pass_renders": sum(bool(row.get("first_pass")) for row in group),
            "final_renders": sum(row["status"] == "rendered" for row in group),
            "math_correct": sum(value is True for value in math), "math_scored": sum(value is not None for value in math),
            "serious_defects": sum(value is True for value in visual),
            "visual_scored": sum(value is not None for value in visual),
            "measured_serious_defects": sum(value is True for value in measured_issues),
            "disagreements": sum((right is None and row.get("math_correct") is not None)
                                 or (defect is None and measure is not None)
                                 for right, row, defect, measure in zip(math, group, visual, measured_issues)),
            "acceptable_with_available_evidence": accepted,
            "teaching_review_count": len(clear), "teaching_clarity_mean": sum(clear) / len(clear) if clear else None,
            "known_input_tokens": input_tokens, "known_output_tokens": output_tokens, "known_tokens": tokens,
            "trials_with_unknown_output_tokens": unknown,
            "tokens_per_accepted": tokens / accepted if accepted and not unknown else None,
            "measured_request_and_render_seconds": seconds,
            "runner_seconds_including_allocated_overhead": total,
            "runner_seconds_per_accepted": total / accepted if accepted and total is not None else None,
            "peak_tracked_process_mib": max(memory) / 2**20 if memory else None,
            "peak_tracked_process_mib_on_accepted_trials": max(accepted_memory) / 2**20 if accepted_memory else None,
        }
    return results


def artifact_video(row):
    relative = PurePosixPath(row["video"])
    trial = f"{row['id']}/{row['condition']}"
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("runs",):
        raise ManimGPTError(f"Invalid artifact video path for {trial}.")
    root = Path(row["artifact_root"]).resolve()
    path = root.joinpath(*relative.parts[1:]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha_file(path) != row["video_sha256"]:
        raise ManimGPTError(f"Missing or altered video for {trial}.")
    return path


def verify_videos(rows):
    from manimgpt.manim.frame_evidence import decode_metadata

    by_digest, by_condition = {}, Counter()
    for row in rows.values():
        if row["status"] != "rendered":
            continue
        path = artifact_video(row)
        digest = row["video_sha256"]
        if digest not in by_digest:
            video = decode_metadata(path)
            if (video["width"], video["height"], video["fps"]) != (640, 360, 12):
                raise ManimGPTError(f"The layout video has an unexpected profile: {path}.")
            by_digest[digest] = video
        by_condition[row["condition"]] += 1
    return {"by_sha256": by_digest, "playable_cases_by_condition": dict(by_condition),
            "unique_videos": len(by_digest)}


def make_blind_sample(suite, rows, destination):
    destination.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    seen = set()
    case_index = {case["id"]: case for case in suite["cases"]}
    for (case_id, condition), row in sorted(rows.items()):
        digest = row.get("video_sha256")
        if row["status"] != "rendered" or not digest or (case_id, digest) in seen:
            continue
        path = artifact_video(row)
        seen.add((case_id, digest))
        groups[case_id].append((path, digest, condition))
    # One matched pair per family where available. A single clip does not
    # stand in for a pair when the other condition failed.
    chosen, chosen_families = [], set()
    for case_id, clips in groups.items():
        family = case_index[case_id]["family"]
        if len(clips) >= 2 and family not in chosen_families:
            chosen_families.add(family)
            compiled = next((clip for clip in clips if clip[2].startswith("storyboard")), None)
            python = next((clip for clip in clips if not clip[2].startswith("storyboard")), None)
            pair = (compiled, python) if compiled and python else clips[:2]
            chosen.extend((case_id, clip) for clip in pair)
    key = {}
    sheet = destination / "ratings.csv"
    sample = sorted(chosen, key=lambda item: sha256((item[0] + item[1][1]).encode()).hexdigest())
    with sheet.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("clip", "video_sha256", "prompt", "math_correct", "serious_defect", "teaching_clarity", "notes"))
        for index, (case_id, (path, digest, condition)) in enumerate(sample, start=1):
            name = f"clip-{index:02}"
            shutil.copyfile(path, destination / f"{name}.mp4")
            key[name] = {"case": case_id, "condition": condition, "video_sha256": digest}
            writer.writerow((name, digest, case_index[case_id]["prompt"], "", "", "", ""))
    (destination / "review.md").write_text(
        "# Blind animation review\n\nWatch each full clip before scoring it. Use yes or no for math correctness and "
        "serious visual defects. Score teaching clarity from 1 (hard to follow) to 5 (easy to follow with a clear "
        "explanation). Use notes for the timestamp and reason. Leave an uncertain score blank.\n",
        encoding="utf-8",
    )
    write_json(destination.with_name(destination.name + "-key.json"), key)
    return len(sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--review-key", type=Path)
    parser.add_argument("--blind-sample", type=Path)
    parser.add_argument("--overhead", type=Path, help="JSON with seconds of measured overhead by condition")
    parser.add_argument("--job-metadata", type=Path, help="Directory of GitHub API jobs-<run-id>.json results")
    parser.add_argument("--verify-videos", action="store_true", help="Verify the hash and decode each playable MP4")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    suite, runs, rows, missing = collect(project, args.artifacts)
    overhead = json.loads(args.overhead.read_bytes()) if args.overhead else None
    timing = runner_timing(runs, rows, args.job_metadata) if args.job_metadata is not None else None
    if timing is not None and overhead is None:
        overhead = dict.fromkeys(COMPARISON_CONDITIONS, timing["shared_seconds"] / len(COMPARISON_CONDITIONS))
    reviews = read_reviews(args.reviews, args.review_key)
    supported = {case for (case, condition), row in rows.items()
                 if condition == "storyboard" and row["status"] != "unsupported"}
    report = {"runs": runs, "missing_trials": missing,
              "conditions": metrics(suite, rows, reviews, overhead), "github_job_timing": timing,
              "allocated_overhead_seconds": overhead,
              "compiler_covered_cases": sorted(supported),
              "matched_compiler_coverage": metrics({"cases": supported},
                  {key: row for key, row in rows.items() if key[0] in supported}, reviews)}
    if args.blind_sample:
        report["blind_review_candidates"] = make_blind_sample(suite, rows, args.blind_sample)
    if args.verify_videos:
        report["video_verification"] = verify_videos(rows)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
