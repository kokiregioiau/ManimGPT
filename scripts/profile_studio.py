"""Record warm-cache Studio costs without starting an inference backend."""

import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import psutil

from manimgpt.config import write_json
from manimgpt.evaluation.benchmark import run_directory
from manimgpt.evaluation.verified_fixtures import FIXTURES
from manimgpt.studio import generate_scene
from manimgpt.ui.server import Job, Jobs, _tail


def time_ms(action, repeats):
    values = []
    for _ in range(repeats):
        start = perf_counter_ns()
        action()
        values.append((perf_counter_ns() - start) / 1e6)
    return {"samples": repeats, "median_ms": median(values), "p95_ms": sorted(values)[(95 * repeats + 99) // 100 - 1]}


def main():
    output = run_directory(Path.cwd(), "studio-efficiency")
    with TemporaryDirectory() as folder:
        project = Path(folder)
        log = project / "training.log"
        log.write_bytes((b"0123456789 abcdefghijklmnopqrstu\n" * (1 << 18)))
        tail_bytes = 16384
        jobs = Jobs(project)
        for index in range(20):
            job = Job("train-domain", f"profile-{index}")
            job.state, job.log = "running", log
            jobs.items[job.id] = job

        def old_tail():
            return log.read_bytes()[-tail_bytes:].decode("utf-8", errors="replace").splitlines()[-30:]

        def old_poll():
            return [job.view(include_live_log=False) | {"log_tail": old_tail()} for job in jobs.items.values()]

        assert old_tail() == _tail(log)
        assert all("log_tail" not in row for row in jobs.list())
        poll = {"log_size_bytes": log.stat().st_size, "jobs": 20,
                "previous_log_bytes_per_poll": 20 * log.stat().st_size, "current_live_log_bytes_per_poll": 0,
                "detail_read_limit_bytes": tail_bytes, "previous": time_ms(old_poll, 25),
                "current": time_ms(jobs.list, 25)}
        scenes = {}
        with patch("manimgpt.studio.load_backend", side_effect=AssertionError("unexpected backend startup")) as backend:
            for name, prompt in FIXTURES.items():
                def generate():
                    result = generate_scene(project, prompt, variant="improved")
                    assert result["passed"] and result["model"] is None and result["source_sha256"]
                scenes[name] = time_ms(generate, 20)
        assert backend.call_count == 0
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "logical_cores": psutil.cpu_count(), "total_physical_bytes": psutil.virtual_memory().total,
              "scope": "In-process methods with synthetic cached logs; compiler timing includes per-scene artifact writes",
              "dashboard": poll, "route": {"samples": 100, "inference_backend_starts": backend.call_count, "fixtures": scenes},
              "idle_state_poll": {"visible_previous_interval_ms": 1000, "visible_current_interval_ms": 3000,
                                  "hidden_current": "paused", "active_interval_ms": 1000}}
    path = output / "report.json"
    write_json(path, report)
    print(json.dumps({"report": str(path), **report}, indent=2))


if __name__ == "__main__":
    main()
