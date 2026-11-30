"""Exercise the supervised fit and reload path using a tiny randomly initialized Qwen2 fixture."""

import json
from pathlib import Path

from manimgpt.training.supervise import run_experiment


if __name__ == "__main__":
    result, exit_code = run_experiment(Path(__file__).resolve().parents[2], "adapter-smoke")
    print(json.dumps(result, indent=2))
    raise SystemExit(exit_code)
