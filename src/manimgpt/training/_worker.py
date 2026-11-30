"""Direct Windows child entry point. The parent attaches controls before releasing stdin.

Each stage writes start, end, or failed events to stages.jsonl so the parent can attribute its memory samples and
report the last completed stage. Exit code 2 means the worker refused a stage at memory admission.
"""

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

ADMISSION_EXIT = 2


def main() -> int:
    if sys.stdin.buffer.read(1) != b"1":
        return 1
    purelib, project_src, request_path = sys.argv[1:]
    sys.path.extend((purelib, project_src))
    from manimgpt.config import ManimGPTError, write_json
    from manimgpt.hardware.monitor import MemoryPolicy, snapshot
    from manimgpt.training.settings import TrainingSettings

    request = json.loads(Path(request_path).read_bytes())
    settings = TrainingSettings(**request["settings"])
    policy = MemoryPolicy(**request["memory_policy"])
    with Path("stages.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        def emit(record):
            log.write(json.dumps(record | {"t": time.time()}) + "\n")

        @contextmanager
        def stage(name, admit_bytes=None):
            start = perf_counter()
            emit({"stage": name, "event": "start", "memory": snapshot()})
            try:
                if admit_bytes is not None:
                    # Stage-specific admission inside the worker, after imports have taken their share of RAM.
                    policy.admit(admit_bytes)
                yield
            except BaseException as exc:
                emit({"stage": name, "event": "failed", "seconds": perf_counter() - start,
                      "error": f"{type(exc).__name__}: {exc}", "memory": snapshot()})
                raise
            emit({"stage": name, "event": "end", "seconds": perf_counter() - start, "memory": snapshot()})

        # Progress events (for example per training step) carry no stage outcome.
        stage.progress = lambda **fields: emit({"event": "progress", **fields})

        try:
            with stage("import_torch"):
                import torch

                if torch.version.cuda is not None:
                    raise RuntimeError("Expected the pinned CPU-only PyTorch build")
                torch.set_num_threads(settings.threads)
                torch.set_num_interop_threads(1)
                torch.manual_seed(settings.seed)
            operation = request["operation"]
            if operation == "reference":
                from manimgpt.training.reference import run_reference

                result = run_reference(settings, stage)
            elif operation == "reference_reload":
                from manimgpt.training.reference import run_reference_reload

                result = run_reference_reload(request, settings, stage)
            elif operation == "build_fixture":
                from manimgpt.training.cpu_feasibility import build_synthetic_qwen2

                result = build_synthetic_qwen2(Path(request["source"]), Path(request["target"]), stage)
            elif operation in {"domain_fit", "domain_reload"}:
                from manimgpt.training.domain import run_domain_worker

                result = run_domain_worker(request, settings, stage)
            elif operation in {"run_converter", "verify_gguf", "gguf_reference"}:
                from manimgpt.training import gguf_worker

                result = {"run_converter": gguf_worker.run_converter, "verify_gguf": gguf_worker.verify_gguf,
                          "gguf_reference": gguf_worker.gguf_reference}[operation](request, settings, stage)
            elif operation == "compare_adapters":
                from manimgpt.training.domain import run_comparison_worker

                result = run_comparison_worker(request, settings, stage)
            elif operation in {"streamed_fit", "streamed_reload"}:
                from manimgpt.training.streamed import run_streamed_worker

                result = run_streamed_worker(request, settings, stage)
            elif operation == "precision_probe":
                from manimgpt.training.cpu_feasibility import run_precision_probe

                result = run_precision_probe(request, settings, stage)
            else:
                from manimgpt.training.cpu_feasibility import run_gate_worker

                result = run_gate_worker(request, settings, stage)
        except ManimGPTError as exc:
            if str(exc).startswith("Memory admission stopped"):
                print(f"worker: {exc}", file=sys.stderr)
                return ADMISSION_EXIT
            raise
        write_json(Path("result.json"), result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
