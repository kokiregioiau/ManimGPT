# ManimGPT Phase 2 · Corpus, validation, and benchmark

Measured on 16 November 2026 on the Windows MateBook with Manim CE 0.21.0 and SymPy 1.14.0.

## Validated corpus

`manim-v1` contains 128 MIT-licensed examples from 32 developer-authored constructions, with four controlled variants per construction. The training split has 64 rows from 16 constructions. Validation and test each have 32 rows from eight constructions. Each split covers all eight task families. The split audit rejects exact instruction and source duplicates, construction overlap, and cross-split AST matches after normalizing numerical constants. Broader semantic similarity was reviewed when authoring the splits. [Recipe source](../src/manimgpt/dataset/recipes.yaml), [Dataset manifest and SHA-256 hashes](../datasets/manim-v1/manifest.json)

| Check | Result |
| --- | ---: |
| Python syntax and expected scene declaration | 128/128 |
| Trusted runtime imports | 128/128 |
| Trusted renders and decoded MP4 files | 128/128 |
| Declared SymPy checks | 96/96 |
| Deliberately broken repair sources with the expected error | 16/16 |
| Regression tests | 18 passed, 0 failed |

The other 32 corpus rows cover animation or repair behavior and carry no symbolic claim. Exact symbolic checks cover the declared algebra, derivatives, integrals, substitutions, and equation checks. Runtime evidence and a sample frame review are recorded separately from those checks. [Validation JSON](../runs/dataset-q8dmj8m_/validation.json), [Sample frames](../runs/dataset-q8dmj8m_/fixture-review.png)

The 32 sequential worker processes took 64.09 seconds in total and produced 529,383 bytes of MP4s. Peak sampled worker working set was 138.74 MiB and peak combined worker and client working set was 216.93 MiB. Peak system-wide physical RAM used was 7,628.35 MiB. Available RAM briefly dipped to 346.95 MiB, above the 256 MiB emergency floor and within the two-second grace period below 512 MiB. Windows exposed its current-user environment to the worker. The process limits and temporary directory are resource and cleanup controls. Automated execution is limited to built-in fixtures, including intentionally broken repair inputs. A command using a model-generated source path was rejected with exit code 1. [Windows Job Object memory limits](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)

## Frozen ManimBench-Lite v1

The 35 held-out tasks span algebra, geometry, calculus, Manim API usage and code repair, seven per family. Construction identifiers are disjoint from the corpus, and the evaluator checks the frozen SHA-256 before inference. Each task has review criteria in the suite file. Those criteria are excluded from model messages. Future training can use the corpus while preserving this benchmark for evaluation. [Task suite](../benchmarks/manimbench-lite-v1.json), [Frozen hash](../benchmarks/manimbench-lite-v1.sha256)

The real 0.5B Q4_K_M run stopped with exit code 1 before its first completion. Physical RAM available fell from about 705 MiB before startup to 288 MiB at the first request, below the 512 MiB minimum. The backend reached a 453 MiB initialization working set and was unloaded. The report contains zero completions and no inference speed or model quality estimate for the frozen suite. All 35 cases passed a separate harness test using a test double to exercise record writing and verify that review text stays out of model messages. Runtime imports, render success, mathematical correctness, adherence and visual quality for generated outputs remain unmeasured. The 0.5B GGUF is 491,400,064 bytes. No adapters were produced. [Benchmark attempt](../runs/bench-llr69i2k/benchmark.json), [Backend telemetry](../runs/bench-llr69i2k/coder-0.5b/session.json)

## Files and reproduction

- `src/manimgpt/dataset/` contains the versioned recipes, schema, grouped split audit, and dataset build and validation logic. `pyproject.toml` and `uv.lock` pin the optional SymPy environment.
- `src/manimgpt/manim/`, `src/manimgpt/hardware/windows_job.py`, `src/manimgpt/models/loader.py`, and `configs/render.yaml` implement the shared inference and rendering lock, Windows resource controls, symbolic checks, and trusted worker.
- `benchmarks/manimbench-lite-v1.*`, `src/manimgpt/evaluation/`, `src/manimgpt/cli.py`, and `tests/test_phase_two.py` add the frozen suite, CLI entry points, reporting, and tests.

```powershell
uv sync --locked --extra manim --extra dataset --link-mode copy
uv run --offline --no-sync manimgpt dataset validate
uv run --offline --no-sync manimgpt dataset render number-line-opposites-2
uv run --offline --no-sync manimgpt dataset build
uv run --offline --no-sync manimgpt benchmark inspect
uv run --offline --no-sync manimgpt benchmark run --model coder-0.5b --variant baseline
uv run --offline --no-sync python -m unittest discover -s tests -v
```

Retry the frozen 0.5B baseline once Windows has enough physical RAM to hold the model and preserve the reserve. Phase 3 starts by labeling the training and validation prompts for expert routing, fitting a CPU TF-IDF and logistic-regression classifier, and checking its saved weights against deterministic and random selection on construction-disjoint prompts.
