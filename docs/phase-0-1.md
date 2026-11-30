# ManimGPT Phase 0 and Phase 1 results

Measured on 16 November 2026 on the project laptop. The runnable baseline and the staged research plan cover the first two phases of the brief.

## Phase 0 · Hardware and runtime

Windows 11 Home Single Language reported an Intel Core i5-1155G7 with 4 physical cores and 8 logical processors, Intel Iris Xe graphics, and 8,362,713,088 bytes of visible physical memory (7.79 GiB). Windows reported SSE4.2, AVX, AVX2 and AVX-512F. The workspace is on the 512,110,190,592-byte NVMe 511BS0512HB drive. The saved diagnostic measured 82.98 GiB free on the volume and 875 MiB of available RAM at startup. [Hardware JSON](../runs/hardware.json)

The runtime check used CPython 3.14.4, Manim Community 0.21.0, and the official llama.cpp Windows x64 CPU build b12436 (`1d2e880ba`). `doctor` returned 0, faulted in all 4,096 pages of a 16 MiB allocation, and recorded a 53.73 MiB peak client working set. The first locked Manim environment installation encountered Windows hardlink error 396. Repeating `uv sync` with `--link-mode copy` installed all packages. The fetch script was checked against both local model hashes, a fresh backend archive, and a fresh 1 MiB range from the upstream 0.5B file.

## Phase 1 · Local model behavior

The first real 0.5B text request returned `Ready` with 2 reported generated tokens and a 487 MiB backend peak. This was a two-token smoke request. Use the longer scene prompts below for throughput comparisons. [First text run](../runs/inference-ha8ypk52/session.json)

The initial 1.5B startup reached a sampled 1,626 MiB backend working set and hit the 512 MiB sustained-pressure guard. A second attempt reached the server but was refused at request admission with 431 MiB available. With more free RAM the same repacking configuration completed ten requests. Its log reported a 596.53 MiB `CPU_REPACK` weight buffer, and Windows sampled a 1,640 MiB generation working set. Disabling repacking allowed a successful 1.5B text request at 1,039 MiB peak backend working set. The updated policy also adds a 256 MiB emergency stop. [First 1.5B abort](../runs/inference-8ryy5wn1/session.json), [Repacking benchmark](../runs/bench-2o00sw7s/coder-1.5b/session.json), [Successful text retry](../runs/inference-ib_qur4h/session.json)

The final default uses one CPU inference slot, four CPU threads, 1,024 context tokens, a 320-token generation budget, seed 42, greedy decoding, the embedded GGUF chat template, and memory mapping with repacking disabled. The official SHA-256 hashes and revisions are pinned in [`configs/models.yaml`](../configs/models.yaml). The 0.5B GGUF is 491,400,064 bytes (468.64 MiB). The 1.5B GGUF is 1,117,320,768 bytes (1,065.56 MiB). This phase produced no adapter files.

The 0.5B emitted a complete `CircleScene` using `self.play(Create(Circle()))`. `generate` and `check` each exited 0. Manual source review confirmed the requested circle animation. Both models emitted syntactically valid code for `Animate y = x^2` that failed source review. The 0.5B used an undefined `Symbol` and passed an expression instead of a callable. The 1.5B transformed a square into a circle and displayed the equation as text. Generated scenes were kept as source artifacts for review. [Circle source](../runs/circle.py), [0.5B parabola attempt](../runs/generate-qleyga26/scene.py), [1.5B parabola attempt](../runs/generate-wvgmwetu/scene.py)

### ManimBench-Lite smoke v1

Five developer-authored prompts cover algebra, geometry, calculus, Manim API use, and code repair. The baseline sends only the user message. The improved variant adds a Manim-specific system instruction. The suite records the exact messages and prompt-file hash. The improved instruction was revised during early smoke testing, so these cases are development diagnostics. They should stay out of the future independent benchmark and training corpus.

| Model and prompt | Python syntax valid | Manim scene structure | Token-budget stops | Median tokens/s | Median first token | Median request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B baseline | 5/5 | 5/5 | 0 | 50.5 | 0.41 s | 4.54 s |
| 0.5B improved | 4/5 | 4/5 | 1 | 52.6 | 0.67 s | 4.24 s |
| 1.5B baseline | 2/5 | 2/5 | 2 | 24.0 | 0.56 s | 13.85 s |
| 1.5B improved | 5/5 | 5/5 | 0 | 21.6 | 0.94 s | 9.85 s |

All 20 inference requests completed. The syntax column counts successful Python compilation after source extraction. The scene column also requires a recognized direct Manim base and a `construct` method. Token-budget stops can produce a syntactically valid prefix. Time to first token includes template application and tokenization. Request times exclude the one-time per-model startup and model hash verification. No aggregate import, render, math, adherence or visual scores were assigned. For example, the improved 1.5B parabola candidate did contain `lambda x: x**2` but still used the unavailable `ShowCreation` symbol. [Benchmark JSON](../runs/bench-wpc4xwjp/benchmark.json), [Parabola candidate](../runs/bench-wpc4xwjp/coder-1.5b/improved-parabola.py)

| Model | Initialization time | Peak initialization backend | Peak generation backend | Peak generation client + backend | KV buffer | Lowest system RAM available during generation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 0.77 s | 452 MiB | 467 MiB | 491 MiB | 12 MiB | 1,029 MiB |
| 1.5B | 0.86 s | 1,030 MiB | 1,044 MiB | 1,082 MiB | 28 MiB | 496 MiB |

The 1.5B dipped below 512 MiB briefly and completed within the configured two-second grace period. Available physical RAM before and after each model session was 1,753 and 1,734 MiB for 0.5B and 2,015 and 1,758 MiB for 1.5B. The backend working set was zero after both children exited. Peak system-wide RAM usage during generation was 6,946 MiB for 0.5B and 7,479 MiB for 1.5B, including unrelated Windows activity. Windows reported peak system swap usage of 958 and 1,022 MiB during those respective phases. This counter measures system usage. It cannot attribute paging to a specific process. [0.5B session](../runs/bench-wpc4xwjp/coder-0.5b/session.json), [1.5B session](../runs/bench-wpc4xwjp/coder-1.5b/session.json)

## Files and reproduction

- `.gitignore`, `LICENSE`, `pyproject.toml`, `uv.lock`, and `README.md` define the standalone Git workspace and locked setup. Core dependencies are psutil and PyYAML. Manim CE is an optional pinned extra.
- `configs/`, `scripts/fetch.py`, `src/manimgpt/hardware/`, and `src/manimgpt/models/` provide asset verification, hardware diagnostics, guarded CPU inference, and telemetry.
- `src/manimgpt/cli.py`, `src/manimgpt/manim/`, `src/manimgpt/evaluation/`, `benchmarks/smoke-v1.json`, and `tests/test_phase_one.py` provide the CLI, static checks, smoke suite, and regression tests. Models, generated source, and run files remain in ignored local directories.

```powershell
uv sync --locked --python 3.14 --extra manim --link-mode copy
uv run --offline --no-sync python scripts/fetch.py coder-0.5b coder-1.5b  # Verify existing assets
uv run --offline --no-sync manimgpt doctor
uv run --offline --no-sync manimgpt models list
uv run --offline --no-sync manimgpt models benchmark --model coder-0.5b
uv run --offline --no-sync manimgpt models benchmark --model coder-1.5b
uv run --offline --no-sync manimgpt generate 'Animate y = x^2' --model coder-1.5b
uv run --offline --no-sync manimgpt generate 'Write a short Manim scene named CircleScene. Import Scene, Circle, and Create from manim. In construct, animate drawing a circle using self.play(Create(Circle())).' --output runs/circle.py
uv run --offline --no-sync manimgpt check runs/circle.py
uv run --offline --no-sync manimgpt benchmark run --cases benchmarks/smoke-v1.json --model coder-1.5b --model coder-0.5b --variant baseline --variant improved
uv run --offline --no-sync python -m unittest discover -s tests -v
```

Ten regression tests passed and zero failed. The initial locked dependency installation and early 1.5B attempts failed, with successful recovery described above. A later 0.5B smoke retry was also refused after startup with 429 MiB available. Background memory pressure can block either model. The benchmark retained incomplete or invalid candidates as measured outcomes.

The first engineering milestone still needs the trained router and an executed LoRA feasibility gate. Qwen3.5, other quantizations, context-length ablations, adapter routing and cache experiments remain untested. The next step is to create and validate versioned original scene fixtures, add controlled rendering for developer-authored fixtures, and freeze a separate 30–50-task evaluation set. The [CPU LoRA plan](cpu-lora-plan.md) specifies the first gradient step and checkpoint reload experiment after that foundation is in place.
