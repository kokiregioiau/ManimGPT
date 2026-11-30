# ManimGPT research and operations

ManimGPT is an independent Windows CPU project for generating Manim Community Edition source and measuring small code models. The generation baseline uses the original pretrained weights. The project includes a versioned scene corpus, controlled rendering for trusted fixtures, a frozen ManimBench-Lite suite, and a trained prompt classifier. SAEN is the proposed sparse adapter architecture.

See the [workspace audit and missions](recheck-and-missions.md) for the earlier project review.

**Verified scene mode** checks a supported mathematical request, builds a scene plan, and emits Manim Python for review. In Studio, select **Verified**. From PowerShell, run:

~~~powershell
uv run --offline --no-sync manimgpt generate 'Reflect point (2, 3) across the x-axis.' --variant verified
~~~

Verified supports power graphs and derivatives, point reflections, differences of squares, and integer increments. It asks for a missing input or declines requests outside the catalog. It runs without model weights. See [Verified scene mode and evaluation](verified-scenes.md) for supported request forms, evidence, and benchmark commands.

For an existing animation, select **Recode** and paste a standalone Manim scene, or select **Recode this scene** on a saved draft. Apply supported compatibility fixes, edit the source directly, or ask the local model to rewrite selected lines. Review **Changes** and approve the source before rendering at preview quality or 720p. See [Recoding and rendering scenes](recode.md).

For custom scenes, Studio's **Standard budget** gives the model 4,096 context tokens and up to 1,536 output tokens. **Long budget** raises those ceilings to 8,192 and 3,072. Studio fits the output allowance to the tokenized request and displays the actual prompt and output counts. Improved generation penalizes long repeated code sequences. If a Standard draft reaches its limit, select **Retry with Long budget**. The CLI accepts `--budget long` for generation and selected rewrites.

**Manim techniques** gives the local model topic-specific Community Edition guidance. The checked scene library also supports secant limits, 2 by 2 grid transformations, and Riemann sums. See the [reference study and scene examples](manim-knowledge.md).

**Composed preview** combines a secant-to-tangent animation and a Riemann sum on one graph. It saves a typed plan and checked facts alongside editable Python. See the [Composed preview workflow and pilot benchmark](manim-knowledge.md#composed-preview).

## Windows setup

Install Python 3.14 and [uv](https://docs.astral.sh/uv/) or use the versions already on the machine. In the project directory, run the setup commands once with an internet connection. The fetch script verifies the pinned llama.cpp archive and official Qwen files against SHA-256 before installing them. The default uses the compact Q2_K weights for 8 GB Windows machines.

```powershell
uv sync --locked --python 3.14 --link-mode copy
uv run --locked python scripts/fetch.py
# Optional models. Studio runs one model at a time.
uv run --locked python scripts/fetch.py coder-0.5b
uv run --locked python scripts/fetch.py coder-1.5b
uv run --locked python scripts/fetch.py coder-3b-q3
uv run --locked python scripts/fetch.py coder-3b
# Pinned renderer and symbolic verifier for Phase 2.
uv sync --locked --extra manim --extra dataset --link-mode copy
```

Sources for the pinned artifacts are the [llama.cpp Windows CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b12436), the [official 0.5B GGUF revision](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f), the [official 1.5B GGUF revision](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361), and the [official 3B GGUF revision](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/tree/f74adce6aa16316c625447af059dbebe4983757c).

The Qwen2.5-Coder-3B Instruct options are `coder-3b` (2.10 GB Q4_K_M), `coder-3b-q3` (1.72 GB Q3_K_M), and `coder-3b-q2` (1.38 GB Q2_K). All three use an 8-bit KV cache to reduce RAM usage and are distributed under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/blob/f74adce6aa16316c625447af059dbebe4983757c/LICENSE).

## Offline commands

Run from the project directory. The installed `manimgpt` command uses that directory for configs and artifacts. Use `manimgpt --project <path>` when calling it from another directory.

```powershell
uv run --offline --no-sync manimgpt doctor
uv run --offline --no-sync manimgpt models list
uv run --offline --no-sync manimgpt models benchmark --model coder-0.5b
uv run --offline --no-sync manimgpt generate 'Write a short Manim scene named CircleScene. Import Scene, Circle, and Create from manim. In construct, animate drawing a circle using self.play(Create(Circle())).' --output runs/circle.py
uv run --offline --no-sync manimgpt check runs/circle.py
uv run --offline --no-sync manimgpt benchmark inspect
uv run --offline --no-sync manimgpt benchmark run --model coder-0.5b --variant baseline
```

## Local UI

```powershell
uv run --offline --no-sync manimgpt ui              # opens the browser
uv run --offline --no-sync manimgpt ui --no-browser # prints the URL only
```

The Studio and Control Room run from a standard-library HTTP server bound to `127.0.0.1`, with no external scripts, fonts or network calls. Each launch prints a URL with a fresh session token. The API refuses requests without that token, from another Host or Origin, or with non-JSON bodies. Studio streams `generate` output, shows the raw reply, extracted source, static checks, timing and an informational router preview. It renders trusted fixtures directly. Control Room reads the real `runs/` reports: live RAM and lock state, run timelines and memory traces, admission budgets, artifacts with on-demand SHA-256, adapter provenance, the held-out comparison and the dataset splits. Train runs the same memory preflight the supervisor uses, then launches `manimgpt train domain` or `train adapter --dry-run` as a child CLI process. Combine / Compare runs the `train compare` provenance checks before it starts. One heavy job runs at a time. Closing the server cancels in-process generation, but training started from the UI keeps running.

`generate` saves the original model output, an extracted source candidate when possible, and timing and diagnostic JSON under `runs/`. It exits nonzero when the candidate lacks valid Python or a recognizable Manim scene declaration, or when generation reaches its token budget. The reply and finish reason remain available for review. `check` parses and compiles source in memory and looks for a Manim import and a direct Manim scene subclass with a `construct` method. These are structural checks. Manim runtime imports, rendering, mathematical correctness, and visual quality require separate evidence.

Rendering is local by default. Select **Cloud visual review** during render approval, or explicitly pass `--vision-review` from the CLI, to send sampled frames, the scene request and saved review corrections to the configured MiniMax vision service. The reviewer reports visible defects with timestamps. The video remains available if cloud review fails. Set `MINIMAX_API_KEY` in the local `.env` or set `key_file` in `configs/vision-critic.local.yaml`. Adjust sampling defaults in [`configs/vision-critic.yaml`](../configs/vision-critic.yaml).

## Scene corpus and evaluation

```powershell
uv run --offline --no-sync manimgpt dataset validate
uv run --offline --no-sync manimgpt dataset render number-line-opposites-2
uv run --offline --no-sync manimgpt dataset build
uv run --offline --no-sync python -m unittest discover -s tests -v
```

The original corpus contains 128 examples from 32 developer-authored constructions. All eight task families occur in each split. Every construction and its four variations stay together. `dataset build` publishes checksummed JSONL splits under `datasets/manim-v1/` after static validation, declared SymPy checks, and trusted rendering pass. The rendered clips, captured logs, and measurements go under `runs/`. Repair rows include their original broken source and verified error signature. SymPy checks cover the declared expressions using exact polynomial arithmetic, derivatives, definite integrals, and substitution. Geometry, pedagogy, and visual adherence still require review.

The default ManimBench-Lite v1 suite has 35 distinct tasks in five families and comes with review criteria and a frozen checksum. Only the task prompts go to the model. Use `--cases benchmarks/smoke-v1.json` for the original five-case development benchmark. Both suites keep generated code as source for static evaluation.

## Prompt router

```powershell
uv sync --locked --extra manim --extra dataset --extra router --link-mode copy
uv run --offline --no-sync manimgpt train router
uv run --offline --no-sync manimgpt experts list
uv run --offline --no-sync manimgpt experts route 'Shade the area under the curve and annotate the integral.' --top-k 2
```

`train router` fits TF-IDF and logistic regression on CPU, verifies the reloaded coefficients, and publishes `adapters/prompt-router.json`. `experts route` reads this JSON and ranks one or two of eight proposed adapter targets. Routing works with the core Python dependencies after the artifact is present. `known_terms` is the count of distinct fitted input features. At zero, the ranking comes from classifier intercepts alone. Scores are uncalibrated class probabilities. See the [routing evaluation](phase-3.md) for comparisons with keyword rules and uniform random selection.

## CPU LoRA gate and sparse-routing reference

These commands use the separate Python 3.12 research environment under `experiments/cpu/`. The CLI launches each PyTorch worker as a supervised child under the shared heavy-work lock and the memory guard.

```powershell
uv run --locked python scripts/fetch.py --training
uv sync --project experiments/cpu --locked --extra pretrained --link-mode copy
uv run --offline --no-sync manimgpt train adapter --dry-run
uv run --offline --no-sync manimgpt train adapter --dry-run --pipeline-check
uv run --offline --no-sync manimgpt train adapter --dry-run --pipeline-check --streamed
uv run --offline --no-sync manimgpt train adapter --dry-run --streamed
uv run --offline --no-sync manimgpt train domain --pipeline-check
uv run --offline --no-sync manimgpt train domain
uv run --offline --no-sync manimgpt train domain --expert geometry
uv run --offline --no-sync manimgpt train domain --expert mixed-control
uv run --offline --no-sync manimgpt train compare --adapters runs/<calculus-run> runs/<geometry-run> --control runs/<control-run>
uv run --offline --no-sync manimgpt train reference
```

`train compare` refuses to combine adapters unless they share the pinned backbone files and revision, the dataset hashes, and the adapter configuration, and come from distinct experts with disjoint training constructions. It then compares the backbone, each adapter, a fixed mix, and Phase 3 learned and rules prompt routing on the 64 held-out rows.

`train domain` trains one Phase 5 domain adapter, the `domain_expert` in `configs/training.yaml`, through the streamed path. It streams every row through the frozen prefix once, trains only the target block from that cache, reports backbone and adapter held-out loss per expert, and reloads the adapter in a fresh worker.

`--streamed` computes the same update exactly without admitting the full model. It reads the frozen blocks before the first LoRA target one at a time, keeps the target block, final norm and tied head resident, and computes the loss in vocabulary chunks. With `--pipeline-check`, it also repeats the step on the full PEFT model and requires agreement within declared tolerances.

`train adapter --dry-run` verifies the pinned Qwen2.5-Coder-0.5B safetensors snapshot and runs per-stage memory admission from the checkpoint header, trying FP32 first. If FP32 is blocked, it runs a real-weight BF16 block probe and then BF16 admission. Only an admitted gate goes on to one optimizer step and a reload in a fresh worker. It exits 0 when passed, 1 when failed, and 2 when blocked at memory admission. `--pipeline-check` runs the same workers on a random tiny Qwen2 with the pinned tokenizer. `train reference` is a synthetic PyTorch reference for independently trained low-rank experts with token- and prompt-level Top-K dispatch. See [Phases 4–5](phase-4-5.md) for the measured status.

## Runtime and execution boundary

The application starts a local `llama-server` child with CPU-only memory mapping, an ephemeral authenticated loopback endpoint, one inference slot, and the GGUF's embedded chat template. Use the fetch script to download inference assets. Benchmark configurations run sequentially and clear prompt caching for each task. See `configs/` for the model hashes, context and decoding budgets, timeouts, and memory policy.

The default policy prefers 1,024 MiB of available physical RAM. It warns below that reserve, refuses new work below 512 MiB, and stops the backend after two seconds below that floor or immediately below 256 MiB. CPU weight repacking is disabled by default because of its measured initialization cost. The CLI records available physical RAM, process working sets, initialization and request peaks, swap usage, and backend-reported KV buffer allocation in `session.json`. Windows swap-in and swap-out counters are unavailable through `psutil`. File-backed pages can be reclaimed by Windows and process working sets may count shared pages. Use the system availability and process measurements together.

The fixture renderer resolves IDs against the bundled developer-authored corpus. The Windows worker starts in a temporary directory and uses a Job Object for a one-process limit, a memory-commit cap, CPU time, and cleanup. It shares the single heavy-worker lock with inference and uses the configurable physical-RAM guard and wall timeout. The worker runs with the current user's filesystem and network permissions. The CLI and Studio require explicit approval to render generated scenes. Studio requires a source review acknowledgement and the scene class. The CLI requires the class and approved hash. The renderer re-reads `scene.py`, checks the approved SHA-256 and scene class, and renders it once in the worker under the lock and RAM guard (`runs/render-*`). Studio approval lasts for that hash and browser session. The Job Object limits resources, so only approve code you trust.

## Experiments

- **Implemented** Windows diagnostics, local Qwen2.5-Coder inference, source checking, original scene corpus, trusted-fixture rendering, ManimBench-Lite, and a CPU-trained prompt classifier. See [Phases 0–1](phase-0-1.md), [Phase 2](phase-2.md), and [Phase 3](phase-3.md).
- **Measured** The full-model [one-step CPU LoRA gate](cpu-lora-plan.md) is blocked at memory admission on this 8 GB machine in both FP32 and BF16. The exact layer-streamed FP32 gate passed on the pretrained weights: one optimizer step, a PEFT-format save, and a bit-exact fresh reload. The streamed fit matches the full PEFT model on a random pipeline model within FP32 tolerances. Pretrained calculus and geometry adapters lowered held-out teacher-forced loss on all 16 held-out constructions. A held-out comparison of single adapters, a fixed mix, and Phase 3 learned and rules prompt routing found no clear routing gain over the fixed mix. A style-control adapter, trained on one row per expert with the same budget, matched or beat every routed combination, and the geometry adapter lost to it on geometry rows. The test was rerun with 16× larger adapters (`--profile wide`: all seven projections of block 23, rank 8). The domain adapters then specialized and overfit, and the wide style control beat them on every one of their own held-out constructions and every routed combination by 0.39–0.77 nats per token. Domain routing is rejected for this corpus; training-data diversity is what helped. A generation-level run of the rank-4 adapters on llama.cpp found no measurable effect of any condition. Every condition wrote a statically valid scene for at most 4 of 64 held-out prompts, because in the training message format the model answers the math in prose. `manimgpt adapters gguf` converts adapters with the pinned llama.cpp b12436 converter and verifies them tensor-exact. On the same base weights, llama.cpp's per-request LoRA scaling and two-adapter mixing match PyTorch. The pinned Q4_K_M deployment GGUF, however, is Qwen's AWQ conversion with rescaled norms, so the provenance gate refuses it for these adapters. On bases built from the training checkpoint, the adapters pass every declared check: an F16 conversion, and a 398 MB Q4_K_M produced from it by `llama-quantize` (`--base converted` / `--base quantized`). The synthetic sparse-routing reference passed with mixed routing results. See [Phases 4–5](phase-4-5.md).
- **Research proposals** Qwen3.5-0.8B compatibility, pretrained domain adapters, routing between them, GGUF adapter deployment, and adapter cache experiments. These have no measured pretrained results.
