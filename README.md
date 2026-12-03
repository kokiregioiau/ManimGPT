# ManimGPT

ManimGPT is a local Windows Studio and command-line tool for turning math prompts into editable [Manim Community Edition](https://www.manim.community/) scenes. It runs Qwen2.5-Coder on the CPU, checks the generated Python, and renders approved scenes to preview or 720p MP4. The project includes reproducible benchmarks and CPU adapter experiments.

## Get started on Windows

Install [uv](https://docs.astral.sh/uv/), FFmpeg, and a TeX distribution that provides `latex` and `dvisvgm` on `PATH`. Then run these commands in the checkout from PowerShell.

```powershell
uv sync --locked --python 3.14 --extra manim --extra dataset --link-mode copy
uv run --no-sync python scripts/fetch.py
uv run --no-sync manimgpt doctor
uv run --no-sync manimgpt ui
```

The repository includes the pinned inference models, the pretrained training checkpoint, and the project's trained adapter weights. Large files use Git LFS. A complete LFS checkout downloads about 8.6 GiB and uses most of the GitHub Free plan's included monthly LFS bandwidth. For a code-only checkout, install Git LFS with `git lfs install --skip-smudge`, clone, then pull only the model you need with `git lfs pull --include="models/qwen2.5-coder-3b-instruct-q2_k.gguf"`. The fetch script downloads a pinned Windows CPU build of llama.cpp and verifies SHA-256 checksums. Studio opens in your browser on `127.0.0.1`. Use **Generate** for free-form code, **Verified** for supported math operations with checked operands, or **Recode** to repair an existing scene. Review the Python before approving the render. Studio uses a Windows Job Object to cap runtime and resources, so approved Python still runs with your account's filesystem and network permissions. See [GitHub LFS bandwidth and storage limits](https://docs.github.com/en/billing/concepts/product-billing/git-lfs).

## Scene generation and rendering

| Workflow | What it does |
| --- | --- |
| Generate | Supports editable Manim CE Python with technique hints and static checks. Standard allows 4,096 context tokens and up to 1,536 output tokens. Long allows 8,192 context tokens and up to 3,072 output tokens. |
| Verified | Builds supported scenes without model weights and checks the underlying math. Examples include power functions, derivatives, reflections, and differences of squares. |
| Composed preview | Combines a secant-to-tangent animation and Riemann rectangles on one shared graph, with a typed plan and independently checked facts. |
| Recode | Applies supported compatibility fixes, edits a selected region with the model, and displays the diff before render approval. |
| Render and review | Produces MP4, samples frames, and records visual findings. LaTeX equations use Manim `MathTex`. An optional MiniMax review sends sampled frames outside the workstation only when requested. |

Try a checked scene from PowerShell.

```powershell
uv run --no-sync manimgpt generate 'Reflect point (2, 3) across the x-axis.' --variant verified
uv run --no-sync manimgpt models list
uv run --no-sync manimgpt dataset validate
```

See the [Verified catalog](docs/verified-scenes.md), [Recode guide](docs/recode.md), and [Manim technique references](docs/manim-knowledge.md) for more examples. To enable cloud review, set `MINIMAX_API_KEY` in your local `.env` or point `key_file` in `configs/vision-critic.local.yaml` to your existing credentials file. The default sampling and service settings are in [vision-critic.yaml](configs/vision-critic.yaml).

The portable [ManimGPT readiness study](docs/manimgpt-readiness-study.pdf) summarizes the research evidence and model limits.

## Local models

| Model selector | Weights | Disk size | Use |
| --- | --- | ---: | --- |
| `coder-3b-q2` | Qwen2.5-Coder 3B Q2_K | 1.38 GB | Default for the 8 GB Windows setup |
| `coder-3b-q3` | Qwen2.5-Coder 3B Q3_K_M | 1.72 GB | More weight precision when enough RAM is available |
| `coder-3b` | Qwen2.5-Coder 3B Q4_K_M | 2.10 GB | Highest weight precision of the registered 3B variants |
| `coder-1.5b` | Qwen2.5-Coder 1.5B Q4_K_M | 1.12 GB | Smaller alternative when memory is tight |
| `coder-0.5b` | Qwen2.5-Coder 0.5B Q4_K_M | 0.49 GB | Smallest inference baseline |

All listed inference weights are included in `models/`. After cloning with Git LFS, recreate the 3B Q4 file from its three LFS parts with `uv run --no-sync python scripts/restore_large_models.py`. The 3B profiles use an 8-bit KV cache. Available RAM varies with the desktop workload. ManimGPT preserves a memory reserve and stops a run if the machine reaches its emergency floor. In a local smoke test, Q3 generated a LaTeX rotation-matrix scene that rendered at 720p without source edits. A separate Q2 Long test produced invalid Python, so check and render each generated scene before using it.

## GitHub Actions

**Tests** runs the Python suite on Windows on pushes and pull requests. It installs the locked core and symbolic dependencies.

### Run scenes on a GitHub-hosted runner

Open **Actions → Hosted ManimGPT → Run workflow** on the default branch. The workflow runs on GitHub's standard `windows-2025` CPU runner. It needs no API key and does not use your computer's RAM. [GitHub runner sizes](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).

1. Choose **generate**, enter a scene prompt, and select a model. Start with **`coder-3b` (Q4_K_M)** and the **standard** budget (4,096 context tokens, up to 1,536 output tokens for Python). The **long** budget uses 8,192 context tokens and up to 3,072 output tokens. Select **storyboard** for a checked vector addition or calculus plan, or **python_grounded** for a Python draft with relevant pinned API examples.
2. Download **manim-draft** and review `scene.py`. The job summary lists the generation run ID, scene class, and source SHA-256.
3. Run the workflow again with **render** and enter those three values. Choose **layout** (640×360 at 12 fps) to inspect the scene and its findings. Use **720p** at 24 fps for the final video. **Preview** at 426×240 is also available. The **manim-render** artifact contains the MP4, rendered frames, and diagnostics. Changing the approved source fails the hash check.

Try `Show planar vector addition for u=(2,1) and v=(1,2).` in storyboard mode. With **auto**, the model can choose an approach. Override it with **head to tail**, **parallelogram**, or **two routes** using the storyboard approach input. The draft artifact includes the mathematical plan, editable Python, and source lines for each beat. **Smoke** runs a checked sample through LaTeX and the renderer without a model.

For a checked storyboard layout render, enable **repair_layout** to try one equation placement correction when the preview detects clipping or a collision. If verified, the preview job publishes a revised **manim-draft** and its new approval hash. Review the change, then use the preview job's run ID, revised hash, and scene class for the final render. **storyboard-controls** checks an intentional hold, a deliberately frozen moving beat, a clipping repair, and a playable scene with a mathematically wrong resultant vector. In Studio, **Remember verified correction** applies a measured equation placement rule to later vector drafts after confirmation. The repair comparison lets you disable or re-enable the rule.

Use **compare** to run the same three prompts on Q2_K, Q3_K_M, and Q4_K_M. Each job reports peak model RAM, minimum available runner RAM, decode throughput, and static checks. Compare mode allows two minutes per prompt and reports partial results if a model times out. A separate job renders a trusted LaTeX fixture and decodes the MP4. Static checks cover Python syntax and scene structure. Review the math, behavior, and visual layout before release. Maintainers can run this comparison for a same-repository PR by adding the `hosted-benchmark` label.

The workflow downloads one pinned, already quantized GGUF per inference job from upstream and caches it by SHA-256. The checkout skips Git LFS downloads. The hosted render job needs no model. Prompts and run output in this public repository can be visible to others, and artifacts expire after seven days. The workflow is a batch tool. Each job gets a fresh runner, so use the desktop Studio for an interactive session.

See the [24-prompt hosted evaluation](docs/hosted-storyboard-results.md) for measured coverage, failure rates, and token and runner costs. The [benchmark guide](docs/hosted-storyboard.md) describes how to reproduce the four conditions.

### Coding tasks

**Codex coding task** runs on a fresh GitHub-hosted Ubuntu runner. It installs the locked testing environment and lets Codex implement a maintainer's task, run checks, and return a patch and summary as a downloadable artifact. The job uses a writable workspace and read-only repository access. Apply the patch on a review branch after inspecting it.

1. Create the repository Actions secret `OPENAI_API_KEY` under **Settings** → **Secrets and variables** → **Actions**. Optionally set the Actions variable `CODEX_MODEL` to an API model available to the project. Otherwise Codex uses its default model.
2. Open **Actions** → **Codex coding task** → **Run workflow** on the default branch. Enter a task with acceptance criteria and choose the reasoning effort. Workflow input and log output can be visible in a public repository, so keep credentials and private information out of the task text.
3. Download the `codex-task-*` artifact. To inspect and apply the diff, use `git apply --check changes.patch` followed by `git apply changes.patch` from the checkout at the dispatched commit.

GitHub provides standard hosted runners for public repositories. The OpenAI API usage is billed separately. See the [GitHub runner documentation](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job) and [official Codex Action](https://github.com/openai/codex-action/tree/306c6a196a99dcc6582530c396a19d2672d5e9ec).

## Repository map

| Path | Contents |
| --- | --- |
| [`src/manimgpt`](src/manimgpt) | Studio, CLI, CPU inference, scene planning, rendering, visual checks, and training code |
| [`configs`](configs) | Pinned models, memory and decoding policy, and renderer settings |
| [`benchmarks`](benchmarks) | Versioned benchmark prompts, score criteria, and checksums |
| [`examples`](examples) | Standalone Manim examples for recoding |
| [`experiments/cpu`](experiments/cpu) | Separate locked Python environment for CPU adapter experiments |
| [`tests`](tests) | CLI, Studio, source, math, render, and training checks |
| [`docs`](docs) | Architecture, benchmarks, and research in the [operations and research guide](docs/research-and-operations.md) |

The application and original code are [MIT licensed](LICENSE). The Qwen 3B weights carry non-commercial research terms. Qwen model weights retain their respective upstream terms. Distribution conditions and copies of the Qwen Research and Apache 2.0 licenses are included in `models/licenses/`. **Built with Qwen.** See [all model files and training provenance](models/README.md).
