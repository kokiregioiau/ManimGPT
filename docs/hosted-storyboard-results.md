# ManimGPT hosted benchmark

## Everyday use verdict

ManimGPT is ready for supervised work within its checked storyboard families, including vector addition and the supported calculus constructions. All 11 supported prompts produced a playable layout preview and passed the available math and visual checks. The compiler handled 11 of the 24 held-out prompts, including none of the algebra or code-repair cases. The repaired vector scene also passed its separately approved 720p export. Coverage and independent teaching review are the main limits on this verdict. [Final vector export](https://github.com/kokiregioiau/ManimGPT/actions/runs/47084364194/artifacts/15706319865)

The 3B model works as a draft assistant for arbitrary Manim Python. Dependable everyday delivery for difficult scenes remains unproven. The current route played 7 of 24 drafts. Pinned API guidance raised that to 9 of 24, while the critic found serious defects in five of the nine playable drafts. Both paths still need source review and manual iteration. Import and syntax checks alone allowed frequent runtime failures. [Paired generation and source artifacts](https://github.com/kokiregioiau/ManimGPT/actions/runs/46855479451)

## Paired outcomes

The checksum-frozen `hosted-storyboard-v1` suite contains six prompts per family in geometry, algebra, calculus, and code repair. All 96 case/condition records were collected. The runs used the same pinned Qwen2.5-Coder 3B Q4_K_M model, llama.cpp b12436, Manim CE 0.21.0, and Windows 2025 CPU runners. The Python variants used the standard 4,096-token context and a cap of 1,536 generated tokens. The vector planner used a smaller constrained response budget. Model-output code rendered only when the reviewed source SHA-256 and scene class matched. Audit version `visual-v4` applied across the paired dataset. [Protocol and replay](hosted-storyboard.md)

| Condition | Played first / final | Unsupported | Math correct / scored | Serious visual / scored | Accepted by evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Python | 7 / 7 | 0 | 0 / 0 | 3 / 3 | 0 confirmed |
| Grounded Python | 9 / 9 | 0 | 0 / 0 | 5 / 5 | 0 confirmed |
| Compiled | 11 / 11 | 13 | 11 / 11 | 0 / 11 | 11 |
| Compiled + repair | 11 / 11 | 13 | 11 / 11 | 0 / 11 | 11 |

Each condition planned 24 prompts. Current Python had 17 render failures. Grounded Python had 14 render failures and one invalid draft. Math accuracy remains unscored for both Python conditions. The generic visual check confirmed detected defects and left other clips partially assessed. The compiler covered six geometry and five calculus prompts. Its paired repair condition reused the initial results because none needed a supported correction. The benchmark yields no estimate of the repair effect. A separate pass verified the hashes and decoded all 25 distinct playable MP4s at the layout profile. [Geometry](https://github.com/kokiregioiau/ManimGPT/actions/runs/46856943909) · [Algebra](https://github.com/kokiregioiau/ManimGPT/actions/runs/46856746751) · [Calculus](https://github.com/kokiregioiau/ManimGPT/actions/runs/46857490994) · [Code repair](https://github.com/kokiregioiau/ManimGPT/actions/runs/46856607234)

The paired results identified two separate problems. Eight drafts failed on the unsupported `x_axis_label` argument. Five raised `NotImplementedError`. The matrix code-repair prompt produced two playable clips, with label overlap in one and clipping in the other. Neither symptom is captured by a playable-video count. The blind package contains six playable clips from three matched cases. No independent ratings have been incorporated yet. Teaching clarity and ambiguous findings remain open.

## Token and runner economics

| Condition | Known templated tokens | Request + render s | Peak tracked MiB | Tokens / accepted | Runner s / accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current Python | 13,599 | 894.9 | 2,010 | Unavailable | Unavailable |
| Grounded Python | 14,331 | 821.9 | 2,010 | Unavailable | Unavailable |
| Compiled | 337 | 44.1 | 1,907 | 30.6 | 18.1 |
| Compiled + repair | 337 | 44.1 | 1,907 | 30.6 | 18.1 |

On the 11 compiler-covered prompts, current and grounded Python consumed 6,660 and 6,826 tokens, respectively, and each produced one playable result. Compilation used 337 tokens and produced 11 playable results. In this restricted slice that is about 95% fewer model tokens per set of prompts. Many supported plans use deterministic logic without inference. The result therefore measures the combined routing, grammar, smaller response and compiler design. A separate hosted request measured 91 templated input tokens and 20 generated tokens for choosing the vector approach. [Hosted compact planner](https://github.com/kokiregioiau/ManimGPT/actions/runs/46852127006)

Across all 24 cases, input and output totals were 4,860 and 8,739 tokens for current Python, 6,493 and 7,838 for grounded Python, and 277 and 60 for the compiler. All 51 inference requests completed with an end-of-sequence stop. Median backend decoding throughput was 12.59 tokens/s. No paired request hit the timeout or output cap.

The eight executed jobs used 2,380 runner seconds in total, with 25 queue seconds summed across jobs. The shared residual was 619.2 seconds after counting the measured trials once. Equal allocation contributes 154.8 seconds per treatment. That gives the compiled conditions 18.1 allocated runner seconds per accepted scene, versus 4.0 seconds per accepted scene for request and render alone. Assigning all shared overhead to either compiled treatment would give 60.3 seconds. The two compiled rows are paired alternatives with an identical initial run. Peak tracked memory is the largest observed process working set, and the Python cost per confirmed acceptance is unavailable.

The four inference jobs restored cached runtime/model assets in 16–20 seconds. The fetch and verification steps took 3–7 seconds. The session logs measured 1.10–1.48 seconds for backend initialization, 1.41–1.87 seconds for model verification, and 1.22–6.97 seconds to first token. Paired render jobs took 49–63 seconds for TeX install, 8–12 for preflight, and 25–40 for their full render step. GitHub recorded 0–1 seconds for each artifact upload at whole-second resolution. The cold/warm smoke pair showed 87 versus 52 seconds for installation with both assets verified on the warm run. [Cold run](https://github.com/kokiregioiau/ManimGPT/actions/runs/46850839653) · [Warm run](https://github.com/kokiregioiau/ManimGPT/actions/runs/46851320350)

In the hosted repair replay, the initial layout worker took 6.05 seconds, including 0.93 seconds compiling its equation. The revised layout took 1.88 seconds and reused the same equation from the job-local SVG cache. The layout MP4 took 0.016 seconds to decode. The separately approved 720p worker took 7.06 seconds and the final MP4 took 0.050 seconds to decode. [Repair replay](https://github.com/kokiregioiau/ManimGPT/actions/runs/47083908020) · [Final export](https://github.com/kokiregioiau/ManimGPT/actions/runs/47084364194)

## What the visual evidence proves

For the original head-to-tail prompt, arithmetic fixes the translated vector copy at `(2,1) → (3,3)` and the resultant at `(0,0) → (3,3)`. The checked layout binds the expected endpoint and original arrows to stable roles. The 1280×720 export decoded 98 frames at 24 fps. Its equation was 37 pixels high on its first visible frame at 2.25 seconds. A checked parallelogram preview used the same operands. The local 3Blue1Brown `eola/chapter1.py` reference demonstrates separating the operands, translation and reveal with deliberate pauses. ManimGPT implements these ideas as original Manim CE scenes and preserves the source arrow while moving a copy. [Head-to-tail export](https://github.com/kokiregioiau/ManimGPT/actions/runs/46856018282) · [Parallelogram preview](https://github.com/kokiregioiau/ManimGPT/actions/runs/46852339432)

In the hosted replay, moving the equation inward cleared clipping at 3.0833 seconds. The two renders are bound to their source, video, and evidence image digests. The wrong-result control produced a playable video and failed `math_endpoint`. Audit v5 measured 0.92 seconds of frozen frames during the moving `first_route` beat. The clean intentional hold produced zero findings. This is 0 false positives in one clean control. Confirmation tests show that changing an evidence image blocks memory and that a confirmed rule can be disabled. [Hosted controls](https://github.com/kokiregioiau/ManimGPT/actions/runs/46860267465) · [Repair evidence](https://github.com/kokiregioiau/ManimGPT/actions/runs/47083908020/artifacts/15707212883)

## Research decision and reproducibility

Tokenization determines the model's token sequence. Q4 quantization reduces stored weight precision. Quantum NLP explores a different representation and execution model. Quixer reports simulated next-word modeling and Lambeq maps language structures into diagrams suitable for tensor-network or circuit execution. State preparation and measurement still cost work. These papers do not measure ManimGPT throughput, so the engineering decision is to retain classical Qwen tokenization and prioritize observed improvements from compilation, a selective prompt, and a shared hosted backend. [Quixer](https://arxiv.org/html/2406.04305v1) · [Lambeq](https://arxiv.org/abs/2110.04236) · [State preparation](https://arxiv.org/abs/quant-ph/0407010)

For replay, download the four render artifacts and saved GitHub job manifests. Run `scripts/report_storyboard_benchmark.py` with the artifacts and `--job-metadata`. The JSON output contains every denominator, supported-case IDs, provenance and timing. Add the returned blind scores with `--reviews` and the private `--review-key`. Keep the original suite, its SHA-256 sidecar, and the pre-review outputs for comparison. The benchmark supports claims about these prompts and runner configurations. Teaching effectiveness and visual defect rates across arbitrary long scenes require independent review and wider coverage. [Full replay instructions](hosted-storyboard.md)
