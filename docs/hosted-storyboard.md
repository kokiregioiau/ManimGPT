# Hosted storyboard engineering and verification

## Baseline

The baseline is `8c28a2b`, the head of [PR #3](https://github.com/kokiregioiau/ManimGPT/pull/3), merged as `c81c3dd`. The hosted Q4 benchmark ran on `windows-2025`, Manim Community Edition 0.21.0, and llama.cpp b12436. Its Long profile uses an 8,192-token context, a maximum of 3,072 output tokens, and a 120-second comparison limit per prompt. Q4 passed three static checks and peaked at 2,087 MiB of model working set with 11,503 MiB of minimum available runner memory. The test did not measure mathematical or visual acceptance. [Benchmark](https://github.com/kokiregioiau/ManimGPT/actions/runs/46583813799)

The baseline vector-addition draft passed static checks and then failed on `NumberPlane(grid_unit_size=...)`. A separate circle-and-equation render succeeded at 720p after retrying a TeX package download. Its successful run took 56 seconds to install TeX and 15 seconds to render and decode the MP4. [Failed vector scene](https://github.com/kokiregioiau/ManimGPT/actions/runs/46588078210) · [Successful circle render](https://github.com/kokiregioiau/ManimGPT/actions/runs/46588749616/job/142442072008)

## Pinned TeX acceptance runs

| Layout smoke run | Asset cache | Cache restore step | Installer and package registration | Formula preflight | Render and decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [Cold](https://github.com/kokiregioiau/ManimGPT/actions/runs/46850839653) | Miss | <1 s | 87 s | 12 s | 7 s |
| [Warm](https://github.com/kokiregioiau/ManimGPT/actions/runs/46851320350) | Verified hit for both files | 4 s | 52 s | 10 s | 30 s |

Both runs compiled a fraction inside a nested matrix, passed SVG conversion, and produced a decodable 48-frame layout MP4. The warm installation step was 35 seconds faster in this pair. Rendering also varied, so this is a smoke test and cache verification, with too few trials for a general speed claim. The cache saves the pinned distribution bytes. The fresh Windows runner still installs and registers them.

## Token decisions

The baseline tokenizer uses Qwen's token IDs. Q4 changes weight precision, and quantum encoding would change the model's representation and execution. Quixer combined token unitaries and evaluated next-word prediction in a classical simulation. Lambeq compiled parsed sentences to diagrams, tensor networks, or small quantum circuits. Neither experiment measures a speedup for the current Qwen deployment. Preparing arbitrary quantum states and measuring circuit outputs have costs distinct from the size of the quantum register. [Quixer](https://arxiv.org/html/2406.04305v1) · [Lambeq](https://arxiv.org/abs/2110.04236) · [Quantum state preparation](https://arxiv.org/abs/quant-ph/0407010)

The vector planner asks Q4 for a grammar-constrained presentation choice and keeps the operands bound to the validated request. The first [hosted Q4 run](https://github.com/kokiregioiau/ManimGPT/actions/runs/46852127006) recorded 91 templated input tokens, 20 output tokens, and 2.59 seconds for the inference request. It selected the parallelogram. Compare it with free-form generation on matched prompts and include detection and repair costs before drawing a delivery-efficiency conclusion.

## Hosted vector and repair evidence

- The Q4-selected [parallelogram layout](https://github.com/kokiregioiau/ManimGPT/actions/runs/46852339432) passed the checked audit across 48 frames, with no findings.
- The original prompt produced a [head-to-tail layout](https://github.com/kokiregioiau/ManimGPT/actions/runs/46852784175) with no findings in 49 checked frames. Its [initial 720p export](https://github.com/kokiregioiau/ManimGPT/actions/runs/46853141929/artifacts/15590188507) decoded all 98 frames at 24 fps.
- The [hosted regression controls](https://github.com/kokiregioiau/ManimGPT/actions/runs/46853425647) accepted a clean scene with an intentional hold, measured clipping of the equation before fixing it at the same 3.0833-second frame, and caught a wrong resultant endpoint in a valid MP4. The repair report binds both source hashes, both video hashes and both evidence frames.
- Vector plan version 2 reveals the already typeset equation at once, so the first visible frame can be audited for size and region. Drafts with plan version 1 can still be replayed.

## Paired evaluation protocol

The frozen [Hosted Storyboard v1 suite](../benchmarks/hosted-storyboard-v1.json) contains 24 new prompts, with six each in geometry, algebra, calculus, and code repair. Its checksum covers the prompts, repair source, and answer keys. The math oracles are for evaluation and should stay out of inference prompts. The four conditions are the existing Python draft, grounded Python draft, checked storyboard, and the same checked storyboard with one measured repair. For a fair repair comparison, reuse the identical initial storyboard in the last two conditions.

Report exact counts out of the full planned set for each condition. Report supported-only compiled results separately. Keep abstentions, timeouts, invalid drafts, and artifacts waiting for source approval visible. Grade math, visual quality, and teaching clarity separately. For a review sample, shuffle variants and hide their identities and critic scores. Record reviewer decisions against exact video digests. Reviewers should watch the full clip before scoring clarity or pacing. Preserve model and setup measurements even when a scene is rejected, since that work still consumes runner time.

### Reproduce the paired run

1. In **Hosted ManimGPT**, dispatch **paired-drafts**, **benchmark_family=all**, and **budget=standard**. The workflow uses the pinned Q4 model. Each family shares a single backend when it stays healthy. Inspect `draft-report.json`, the source, and `backend-*/session.json` in each of the four shard artifacts.
2. Review the Python drafts you want to measure. For each family, dispatch **paired-render**, select the family, supply the draft workflow run ID, and put the reviewed source hashes and scene names in `batch_approvals`. The key is `case-id/condition`, where the condition is `python` or `grounded`. Omit drafts you cannot approve.

   ```json
   {"vector-axis-aligned/grounded":{"sha256":"<the reviewed scene.py SHA-256>","scene":"VectorAddition"}}
   ```

3. Download each render run's **manim-render** artifact into a separate directory under one parent. It contains `comparison.json`, video files, and the underlying audits. The checked storyboard serves as the same initial input for both compiled conditions. Each free-form draft remains gated by the separately supplied source hash.
4. Aggregate the four shards and prepare the independent review sample.

   ```powershell
   uv run --no-sync python scripts/report_storyboard_benchmark.py --artifacts output/paired-renders --output output/paired-summary.json --verify-videos --blind-sample output/paired-blind-review
   ```

   Share the blind review folder without its separate key. To add completed ratings, rerun with `--reviews <ratings.csv>` and `--review-key <paired-blind-review-key.json>`. The report keeps unscored reviews and unknown token costs explicit.

5. For actual runner time, save `gh api --method GET repos/kokiregioiau/ManimGPT/actions/runs/<run-id>/jobs -f per_page=100` as `jobs-<run-id>.json` for the generation run and each render run. Pass their directory to `--job-metadata`. The default allocation divides residual shared job time equally across the four conditions. Supply `--overhead` with measured seconds per condition to specify a different allocation. The [results](hosted-storyboard-results.md) include the actual elapsed runner total and allocation assumptions.
