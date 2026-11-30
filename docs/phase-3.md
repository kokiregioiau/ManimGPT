# ManimGPT Phase 3 · Trainable prompt router

Measured on 16 November 2026 on the Windows MateBook with CPython 3.14.4 and scikit-learn 1.8.0.

## Data and fit

Each of the 32 `manim-v1` constructions received one manually assigned primary label from the eight proposed expert targets. The classifier sees only the instruction text. Both vocabulary and weights were fit on 64 prompts from 16 training constructions. Validation and test each have 32 prompts from eight disjoint constructions. The separately authored 40-prompt routing challenge has five prompts per expert and was defined before fitting. The frozen ManimBench-Lite generation suite was outside this experiment. [Label map](../src/manimgpt/routing/labels.yaml), [Routing challenge](../src/manimgpt/routing/challenge-v1.yaml), [Hashed labeled examples](../runs/router-nuwhjhit/routing-examples.jsonl)

The fit uses smoothed TF-IDF over word unigrams and bigrams, L2-normalized documents, and multinomial logistic regression with L2 regularization and `C=1`. L-BFGS converged in nine iterations with one numerical-library thread. The export contains 323 IDF values and 2,592 classifier coefficients and intercepts. The JSON reload reproduced the Top-2 ordering for all 168 prompts, with a maximum absolute probability difference of `2.22e-16` against the fitted scikit-learn model. A second independent fit produced the same SHA-256, `943c5fa9817093254a6ea02a9ae7a97c273583e4e6088f531a8ef1f62913d3ff`. The portable artifact is 85,948 bytes. [Weights](../adapters/prompt-router.json), [Independent repeat report](../runs/router-wb_fxe1g/report.json), [TF-IDF API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [Logistic regression API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

## Routing results

Top-1 and Top-2 measure whether the primary label occurs among the first one or two candidates. The deterministic baseline applies ordered keyword rules and uses Manim API as the fallback. The random baseline averages 512 seeded trials with uniform selection without replacement. With eight classes, its theoretical Top-1 and Top-2 rates are 12.5% and 25%.

| Evaluation set | Learned Top-1 / Top-2 | Rules Top-1 / Top-2 | Random mean Top-1 / Top-2 |
| --- | ---: | ---: | ---: |
| Training, 64 prompts | 100% / 100% | 100% / 100% | 12.8% / 25.6% |
| Validation, 32 prompts | 37.5% / 62.5% | 100% / 100% | 12.4% / 24.6% |
| Test, 32 prompts | 50% / 62.5% | 87.5% / 87.5% | 12.4% / 24.6% |
| Challenge, 40 prompts | 30% / 52.5% | 95% / 97.5% | 12.6% / 25.1% |

On the test and challenge sets, learned macro-F1 was 0.375 and 0.268. Rules scored 0.833 and 0.951. Learned cross-entropy was 0.592 on training and 1.829 on validation. Vocabulary coverage over the training constructions was sufficient to fit the examples, but test scores fell on new constructions and wording. The test has one construction per expert and four related variants per construction. The challenge and keyword rules were designed around the same expert descriptions, so the rule results apply to this task mix. Scores measure agreement with the hand labels. The eight adapter targets remain proposed, and generated-scene quality is a separate experiment. [Metrics and confusion matrices](../runs/router-nuwhjhit/report.json), [Per-prompt predictions](../runs/router-nuwhjhit/predictions.json)

The fit took 46.2 ms. The first measured training and evaluation pipeline took 14.72 s, including dependency imports and baseline evaluation. Peak Windows trainer working set was 131 MiB. JSON reload took 19.2 ms. Across 640 warm timings per method, median Top-2 latency was 64.3 μs for learned routing, 60.4 μs for rules, and 3.9 μs for random routing. Learned Top-2 p95 was 88.4 μs. Warm timings exclude startup and artifact reload. A fresh CLI route returned candidates without importing scikit-learn, NumPy, SciPy, or Manim.

## Files and reproduction

- `configs/routing.yaml`, `pyproject.toml`, and `uv.lock` pin training controls and dependencies.
- `src/manimgpt/experts/`, `src/manimgpt/routing/`, and `src/manimgpt/training/train_router.py` contain the registry, labeled data, portable scorer, baselines, and trainer.
- `src/manimgpt/cli.py` exposes training, listing, and routing. `tests/test_phase_three.py` covers the portable artifact, disjoint splits, rule precedence, and prompts with no matched features.

```powershell
uv sync --locked --extra manim --extra dataset --extra router --link-mode copy
uv run --offline --no-sync manimgpt train router
uv run --offline --no-sync manimgpt train router --output adapters/prompt-router-repeat.json
Get-FileHash adapters/prompt-router.json,adapters/prompt-router-repeat.json
uv run --offline --no-sync manimgpt experts list
uv run --offline --no-sync manimgpt experts route 'Shade the area under the curve and annotate the integral.' --top-k 2
uv run --offline --no-sync python -m unittest discover -s tests -v
```

Both fits, the hash comparison, the CLI smoke checks, and all 23 tests passed. Phase 4 starts with the [one-step CPU LoRA gate](cpu-lora-plan.md) on the pinned Qwen2.5-Coder 0.5B safetensors checkpoint. Measure RAM during loading and backpropagation, verify the optimizer actually changes adapter tensors, and reload the saved adapter for an output comparison.
