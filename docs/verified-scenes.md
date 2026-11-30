# Verified scene mode

Verified accepts a bounded mathematical request, checks the inputs, computes the scene facts with exact arithmetic, and emits a short Manim CE scene from a fixed emitter. Studio shows the checked facts and resulting source. Rendering requires approval of the exact source hash. The CLI reports a clarification or an unsupported request as a nonzero exit with no source file.

| Construction | Example |
| --- | --- |
| Power graph | Graph y = 2x^4 on [-2, 2] and mark its stationary point. |
| Power derivative | Animate differentiation of f(x)=x^2. |
| Point reflection | Reflect point (2, 3) across the x-axis. |
| Difference of squares | Factor x^2 - 7^2. |
| Integer increment | Display 4, then increase it by 7 and hold. |
| Secant limit | Animate a secant becoming a tangent for f(x)=x^2 at x=1. |
| 2 by 2 linear grid | Apply matrix [[2, 1], [0, 1]] to the grid. |
| Riemann sum | Show 4 left Riemann rectangles for x^2 on [0, 2]. |
| Discrete convolution | Convolve [1, 2, -1] with [2, 1, -2]. |

The fixed mathematical operations and animation steps define the scope of verification. Improved mode also uses the checked compiler for supported requests. Arbitrary Python drafts receive syntax and scene structure checks. The app checks for unavailable direct imports before rendering. Runtime import, rendering, and visual quality remain separate measurements. The original 64-prompt challenge covers the four v1 constructions and their rejection cases.

## Results

The rules planner produced **48/48 correct scenes** and **16/16 expected clarifications or unsupported decisions**, with zero incorrect acceptances on the challenge. The scorer checked saved Python against independently specified operands and animation calls. Tests verified that changing an exponent, axis, factor sign, or increment fails the independent evaluator. All four developer-authored fixtures rendered under the existing worker limits. [Challenge score](../runs/bench-y6eta088/verified-score.json) · [Render report](../runs/verified-fixtures-h0bluido/report.json)

On the frozen 35-prompt ManimBench-Lite suite, Verified declined all 35 requests in the November 26 run. The local 0.5B Improved freeform run finished all 35 cases, with 22 structure passes and 10 completions that hit the token limit. Those runs measured static properties and contain no runtime or visual scores. The model proposal step is available as an experimental benchmark condition. [Verified run](../runs/bench-izq8twkx/benchmark.json) · [Improved run](../runs/bench-gm36wew3/benchmark.json)

Rescoring the historical single adapter study under the shared nontruncated structure check gives 29/32 for the improved prompt, 17/32 for the mixed control adapter, 10/32 for the shared adapter, and 0/32 for the plain backbone on the test split. These scores report scene structure. The rescored artifact preserves the original report and records its hash. [Historical rescore](../runs/adapter-gen-d6g18u8w/structure-rescore.json)

## Reproduce

~~~powershell
uv run --offline --no-sync manimgpt benchmark inspect --cases benchmarks/verified-scenes-v1.json
uv run --offline --no-sync manimgpt benchmark run --cases benchmarks/verified-scenes-v1.json --model coder-0.5b-train-q4 --variant verified --variant improved --variant verified-model --context-tokens 2048 --max-tokens 768
uv run --offline --no-sync manimgpt benchmark score-verified runs/bench-y6eta088
uv run --offline --no-sync manimgpt benchmark render-verified-fixtures
uv run --offline --no-sync manimgpt benchmark run --model coder-0.5b-train-q4 --variant verified --variant improved --context-tokens 2048 --max-tokens 768
~~~

To resume, add the resume option with the corresponding run directory and repeat the original model, suite, variants, and decoding options. The manifest also binds the code used to score and generate cases. A changed manifest starts a new run. A structure pass for a freeform draft remains unreviewed until its source is evaluated against the task.
