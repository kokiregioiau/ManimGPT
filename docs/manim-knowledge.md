# Manim techniques and checked scenes

ManimGPT uses a small catalog of original Manim Community Edition techniques. **Improved** mode chooses up to two relevant techniques based on the request. For a supported construction it computes the facts and compiles the scene directly. For other prompts it sends the matched technique and Manim CE API guidance to the local model. Studio records the techniques used for each new generation. The **Manim techniques** panel shows the plan and implementation advice. Recode also uses matching guidance for selected rewrites.

## Reference study

The local 3Blue1Brown videos checkout at revision e317d6c5eaa8370a2deb4d148c246b0d0e9fbe6f uses ManimGL and a project-specific import layer. Its README identifies the scene repository as CC BY-NC-SA 4.0. The new notes describe general animation ideas with original implementations for Manim CE 0.21.0. The app reports ManimGL imports explicitly when they appear in a draft. Generation, rendering, and training run independently of the reference checkout.

| Reference study examples | Technique used in ManimGPT |
| --- | --- |
| _2025/laplace/derivatives.py | One changing parameter can control several geometric objects. |
| _2016/eola/chapter3.py | Track basis vectors against a reference grid. |
| _2022/convolutions/discrete.py | Reveal the overlap, local product and accumulated value in separate beats. |
| _2019/diffyq/part4/fourier_series_scenes.py | A common clock links rotating vectors to a traced endpoint. |

The catalog also includes guidance for Riemann sums, algebraic transformations, iteration, and camera motion. These guide draft generation, where mathematical correctness and compatibility still need review.

## Try the new checked scenes

~~~powershell
uv run --offline --no-sync manimgpt plan 'Animate a secant becoming a tangent for f(x)=x^2 at x=1.'
uv run --offline --no-sync manimgpt generate 'Animate a linear transformation with matrix [[2, 1], [0, 1]].' --variant verified
uv run --offline --no-sync manimgpt plan 'Animate y=x^2 from x=0 to x=2 and show four left Riemann rectangles.'
uv run --offline --no-sync manimgpt plan 'Animate the discrete convolution of [1, 2, -1] with [2, 1, -2].'
uv run --offline --no-sync manimgpt benchmark render-verified-fixtures
~~~

- The secant scene moves the second point, then replaces the finite secant with the exact derivative at the chosen point. It supports rational coefficients and points within the displayed bounds, and powers 2 through 5.
- The grid scene tracks the images of both basis vectors and displays the determinant for a bounded integer 2 by 2 matrix. Both axes use the same scale and the transformation is taken about the grid origin.
- The Riemann scene calculates the partition, sample points, signed rectangle heights and exact integral for a power function. For four left rectangles of x² on [0, 2], the sum is 7/4 and the integral is 8/3.
- The discrete convolution scene flips the kernel, highlights each overlap and reveals the exact signed products and their sum at each output index. It accepts two lists with one to six integers each from -9 to 9. For the example above the full output is [2, 5, -2, -5, 2].

## LaTeX equations

Paste a math expression into Studio as `Typeset LaTeX: \int_0^1 x\,dx=\frac{1}{2}` or wrap it in `$$…$$`. Improved and Verified compile this request into an editable `MathTex` scene without loading a model. Built-in scenes also use `MathTex` for equations and `Tex` for prose that contains inline math. Plain headings can use `Text`.

Studio uses MiKTeX's `latex` and `dvisvgm` on PATH with the `standalone`, `babel`, `amsmath`, and `amssymb` packages installed. Its renderer accepts standard math commands and the default Manim template. LaTeX compilation runs in a temporary directory with command execution and automatic package installation disabled. Repeated equations reuse their SVGs. Exported Python uses the standard Manim classes.

Studio supports `Matrix([[2, 1], [1, 2]])` and LaTeX matrices. Manim draws `Matrix` brackets using the standard LaTeX `array` environment.

## Composed preview

Select **Composed preview** in Studio to generate a secant, a Riemann sum, or both on one power-function graph. For example:

~~~powershell
manimgpt generate 'Animate a secant becoming a tangent for f(x)=x^2 at x=1, then show 4 left Riemann rectangles on [0, 2] on the same axes.' --variant composed
~~~

The checked plan shows the shared function and ordered steps. This example has tangent slope 2, rectangle sum 7/4, and exact integral 8/3. The animation holds the tangent result, clears it, and draws the rectangles while keeping the axes and function visible. The source is editable and requires approval before rendering.

Explicit requests compile locally without model inference. An alternate request such as `For f(x)=-1/2*x^5, draw the tangent at x=1 using a secant, then draw 8 right rectangles over [0, 2] on the same axes.` uses one grammar-constrained local proposal. Studio compares its inputs with the request and asks for a restatement if they differ. Requests with extra operations or a tangent point outside the combined interval are declined.

Run `manimgpt benchmark compare-composed` for the frozen 30-task comparison. Its report separates mathematics, rendering, local visual checks, and drafts awaiting approval. The two model conditions use the same pinned 0.5B model and decoding limits. The command renders only checked compiler output. To extend the comparison, approve and render direct-Python drafts at layout quality, then run `manimgpt benchmark compare-composed --resume RUN`. For independent manual scoring, pass `--reviews JSON` with an object keyed by case ID. Each review includes the source and video SHA-256 values and boolean `math_pass` and `visual_pass` decisions.

## Visual review and confirmed corrections

In Studio, select **Layout review** to render at 640 × 360 and inspect local findings. The review links to the relevant moment and saves key frames. The four scenes above have explicit roles for labels and objects plus expected visible results. Other Python scenes receive partial review. In 720p, Studio shows whether the clip passed local checks or remains a draft. Manual review records the user's reason and any explicitly dismissed findings against the exact video hash.

Local review measures when glyphs overlap during caption transitions and when the rendered image is nearly black. The dark interval check uses a one-second minimum for a finding. Short fades remain visible in the timeline. Scenes with explicit motion requirements, such as the approaching secant and the moving convolution kernel, also measure the projected movement of those objects. The optional Vision Critic displays whether its claims agree with local evidence or need review.

**Fix this defect** opens a scoped edit for known layout defects. When the two observed captions map to an unambiguous pair of simultaneous fades, it changes that pair to `Succession(FadeOut(old), FadeIn(new))`. Review and approve the source, then render at the same quality. **Remember verified correction** saves a reusable rule after local checks confirm the finding is gone and report no new serious defects. Enabled caption rules guide future matching generation and recode requests. Applied rules appear on later drafts and can be disabled.

~~~
manimgpt benchmark render-visual-fixtures
manimgpt benchmark measure-layout-learning
manimgpt benchmark compare-visual-generation
manimgpt audit-video clip.mp4
manimgpt assemble RENDER_A RENDER_B
~~~

The visual fixture command checks known clean scenes and mutations. The learning benchmark uses an isolated workspace and a deliberately faulty layout hint. The efficiency benchmark renders trusted compiler output and leaves freeform drafts for source approval. The assembly command takes reviewed 720p render IDs in order, reuses their clips and saves stills on both sides of each cut. The assembled sequence remains a draft for review.
