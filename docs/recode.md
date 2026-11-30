# Recoding and rendering existing scenes

1. In Studio, select **Recode** to open or paste a standalone Manim CE file, or select **Recode this scene** on a saved draft.
2. Select **Fix common errors** for the local compatibility pass. It handles unused direct Matplotlib imports and certain Manim object methods passed directly to self.play. You can also edit the source and select **Check source**.
3. For a model rewrite, enter the change and the inclusive line range. **Use selected lines** copies the editor selection. A rewrite covers up to 80 lines, with nearby context. Studio preserves the rest of the file and saves the original and a diff.
4. Inspect **Changes** and the final source, choose **Preview** or **720p**, and approve the source and scene class. Preview uses the project render configuration. 720p uses 1280 × 720 at 24 fps with the same memory and time ceilings.

The checks can catch invalid Python, a missing scene class, and some unavailable imports. Model rewrites need review for Manim API behavior, mathematical content, and layout. The source limit is 30,000 UTF-8 bytes and 2,000 lines. If the prompt exceeds the model context, select a smaller block.

Choose **Long budget** for a larger selected rewrite. It provides up to 3,072 output tokens in an 8,192-token context. Source approval remains required after a rewrite. The render worker separately allows up to 180 seconds of wall time and 120 CPU seconds by default, while enforcing the available-RAM guard.

## Command line

~~~powershell
uv run --offline --no-sync manimgpt recode examples/newton_recode.py
uv run --offline --no-sync manimgpt recode my_scene.py --method rewrite --lines 20 36 --instruction 'Make the tangent yellow'
uv run --offline --no-sync manimgpt recode my_scene.py --method rewrite --budget long --lines 20 70 --instruction 'Rewrite the graph transition and formula labels'
uv run --offline --no-sync manimgpt render RUN --scene NewtonTangents --approve-sha256 HASH --quality 720p
~~~

Replace RUN and HASH with the output directory and source digest from the recode result after reviewing its source.

To reproduce the built-in Newton demonstration:

~~~powershell
uv run --offline --no-sync python -m scripts.render_recode_demo
~~~

The developer-authored example has two intentional compatibility errors. The demo checks the example's digest, repairs it, and renders the result. The scene checks the exact three Newton iterates for x² = 2 from x₀ = 2, ending at 577/408.
