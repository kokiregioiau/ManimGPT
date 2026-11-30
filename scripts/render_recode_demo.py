"""Run the fixed developer-authored Newton example through Recode and render it."""

import json
from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError
from manimgpt.manim.recode import recode_scene
from manimgpt.studio import render_approved


def main():
    project = Path.cwd()
    source = (project / "examples" / "newton_recode.py").read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != "f602b00fce265601c30429091935727440f818f574f098bdfbcfe8e7136cd16c":
        raise ManimGPTError("The developer-authored demo changed. Review the source before rendering it.")
    result = recode_scene(project, source)
    if not result["passed"] or len(result["recode"]["notes"]) != 2:
        raise ManimGPTError(f"The trusted demo needs both expected repairs. See {result['run']}.")
    rendered = render_approved(project, Path(result["run"]), result["source_sha256"], "NewtonTangents", quality="720p")
    print(json.dumps({"recode": result, "render": rendered}, indent=2))
    return 0 if rendered["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
