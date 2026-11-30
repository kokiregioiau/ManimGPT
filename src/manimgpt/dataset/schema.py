import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from string import Template
from textwrap import indent

import yaml

from manimgpt.config import ManimGPTError

SPLITS = ("train", "validation", "test")
FAMILIES = frozenset({"prompt-to-scene", "latex-to-scene", "proof-to-storyboard", "geometry-to-scene",
                      "calculus-visualization", "code-repair", "timing-and-layout", "plan-to-code"})
ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MATH_ARGUMENTS = {"identity": 0, "derivative": 0, "derivative-at": 1, "equation": 1,
                  "substitute": 1, "integral": 2}


@dataclass(frozen=True)
class Example:
    id: str
    construction: str
    family: str
    split: str
    topic: str
    difficulty: str
    instruction: str
    expected_output_format: str
    source: str
    manim_version: str
    provenance: str
    license: str
    math_claim: dict | None
    broken_source: str | None
    expected_error: str | None
    error_contains: str | None


@dataclass(frozen=True)
class Corpus:
    version: str
    manim_version: str
    recipe_sha256: str
    examples: tuple[Example, ...]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ManimGPTError(f"Invalid dataset recipe: {message}")


def load_corpus() -> Corpus:
    # No user-supplied recipe or executable path goes through the render command.
    file = Path(__file__).with_name("recipes.yaml")
    # Normalize checkout line endings so the recipe hash is portable.
    definition = file.read_text(encoding="utf-8").encode("utf-8")
    data = yaml.safe_load(definition)
    version = data["version"]
    manim_version = data["manim_version"]
    _require(version == "manim-v1" and isinstance(manim_version, str), "unsupported dataset or Manim version")
    seen_groups = set()
    examples = []
    for group in data["groups"]:
        key = group["id"]
        _require(bool(ID_PATTERN.fullmatch(key)) and key not in seen_groups, f"duplicate or invalid group {key}")
        seen_groups.add(key)
        _require(group["family"] in FAMILIES and group["split"] in SPLITS, f"bad family or split in {key}")
        _require(group["difficulty"] in {"easy", "medium", "hard"}, f"bad difficulty in {key}")
        _require(all(isinstance(group[field], str) and group[field].strip()
                     for field in ("topic", "instruction", "body")), f"missing text in {key}")
        values = group.get("values", [2, 3, 4, 5])
        _require(len(values) == 4 and all(type(value) is int and 1 <= value <= 9 for value in values)
                 and len(set(values)) == 4, f"expected four distinct small integer variants in {key}")
        output = group.get("format", "python-scene")
        _require(output in {"python-scene", "python-scene-with-storyboard"}, f"bad output format in {key}")
        repair = group.get("repair")
        _require((repair is not None) == (group["family"] == "code-repair"), f"bad repair metadata in {key}")
        for n in values:
            body = Template(group["body"]).substitute(n=n)
            source = "from manim import *\n\n\nclass Fixture(Scene):\n    def construct(self):\n" + indent(body, "        ")
            broken, expected_error, error_contains = None, None, None
            if repair:
                target, replacement, expected_error, error_contains = repair
                _require(source.count(target) == 1 and bool(error_contains), f"ambiguous repair edit in {key}")
                broken = source.replace(target, replacement, 1)
            claim = None
            if "math" in group:
                operation, expression, expected, *args = [Template(item).substitute(n=n) for item in group["math"]]
                _require(MATH_ARGUMENTS.get(operation) == len(args), f"invalid math claim in {key}")
                claim = {"operation": operation, "expression": expression, "expected": expected, "arguments": args}
            examples.append(Example(f"{key}-{n}", key, group["family"], group["split"], group["topic"],
                                    group["difficulty"], Template(group["instruction"]).substitute(n=n), output,
                                    source, manim_version, "ManimGPT original developer-authored construction",
                                    "MIT", claim, broken, expected_error, error_contains))
    _require({(example.family, example.split) for example in examples} ==
             {(family, split) for family in FAMILIES for split in SPLITS}, "each family must occur in every split")
    return Corpus(version, manim_version, sha256(definition).hexdigest(), tuple(examples))
