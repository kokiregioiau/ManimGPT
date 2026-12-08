import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from manimgpt.config import ManimGPTError

DEFAULT_SUITE = "manimbench-lite-v1.json"
FAMILIES = {"algebra", "geometry", "calculus", "manim-api", "code-repair"}


def read_suite(path: Path) -> tuple[dict, str]:
    document = path.read_bytes().replace(b"\r\n", b"\n")
    digest = sha256(document).hexdigest()
    suite = json.loads(document)
    cases = suite["cases"]
    ids = [case["id"] for case in cases]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", case_id) for case_id in ids):
        raise ManimGPTError("Benchmark requires unique IDs with lowercase letters, digits and hyphens")
    if any(not isinstance(case["prompt"], str) or not case["prompt"].strip() or not case["family"] for case in cases):
        raise ManimGPTError("Benchmark cases require a nonempty prompt and family")
    if path.name == DEFAULT_SUITE or suite.get("version") == "manimbench-lite-v1":
        if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != digest:
            raise ManimGPTError("ManimBench-Lite v1 checksum mismatch")
        _audit_frozen_suite(suite)
    if path.name == "verified-scenes-v1.json" or suite.get("version") == "verified-scenes-v1":
        if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != digest:
            raise ManimGPTError("Verified Scenes v1 checksum mismatch")
        if (len(cases) != 64 or sum(case["expected"]["status"] == "verified" for case in cases) != 48
                or any(not case.get("group") for case in cases)):
            raise ManimGPTError("Verified Scenes v1 has an invalid case count or grouping")
    if path.name == "hosted-storyboard-v1.json" or suite.get("version") == "hosted-storyboard-v1":
        if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != digest:
            raise ManimGPTError("Hosted Storyboard v1 checksum mismatch")
        if Counter(case["family"] for case in cases) != dict.fromkeys(("geometry", "algebra", "calculus",
                                                                      "code-repair"), 6):
            raise ManimGPTError("Hosted Storyboard v1 requires six cases in each of its four families")
        if any(not isinstance(case.get("oracle"), dict) or not case["oracle"]
               or (case["family"] == "code-repair" and not case.get("source")) for case in cases):
            raise ManimGPTError("Hosted Storyboard v1 needs an oracle and source for each repair case")
    return suite, digest


def _audit_frozen_suite(suite: dict) -> None:
    from manimgpt.dataset.schema import load_corpus

    corpus = load_corpus()
    cases = suite["cases"]
    constructions = {case["construction"] for case in cases}
    corpus_constructions = {example.construction for example in corpus.examples}
    if (suite["manim_version"] != corpus.manim_version or not 30 <= len(cases) <= 50
            or {case["family"] for case in cases} != FAMILIES
            or len(constructions) != len(cases) or constructions & corpus_constructions
            or any(not isinstance(case["review"], str) or not case["review"].strip() for case in cases)):
        raise ManimGPTError("Frozen suite has an invalid task count, family, construction or rubric")
