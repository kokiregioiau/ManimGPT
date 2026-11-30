import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import yaml

from manimgpt.config import ManimGPTError
from manimgpt.dataset.schema import SPLITS, load_corpus
from manimgpt.dataset.split import audit_splits
from manimgpt.experts.registry import EXPERTS


@dataclass(frozen=True)
class RoutingExample:
    id: str
    construction: str
    split: str
    label: str
    prompt: str


def jsonl(examples: list[RoutingExample]) -> str:
    return "".join(json.dumps(asdict(example), sort_keys=True, ensure_ascii=False) + "\n" for example in examples)


def load_routing_data() -> tuple[dict[str, list[RoutingExample]], dict]:
    corpus = load_corpus()
    grouped = audit_splits(corpus.examples)
    definition = Path(__file__).with_name("labels.yaml").read_text(encoding="utf-8")
    registry = yaml.safe_load(definition)
    mapping = registry["construction_labels"]
    if set(mapping) != {example.construction for example in corpus.examples} or set(mapping.values()) != set(EXPERTS):
        raise ManimGPTError("Router label map must cover every corpus construction and registered expert")
    splits = {name: [RoutingExample(row.id, row.construction, name, mapping[row.construction], row.instruction)
                     for row in grouped[name]] for name in SPLITS}
    if any({example.label for example in rows} != set(EXPERTS) for rows in splits.values()):
        raise ManimGPTError("Each routing corpus split must cover the expert registry")

    challenge_text = Path(__file__).with_name("challenge-v1.yaml").read_text(encoding="utf-8")
    challenge = yaml.safe_load(challenge_text)
    prompts = challenge["prompts"]
    if set(prompts) != set(EXPERTS) or any(len(items) != 5 for items in prompts.values()):
        raise ManimGPTError("Routing challenge must contain five separately authored prompts per expert")
    splits["challenge"] = [RoutingExample(f"challenge-{label}-{index}", f"challenge-{label}-{index}",
                                          "challenge", label, prompt)
                           for label, items in prompts.items() for index, prompt in enumerate(items, start=1)]
    all_examples = [row for rows in splits.values() for row in rows]
    if (any(not row.prompt.strip() for row in all_examples)
            or len({" ".join(row.prompt.casefold().split()) for row in all_examples}) != len(all_examples)):
        raise ManimGPTError("Routing examples must have distinct nonempty prompts")
    provenance = {
        "labels_version": registry["version"], "label_map_sha256": sha256(definition.encode("utf-8")).hexdigest(),
        "corpus_version": corpus.version, "corpus_recipe_sha256": corpus.recipe_sha256,
        "challenge_version": challenge["version"], "challenge_license": challenge["license"],
        "challenge_source_sha256": sha256(challenge_text.encode("utf-8")).hexdigest(),
        "routing_data_sha256": sha256(jsonl(all_examples).encode("utf-8")).hexdigest(),
        "splits": {name: {"prompts": len(rows), "constructions": len({row.construction for row in rows}),
                          "sha256": sha256(jsonl(rows).encode("utf-8")).hexdigest()}
                   for name, rows in splits.items()},
    }
    return splits, provenance
