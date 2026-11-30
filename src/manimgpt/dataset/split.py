import ast
from collections import defaultdict
from hashlib import sha256

from manimgpt.config import ManimGPTError
from manimgpt.dataset.schema import Example, SPLITS


class _NormalizeNumbers(ast.NodeTransformer):
    def visit_Constant(self, node):
        if type(node.value) in (int, float):
            return ast.Constant(0)
        return node


def audit_splits(examples: tuple[Example, ...]) -> dict[str, list[Example]]:
    partitions = {split: [] for split in SPLITS}
    fingerprints = defaultdict(dict)
    for example in examples:
        tree = _NormalizeNumbers().visit(ast.parse(example.source))
        checks = {"id": example.id, "prompt": " ".join(example.instruction.split()).casefold(),
                  "source": sha256(example.source.encode("utf-8")).hexdigest(),
                  "construction": example.construction, "normalized_source": ast.dump(tree)}
        for kind, value in checks.items():
            previous = fingerprints[kind].setdefault(value, (example.id, example.split))
            if previous[0] != example.id and (kind in {"id", "prompt", "source"} or previous[1] != example.split):
                raise ManimGPTError(f"Dataset split collision ({kind}): {previous[0]} and {example.id}")
        partitions[example.split].append(example)
    if len({example.id for example in examples}) != len(examples):
        raise ManimGPTError("Dataset IDs must be unique")
    return partitions
