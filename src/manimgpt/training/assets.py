import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from manimgpt.config import ManimGPTError
from manimgpt.models.registry import Model

SNAPSHOT_FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "config.json": (659, "e2aa18293b0dd66539341467fa454878a5adb2be"),
    "generation_config.json": (243, "c28f9c697cbc09f047434efec57556505af31111"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "model.safetensors": (988097824, "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"),
    "tokenizer.json": (7031645, "443909a61d429dff23010e5bddd28ff530edda00"),
    "tokenizer_config.json": (7305, "acee076f49bf3c0298e15de0909d1da7b392f0c3"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}


def snapshot_path(project: Path, model: Model) -> Path:
    return project / "models" / f"{model.name}-{model.revision[:12]}"


def verify_asset(path: Path, size: int, upstream_hash: str) -> str:
    if not path.is_file() or path.stat().st_size != size:
        raise ManimGPTError(f"Missing or wrong-sized training asset {path}. Run scripts/fetch.py --training.")
    sha = hashlib.sha256()
    git_hash = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False) if len(upstream_hash) == 40 else None
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            sha.update(block)
            if git_hash is not None:
                git_hash.update(block)
    if (git_hash or sha).hexdigest() != upstream_hash:
        raise ManimGPTError(f"Training asset checksum mismatch: {path}")
    return sha.hexdigest()


def verify_snapshot(folder: Path) -> dict[str, str]:
    return {name: verify_asset(folder / name, *spec) for name, spec in SNAPSHOT_FILES.items()}


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as stream:
        header_length = int.from_bytes(stream.read(8), "little")
        if not 0 < header_length <= 2**20:
            raise ManimGPTError("Unexpected safetensors header length")
        header = json.loads(stream.read(header_length))
    return {key: value for key, value in header.items() if key != "__metadata__"}


def tensor_inventory(path: Path) -> dict:
    tensors = safetensors_header(path)
    sizes = {key: math.prod(item["shape"]) for key, item in tensors.items()}
    layers = Counter()
    for key, count in sizes.items():
        match = re.match(r"model\.layers\.(\d+)\.", key)
        if match:
            layers[int(match[1])] += count
    return {"tensors": len(tensors), "parameters": sum(sizes.values()), "layer_parameters": dict(sorted(layers.items())),
            "stored_dtypes": sorted({item["dtype"] for item in tensors.values()}),
            "data_bytes": sum(item["data_offsets"][1] - item["data_offsets"][0] for item in tensors.values())}
