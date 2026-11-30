"""Restore sharded model weights and verify their pinned checksums."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "models" / "large" / "manifest.json"
CHUNK_BYTES = 1024 * 1024


def _digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def restore_model(entry: dict) -> Path:
    model_directory = MANIFEST.parent
    target = (model_directory / entry["target"]).resolve()
    target.relative_to(PROJECT)

    if target.is_file():
        size, digest = _digest(target)
        if size == entry["size_bytes"] and digest == entry["sha256"]:
            print(f"Verified {target.relative_to(PROJECT)}")
            return target
        raise ValueError(f"Existing file does not match the pinned model checksum: {target}")

    parts = [model_directory / name for name in entry["parts"]]
    for part in parts:
        if not part.is_file():
            raise FileNotFoundError(f"Model part is missing: {part.relative_to(PROJECT)}. Run `git lfs pull` first.")

    temporary = target.with_name(f"{target.name}.restoring")
    if temporary.exists():
        raise FileExistsError(f"Remove or inspect the interrupted restore file first: {temporary}")

    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("xb") as output:
            for part in parts:
                with part.open("rb") as source:
                    while chunk := source.read(CHUNK_BYTES):
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
        if size != entry["size_bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError("The restored file differs from its pinned size or SHA-256 checksum.")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(f"Restored and verified {target.relative_to(PROJECT)} ({size:,} bytes)")
    return target


def main() -> int:
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        models = manifest["models"]
        if not isinstance(models, list) or not models:
            raise ValueError("The large-model manifest must contain at least one model.")
        for model in models:
            restore_model(model)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Model restoration failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
