import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import yaml


class ManimGPTError(Exception):
    pass


def load_config(project: Path, name: str) -> dict:
    path = project / "configs" / f"{name}.yaml"
    try:
        result = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ManimGPTError(f"Could not read {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ManimGPTError(f"Expected a mapping in {path}")
    return result


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
        for attempt in range(5):
            try:
                os.replace(temporary_path, path)
                break
            except PermissionError as exc:
                # Windows readers can briefly deny renaming an open report.
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                sleep(0.025 * 2**attempt)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
