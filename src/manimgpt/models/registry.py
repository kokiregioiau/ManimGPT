from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path

from manimgpt.config import ManimGPTError, load_config


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    revision: str
    license: str
    format: str
    tokenizer: str
    status: str
    filename: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    quantization: str | None = None

    @property
    def download_url(self) -> str | None:
        # An adapter base is built locally by `manimgpt adapters gguf --base quantized`; it has no download.
        if self.filename and self.status != "adapter-base":
            return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"
        return None

    def local_path(self, project: Path) -> Path | None:
        return project / "models" / self.filename if self.filename else None

    def metadata(self, project: Path) -> dict:
        path = self.local_path(project)
        return {**asdict(self), "download_url": self.download_url,
                "local_bytes": path.stat().st_size if path and path.is_file() else None}

    def verify(self, project: Path) -> Path:
        path = self.local_path(project)
        if self.status not in {"inference", "adapter-base"} or path is None:
            raise ManimGPTError(f"{self.name} has no supported inference artifact")
        if not path.is_file():
            raise ManimGPTError(f"Missing model file {path}. See the README for setup.")
        if path.stat().st_size == self.size_bytes:
            with path.open("rb") as file:
                if file_digest(file, "sha256").hexdigest() == self.sha256:
                    return path
        raise ManimGPTError(f"Model does not match the pinned size and SHA-256: {path}")


def registry(project: Path) -> tuple[str, dict[str, Model]]:
    config = load_config(project, "models")
    return config["default"], {name: Model(name=name, **data) for name, data in config["models"].items()}
