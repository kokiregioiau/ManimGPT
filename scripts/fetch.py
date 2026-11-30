"""Download pinned inference assets or the separate training snapshot."""

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

from manimgpt.config import ManimGPTError, load_config, write_json
from manimgpt.models.registry import Model, registry
from manimgpt.training.assets import SNAPSHOT_FILES, snapshot_path, verify_asset

CHUNK_BYTES = 16 * 2**20


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch_backend(project: Path) -> None:
    config = load_config(project, "inference")
    executable = project / config["backend"]
    release = config["backend_release"]
    archive_hash = config["backend_archive_sha256"]
    runtime = executable.parent.parent
    runtime.mkdir(parents=True, exist_ok=True)
    archive = runtime / f"llama-{release}.zip"
    if not archive.is_file() or digest(archive) != archive_hash:
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release}/llama-{release}-bin-win-cpu-x64.zip"
        with TemporaryDirectory(dir=runtime) as directory:
            download = Path(directory) / "llama.zip"
            request = Request(url, headers={"User-Agent": "ManimGPT/setup"})
            with urlopen(request, timeout=30) as response, download.open("wb") as output:
                shutil.copyfileobj(response, output, length=2**20)
            if digest(download) != archive_hash:
                raise ManimGPTError(f"Unexpected archive checksum for llama.cpp {release}")
            download.replace(archive)
    if not executable.is_file():
        with ZipFile(archive) as bundle:
            bundle.extractall(executable.parent)
    version = subprocess.run([str(executable), "--version"], check=True, capture_output=True, text=True, timeout=20)
    output = version.stdout + version.stderr
    if f"build {release.removeprefix('b')}," not in output:
        raise ManimGPTError(f"Unexpected llama.cpp build at {executable}: {output.strip()}")
    print(output.strip(), flush=True)


def fetch_range(start: int, *, url: str, size: int, temporary: Path) -> int:
    end = min(start + CHUNK_BYTES, size) - 1
    expected_size = end - start + 1
    for attempt in range(3):
        request = Request(f"{url}?chunk={uuid4().hex}", headers={"Range": f"bytes={start}-{end}",
                                                                 "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=25) as response, temporary.open("r+b", buffering=0) as file:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ManimGPTError(f"Download host did not serve the requested range {start}-{end}")
                file.seek(start)
                remaining = expected_size
                while remaining:
                    block = response.read(min(remaining, 2**18))
                    if not block:
                        raise OSError(f"Download ended before byte {end}")
                    file.write(block)
                    remaining -= len(block)
                return expected_size
        except (OSError, ManimGPTError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download_asset(target: Path, url: str, size: int, verify) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        verify(target)
        return
    if shutil.disk_usage(target.parent).free < size:
        raise ManimGPTError(f"Insufficient free disk space for {target.name}")
    with TemporaryDirectory(prefix="fetch-", dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        if size <= CHUNK_BYTES:
            request = Request(url, headers={"User-Agent": "ManimGPT/setup"})
            with urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=2**20)
        else:
            with temporary.open("wb") as stream:
                stream.truncate(size)
            task = partial(fetch_range, url=url, size=size, temporary=temporary)
            with ThreadPoolExecutor(max_workers=4) as workers:
                downloaded = 0
                for count in workers.map(task, range(0, size, CHUNK_BYTES)):
                    downloaded += count
                    if downloaded % (CHUNK_BYTES * 4) == 0 or downloaded == size:
                        print(f"{target.name}: {downloaded:,}/{size:,} bytes", flush=True)
        verify(temporary)
        temporary.replace(target)


def fetch_model(project: Path, model: Model) -> None:
    target = model.local_path(project)
    download_asset(target, model.download_url, model.size_bytes,
                   partial(verify_asset, size=model.size_bytes, upstream_hash=model.sha256))
    print(f"Verified {target}", flush=True)


def fetch_training(project: Path, options: dict[str, Model]) -> None:
    model = options[load_config(project, "training")["backbone"]]
    folder = snapshot_path(project, model)
    base = f"https://huggingface.co/{model.repo}/resolve/{model.revision}/"
    files = {}
    for name, (size, upstream_hash) in SNAPSHOT_FILES.items():
        target = folder / name
        verify = partial(verify_asset, size=size, upstream_hash=upstream_hash)
        download_asset(target, base + name, size, verify)
        files[name] = {"size_bytes": size, "sha256": verify(target), "upstream_digest": upstream_hash}
        print(f"Verified {name}", flush=True)
    write_json(folder / "provenance.json", {"repo": model.repo, "revision": model.revision, "license": model.license,
                                            "files": files})


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    default, options = registry(project)
    parser = argparse.ArgumentParser(description=__doc__)
    inference_models = ", ".join(name for name, model in options.items() if model.status == "inference")
    parser.add_argument("models", nargs="*", metavar="MODEL", help=f"{inference_models}. Default: {default}")
    parser.add_argument("--training", action="store_true", help="fetch only the pinned safetensors training snapshot")
    args = parser.parse_args()
    if args.training and args.models:
        parser.error("choose --training or inference model names")
    names = list(dict.fromkeys(args.models or [default]))
    for name in names:
        if name not in options or options[name].status != "inference":
            parser.error(f"no inference artifact is configured for {name}")
    if sys.platform != "win32":
        parser.error("this installer targets the pinned Windows x64 CPU backend")
    try:
        if args.training:
            fetch_training(project, options)
        else:
            fetch_backend(project)
            for name in names:
                fetch_model(project, options[name])
    except (OSError, ManimGPTError, HTTPException, subprocess.SubprocessError) as exc:
        print(f"fetch: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
