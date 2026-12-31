import hashlib
import tarfile
from pathlib import Path

import httpx


class ChecksumError(RuntimeError):
    pass


def fetch(url: str, target: Path, sha256: str | None = None) -> Path:
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for block in response.iter_bytes():
                digest.update(block)
                file.write(block)
    if sha256 and digest.hexdigest() != sha256:
        partial.unlink()
        raise ChecksumError(f"{url}: expected {sha256}, got {digest.hexdigest()}")
    partial.rename(target)
    return target


def extract(archive: Path, target: Path) -> Path:
    if not target.exists():
        partial = target.with_name(target.name + ".part")
        with tarfile.open(archive) as tar:
            tar.extractall(partial, filter="data")
        partial.rename(target)
    return target
