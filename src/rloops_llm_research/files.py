"""Checksums and atomic writes for local files and downloaded inputs."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
import os
import shutil
import tempfile
from urllib.request import Request, urlopen


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def sha256(path: Path) -> str:
    return digest(path)


def matches(path: Path, expected: str, algorithm: str = "sha256") -> bool:
    return path.is_file() and digest(path, algorithm) == expected


@contextmanager
def atomic_path(path: Path):
    """Publish a file only after its contents have been written successfully."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def download(
    path: Path, url: str, expected: str, *, algorithm: str = "sha256",
    verify_only: bool = False, timeout: int = 60,
) -> bool:
    """Verify or fetch a pinned input. Return whether this call downloaded it."""
    if matches(path, expected, algorithm):
        return False
    if verify_only:
        raise ValueError(f"Missing or checksum mismatch: {path}; expected {algorithm} {expected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        request = Request(url, headers={"User-Agent": "rloops-research/1"})
        with urlopen(request, timeout=timeout) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
        actual = digest(temporary, algorithm)
        if actual != expected:
            raise ValueError(f"{url}: expected {algorithm} {expected}, downloaded {actual}")
    return True
