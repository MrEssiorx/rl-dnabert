"""Pinned configuration and provenance of a segmentation experiment."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
import fcntl
import json
import os
import subprocess
import tempfile
import tomllib


DEFAULT_CONFIG = Path("configs/drnh_chr14.toml")
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
WEIGHTS_SHA256 = "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba"
ROOT = Path(__file__).resolve().parents[3]


def load_config(path: Path) -> tuple[bytes, dict, Path]:
    contents = path.read_bytes()
    config = tomllib.loads(contents.decode())
    if config["model"]["revision"] != REVISION:
        raise ValueError(f"Configuration must pin DNABERT-2 revision {REVISION}")
    return contents, config, Path(config["output"]["directory"])


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def input_hashes(data: dict) -> dict:
    return {
        "fasta": sha256(Path(data["fasta"])),
        "fasta_index": sha256(Path(f"{data['fasta']}.fai")),
        "peaks": sha256(Path(data["peaks"])),
    }


def code_version() -> dict:
    def git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted([
                *Path(__file__).parent.glob("*.py"),
                *(ROOT / "scripts").glob("*_segmentation.py"),
                ROOT / "src/rloops_llm_research/sequences.py",
                ROOT / "pyproject.toml",
                ROOT / "uv.lock",
            ])
        },
    }


@contextmanager
def atomic_path(path: Path):
    """Publish a file only after its contents have been written successfully."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock_directory(path: Path, *, shared: bool = False):
    """Protect prepared inputs or a single fold from concurrent writes."""
    path.mkdir(parents=True, exist_ok=True)
    # A writable regular file allows exclusive locks on network filesystems.
    lock = path.with_name(f".{path.name}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing {path}") from error
        yield
    finally:
        os.close(fd)


def write_json(path: Path, value: dict) -> None:
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_preparation(contents: bytes, config: dict, output: Path) -> dict:
    if (output / "config.toml").read_bytes() != contents:
        raise ValueError(f"Configuration differs from {output / 'config.toml'}")
    summary = json.loads((output / "dataset_summary.json").read_text(encoding="utf-8"))
    if summary["windows_sha256"] != sha256(output / "windows.csv"):
        raise ValueError("windows.csv differs from the recorded preparation")
    if summary["input_sha256"] != input_hashes(config["data"]):
        raise ValueError("FASTA, FASTA index, or peak table differs from the recorded preparation")
    return summary
