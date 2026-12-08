"""Pinned configuration and provenance of a segmentation experiment."""

from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import subprocess
import tomllib

from ..dnabert2 import REVISION
from ..files import atomic_path, sha256

DEFAULT_CONFIG = Path("configs/drnh_chr14.toml")
ROOT = Path(__file__).resolve().parents[3]


def load_config(path: Path) -> tuple[bytes, dict, Path]:
    contents = path.read_bytes()
    config = tomllib.loads(contents.decode())
    if config["model"]["revision"] != REVISION:
        raise ValueError(f"Configuration must pin DNABERT-2 revision {REVISION}")
    return contents, config, Path(config["output"]["directory"])


def input_hashes(data: dict) -> dict:
    return {
        "fasta": sha256(Path(data["fasta"])),
        "fasta_index": sha256(Path(f"{data['fasta']}.fai")),
        "peaks": sha256(Path(data["peaks"])),
    }


def code_version() -> dict:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False,
            )
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    submitted_commit = os.environ.get("RLOOPS_CODE_COMMIT")
    return {
        "commit": submitted_commit or git("rev-parse", "HEAD"),
        "status": None if submitted_commit else git("status", "--short"),
        "sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted([
                *Path(__file__).parent.glob("*.py"),
                ROOT / "scripts/finetuning.py",
                *(Path(__file__).resolve().parents[1] / name for name in
                  ("dnabert2.py", "files.py", "intervals.py", "sequences.py")),
                ROOT / "pyproject.toml",
                ROOT / "uv.lock",
            ])
        },
    }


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
