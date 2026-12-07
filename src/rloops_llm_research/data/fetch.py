"""Fetch or verify the pinned inputs and prepare the local FASTA index."""

import gzip
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ..dnabert2 import MODEL_DIR, MODEL_RUNTIME_FILES, WEIGHTS_SHA256, download_model
from ..files import atomic_path, download, matches
from .sources import (
    REFERENCE, REFERENCE_ARCHIVE, REFERENCE_INDEX, REFERENCE_SHA256,
    RLBASE_TABLE, RLBASE_TABLE_SHA256, SOURCE_GROUPS,
)

FETCH_GROUPS = (*SOURCE_GROUPS, "model")


def fetch_sources(groups: list[str] | tuple[str, ...], *, verify_only: bool = False) -> dict[Path, str]:
    outcomes = {}
    for group in dict.fromkeys(groups):
        if group == "model":
            marker = MODEL_DIR / "pytorch_model.bin"
            required = [MODEL_DIR / name for name in MODEL_RUNTIME_FILES]
            present = all(path.is_file() for path in required) and matches(marker, WEIGHTS_SHA256)
            if not present:
                if verify_only:
                    raise ValueError(f"Incomplete or mismatched DNABERT-2 snapshot: {MODEL_DIR}")
                download_model()
                if not all(path.is_file() for path in required) or not matches(marker, WEIGHTS_SHA256):
                    raise ValueError(f"Incomplete or mismatched DNABERT-2 snapshot: {MODEL_DIR}")
            outcomes[marker] = "Verified" if present else "Downloaded"
            continue

        for path, (url, checksum, algorithm) in SOURCE_GROUPS[group].items():
            downloaded = download(
                path, url, checksum, algorithm=algorithm, timeout=120, verify_only=verify_only,
            )
            outcomes[path] = "Downloaded" if downloaded else "Verified"
    return outcomes


def prepare_reference(*, verify_only: bool = False) -> tuple[Path, Path]:
    """Materialize hg38 and its .fai from the pinned archive."""
    if not matches(REFERENCE, REFERENCE_SHA256):
        if verify_only:
            raise ValueError(f"Missing or checksum mismatch: {REFERENCE}")
        fetch_sources(("genome",), verify_only=True)
        with atomic_path(REFERENCE) as temporary:
            with gzip.open(REFERENCE_ARCHIVE, "rb") as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            if not matches(temporary, REFERENCE_SHA256):
                raise ValueError("Extracted hg38.fa checksum mismatch")

    current_fai = (
        REFERENCE_INDEX.is_file() and REFERENCE_INDEX.stat().st_size > 0
        and REFERENCE_INDEX.stat().st_mtime_ns >= REFERENCE.stat().st_mtime_ns
    )
    if not current_fai:
        if verify_only:
            raise ValueError(f"Missing or stale FASTA index: {REFERENCE_INDEX}")
        if shutil.which("samtools") is None:
            raise RuntimeError("samtools is required to build the hg38 FASTA index")
        with TemporaryDirectory(dir=REFERENCE.parent) as directory:
            fasta = Path(directory) / REFERENCE.name
            fasta.symlink_to(REFERENCE.resolve())
            subprocess.run(["samtools", "faidx", str(fasta)], check=True)
            Path(f"{fasta}.fai").replace(REFERENCE_INDEX)
    return REFERENCE, REFERENCE_INDEX


def verify_rlbase_table() -> Path:
    if not matches(RLBASE_TABLE, RLBASE_TABLE_SHA256):
        raise ValueError(f"Missing or checksum mismatch: {RLBASE_TABLE}")
    return RLBASE_TABLE
