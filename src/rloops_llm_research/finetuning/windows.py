"""Regular FASTA windows and coverage by the union of narrowPeak intervals."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..intervals import CANONICAL_CHROMOSOMES, coverage_at, merge_intervals, read_bed
from ..sequences import IndexedFasta


def read_peaks(path: str | Path, chrom: str) -> pd.DataFrame:
    if chrom not in CANONICAL_CHROMOSOMES:
        raise ValueError(f"Expected a canonical nuclear chromosome, got {chrom}")
    peaks = read_bed(path)
    return peaks.loc[peaks.chrom == chrom].sort_values("start", kind="stable").reset_index(drop=True)


def make_windows(
    fasta: IndexedFasta,
    chrom: str,
    peaks: pd.DataFrame,
    *,
    input_bp: int = 2048,
    center_bp: int = 1024,
    strict_acgt: bool = True,
) -> pd.DataFrame:
    """Return all complete windows, including rows excluded by the sequence mask."""
    if chrom not in CANONICAL_CHROMOSOMES:
        raise ValueError(f"Expected a canonical nuclear chromosome, got {chrom}")
    if not 0 < center_bp <= input_bp or (input_bp - center_bp) % 2:
        raise ValueError("The input must have a positive center and equal integer flanks")

    size = fasta.index[chrom][0]
    intervals = peaks.loc[peaks.chrom == chrom, ["start", "end"]].to_numpy()
    if len(intervals) and (
        (intervals[:, 0] < 0).any() or (intervals[:, 1] > size).any()
        or (intervals[:, 0] >= intervals[:, 1]).any()
    ):
        raise ValueError(f"{chrom}: peak outside the chromosome or with non-positive width")

    input_starts = np.arange(0, size - input_bp + 1, center_bp, dtype=np.int64)
    input_ends = input_starts + input_bp
    centers = input_starts + (input_bp - center_bp) // 2
    edges = np.r_[centers, centers[-1] + center_bp] if len(centers) else centers
    gc_bp = np.empty(len(centers), dtype=np.int64)
    valid = np.empty(len(centers), dtype=bool)
    if len(input_starts):
        sequence = fasta.fetch(chrom, 0, int(input_ends[-1])).upper().encode("ascii")
        if strict_acgt:
            unexpected = set(sequence.translate(None, b"ACGTN"))
            if unexpected:
                raise ValueError(f"{chrom}: unexpected FASTA symbols {bytes(sorted(unexpected))!r}")

        # Work on bounded batches to avoid making whole-chromosome boolean arrays.
        bases = np.frombuffer(sequence, dtype=np.uint8)
        inputs = np.lib.stride_tricks.sliding_window_view(bases, input_bp)[::center_bp]
        for start in range(0, len(inputs), 4096):
            chunk = inputs[start:start + 4096]
            valid[start:start + len(chunk)] = ~(chunk == ord("N")).any(axis=1)
        center_bases = bases[edges[0]:edges[-1]].reshape(-1, center_bp)
        for start in range(0, len(center_bases), 4096):
            chunk = center_bases[start:start + 4096]
            gc_bp[start:start + len(chunk)] = ((chunk == ord("G")) | (chunk == ord("C"))).sum(axis=1)

    return pd.DataFrame({
        "chrom": chrom,
        "input_start": input_starts,
        "input_end": input_ends,
        "center_start": centers,
        "center_end": centers + center_bp,
        "valid_sequence": valid,
        "positive_bp": np.diff(coverage_at(edges, merge_intervals(intervals))),
        "gc_bp": gc_bp,
    })
