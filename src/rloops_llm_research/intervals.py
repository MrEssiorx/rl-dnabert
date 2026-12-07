"""Operations on 0-based, half-open genomic intervals."""

from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_CHROMOSOMES = tuple(f"chr{i}" for i in (*range(1, 23), "X", "Y"))
COORDINATES = ("chrom", "start", "end")
NARROWPEAK_COLUMNS = [
    *COORDINATES, "name", "score", "strand", "signalValue", "pValue", "qValue", "peak",
]


def read_bed(path: str | Path, *, chromosomes=None) -> pd.DataFrame:
    """Read the first three BED columns in file order, with optional contig selection."""
    try:
        table = pd.read_csv(
            path, sep="\t", header=None, names=list(COORDINATES), usecols=range(3),
            dtype=str, comment="#", keep_default_na=False,
        )
    except pd.errors.EmptyDataError:
        table = pd.DataFrame(columns=COORDINATES)
    table = table.loc[~table.chrom.str.startswith(("track ", "browser "), na=False)]
    if table.loc[:, list(COORDINATES)].isna().any(axis=None) or table.chrom.eq("").any():
        raise ValueError(f"{path}: expected three tab-separated BED columns")
    if chromosomes is not None:
        table = table.loc[table.chrom.isin(chromosomes)]
    try:
        table = table.astype({"start": "int64", "end": "int64"})
    except ValueError as error:
        raise ValueError(f"{path}: BED coordinates must be integers") from error
    if ((table.start < 0) | (table.end <= table.start)).any():
        raise ValueError(f"{path}: invalid half-open BED interval")
    return table


def read_narrowpeak(path: str | Path) -> pd.DataFrame:
    """Keep all ten columns, including a summit offset of -1 when absent."""
    return pd.read_csv(path, sep="\t", header=None, names=NARROWPEAK_COLUMNS)


def require_disjoint(table: pd.DataFrame) -> None:
    """Check that intervals in each chromosome may touch but do not overlap."""
    for chrom, rows in table.groupby("chrom", sort=False):
        starts, ends = rows.sort_values("start")[["start", "end"]].to_numpy().T
        if np.any(ends[:-1] > starts[1:]):
            raise ValueError(f"Overlapping intervals within one dataset on {chrom}")


def merge_intervals(intervals) -> np.ndarray:
    """Return sorted start/end pairs for the union on one chromosome."""
    coordinates = np.asarray(intervals, dtype=np.int64).reshape(-1, 2)
    if not len(coordinates):
        return coordinates
    coordinates = coordinates[np.argsort(coordinates[:, 0], kind="stable")]
    starts, ends = coordinates.T
    max_ends = np.maximum.accumulate(ends)
    begins = np.r_[0, np.flatnonzero(starts[1:] > max_ends[:-1]) + 1]
    return np.column_stack((starts[begins], max_ends[np.r_[begins[1:] - 1, len(ends) - 1]]))


def overlap_bounds(starts, search_ends, query_starts, query_ends):
    """Candidate slice(s) in sorted starts and nondecreasing search ends.

    Pass interval ends when they are sorted, or their prefix maxima when
    intervals can nest. In the latter case, check each candidate's actual end.
    """
    return (
        np.searchsorted(search_ends, query_starts, side="right"),
        np.searchsorted(starts, query_ends, side="left"),
    )


def overlap_bp(start, end, other_start, other_end):
    """Length of intersection for one pair or broadcastable arrays of pairs."""
    return np.maximum(0, np.minimum(end, other_end) - np.maximum(start, other_start))


def coverage_at(edges: np.ndarray, merged: np.ndarray) -> np.ndarray:
    """Bases in sorted, merged intervals strictly to the left of each edge."""
    start, end = merged.T
    covered = np.zeros_like(edges, dtype=np.int64)
    for sign, points in ((1, start), (-1, end)):
        count = np.searchsorted(points, edges)
        covered += sign * (edges * count - np.r_[0, points.cumsum()][count])
    return covered


def merged_by_chromosome(table: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        chrom: merge_intervals(rows[["start", "end"]])
        for chrom, rows in table.groupby("chrom", sort=False)
    }


def covered_bp(queries: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Per query, count bases covered by the union of targets on its chromosome."""
    covered = np.zeros(len(queries), dtype=np.int64)
    merged = merged_by_chromosome(targets)
    for chrom, positions in queries.groupby("chrom", sort=False).indices.items():
        if chrom in merged:
            starts, ends = queries.iloc[positions][["start", "end"]].to_numpy().T
            covered[positions] = coverage_at(ends, merged[chrom]) - coverage_at(starts, merged[chrom])
    return covered


def find_overlaps(queries: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Return intersecting row positions and pairwise bp; duplicate rows count separately."""
    target_groups = targets.groupby("chrom", sort=False).indices
    target_coordinates = targets[["start", "end"]].to_numpy()
    query_coordinates = queries[["start", "end"]].to_numpy()
    query_rows, target_rows, lengths = [], [], []
    for chrom, query_positions in queries.groupby("chrom", sort=False).indices.items():
        if chrom not in target_groups:
            continue
        target_positions = target_groups[chrom]
        order = np.argsort(target_coordinates[target_positions, 0], kind="stable")
        target_positions = target_positions[order]
        starts, ends = target_coordinates[target_positions].T
        left, right = query_coordinates[query_positions].T
        first, stop = overlap_bounds(starts, np.maximum.accumulate(ends), left, right)
        for i in np.flatnonzero(first < stop):
            candidates = slice(first[i], stop[i])
            bp = overlap_bp(left[i], right[i], starts[candidates], ends[candidates])
            hits = bp > 0
            query_rows.extend([query_positions[i]] * int(hits.sum()))
            target_rows.extend(target_positions[candidates][hits])
            lengths.extend(bp[hits])
    return pd.DataFrame({"query": query_rows, "target": target_rows, "bp": lengths}, dtype="int64")


def max_overlap_bp(queries: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Per query, return its largest intersection with a single target row."""
    pairs = find_overlaps(queries, targets)
    maximum = np.zeros(len(queries), dtype=np.int64)
    np.maximum.at(maximum, pairs["query"].to_numpy(), pairs["bp"].to_numpy())
    return maximum


def interval_mask(merged: np.ndarray, start: int, end: int) -> np.ndarray:
    """Mask a coordinate slice using sorted, merged intervals on its chromosome."""
    starts, ends = merged.T
    first, stop = overlap_bounds(starts, ends, start, end)
    mask = np.zeros(end - start, dtype=np.float32)
    for left, right in merged[first:stop]:
        mask[max(left - start, 0):min(right, end) - start] = 1
    return mask
