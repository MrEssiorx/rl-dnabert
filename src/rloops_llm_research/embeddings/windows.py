"""Window selections used in the frozen DNABERT-2 embedding analysis."""

from pathlib import Path

import pandas as pd

from ..data.sources import ANNOTATION_PATHS, ENCODE_BLACKLIST, REFERENCE, RLBASE_PEAKS
from ..files import atomic_path
from ..intervals import CANONICAL_CHROMOSOMES, covered_bp, read_bed, read_narrowpeak, require_disjoint
from .background import BACKGROUND_BP, BACKGROUND_COUNT, BACKGROUND_SEED, background_windows

EMBEDDING_ANNOTATIONS = tuple(name for name in ANNOTATION_PATHS if name != "distal_intergenic")


def _source_table(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame = frame.rename(columns={"chr": "chrom"})
    required = {"chrom", "start", "end", "peak"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")

    table = frame.copy().reset_index(drop=True)
    table["source_row"] = table.index + 1  # one-based line number in narrowPeak
    table = table.loc[table["chrom"].isin(CANONICAL_CHROMOSOMES)].copy().reset_index(drop=True)
    for column in ("start", "end", "peak"):
        table[column] = pd.to_numeric(table[column], errors="raise").astype("int64")
    if ((table["start"] < 0) | (table["end"] <= table["start"])).any():
        raise ValueError(f"{source}: invalid peak coordinates")
    table["source"] = source
    table["peak_id"] = source + ":" + table["source_row"].astype(str)
    table["peak_length"] = table["end"] - table["start"]
    return table


def prepare_peak_table(
    s96: pd.DataFrame,
    drnh: pd.DataFrame,
    *,
    shared_threshold: float = 0.25,
) -> pd.DataFrame:
    """Return one row per primary-chromosome peak with overlap metadata.

    A peak is ``shared`` when bases covered by any peaks in the other dataset
    occupy at least ``shared_threshold`` of its own length. The two sides of
    an overlapping pair can consequently receive different group labels.
    """
    if not 0 < shared_threshold <= 1:
        raise ValueError("shared_threshold must be in (0, 1]")
    a = _source_table(s96, "S9.6")
    b = _source_table(drnh, "dRNH")
    require_disjoint(a)
    require_disjoint(b)
    for table, other, exclusive in ((a, b, "S9.6_only"), (b, a, "dRNH_only")):
        table["overlap_bp"] = covered_bp(table, other)
        table["overlap_fraction"] = table["overlap_bp"] / table["peak_length"]
        table["group"] = table["overlap_fraction"].ge(shared_threshold).map(
            {True: "shared", False: exclusive}
        )
    return pd.concat((a, b), ignore_index=True)


def crop_around_summit(peaks: pd.DataFrame, *, max_bp: int = 2560) -> pd.DataFrame:
    """Keep at most ``max_bp`` bases within each peak, centered on its summit.

    Short peaks remain whole. Near an edge, the window shifts to retain its
    full possible length. Original ``start``/``end`` coordinates are preserved.
    """
    if max_bp <= 0:
        raise ValueError("max_bp must be positive")
    required = {"start", "end", "peak"}
    missing = required - set(peaks.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")

    result = peaks.copy()
    starts, ends, summits = [], [], []
    for row in result.itertuples(index=False):
        start, end, offset = int(row.start), int(row.end), int(row.peak)
        if start < 0 or end <= start:
            raise ValueError(f"invalid peak coordinates [{start}, {end})")
        if not 0 <= offset < end - start:
            raise ValueError(f"summit offset {offset} outside peak [{start}, {end})")
        length = min(end - start, max_bp)
        summit = start + offset
        window_start = max(start, min(summit - length // 2, end - length))
        starts.append(window_start)
        ends.append(window_start + length)
        summits.append(summit)
    result["summit"] = summits
    result["window_start"] = starts
    result["window_end"] = ends
    result["window_length"] = result["window_end"] - result["window_start"]
    return result


def peak_windows(
    s96_path: Path = RLBASE_PEAKS["S9.6"],
    drnh_path: Path = RLBASE_PEAKS["dRNH"],
    *,
    shared_threshold: float = 0.25,
    max_bp: int = 2560,
) -> pd.DataFrame:
    peaks = prepare_peak_table(
        read_narrowpeak(s96_path), read_narrowpeak(drnh_path), shared_threshold=shared_threshold,
    )
    return crop_around_summit(peaks, max_bp=max_bp)


def annotation_windows(category: str) -> pd.DataFrame:
    intervals = read_bed(ANNOTATION_PATHS[category], chromosomes=CANONICAL_CHROMOSOMES).copy()
    intervals["interval_length"] = intervals["end"] - intervals["start"]
    if intervals.empty:
        raise ValueError(f"{category}: empty input")
    if category in {"z_dna", "gq"}:
        intervals = intervals.loc[intervals["interval_length"] >= 30].copy()
    if len(intervals) > 50_000:
        intervals = intervals.sample(n=50_000, random_state=2026).sort_index()
    intervals["peak_id"] = category + ":" + intervals.index.astype(str)
    intervals["source"] = category
    intervals["group"] = category
    intervals["window_length"] = intervals["interval_length"].clip(upper=2560)
    intervals["window_start"] = (
        intervals["start"] + (intervals["interval_length"] - intervals["window_length"]) // 2
    )
    intervals["window_end"] = intervals["window_start"] + intervals["window_length"]
    return intervals


def select_windows(
    selection: str,
    *,
    s96_path: Path = RLBASE_PEAKS["S9.6"],
    drnh_path: Path = RLBASE_PEAKS["dRNH"],
    fasta: Path = REFERENCE,
    blacklist: Path = ENCODE_BLACKLIST,
    window_bp: int = BACKGROUND_BP,
    count: int = BACKGROUND_COUNT,
    seed: int = BACKGROUND_SEED,
) -> pd.DataFrame:
    """Resolve a named embedding selection to its ordered window table."""
    if selection == "peaks":
        return peak_windows(s96_path, drnh_path)
    if selection == "background":
        windows, _ = background_windows(
            fasta, (s96_path, drnh_path), blacklist, window_bp=window_bp, count=count, seed=seed,
        )
        return windows
    if selection not in EMBEDDING_ANNOTATIONS:
        raise ValueError(f"Unknown embedding selection: {selection}")
    return annotation_windows(selection)


def write_windows(windows: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output) as temporary:
        windows.to_csv(temporary, index=False)
