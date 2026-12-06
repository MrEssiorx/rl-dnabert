"""Peak-balanced bins, disjoint input contexts, and fixed 1:2 samples."""

import numpy as np
import pandas as pd


def peak_bin_edges(
    center_starts: np.ndarray,
    center_ends: np.ndarray,
    peaks: pd.DataFrame,
    chromosome_length: int,
    n_bins: int,
    *,
    first_center: int,
    window_count: int,
    step: int,
) -> np.ndarray:
    """Partition full-grid centers by the first eligible center intersecting each peak."""
    if window_count < n_bins:
        raise ValueError(f"Only {window_count} windows for {n_bins} bins")
    left = np.searchsorted(center_ends, peaks.start, side="right")
    right = np.searchsorted(center_starts, peaks.end, side="left")
    first_windows = np.sort((center_starts[left[left < right]] - first_center) // step)
    if len(first_windows) < n_bins:
        raise ValueError(f"Only {len(first_windows)} peaks intersect eligible centers for {n_bins} bins")
    ranks = np.cumsum([len(group) for group in np.array_split(first_windows, n_bins)])[:-1]
    cut_windows = (first_windows[ranks - 1] + first_windows[ranks] + 1) // 2
    previous = 0
    for i, cut in enumerate(cut_windows):
        cut_windows[i] = previous = np.clip(cut, previous + 1, window_count - n_bins + i + 1)
    return np.r_[0, first_center + cut_windows * step, chromosome_length]


def balance_bins(valid_window_counts: np.ndarray, n_folds: int, bins_per_fold: int) -> np.ndarray:
    """Return one-based fold numbers, indexed by zero-based bin number."""
    if n_folds < 3 or bins_per_fold < 1 or len(valid_window_counts) != n_folds * bins_per_fold:
        raise ValueError("At least three folds and exactly n_folds * bins_per_fold bins are required")
    fold = np.empty(len(valid_window_counts), dtype=np.int64)
    total_windows = np.zeros(n_folds, dtype=np.int64)
    total_bins = np.zeros(n_folds, dtype=np.int64)
    for bin_index in np.argsort(-valid_window_counts, kind="stable"):
        least_full = min(
            (f for f in range(n_folds) if total_bins[f] < bins_per_fold),
            key=lambda f: (total_windows[f], f),
        )
        fold[bin_index] = least_full + 1
        total_windows[least_full] += valid_window_counts[bin_index]
        total_bins[least_full] += 1
    return fold


def boundary_exclusions(fold: np.ndarray) -> np.ndarray:
    """Mark one eligible input on either side of each fold change."""
    changes = np.flatnonzero(fold[1:] != fold[:-1])
    excluded = np.zeros(len(fold), dtype=bool)
    excluded[changes] = True
    excluded[changes + 1] = True
    return excluded


def assign_folds(
    windows: pd.DataFrame,
    peaks: pd.DataFrame,
    chromosome_length: int,
    *,
    n_folds: int = 5,
    bins_per_fold: int = 4,
    negative_ratio: int = 2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all window masks and bin coordinates, and validate separation."""
    windows = windows.copy()
    eligible = windows.valid_sequence.to_numpy()
    if not eligible.any() or negative_ratio < 1:
        raise ValueError("Eligible windows and a positive negative-window ratio are required")
    n_bins = n_folds * bins_per_fold
    starts, ends = windows.center_start.to_numpy(), windows.center_end.to_numpy()
    step = int(ends[0] - starts[0])
    edges = peak_bin_edges(
        starts[eligible], ends[eligible], peaks, chromosome_length, n_bins,
        first_center=int(starts[0]), window_count=len(starts), step=step,
    )
    bin_indices = np.searchsorted(edges[1:-1], (starts + ends) // 2, side="right")
    valid_counts = np.bincount(bin_indices[eligible], minlength=n_bins)
    mapping = balance_bins(valid_counts, n_folds, bins_per_fold)

    fold = mapping[bin_indices]
    excluded = np.zeros(len(windows), dtype=bool)
    excluded[eligible] = boundary_exclusions(fold[eligible])
    retained = eligible & ~excluded
    retained_folds = fold[retained]
    input_starts = windows.input_start.to_numpy()[retained]
    input_ends = windows.input_end.to_numpy()[retained]
    crossing = retained_folds[:-1] != retained_folds[1:]
    if np.any(input_starts[1:][crossing] - input_ends[:-1][crossing] < step):
        raise ValueError("The gap between different folds is shorter than one stride")
    for peak, a, b in zip(
        peaks.itertuples(index=False),
        np.searchsorted(input_ends, peaks.start, side="right"),
        np.searchsorted(input_starts, peaks.end, side="left"),
    ):
        if len(set(retained_folds[a:b])) > 1:
            raise ValueError(f"{peak.chrom}:{peak.start}-{peak.end} intersects inputs of multiple folds")

    positive = windows.positive_bp.to_numpy() > 0
    selected = np.zeros(len(windows), dtype=bool)
    for f in range(1, n_folds + 1):
        member = retained & (fold == f)
        positives = member & positive
        negatives = np.flatnonzero(member & ~positive)
        n_positive = int(positives.sum())
        n_negative = negative_ratio * n_positive
        if n_positive == 0 or len(negatives) < n_negative:
            raise ValueError(f"Fold {f}: {n_positive} positive and {len(negatives)} negative windows")
        selected[positives] = True
        rng = np.random.default_rng(seed + f)
        selected[rng.choice(negatives, size=n_negative, replace=False)] = True

    windows = windows.assign(
        bin=bin_indices + 1, fold=fold, boundary_excluded=excluded, selected=selected,
    )
    bins = pd.DataFrame({
        "bin": np.arange(1, n_bins + 1),
        "start": edges[:-1], "end": edges[1:],
        "fold": mapping, "valid_windows": valid_counts,
    })
    return windows, bins


def fold_roles(n_folds: int, test_fold: int) -> tuple[list[int], int]:
    if not 1 <= test_fold <= n_folds:
        raise ValueError(f"Expected a test fold between 1 and {n_folds}, got {test_fold}")
    validation_fold = test_fold % n_folds + 1
    return [f for f in range(1, n_folds + 1) if f not in (test_fold, validation_fold)], validation_fold
