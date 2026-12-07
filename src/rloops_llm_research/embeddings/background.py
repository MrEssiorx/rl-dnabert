"""Tile canonical hg38 into 2-kb windows and sample R-loop negatives."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..intervals import (
    CANONICAL_CHROMOSOMES, merge_intervals, merged_by_chromosome, overlap_bounds, read_bed,
)
from ..sequences import IndexedFasta


BACKGROUND_BP = 2000
BACKGROUND_COUNT = 71_056
BACKGROUND_SEED = 2026


def background_windows(
    fasta_path: Path,
    positive_paths: tuple[Path, Path],
    blacklist_path: Path,
    *,
    window_bp: int,
    count: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    if window_bp <= 0 or count <= 0:
        raise ValueError("window_bp and count must be positive")
    positives = pd.concat([read_bed(path, chromosomes=CANONICAL_CHROMOSOMES) for path in positive_paths])
    positive_index = merged_by_chromosome(positives)
    blacklist_index = merged_by_chromosome(read_bed(blacklist_path, chromosomes=CANONICAL_CHROMOSOMES))
    empty = merge_intervals([])
    candidates: list[tuple[str, int, int]] = []
    stats = {"tiled": 0, "positive": 0, "blacklist": 0, "n_rich": 0}
    with IndexedFasta(fasta_path) as fasta:
        for chrom in CANONICAL_CHROMOSOMES:
            length = fasta.index[chrom][0]
            starts = np.arange(0, length - window_bp + 1, window_bp, dtype=np.int64)
            ends = starts + window_bp
            stats["tiled"] += len(starts)
            first, stop = overlap_bounds(*positive_index.get(chrom, empty).T, starts, ends)
            positive = first < stop
            first, stop = overlap_bounds(*blacklist_index.get(chrom, empty).T, starts, ends)
            blacklisted = ~positive & (first < stop)
            stats["positive"] += int(positive.sum())
            stats["blacklist"] += int(blacklisted.sum())
            eligible = starts[~(positive | blacklisted)]
            for start in eligible.tolist():
                end = start + window_bp
                if fasta.fetch(chrom, start, end).upper().count("N") > window_bp / 2:
                    stats["n_rich"] += 1
                    continue
                candidates.append((chrom, start, end))
    stats["eligible"] = len(candidates)
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} eligible windows, requested {count}")
    selected = random.Random(seed).sample(candidates, count)
    order = {chrom: index for index, chrom in enumerate(CANONICAL_CHROMOSOMES)}
    selected.sort(key=lambda row: (order[row[0]], row[1]))
    table = pd.DataFrame(selected, columns=["chrom", "start", "end"])
    table.insert(0, "peak_id", "negative:" + table.chrom + ":" + table.start.astype(str))
    return table.assign(
        window_start=table.start, window_end=table.end, window_length=window_bp,
        source="negative", group="negative",
    ), stats
