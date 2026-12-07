"""Half-open coordinate operations shared by the peak and window analyses."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from rloops_llm_research.intervals import (
    CANONICAL_CHROMOSOMES,
    COORDINATES,
    covered_bp,
    find_overlaps,
    interval_mask,
    max_overlap_bp,
    merge_intervals,
    read_bed,
    read_narrowpeak,
)


class IntervalTests(unittest.TestCase):
    def test_pairwise_sum_union_and_single_row_max_are_distinct(self):
        queries = pd.DataFrame([("chr1", 0, 100), ("chr1", 100, 110), ("chr2", 0, 100)],
                               columns=COORDINATES, index=[10, 20, 40])
        targets = pd.DataFrame([("chr1", 30, 70), ("chr1", 10, 40)],
                               columns=COORDINATES, index=[60, 50])
        pairs = find_overlaps(queries, targets)
        self.assertEqual(list(pairs.itertuples(index=False, name=None)), [(0, 1, 30), (0, 0, 40)])
        self.assertEqual(int(pairs.bp.sum()), 70)
        self.assertEqual(covered_bp(queries, targets).tolist(), [60, 0, 0])
        self.assertEqual(max_overlap_bp(queries, targets).tolist(), [40, 0, 0])

    def test_nested_targets_use_actual_ends_and_touching_edges_do_not_overlap(self):
        targets = pd.DataFrame([("chr1", 0, 20), ("chr1", 2, 4), ("chr1", 15, 20)],
                               columns=COORDINATES)
        queries = pd.DataFrame([("chr1", 4, 15), ("chr1", 20, 25)], columns=COORDINATES)
        pairs = find_overlaps(queries, targets)
        self.assertEqual(list(pairs.itertuples(index=False, name=None)), [(0, 0, 11)])
        merged = merge_intervals([(5, 6), (0, 4), (6, 8), (2, 3)])
        self.assertEqual(merged.tolist(), [[0, 4], [5, 8]])
        self.assertEqual(interval_mask(merged, 2, 9).tolist(), [1, 1, 0, 1, 1, 1, 0])
        self.assertEqual(covered_bp(queries, targets.iloc[:0]).tolist(), [0, 0])

    def test_readers_keep_contigs_unless_filtered_and_preserve_missing_summit(self):
        with TemporaryDirectory() as directory:
            bed = Path(directory) / "regions.bed"
            bed.write_text("track name=example\n# comment\nchr1\t1\t5\nchrM\t2\t6\n")
            self.assertEqual(read_bed(bed).chrom.tolist(), ["chr1", "chrM"])
            self.assertEqual(read_bed(bed, chromosomes=CANONICAL_CHROMOSOMES).chrom.tolist(), ["chr1"])
            peak = Path(directory) / "regions.narrowPeak"
            peak.write_text("chr1\t1\t5\tpeak_01\t0\t.\t0\t0\t0\t-1\n")
            self.assertEqual(read_narrowpeak(peak).peak.tolist(), [-1])


if __name__ == "__main__":
    unittest.main()
