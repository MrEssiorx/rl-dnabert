import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rloops_llm_research.segmentation.dataset import SegmentationCollator, WindowDataset, WindowExample
from rloops_llm_research.segmentation.splits import assign_folds, fold_roles
from rloops_llm_research.segmentation.windows import make_windows
from rloops_llm_research.sequences import IndexedFasta


class OffsetTokenizer:
    is_fast = True
    all_special_ids = [0, 1, 2]

    def __call__(self, sequences, **kwargs):
        assert sequences == ["ACGTACGT", "CCCCGGGG"]
        assert kwargs["padding"] and not kwargs["truncation"]
        return {
            "input_ids": np.array([[1, 7, 8, 9, 2], [1, 10, 11, 2, 0]]),
            "attention_mask": np.array([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
            "special_tokens_mask": np.array([[1, 0, 0, 0, 1], [1, 0, 0, 1, 1]]),
            "offset_mapping": np.array([
                [(0, 0), (0, 3), (3, 5), (5, 8), (0, 0)],
                [(0, 0), (0, 4), (4, 8), (0, 0), (0, 0)],
            ]),
        }


class SegmentationCoordinatesTest(unittest.TestCase):
    @staticmethod
    def write_fasta(directory, sequence):
        fasta = Path(directory) / "test.fa"
        fasta.write_text(f">chr14\n{sequence}\n", encoding="ascii")
        size = len(sequence)
        Path(f"{fasta}.fai").write_text(f"chr14\t{size}\t7\t{size}\t{size + 1}\n", encoding="ascii")
        return fasta

    def test_union_of_half_open_peaks_and_sequence_mask(self):
        peaks = pd.DataFrame({
            "chrom": ["chr14"] * 4, "start": [0, 3, 4, 11], "end": [2, 5, 9, 12],
        })
        with tempfile.TemporaryDirectory() as directory:
            fasta_path = self.write_fasta(directory, "acgtACGTACGTnCGTACGT")
            with IndexedFasta(fasta_path) as fasta:
                windows = make_windows(fasta, "chr14", peaks, input_bp=8, center_bp=4)
            self.assertEqual(windows.center_start.tolist(), [2, 6, 10, 14])
            self.assertEqual(windows.valid_sequence.tolist(), [True, True, False, False])
            self.assertEqual(windows.positive_bp.tolist(), [3, 3, 1, 0])
            dataset = WindowDataset(windows[windows.valid_sequence], fasta_path, peaks)
            example = dataset[0]
            self.assertEqual(example.sequence, "ACGTACGT")
            self.assertEqual(example.center_start, 2)
            np.testing.assert_array_equal(example.labels, [0, 1, 1, 1])
            dataset.close()

    def test_offsets_across_both_flanks_and_padding(self):
        examples = [
            WindowExample("chr14", 0, "ACGTACGT", 2, np.zeros(4, dtype=np.float32)),
            WindowExample("chr14", 8, "CCCCGGGG", 10, np.ones(4, dtype=np.float32)),
        ]
        batch = SegmentationCollator(OffsetTokenizer())(examples)
        torch.testing.assert_close(batch["bp_to_token"], torch.tensor([[1, 2, 2, 3], [1, 1, 2, 2]]))
        torch.testing.assert_close(batch["center_starts"], torch.tensor([2, 10]))
        self.assertEqual(batch["attention_mask"][1, -1].item(), 0)

        class TruncatedTokenizer(OffsetTokenizer):
            def __call__(self, sequences, **kwargs):
                result = super().__call__(sequences, **kwargs)
                result["offset_mapping"][0, 3, 1] = 7
                return result

        with self.assertRaisesRegex(ValueError, "uncovered"):
            SegmentationCollator(TruncatedTokenizer())(examples)

    def test_folds_have_disjoint_contexts_and_fixed_background(self):
        starts = np.array([22, 42, 102, 122, 182, 202])
        peaks = pd.DataFrame({"chrom": "chr14", "start": starts, "end": starts + 1})
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_fasta(directory, "ACGT" * 60)
            with IndexedFasta(path) as fasta:
                windows = make_windows(fasta, "chr14", peaks, input_bp=8, center_bp=4)

        split, bins = assign_folds(windows, peaks, 240, n_folds=3, bins_per_fold=1)
        repeat, _ = assign_folds(windows, peaks, 240, n_folds=3, bins_per_fold=1)
        self.assertEqual(len(bins), 3)
        self.assertEqual(split.boundary_excluded.sum(), 4)
        pd.testing.assert_series_equal(split.selected, repeat.selected)
        self.assertEqual(split[split.selected].groupby("fold").size().to_list(), [6, 6, 6])
        retained = split[~split.boundary_excluded]
        fold_changed = np.diff(retained.fold) != 0
        gap = retained.input_start.to_numpy()[1:] - retained.input_end.to_numpy()[:-1]
        self.assertTrue((gap[fold_changed] >= 4).all())
        self.assertEqual(fold_roles(3, 3), ([2], 1))


if __name__ == "__main__":
    unittest.main()
