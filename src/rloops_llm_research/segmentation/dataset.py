"""Read labelled windows and map each central base to its BPE token."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

from ..sequences import IndexedFasta


WINDOW_COLUMNS = (
    "chrom", "input_start", "input_end", "center_start", "center_end", "positive_bp"
)
PEAK_COLUMNS = ("chrom", "start", "end")


@dataclass(frozen=True)
class WindowExample:
    chrom: str
    input_start: int
    sequence: str
    center_start: int
    labels: np.ndarray


class WindowDataset(Dataset[WindowExample]):
    """Return a forward-strand input and binary labels for its half-open center."""

    def __init__(self, windows: pd.DataFrame, fasta_path: str | Path, peaks: pd.DataFrame):
        self.windows = windows.loc[:, list(WINDOW_COLUMNS)].copy()
        self.fasta_path = Path(fasta_path)
        self._fasta: IndexedFasta | None = None
        self._fasta_pid: int | None = None
        self._peaks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for chrom, intervals in peaks.loc[:, list(PEAK_COLUMNS)].groupby("chrom"):
            sorted_intervals = intervals.sort_values("start")
            starts = np.array([index(start) for start in sorted_intervals["start"]], dtype=np.int64)
            ends = np.array([index(end) for end in sorted_intervals["end"]], dtype=np.int64)
            if np.any((starts < 0) | (ends <= starts)):
                raise ValueError(f"{chrom}: invalid peak coordinates")
            self._peaks[chrom] = (starts, np.maximum.accumulate(ends))

    def __len__(self) -> int:
        return len(self.windows)

    def close(self) -> None:
        if self._fasta is not None:
            self._fasta.close()
            self._fasta = None
            self._fasta_pid = None

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_fasta": None, "_fasta_pid": None}

    def __getitem__(self, item: int) -> WindowExample:
        chrom, *coordinates = self.windows.iloc[item]
        start, end, center_start, center_end, positive_bp = map(index, coordinates)
        location = f"{chrom}:[{start}, {end})"
        if not 0 <= start <= center_start < center_end <= end:
            raise ValueError(f"{location}: invalid center [{center_start}, {center_end})")

        # Each DataLoader process needs its own file position, including after fork.
        pid = os.getpid()
        if self._fasta_pid != pid:
            self.close()
            self._fasta = IndexedFasta(self.fasta_path)
            self._fasta_pid = pid
        sequence = self._fasta.fetch(chrom, start, end).upper()
        if set(sequence) - {"A", "C", "G", "T"}:
            raise ValueError(f"{location}: FASTA input contains bases outside ACGT")

        labels = np.zeros(center_end - center_start, dtype=np.float32)
        if chrom in self._peaks:
            starts, cumulative_ends = self._peaks[chrom]
            first = np.searchsorted(cumulative_ends, center_start, side="right")
            stop = np.searchsorted(starts, center_end, side="left")
            # Prefix maxima give sorted right edges without changing the union.
            for left, right in zip(starts[first:stop], cumulative_ends[first:stop], strict=True):
                labels[max(left - center_start, 0) : min(right, center_end) - center_start] = 1
        observed_positive_bp = int(labels.sum())
        if observed_positive_bp != positive_bp:
            raise ValueError(
                f"{location}: center has {observed_positive_bp} positive bp, expected {positive_bp}"
            )
        return WindowExample(chrom, start, sequence, center_start, labels)


class SegmentationCollator:
    """Dynamically pad BPE tokens and preserve one binary label per central base."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        if not tokenizer.is_fast:
            raise ValueError("Segmentation requires a fast tokenizer with offsets")
        self.tokenizer = tokenizer
        self.special_token_ids = set(tokenizer.all_special_ids)

    def __call__(self, batch: list[WindowExample]) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            [example.sequence for example in batch],
            padding=True,
            truncation=False,
            return_tensors="np",
            return_attention_mask=True,
            return_token_type_ids=False,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        maps = []
        for example, ids, attended, special, offsets in zip(
            batch,
            encoded["input_ids"],
            encoded["attention_mask"],
            encoded["special_tokens_mask"],
            encoded["offset_mapping"],
            strict=True,
        ):
            location = f"{example.chrom}:{example.input_start}"
            center_start = example.center_start - example.input_start
            center_end = center_start + len(example.labels)
            if not 0 <= center_start < center_end <= len(example.sequence):
                raise ValueError(f"{location}: center is outside the input")
            bp_to_token = np.full(len(example.labels), -1, dtype=np.int64)
            cursor = 0
            for token, ((left, right), token_id, keep, is_special) in enumerate(
                zip(offsets, ids, attended, special, strict=True)
            ):
                if not keep or is_special:
                    if left != 0 or right != 0:
                        raise ValueError(f"{location}: padding or special token {token} covers bases")
                    continue
                if token_id in self.special_token_ids or not cursor == left < right <= len(example.sequence):
                    raise ValueError(f"{location}: invalid offset [{left}, {right}) for token {token}")
                overlap_start = max(left, center_start)
                overlap_end = min(right, center_end)
                if overlap_start < overlap_end:
                    bp_to_token[overlap_start - center_start : overlap_end - center_start] = token
                cursor = right
            if cursor != len(example.sequence) or (bp_to_token < 0).any():
                raise ValueError(f"{location}: BPE offsets leave bases uncovered")
            maps.append(bp_to_token)

        return {
            "input_ids": torch.as_tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.as_tensor(encoded["attention_mask"], dtype=torch.long),
            "bp_to_token": torch.from_numpy(np.stack(maps)),
            "labels": torch.from_numpy(np.stack([example.labels for example in batch])),
            "center_starts": torch.tensor([example.center_start for example in batch]),
        }
