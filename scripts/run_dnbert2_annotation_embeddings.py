"""Extract one DNABERT-2 embedding per selected annotation interval."""

import argparse
from pathlib import Path

import pandas as pd

from rloops_llm_research.dnabert2_embeddings import extract_embeddings, save_embeddings
from rloops_llm_research.model_inputs import SequenceDataset
from rloops_llm_research.sequences import attach_fasta

ANNOTATIONS = Path("data/annotations")
INPUTS = {
    name: ANNOTATIONS / "gencode_v50_basic" / f"{name}.bed"
    for name in ("promoter", "5utr", "exon", "intron", "3utr", "downstream")
}
INPUTS.update({
    "pELS": ANNOTATIONS / "encode_v4_pELS.bed",
    "dELS": ANNOTATIONS / "encode_v4_dELS.bed",
    "z_dna": ANNOTATIONS / "flipons/z_dnaberthg38.primary.bed",
    "gq": ANNOTATIONS / "flipons/gq_dnaberthg38.primary.bed",
})
CHROMOSOMES = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def prepare_windows(category: str) -> pd.DataFrame:
    intervals = pd.read_csv(
        INPUTS[category], sep="\t", header=None, usecols=[0, 1, 2],
        names=["chr", "start", "end"],
    )
    intervals = intervals.loc[intervals["chr"].isin(CHROMOSOMES)].copy()
    intervals["interval_length"] = intervals["end"] - intervals["start"]
    if intervals.empty or (intervals["interval_length"] <= 0).any():
        raise ValueError(f"{category}: empty input or invalid BED interval")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=INPUTS)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    windows = prepare_windows(args.category)
    print(f"{args.category}: {len(windows):,} windows", flush=True)
    if args.prepare_only:
        return
    output = Path("artifacts/annotation_embeddings") / f"{args.category}.pt"
    if output.exists():
        raise FileExistsError(output)
    examples = attach_fasta(windows, "data/hg38.fa")
    embeddings, ids = extract_embeddings(SequenceDataset(examples), batch_size=16)
    save_embeddings(output, embeddings, windows, ids)
    print(f"Saved {tuple(embeddings.shape)} to {output}", flush=True)


if __name__ == "__main__":
    main()
