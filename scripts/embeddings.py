"""Materialize peak, background, or annotation windows and run frozen DNABERT-2."""

import argparse
from pathlib import Path

import pandas as pd

from rloops_llm_research.data.sources import ENCODE_BLACKLIST, REFERENCE, RLBASE_PEAKS
from rloops_llm_research.dnabert2 import MODEL_DIR
from rloops_llm_research.embeddings.background import BACKGROUND_BP, BACKGROUND_COUNT, BACKGROUND_SEED
from rloops_llm_research.embeddings.windows import EMBEDDING_ANNOTATIONS, select_windows, write_windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("windows", help="Materialize an ordered window CSV")
    prepare.add_argument("selection", choices=("peaks", "background", *EMBEDDING_ANNOTATIONS))
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--s96", type=Path, default=RLBASE_PEAKS["S9.6"])
    prepare.add_argument("--drnh", type=Path, default=RLBASE_PEAKS["dRNH"])
    background = prepare.add_argument_group("background selection")
    background.add_argument("--fasta", type=Path, default=REFERENCE)
    background.add_argument("--blacklist", type=Path, default=ENCODE_BLACKLIST)
    background.add_argument("--window-bp", type=int, default=BACKGROUND_BP)
    background.add_argument("--count", type=int, default=BACKGROUND_COUNT)
    background.add_argument("--seed", type=int, default=BACKGROUND_SEED)
    extract = commands.add_parser("extract", help="Read a window CSV and compute embeddings")
    extract.add_argument("--windows", type=Path, required=True,
                         help="CSV with peak_id, chrom, window_start and window_end")
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--fasta", type=Path, default=REFERENCE)
    extract.add_argument("--batch-size", type=int, default=16)
    extract.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    extract.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "windows":
        windows = select_windows(
            args.selection, s96_path=args.s96, drnh_path=args.drnh, fasta=args.fasta,
            blacklist=args.blacklist, window_bp=args.window_bp, count=args.count, seed=args.seed,
        )
        write_windows(windows, args.output)
        print(f"Saved {len(windows):,} windows to {args.output}")
    else:
        from rloops_llm_research.embeddings.extraction import embed_windows

        windows = pd.read_csv(args.windows, dtype={"peak_id": str})
        count, dimensions = embed_windows(
            windows, args.output, fasta=args.fasta, batch_size=args.batch_size,
            model_dir=args.model_dir, device=args.device,
        )
        print(f"Saved {count} x {dimensions} embeddings to {args.output}", flush=True)


if __name__ == "__main__":
    main()
