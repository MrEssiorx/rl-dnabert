"""Fetch pinned inputs and prepare reference and annotation files independently."""

import argparse
from pathlib import Path
import subprocess

from rloops_llm_research.data.fetch import FETCH_GROUPS, fetch_sources, prepare_reference, verify_rlbase_table
from rloops_llm_research.data.flipons import prepare_flipons
from rloops_llm_research.data.gencode import prepare_gencode
from rloops_llm_research.data.sources import GENCODE_DIR, GENCODE_GTF, REFERENCE_INDEX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    fetch = stages.add_parser("fetch", help="Download or check selected groups of source files")
    fetch.add_argument("groups", nargs="+", choices=FETCH_GROUPS)
    fetch.add_argument("--verify-only", action="store_true")
    reference = stages.add_parser("reference", help="Unpack and index the pinned hg38 reference")
    reference.add_argument("--verify-only", action="store_true")
    gencode = stages.add_parser("gencode", help="Build seven BEDs from an existing GENCODE GTF")
    gencode.add_argument("--gtf", type=Path, default=GENCODE_GTF)
    gencode.add_argument("--fai", type=Path, default=REFERENCE_INDEX)
    gencode.add_argument("--output-dir", type=Path, default=GENCODE_DIR)
    flipons = stages.add_parser("flipons", help="Lift the author BEDs to hg38")
    flipons.add_argument("--verify-only", action="store_true")
    stages.add_parser("verify-r-table", help="Check the manually supplied RLBase table")
    args = parser.parse_args()
    try:
        if args.stage == "fetch":
            for group in dict.fromkeys(args.groups):
                print(f"{'Verifying' if args.verify_only else 'Fetching'} {group}", flush=True)
                for path, outcome in fetch_sources((group,), verify_only=args.verify_only).items():
                    print(f"{outcome}: {path}")
            return
        if args.stage == "reference":
            outputs = prepare_reference(verify_only=args.verify_only)
        elif args.stage == "gencode":
            outputs = prepare_gencode(args.gtf, args.fai, args.output_dir)
        elif args.stage == "flipons":
            outputs = prepare_flipons(verify_only=args.verify_only)
        else:
            outputs = (verify_rlbase_table(),)
        for path in outputs:
            print(f"Ready: {path}")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
