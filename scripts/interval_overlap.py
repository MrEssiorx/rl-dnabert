"""Count query intervals intersecting each annotation by at least one base.

Inputs are BED-like, tab-delimited files (plain or .gz), with chromosome,
0-based start and exclusive end in the first three columns. Extra columns are
ignored. narrowPeak can be passed without conversion. Only chr1-22, chrX and
chrY are retained. Annotation sets are independent: one query may count in
several categories. The denominator is the number of retained query intervals.

Run from repo/:
  python scripts/interval_overlap.py \
    --query S96=data/rlregions_S96.narrowPeak \
    --query dRNH=data/rlregions_dRNH.narrowPeak \
    --annotation promoter=data/annotations/promoter.bed \
    --annotation GWAS=data/annotations/gwas.bed \
    --output artifacts/overlaps.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from rloops_llm_research.intervals import CANONICAL_CHROMOSOMES, covered_bp, read_bed


def parse_named_file(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", action="append", type=parse_named_file, required=True, metavar="NAME=PATH")
    parser.add_argument("--annotation", action="append", type=parse_named_file, required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, help="CSV path; default: stdout")
    args = parser.parse_args()
    for kind in ("query", "annotation"):
        names = [name for name, _ in getattr(args, kind)]
        if len(names) != len(set(names)):
            parser.error(f"duplicate {kind} name")

    try:
        queries = {name: read_bed(path) for name, path in args.query}
        annotations = {
            name: read_bed(path, chromosomes=CANONICAL_CHROMOSOMES)
            for name, path in args.annotation
        }
        output = args.output.open("w", encoding="utf-8", newline="") if args.output else sys.stdout
        try:
            writer = csv.writer(output)
            writer.writerow(["query", "annotation", "query_intervals", "overlapping_query_intervals", "percent", "excluded_query_intervals"])
            for query_name, _ in args.query:
                all_rows = queries[query_name]
                rows = all_rows[all_rows.chrom.isin(CANONICAL_CHROMOSOMES)]
                total, excluded = len(rows), len(all_rows) - len(rows)
                if total == 0:
                    raise ValueError(f"{query_name}: no intervals remain on chr1-22, chrX or chrY")
                for annotation_name, _ in args.annotation:
                    hits = int((covered_bp(rows, annotations[annotation_name]) > 0).sum())
                    writer.writerow([query_name, annotation_name, total, hits, f"{100 * hits / total:.6f}", excluded])
        finally:
            if args.output:
                output.close()
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
