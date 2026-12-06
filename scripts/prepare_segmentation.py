"""Prepare the fixed dRNH segmentation folds without running a model."""

import argparse
from pathlib import Path

from rloops_llm_research.segmentation import (
    DEFAULT_CONFIG, atomic_path, code_version, input_hashes, load_config, lock_directory, sha256, write_json,
)
from rloops_llm_research.segmentation.splits import assign_folds, fold_roles
from rloops_llm_research.segmentation.windows import make_windows, read_peaks
from rloops_llm_research.sequences import IndexedFasta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()
    contents, config, output = load_config(args.config)
    data, window, split = config["data"], config["window"], config["split"]
    chrom = data["chrom"]

    with lock_directory(output):
        if any(output.glob("fold_*")):
            raise ValueError(f"Fold runs already exist under {output}. Keep their prepared dataset unchanged.")
        fingerprints = input_hashes(data)
        peaks = read_peaks(data["peaks"], chrom)
        with IndexedFasta(data["fasta"]) as fasta:
            size = fasta.index[chrom][0]
            windows = make_windows(fasta, chrom, peaks, **window)
        windows, bins = assign_folds(windows, peaks, size, **split)

        retained = windows.valid_sequence & ~windows.boundary_excluded
        fold_rows = []
        for test_fold in range(1, split["n_folds"] + 1):
            train_folds, validation_fold = fold_roles(split["n_folds"], test_fold)
            full = windows[retained & (windows.fold == test_fold)]
            main = full[full.selected]
            fold_rows.append({
                "test_fold": test_fold,
                "validation_fold": validation_fold,
                "train_folds": train_folds,
                "train_windows": int((windows.selected & windows.fold.isin(train_folds)).sum()),
                "validation_windows": int((windows.selected & (windows.fold == validation_fold)).sum()),
                "main_test_windows": len(main),
                "full_test_windows": len(full),
                "test_positive_windows": int((full.positive_bp > 0).sum()),
                "test_positive_bp": int(full.positive_bp.sum()),
            })

        with atomic_path(output / "windows.csv") as temp:
            windows.to_csv(temp, index=False)
        with atomic_path(output / "config.toml") as temp:
            temp.write_bytes(contents)
        summary = {
            "chrom": chrom, "chromosome_bp": size, "peak_count": len(peaks),
            "input_sha256": fingerprints, "windows_sha256": sha256(output / "windows.csv"),
            "code": code_version(), "complete_windows": len(windows),
            "sequence_excluded_windows": int((~windows.valid_sequence).sum()),
            "boundary_excluded_windows": int(windows.boundary_excluded.sum()),
            "retained_windows": int(retained.sum()),
            "covered_bp": int(retained.sum()) * window["center_bp"],
            "uncovered_bp": size - int(retained.sum()) * window["center_bp"],
            "selected_windows": int(windows.selected.sum()),
            "bins": bins.to_dict(orient="records"), "folds": fold_rows,
        }
        write_json(output / "dataset_summary.json", summary)

    for row in fold_rows:
        print("fold {test_fold}: {train_windows} train, {validation_windows} validation, "
              "{main_test_windows} main test, {full_test_windows} full test".format(**row))
    print(f"Prepared {output}")


if __name__ == "__main__":
    main()
