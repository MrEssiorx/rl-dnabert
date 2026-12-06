"""Evaluate a completed fold on all eligible test centers in one pass."""

import argparse
from contextlib import closing
from dataclasses import asdict
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rloops_llm_research.segmentation import (
    DEFAULT_CONFIG, atomic_path, code_version, load_config, lock_directory, sha256, verify_preparation,
    write_json,
)
from rloops_llm_research.segmentation.metrics import binary_metrics, fit_gc_baseline, gc_metrics, peak_errors
from rloops_llm_research.segmentation.model import load_model, load_tokenizer
from rloops_llm_research.segmentation.splits import fold_roles
from rloops_llm_research.segmentation.training import make_loader, predict, training_device
from rloops_llm_research.segmentation.windows import read_peaks


def run(config: dict, test_fold: int, output: Path, summary: dict) -> None:
    data, settings = config["data"], config["training"]
    train_folds, validation_fold = fold_roles(config["split"]["n_folds"], test_fold)
    output_fold = output / f"fold_{test_fold}"
    history_path = output_fold / "history.csv"
    if not history_path.exists():
        raise FileNotFoundError(f"Training history is unavailable at {history_path}")

    with lock_directory(output_fold):
        history = pd.read_csv(history_path)
        if history.epoch.tolist() != list(range(1, settings["epochs"] + 1)):
            raise ValueError(f"Training is incomplete in {output_fold}")
        model_path = output_fold / "best_model.pt"
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        provenance = checkpoint["provenance"]
        if (
            provenance["config"] != config
            or provenance["windows_sha256"] != summary["windows_sha256"]
            or provenance["input_sha256"] != summary["input_sha256"]
            or provenance["test_fold"] != test_fold
            or provenance["validation_fold"] != validation_fold
            or provenance["train_folds"] != train_folds
        ):
            raise ValueError("Checkpoint does not match the prepared data, configuration and fold roles")
        best = history.loc[history.validation_ap.idxmax()]
        if best.epoch != checkpoint["epoch"] or not isclose(
            best.validation_ap, checkpoint["validation"]["model"]["average_precision"],
            rel_tol=1e-12, abs_tol=1e-15,
        ):
            raise ValueError("Checkpoint does not match the best validation epoch in history.csv")
        model_dir = Path(config["model"]["directory"])
        for name, expected_hash in provenance["model_files_sha256"].items():
            if name != "pytorch_model.bin" and sha256(model_dir / name) != expected_hash:
                raise ValueError(f"Model architecture or tokenizer file changed since training: {name}")

        device = training_device(settings["device"])
        tokenizer = load_tokenizer(model_dir)
        model = load_model(model_dir, pretrained=False)
        model.load_state_dict(checkpoint.pop("model"), strict=True)
        model.to(device=device, dtype=torch.float32)

        windows = pd.read_csv(output / "windows.csv")
        center_bp = config["window"]["center_bp"]
        train = windows[windows.selected & windows.fold.isin(train_folds)]
        validation = windows[windows.selected & (windows.fold == validation_fold)]
        test = windows[windows.valid_sequence & ~windows.boundary_excluded & (windows.fold == test_fold)]
        validation_results = checkpoint["validation"]
        baseline = fit_gc_baseline(train.gc_bp.to_numpy() / center_bp, train.positive_bp.to_numpy() / center_bp)
        validation_results["gc_baseline"] = gc_metrics(
            validation.positive_bp.to_numpy(), baseline.predict(validation.gc_bp.to_numpy() / center_bp),
            window_length=center_bp,
        )
        peaks = read_peaks(data["peaks"], data["chrom"])
        loader = make_loader(test, data["fasta"], peaks, tokenizer, settings["evaluation_batch_size"])
        with closing(loader.dataset):
            test_loss, starts, labels, scores = predict(model, loader, device)
        if not np.array_equal(starts, test.center_start.to_numpy()):
            raise ValueError("Test predictions are out of coordinate order")
        main_mask = test.selected.to_numpy()
        gc_scores = baseline.predict(test.gc_bp.to_numpy() / center_bp)
        test_results = {}
        for name, take, include_auc in [("main", main_mask, True), ("full", slice(None), False)]:
            test_results[name] = {
                "model": binary_metrics(labels[take], scores[take], include_roc_auc=include_auc),
                "gc_baseline": gc_metrics(
                    test.positive_bp.to_numpy()[take], gc_scores[take], window_length=center_bp,
                    include_roc_auc=include_auc,
                ),
                "windows": len(starts[take]),
                "bp": labels[take].size,
            }
        test_results["full"]["loss"] = test_loss

        errors = peak_errors(peaks[["start", "end"]].to_numpy(), starts, labels, scores)
        with atomic_path(output_fold / "predictions.npz") as path:
            with path.open("wb") as file:
                np.savez_compressed(
                    file, chrom=np.array(data["chrom"]), center_starts=starts,
                    labels=labels, scores=scores, main_mask=main_mask, gc_scores=gc_scores,
                )
        metrics = {
            "test_fold": test_fold, "validation_fold": validation_fold, "train_folds": train_folds,
            "best_epoch": int(best.epoch), "decision_threshold": 0.5,
            "validation": validation_results, "test": test_results,
            "gc_baseline_fit": asdict(baseline),
            "peak_errors": errors,
            "checkpoint_sha256": sha256(model_path),
            "predictions_sha256": sha256(output_fold / "predictions.npz"),
            "code": code_version(),
        }
        write_json(output_fold / "metrics.json", metrics)
        print(f"Evaluated {len(test)} full test windows ({main_mask.sum()} main) in {output_fold}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--fold", required=True, type=int, help="Held-out test fold (one-based)")
    args = parser.parse_args()
    contents, config, output = load_config(args.config)
    with lock_directory(output, shared=True):
        run(config, args.fold, output, verify_preparation(contents, config, output))


if __name__ == "__main__":
    main()
