"""Independent preparation, training, and evaluation stages for one configuration."""

from contextlib import closing
from dataclasses import asdict
from math import isclose
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from ..dnabert2 import WEIGHTS_SHA256, load_tokenizer
from ..files import atomic_path, sha256
from ..sequences import IndexedFasta
from .provenance import code_version, input_hashes, load_config, lock_directory, verify_preparation, write_json
from .splits import assign_folds, fold_roles
from .windows import make_windows, read_peaks


def prepare(config_path: Path) -> None:
    contents, config, output = load_config(config_path)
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



def train(config_path: Path, test_fold: int) -> None:
    contents, config, output = load_config(config_path)
    with lock_directory(output, shared=True):
        summary = verify_preparation(contents, config, output)
        _train(config, test_fold, output, summary)


def _train(config: dict, test_fold: int, output: Path, summary: dict) -> None:
    import torch
    import transformers

    from .model import load_model
    from .training import make_loader, seed_everything, train_model, training_device

    data, settings = config["data"], config["training"]
    train_folds, validation_fold = fold_roles(config["split"]["n_folds"], test_fold)
    output_fold = output / f"fold_{test_fold}"
    with lock_directory(output_fold):
        history = output_fold / "history.csv"
        if history.exists() and len(pd.read_csv(history)) >= settings["epochs"]:
            raise ValueError(f"Training is already complete in {output_fold}")
        if history.exists():
            print(f"Restarting incomplete training in {output_fold} from the original model", flush=True)
        if any(settings[key] < 1 for key in (
            "epochs", "micro_batch_size", "accumulation_steps", "evaluation_batch_size",
        )):
            raise ValueError("Epochs and batch sizes must be positive")

        device = training_device(settings["device"])
        seed_everything(settings["seed"])
        windows = pd.read_csv(output / "windows.csv")
        selected = windows[windows.selected]
        train_windows = selected[selected.fold.isin(train_folds)]
        validation_windows = selected[selected.fold == validation_fold]
        peaks = read_peaks(data["peaks"], data["chrom"])
        model_dir = Path(config["model"]["directory"])
        provenance = {
            "config": config,
            "windows_sha256": summary["windows_sha256"],
            "input_sha256": summary["input_sha256"],
            "code": code_version(),
            "model_files_sha256": {
                path.name: sha256(path) for path in sorted([
                    *model_dir.glob("*.py"), *model_dir.glob("*.json"),
                    model_dir / "pytorch_model.bin",
                ])
            },
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "cuda": torch.version.cuda,
            },
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "train_folds": train_folds, "validation_fold": validation_fold, "test_fold": test_fold,
        }

        if provenance["model_files_sha256"]["pytorch_model.bin"] != WEIGHTS_SHA256:
            raise ValueError(f"Pretrained weights in {model_dir} differ from the pinned DNABERT-2 revision")

        tokenizer = load_tokenizer(model_dir, require_offsets=True)
        model = load_model(model_dir).to(device=device, dtype=torch.float32)
        train = make_loader(
            train_windows, data["fasta"], peaks, tokenizer,
            settings["micro_batch_size"], seed=settings["seed"],
        )
        validation = make_loader(
            validation_windows, data["fasta"], peaks, tokenizer, settings["evaluation_batch_size"],
        )
        with closing(train.dataset), closing(validation.dataset):
            train_model(model, train, validation, settings, device, output_fold, provenance)



def evaluate(config_path: Path, test_fold: int) -> None:
    contents, config, output = load_config(config_path)
    with lock_directory(output, shared=True):
        summary = verify_preparation(contents, config, output)
        _evaluate(config, test_fold, output, summary)


def _evaluate(config: dict, test_fold: int, output: Path, summary: dict) -> None:
    import torch

    from .evaluation import binary_metrics, fit_gc_baseline, gc_metrics, peak_errors
    from .model import load_model
    from .training import make_loader, predict, training_device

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
        tokenizer = load_tokenizer(model_dir, require_offsets=True)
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
