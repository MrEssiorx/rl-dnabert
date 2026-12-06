"""Train one fold and select its checkpoint using validation AP."""

import argparse
from contextlib import closing
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
import transformers

from rloops_llm_research.segmentation import (
    DEFAULT_CONFIG, WEIGHTS_SHA256, code_version, load_config, lock_directory, sha256, verify_preparation,
)
from rloops_llm_research.segmentation.model import load_model, load_tokenizer
from rloops_llm_research.segmentation.splits import fold_roles
from rloops_llm_research.segmentation.training import make_loader, seed_everything, train_model, training_device
from rloops_llm_research.segmentation.windows import read_peaks


def run(config: dict, test_fold: int, output: Path, summary: dict) -> None:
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

        tokenizer = load_tokenizer(model_dir)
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
