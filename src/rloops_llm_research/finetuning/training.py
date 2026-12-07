"""FP32 training and base-wise inference for the pinned segmentation model."""

from math import ceil, isfinite
from pathlib import Path
from time import perf_counter
import random

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..files import atomic_path
from .dataset import SegmentationCollator, WindowDataset
from .evaluation import average_precision, binary_metrics, validation_threshold
from .model import SegmentationModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is configured but unavailable")
    return device


def make_loader(
    windows: pd.DataFrame,
    fasta: str,
    peaks: pd.DataFrame,
    tokenizer,
    batch_size: int,
    *,
    seed: int | None = None,
) -> DataLoader:
    if windows.empty:
        raise ValueError("Cannot construct a loader for an empty window selection")
    return DataLoader(
        WindowDataset(windows, fasta, peaks),
        batch_size=batch_size,
        collate_fn=SegmentationCollator(tokenizer),
        shuffle=seed is not None,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
    )


def _forward(model, batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    labels = batch["labels"].to(device)
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        bp_to_token=batch["bp_to_token"].to(device),
    )
    if logits.shape != labels.shape:
        raise ValueError(f"Expected logits with shape {labels.shape}, got {logits.shape}")
    return logits, labels


def _parameter_groups(model: SegmentationModel, settings: dict) -> list[dict]:
    groups = []
    for name, module in [("encoder", model.encoder), ("head", model.head)]:
        decay, no_decay = [], []
        for parameter in module.parameters():
            # DNABERT-2 and the head have only matrix weights, biases and LayerNorm scales.
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
        for parameters, weight_decay in [(decay, settings["weight_decay"]), (no_decay, 0.0)]:
            groups.append({"params": parameters, "lr": settings[f"{name}_lr"], "weight_decay": weight_decay})
    return groups


def _first_update_gradients(model: SegmentationModel) -> dict:
    values = {}
    for name, parameter in [
        ("word_embeddings", model.encoder.embeddings.word_embeddings.weight),
        ("first_attention", model.encoder.encoder.layer[0].attention.self.Wqkv.weight),
        ("head", model.head.weight),
    ]:
        if parameter.grad is None:
            raise RuntimeError(f"No gradient reached {name} on the first update")
        norm = float(torch.linalg.vector_norm(parameter.grad))
        if not isfinite(norm) or norm == 0:
            raise RuntimeError(f"Invalid first-update gradient for {name}: {norm}")
        values[name] = norm
    return values


def _train_epoch(model, loader, optimizer, scheduler, settings, device, epoch, first_gradients):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_bp, update_bp = 0.0, 0, 0
    norms = []
    for i, batch in enumerate(loader, start=1):
        logits, labels = _forward(model, batch, device)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        total = loss.item()
        if not isfinite(total):
            raise FloatingPointError(
                f"Non-finite train loss at epoch {epoch}, micro-batch {i}, "
                f"center starts {batch['center_starts'].tolist()}"
            )
        loss.backward()
        total_loss += total
        update_bp += labels.numel()
        total_bp += labels.numel()
        if i % settings["accumulation_steps"] == 0 or i == len(loader):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(update_bp)
            if epoch == 1 and not norms:
                first_gradients.update(_first_update_gradients(model))
            try:
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["max_gradient_norm"], error_if_nonfinite=True,
                )
            except RuntimeError as error:
                raise RuntimeError(f"Gradient clipping failed at epoch {epoch}, micro-batch {i}: {error}") from error
            gradient_norm = float(norm)
            norms.append(gradient_norm)
            last_lr = scheduler.get_last_lr()[::2]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update_bp = 0
    return total_loss / total_bp, norms, last_lr


@torch.inference_mode()
def predict(model, loader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return mean BCE, ordered center starts, binary labels and probabilities."""
    model.eval()
    total_loss, offset = 0.0, 0
    starts = np.empty(len(loader.dataset), dtype=np.int64)
    for i, batch in enumerate(loader):
        logits, labels = _forward(model, batch, device)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum").item()
        if not isfinite(loss):
            raise FloatingPointError(
                f"Non-finite evaluation loss at batch {i + 1}, center starts {batch['center_starts'].tolist()}"
            )
        total_loss += loss
        if i == 0:
            target = np.empty((len(starts), labels.shape[1]), dtype=np.uint8)
            scores = np.empty(target.shape, dtype=np.float32)
        end = offset + len(labels)
        starts[offset:end] = batch["center_starts"].numpy()
        target[offset:end] = batch["labels"].numpy()
        scores[offset:end] = logits.sigmoid().cpu().numpy()
        offset = end
    if offset != len(starts) or not np.all(np.diff(starts) > 0):
        raise ValueError("Inference did not traverse all centers once in coordinate order")
    return total_loss / target.size, starts, target, scores


def train_model(
    model: SegmentationModel,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    settings: dict,
    device: torch.device,
    output: Path,
    provenance: dict,
) -> None:
    optimizer = torch.optim.AdamW(
        _parameter_groups(model, settings),
        betas=tuple(settings["adam_betas"]), eps=settings["adam_eps"],
    )
    expected_updates = ceil(len(train_loader) / settings["accumulation_steps"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[settings["encoder_lr"]] * 2 + [settings["head_lr"]] * 2,
        total_steps=settings["epochs"] * expected_updates, pct_start=settings["pct_start"],
        anneal_strategy="cos", cycle_momentum=False, div_factor=settings["div_factor"],
        final_div_factor=settings["final_div_factor"],
    )

    history, best_ap, first_gradients = [], -np.inf, {}
    for epoch in range(1, settings["epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        encoder_lr_start, head_lr_start = scheduler.get_last_lr()[::2]
        t0 = perf_counter()
        train_loss, norms, (encoder_lr_end, head_lr_end) = _train_epoch(
            model, train_loader, optimizer, scheduler, settings, device, epoch, first_gradients,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = perf_counter() - t0
        if len(norms) != expected_updates:
            raise RuntimeError(f"Expected {expected_updates} AdamW updates, observed {len(norms)}")
        t0 = perf_counter()
        validation_loss, _, labels, scores = predict(model, validation_loader, device)
        validation_ap = average_precision(labels, scores)
        validation_seconds = perf_counter() - t0
        peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if not isfinite(validation_ap):
            raise FloatingPointError(f"Non-finite validation AP at epoch {epoch}")
        best = validation_ap > best_ap
        if best:
            best_ap = validation_ap
            with atomic_path(output / "best_model.pt") as path:
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation": {
                        "loss": validation_loss,
                        "model": binary_metrics(labels, scores),
                        "threshold": validation_threshold(labels, scores),
                    },
                    "first_update_gradient_norms": first_gradients,
                    "provenance": provenance,
                }, path)
        row = {
            "epoch": epoch, "optimizer_steps": len(norms),
            "train_loss": train_loss, "validation_loss": validation_loss,
            "validation_ap": validation_ap, "train_seconds": train_seconds,
            "validation_seconds": validation_seconds, "peak_cuda_bytes": peak_bytes,
            "train_windows_per_second": len(train_loader.dataset) / train_seconds,
            "validation_windows_per_second": len(validation_loader.dataset) / validation_seconds,
            "gradient_norm_mean": float(np.mean(norms)), "gradient_norm_max": max(norms),
            "encoder_lr_start": encoder_lr_start, "encoder_lr_end": encoder_lr_end,
            "head_lr_start": head_lr_start, "head_lr_end": head_lr_end, "best": best,
        }
        history.append(row)
        with atomic_path(output / "history.csv") as path:
            pd.DataFrame(history).to_csv(path, index=False)
        print(
            f"epoch {epoch}/{settings['epochs']} | train {train_seconds:.1f}s | "
            f"validation {validation_seconds:.1f}s | AP {validation_ap:.6f} | "
            f"peak CUDA bytes {peak_bytes} | {len(norms)} updates",
            flush=True,
        )
