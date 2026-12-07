"""Extract DNABERT-2 vectors and keep their peak metadata in one artifact."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.sources import REFERENCE
from ..dnabert2 import MODEL_DIR, REVISION, WEIGHTS_SHA256, load_embedding_encoder, load_tokenizer
from ..files import atomic_path, sha256
from ..intervals import CANONICAL_CHROMOSOMES
from ..sequences import attach_fasta

PEAK_EMBEDDINGS = Path("artifacts/dnabert2_embeddings.pt")
BACKGROUND_EMBEDDINGS = Path("artifacts/dnabert2_negative_embeddings.pt")
ANNOTATION_EMBEDDINGS = Path("artifacts/annotation_embeddings")


class SequenceDataset:
    def __init__(self, examples: pd.DataFrame):
        required = {"peak_id", "sequence"}
        missing = required - set(examples.columns)
        if missing:
            raise ValueError(f"missing columns {sorted(missing)}")
        self.examples = examples.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, str]:
        row = self.examples.iloc[index]
        return {
            "peak_id": str(row["peak_id"]),
            "sequence": str(row["sequence"]),
        }


class TokenizerCollator:
    """Tokenize DNA strings while carrying their identifiers separately."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def __call__(self, records: list[dict[str, str]]) -> dict[str, Any]:
        if not records:
            raise ValueError("cannot collate an empty batch")
        model_inputs = self.tokenizer(
            [record["sequence"].upper() for record in records],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        return {
            "model_inputs": model_inputs,
            "peak_ids": [record["peak_id"] for record in records],
        }


def extract_embeddings(
    windows: pd.DataFrame,
    fasta_path: str | Path,
    *,
    batch_size: int = 16,
    model_dir: Path = MODEL_DIR,
    device: str = "cuda",
) -> tuple[torch.Tensor, list[str]]:
    windows = windows.rename(columns={"chr": "chrom"})
    required = {"chrom", "window_start", "window_end", "peak_id"}
    missing = required - set(windows)
    if missing:
        raise ValueError(f"Missing window columns: {sorted(missing)}")
    if windows.empty or not windows["chrom"].isin(CANONICAL_CHROMOSOMES).all():
        raise ValueError("Expected windows on chr1-22, chrX or chrY")
    if not all(pd.api.types.is_integer_dtype(windows[name]) for name in ("window_start", "window_end")):
        raise ValueError("Window start and end must be integers")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    ids = windows["peak_id"]
    text_ids = ids.astype(str)
    if ids.isna().any() or text_ids.str.strip().eq("").any() or text_ids.duplicated().any():
        raise ValueError("Window IDs must be present and unique")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    weights = model_dir / "pytorch_model.bin"
    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError(f"{weights} does not match the pinned DNABERT-2 checkpoint")
    dataset = SequenceDataset(attach_fasta(windows, fasta_path))
    tokenizer = load_tokenizer(model_dir)
    model = load_embedding_encoder(model_dir).to(device)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=TokenizerCollator(tokenizer),
    )
    vectors: list[torch.Tensor] = []
    peak_ids: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch["model_inputs"].items()}
            hidden = model(**inputs)[0]
            mask = inputs["attention_mask"].unsqueeze(-1)
            vectors.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu())
            peak_ids.extend(batch["peak_ids"])
    return torch.cat(vectors, dim=0), peak_ids


def save_embeddings(
    path: Path, embeddings: torch.Tensor, metadata: pd.DataFrame, peak_ids: list[str]
) -> None:
    if peak_ids != metadata["peak_id"].astype(str).tolist():
        raise ValueError("Peak IDs differ between vectors and metadata")
    if embeddings.shape != (len(metadata), 768) or not torch.isfinite(embeddings).all():
        raise ValueError(f"Invalid embeddings: {embeddings.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        torch.save(
            {"embeddings": embeddings, "metadata_csv": metadata.to_csv(index=False),
             "checkpoint_revision": REVISION},
            temporary,
        )


def embed_windows(
    windows: pd.DataFrame,
    output: Path,
    *,
    fasta: Path = REFERENCE,
    batch_size: int = 16,
    model_dir: Path = MODEL_DIR,
    device: str = "cuda",
) -> torch.Size:
    """Extract and save vectors in the same order as the supplied window table."""
    windows = windows.rename(columns={"chr": "chrom"})
    vectors, ids = extract_embeddings(
        windows, fasta, batch_size=batch_size, model_dir=model_dir, device=device,
    )
    save_embeddings(output, vectors, windows, ids)
    return vectors.shape


def load_embeddings(path: Path = PEAK_EMBEDDINGS) -> tuple[torch.Tensor, pd.DataFrame]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["checkpoint_revision"] != REVISION:
        raise ValueError("Unexpected DNABERT-2 checkpoint revision")
    metadata = pd.read_csv(StringIO(payload["metadata_csv"]), dtype={"peak_id": str})
    metadata = metadata.rename(columns={"chr": "chrom"})
    embeddings = payload["embeddings"]
    if embeddings.shape != (len(metadata), 768) or not torch.isfinite(embeddings).all():
        raise ValueError(f"Invalid saved embeddings: {embeddings.shape}")
    return embeddings, metadata
