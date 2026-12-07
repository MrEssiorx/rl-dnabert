"""Loading policies for the pinned DNABERT-2 checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn
    from transformers import PreTrainedTokenizerBase

MODEL_ID = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
MODEL_DIR = Path("data/models/DNABERT-2-117M") / REVISION
WEIGHTS_SHA256 = "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba"

MODEL_RUNTIME_FILES = (
    "config.json", "configuration_bert.py", "tokenizer.json", "tokenizer_config.json",
    "bert_layers.py", "bert_padding.py", "flash_attn_triton.py",
)


def download_model(model_dir: Path = MODEL_DIR) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=model_dir)


def load_tokenizer(model_dir: Path = MODEL_DIR, *, require_offsets: bool = False) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    if require_offsets:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
        if not tokenizer.is_fast:
            raise ValueError("DNABERT-2 tokenizer must be fast to return BPE offsets")
        return tokenizer
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)


def load_embedding_encoder(model_dir: Path = MODEL_DIR) -> nn.Module:
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    # Select the tested PyTorch branch. eval() disables the Dropout module.
    config.attention_probs_dropout_prob = 0.1
    return AutoModel.from_pretrained(
        model_dir, config=config, trust_remote_code=True, local_files_only=True,
    ).eval()


def load_training_encoder(model_dir: Path, *, pretrained: bool = True) -> nn.Module:
    import torch
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    encoder = AutoModel.from_config(config, trust_remote_code=True, add_pooling_layer=False)
    for layer in encoder.encoder.layer:
        attention = layer.attention.self
        if attention.dropout.p != 0:
            raise ValueError("The first-training protocol requires zero attention dropout")
        # A truth test in the pinned code dispatches to PyTorch. The Dropout
        # module itself keeps p=0, including in train mode.
        attention.p_dropout = True

    if pretrained:
        weights = torch.load(
            model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True,
        )
        unexpected = sorted(key for key in weights if not key.startswith(("bert.", "cls.")))
        if unexpected:
            raise ValueError(f"Unexpected DNABERT-2 checkpoint keys: {unexpected}")
        encoder_weights = {
            key.removeprefix("bert."): value for key, value in weights.items()
            if key.startswith("bert.")
        }
        encoder.load_state_dict(encoder_weights, strict=True)
    return encoder
