"""Use the DNABERT-2 encoder and train one linear logit per BPE token."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..dnabert2 import load_training_encoder


ENCODER_PARAMETERS = 116_477_952
TOTAL_PARAMETERS = 116_478_721


class SegmentationModel(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bp_to_token: torch.Tensor,
    ) -> torch.Tensor:
        hidden, _ = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, output_all_encoded_layers=False
        )
        token_logits = self.head(self.dropout(hidden)).squeeze(-1)
        return token_logits.gather(dim=1, index=bp_to_token)


def load_model(model_dir: Path, *, pretrained: bool = True) -> SegmentationModel:
    """Build the pinned encoder architecture, optionally initializing its MLM-era weights."""
    encoder = load_training_encoder(model_dir, pretrained=pretrained)
    model = SegmentationModel(encoder)
    encoder_count = sum(parameter.numel() for parameter in encoder.parameters())
    total_count = sum(parameter.numel() for parameter in model.parameters())
    if (encoder_count, total_count) != (ENCODER_PARAMETERS, TOTAL_PARAMETERS):
        raise ValueError(f"Unexpected parameter counts: encoder={encoder_count}, model={total_count}")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("All DNABERT-2 and head parameters must be trainable")
    return model
