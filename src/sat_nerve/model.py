"""Independent PyTorch implementation of the published OpsSatNet architecture.

Reference: Peng et al., Sensors 26(19), 6126 (2026), sections 3.3--3.6.
The paper does not publish a linked implementation. See docs/model_assumptions.md
for details inferred from the architecture and parameter count.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ResidualFiLMBlock(nn.Module):
    """Two dilated convolutions, sensor-type FiLM, and a 1x1 residual path."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        padding = 3 * dilation  # kernel 7, odd-sized, same-length convolution
        self.conv1 = nn.Conv1d(in_channels, out_channels, 7, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 7, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1)
        self.film = nn.Embedding(2, 2 * out_channels)
        nn.init.zeros_(self.film.weight)

    def forward(self, x: Tensor, sensor_type: Tensor) -> Tensor:
        u = self.bn1(self.conv1(x))
        h_prime = self.bn2(self.conv2(F.relu(u)))
        gamma, beta = self.film(sensor_type).chunk(2, dim=1)
        conditioned = (1.0 + gamma.unsqueeze(-1)) * h_prime + beta.unsqueeze(-1)
        return F.relu(conditioned + self.shortcut(x))


class OpsSatNet(nn.Module):
    """Segment-level anomaly logit model with base and tiny paper widths.

    ``forward`` returns logits for numerically stable BCEWithLogitsLoss. Call
    ``predict_proba`` when a probability in [0, 1] is required.
    """

    WIDTHS = {"base": (16, 32, 64, 128), "tiny": (8, 16, 32)}

    def __init__(self, variant: str = "base", dropout: float = 0.2) -> None:
        super().__init__()
        if variant not in self.WIDTHS:
            raise ValueError(f"Unknown variant {variant!r}; choose base or tiny")
        widths = self.WIDTHS[variant]
        previous = 1
        blocks = []
        for block_index, channels in enumerate(widths):
            blocks.append(ResidualFiLMBlock(previous, channels, dilation=2**block_index))
            previous = channels
        self.blocks = nn.ModuleList(blocks)
        attention_hidden = previous // 2
        self.attention1 = nn.Conv1d(previous, attention_hidden, 1)
        self.attention2 = nn.Conv1d(attention_hidden, 1, 1)
        self.classifier1 = nn.Linear(previous, previous // 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier2 = nn.Linear(previous // 2, 1)

    def forward(
        self, x: Tensor, sensor_type: Tensor, *, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != 256:
            raise ValueError("x must have shape (batch, 1, 256)")
        if sensor_type.ndim != 1 or sensor_type.shape[0] != x.shape[0]:
            raise ValueError("sensor_type must have shape (batch,)")
        if sensor_type.dtype != torch.long:
            raise TypeError("sensor_type must be a torch.long tensor")
        if torch.any((sensor_type < 0) | (sensor_type > 1)):
            raise ValueError("sensor_type values must be 0 or 1")
        h = x
        for block in self.blocks:
            h = block(h, sensor_type)
        energy = self.attention2(torch.tanh(self.attention1(h)))
        attention = torch.softmax(energy, dim=-1)
        pooled = (h * attention).sum(dim=-1)
        logits = self.classifier2(self.dropout(F.relu(self.classifier1(pooled)))).squeeze(-1)
        return (logits, attention.squeeze(1)) if return_attention else logits

    @torch.no_grad()
    def predict_proba(self, x: Tensor, sensor_type: Tensor) -> Tensor:
        return torch.sigmoid(self.forward(x, sensor_type))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
