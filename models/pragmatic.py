"""Pragmatic branch: cross-modal representation from Q-Former.

    z_p = proj(m)

Projection modes (configurable):
    - "linear":    Single linear layer
    - "mlp":       2-layer MLP with GELU activation
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

ProjectionMode = Literal["linear", "mlp"]


class PragmaticBranch(nn.Module):
    """Pragmatic representation from cross-modal Q-Former output."""

    def __init__(
        self,
        qformer_dim: int,
        z_dim: int = 256,
        dropout: float = 0.1,
        projection_mode: ProjectionMode = "linear",
    ):
        super().__init__()

        if projection_mode == "linear":
            self.proj = nn.Linear(qformer_dim, z_dim)
        elif projection_mode == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(qformer_dim, z_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(z_dim, z_dim),
            )
        else:
            raise ValueError(f"Unknown projection mode: {projection_mode}")

        self.dropout = nn.Dropout(dropout)
        self.z_dim = z_dim

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """
        Args:
            m: [B, D_q] cross-modal Q-Former representation

        Returns:
            z_p: [B, z_dim] pragmatic representation
        """
        z_p = self.proj(m)
        z_p = self.dropout(z_p)
        return z_p
