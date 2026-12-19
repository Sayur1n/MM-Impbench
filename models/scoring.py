"""Implicitness scoring head.

Three scoring modes:
  1. Learnable mode:
     h = fuse(z_c, z_p)  (configurable)
     S_imp = MLP_score(h)

  2. Cosine mode:
     S_imp = 1 - cos(z_c, W_t @ z_p)
     where W_t is a learnable linear layer to align z_p with z_c

  3. Euclidean mode:
     S_imp = ||z_c - W_t @ z_p||_2
     Larger distance means greater implicitness.

Fusion modes (configurable):
    - "cat":       [z_c; z_p]                    (default, 2 terms)
    - "cat_prod":  [z_c; z_p; z_c⊙z_p]           (3 terms)
    - "cat_diff":  [z_c; z_p; |z_c-z_p|]         (3 terms)
    - "full":      [z_c; z_p; z_c⊙z_p; |z_c-z_p|] (4 terms, original)
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

FusionMode = Literal["cat", "cat_prod", "cat_diff", "full"]


def get_scorer_fusion_dim(z_dim: int, fusion_mode: FusionMode) -> int:
    """Calculate scorer input dimension based on fusion mode."""
    if fusion_mode == "cat":
        return 2 * z_dim
    elif fusion_mode in ("cat_prod", "cat_diff"):
        return 3 * z_dim
    elif fusion_mode == "full":
        return 4 * z_dim
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")


def scorer_fuse(z_c: torch.Tensor, z_p: torch.Tensor, fusion_mode: FusionMode) -> torch.Tensor:
    """Fuse z_c and z_p according to fusion mode.

    Args:
        z_c: [B, D] compositional representation
        z_p: [B, D] pragmatic representation
        fusion_mode: fusion strategy

    Returns:
        [B, D_out] fused representation
    """
    parts = [z_c, z_p]

    if fusion_mode in ("cat_prod", "full"):
        parts.append(z_c * z_p)

    if fusion_mode in ("cat_diff", "full"):
        parts.append(torch.abs(z_c - z_p))

    return torch.cat(parts, dim=-1)


class ImplicitnessScorer(nn.Module):
    """Scores implicitness from compositional and pragmatic representations.

    Supports three modes:
        - "learnable": MLP-based discrepancy head
        - "cosine": 1 - cos(z_c, W_t @ z_p) with learnable alignment
        - "euclidean": ||z_c - W_t @ z_p||_2
    """

    def __init__(
        self,
        z_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        score_mode: str = "learnable",
        fusion_mode: FusionMode = "cat",
        alignment_mode: str = "learned",
    ):
        super().__init__()
        self.score_mode = score_mode
        self.z_dim = z_dim
        self.fusion_mode = fusion_mode

        if alignment_mode not in {"learned", "identity"}:
            raise ValueError(
                f"Unknown alignment_mode: {alignment_mode}. "
                "Use 'learned' or 'identity'."
            )
        self.alignment_mode = alignment_mode

        # Learnable alignment for cosine mode: W_t projects z_p to align with z_c
        self.W_t = nn.Linear(z_dim, z_dim, bias=False)

        if score_mode == "learnable":
            # W_t does not participate in the learnable score. Keep its
            # diagnostic cosine transform deterministic and out of checkpoints.
            with torch.no_grad():
                self.W_t.weight.copy_(torch.eye(z_dim))
            self.W_t.requires_grad_(False)
            # MLP_score for learnable mode
            fusion_dim = get_scorer_fusion_dim(z_dim, fusion_mode)
            layers = []
            in_dim = fusion_dim
            for i in range(num_layers - 1):
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, 1))
            self.MLP_score = nn.Sequential(*layers)
        elif score_mode in {"cosine", "euclidean"}:
            self.MLP_score = None
        else:
            raise ValueError(
                f"Unknown score_mode: {score_mode}. "
                "Use 'learnable', 'cosine', or 'euclidean'."
            )

        if alignment_mode == "identity":
            with torch.no_grad():
                self.W_t.weight.copy_(torch.eye(z_dim))
            self.W_t.requires_grad_(False)

    def forward(
        self, z_c: torch.Tensor, z_p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z_c: [B, z_dim] compositional representation
            z_p: [B, z_dim] pragmatic representation

        Returns:
            s_imp: [B] implicitness score
            s_cos: [B] cosine-based score (always computed, detached, for ablation)
        """
        # Align z_p with z_c via learnable W_t
        z_p_aligned = self.W_t(z_p)  # [B, z_dim]

        # Cosine distance with aligned z_p (always computed for reference)
        s_cos = 1.0 - F.cosine_similarity(z_c, z_p_aligned, dim=-1)  # [B]

        if self.score_mode == "learnable":
            # Learnable mode: MLP on fused representation
            h = scorer_fuse(z_c, z_p, self.fusion_mode)
            s_imp = self.MLP_score(h).squeeze(-1)  # [B]
        elif self.score_mode == "cosine":
            # Cosine mode: S_imp = 1 - cos(z_c, W_t @ z_p)
            s_imp = s_cos
        else:
            # Raw Euclidean discrepancy is intentionally not normalized: this
            # ablation tests whether vector magnitude carries useful signal.
            s_imp = torch.linalg.vector_norm(z_c - z_p_aligned, ord=2, dim=-1)

        return s_imp, s_cos.detach()
