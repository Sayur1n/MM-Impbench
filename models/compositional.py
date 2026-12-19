"""Compositional branch: surface-level combination of image and text.

Uses ITC-aligned embeddings (e_I, e_T) from BLIP-2's pre-trained
vision_projection and text_projection layers.

Fusion modes (configurable):
    - "cat":       [e_I; e_T]                    (default, 2 terms)
    - "cat_prod":  [e_I; e_T; e_I⊙e_T]           (3 terms)
    - "cat_diff":  [e_I; e_T; |e_I-e_T|]         (3 terms)
    - "full":      [e_I; e_T; e_I⊙e_T; |e_I-e_T|] (4 terms, original)

Projection modes (configurable):
    - "linear":    Single linear layer
    - "mlp":       2-layer MLP with GELU activation
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn

FusionMode = Literal["cat", "cat_prod", "cat_diff", "full"]
ProjectionMode = Literal["linear", "mlp"]


def get_fusion_dim(itc_dim: int, fusion_mode: FusionMode) -> int:
    """Calculate output dimension based on fusion mode."""
    if fusion_mode == "cat":
        return 2 * itc_dim
    elif fusion_mode in ("cat_prod", "cat_diff"):
        return 3 * itc_dim
    elif fusion_mode == "full":
        return 4 * itc_dim
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")


def fuse(e_I: torch.Tensor, e_T: torch.Tensor, fusion_mode: FusionMode) -> torch.Tensor:
    """Fuse ITC-aligned embeddings according to fusion mode.

    Args:
        e_I: [B, D] image embedding
        e_T: [B, D] text embedding
        fusion_mode: fusion strategy

    Returns:
        [B, D_out] fused representation
    """
    parts = [e_I, e_T]

    if fusion_mode in ("cat_prod", "full"):
        parts.append(e_I * e_T)

    if fusion_mode in ("cat_diff", "full"):
        parts.append(torch.abs(e_I - e_T))

    return torch.cat(parts, dim=-1)


def build_projection(
    input_dim: int,
    output_dim: int,
    mode: ProjectionMode,
    dropout: float = 0.1,
) -> nn.Module:
    """Build projection layer based on mode.

    Args:
        input_dim: input dimension
        output_dim: output dimension
        mode: "linear" or "mlp"
        dropout: dropout rate (only used for mlp)

    Returns:
        Projection module
    """
    if mode == "linear":
        return nn.Linear(input_dim, output_dim)
    elif mode == "mlp":
        return nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
    else:
        raise ValueError(f"Unknown projection mode: {mode}")


class CompositionalBranch(nn.Module):
    """Compositional representation from ITC-aligned image and text embeddings."""

    def __init__(
        self,
        itc_dim: int = 256,
        z_dim: int = 256,
        dropout: float = 0.1,
        fusion_mode: FusionMode = "cat",
        projection_mode: ProjectionMode = "linear",
        modality_gate_enabled: bool = False,
        modality_gate_mode: str = "softmax",
        modality_gate_input_source: str = "projected",
        modality_gate_hidden_dim: int = 256,
        modality_gate_dropout: float = 0.1,
        modality_gate_temperature: float = 1.0,
        modality_gate_min_weight: float = 0.1,
        modality_gate_residual_scale: float = 0.1,
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.itc_dim = itc_dim
        self.modality_gate_enabled = modality_gate_enabled
        self.modality_gate_mode = str(modality_gate_mode)
        self.modality_gate_input_source = str(modality_gate_input_source)
        self.modality_gate_temperature = float(modality_gate_temperature)
        self.modality_gate_min_weight = float(modality_gate_min_weight)
        self.modality_gate_residual_scale = float(modality_gate_residual_scale)
        if self.modality_gate_mode not in {"softmax", "residual"}:
            raise ValueError("modality gate mode must be 'softmax' or 'residual'")
        if self.modality_gate_input_source not in {"projected", "raw_itc"}:
            raise ValueError(
                "modality gate input_source must be 'projected' or 'raw_itc'"
            )
        if self.modality_gate_temperature <= 0:
            raise ValueError("modality_gate_temperature must be positive")
        if self.modality_gate_mode == "softmax" and not (
            0.0 <= self.modality_gate_min_weight < 0.5
        ):
            raise ValueError("modality_gate_min_weight must be in [0, 0.5)")
        if not 0.0 < self.modality_gate_residual_scale <= 1.0:
            raise ValueError("modality_gate_residual_scale must be in (0, 1]")
        if modality_gate_hidden_dim < 1:
            raise ValueError("modality_gate_hidden_dim must be at least 1")

        # Projection layers for e_I and e_T
        self.proj_e_I = build_projection(itc_dim, itc_dim, projection_mode, dropout)
        self.proj_e_T = build_projection(itc_dim, itc_dim, projection_mode, dropout)

        # Pure-ITC gate. It deliberately sees neither the joint ITM feature m
        # nor z_p, keeping modality allocation local to the compositional path.
        self.modality_gate = (
            nn.Sequential(
                nn.LayerNorm(4 * itc_dim),
                nn.Linear(4 * itc_dim, modality_gate_hidden_dim),
                nn.GELU(),
                nn.Dropout(modality_gate_dropout),
                nn.Linear(modality_gate_hidden_dim, 2),
            )
            if modality_gate_enabled
            else None
        )
        if self.modality_gate is not None and self.modality_gate_mode == "residual":
            # tanh(0)=0, so both modality scales start at exactly one and the
            # initial forward pass is identical to the ungated branch.
            output_layer = self.modality_gate[-1]
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)

        # Fusion → z_dim
        fusion_dim = get_fusion_dim(itc_dim, fusion_mode)
        self.fc = nn.Sequential(
            nn.Linear(fusion_dim, z_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _forward_impl(
        self,
        e_I: torch.Tensor,
        e_T: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            e_I: [B, D_proj] ITC-aligned image embedding
            e_T: [B, D_proj] ITC-aligned text embedding

        Returns:
            z_c: [B, z_dim] compositional representation
        """
        # Project
        e_I_proj = self.proj_e_I(e_I)
        e_T_proj = self.proj_e_T(e_T)

        modality_weights = None
        if self.modality_gate is not None:
            gate_e_T = e_T if self.modality_gate_input_source == "raw_itc" else e_T_proj
            gate_e_I = e_I if self.modality_gate_input_source == "raw_itc" else e_I_proj
            gate_features = torch.cat(
                [
                    gate_e_T,
                    gate_e_I,
                    torch.abs(gate_e_T - gate_e_I),
                    gate_e_T * gate_e_I,
                ],
                dim=-1,
            )
            gate_logits = self.modality_gate(gate_features) / self.modality_gate_temperature
            if self.modality_gate_mode == "residual":
                # Independent identity-centred scales: strengthening one
                # modality no longer forces the other modality to weaken.
                modality_weights = 1.0 + self.modality_gate_residual_scale * torch.tanh(
                    gate_logits
                )
            else:
                probabilities = torch.softmax(gate_logits, dim=-1)
                # Legacy mode preserves old checkpoint inference semantics.
                floor = self.modality_gate_min_weight
                modality_weights = floor + (1.0 - 2.0 * floor) * probabilities
            text_weight = modality_weights[:, 0:1]
            image_weight = modality_weights[:, 1:2]
            e_T_proj = text_weight * e_T_proj
            e_I_proj = image_weight * e_I_proj

        # Fuse according to mode. For interaction fusion modes, weighting the
        # projected inputs also weights their product/difference terms.
        c = fuse(e_I_proj, e_T_proj, self.fusion_mode)

        # Project to z_dim
        z_c = self.fc(c)
        return z_c, modality_weights

    def forward(self, e_I: torch.Tensor, e_T: torch.Tensor) -> torch.Tensor:
        """Return z_c while preserving the historical tensor-only API."""
        z_c, _ = self._forward_impl(e_I, e_T)
        return z_c

    def forward_with_modality_weights(
        self,
        e_I: torch.Tensor,
        e_T: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return z_c and [text, image] gate coefficients when enabled.

        Coefficients are sum-to-one weights in legacy softmax mode and
        identity-centred independent scales in residual mode.
        """
        return self._forward_impl(e_I, e_T)


class JointCompositionalBranch(nn.Module):
    """Compositional representation projected from the joint ITM feature.

    This branch deliberately owns its projection parameters. Even though its
    input is the same joint Q-Former representation used by the pragmatic
    branch, ``P_c(m)`` and ``P_p(m)`` remain independent learned views.
    """

    def __init__(
        self,
        qformer_dim: int,
        z_dim: int = 256,
        dropout: float = 0.1,
        projection_mode: ProjectionMode = "linear",
    ):
        super().__init__()
        self.proj = build_projection(
            qformer_dim,
            z_dim,
            projection_mode,
            dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.z_dim = z_dim

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """Project joint Q-Former/ITM representation ``m`` to ``z_c``."""
        return self.dropout(self.proj(m))


class SingleModalityCompositionalBranch(nn.Module):
    """Project one ITC-aligned modality embedding directly into ``z_c``.

    This branch is used only by modality-information ablations.  It avoids
    zero-padding and concatenating a fake second ITC vector, so ``z_c`` is
    unambiguously a learned projection of either ``e_T`` or ``e_I``.
    """

    def __init__(
        self,
        itc_dim: int,
        z_dim: int = 256,
        dropout: float = 0.1,
        projection_mode: ProjectionMode = "linear",
    ):
        super().__init__()
        self.proj = build_projection(
            itc_dim,
            z_dim,
            projection_mode,
            dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.z_dim = z_dim

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Project one sample-specific modality embedding into ``z_c``."""
        return self.dropout(self.proj(embedding))
