"""Auxiliary supervision for dynamic text/image modality allocation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ModalityGateOrdinalOutput:
    """D-vs-ID image-scale ordering loss and diagnostic statistics."""

    loss: torch.Tensor
    accuracy: float
    pairs: int
    correct: int


def modality_gate_batch_ordinal_loss(
    modality_weights: torch.Tensor,
    sample_types: torch.Tensor,
    margin: float = 0.02,
) -> ModalityGateOrdinalOutput:
    """Require D to have a higher mean image scale than ID in one batch.

    E-D/E-ID and I-D/I-ID are compared separately. Each available type pair
    contributes one mean-level hinge term, allowing individual samples to be
    exceptions to the weak D-vs-ID modality-dependence prior. THN/VHN sample
    types never enter either comparison.
    """
    if modality_weights.ndim != 2 or modality_weights.shape[1] != 2:
        raise ValueError("modality_weights must have shape [B, 2] ([text, image])")
    if len(sample_types) != len(modality_weights):
        raise ValueError("sample_types must align with weights")
    if margin < 0:
        raise ValueError("modality gate ordinal margin must be non-negative")

    image_weights = modality_weights[:, 1]
    losses = []
    correct = 0
    pairs = 0
    for d_type, id_type in ((1, 0), (3, 2)):
        d_values = image_weights[sample_types == d_type]
        id_values = image_weights[sample_types == id_type]
        if d_values.numel() == 0 or id_values.numel() == 0:
            continue
        difference = d_values.mean() - id_values.mean()
        losses.append(F.relu(margin - difference).reshape(1))
        correct += int((difference > 0).item())
        pairs += 1

    loss = torch.cat(losses).mean() if losses else modality_weights.sum() * 0.0
    return ModalityGateOrdinalOutput(
        loss=loss,
        accuracy=correct / max(pairs, 1),
        pairs=pairs,
        correct=correct,
    )


def modality_gate_ordinal_loss(
    modality_weights: torch.Tensor,
    family_ids: torch.Tensor,
    sample_types: torch.Tensor,
    margin: float = 0.1,
) -> ModalityGateOrdinalOutput:
    """Require image weight(D) > image weight(ID) within each family.

    Two independent regular-member comparisons are used when available:
    E-D > E-ID and I-D > I-ID. THN/VHN types never participate. Modality
    weights must be ordered as [text, image].
    """
    if modality_weights.ndim != 2 or modality_weights.shape[1] != 2:
        raise ValueError("modality_weights must have shape [B, 2] ([text, image])")
    if len(family_ids) != len(modality_weights) or len(sample_types) != len(
        modality_weights
    ):
        raise ValueError("family_ids and sample_types must align with weights")
    if margin < 0:
        raise ValueError("modality gate ordinal margin must be non-negative")

    image_weights = modality_weights[:, 1]
    losses = []
    correct = 0
    pairs = 0
    # (D type, corresponding ID type): E-D/E-ID and I-D/I-ID.
    for family_id in torch.unique(family_ids):
        family_mask = family_ids == family_id
        for d_type, id_type in ((1, 0), (3, 2)):
            d_values = image_weights[family_mask & (sample_types == d_type)]
            id_values = image_weights[family_mask & (sample_types == id_type)]
            if d_values.numel() == 0 or id_values.numel() == 0:
                continue
            differences = d_values.unsqueeze(1) - id_values.unsqueeze(0)
            losses.append(F.relu(margin - differences).reshape(-1))
            correct += int((differences > 0).sum().item())
            pairs += differences.numel()

    loss = (
        torch.cat(losses).mean()
        if losses
        else modality_weights.sum() * 0.0
    )
    return ModalityGateOrdinalOutput(
        loss=loss,
        accuracy=correct / max(pairs, 1),
        pairs=pairs,
        correct=correct,
    )
