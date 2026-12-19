"""Implicitness ranking loss with intra-family and inter-family components.

L_rank = L_intra + λ_inter * L_inter

Intra-family: Within each family, S(I) > S(E) + margin_imp
Inter-family: Each regular implicit sample should score higher than regular
              explicit samples from other families.
Hard negatives: A labelled THN/VHN is compared only with its source member
                inside the owner family and never enters inter-family rank.

Supports:
- Variable-size families (ordinary members plus optional labelled THN/VHN)
- Per-type weighting (E-ID vs E-D)
- Configurable margins and weights
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@dataclass
class RankingLossOutput:
    """Container for ranking loss outputs."""

    total: torch.Tensor        # L_rank = L_intra + λ_inter * L_inter
    intra: torch.Tensor        # Intra-family loss
    inter: torch.Tensor        # Inter-family loss

    # Statistics
    intra_pairs: int           # Number of valid intra-family pairs
    inter_pairs: int           # Number of valid inter-family pairs
    intra_e_id_pairs: int      # Intra pairs involving E-ID
    intra_e_d_pairs: int       # Intra pairs involving E-D
    inter_e_id_pairs: int      # Inter pairs involving E-ID
    inter_e_d_pairs: int       # Inter pairs involving E-D
    ranking_accuracy: float    # Fraction of satisfied constraints (intra+inter pooled)
    intra_correct: int         # Satisfied intra-family pairs (regular + HN)
    inter_correct: int         # Satisfied inter-family pairs
    hard_negative_pairs: int   # Rank pairs involving at least one THN/VHN
    hard_negative_correct: int
    thn_pairs: int             # Rank pairs involving a THN
    thn_correct: int
    vhn_pairs: int             # Rank pairs involving a VHN
    vhn_correct: int


def enabled_hard_negative_rank_kinds(ranking_cfg: Any) -> frozenset[str]:
    """Return independently enabled HN kinds from ``loss.ranking`` config."""
    hard_negative_cfg = ranking_cfg.get("hard_negatives", {}) or {}
    return frozenset(
        kind
        for kind, key in (("THN", "thn"), ("VHN", "vhn"))
        if bool(hard_negative_cfg.get(key, False))
    )


def ranking_eligible_mask(
    implicit_labels: torch.Tensor,
    is_hard_negative: torch.Tensor,
    hard_negative_kinds: Sequence[str],
    enabled_kinds: set[str] | frozenset[str],
) -> torch.Tensor:
    """Select ordinary members plus configured, labelled THN/VHN members.

    A hard negative is rank-eligible only when its kind is enabled and its
    implicitness label is known (0=explicit or 1=implicit). Ordinary members
    retain the historical behavior.
    """
    if len(hard_negative_kinds) != len(implicit_labels):
        raise ValueError("hard_negative_kinds must align with implicit_labels")
    is_hard_negative = is_hard_negative.to(
        device=implicit_labels.device, dtype=torch.bool
    )
    enabled_hn = torch.tensor(
        [str(kind).upper() in enabled_kinds for kind in hard_negative_kinds],
        device=implicit_labels.device,
        dtype=torch.bool,
    )
    has_label = (implicit_labels == 0) | (implicit_labels == 1)
    return (~is_hard_negative) | (is_hard_negative & enabled_hn & has_label)


def family_ranking_loss(
    scores: torch.Tensor,
    family_ids: torch.Tensor,
    implicit_labels: torch.Tensor,
    sample_types: torch.Tensor,
    margin_imp: float = 0.2,
    margin_inter: float = 0.2,
    lambda_inter: float = 0.5,
    intra_weight_e_id: float = 1.0,
    intra_weight_e_d: float = 1.0,
    inter_weight_e_id: float = 1.0,
    inter_weight_e_d: float = 1.0,
    hard_negative_source_types: Sequence[str] | None = None,
    lambda_thn: float = 1.0,
    lambda_vhn: float = 0.5,
) -> RankingLossOutput:
    """Compute intra-family and inter-family ranking loss.

    Args:
        scores: [B] implicitness scores (s_imp)
        family_ids: [B] integer family IDs
        implicit_labels: [B] binary labels (1=implicit, 0=explicit)
        sample_types: [B] type IDs (0=E-ID, 1=E-D, 2=I-ID, 3=I-D,
            4=THN, 5=VHN).
        margin_imp: intra-family margin
        margin_inter: inter-family margin
        lambda_inter: weight for inter-family loss
        intra_weight_e_id: weight for intra pairs with E-ID
        intra_weight_e_d: weight for intra pairs with E-D
        inter_weight_e_id: weight for inter pairs with E-ID
        inter_weight_e_d: weight for inter pairs with E-D
        hard_negative_source_types: aligned source member type for each HN.
            Regular members use an empty string. A labelled HN is paired only
            with this member in its owner family.
        lambda_thn: loss weight for each paired THN intra constraint
        lambda_vhn: loss weight for each paired VHN intra constraint

    Returns:
        RankingLossOutput with loss values and statistics
    """
    device = scores.device
    unique_families = torch.unique(family_ids)
    if hard_negative_source_types is None:
        hard_negative_source_types = [""] * len(scores)
    if len(hard_negative_source_types) != len(scores):
        raise ValueError("hard_negative_source_types must align with scores")
    if lambda_thn < 0 or lambda_vhn < 0:
        raise ValueError("lambda_thn and lambda_vhn must be non-negative")

    # Type constants
    E_ID = 0
    E_D = 1
    THN = 4
    VHN = 5
    regular_types = {0, 1, 2, 3}
    source_type_to_id = {"E-ID": 0, "E-D": 1, "I-ID": 2, "I-D": 3}

    # Collect losses and statistics
    intra_losses = []
    inter_losses = []
    intra_pair_count = 0
    inter_pair_count = 0
    intra_e_id_count = 0
    intra_e_d_count = 0
    inter_e_id_count = 0
    inter_e_d_count = 0
    correct_count = 0
    total_count = 0
    intra_correct_count = 0
    inter_correct_count = 0
    hard_negative_pair_count = 0
    hard_negative_correct_count = 0
    thn_pair_count = 0
    thn_correct_count = 0
    vhn_pair_count = 0
    vhn_correct_count = 0

    def update_hard_negative_statistics(kind: int, correct: bool) -> None:
        nonlocal hard_negative_pair_count, hard_negative_correct_count
        nonlocal thn_pair_count, thn_correct_count
        nonlocal vhn_pair_count, vhn_correct_count
        hard_negative_pair_count += 1
        hard_negative_correct_count += int(correct)
        if kind == THN:
            thn_pair_count += 1
            thn_correct_count += int(correct)
        elif kind == VHN:
            vhn_pair_count += 1
            vhn_correct_count += int(correct)

    # Group samples by family
    family_data = {}
    for fam in unique_families:
        fam_mask = family_ids == fam
        fam_indices = torch.where(fam_mask)[0]
        family_data[fam.item()] = {
            "indices": fam_indices,
            "scores": scores[fam_indices],
            "labels": implicit_labels[fam_indices],
            "types": sample_types[fam_indices],
            "source_types": [
                str(hard_negative_source_types[index])
                for index in fam_indices.tolist()
            ],
        }

    # === Intra-family ranking ===
    for fam_id, data in family_data.items():
        types = data["types"]
        labels = data["labels"]
        is_regular = torch.tensor(
            [int(value) in regular_types for value in types.tolist()],
            device=device,
            dtype=torch.bool,
        )
        regular_imp_mask = is_regular & (labels == 1)
        regular_exp_mask = is_regular & (labels == 0)
        family_losses = []

        # Historical four-member constraints remain a full regular I x E grid.
        if regular_imp_mask.any() and regular_exp_mask.any():
            imp_scores = data["scores"][regular_imp_mask]
            exp_scores = data["scores"][regular_exp_mask]
            exp_types = types[regular_exp_mask]
            diff = imp_scores.unsqueeze(1) - exp_scores.unsqueeze(0)
            weights = torch.ones_like(diff)
            for j in range(len(exp_types)):
                if exp_types[j] == E_ID:
                    weights[:, j] = intra_weight_e_id
                    intra_e_id_count += len(imp_scores)
                elif exp_types[j] == E_D:
                    weights[:, j] = intra_weight_e_d
                    intra_e_d_count += len(imp_scores)
            family_losses.append(
                (F.relu(margin_imp - diff) * weights).reshape(-1)
            )
            correct = diff > 0
            intra_pair_count += diff.numel()
            intra_correct_count += int(correct.sum().item())
            correct_count += int(correct.sum().item())
            total_count += diff.numel()

        # Each eligible HN adds at most one owner-family pair: source <-> HN.
        for hn_index in torch.where(~is_regular)[0].tolist():
            kind = int(types[hn_index].item())
            hn_label = int(labels[hn_index].item())
            if kind not in {THN, VHN} or hn_label not in {0, 1}:
                continue
            source_type = data["source_types"][hn_index]
            source_type_id = source_type_to_id.get(source_type)
            if source_type_id is None:
                raise ValueError(
                    f"Family {fam_id} {('THN' if kind == THN else 'VHN')} "
                    f"has invalid source member type {source_type!r}"
                )
            source_matches = torch.where(is_regular & (types == source_type_id))[0]
            if source_matches.numel() != 1:
                raise ValueError(
                    f"Family {fam_id} HN source {source_type!r} matched "
                    f"{source_matches.numel()} regular members; expected exactly one"
                )
            source_index = int(source_matches.item())
            source_label = int(labels[source_index].item())
            if source_label not in {0, 1} or source_label == hn_label:
                # Rank only has meaning when the paired labels differ.
                continue
            implicit_index = hn_index if hn_label == 1 else source_index
            explicit_index = source_index if hn_label == 1 else hn_index
            difference = (
                data["scores"][implicit_index] - data["scores"][explicit_index]
            )
            hn_weight = lambda_thn if kind == THN else lambda_vhn
            family_losses.append(
                (F.relu(margin_imp - difference) * hn_weight).reshape(1)
            )
            is_correct = bool((difference > 0).item())
            intra_pair_count += 1
            intra_correct_count += int(is_correct)
            correct_count += int(is_correct)
            total_count += 1
            update_hard_negative_statistics(kind, is_correct)

        if family_losses:
            # Retain the historical per-family mean. lambda_thn/lambda_vhn
            # scale only their paired loss term, not accuracy or pair counts.
            intra_losses.append(torch.cat(family_losses).mean())

    # === Inter-family ranking ===
    # For each implicit sample, compare with explicit samples from other families
    for fam_id, data in family_data.items():
        regular_mask = torch.tensor(
            [int(value) in regular_types for value in data["types"].tolist()],
            device=device,
            dtype=torch.bool,
        )
        imp_mask = regular_mask & (data["labels"] == 1)
        if not imp_mask.any():
            continue

        imp_scores = data["scores"][imp_mask]  # [n_imp]
        imp_types = data["types"][imp_mask]    # [n_imp]

        # Collect explicit samples from other families
        other_exp_scores = []
        other_exp_types = []

        for other_fam_id, other_data in family_data.items():
            if other_fam_id == fam_id:
                continue

            other_regular_mask = torch.tensor(
                [
                    int(value) in regular_types
                    for value in other_data["types"].tolist()
                ],
                device=device,
                dtype=torch.bool,
            )
            other_exp_mask = other_regular_mask & (other_data["labels"] == 0)
            if not other_exp_mask.any():
                continue

            other_exp_scores.append(other_data["scores"][other_exp_mask])
            other_exp_types.append(other_data["types"][other_exp_mask])

        if not other_exp_scores:
            continue

        other_exp_scores = torch.cat(other_exp_scores)  # [n_other_exp]
        other_exp_types = torch.cat(other_exp_types)    # [n_other_exp]

        # Generate all (I_i, E_j) pairs across families
        diff = imp_scores.unsqueeze(1) - other_exp_scores.unsqueeze(0)  # [n_imp, n_other_exp]

        # Per-pair weights based on explicit type
        weights = torch.ones_like(diff)
        for j in range(len(other_exp_types)):
            if other_exp_types[j] == E_ID:
                weights[:, j] = inter_weight_e_id
                inter_e_id_count += len(imp_scores)
            elif other_exp_types[j] == E_D:
                weights[:, j] = inter_weight_e_d
                inter_e_d_count += len(imp_scores)

        # Margin ranking loss
        pair_losses = F.relu(margin_inter - diff) * weights  # [n_imp, n_other_exp]

        inter_losses.append(pair_losses.mean())
        inter_pair_count += diff.numel()

        # Accuracy
        correct = diff > 0
        inter_correct_count += int(correct.sum().item())
        correct_count += correct.sum().item()
        total_count += diff.numel()

    # === Aggregate losses ===
    if intra_losses:
        loss_intra = torch.stack(intra_losses).mean()
    else:
        loss_intra = torch.tensor(0.0, device=device, requires_grad=True)

    if inter_losses:
        loss_inter = torch.stack(inter_losses).mean()
    else:
        loss_inter = torch.tensor(0.0, device=device, requires_grad=True)

    loss_total = loss_intra + lambda_inter * loss_inter

    # Accuracy
    accuracy = correct_count / max(total_count, 1)

    return RankingLossOutput(
        total=loss_total,
        intra=loss_intra,
        inter=loss_inter,
        intra_pairs=intra_pair_count,
        inter_pairs=inter_pair_count,
        intra_e_id_pairs=intra_e_id_count,
        intra_e_d_pairs=intra_e_d_count,
        inter_e_id_pairs=inter_e_id_count,
        inter_e_d_pairs=inter_e_d_count,
        ranking_accuracy=accuracy,
        intra_correct=intra_correct_count,
        inter_correct=inter_correct_count,
        hard_negative_pairs=hard_negative_pair_count,
        hard_negative_correct=hard_negative_correct_count,
        thn_pairs=thn_pair_count,
        thn_correct=thn_correct_count,
        vhn_pairs=vhn_pair_count,
        vhn_correct=vhn_correct_count,
    )
