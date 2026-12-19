"""Pragmatic representation losses.

Two losses on z_p:

1. Masked Supervised Contrastive Loss (InfoNCE):
   - Positive: same family
   - Negative: confirmed-different family (via negative_mask)
   - Ignore: ambiguous families

2. Pragmatic Margin Loss (triplet):
   - For each anchor a, positive p (same family), negative n (confirmed different family)
   - L = max(0, m_p + d(a,p) - d(a,n))
   - Hard negatives are prioritized as n
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def teacher_alignment_loss(
    z_p: torch.Tensor,
    teacher_z: torch.Tensor,
) -> torch.Tensor:
    """Align each sample's pragmatic vector with its family's semantic anchor."""
    teacher_z = teacher_z.detach()
    return (1.0 - F.cosine_similarity(z_p, teacher_z, dim=-1)).mean()


def relative_image_teacher_loss(
    z_joint: torch.Tensor,
    z_image: torch.Tensor,
    teacher_z: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Require joint input to match the teacher better than image-only input.

    L = max(0, margin - cos(z_joint, teacher) + cos(z_image, teacher)).
    """
    teacher_z = teacher_z.detach()
    sim_joint = F.cosine_similarity(z_joint, teacher_z, dim=-1)
    sim_image = F.cosine_similarity(z_image, teacher_z, dim=-1)
    return F.relu(margin - sim_joint + sim_image).mean()


def local_hard_negative_pragmatic_loss(
    z_p: torch.Tensor,
    owner_family_ids: torch.Tensor,
    is_hard_negative: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Separate each regular family cluster from only its own THN/VHN.

    For every regular anchor ``a`` in family ``f``, every other regular member
    ``p`` of ``f`` is a positive and each THN/VHN owned by ``f`` is a negative:

        cos(a, p) >= cos(a, hn_f) + margin

    Hard negatives never act as anchors or positives, and a hard negative from
    another family is deliberately absent from the comparison set.
    """
    if z_p.shape[0] <= 2 or not bool(is_hard_negative.any()):
        return z_p.sum() * 0.0

    normalized = F.normalize(z_p, dim=-1)
    similarity = normalized @ normalized.T
    family_losses = []
    for family_id in torch.unique(owner_family_ids):
        family_mask = owner_family_ids == family_id
        regular_indices = torch.where(family_mask & ~is_hard_negative)[0]
        hard_negative_indices = torch.where(family_mask & is_hard_negative)[0]
        if regular_indices.numel() < 2 or hard_negative_indices.numel() == 0:
            continue

        anchor_losses = []
        for anchor in regular_indices:
            positive_indices = regular_indices[regular_indices != anchor]
            positive_sim = similarity[anchor, positive_indices]
            negative_sim = similarity[anchor, hard_negative_indices]
            pairwise_gap = positive_sim[:, None] - negative_sim[None, :]
            anchor_losses.append(F.relu(margin - pairwise_gap).mean())
        family_losses.append(torch.stack(anchor_losses).mean())

    if not family_losses:
        return z_p.sum() * 0.0
    # Equal family weighting avoids giving families with both THN and VHN twice
    # the influence of a family with only one available hard negative.
    return torch.stack(family_losses).mean()


def masked_supervised_contrastive_loss(
    z_p: torch.Tensor,
    family_ids: torch.Tensor,
    negative_mask: torch.Tensor | None = None,
    temperature: float = 0.07,
    base_temperature: float = 0.07,
) -> torch.Tensor:
    """Compute masked supervised contrastive loss on pragmatic representations.

    For each anchor, positives are same-family samples, negatives are
    samples from confirmed-different families (per negative_mask).

    Args:
        z_p: [B, D] pragmatic representations
        family_ids: [B] integer family IDs
        negative_mask: [B, B] boolean mask where True = confirmed negative.
            If None, all different-family samples are treated as negatives.
        temperature: softmax temperature
        base_temperature: base temperature for scaling

    Returns:
        Scalar loss averaged over valid anchors
    """
    device = z_p.device
    batch_size = z_p.shape[0]

    if batch_size <= 1:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Normalize for cosine similarity
    z_p_norm = F.normalize(z_p, dim=-1)  # [B, D]

    # Cosine similarity matrix
    sim_matrix = torch.mm(z_p_norm, z_p_norm.T)  # [B, B]

    # Build positive mask: same family, excluding self
    fam_expanded = family_ids.unsqueeze(0)  # [1, B]
    pos_mask = (fam_expanded == fam_expanded.T).float()  # [B, B]
    pos_mask.fill_diagonal_(0.0)

    # Build negative mask
    if negative_mask is not None:
        neg_mask = negative_mask.float()
    else:
        neg_mask = (fam_expanded != fam_expanded.T).float()  # [B, B]

    # Compute logits with masking
    logits = sim_matrix / temperature  # [B, B]

    # Mask for valid comparisons (positive + negative, no self)
    valid_mask = pos_mask + neg_mask  # [B, B]
    logits = logits - (1.0 - valid_mask) * 1e9

    # Numerical stability
    logits_max, _ = logits.max(dim=1, keepdim=True)
    logits = logits - logits_max.detach()

    # Log-sum-exp over valid entries
    exp_logits = torch.exp(logits) * valid_mask  # [B, B]
    log_sum_exp = torch.log(exp_logits.sum(dim=1) + 1e-12)  # [B]

    # Log probability of positives
    pos_logits = logits * pos_mask  # [B, B]
    pos_count = pos_mask.sum(dim=1)  # [B]

    # Loss per anchor
    anchor_losses = []
    for i in range(batch_size):
        if pos_count[i] == 0:
            continue
        avg_pos_logit = pos_logits[i][pos_mask[i] > 0].mean()
        loss_i = -(avg_pos_logit - log_sum_exp[i])
        anchor_losses.append(loss_i)

    if not anchor_losses:
        return torch.tensor(0.0, device=device, requires_grad=True)

    scale = base_temperature / temperature
    return torch.stack(anchor_losses).mean() * scale


def pragmatic_margin_loss(
    z_p: torch.Tensor,
    family_ids: torch.Tensor,
    negative_mask: torch.Tensor | None = None,
    hard_negative_indices: torch.Tensor | None = None,
    margin: float = 0.2,
) -> torch.Tensor:
    """Pragmatic margin loss (triplet-based).

    For each anchor a:
      - Positive p: same family
      - Negative n: confirmed different family (hard negatives prioritized)

    L = max(0, margin + d(a, p) - d(a, n))

    where d is Euclidean distance on z_p.

    Args:
        z_p: [B, D] pragmatic representations
        family_ids: [B] integer family IDs
        negative_mask: [B, B] boolean mask where True = confirmed negative.
            If None, all different-family samples are negatives.
        hard_negative_indices: [B] index of hard negative for each sample,
            or -1 if no hard negative. Used to prioritize hard negatives as n.
        margin: pragmatic distance margin (m_p)

    Returns:
        Scalar loss averaged over valid triplets
    """
    device = z_p.device
    batch_size = z_p.shape[0]

    if batch_size <= 2:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Pairwise Euclidean distance on normalized representations. This is
    # equivalent to a monotonic transform of cosine distance and prevents the
    # projection head from satisfying the margin by only increasing norms.
    z_p_norm = F.normalize(z_p, dim=-1)
    z_p_sq = (z_p_norm ** 2).sum(dim=-1, keepdim=True)  # [B, 1]
    dist_sq = z_p_sq + z_p_sq.T - 2.0 * torch.mm(z_p_norm, z_p_norm.T)  # [B, B]
    dist_sq = torch.clamp(dist_sq, min=0.0)
    dist = torch.sqrt(dist_sq + 1e-8)  # [B, B]

    # Build masks
    fam_expanded = family_ids.unsqueeze(0)  # [1, B]
    pos_mask = (fam_expanded == fam_expanded.T)  # [B, B]
    pos_mask.fill_diagonal_(False)

    if negative_mask is not None:
        neg_mask = negative_mask.bool()
    else:
        neg_mask = (fam_expanded != fam_expanded.T)  # [B, B]

    # Collect triplet losses
    triplet_losses = []

    for a in range(batch_size):
        # Find positives (same family)
        pos_indices = torch.where(pos_mask[a])[0]
        if len(pos_indices) == 0:
            continue

        # Find negatives (confirmed different family)
        neg_indices = torch.where(neg_mask[a])[0]
        if len(neg_indices) == 0:
            continue

        # Prioritize hard negative if available
        hn_idx = -1
        if hard_negative_indices is not None:
            hn_idx_val = hard_negative_indices[a].item()
            if hn_idx_val >= 0 and hn_idx_val in neg_indices:
                hn_idx = hn_idx_val

        # For each positive, compute triplet loss
        for p in pos_indices:
            d_ap = dist[a, p]

            if hn_idx >= 0:
                # Use hard negative
                d_an = dist[a, hn_idx]
                loss = torch.clamp(margin + d_ap - d_an, min=0.0)
                triplet_losses.append(loss)
            else:
                # Batches are small; using all negatives is deterministic and
                # avoids noisy validation loss / best-checkpoint selection.
                for n in neg_indices:
                    d_an = dist[a, n]
                    loss = torch.clamp(margin + d_ap - d_an, min=0.0)
                    triplet_losses.append(loss)

    if not triplet_losses:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return torch.stack(triplet_losses).mean()
