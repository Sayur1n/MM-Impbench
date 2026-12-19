"""Training metrics tracker.

Tracks:
    - total loss
    - ranking loss (L_rank = L_intra + λ_inter * L_inter)
    - ranking loss components (L_intra, L_inter)
    - pragmatic contrastive loss (L_contrast)
    - pragmatic margin loss (L_margin)
    - implicitness ranking accuracy
    - mean S_imp for E samples
    - mean S_imp for I samples
    - family-level pragmatic similarity
    - ranking pair counts (intra, inter, E-ID, E-D)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class StepMetrics:
    """Metrics for a single training step."""

    total_loss: float = 0.0
    ranking_loss: float = 0.0
    ranking_intra_loss: float = 0.0
    ranking_inter_loss: float = 0.0
    contrastive_loss: float = 0.0
    margin_loss: float = 0.0
    teacher_alignment_loss: float = 0.0
    image_gain_loss: float = 0.0
    hard_negative_loss: float = 0.0
    modality_gate_ordinal_loss: float = 0.0
    modality_gate_accuracy: float = 0.0
    num_modality_gate_pairs: int = 0
    ranking_accuracy: float = 0.0
    mean_s_imp_explicit: float = 0.0
    mean_s_imp_implicit: float = 0.0
    family_pragmatic_similarity: float = 0.0
    num_families: int = 0
    num_ranking_pairs: int = 0
    num_intra_pairs: int = 0
    num_inter_pairs: int = 0
    num_intra_correct: int = 0
    num_inter_correct: int = 0
    num_intra_e_id_pairs: int = 0
    num_intra_e_d_pairs: int = 0
    num_inter_e_id_pairs: int = 0
    num_inter_e_d_pairs: int = 0
    num_hard_negative_rank_pairs: int = 0
    num_hard_negative_rank_correct: int = 0
    num_thn_rank_pairs: int = 0
    num_thn_rank_correct: int = 0
    num_vhn_rank_pairs: int = 0
    num_vhn_rank_correct: int = 0


class TrainingMetrics:
    """Accumulates metrics over steps and computes epoch-level statistics."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all accumulated metrics."""
        self._total_loss = 0.0
        self._ranking_loss = 0.0
        self._ranking_intra_loss = 0.0
        self._ranking_inter_loss = 0.0
        self._contrastive_loss = 0.0
        self._margin_loss = 0.0
        self._teacher_alignment_loss = 0.0
        self._image_gain_loss = 0.0
        self._hard_negative_loss = 0.0
        self._modality_gate_ordinal_loss = 0.0
        self._modality_gate_correct = 0
        self._modality_gate_pairs = 0
        self._ranking_correct = 0
        self._ranking_total = 0
        self._intra_pairs = 0
        self._inter_pairs = 0
        self._intra_correct = 0
        self._inter_correct = 0
        self._intra_e_id_pairs = 0
        self._intra_e_d_pairs = 0
        self._inter_e_id_pairs = 0
        self._inter_e_d_pairs = 0
        self._hard_negative_rank_pairs = 0
        self._hard_negative_rank_correct = 0
        self._thn_rank_pairs = 0
        self._thn_rank_correct = 0
        self._vhn_rank_pairs = 0
        self._vhn_rank_correct = 0
        self._s_imp_explicit: list[float] = []
        self._s_imp_implicit: list[float] = []
        self._family_similarities: list[float] = []
        self._num_steps = 0

    def update(self, step_metrics: StepMetrics):
        """Update with metrics from a training step."""
        self._total_loss += step_metrics.total_loss
        self._ranking_loss += step_metrics.ranking_loss
        self._ranking_intra_loss += step_metrics.ranking_intra_loss
        self._ranking_inter_loss += step_metrics.ranking_inter_loss
        self._contrastive_loss += step_metrics.contrastive_loss
        self._margin_loss += step_metrics.margin_loss
        self._teacher_alignment_loss += step_metrics.teacher_alignment_loss
        self._image_gain_loss += step_metrics.image_gain_loss
        self._hard_negative_loss += step_metrics.hard_negative_loss
        self._modality_gate_ordinal_loss += step_metrics.modality_gate_ordinal_loss
        self._modality_gate_correct += int(
            step_metrics.modality_gate_accuracy
            * step_metrics.num_modality_gate_pairs
        )
        self._modality_gate_pairs += step_metrics.num_modality_gate_pairs
        self._ranking_correct += int(
            step_metrics.ranking_accuracy * step_metrics.num_ranking_pairs
        )
        self._ranking_total += step_metrics.num_ranking_pairs
        self._intra_pairs += step_metrics.num_intra_pairs
        self._inter_pairs += step_metrics.num_inter_pairs
        self._intra_correct += step_metrics.num_intra_correct
        self._inter_correct += step_metrics.num_inter_correct
        self._intra_e_id_pairs += step_metrics.num_intra_e_id_pairs
        self._intra_e_d_pairs += step_metrics.num_intra_e_d_pairs
        self._inter_e_id_pairs += step_metrics.num_inter_e_id_pairs
        self._inter_e_d_pairs += step_metrics.num_inter_e_d_pairs
        self._hard_negative_rank_pairs += step_metrics.num_hard_negative_rank_pairs
        self._hard_negative_rank_correct += step_metrics.num_hard_negative_rank_correct
        self._thn_rank_pairs += step_metrics.num_thn_rank_pairs
        self._thn_rank_correct += step_metrics.num_thn_rank_correct
        self._vhn_rank_pairs += step_metrics.num_vhn_rank_pairs
        self._vhn_rank_correct += step_metrics.num_vhn_rank_correct
        self._s_imp_explicit.append(step_metrics.mean_s_imp_explicit)
        self._s_imp_implicit.append(step_metrics.mean_s_imp_implicit)
        self._family_similarities.append(step_metrics.family_pragmatic_similarity)
        self._num_steps += 1

    def compute(self) -> dict[str, float]:
        """Compute epoch-level metrics."""
        if self._num_steps == 0:
            return {
                "total_loss": 0.0,
                "ranking_loss": 0.0,
                "ranking_intra_loss": 0.0,
                "ranking_inter_loss": 0.0,
                "contrastive_loss": 0.0,
                "margin_loss": 0.0,
                "teacher_alignment_loss": 0.0,
                "image_gain_loss": 0.0,
                "hard_negative_loss": 0.0,
                "modality_gate_ordinal_loss": 0.0,
                "modality_gate_accuracy": 0.0,
                "num_modality_gate_pairs": 0,
                "ranking_accuracy": 0.0,
                "mean_s_imp_explicit": 0.0,
                "mean_s_imp_implicit": 0.0,
                "family_pragmatic_similarity": 0.0,
                "num_intra_pairs": 0,
                "num_inter_pairs": 0,
                "num_intra_e_id_pairs": 0,
                "num_intra_e_d_pairs": 0,
                "num_inter_e_id_pairs": 0,
                "num_inter_e_d_pairs": 0,
                "hard_negative_ranking_accuracy": 0.0,
                "thn_ranking_accuracy": 0.0,
                "vhn_ranking_accuracy": 0.0,
                "num_hard_negative_rank_pairs": 0,
                "num_thn_rank_pairs": 0,
                "num_vhn_rank_pairs": 0,
            }

        return {
            "total_loss": self._total_loss / self._num_steps,
            "ranking_loss": self._ranking_loss / self._num_steps,
            "ranking_intra_loss": self._ranking_intra_loss / self._num_steps,
            "ranking_inter_loss": self._ranking_inter_loss / self._num_steps,
            "contrastive_loss": self._contrastive_loss / self._num_steps,
            "margin_loss": self._margin_loss / self._num_steps,
            "teacher_alignment_loss": self._teacher_alignment_loss / self._num_steps,
            "image_gain_loss": self._image_gain_loss / self._num_steps,
            "hard_negative_loss": self._hard_negative_loss / self._num_steps,
            "modality_gate_ordinal_loss": (
                self._modality_gate_ordinal_loss / self._num_steps
            ),
            "modality_gate_accuracy": (
                self._modality_gate_correct / max(self._modality_gate_pairs, 1)
            ),
            "num_modality_gate_pairs": self._modality_gate_pairs,
            "ranking_accuracy": (
                self._ranking_correct / max(self._ranking_total, 1)
            ),
            # Separate intra/inter accuracies. `ranking_accuracy` above is the
            # pair-pooled value dominated by inter pairs; balanced accuracy is
            # (intra + inter) / 2, matching the evaluation script's definition.
            "intra_accuracy": (
                self._intra_correct / max(self._intra_pairs, 1)
            ),
            "inter_accuracy": (
                self._inter_correct / max(self._inter_pairs, 1)
            ),
            "balanced_accuracy": (
                (
                    self._intra_correct / max(self._intra_pairs, 1)
                    + self._inter_correct / max(self._inter_pairs, 1)
                ) / 2.0
            ),
            "mean_s_imp_explicit": (
                sum(self._s_imp_explicit) / len(self._s_imp_explicit)
                if self._s_imp_explicit
                else 0.0
            ),
            "mean_s_imp_implicit": (
                sum(self._s_imp_implicit) / len(self._s_imp_implicit)
                if self._s_imp_implicit
                else 0.0
            ),
            "family_pragmatic_similarity": (
                sum(self._family_similarities) / len(self._family_similarities)
                if self._family_similarities
                else 0.0
            ),
            "num_intra_pairs": self._intra_pairs,
            "num_inter_pairs": self._inter_pairs,
            "num_intra_e_id_pairs": self._intra_e_id_pairs,
            "num_intra_e_d_pairs": self._intra_e_d_pairs,
            "num_inter_e_id_pairs": self._inter_e_id_pairs,
            "num_inter_e_d_pairs": self._inter_e_d_pairs,
            "hard_negative_ranking_accuracy": (
                self._hard_negative_rank_correct
                / max(self._hard_negative_rank_pairs, 1)
            ),
            "thn_ranking_accuracy": (
                self._thn_rank_correct / max(self._thn_rank_pairs, 1)
            ),
            "vhn_ranking_accuracy": (
                self._vhn_rank_correct / max(self._vhn_rank_pairs, 1)
            ),
            "num_hard_negative_rank_pairs": self._hard_negative_rank_pairs,
            "num_thn_rank_pairs": self._thn_rank_pairs,
            "num_vhn_rank_pairs": self._vhn_rank_pairs,
        }


@torch.no_grad()
def compute_step_metrics(
    s_imp: torch.Tensor,
    s_cos: torch.Tensor,
    z_p: torch.Tensor,
    family_ids: torch.Tensor,
    implicit_labels: torch.Tensor,
    total_loss: float,
    ranking_loss: float,
    ranking_intra_loss: float,
    ranking_inter_loss: float,
    contrastive_loss: float,
    margin_loss: float,
    ranking_accuracy: float,
    num_ranking_pairs: int,
    num_intra_pairs: int,
    num_inter_pairs: int,
    num_intra_e_id_pairs: int,
    num_intra_e_d_pairs: int,
    num_inter_e_id_pairs: int,
    num_inter_e_d_pairs: int,
    num_intra_correct: int = 0,
    num_inter_correct: int = 0,
    num_hard_negative_rank_pairs: int = 0,
    num_hard_negative_rank_correct: int = 0,
    num_thn_rank_pairs: int = 0,
    num_thn_rank_correct: int = 0,
    num_vhn_rank_pairs: int = 0,
    num_vhn_rank_correct: int = 0,
    teacher_alignment_loss: float = 0.0,
    image_gain_loss: float = 0.0,
    hard_negative_loss: float = 0.0,
    modality_gate_ordinal_loss: float = 0.0,
    modality_gate_accuracy: float = 0.0,
    num_modality_gate_pairs: int = 0,
) -> StepMetrics:
    """Compute metrics for a single training step.

    Returns:
        StepMetrics with computed statistics
    """
    metrics = StepMetrics(
        total_loss=total_loss,
        ranking_loss=ranking_loss,
        ranking_intra_loss=ranking_intra_loss,
        ranking_inter_loss=ranking_inter_loss,
        contrastive_loss=contrastive_loss,
        margin_loss=margin_loss,
        teacher_alignment_loss=teacher_alignment_loss,
        image_gain_loss=image_gain_loss,
        hard_negative_loss=hard_negative_loss,
        modality_gate_ordinal_loss=modality_gate_ordinal_loss,
        modality_gate_accuracy=modality_gate_accuracy,
        num_modality_gate_pairs=num_modality_gate_pairs,
        ranking_accuracy=ranking_accuracy,
        num_ranking_pairs=num_ranking_pairs,
        num_intra_pairs=num_intra_pairs,
        num_inter_pairs=num_inter_pairs,
        num_intra_correct=num_intra_correct,
        num_inter_correct=num_inter_correct,
        num_intra_e_id_pairs=num_intra_e_id_pairs,
        num_intra_e_d_pairs=num_intra_e_d_pairs,
        num_inter_e_id_pairs=num_inter_e_id_pairs,
        num_inter_e_d_pairs=num_inter_e_d_pairs,
        num_hard_negative_rank_pairs=num_hard_negative_rank_pairs,
        num_hard_negative_rank_correct=num_hard_negative_rank_correct,
        num_thn_rank_pairs=num_thn_rank_pairs,
        num_thn_rank_correct=num_thn_rank_correct,
        num_vhn_rank_pairs=num_vhn_rank_pairs,
        num_vhn_rank_correct=num_vhn_rank_correct,
    )

    # Mean S_imp for E and I samples
    exp_mask = implicit_labels == 0
    imp_mask = implicit_labels == 1

    if exp_mask.any():
        metrics.mean_s_imp_explicit = s_imp[exp_mask].mean().item()
    if imp_mask.any():
        metrics.mean_s_imp_implicit = s_imp[imp_mask].mean().item()

    # Family-level pragmatic similarity
    unique_families = torch.unique(family_ids)
    family_sims = []
    for fam in unique_families:
        fam_mask = family_ids == fam
        fam_z_p = z_p[fam_mask]

        if len(fam_z_p) < 2:
            continue

        # Compute pairwise cosine similarity within family
        fam_z_p_norm = F.normalize(fam_z_p, dim=-1)
        sim_matrix = torch.mm(fam_z_p_norm, fam_z_p_norm.T)

        # Average over upper triangle (excluding diagonal)
        n = len(fam_z_p)
        upper_mask = torch.triu(torch.ones(n, n, device=sim_matrix.device), diagonal=1).bool()
        if upper_mask.any():
            family_sims.append(sim_matrix[upper_mask].mean().item())

    if family_sims:
        metrics.family_pragmatic_similarity = sum(family_sims) / len(family_sims)
        metrics.num_families = len(family_sims)

    return metrics
