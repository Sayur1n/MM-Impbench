"""Unified training script for MM-ImpScore (BLIP-2 and Qwen3-VL-Embedding-8B).

Supports both single-GPU training and multi-GPU family-aware data parallelism
via ``torchrun`` (detected automatically from ``RANK``/``WORLD_SIZE``).

Usage:
    # BLIP-2 backbone (single GPU)
    python train.py --config-name=blip2

    # Qwen3-VL-Embedding-8B backbone (single GPU)
    python train.py --config-name=qwen3_vl_embedding

    # Qwen3-VL-Embedding-8B backbone (multi-GPU via torchrun)
    torchrun --standalone --nproc_per_node=4 train.py --config-name=qwen3_vl_embedding
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # Keep non-TensorBoard evaluation/tests importable.
    SummaryWriter = None

from data import (
    DistributedFamilyBatchSampler,
    FamilyAwareBatchSampler,
    FamilyAwareCollator,
    NegativeMaskBuilder,
    SemanticFamilyDataset,
    SourceBalancedFamilyBatchSampler,
    TextAugmenter,
    resolve_family_batch_layout,
)
from losses import (
    enabled_hard_negative_rank_kinds,
    family_ranking_loss,
    local_hard_negative_pragmatic_loss,
    masked_supervised_contrastive_loss,
    modality_gate_batch_ordinal_loss,
    pragmatic_margin_loss,
    relative_image_teacher_loss,
    ranking_eligible_mask,
    teacher_alignment_loss,
)
from models import ImplicitnessScoreModel
from utils import (
    TrainingMetrics,
    atomic_torch_save,
    build_model,
    build_optimizer,
    build_scheduler,
    checkpoint_model_state,
    destroy_distributed,
    distributed_barrier,
    distributed_is_active,
    distributed_rank,
    distributed_world_size,
    initialize_distributed_from_torchrun,
    is_main_process,
    load_checkpoint_config,
    load_trainable_state_dict,
    save_checkpoint_config,
    reduce_epoch_metrics,
    synchronize_trainable_gradients,
    synchronize_trainable_parameters,
    trainable_state_dict,
)
from utils.metrics import compute_step_metrics

logger = logging.getLogger(__name__)


def _optional_vlm_inputs(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Move Qwen3-VL-only batch fields without changing the BLIP-2 path."""
    names = (
        "image_grid_thw",
        "joint_input_ids",
        "joint_attention_mask",
        "mm_token_type_ids",
        "image_only_input_ids",
        "image_only_attention_mask",
        "image_only_mm_token_type_ids",
    )
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in names
        if name in batch
    }


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pragmatic_objective(
    model: ImplicitnessScoreModel,
    output,
    batch: dict,
    family_ids: torch.Tensor,
    negative_mask: torch.Tensor,
    hard_negative_indices: torch.Tensor | None,
    cfg: DictConfig,
    device: torch.device,
    teacher_z: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exactly the pragmatic losses selected by model.pragmatic_mode."""
    zero = output.z_p.sum() * 0.0
    losses = {
        "contrastive": zero,
        "margin": zero,
        "teacher_alignment": zero,
        "image_gain": zero,
    }

    uses_contrastive = model.pragmatic_mode in {
        "contrastive",
        "contrastive_image_residual",
        "mixed_supervision",
    }
    uses_teacher = model.requires_teacher

    if uses_contrastive:
        losses["contrastive"] = masked_supervised_contrastive_loss(
            z_p=output.z_p,
            family_ids=family_ids,
            negative_mask=negative_mask,
            temperature=cfg.loss.contrastive.temperature,
            base_temperature=cfg.loss.contrastive.base_temperature,
        )
        losses["margin"] = pragmatic_margin_loss(
            z_p=output.z_p,
            family_ids=family_ids,
            negative_mask=negative_mask,
            hard_negative_indices=hard_negative_indices,
            margin=cfg.loss.m_prag,
        )

    if uses_teacher:
        if "teacher_input_ids" not in batch:
            raise KeyError(
                f"Pragmatic mode {model.pragmatic_mode!r} requires E-ID "
                "teacher tensors from ImplicitDataset(include_teacher=True)"
            )
        if teacher_z is None:
            teacher_z = model.encode_pragmatic_teacher(
                batch["teacher_input_ids"].to(device),
                batch["teacher_attention_mask"].to(device),
            )
        losses["teacher_alignment"] = teacher_alignment_loss(
            model.project_pragmatic_for_teacher(output.z_p), teacher_z
        )

    teacher_cfg = cfg.loss.teacher
    if model.pragmatic_mode == "teacher_alignment_relative":
        if output.z_p_image is None:
            raise RuntimeError("Relative teacher mode requires output.z_p_image")
        losses["image_gain"] = relative_image_teacher_loss(
            z_joint=model.project_pragmatic_for_teacher(output.z_p),
            z_image=model.project_pragmatic_for_teacher(output.z_p_image),
            teacher_z=teacher_z,
            margin=teacher_cfg.image_gain_margin,
        )

    losses["weighted"] = (
        cfg.loss.lambda_c * losses["contrastive"]
        + cfg.loss.lambda_m * losses["margin"]
        + teacher_cfg.lambda_alignment * losses["teacher_alignment"]
        + teacher_cfg.lambda_image_gain * losses["image_gain"]
    )
    return losses


@dataclass
class GroupedObjectiveOutput:
    """Losses and pair statistics averaged over independent logical groups."""

    total: torch.Tensor
    ranking: torch.Tensor
    ranking_intra: torch.Tensor
    ranking_inter: torch.Tensor
    contrastive: torch.Tensor
    margin: torch.Tensor
    teacher_alignment: torch.Tensor
    image_gain: torch.Tensor
    hard_negative: torch.Tensor
    modality_gate_ordinal: torch.Tensor
    ranking_accuracy: float
    intra_pairs: int
    inter_pairs: int
    intra_correct: int
    inter_correct: int
    intra_e_id_pairs: int
    intra_e_d_pairs: int
    inter_e_id_pairs: int
    inter_e_d_pairs: int
    hard_negative_pairs: int
    hard_negative_correct: int
    thn_pairs: int
    thn_correct: int
    vhn_pairs: int
    vhn_correct: int
    modality_gate_pairs: int
    modality_gate_correct: int
    num_groups: int


def compute_grouped_objective(
    model: ImplicitnessScoreModel,
    output,
    batch: dict,
    family_ids: torch.Tensor,
    implicit_labels: torch.Tensor,
    sample_types: torch.Tensor,
    negative_mask: torch.Tensor,
    hard_negative_indices: torch.Tensor | None,
    cfg: DictConfig,
    device: torch.device,
) -> GroupedObjectiveOutput:
    """Compute losses independently inside each logical group, then average.

    The expensive model forward has already processed the full physical batch.
    No ranking, contrastive, or margin pair crosses a loss-group boundary.
    """
    if hard_negative_indices is not None:
        raise ValueError(
            "Attached hard_negative_indices are no longer supported; flatten "
            "THN/VHN samples and provide batch['is_hard_negative'] instead"
        )

    loss_group_ids = batch.get("loss_group_ids")
    if loss_group_ids is None:
        loss_group_ids = torch.zeros(len(family_ids), dtype=torch.long)
    loss_group_ids = loss_group_ids.to(device)
    unique_groups = torch.unique(loss_group_ids, sorted=True)
    if unique_groups.numel() == 0:
        raise ValueError("Cannot compute grouped objective for an empty batch")
    for family_id in torch.unique(family_ids):
        family_groups = torch.unique(loss_group_ids[family_ids == family_id])
        if family_groups.numel() != 1:
            raise ValueError(
                f"Family {family_id.item()} was split across logical loss groups"
            )

    is_hard_negative = batch.get("is_hard_negative")
    if is_hard_negative is None:
        is_hard_negative = torch.zeros(len(family_ids), dtype=torch.bool)
    is_hard_negative = is_hard_negative.to(device=device, dtype=torch.bool)
    hard_negative_kinds = batch.get(
        "hard_negative_kinds", [""] * len(family_ids)
    )
    if len(hard_negative_kinds) != len(family_ids):
        raise ValueError("hard_negative_kinds must align with the flattened batch")
    hard_negative_source_types = batch.get(
        "hard_negative_source_types", [""] * len(family_ids)
    )
    if len(hard_negative_source_types) != len(family_ids):
        raise ValueError(
            "hard_negative_source_types must align with the flattened batch"
        )

    full_teacher_z = None
    if model.requires_teacher:
        if "teacher_input_ids" not in batch:
            raise KeyError(
                f"Pragmatic mode {model.pragmatic_mode!r} requires E-ID teacher tensors"
            )
        # THN/VHN do not share the owner family's proposition, so aligning
        # them to its E-ID teacher would be contradictory supervision. Encode
        # only regular members once for the full packed physical batch.
        teacher_indices = torch.where(~is_hard_negative)[0]
        if teacher_indices.numel() == 0:
            raise ValueError("Teacher mode received a batch without regular members")
        encoded_teacher = model.encode_pragmatic_teacher(
            batch["teacher_input_ids"][teacher_indices.cpu()].to(device),
            batch["teacher_attention_mask"][teacher_indices.cpu()].to(device),
        )
        full_teacher_z = output.z_p.new_zeros(
            (len(family_ids), encoded_teacher.shape[-1])
        )
        full_teacher_z[teacher_indices] = encoded_teacher

    group_totals = []
    group_ranking = []
    group_ranking_intra = []
    group_ranking_inter = []
    group_contrastive = []
    group_margin = []
    group_alignment = []
    group_image_gain = []
    group_hard_negative = []
    correct_pairs = 0.0
    intra_pairs = inter_pairs = 0
    intra_correct = inter_correct = 0
    intra_e_id_pairs = intra_e_d_pairs = 0
    inter_e_id_pairs = inter_e_d_pairs = 0
    hard_negative_pairs = hard_negative_correct = 0
    thn_pairs = thn_correct = 0
    vhn_pairs = vhn_correct = 0
    modality_gate_pairs = modality_gate_correct = 0
    ranking_cfg = cfg.loss.ranking
    rank_hard_negative_kinds = enabled_hard_negative_rank_kinds(ranking_cfg)
    hard_negative_cfg = cfg.loss.get("hard_negative", {})
    hard_negative_enabled = bool(hard_negative_cfg.get("enabled", True))
    hard_negative_margin = float(hard_negative_cfg.get("margin", 0.2))
    hard_negative_weight = float(hard_negative_cfg.get("lambda", 1.0))
    gate_loss_cfg = cfg.loss.get("modality_gate", {}) or {}
    gate_ordinal_enabled = bool(gate_loss_cfg.get("ordinal_enabled", False))
    gate_ordinal_margin = float(gate_loss_cfg.get("ordinal_margin", 0.02))
    gate_ordinal_weight = float(gate_loss_cfg.get("lambda_ordinal", 0.1))
    if gate_ordinal_weight < 0:
        raise ValueError("loss.modality_gate.lambda_ordinal must be non-negative")
    if gate_ordinal_enabled and output.modality_weights is None:
        raise ValueError(
            "Modality-gate ordinal loss requires "
            "model.compositional.modality_gate.enabled=true"
        )

    # Apply the weak ordinal prior once over all regular members in the
    # physical batch. This replaces the old per-family hard assumption.
    regular_batch_mask = ~is_hard_negative
    batch_gate_ordinal = (
        modality_gate_batch_ordinal_loss(
            modality_weights=output.modality_weights[regular_batch_mask],
            sample_types=sample_types[regular_batch_mask],
            margin=gate_ordinal_margin,
        )
        if gate_ordinal_enabled
        else None
    )
    batch_gate_ordinal_loss = (
        batch_gate_ordinal.loss
        if batch_gate_ordinal is not None
        else output.z_c.sum() * 0.0
    )
    if batch_gate_ordinal is not None:
        modality_gate_pairs = batch_gate_ordinal.pairs
        modality_gate_correct = batch_gate_ordinal.correct

    for group_id in unique_groups:
        indices = torch.where(loss_group_ids == group_id)[0]
        group_output = replace(
            output,
            s_imp=output.s_imp[indices],
            s_cos=output.s_cos[indices],
            z_c=output.z_c[indices],
            z_p=output.z_p[indices],
            e_I=output.e_I[indices],
            e_T=output.e_T[indices],
            z_p_image=(
                output.z_p_image[indices]
                if output.z_p_image is not None
                else None
            ),
            modality_weights=(
                output.modality_weights[indices]
                if output.modality_weights is not None
                else None
            ),
        )
        group_family_ids_all = family_ids[indices]
        group_hn_mask = is_hard_negative[indices]
        group_hn_kinds = [hard_negative_kinds[index] for index in indices.tolist()]
        group_hn_source_types = [
            hard_negative_source_types[index] for index in indices.tolist()
        ]
        group_rank_mask = ranking_eligible_mask(
            implicit_labels=implicit_labels[indices],
            is_hard_negative=group_hn_mask,
            hard_negative_kinds=group_hn_kinds,
            enabled_kinds=rank_hard_negative_kinds,
        )
        rank_indices = indices[group_rank_mask]
        rank_local_indices = torch.where(group_rank_mask)[0].tolist()
        rank_hn_source_types = [
            group_hn_source_types[index] for index in rank_local_indices
        ]
        regular_indices = indices[~group_hn_mask]
        if regular_indices.numel() == 0:
            raise ValueError(f"Loss group {group_id.item()} has no regular members")
        regular_output = replace(
            output,
            s_imp=output.s_imp[regular_indices],
            s_cos=output.s_cos[regular_indices],
            z_c=output.z_c[regular_indices],
            z_p=output.z_p[regular_indices],
            e_I=output.e_I[regular_indices],
            e_T=output.e_T[regular_indices],
            z_p_image=(
                output.z_p_image[regular_indices]
                if output.z_p_image is not None
                else None
            ),
            modality_weights=(
                output.modality_weights[regular_indices]
                if output.modality_weights is not None
                else None
            ),
        )
        group_family_ids = family_ids[regular_indices]
        group_negative_mask = negative_mask[regular_indices][:, regular_indices]
        group_batch = _slice_teacher_batch(batch, regular_indices.cpu())

        rank_output = family_ranking_loss(
            scores=output.s_imp[rank_indices],
            family_ids=family_ids[rank_indices],
            implicit_labels=implicit_labels[rank_indices],
            sample_types=sample_types[rank_indices],
            margin_imp=ranking_cfg.margin_imp,
            margin_inter=ranking_cfg.margin_inter,
            lambda_inter=ranking_cfg.lambda_inter,
            intra_weight_e_id=ranking_cfg.intra.weight_e_id,
            intra_weight_e_d=ranking_cfg.intra.weight_e_d,
            inter_weight_e_id=ranking_cfg.inter.weight_e_id,
            inter_weight_e_d=ranking_cfg.inter.weight_e_d,
            hard_negative_source_types=rank_hn_source_types,
            lambda_thn=float(
                ranking_cfg.get("hard_negatives", {}).get("lambda_thn", 1.0)
            ),
            lambda_vhn=float(
                ranking_cfg.get("hard_negatives", {}).get("lambda_vhn", 0.5)
            ),
        )
        pragmatic_losses = compute_pragmatic_objective(
            model=model,
            output=regular_output,
            batch=group_batch,
            family_ids=group_family_ids,
            negative_mask=group_negative_mask,
            hard_negative_indices=None,
            cfg=cfg,
            device=device,
            teacher_z=(
                full_teacher_z[regular_indices]
                if full_teacher_z is not None
                else None
            ),
        )
        hard_negative_loss = (
            local_hard_negative_pragmatic_loss(
                z_p=group_output.z_p,
                owner_family_ids=group_family_ids_all,
                is_hard_negative=group_hn_mask,
                margin=hard_negative_margin,
            )
            if hard_negative_enabled
            else group_output.z_p.sum() * 0.0
        )
        group_total = (
            rank_output.total
            + pragmatic_losses["weighted"]
            + hard_negative_weight * hard_negative_loss
        )

        group_totals.append(group_total)
        group_ranking.append(rank_output.total)
        group_ranking_intra.append(rank_output.intra)
        group_ranking_inter.append(rank_output.inter)
        group_contrastive.append(pragmatic_losses["contrastive"])
        group_margin.append(pragmatic_losses["margin"])
        group_alignment.append(pragmatic_losses["teacher_alignment"])
        group_image_gain.append(pragmatic_losses["image_gain"])
        group_hard_negative.append(hard_negative_loss)

        group_pair_count = rank_output.intra_pairs + rank_output.inter_pairs
        correct_pairs += rank_output.ranking_accuracy * group_pair_count
        intra_pairs += rank_output.intra_pairs
        inter_pairs += rank_output.inter_pairs
        intra_correct += rank_output.intra_correct
        inter_correct += rank_output.inter_correct
        intra_e_id_pairs += rank_output.intra_e_id_pairs
        intra_e_d_pairs += rank_output.intra_e_d_pairs
        inter_e_id_pairs += rank_output.inter_e_id_pairs
        inter_e_d_pairs += rank_output.inter_e_d_pairs
        hard_negative_pairs += rank_output.hard_negative_pairs
        hard_negative_correct += rank_output.hard_negative_correct
        thn_pairs += rank_output.thn_pairs
        thn_correct += rank_output.thn_correct
        vhn_pairs += rank_output.vhn_pairs
        vhn_correct += rank_output.vhn_correct

    total_pairs = intra_pairs + inter_pairs
    return GroupedObjectiveOutput(
        total=(
            torch.stack(group_totals).mean()
            + gate_ordinal_weight * batch_gate_ordinal_loss
        ),
        ranking=torch.stack(group_ranking).mean(),
        ranking_intra=torch.stack(group_ranking_intra).mean(),
        ranking_inter=torch.stack(group_ranking_inter).mean(),
        contrastive=torch.stack(group_contrastive).mean(),
        margin=torch.stack(group_margin).mean(),
        teacher_alignment=torch.stack(group_alignment).mean(),
        image_gain=torch.stack(group_image_gain).mean(),
        hard_negative=torch.stack(group_hard_negative).mean(),
        modality_gate_ordinal=batch_gate_ordinal_loss,
        ranking_accuracy=correct_pairs / max(total_pairs, 1),
        intra_pairs=intra_pairs,
        inter_pairs=inter_pairs,
        intra_correct=intra_correct,
        inter_correct=inter_correct,
        intra_e_id_pairs=intra_e_id_pairs,
        intra_e_d_pairs=intra_e_d_pairs,
        inter_e_id_pairs=inter_e_id_pairs,
        inter_e_d_pairs=inter_e_d_pairs,
        hard_negative_pairs=hard_negative_pairs,
        hard_negative_correct=hard_negative_correct,
        thn_pairs=thn_pairs,
        thn_correct=thn_correct,
        vhn_pairs=vhn_pairs,
        vhn_correct=vhn_correct,
        modality_gate_pairs=modality_gate_pairs,
        modality_gate_correct=modality_gate_correct,
        num_groups=len(group_totals),
    )


def _slice_teacher_batch(batch: dict, indices: torch.Tensor) -> dict:
    if "teacher_input_ids" not in batch:
        return {}
    return {
        "teacher_input_ids": batch["teacher_input_ids"][indices],
        "teacher_attention_mask": batch["teacher_attention_mask"][indices],
    }


def train_one_epoch(
    model: ImplicitnessScoreModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    cfg: DictConfig,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter | None,
    global_step: int,
) -> tuple[dict[str, float], int]:
    """Train for one epoch.

    Returns:
        metrics_dict: epoch-level metrics
        global_step: updated global step counter
    """
    model.train()
    metrics_tracker = TrainingMetrics()

    for batch_idx, batch in enumerate(dataloader):
        # Move to device
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        qformer_input_ids = batch["qformer_input_ids"].to(device, non_blocking=True)
        qformer_attention_mask = batch["qformer_attention_mask"].to(
            device, non_blocking=True
        )
        family_ids = batch["family_ids"].to(device, non_blocking=True)
        implicit_labels = batch["implicit_labels"].to(device, non_blocking=True)
        sample_types = batch["sample_types"].to(device, non_blocking=True)
        negative_mask = batch["negative_mask"].to(device, non_blocking=True)
        is_hard_negative = batch.get(
            "is_hard_negative", torch.zeros(len(family_ids), dtype=torch.bool)
        ).to(device, non_blocking=True)
        regular_mask = ~is_hard_negative

        augmented_count = sum(bool(styles) for styles in batch["augmentation_styles"])
        style_rewrite_count = sum(bool(style) for style in batch["style_rewrites"])

        # Forward pass
        output = model(
            pixel_values=pixel_values,
            qformer_input_ids=qformer_input_ids,
            qformer_attention_mask=qformer_attention_mask,
            **_optional_vlm_inputs(batch, device),
        )

        grouped = compute_grouped_objective(
            model=model,
            output=output,
            batch=batch,
            family_ids=family_ids,
            implicit_labels=implicit_labels,
            sample_types=sample_types,
            negative_mask=negative_mask,
            hard_negative_indices=None,
            cfg=cfg,
            device=device,
        )
        loss = grouped.total
        loss_rank = grouped.ranking
        loss_contrast = grouped.contrastive
        loss_margin = grouped.margin
        loss_alignment = grouped.teacher_alignment
        loss_image_gain = grouped.image_gain
        loss_hard_negative = grouped.hard_negative
        loss_gate_ordinal = grouped.modality_gate_ordinal

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # The dedicated VLM multi-GPU entry point initializes a process group.
        # Qwen stays frozen and replicated; only the small trainable heads need
        # gradient averaging. Single-GPU training is unchanged.
        synchronize_trainable_gradients(model)

        # Gradient clipping
        if cfg.training.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.trainable_parameters(),
                cfg.training.gradient_clip,
            )

        optimizer.step()
        scheduler.step()

        # Compute step metrics
        step_metrics = compute_step_metrics(
            s_imp=output.s_imp.detach()[regular_mask],
            s_cos=output.s_cos[regular_mask],
            z_p=output.z_p.detach()[regular_mask],
            family_ids=family_ids[regular_mask],
            implicit_labels=implicit_labels[regular_mask],
            total_loss=loss.item(),
            ranking_loss=loss_rank.item(),
            ranking_intra_loss=grouped.ranking_intra.item(),
            ranking_inter_loss=grouped.ranking_inter.item(),
            contrastive_loss=loss_contrast.item(),
            margin_loss=loss_margin.item(),
            teacher_alignment_loss=loss_alignment.item(),
            image_gain_loss=loss_image_gain.item(),
            hard_negative_loss=loss_hard_negative.item(),
            modality_gate_ordinal_loss=loss_gate_ordinal.item(),
            modality_gate_accuracy=(
                grouped.modality_gate_correct
                / max(grouped.modality_gate_pairs, 1)
            ),
            num_modality_gate_pairs=grouped.modality_gate_pairs,
            ranking_accuracy=grouped.ranking_accuracy,
            num_ranking_pairs=grouped.intra_pairs + grouped.inter_pairs,
            num_intra_pairs=grouped.intra_pairs,
            num_inter_pairs=grouped.inter_pairs,
            num_intra_correct=grouped.intra_correct,
            num_inter_correct=grouped.inter_correct,
            num_intra_e_id_pairs=grouped.intra_e_id_pairs,
            num_intra_e_d_pairs=grouped.intra_e_d_pairs,
            num_inter_e_id_pairs=grouped.inter_e_id_pairs,
            num_inter_e_d_pairs=grouped.inter_e_d_pairs,
            num_hard_negative_rank_pairs=grouped.hard_negative_pairs,
            num_hard_negative_rank_correct=grouped.hard_negative_correct,
            num_thn_rank_pairs=grouped.thn_pairs,
            num_thn_rank_correct=grouped.thn_correct,
            num_vhn_rank_pairs=grouped.vhn_pairs,
            num_vhn_rank_correct=grouped.vhn_correct,
        )
        metrics_tracker.update(step_metrics)

        # Logging
        global_step += 1
        if global_step % cfg.logging.log_interval == 0:
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"Epoch {epoch} | Step {global_step} | "
                f"Loss: {loss.item():.4f} | "
                f"Rank: {loss_rank.item():.4f} (intra: {grouped.ranking_intra.item():.4f}, inter: {grouped.ranking_inter.item():.4f}) | "
                f"Contrast: {loss_contrast.item():.4f} | "
                f"Margin: {loss_margin.item():.4f} | "
                f"Align: {loss_alignment.item():.4f} | "
                f"ImageGain: {loss_image_gain.item():.4f} | "
                f"HN: {loss_hard_negative.item():.4f} | "
                f"GateOrd: {loss_gate_ordinal.item():.4f} "
                f"({grouped.modality_gate_correct}/{grouped.modality_gate_pairs}) | "
                f"Acc: {grouped.ranking_accuracy:.4f} | "
                f"IntraAcc: {grouped.intra_correct / max(grouped.intra_pairs, 1):.4f} | "
                f"InterAcc: {grouped.inter_correct / max(grouped.inter_pairs, 1):.4f} | "
                f"Groups: {grouped.num_groups} | "
                f"PhysicalB: {len(family_ids)} | "
                f"Pairs: intra={grouped.intra_pairs}, inter={grouped.inter_pairs} | "
                f"Aug: {augmented_count}/{len(batch['augmentation_styles'])} | "
                f"Style: {style_rewrite_count}/{int(regular_mask.sum())} | "
                f"HNMembers: {int(is_hard_negative.sum())} | "
                f"HNRank: {grouped.hard_negative_correct}/{grouped.hard_negative_pairs} "
                f"(THN {grouped.thn_correct}/{grouped.thn_pairs}, "
                f"VHN {grouped.vhn_correct}/{grouped.vhn_pairs}) | "
                f"LR: {lr:.2e}"
            )

            if writer is not None:
                writer.add_scalar("train/total_loss", loss.item(), global_step)
                writer.add_scalar("train/ranking_loss", loss_rank.item(), global_step)
                writer.add_scalar("train/ranking_intra_loss", grouped.ranking_intra.item(), global_step)
                writer.add_scalar("train/ranking_inter_loss", grouped.ranking_inter.item(), global_step)
                writer.add_scalar("train/contrastive_loss", loss_contrast.item(), global_step)
                writer.add_scalar("train/margin_loss", loss_margin.item(), global_step)
                writer.add_scalar("train/teacher_alignment_loss", loss_alignment.item(), global_step)
                writer.add_scalar("train/image_gain_loss", loss_image_gain.item(), global_step)
                writer.add_scalar("train/hard_negative_loss", loss_hard_negative.item(), global_step)
                writer.add_scalar("train/modality_gate_ordinal_loss", loss_gate_ordinal.item(), global_step)
                writer.add_scalar(
                    "train/modality_gate_accuracy",
                    grouped.modality_gate_correct / max(grouped.modality_gate_pairs, 1),
                    global_step,
                )
                writer.add_scalar("train/ranking_accuracy", grouped.ranking_accuracy, global_step)
                writer.add_scalar("train/intra_pairs", grouped.intra_pairs, global_step)
                writer.add_scalar("train/inter_pairs", grouped.inter_pairs, global_step)
                writer.add_scalar("train/loss_groups_per_step", grouped.num_groups, global_step)
                writer.add_scalar("train/physical_batch_size", len(family_ids), global_step)
                writer.add_scalar(
                    "train/text_augmentation_rate",
                    augmented_count / max(int(regular_mask.sum()), 1),
                    global_step,
                )
                writer.add_scalar(
                    "train/style_rewrite_rate",
                    style_rewrite_count / max(int(regular_mask.sum()), 1),
                    global_step,
                )
                writer.add_scalar(
                    "train/hard_negative_members",
                    int(is_hard_negative.sum()),
                    global_step,
                )
                writer.add_scalar(
                    "train/hard_negative_ranking_accuracy",
                    grouped.hard_negative_correct / max(grouped.hard_negative_pairs, 1),
                    global_step,
                )
                writer.add_scalar(
                    "train/thn_ranking_accuracy",
                    grouped.thn_correct / max(grouped.thn_pairs, 1),
                    global_step,
                )
                writer.add_scalar(
                    "train/vhn_ranking_accuracy",
                    grouped.vhn_correct / max(grouped.vhn_pairs, 1),
                    global_step,
                )
                writer.add_scalar("train/lr", lr, global_step)

    epoch_metrics = reduce_epoch_metrics(
        metrics_tracker.compute(), device, local_steps=len(dataloader)
    )
    return epoch_metrics, global_step


@torch.inference_mode()
def validate(
    model: ImplicitnessScoreModel,
    dataloader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
) -> dict[str, float]:
    """Validate the model.

    Returns:
        metrics_dict: validation metrics
    """
    model.eval()
    metrics_tracker = TrainingMetrics()

    for batch in dataloader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        qformer_input_ids = batch["qformer_input_ids"].to(device, non_blocking=True)
        qformer_attention_mask = batch["qformer_attention_mask"].to(
            device, non_blocking=True
        )
        family_ids = batch["family_ids"].to(device, non_blocking=True)
        implicit_labels = batch["implicit_labels"].to(device, non_blocking=True)
        sample_types = batch["sample_types"].to(device, non_blocking=True)
        negative_mask = batch["negative_mask"].to(device, non_blocking=True)
        is_hard_negative = batch.get(
            "is_hard_negative", torch.zeros(len(family_ids), dtype=torch.bool)
        ).to(device, non_blocking=True)
        regular_mask = ~is_hard_negative

        output = model(
            pixel_values=pixel_values,
            qformer_input_ids=qformer_input_ids,
            qformer_attention_mask=qformer_attention_mask,
            **_optional_vlm_inputs(batch, device),
        )

        grouped = compute_grouped_objective(
            model=model,
            output=output,
            batch=batch,
            family_ids=family_ids,
            implicit_labels=implicit_labels,
            sample_types=sample_types,
            negative_mask=negative_mask,
            hard_negative_indices=None,
            cfg=cfg,
            device=device,
        )
        loss = grouped.total

        step_metrics = compute_step_metrics(
            s_imp=output.s_imp[regular_mask],
            s_cos=output.s_cos[regular_mask],
            z_p=output.z_p[regular_mask],
            family_ids=family_ids[regular_mask],
            implicit_labels=implicit_labels[regular_mask],
            total_loss=loss.item(),
            ranking_loss=grouped.ranking.item(),
            ranking_intra_loss=grouped.ranking_intra.item(),
            ranking_inter_loss=grouped.ranking_inter.item(),
            contrastive_loss=grouped.contrastive.item(),
            margin_loss=grouped.margin.item(),
            teacher_alignment_loss=grouped.teacher_alignment.item(),
            image_gain_loss=grouped.image_gain.item(),
            hard_negative_loss=grouped.hard_negative.item(),
            modality_gate_ordinal_loss=grouped.modality_gate_ordinal.item(),
            modality_gate_accuracy=(
                grouped.modality_gate_correct
                / max(grouped.modality_gate_pairs, 1)
            ),
            num_modality_gate_pairs=grouped.modality_gate_pairs,
            ranking_accuracy=grouped.ranking_accuracy,
            num_ranking_pairs=grouped.intra_pairs + grouped.inter_pairs,
            num_intra_pairs=grouped.intra_pairs,
            num_inter_pairs=grouped.inter_pairs,
            num_intra_correct=grouped.intra_correct,
            num_inter_correct=grouped.inter_correct,
            num_intra_e_id_pairs=grouped.intra_e_id_pairs,
            num_intra_e_d_pairs=grouped.intra_e_d_pairs,
            num_inter_e_id_pairs=grouped.inter_e_id_pairs,
            num_inter_e_d_pairs=grouped.inter_e_d_pairs,
            num_hard_negative_rank_pairs=grouped.hard_negative_pairs,
            num_hard_negative_rank_correct=grouped.hard_negative_correct,
            num_thn_rank_pairs=grouped.thn_pairs,
            num_thn_rank_correct=grouped.thn_correct,
            num_vhn_rank_pairs=grouped.vhn_pairs,
            num_vhn_rank_correct=grouped.vhn_correct,
        )
        metrics_tracker.update(step_metrics)

    return reduce_epoch_metrics(
        metrics_tracker.compute(), device, local_steps=len(dataloader)
    )


def save_checkpoint(
    model: ImplicitnessScoreModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    val_loss: float,
    path: Path,
    best_val_loss: float | None = None,
    val_epoch: int | None = None,
):
    """Atomically save optimizer state and only trainable model parameters."""
    checkpoint = {
        "format_version": 2,
        "epoch": epoch,
        "global_step": global_step,
        "trainable_state_dict": trainable_state_dict(model),
        "backbone_model_name": model.backbone.model_name,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_loss": val_loss,
        "best_val_loss": val_loss if best_val_loss is None else best_val_loss,
        "val_epoch": epoch if val_epoch is None else val_epoch,
        "distributed_world_size": distributed_world_size(),
    }
    atomic_torch_save(checkpoint, path)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: Path,
    model: ImplicitnessScoreModel,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> tuple[int, int, float]:
    """Load training checkpoint.

    Returns:
        epoch, global_step, best validation loss
    """
    checkpoint = torch.load(path, map_location="cpu")
    saved_world_size = int(checkpoint.get("distributed_world_size", 1))
    current_world_size = distributed_world_size()
    if ((optimizer is not None or scheduler is not None)
            and saved_world_size != current_world_size):
        raise ValueError(
            "Cannot resume optimizer/scheduler with a different distributed "
            f"world size (checkpoint={saved_world_size}, current={current_world_size}). "
            "Use the checkpoint as model initialization instead of resume."
        )
    load_trainable_state_dict(model, checkpoint_model_state(checkpoint))

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    global_step = checkpoint.get("global_step", 0)
    best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))

    logger.info(f"Loaded checkpoint from {path} (epoch {epoch}, step {global_step})")
    return epoch, global_step, best_val_loss


def _is_torchrun_multigpu() -> bool:
    """Return True when launched via torchrun with at least two processes."""
    return (
        int(os.environ.get("WORLD_SIZE", "1")) >= 2
        and "RANK" in os.environ
        and "LOCAL_RANK" in os.environ
    )


@hydra.main(version_base=None, config_path="configs", config_name="blip2")
def main(cfg: DictConfig):
    """Main training entry point with automatic torchrun multi-GPU support."""
    backbone_kind = str(cfg.backbone.get("kind", "blip2_retrieval"))
    if backbone_kind in {"qwen3_vl", "qwen3_vl_embedding"} and not bool(cfg.backbone.freeze):
        raise ValueError(
            "Qwen3-VL backbones must remain frozen (backbone.freeze=true)."
        )

    launched_distributed = _is_torchrun_multigpu()
    if launched_distributed:
        rank, world_size, dist_device = initialize_distributed_from_torchrun()
        if rank != 0:
            logging.getLogger().setLevel(logging.ERROR)
        logger.info(
            "Initialized family-aware data parallelism: rank=%d/%d device=%s",
            rank,
            world_size,
            dist_device,
        )

    try:
        _run_training(cfg)
    finally:
        if launched_distributed:
            destroy_distributed()


def _run_training(cfg: DictConfig):
    """Execute the family-based training and validation loop."""
    # Resume must restore the architecture/configuration before constructing
    # the processor, model, optimizer, or datasets.
    resume_path = None
    if cfg.checkpoint.resume:
        resume_path = Path(cfg.checkpoint.resume).expanduser().resolve()
        saved_cfg = load_checkpoint_config(resume_path)
        # Preserve command-line overrides (e.g., training.epochs=50)
        # by merging saved config as base, then applying current overrides
        cfg = OmegaConf.merge(saved_cfg, cfg)

    # Get config name from Hydra runtime
    config_name = resume_path.parent.name if resume_path else "blip2"
    if resume_path is None:
        try:
            from hydra.core.hydra_config import HydraConfig
            hc_name = HydraConfig.get().job.config_name
            if hc_name:
                config_name = hc_name
        except Exception:
            try:
                from hydra.core.global_hydra import GlobalHydra
                gh = GlobalHydra.instance()
                if gh.is_initialized() and gh.config_name:
                    config_name = gh.config_name
            except Exception:
                pass

    # Print config
    logger.info(f"Config: {config_name}")
    logger.info(OmegaConf.to_yaml(cfg))

    # Setup
    set_seed(cfg.training.seed)
    validation_interval = int(cfg.training.get("validation_interval", 1))
    if validation_interval < 1:
        raise ValueError("training.validation_interval must be at least 1")
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    logger.info(
        "Using device: %s | distributed=%s rank=%d/%d",
        device,
        distributed_is_active(),
        distributed_rank(),
        distributed_world_size(),
    )
    logger.info(
        "Validation schedule: every %d epoch(s), plus the final epoch",
        validation_interval,
    )

    # Build once and reuse the processor already owned by the backbone.
    model = build_model(cfg).to(device)
    synchronize_trainable_parameters(model)
    processor = model.backbone.processor
    qformer_tokenizer = model.backbone.qformer_tokenizer
    modality_gate_cfg = cfg.model.compositional.get("modality_gate", {}) or {}
    gate_loss_cfg = cfg.loss.get("modality_gate", {}) or {}
    modality_gate_enabled = bool(modality_gate_cfg.get("enabled", False))
    gate_ordinal_enabled = bool(gate_loss_cfg.get("ordinal_enabled", False))
    if gate_ordinal_enabled and not modality_gate_enabled:
        raise ValueError(
            "loss.modality_gate.ordinal_enabled=true requires "
            "model.compositional.modality_gate.enabled=true"
        )
    logger.info(
        "ITC modality gate: enabled=%s, mode=%s, input_source=%s, hidden_dim=%s, "
        "temperature=%.3f, min_weight=%.3f, residual_scale=%.3f | ordinal: "
        "enabled=%s, scope=batch, margin=%.3f, lambda=%.3f",
        modality_gate_enabled,
        modality_gate_cfg.get("mode", "softmax"),
        modality_gate_cfg.get("input_source", "projected"),
        modality_gate_cfg.get("hidden_dim", 256),
        float(modality_gate_cfg.get("temperature", 1.0)),
        float(modality_gate_cfg.get("min_weight", 0.1)),
        float(modality_gate_cfg.get("residual_scale", 0.1)),
        gate_ordinal_enabled,
        float(gate_loss_cfg.get("ordinal_margin", 0.1)),
        float(gate_loss_cfg.get("lambda_ordinal", 0.1)),
    )

    # Build datasets. Text augmentation is deliberately injected only into the
    # training split; validation and teacher targets remain clean.
    text_augmenter = TextAugmenter.from_config(
        cfg.data.get("text_augmentation", {})
    )
    if text_augmenter.enabled:
        logger.info(
            "Training text augmentation enabled: p=%.3f, transforms=%d..%d, styles=%s",
            text_augmenter.apply_probability,
            text_augmenter.min_transforms,
            text_augmenter.max_transforms,
            list(text_augmenter.styles),
        )
    style_cfg = cfg.data.get("style_rewrites", {})
    style_rewrite_probability = (
        float(style_cfg.get("replacement_probability", 0.5))
        if style_cfg.get("enabled", False)
        else 0.0
    )
    hard_negative_data_cfg = cfg.data.get("hard_negatives", {})
    rank_hard_negative_kinds = enabled_hard_negative_rank_kinds(cfg.loss.ranking)
    local_hard_negatives_enabled = bool(
        hard_negative_data_cfg.get("enabled", False)
    )
    include_train_hard_negatives = (
        local_hard_negatives_enabled or bool(rank_hard_negative_kinds)
    )
    include_val_hard_negatives = bool(rank_hard_negative_kinds)
    train_hard_negative_kinds = (
        ("THN", "VHN")
        if local_hard_negatives_enabled
        else tuple(sorted(rank_hard_negative_kinds))
    )
    hard_negative_statuses = hard_negative_data_cfg.get(
        "statuses", ["accepted"]
    )
    logger.info(
        "Style rewrites: enabled=%s, replacement_probability=%.3f",
        bool(style_cfg.get("enabled", False)),
        style_rewrite_probability,
    )
    logger.info(
        "Hard negatives: local_data_enabled=%s, train=%s, val=%s, "
        "rank_kinds=%s, statuses=%s",
        local_hard_negatives_enabled,
        include_train_hard_negatives,
        include_val_hard_negatives,
        sorted(rank_hard_negative_kinds),
        list(hard_negative_statuses),
    )

    image_root = cfg.data.get("image_root", None)
    train_dataset = SemanticFamilyDataset(
        json_path=cfg.data.train_json,
        processor=processor,
        max_text_length=cfg.data.max_text_length,
        qformer_tokenizer=qformer_tokenizer,
        include_teacher=model.requires_teacher,
        require_e_id=bool(cfg.data.get("require_e_id", False)),
        text_augmenter=text_augmenter if text_augmenter.enabled else None,
        style_rewrite_probability=style_rewrite_probability,
        include_hard_negatives=include_train_hard_negatives,
        hard_negative_statuses=hard_negative_statuses,
        hard_negative_kinds=train_hard_negative_kinds,
        require_hard_negative_implicit_label=not local_hard_negatives_enabled,
        image_root=image_root,
    )
    val_dataset = SemanticFamilyDataset(
        json_path=cfg.data.val_json,
        processor=processor,
        max_text_length=cfg.data.max_text_length,
        qformer_tokenizer=qformer_tokenizer,
        include_teacher=model.requires_teacher,
        require_e_id=bool(cfg.data.get("require_e_id", False)),
        # Curated style sampling remains training-only. Labelled HNs are loaded
        # only when their kind is explicitly enabled for rank supervision.
        style_rewrite_probability=0.0,
        include_hard_negatives=include_val_hard_negatives,
        hard_negative_statuses=hard_negative_statuses,
        hard_negative_kinds=tuple(sorted(rank_hard_negative_kinds)),
        require_hard_negative_implicit_label=True,
        image_root=image_root,
    )

    logger.info(f"Train: {len(train_dataset)} samples, {len(train_dataset.family_to_id)} families")
    logger.info(f"Val: {len(val_dataset)} samples, {len(val_dataset.family_to_id)} families")

    # Build samplers
    train_family_ids = [sample["family_id"] for sample in train_dataset.samples]
    val_family_ids = [sample["family_id"] for sample in val_dataset.samples]
    batch_layout = resolve_family_batch_layout(cfg.training)
    logger.info(
        "Family batch layout: families_per_loss_group=%d, "
        "loss_groups_per_step=%d, members_per_family=%s, "
        "families_per_physical_batch=%d%s",
        batch_layout.families_per_loss_group,
        batch_layout.loss_groups_per_step,
        batch_layout.members_per_family or "all",
        batch_layout.families_per_physical_batch,
        " (legacy config)" if batch_layout.legacy else "",
    )

    # Get shuffle config
    shuffle = cfg.data.get("shuffle", True)

    source_balance_cfg = cfg.training.get("source_balanced_sampling", {})
    if source_balance_cfg.get("enabled", False):
        train_sampler = SourceBalancedFamilyBatchSampler(
            family_ids=train_family_ids,
            source_datasets=[
                sample["source_dataset"] for sample in train_dataset.samples
            ],
            layout=batch_layout,
            balance_strength=float(source_balance_cfg.get("strength", 1.0)),
            epoch_families=source_balance_cfg.get("epoch_families"),
            shuffle=shuffle,
        )
        logger.info(
            "Source-balanced family sampling: strength=%.3f, "
            "epoch_families=%d, source_counts=%s, source_probabilities=%s, "
            "expected_per-family_exposure=%s",
            train_sampler.balance_strength,
            train_sampler.epoch_families,
            train_sampler.source_family_counts,
            {
                source: round(probability, 4)
                for source, probability in train_sampler.source_probabilities.items()
            },
            {
                source: round(exposure, 3)
                for source, exposure in train_sampler.expected_family_exposure.items()
            },
        )
    else:
        train_sampler = FamilyAwareBatchSampler(
            family_ids=train_family_ids,
            layout=batch_layout,
            shuffle=shuffle,
        )
    val_sampler = FamilyAwareBatchSampler(
        family_ids=val_family_ids,
        layout=batch_layout,
        shuffle=False,  # Never shuffle validation
    )
    if distributed_is_active():
        global_train_batches = len(train_sampler)
        train_sampler = DistributedFamilyBatchSampler(
            batch_sampler=train_sampler,
            num_replicas=distributed_world_size(),
            rank=distributed_rank(),
            seed=int(cfg.training.seed),
            drop_incomplete=True,
        )
        dropped_batches = global_train_batches % distributed_world_size()
        logger.info(
            "Distributed family batching: global_physical_batches=%d, "
            "local_steps=%d, world_size=%d, dropped_global_batches=%d",
            global_train_batches,
            len(train_sampler),
            distributed_world_size(),
            dropped_batches,
        )
        val_sampler = DistributedFamilyBatchSampler(
            batch_sampler=val_sampler,
            num_replicas=distributed_world_size(),
            rank=distributed_rank(),
            seed=int(cfg.training.seed),
            drop_incomplete=False,
        )
        logger.info(
            "Distributed validation batching: global_physical_batches=%d, "
            "local_batches=%d, world_size=%d, dropped_global_batches=0",
            len(val_sampler.batch_sampler),
            len(val_sampler),
            distributed_world_size(),
        )

    # Build negative mask builder
    mask_cfg = cfg.data.get("negative_mask", {})
    mask_mode = mask_cfg.get("mode", "family")

    if mask_mode == "bert":
        def build_bert_mask_builder(dataset, family_ids, split_name):
            cache_dir = mask_cfg.get("cache_dir")
            split_cache_dir = str(Path(cache_dir) / split_name) if cache_dir else None
            builder = NegativeMaskBuilder(
                mode="bert",
                bert_model=mask_cfg.get("bert_model", "bert-base-uncased"),
                similarity_threshold=mask_cfg.get("similarity_threshold", 0.8),
                use_e_id_only=mask_cfg.get("use_e_id_only", True),
                cache_dir=split_cache_dir,
                device=str(device),
            )
            logger.info("Pre-computing BERT-based family similarity for %s...", split_name)
            builder.compute_similarity(
                texts=[sample["text"] for sample in dataset.samples],
                family_ids=family_ids,
                sample_types=[sample["sample_type"] for sample in dataset.samples],
            )
            return builder

        train_mask_builder = build_bert_mask_builder(train_dataset, train_family_ids, "train")
        val_mask_builder = build_bert_mask_builder(val_dataset, val_family_ids, "val")
    else:
        train_mask_builder = NegativeMaskBuilder(mode="family")
        val_mask_builder = NegativeMaskBuilder(mode="family")

    # Build collator
    train_collator = FamilyAwareCollator(
        pad_token_id=processor.tokenizer.pad_token_id or 0,
        mask_builder=train_mask_builder,
        families_per_loss_group=batch_layout.families_per_loss_group,
    )
    val_collator = FamilyAwareCollator(
        pad_token_id=processor.tokenizer.pad_token_id or 0,
        mask_builder=val_mask_builder,
        families_per_loss_group=batch_layout.families_per_loss_group,
    )

    # Build dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=train_collator,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=val_collator,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data.num_workers > 0,
    )

    # Log model parameters
    from utils.factory import count_parameters
    param_counts = count_parameters(model)
    logger.info(
        f"Model parameters: {param_counts['total']:,} total, "
        f"{param_counts['trainable']:,} trainable, "
        f"{param_counts['frozen']:,} frozen"
    )

    # Build optimizer and scheduler
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = len(train_loader)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)

    # Resume from checkpoint if specified
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    val_metrics = None
    last_val_epoch = None
    if resume_path is not None:
        start_epoch, global_step, best_val_loss = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
        )
        start_epoch += 1  # Start from next epoch

    # Setup logging
    writer = None
    if cfg.logging.use_tensorboard and is_main_process():
        if SummaryWriter is None:
            raise ImportError(
                "logging.use_tensorboard=true but tensorboard is not installed; "
                "install requirements.txt or set logging.use_tensorboard=false"
            )
        log_dir = Path("runs") / cfg.logging.get("wandb_run_name", "experiment")
        writer = SummaryWriter(log_dir)
        logger.info(f"TensorBoard logs: {log_dir}")

    if cfg.logging.use_wandb and is_main_process():
        import wandb
        wandb.init(
            project=cfg.logging.wandb_project,
            name=cfg.logging.wandb_run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Use config_name for checkpoint directory
    base_checkpoint_dir = Path(cfg.checkpoint.dir)
    checkpoint_dir = resume_path.parent if resume_path else base_checkpoint_dir / config_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if resume_path is None and is_main_process():
        config_path = save_checkpoint_config(cfg, checkpoint_dir)
        logger.info(f"Saved resolved config to {config_path}")
    distributed_barrier()
    logger.info(f"Checkpoint directory: {checkpoint_dir}")

    for epoch in range(start_epoch, cfg.training.epochs):
        if isinstance(train_sampler, DistributedFamilyBatchSampler):
            train_sampler.set_epoch(epoch)
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch}/{cfg.training.epochs - 1}")
        logger.info(f"{'='*60}")

        # Train
        train_metrics, global_step = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            device=device,
            epoch=epoch,
            writer=writer,
            global_step=global_step,
        )

        realized_sampler = (
            train_sampler.batch_sampler
            if isinstance(train_sampler, DistributedFamilyBatchSampler)
            else train_sampler
        )
        if isinstance(realized_sampler, SourceBalancedFamilyBatchSampler):
            logger.info(
                "Epoch %d realized source family draws: %s",
                epoch,
                realized_sampler.last_epoch_source_draws,
            )

        logger.info(
            f"Train | Loss: {train_metrics['total_loss']:.4f} | "
            f"Rank: {train_metrics['ranking_loss']:.4f} "
            f"(intra: {train_metrics['ranking_intra_loss']:.4f}, inter: {train_metrics['ranking_inter_loss']:.4f}) | "
            f"Contrast: {train_metrics['contrastive_loss']:.4f} | "
            f"Margin: {train_metrics['margin_loss']:.4f} | "
            f"Align: {train_metrics['teacher_alignment_loss']:.4f} | "
            f"ImageGain: {train_metrics['image_gain_loss']:.4f} | "
            f"HN: {train_metrics['hard_negative_loss']:.4f} | "
            f"GateOrd: {train_metrics['modality_gate_ordinal_loss']:.4f} "
            f"(acc: {train_metrics['modality_gate_accuracy']:.4f}, "
            f"pairs: {train_metrics['num_modality_gate_pairs']:.0f}) | "
            f"Acc: {train_metrics['ranking_accuracy']:.4f} | "
            f"IntraAcc: {train_metrics['intra_accuracy']:.4f} | "
            f"InterAcc: {train_metrics['inter_accuracy']:.4f} | "
            f"BalAcc: {train_metrics['balanced_accuracy']:.4f} | "
            f"HNRank: {train_metrics['hard_negative_ranking_accuracy']:.4f} "
            f"(THN: {train_metrics['thn_ranking_accuracy']:.4f}, "
            f"VHN: {train_metrics['vhn_ranking_accuracy']:.4f}, "
            f"pairs: {train_metrics['num_hard_negative_rank_pairs']:.0f}) | "
            f"S_imp(E): {train_metrics['mean_s_imp_explicit']:.4f} | "
            f"S_imp(I): {train_metrics['mean_s_imp_implicit']:.4f} | "
            f"Pairs: intra={train_metrics['num_intra_pairs']:.0f}, inter={train_metrics['num_inter_pairs']:.0f}"
        )

        should_validate = (
            (epoch + 1) % validation_interval == 0
            or epoch == cfg.training.epochs - 1
        )
        if should_validate:
            # Validation is sharded by complete physical family batches. Ranks
            # may process one different number of batches because validation
            # has no per-step collectives; raw sums/counts reduce at the end.
            val_metrics = validate(model, val_loader, cfg, device)
            last_val_epoch = epoch

            logger.info(
                f"Val   | Loss: {val_metrics['total_loss']:.4f} | "
                f"Rank: {val_metrics['ranking_loss']:.4f} "
                f"(intra: {val_metrics['ranking_intra_loss']:.4f}, inter: {val_metrics['ranking_inter_loss']:.4f}) | "
                f"Contrast: {val_metrics['contrastive_loss']:.4f} | "
                f"Margin: {val_metrics['margin_loss']:.4f} | "
                f"Align: {val_metrics['teacher_alignment_loss']:.4f} | "
                f"ImageGain: {val_metrics['image_gain_loss']:.4f} | "
                f"HN: {val_metrics['hard_negative_loss']:.4f} | "
                f"GateOrd: {val_metrics['modality_gate_ordinal_loss']:.4f} "
                f"(acc: {val_metrics['modality_gate_accuracy']:.4f}, "
                f"pairs: {val_metrics['num_modality_gate_pairs']:.0f}) | "
                f"Acc: {val_metrics['ranking_accuracy']:.4f} | "
                f"IntraAcc: {val_metrics['intra_accuracy']:.4f} | "
                f"InterAcc: {val_metrics['inter_accuracy']:.4f} | "
                f"BalAcc: {val_metrics['balanced_accuracy']:.4f} | "
                f"HNRank: {val_metrics['hard_negative_ranking_accuracy']:.4f} "
                f"(THN: {val_metrics['thn_ranking_accuracy']:.4f}, "
                f"VHN: {val_metrics['vhn_ranking_accuracy']:.4f}, "
                f"pairs: {val_metrics['num_hard_negative_rank_pairs']:.0f}) | "
                f"S_imp(E): {val_metrics['mean_s_imp_explicit']:.4f} | "
                f"S_imp(I): {val_metrics['mean_s_imp_implicit']:.4f} | "
                f"Pairs: intra={val_metrics['num_intra_pairs']:.0f}, inter={val_metrics['num_inter_pairs']:.0f}"
            )
        else:
            logger.info(
                "Val   | skipped at epoch %d (interval=%d; final epoch always validates)",
                epoch + 1,
                validation_interval,
            )

        # Log to tensorboard
        if writer is not None:
            for key, value in train_metrics.items():
                writer.add_scalar(f"train_epoch/{key}", value, epoch)
            if should_validate:
                for key, value in val_metrics.items():
                    writer.add_scalar(f"val/{key}", value, epoch)

        # Log to wandb
        if cfg.logging.use_wandb and is_main_process():
            import wandb
            wandb_payload = {
                f"train_epoch/{k}": v for k, v in train_metrics.items()
            }
            if should_validate:
                wandb_payload.update({f"val/{k}": v for k, v in val_metrics.items()})
            wandb.log(wandb_payload, step=epoch)

        # Save checkpoint
        if (is_main_process() and should_validate and cfg.checkpoint.save_best
                and val_metrics["total_loss"] < best_val_loss):
            best_val_loss = val_metrics["total_loss"]
            save_checkpoint(
                model, optimizer, scheduler, epoch, global_step,
                best_val_loss, checkpoint_dir / "best.pt",
                best_val_loss=best_val_loss,
                val_epoch=epoch,
            )

        if (is_main_process()
                and (epoch + 1) % cfg.checkpoint.save_interval == 0):
            save_checkpoint(
                model, optimizer, scheduler, epoch, global_step,
                (
                    val_metrics["total_loss"]
                    if val_metrics is not None
                    else float("nan")
                ),
                checkpoint_dir / f"epoch_{epoch}.pt",
                best_val_loss=best_val_loss,
                val_epoch=(-1 if last_val_epoch is None else last_val_epoch),
            )

    # Save final checkpoint
    if is_main_process() and val_metrics is not None:
        save_checkpoint(
            model, optimizer, scheduler, cfg.training.epochs - 1, global_step,
            val_metrics["total_loss"], checkpoint_dir / "final.pt",
            best_val_loss=best_val_loss,
            val_epoch=last_val_epoch,
        )
    else:
        logger.warning("No validation metrics available; skipping final checkpoint save")

    if writer is not None:
        writer.close()

    if cfg.logging.use_wandb and is_main_process():
        import wandb
        wandb.finish()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
