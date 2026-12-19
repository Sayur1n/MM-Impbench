"""Factory functions for building model, optimizer, scheduler, processor."""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import Blip2Processor

from models import (
    BLIP2Backbone,
    CompositionalBranch,
    ImplicitnessScoreModel,
    ImplicitnessScorer,
    PragmaticBranch,
)


def setup_hf_mirror(cfg: Any):
    """Setup HuggingFace mirror for Chinese users."""
    if cfg.get("hf_mirror", False):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def build_processor(cfg: Any) -> Blip2Processor:
    """Build a standalone BLIP-2 processor from config.

    Internal train/evaluation entry points should reuse
    ``build_model(cfg).backbone.processor`` to avoid loading the same
    processor/tokenizer twice. This function remains for external callers that
    genuinely need a processor without constructing the model.
    """
    setup_hf_mirror(cfg)
    processor = Blip2Processor.from_pretrained(cfg.backbone.model_name)
    return configure_processor(processor, cfg)


def configure_processor(processor: Any, cfg: Any) -> Any:
    """Apply repository image preprocessing settings to a loaded processor."""
    if bool(getattr(processor, "is_qwen3_vl", False)):
        # Qwen3-VL uses native dynamic resolution and emits image_grid_thw.
        # Overwriting BLIP-style size/crop_size would invalidate that grid.
        qwen_cfg = cfg.backbone.get("qwen3_vl", {}) or {}
        min_pixels = qwen_cfg.get("min_pixels")
        max_pixels = qwen_cfg.get("max_pixels")
        if min_pixels is not None:
            processor.image_processor.min_pixels = int(min_pixels)
        if max_pixels is not None:
            processor.image_processor.max_pixels = int(max_pixels)
        return processor
    image_size = int(cfg.data.image_size)
    processor.image_processor.size = {"height": image_size, "width": image_size}
    processor.image_processor.crop_size = {"height": image_size, "width": image_size}
    return processor


def build_model(cfg: Any) -> ImplicitnessScoreModel:
    """Build ImplicitnessScoreModel from config.

    Args:
        cfg: Hydra config with backbone and model sections

    Returns:
        ImplicitnessScoreModel instance
    """
    setup_hf_mirror(cfg)
    model = ImplicitnessScoreModel.from_config(cfg)
    # BLIP2Backbone already loads the matching processor/tokenizer. Configure
    # and retain that single instance so callers do not trigger a second
    # from_pretrained() cache/network lookup.
    configure_processor(model.backbone.processor, cfg)
    return model


def build_optimizer(
    model: ImplicitnessScoreModel,
    cfg: Any,
) -> AdamW:
    """Build AdamW optimizer from config.

    Args:
        model: the model
        cfg: Hydra config with training section

    Returns:
        AdamW optimizer
    """
    # Exclude biases and normalization/other 1-D parameters from weight decay.
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    parameter_groups = [
        {"params": decay_params, "weight_decay": cfg.training.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = AdamW(
        parameter_groups,
        lr=cfg.training.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    return optimizer


def build_scheduler(
    optimizer: AdamW,
    cfg: Any,
    steps_per_epoch: int,
) -> SequentialLR:
    """Build learning rate scheduler: linear warmup + cosine decay.

    Args:
        optimizer: the optimizer
        cfg: Hydra config with training section
        steps_per_epoch: number of training steps per epoch

    Returns:
        SequentialLR scheduler
    """
    total_steps = cfg.training.epochs * steps_per_epoch
    warmup_steps = cfg.training.warmup_epochs * steps_per_epoch

    # Linear warmup
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )

    # Cosine decay
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=cfg.training.min_lr,
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    return scheduler


def count_parameters(model: ImplicitnessScoreModel) -> dict[str, int]:
    """Count model parameters.

    Returns:
        Dict with total, trainable, frozen parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }
