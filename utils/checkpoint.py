"""Checkpoint helpers that keep frozen pretrained parameters out of artifacts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only parameters that are currently marked trainable."""
    state = model.state_dict()
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    return {name: state[name] for name in sorted(trainable_names)}


def load_trainable_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> None:
    """Load exactly the model's trainable parameters.

    Legacy full-model checkpoints are accepted, but their frozen backbone
    entries are deliberately ignored. Missing trainable entries are fatal so
    evaluation cannot silently use randomly initialized heads.
    """
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    available_names = trainable_names.intersection(state_dict)
    missing = sorted(trainable_names - available_names)
    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise RuntimeError(
            f"Checkpoint is missing {len(missing)} trainable parameter(s): {preview}{suffix}"
        )

    filtered = {name: state_dict[name] for name in sorted(available_names)}
    model.load_state_dict(filtered, strict=False)

    ignored = len(state_dict) - len(filtered)
    if ignored:
        logger.info("Ignored %d frozen or obsolete checkpoint entries", ignored)


def checkpoint_model_state(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Read the compact state key, with compatibility for legacy checkpoints."""
    if "trainable_state_dict" in checkpoint:
        return checkpoint["trainable_state_dict"]
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    raise KeyError("Checkpoint contains neither trainable_state_dict nor model_state_dict")


def atomic_torch_save(payload: Any, path: Path) -> None:
    """Write a torch artifact atomically in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
