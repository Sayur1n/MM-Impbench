"""Persist and restore the resolved configuration associated with checkpoints."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

CHECKPOINT_CONFIG_NAME = "config.yaml"


def _portable_snapshot(cfg: DictConfig) -> DictConfig:
    """Copy a resolved config without embedding a machine-specific resume path."""
    snapshot = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if "checkpoint" in snapshot:
        snapshot.checkpoint.resume = None
    return snapshot


def save_checkpoint_config(cfg: DictConfig, checkpoint_dir: Path) -> Path:
    """Atomically save the fully resolved config used to build the model."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    destination = checkpoint_dir / CHECKPOINT_CONFIG_NAME
    snapshot = _portable_snapshot(cfg)
    if destination.is_file():
        existing = OmegaConf.load(destination)
        if OmegaConf.to_container(existing, resolve=True) != OmegaConf.to_container(snapshot, resolve=True):
            raise FileExistsError(
                f"Refusing to mix incompatible runs in {checkpoint_dir}: "
                f"the existing {CHECKPOINT_CONFIG_NAME} differs from the active config."
            )
        return destination

    temporary = checkpoint_dir / f".{CHECKPOINT_CONFIG_NAME}.{uuid4().hex}.tmp"
    try:
        temporary.write_text(
            OmegaConf.to_yaml(snapshot, resolve=True),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint_config(checkpoint_path: str | Path) -> DictConfig:
    """Load the config beside a checkpoint and attach its runtime resume path."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    config_path = checkpoint_path.parent / CHECKPOINT_CONFIG_NAME
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint config not found: {config_path}. "
            "New checkpoints must be accompanied by config.yaml."
        )
    cfg = OmegaConf.load(config_path)
    if "checkpoint" not in cfg:
        raise KeyError(f"Saved config has no checkpoint section: {config_path}")
    cfg.checkpoint.resume = str(checkpoint_path)
    return cfg
