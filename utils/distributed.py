"""Small distributed helpers for family-aware VLM data parallelism."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist


def distributed_is_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def distributed_rank() -> int:
    return dist.get_rank() if distributed_is_active() else 0


def distributed_world_size() -> int:
    return dist.get_world_size() if distributed_is_active() else 1


def is_main_process() -> bool:
    return distributed_rank() == 0


def initialize_distributed_from_torchrun() -> tuple[int, int, torch.device]:
    """Initialize NCCL using the environment populated by ``torchrun``."""
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            "The multi-GPU entry point must be launched with torchrun; "
            f"missing environment variables: {', '.join(missing)}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("VLM multi-GPU training requires CUDA/NCCL")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank)


def synchronize_trainable_gradients(model: torch.nn.Module) -> None:
    """Average only trainable gradients across ranks.

    Qwen is frozen, so synchronizing the small downstream heads explicitly is
    cheaper and less fragile than wrapping the full 8B module in DDP.  This
    also supports trainable projections invoked outside ``model.forward``.
    """
    if not distributed_is_active():
        return
    world_size = distributed_world_size()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        # Conditional objectives (for example, a rank whose local families do
        # not contain a labelled VHN) can leave a gradient absent on one rank
        # but present on another. Every rank must still issue collectives in
        # the same order. Preserve ``grad=None`` only when no rank used it.
        locally_used = parameter.grad is not None
        used_count = torch.tensor(
            int(locally_used), dtype=torch.int32, device=parameter.device
        )
        dist.all_reduce(used_count, op=dist.ReduceOp.SUM)
        if used_count.item() == 0:
            continue
        gradient = parameter.grad if locally_used else torch.zeros_like(parameter)
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
        gradient.div_(world_size)
        if not locally_used:
            parameter.grad = gradient


def synchronize_trainable_parameters(model: torch.nn.Module, source: int = 0) -> None:
    """Broadcast trainable initialization so every rank starts identically."""
    if not distributed_is_active():
        return
    for parameter in model.parameters():
        if parameter.requires_grad:
            dist.broadcast(parameter.data, src=source)


_COUNT_KEYS = {
    "num_modality_gate_pairs",
    "num_intra_pairs",
    "num_inter_pairs",
    "num_intra_e_id_pairs",
    "num_intra_e_d_pairs",
    "num_inter_e_id_pairs",
    "num_inter_e_d_pairs",
    "num_hard_negative_rank_pairs",
    "num_thn_rank_pairs",
    "num_vhn_rank_pairs",
}


def reduce_epoch_metrics(
    metrics: dict[str, float],
    device: torch.device,
    local_steps: int,
) -> dict[str, float]:
    """Combine training or uneven validation summaries across ranks.

    Losses and score summaries in ``TrainingMetrics`` are means over local
    physical batches, so they are weighted by the number of local steps.
    Counts are summed, and accuracies are reconstructed from their exact local
    pair denominators. This also supports validation ranks that differ by one
    batch without padding or duplicating families.
    """
    if not distributed_is_active():
        return metrics

    if local_steps < 0:
        raise ValueError("local_steps must be non-negative")
    total_steps = torch.tensor(float(local_steps), dtype=torch.float64, device=device)
    dist.all_reduce(total_steps, op=dist.ReduceOp.SUM)
    step_denominator = max(total_steps.item(), 1.0)
    all_rank_keys: list[list[str]] = [[]] * distributed_world_size()
    dist.all_gather_object(all_rank_keys, list(metrics.keys()))
    ordered_keys = sorted({key for keys in all_rank_keys for key in keys})
    reduced: dict[str, float] = {}
    for key in ordered_keys:
        value = float(metrics.get(key, 0.0))
        scale = 1.0 if key in _COUNT_KEYS else float(local_steps)
        tensor = torch.tensor(
            value * scale, dtype=torch.float64, device=device
        )
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        reduced[key] = (
            tensor.item() if key in _COUNT_KEYS else tensor.item() / step_denominator
        )

    # Accuracy fields need pair-weighted reduction instead of rank averaging.
    weighted = (
        ("ranking_accuracy", "num_intra_pairs", "num_inter_pairs"),
        ("intra_accuracy", "num_intra_pairs", None),
        ("inter_accuracy", "num_inter_pairs", None),
        ("modality_gate_accuracy", "num_modality_gate_pairs", None),
        ("hard_negative_ranking_accuracy", "num_hard_negative_rank_pairs", None),
        ("thn_ranking_accuracy", "num_thn_rank_pairs", None),
        ("vhn_ranking_accuracy", "num_vhn_rank_pairs", None),
    )
    for accuracy_key, first_count_key, second_count_key in weighted:
        local_count = float(metrics.get(first_count_key, 0.0))
        if second_count_key is not None:
            local_count += float(metrics.get(second_count_key, 0.0))
        values = torch.tensor(
            [float(metrics.get(accuracy_key, 0.0)) * local_count, local_count],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        reduced[accuracy_key] = values[0].item() / max(values[1].item(), 1.0)

    # Balanced accuracy is a derived macro average, so recompute it from the
    # reduced intra/inter values instead of averaging it across ranks (shards
    # may legitimately differ by one batch).
    if "balanced_accuracy" in reduced and "intra_accuracy" in reduced:
        reduced["balanced_accuracy"] = (
            reduced["intra_accuracy"] + reduced.get("inter_accuracy", 0.0)
        ) / 2.0
    return reduced


def broadcast_object(value: Any, source: int = 0) -> Any:
    if not distributed_is_active():
        return value
    payload = [value if distributed_rank() == source else None]
    dist.broadcast_object_list(payload, src=source)
    return payload[0]


def distributed_barrier() -> None:
    if distributed_is_active():
        dist.barrier()


def destroy_distributed() -> None:
    if distributed_is_active():
        dist.destroy_process_group()
