"""Evaluation script for trained MM-ImpScore checkpoints on semantic families.

Reports Intra-family accuracy, Counterfactual (CF / VHN) accuracy, Inter-family
accuracy, Pragmatic accuracy, and per-source diagnostics.

Usage:
    python evaluate.py checkpoint.resume=checkpoints/blip2/best.pt
    python evaluate.py checkpoint.resume=checkpoints/qwen3_vl_embedding/best.pt
    python evaluate.py checkpoint.resume=checkpoints/blip2/best.pt evaluation.force=true
    python evaluate.py checkpoint.resume=checkpoints/blip2/best.pt \\
        evaluation.test_json=data/training_families/val.jsonl \\
        evaluation.output_dir=results/blip2_val
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from data import (
    FamilyAwareCollator,
    SemanticFamilyDataset,
)
from data.dataset import (
    _accepted_hard_negatives,
    _hard_negative_implicit_label,
    accepted_e_id_text,
    load_normalized_family_records,
)
from losses import (
    enabled_hard_negative_rank_kinds,
    modality_gate_ordinal_loss,
    ranking_eligible_mask,
)
from models import ImplicitnessScoreModel
from utils import (
    build_model,
    checkpoint_model_state,
    load_checkpoint_config,
    load_trainable_state_dict,
)
from utils.experiment_registry import update_experiment_registry
from utils.factory import setup_hf_mirror
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _optional_vlm_inputs(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Move unified-VLM fields while leaving legacy BLIP checkpoints unchanged."""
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


TYPE_NAMES = ["E-ID", "E-D", "I-ID", "I-D", "THN", "VHN"]


def _inference_autocast(
    device: torch.device,
    enabled: bool,
    dtype_name: str,
):
    """Return CUDA autocast when requested, otherwise a no-op context."""
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtypes = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    normalized = str(dtype_name).casefold()
    if normalized not in dtypes:
        raise ValueError(
            f"Unsupported evaluation.amp_dtype={dtype_name!r}; "
            "use float16 or bfloat16"
        )
    return torch.autocast(
        device_type="cuda",
        dtype=dtypes[normalized],
        enabled=True,
    )


def _quantile(values: list[float], probability: float) -> float | None:
    """Linearly interpolated quantile without an external statistics dependency."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _describe(values: list[float]) -> dict[str, Any]:
    """Return distribution statistics used by all score analyses."""
    if not values:
        return {"count": 0}
    mean = sum(values) / len(values)
    variance = (
        sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        if len(values) > 1 else 0.0
    )
    return {
        "count": len(values),
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(values),
        "q05": _quantile(values, 0.05),
        "q25": _quantile(values, 0.25),
        "median": _quantile(values, 0.50),
        "q75": _quantile(values, 0.75),
        "q95": _quantile(values, 0.95),
        "max": max(values),
    }


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, centre - half_width), min(1.0, centre + half_width)]


def _bootstrap_mean_ci(
    values: list[float],
    n_bootstrap: int,
    seed: int,
) -> list[float] | None:
    """Percentile bootstrap CI, resampling paired families rather than samples."""
    if not values or n_bootstrap <= 0:
        return None
    n = len(values)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    value_tensor = torch.tensor(values, dtype=torch.float64)
    indices = torch.randint(
        n,
        (n_bootstrap, n),
        generator=generator,
        device="cpu",
    )
    means = value_tensor[indices].mean(dim=1).sort().values
    return [
        means[int(0.025 * (n_bootstrap - 1))].item(),
        means[int(0.975 * (n_bootstrap - 1))].item(),
    ]


def _cross_family_pragmatic_similarity(
    z_p: torch.Tensor,
    family_ids: torch.Tensor,
) -> float:
    """Exact equal-family-pair mean cosine without Python pair loops."""
    normalized = F.normalize(z_p, dim=-1)
    unique_families = torch.unique(family_ids)
    if len(unique_families) < 2:
        return 0.0
    # mean(pairwise cosine(A, B)) == mean(normalized A) dot mean(normalized B)
    family_means = torch.stack([
        normalized[family_ids == family].mean(dim=0)
        for family in unique_families
    ])
    similarities = family_means @ family_means.T
    upper = torch.triu(
        torch.ones_like(similarities, dtype=torch.bool), diagonal=1
    )
    return similarities[upper].mean().item()


def _pragmatic_triplet_accuracy(
    z_p: torch.Tensor,
    family_ids: torch.Tensor,
) -> tuple[float, int]:
    """Vectorized family-positive-vs-negative distance comparisons.

    Normalized Euclidean distance ordering is exactly the reverse of cosine
    similarity ordering, so comparing the similarity matrix preserves the
    original metric while avoiding millions of scalar Python/Tensor ops.
    """
    normalized = F.normalize(z_p, dim=-1)
    similarities = normalized @ normalized.T
    correct = 0
    total = 0
    all_indices = torch.arange(len(family_ids), device=family_ids.device)
    for family in torch.unique(family_ids):
        family_indices = all_indices[family_ids == family]
        other_indices = all_indices[family_ids != family]
        if len(family_indices) < 2 or len(other_indices) == 0:
            continue
        for anchor in family_indices:
            positive_indices = family_indices[family_indices != anchor]
            positive = similarities[anchor, positive_indices].unsqueeze(1)
            negative = similarities[anchor, other_indices].unsqueeze(0)
            correct += (positive > negative).sum().item()
            total += positive.numel() * negative.numel()
    return correct / max(total, 1), total


def _family_groups(samples: list[dict[str, Any]]) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = {}
    for sample in samples:
        family_id = sample.get("family_id_orig", sample.get("family_id"))
        groups.setdefault(family_id, []).append(sample)
    return groups


def _paired_type_contrast(
    samples: list[dict[str, Any]],
    high_type: str,
    low_type: str,
    score_key: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compute a within-family type contrast, e.g. score(I-D)-score(I-ID)."""
    differences = []
    for family_samples in _family_groups(samples).values():
        by_type = {sample["sample_type"]: sample for sample in family_samples}
        if high_type in by_type and low_type in by_type:
            differences.append(
                float(by_type[high_type][score_key])
                - float(by_type[low_type][score_key])
            )
    positive = sum(value > 0 for value in differences)
    description = _describe(differences)
    description.update({
        "contrast": f"{high_type} - {low_type}",
        "mean_95_bootstrap_ci": _bootstrap_mean_ci(
            differences, n_bootstrap=n_bootstrap, seed=seed,
        ),
        "fraction_positive": positive / len(differences) if differences else None,
        "fraction_positive_95_ci": _wilson_interval(positive, len(differences)),
        "paired_effect_size_dz": (
            description["mean"] / description["std"]
            if differences and description["std"] > 0 else None
        ),
    })
    return description


def _ranking_analysis(
    samples: list[dict[str, Any]],
    score_key: str,
    margin_imp: float,
    margin_inter: float,
) -> dict[str, Any]:
    """Recompute intra/inter rank metrics and pair-difference distributions."""
    groups = _family_groups(samples)
    intra_differences: list[float] = []
    inter_differences: list[float] = []
    hn_intra_differences = {"all": [], "THN": [], "VHN": []}
    hn_inter_differences = {"all": [], "THN": [], "VHN": []}

    def append_pair(
        destination: list[float],
        hn_destination: dict[str, list[float]],
        implicit_sample: dict[str, Any],
        explicit_sample: dict[str, Any],
    ) -> None:
        difference = (
            float(implicit_sample[score_key]) - float(explicit_sample[score_key])
        )
        destination.append(difference)
        kinds = {
            str(sample.get("hard_negative_kind") or "").upper()
            for sample in (implicit_sample, explicit_sample)
            if sample.get("is_hard_negative", False)
        }
        kinds &= {"THN", "VHN"}
        if kinds:
            hn_destination["all"].append(difference)
            for kind in kinds:
                hn_destination[kind].append(difference)

    for family_id, family_samples in groups.items():
        regular = [
            sample
            for sample in family_samples
            if not sample.get("is_hard_negative", False)
        ]
        implicit = [s for s in regular if s["implicit_label"] == 1]
        explicit = [s for s in regular if s["implicit_label"] == 0]
        for implicit_sample in implicit:
            for explicit_sample in explicit:
                append_pair(
                    intra_differences,
                    hn_intra_differences,
                    implicit_sample,
                    explicit_sample,
                )

        # Each labelled HN is evaluated only against the regular source member
        # from which it was derived. It contributes one intra-family pair when
        # the two labels differ, never a grid against all owner members.
        for hard_negative in family_samples:
            if (
                not hard_negative.get("is_hard_negative", False)
                or hard_negative.get("implicit_label") not in {0, 1}
            ):
                continue
            source_type = str(
                hard_negative.get("hard_negative_source_type") or ""
            )
            source_matches = [
                sample for sample in regular
                if sample.get("sample_type") == source_type
            ]
            if len(source_matches) != 1:
                raise ValueError(
                    f"Family {family_id} HN {hard_negative.get('sample_id')} "
                    f"source type {source_type!r} matched {len(source_matches)} "
                    "regular members; expected exactly one"
                )
            source = source_matches[0]
            if source.get("implicit_label") not in {0, 1}:
                continue
            if source["implicit_label"] == hard_negative["implicit_label"]:
                continue
            implicit_sample = (
                hard_negative
                if hard_negative["implicit_label"] == 1
                else source
            )
            explicit_sample = (
                source
                if hard_negative["implicit_label"] == 1
                else hard_negative
            )
            append_pair(
                intra_differences,
                hn_intra_differences,
                implicit_sample,
                explicit_sample,
            )

        # HNs never enter either side of cross-family ranking.
        other_explicit = [
            sample
            for other_id, other_samples in groups.items()
            if other_id != family_id
            for sample in other_samples
            if sample["implicit_label"] == 0
            and not sample.get("is_hard_negative", False)
        ]
        for implicit_sample in implicit:
            for explicit_sample in other_explicit:
                append_pair(
                    inter_differences,
                    hn_inter_differences,
                    implicit_sample,
                    explicit_sample,
                )

    def summarize(differences: list[float], margin: float) -> dict[str, Any]:
        positive = sum(value > 0 for value in differences)
        margin_satisfied = sum(value >= margin for value in differences)
        result = _describe(differences)
        result.update({
            "accuracy": positive / len(differences) if differences else None,
            "accuracy_95_ci": _wilson_interval(positive, len(differences)),
            "evaluated_margin": margin,
            "margin_satisfaction_rate": (
                margin_satisfied / len(differences) if differences else None
            ),
        })
        return result

    hard_negative_metrics = {}
    for kind in ("all", "THN", "VHN"):
        intra = hn_intra_differences[kind]
        inter = hn_inter_differences[kind]
        combined = intra + inter
        hard_negative_metrics[kind.lower()] = {
            "intra_family": summarize(intra, margin_imp),
            "inter_family": summarize(inter, margin_inter),
            "combined_accuracy": (
                sum(value > 0 for value in combined) / len(combined)
                if combined else None
            ),
            "combined_pairs": len(combined),
        }

    return {
        "intra_family": summarize(intra_differences, margin_imp),
        "inter_family": summarize(inter_differences, margin_inter),
        "balanced_accuracy": (
            (
                sum(value > 0 for value in intra_differences) / len(intra_differences)
                + sum(value > 0 for value in inter_differences) / len(inter_differences)
            ) / 2.0
            if intra_differences and inter_differences else None
        ),
        "hard_negatives": hard_negative_metrics,
    }


def _core_score_analysis(
    samples: list[dict[str, Any]],
    score_key: str,
    margin_imp: float,
    margin_inter: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    family_groups = _family_groups(samples)
    by_type = {
        sample_type: _describe([
            float(sample[score_key])
            for sample in samples
            if sample["sample_type"] == sample_type
        ])
        for sample_type in TYPE_NAMES
    }
    explicit = [float(s[score_key]) for s in samples if s["implicit_label"] == 0]
    implicit = [float(s[score_key]) for s in samples if s["implicit_label"] == 1]
    family_implicit_type_counts: dict[str, int] = {}
    for family_samples in family_groups.values():
        family_type = str(family_samples[0].get("family_implicit_type") or "unknown")
        family_implicit_type_counts[family_type] = (
            family_implicit_type_counts.get(family_type, 0) + 1
        )
    return {
        "num_samples": len(samples),
        "num_families": len(family_groups),
        "sample_type_counts": {
            sample_type: by_type[sample_type]["count"] for sample_type in TYPE_NAMES
        },
        "family_implicit_type_counts": family_implicit_type_counts,
        "score_by_type": by_type,
        "explicit_scores": _describe(explicit),
        "implicit_scores": _describe(implicit),
        "implicit_explicit_mean_gap": (
            sum(implicit) / len(implicit) - sum(explicit) / len(explicit)
            if implicit and explicit else None
        ),
        "ranking": _ranking_analysis(samples, score_key, margin_imp, margin_inter),
        "paired_type_contrasts": {
            "I-D_minus_I-ID": _paired_type_contrast(
                samples, "I-D", "I-ID", score_key, n_bootstrap, seed,
            ),
            "E-D_minus_E-ID": _paired_type_contrast(
                samples, "E-D", "E-ID", score_key, n_bootstrap, seed + 1,
            ),
        },
    }


def enrich_per_sample_metadata(
    per_sample: list[dict[str, Any]],
    test_json: str | Path,
    require_e_id: bool = False,
    hard_negative_kinds: frozenset[str] = frozenset(),
    hard_negative_statuses: tuple[str, ...] = ("accepted",),
) -> list[dict[str, Any]]:
    """Attach source dataset and original-family metadata to cached predictions."""
    # Reuse Dataset normalization so accepted statuses, duplicate member types,
    # empty text and JSON/JSONL behavior cannot drift between inference and
    # cached-prediction validation.
    families = load_normalized_family_records(test_json)
    if require_e_id:
        families = [family for family in families if accepted_e_id_text(family)]

    logger.info(
        "Metadata validation: require_e_id=%s, families=%d, predictions=%d",
        require_e_id,
        len(families),
        len(per_sample),
    )

    metadata = {}
    for family in families:
        for member in family["members"]:
            sample_id = f"{family['family_id']}_{member['type']}"
            metadata[sample_id] = {
                "family_id_orig": family["family_id"],
                "source_dataset": family["source_dataset"],
                "family_implicit_type": family.get("implicit_type"),
                "is_original_implicit": member["type"] == family.get("implicit_type"),
                "metadata": family.get("metadata", {}),  # Full metadata for per-label analysis
                "is_hard_negative": False,
                "hard_negative_kind": "",
                "hard_negative_source_type": "",
            }
        for hard_negative in _accepted_hard_negatives(
            family,
            {str(status).casefold() for status in hard_negative_statuses},
        ):
            kind = hard_negative["kind"]
            if kind not in hard_negative_kinds:
                continue
            implicit_label = _hard_negative_implicit_label(hard_negative)
            if implicit_label not in {0, 1}:
                continue
            sample_id = f"{family['family_id']}_HN_{kind}"
            metadata[sample_id] = {
                "family_id_orig": family["family_id"],
                "source_dataset": family["source_dataset"],
                "family_implicit_type": family.get("implicit_type"),
                "is_original_implicit": False,
                "metadata": family.get("metadata", {}),
                "is_hard_negative": True,
                "hard_negative_kind": kind,
                "hard_negative_source_type": str(
                    family.get("source_member_type") or ""
                ),
                "implicit_label": implicit_label,
            }
    cached_ids = [str(sample["sample_id"]) for sample in per_sample]
    duplicate_ids = len(cached_ids) - len(set(cached_ids))
    cached_id_set = set(cached_ids)
    missing_predictions = set(metadata) - cached_id_set
    stale_predictions = cached_id_set - set(metadata)
    if duplicate_ids:
        raise ValueError(
            f"Cached predictions contain {duplicate_ids} duplicate sample IDs. "
            "Use evaluation.force=true to rerun inference for this dataset."
        )
    if stale_predictions:
        raise ValueError(
            f"Cached predictions contain {len(stale_predictions)} unknown/stale IDs. "
            "Use evaluation.force=true to rerun inference for this dataset."
        )
    if missing_predictions:
        missing_hard_negatives = {
            sample_id for sample_id in missing_predictions if "_HN_" in sample_id
        }
        if missing_hard_negatives:
            raise ValueError(
                "Cached predictions do not contain the configured hard-negative "
                f"rank members ({len(missing_hard_negatives)} missing). Set "
                "evaluation.force=true to rerun inference."
            )
        logger.warning(
            "Test JSON has %d families without predictions (filtered by dataset "
            "variant, e.g. V3 anchor filtering). Proceeding with available predictions.",
            len(missing_predictions),
        )
        metadata = {k: v for k, v in metadata.items() if k in cached_id_set}
    enriched = []
    for raw_sample in per_sample:
        sample = dict(raw_sample)
        extra = metadata.get(str(sample["sample_id"]))
        sample.update(extra)
        enriched.append(sample)
    return enriched


def compute_per_label_metrics(per_sample: list[dict[str, Any]], score_key: str = "s_imp") -> dict[str, Any]:
    """Compute per-label metrics for datasets with additional labels.

    H-VLI: by final_label_str (Racist, Sexist, etc.)
    FHM: by gold_hate (hateful vs non-hateful)
    Memotion: by sarcasm level
    """
    per_label = {}

    # H-VLI: final_label_str
    hvli_samples = [s for s in per_sample if s.get("source_dataset") == "H-VLI"]
    if hvli_samples:
        hvli_labels = {}
        for s in hvli_samples:
            label = s.get("metadata", {}).get("final_label_str", "unknown")
            if label not in hvli_labels:
                hvli_labels[label] = []
            hvli_labels[label].append(s[score_key])

        hvli_metrics = {}
        for label, scores in sorted(hvli_labels.items()):
            if len(scores) >= 2:
                mean = sum(scores) / len(scores)
                std = (sum((x - mean)**2 for x in scores) / (len(scores) - 1))**0.5
                hvli_metrics[label] = {"count": len(scores), "mean_s_imp": mean, "std_s_imp": std}
            elif len(scores) == 1:
                hvli_metrics[label] = {"count": 1, "mean_s_imp": scores[0], "std_s_imp": 0.0}

        if hvli_metrics:
            per_label["H-VLI"] = hvli_metrics

    # FHM: gold_hate
    fhm_samples = [s for s in per_sample if s.get("source_dataset") == "FHM"]
    if fhm_samples:
        fhm_labels = {"hateful": [], "non_hateful": []}
        for s in fhm_samples:
            gold_hate = s.get("metadata", {}).get("gold_hate", [])
            if "hateful" in str(gold_hate):
                fhm_labels["hateful"].append(s[score_key])
            else:
                fhm_labels["non_hateful"].append(s[score_key])

        fhm_metrics = {}
        for label, scores in fhm_labels.items():
            if len(scores) >= 2:
                mean = sum(scores) / len(scores)
                std = (sum((x - mean)**2 for x in scores) / (len(scores) - 1))**0.5
                fhm_metrics[label] = {"count": len(scores), "mean_s_imp": mean, "std_s_imp": std}
            elif len(scores) == 1:
                fhm_metrics[label] = {"count": 1, "mean_s_imp": scores[0], "std_s_imp": 0.0}

        if fhm_metrics:
            per_label["FHM"] = fhm_metrics

    # Memotion: sarcasm
    memotion_samples = [s for s in per_sample if s.get("source_dataset") == "Memotion"]
    if memotion_samples:
        sarcasm_labels = {}
        for s in memotion_samples:
            sarcasm = s.get("metadata", {}).get("sarcasm", "unknown")
            if sarcasm not in sarcasm_labels:
                sarcasm_labels[sarcasm] = []
            sarcasm_labels[sarcasm].append(s[score_key])

        memotion_metrics = {}
        for label, scores in sorted(sarcasm_labels.items()):
            if len(scores) >= 2:
                mean = sum(scores) / len(scores)
                std = (sum((x - mean)**2 for x in scores) / (len(scores) - 1))**0.5
                memotion_metrics[label] = {"count": len(scores), "mean_s_imp": mean, "std_s_imp": std}
            elif len(scores) == 1:
                memotion_metrics[label] = {"count": 1, "mean_s_imp": scores[0], "std_s_imp": 0.0}

        if memotion_metrics:
            per_label["Memotion"] = memotion_metrics

    return per_label


def compute_detailed_analysis(
    per_sample: list[dict[str, Any]],
    score_key: str,
    margin_imp: float,
    margin_inter: float,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute reusable score-only analyses from saved per-sample outputs."""
    overall = _core_score_analysis(
        per_sample, score_key, margin_imp, margin_inter, n_bootstrap, seed,
    )
    datasets = sorted({sample.get("source_dataset", "unknown") for sample in per_sample})
    per_dataset = {
        dataset: _core_score_analysis(
            [sample for sample in per_sample if sample.get("source_dataset", "unknown") == dataset],
            score_key,
            margin_imp,
            margin_inter,
            n_bootstrap,
            seed + index * 100,
        )
        for index, dataset in enumerate(datasets)
    }
    macro_fields = {
        "balanced_accuracy": [
            analysis["ranking"]["balanced_accuracy"] for analysis in per_dataset.values()
            if analysis["ranking"]["balanced_accuracy"] is not None
        ],
        "intra_family_accuracy": [
            analysis["ranking"]["intra_family"]["accuracy"]
            for analysis in per_dataset.values()
            if analysis["ranking"]["intra_family"].get("accuracy") is not None
        ],
        "inter_family_accuracy": [
            analysis["ranking"]["inter_family"]["accuracy"]
            for analysis in per_dataset.values()
            if analysis["ranking"]["inter_family"].get("accuracy") is not None
        ],
        "I-D_minus_I-ID_mean": [
            analysis["paired_type_contrasts"]["I-D_minus_I-ID"]["mean"]
            for analysis in per_dataset.values()
            if analysis["paired_type_contrasts"]["I-D_minus_I-ID"].get("mean") is not None
        ],
    }
    return {
        "score_key": score_key,
        "margin_imp": margin_imp,
        "margin_inter": margin_inter,
        "bootstrap": {"samples": n_bootstrap, "seed": seed, "unit": "family pair"},
        "overall": overall,
        "per_dataset": per_dataset,
        "per_dataset_macro_average": {
            name: sum(values) / len(values) if values else None
            for name, values in macro_fields.items()
        },
        "notes": [
            "I-D minus I-ID and E-D minus E-ID are paired within family.",
            "Bootstrap confidence intervals resample family-level paired differences.",
            "Inter-family metrics inside per_dataset compare families only within that dataset.",
        ],
    }


@torch.inference_mode()
def evaluate(
    model: ImplicitnessScoreModel,
    dataloader: DataLoader,
    device: torch.device,
    use_cosine: bool = False,
    rank_hard_negative_kinds: frozenset[str] = frozenset(),
    margin_imp: float = 0.2,
    margin_inter: float = 0.2,
    mixed_precision: bool = True,
    amp_dtype: str = "float16",
    configured_batch_size: int | None = None,
) -> dict[str, Any]:
    """Run evaluation on a dataset.

    Args:
        model: the model
        dataloader: test dataloader
        device: compute device
        use_cosine: if True, use cosine score instead of learnable score

    Returns:
        Dict with metrics and per-sample results
    """
    model.eval()

    all_s_imp = []
    all_s_cos = []
    all_z_p = []
    all_family_ids = []
    all_implicit_labels = []
    all_sample_types = []
    all_sample_ids = []
    all_source_datasets = []
    all_metadata = []
    all_is_hard_negative = []
    all_hard_negative_kinds = []
    all_hard_negative_source_types = []
    all_modality_weights = []
    saw_ungated_batch = False

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    inference_started = time.perf_counter()
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        qformer_input_ids = batch["qformer_input_ids"].to(device, non_blocking=True)
        qformer_attention_mask = batch["qformer_attention_mask"].to(
            device, non_blocking=True
        )

        with _inference_autocast(device, mixed_precision, amp_dtype):
            output = model(
                pixel_values=pixel_values,
                qformer_input_ids=qformer_input_ids,
                qformer_attention_mask=qformer_attention_mask,
                **_optional_vlm_inputs(batch, device),
            )

        # Normalize cached tensors to fp32 so downstream CPU metrics remain
        # numerically stable and independent of the inference AMP dtype.
        all_s_imp.append(output.s_imp.float().cpu())
        all_s_cos.append(output.s_cos.float().cpu())
        all_z_p.append(output.z_p.float().cpu())
        all_family_ids.append(batch["family_ids"])
        all_implicit_labels.append(batch["implicit_labels"])
        all_sample_types.append(batch["sample_types"])
        all_sample_ids.extend(batch["sample_ids"])
        all_source_datasets.extend(batch.get("source_datasets", ["unknown"] * len(batch["sample_ids"])))
        all_metadata.extend(batch.get("metadata_list", [{}] * len(batch["sample_ids"])))
        all_is_hard_negative.append(
            batch.get(
                "is_hard_negative",
                torch.zeros(len(batch["sample_ids"]), dtype=torch.bool),
            )
        )
        all_hard_negative_kinds.extend(
            batch.get("hard_negative_kinds", [""] * len(batch["sample_ids"]))
        )
        all_hard_negative_source_types.extend(
            batch.get(
                "hard_negative_source_types",
                [""] * len(batch["sample_ids"]),
            )
        )
        if output.modality_weights is not None:
            all_modality_weights.append(output.modality_weights.float().cpu())
        else:
            saw_ungated_batch = True

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    # Concatenate
    s_imp = torch.cat(all_s_imp)
    s_cos = torch.cat(all_s_cos)
    z_p = torch.cat(all_z_p)
    family_ids = torch.cat(all_family_ids)
    implicit_labels = torch.cat(all_implicit_labels)
    sample_types = torch.cat(all_sample_types)
    is_hard_negative = torch.cat(all_is_hard_negative)
    if all_modality_weights and saw_ungated_batch:
        raise RuntimeError("Model returned modality weights for only part of evaluation")
    modality_weights = (
        torch.cat(all_modality_weights) if all_modality_weights else None
    )
    rank_mask = ranking_eligible_mask(
        implicit_labels=implicit_labels,
        is_hard_negative=is_hard_negative,
        hard_negative_kinds=all_hard_negative_kinds,
        enabled_kinds=rank_hard_negative_kinds,
    )
    regular_mask = ~is_hard_negative

    samples_per_second = len(all_sample_ids) / max(inference_seconds, 1e-12)
    seconds_per_sample = inference_seconds / max(len(all_sample_ids), 1)
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else None
    )
    logger.info(
        "Inference complete: %d samples, %d families in %.3fs "
        "(%.2f samples/s, %.6fs/sample). Computing score metrics...",
        len(all_sample_ids),
        len(torch.unique(family_ids)),
        inference_seconds,
        samples_per_second,
        seconds_per_sample,
    )

    # Choose score
    scores = s_cos if use_cosine else s_imp

    # Compute metrics
    metrics = {
        "inference_throughput": {
            "samples": len(all_sample_ids),
            "batches": len(dataloader),
            "configured_batch_size": configured_batch_size,
            "seconds": inference_seconds,
            "samples_per_second": samples_per_second,
            "seconds_per_sample": seconds_per_sample,
            "mixed_precision": bool(mixed_precision and device.type == "cuda"),
            "amp_dtype": amp_dtype if mixed_precision and device.type == "cuda" else None,
            "peak_cuda_memory_mb": peak_memory_mb,
        }
    }
    # Ordinary members form the historical intra grid and the entire inter
    # pool. Eligible HNs are added below as one paired intra constraint each.
    regular_rank_mask = rank_mask & regular_mask
    rank_scores = scores[regular_rank_mask]
    rank_family_ids = family_ids[regular_rank_mask]
    rank_implicit_labels = implicit_labels[regular_rank_mask]
    unique_families = torch.unique(rank_family_ids)
    type_names = TYPE_NAMES

    # ============================================================
    # 1. Implicitness Accuracy (Intra-family + Inter-family)
    # ============================================================

    # Intra-family: S(I_i) > S(E_i) within same family
    intra_correct = 0
    intra_total = 0

    for fam in unique_families:
        fam_mask = rank_family_ids == fam
        fam_scores = rank_scores[fam_mask]
        fam_labels = rank_implicit_labels[fam_mask]

        fam_imp = fam_scores[fam_labels == 1]
        fam_exp = fam_scores[fam_labels == 0]

        if len(fam_imp) == 0 or len(fam_exp) == 0:
            continue

        diff = fam_imp.unsqueeze(1) - fam_exp.unsqueeze(0)  # [n_imp, n_exp]
        intra_correct += (diff > 0).sum().item()
        intra_total += diff.numel()

    source_type_to_id = {
        "E-ID": 0, "E-D": 1, "I-ID": 2, "I-D": 3,
    }
    for hn_index in torch.where(rank_mask & is_hard_negative)[0].tolist():
        source_type = str(all_hard_negative_source_types[hn_index] or "")
        source_type_id = source_type_to_id.get(source_type)
        source_matches = torch.where(
            regular_mask
            & (family_ids == family_ids[hn_index])
            & (sample_types == (-1 if source_type_id is None else source_type_id))
        )[0]
        if source_type_id is None or source_matches.numel() != 1:
            raise ValueError(
                f"HN {all_sample_ids[hn_index]} source type {source_type!r} "
                f"matched {source_matches.numel()} regular members; expected one"
            )
        source_index = int(source_matches.item())
        source_label = int(implicit_labels[source_index].item())
        hn_label = int(implicit_labels[hn_index].item())
        if source_label not in {0, 1} or source_label == hn_label:
            continue
        difference = (
            scores[hn_index] - scores[source_index]
            if hn_label == 1
            else scores[source_index] - scores[hn_index]
        )
        intra_correct += int((difference > 0).item())
        intra_total += 1

    metrics["intra_family_accuracy"] = intra_correct / max(intra_total, 1)

    # Inter-family: S(I_i) > S(E_j) where j != i
    inter_correct = 0
    inter_total = 0

    for fam in unique_families:
        fam_mask = rank_family_ids == fam
        fam_imp_mask = fam_mask & (rank_implicit_labels == 1)

        if not fam_imp_mask.any():
            continue

        fam_imp_scores = rank_scores[fam_imp_mask]  # [n_imp_in_fam]

        # Get explicit samples from other families
        other_exp_mask = (rank_family_ids != fam) & (rank_implicit_labels == 0)
        if not other_exp_mask.any():
            continue

        other_exp_scores = rank_scores[other_exp_mask]  # [n_other_exp]

        diff = fam_imp_scores.unsqueeze(1) - other_exp_scores.unsqueeze(0)
        inter_correct += (diff > 0).sum().item()
        inter_total += diff.numel()

    metrics["inter_family_accuracy"] = inter_correct / max(inter_total, 1)

    # Combined micro accuracy is retained for compatibility, but is dominated
    # by the much larger number of cross-family pairs.
    metrics["implicitness_accuracy"] = (intra_correct + inter_correct) / max(intra_total + inter_total, 1)
    metrics["balanced_implicitness_accuracy"] = (
        metrics["intra_family_accuracy"] + metrics["inter_family_accuracy"]
    ) / 2.0

    # Store counts for logging
    metrics["intra_pairs"] = intra_total
    metrics["inter_pairs"] = inter_total

    # ============================================================
    # 2. Mean scores by type
    # ============================================================

    for i, name in enumerate(type_names):
        mask = sample_types == i
        if mask.any():
            metrics[f"mean_s_imp_{name}"] = scores[mask].mean().item()
            metrics[f"std_s_imp_{name}"] = scores[mask].std().item()
            if modality_weights is not None:
                metrics[f"mean_text_weight_{name}"] = (
                    modality_weights[mask, 0].mean().item()
                )
                metrics[f"mean_image_weight_{name}"] = (
                    modality_weights[mask, 1].mean().item()
                )

    if modality_weights is not None:
        metrics["mean_text_modality_weight"] = (
            modality_weights[:, 0].mean().item()
        )
        metrics["mean_image_modality_weight"] = (
            modality_weights[:, 1].mean().item()
        )
        gate_diagnostic = modality_gate_ordinal_loss(
            modality_weights=modality_weights[regular_mask],
            family_ids=family_ids[regular_mask],
            sample_types=sample_types[regular_mask],
            margin=0.0,
        )
        metrics["modality_gate_d_gt_id_accuracy"] = gate_diagnostic.accuracy
        metrics["modality_gate_d_gt_id_pairs"] = gate_diagnostic.pairs

    # Mean scores by implicit/explicit
    exp_mask = rank_implicit_labels == 0
    imp_mask = rank_implicit_labels == 1
    metrics["mean_s_imp_explicit"] = rank_scores[exp_mask].mean().item() if exp_mask.any() else 0.0
    metrics["mean_s_imp_implicit"] = rank_scores[imp_mask].mean().item() if imp_mask.any() else 0.0

    # ============================================================
    # 3. Pragmatic Similarity
    # ============================================================

    # Family-level pragmatic similarity (intra-family)
    intra_family_sims = []
    regular_family_ids = family_ids[regular_mask]
    regular_z_p = z_p[regular_mask]
    for fam in torch.unique(regular_family_ids):
        fam_mask = regular_family_ids == fam
        fam_z_p = regular_z_p[fam_mask]

        if len(fam_z_p) < 2:
            continue

        fam_z_p_norm = F.normalize(fam_z_p, dim=-1)
        sim_matrix = torch.mm(fam_z_p_norm, fam_z_p_norm.T)
        n = len(fam_z_p)
        upper_mask = torch.triu(torch.ones(n, n), diagonal=1).bool()
        if upper_mask.any():
            intra_family_sims.append(sim_matrix[upper_mask].mean().item())

    metrics["family_pragmatic_similarity"] = (
        sum(intra_family_sims) / len(intra_family_sims) if intra_family_sims else 0.0
    )

    logger.info("Computing vectorized cross-family pragmatic similarity...")
    metrics["cross_family_pragmatic_similarity"] = (
        _cross_family_pragmatic_similarity(regular_z_p, regular_family_ids)
    )

    # ============================================================
    # 4. Family-level Pragmatic Accuracy
    # ============================================================
    # For each anchor a in family_i, positive p in family_i, negative n in family_j
    # Check if d(z_p(a), z_p(p)) < d(z_p(a), z_p(n))

    logger.info("Computing vectorized pragmatic triplet accuracy...")
    metrics["pragmatic_accuracy"], pragmatic_total = _pragmatic_triplet_accuracy(
        regular_z_p, regular_family_ids
    )
    metrics["pragmatic_triplets"] = pragmatic_total

    # ============================================================
    # 5. Per-sample results
    # ============================================================

    per_sample = []
    for i in range(len(all_sample_ids)):
        per_sample.append({
            "sample_id": all_sample_ids[i],
            "family_id": family_ids[i].item(),
            # The integer ID is the reliable owner-family key during fresh
            # inference (HN IDs have an extra ``_HN_<kind>`` suffix). Metadata
            # enrichment later restores the original external family ID.
            "family_id_orig": family_ids[i].item(),
            "implicit_label": implicit_labels[i].item(),
            "sample_type": type_names[sample_types[i].item()],
            "is_hard_negative": bool(is_hard_negative[i].item()),
            "hard_negative_kind": all_hard_negative_kinds[i],
            "hard_negative_source_type": all_hard_negative_source_types[i],
            "s_imp": s_imp[i].item(),
            "s_cos": s_cos[i].item(),
            "source_dataset": all_source_datasets[i],
            "metadata": all_metadata[i],
            "text_modality_weight": (
                modality_weights[i, 0].item()
                if modality_weights is not None
                else None
            ),
            "image_modality_weight": (
                modality_weights[i, 1].item()
                if modality_weights is not None
                else None
            ),
        })

    metrics["per_sample"] = per_sample
    # Keep z_p out of the JSON (it is too large and awkward to consume there),
    # but return it to ``main`` so a compact, sample-aligned NPZ can be written
    # next to the evaluation result. This enables post-hoc distribution plots
    # without running the backbone for a second time.
    metrics["_pragmatic_embeddings"] = {
        "sample_ids": list(all_sample_ids),
        "family_ids": family_ids.numpy(),
        "is_hard_negative": is_hard_negative.numpy(),
        "z_p": z_p.numpy(),
    }
    metrics["hard_negative_ranking"] = _ranking_analysis(
        [
            sample
            for sample in per_sample
            if not sample["is_hard_negative"]
            or (
                sample["hard_negative_kind"] in rank_hard_negative_kinds
                and sample["implicit_label"] in {0, 1}
            )
        ],
        "s_cos" if use_cosine else "s_imp",
        margin_imp,
        margin_inter,
    )["hard_negatives"]

    # ============================================================
    # 6. Per-dataset metrics
    # ============================================================

    unique_datasets = sorted(set(all_source_datasets))
    per_dataset_metrics = {}

    for dataset_name in unique_datasets:
        ds_mask = [s["source_dataset"] == dataset_name for s in per_sample]
        ds_indices = [i for i, m in enumerate(ds_mask) if m]

        if not ds_indices:
            continue

        ds_rank_indices = [index for index in ds_indices if bool(rank_mask[index])]
        ds_scores = scores[ds_rank_indices]
        ds_family_ids = family_ids[ds_rank_indices]
        ds_implicit_labels = implicit_labels[ds_rank_indices]
        ds_sample_types = sample_types[ds_indices]
        ds_unique_families = torch.unique(ds_family_ids)

        ds_ranking = _ranking_analysis(
            [per_sample[index] for index in ds_rank_indices],
            "s_cos" if use_cosine else "s_imp",
            margin_imp,
            margin_inter,
        )
        ds_intra = ds_ranking["intra_family"]
        ds_inter = ds_ranking["inter_family"]
        ds_intra_total = int(ds_intra["count"])
        ds_inter_total = int(ds_inter["count"])
        ds_intra_accuracy = ds_intra["accuracy"] or 0.0
        ds_inter_accuracy = ds_inter["accuracy"] or 0.0
        ds_intra_correct = round(ds_intra_accuracy * ds_intra_total)
        ds_inter_correct = round(ds_inter_accuracy * ds_inter_total)

        ds_metrics = {
            "num_samples": len(ds_indices),
            "num_rank_samples": len(ds_rank_indices),
            "num_families": len(ds_unique_families),
            "intra_family_accuracy": ds_intra_accuracy,
            "inter_family_accuracy": ds_inter_accuracy,
            "implicitness_accuracy": (ds_intra_correct + ds_inter_correct) / max(ds_intra_total + ds_inter_total, 1),
            "balanced_implicitness_accuracy": (
                ds_intra_accuracy + ds_inter_accuracy
            ) / 2.0,
            "intra_pairs": ds_intra_total,
            "inter_pairs": ds_inter_total,
        }

        # Per-type scores
        for i, name in enumerate(type_names):
            type_mask = ds_sample_types == i
            if type_mask.any():
                ds_metrics[f"mean_s_imp_{name}"] = scores[ds_indices][type_mask].mean().item()

        # E/I averages
        exp_mask = ds_implicit_labels == 0
        imp_mask = ds_implicit_labels == 1
        ds_metrics["mean_s_imp_explicit"] = ds_scores[exp_mask].mean().item() if exp_mask.any() else 0.0
        ds_metrics["mean_s_imp_implicit"] = ds_scores[imp_mask].mean().item() if imp_mask.any() else 0.0

        # Family pragmatic similarity
        fam_sims = []
        ds_regular_indices = [
            index for index in ds_indices if bool(regular_mask[index])
        ]
        ds_regular_family_ids = family_ids[ds_regular_indices]
        ds_regular_z_p = z_p[ds_regular_indices]
        for fam in torch.unique(ds_regular_family_ids):
            fam_mask = ds_regular_family_ids == fam
            fam_z_p = ds_regular_z_p[fam_mask]
            if len(fam_z_p) < 2:
                continue
            fam_z_p_norm = F.normalize(fam_z_p, dim=-1)
            sim_matrix = torch.mm(fam_z_p_norm, fam_z_p_norm.T)
            n = len(fam_z_p)
            upper_mask = torch.triu(torch.ones(n, n), diagonal=1).bool()
            if upper_mask.any():
                fam_sims.append(sim_matrix[upper_mask].mean().item())

        ds_metrics["family_pragmatic_similarity"] = sum(fam_sims) / len(fam_sims) if fam_sims else 0.0

        per_dataset_metrics[dataset_name] = ds_metrics

    metrics["per_dataset"] = per_dataset_metrics

    # ============================================================
    # 7. Per-dataset label metrics (for datasets with extra labels)
    # ============================================================

    per_label_metrics = {}

    # H-VLI: has final_label_str (Racist, etc.)
    hvli_samples = [s for s in per_sample if s["source_dataset"] == "H-VLI"]
    if hvli_samples:
        hvli_labels = set()
        for s in hvli_samples:
            label = s.get("metadata", {}).get("final_label_str", "unknown")
            hvli_labels.add(label)

        hvli_label_metrics = {}
        for label in sorted(hvli_labels):
            label_samples = [s for s in hvli_samples if s.get("metadata", {}).get("final_label_str") == label]
            if len(label_samples) >= 2:
                label_scores = [s["s_imp"] for s in label_samples]
                hvli_label_metrics[label] = {
                    "count": len(label_samples),
                    "mean_s_imp": sum(label_scores) / len(label_scores),
                    "std_s_imp": (sum((x - sum(label_scores)/len(label_scores))**2 for x in label_scores) / (len(label_scores) - 1))**0.5 if len(label_scores) > 1 else 0.0,
                }

        if hvli_label_metrics:
            per_label_metrics["H-VLI"] = hvli_label_metrics

    # FHM: has gold_hate label
    fhm_samples = [s for s in per_sample if s["source_dataset"] == "FHM"]
    if fhm_samples:
        fhm_hate = [s for s in fhm_samples if "hateful" in str(s.get("metadata", {}).get("gold_hate", []))]
        fhm_non_hate = [s for s in fhm_samples if "hateful" not in str(s.get("metadata", {}).get("gold_hate", []))]

        fhm_label_metrics = {}
        if fhm_hate:
            scores_hate = [s["s_imp"] for s in fhm_hate]
            fhm_label_metrics["hateful"] = {
                "count": len(fhm_hate),
                "mean_s_imp": sum(scores_hate) / len(scores_hate),
            }
        if fhm_non_hate:
            scores_non_hate = [s["s_imp"] for s in fhm_non_hate]
            fhm_label_metrics["non_hateful"] = {
                "count": len(fhm_non_hate),
                "mean_s_imp": sum(scores_non_hate) / len(scores_non_hate),
            }

        if fhm_label_metrics:
            per_label_metrics["FHM"] = fhm_label_metrics

    # Memotion: has sarcasm label
    memotion_samples = [s for s in per_sample if s["source_dataset"] == "Memotion"]
    if memotion_samples:
        sarcasm_labels = set()
        for s in memotion_samples:
            sarcasm = s.get("metadata", {}).get("sarcasm", "unknown")
            sarcasm_labels.add(sarcasm)

        memotion_label_metrics = {}
        for label in sorted(sarcasm_labels):
            label_samples = [s for s in memotion_samples if s.get("metadata", {}).get("sarcasm") == label]
            if len(label_samples) >= 2:
                label_scores = [s["s_imp"] for s in label_samples]
                memotion_label_metrics[label] = {
                    "count": len(label_samples),
                    "mean_s_imp": sum(label_scores) / len(label_scores),
                    "std_s_imp": (sum((x - sum(label_scores)/len(label_scores))**2 for x in label_scores) / (len(label_scores) - 1))**0.5 if len(label_scores) > 1 else 0.0,
                }

        if memotion_label_metrics:
            per_label_metrics["Memotion"] = memotion_label_metrics

    if per_label_metrics:
        metrics["per_label"] = per_label_metrics

    return metrics


def evaluate_counterfactuals(
    per_sample: list[dict[str, Any]],
) -> dict[str, Any]:
    """Describe HN scores relative to regular members of their owner family."""
    score_diffs = []
    differences_by_kind = {"THN": [], "VHN": []}
    for family_samples in _family_groups(per_sample).values():
        regular_scores = [
            float(sample["s_imp"])
            for sample in family_samples
            if not sample.get("is_hard_negative", False)
        ]
        if not regular_scores:
            continue
        regular_mean = sum(regular_scores) / len(regular_scores)
        for sample in family_samples:
            if not sample.get("is_hard_negative", False):
                continue
            difference = float(sample["s_imp"]) - regular_mean
            score_diffs.append(difference)
            kind = str(sample.get("hard_negative_kind") or "").upper()
            if kind in differences_by_kind:
                differences_by_kind[kind].append(difference)

    metrics = {
        "num_counterfactuals": len(score_diffs),
        "mean_score_diff": sum(score_diffs) / len(score_diffs) if score_diffs else 0.0,
        "std_score_diff": (
            (sum((d - sum(score_diffs)/len(score_diffs))**2 for d in score_diffs) / len(score_diffs))**0.5
            if len(score_diffs) > 1 else 0.0
        ),
        "by_kind": {
            kind: _describe(values)
            for kind, values in differences_by_kind.items()
        },
    }

    return metrics


def _result_relative_dir(checkpoint_path: Path) -> Path:
    """Mirror a checkpoint's config path below ``results/``.

    Historical checkpoints use either ``checkpoints/<config>/best.pt`` or
    ``checkpoints/<config>/default/best.pt``. Versioned runs use
    ``checkpoints/v2/<config>/best.pt``. Preserving every directory below the
    ``checkpoints`` root prevents all v2 models from colliding in
    ``results/v2/evaluation_results.json``.
    """
    resolved = checkpoint_path.expanduser().resolve()
    checkpoint_root = next(
        (parent for parent in resolved.parents if parent.name == "checkpoints"),
        None,
    )
    if checkpoint_root is None:
        # Retain the historical fallback for checkpoints outside the standard
        # root, where the last directory is commonly "default".
        return (
            Path(resolved.parent.parent.name)
            if resolved.parent.name == "default"
            else Path(resolved.parent.name)
        )
    relative = resolved.parent.relative_to(checkpoint_root)
    if relative.name == "default":
        relative = relative.parent
    if not relative.parts:
        raise ValueError(f"Cannot derive a result directory from {checkpoint_path}")
    return relative


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_evaluation_paths(
    checkpoint_path: Path,
    saved_test_json: str | Path,
    test_json_override: str | Path | None = None,
    output_dir_override: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve dataset and output paths while preserving current defaults."""
    test_json = Path(test_json_override or saved_test_json).expanduser()
    if output_dir_override:
        return test_json, Path(output_dir_override).expanduser()

    results_dir = Path("results") / _result_relative_dir(checkpoint_path)
    if test_json_override:
        # Custom evaluation must not overwrite the canonical result. Include a
        # content hash so equally named JSON files remain distinct.
        safe_stem = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in test_json.stem
        ) or "dataset"
        results_dir = (
            results_dir
            / "datasets"
            / f"{safe_stem}-{_file_sha256(test_json)[:12]}"
        )
    return test_json, results_dir


def _write_results(results: dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "evaluation_results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    # Summary excludes per_sample but keeps per_dataset and per_label
    summary = {key: value for key, value in results.items() if key != "per_sample"}
    summary_path = results_dir / "evaluation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    logger.info("Results saved to %s", results_path)
    logger.info("Summary saved to %s", summary_path)


def _write_pragmatic_embeddings(
    payload: dict[str, Any],
    results_dir: Path,
    checkpoint_path: Path,
    test_json: str | Path,
) -> Path:
    """Atomically persist sample-aligned z_p vectors for post-hoc analysis."""
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "pragmatic_embeddings.npz"
    temporary_path = results_dir / ".pragmatic_embeddings.npz.tmp"
    with temporary_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            format_version=np.asarray(1, dtype=np.int32),
            checkpoint_path=np.asarray(str(checkpoint_path)),
            test_json=np.asarray(str(Path(test_json).expanduser().resolve())),
            test_json_sha256=np.asarray(_file_sha256(test_json)),
            sample_ids=np.asarray(payload["sample_ids"], dtype=str),
            family_ids=np.asarray(payload["family_ids"], dtype=np.int64),
            is_hard_negative=np.asarray(
                payload["is_hard_negative"], dtype=np.bool_,
            ),
            # float32 preserves the exact tensor precision used by evaluation.
            z_p=np.asarray(payload["z_p"], dtype=np.float32),
        )
    os.replace(temporary_path, output_path)
    logger.info("Pragmatic embeddings saved to %s", output_path)
    return output_path


def _add_detailed_analysis(
    results: dict[str, Any],
    cfg: DictConfig,
    n_bootstrap: int,
    bootstrap_seed: int,
    inference_source: str,
) -> dict[str, Any]:
    current_test_path = Path(cfg.data.test_json).expanduser().resolve()
    current_test_sha256 = _file_sha256(current_test_path)
    cached_metadata = results.get("evaluation_metadata") or {}
    cached_test_json = cached_metadata.get("test_json")
    cached_test_sha256 = cached_metadata.get("test_json_sha256")
    if (
        cached_test_json
        and Path(cached_test_json).expanduser().resolve() != current_test_path
    ):
        raise ValueError(
            "Cached predictions were produced for a different test_json: "
            f"{cached_test_json} != {current_test_path}. Use a distinct "
            "evaluation.output_dir or set evaluation.force=true."
        )
    if cached_test_sha256 and cached_test_sha256 != current_test_sha256:
        raise ValueError(
            "Configured test_json content changed after cached inference. "
            "Set evaluation.force=true to rerun the model."
        )
    per_sample = results.get("per_sample", [])
    if not per_sample:
        raise ValueError(
            "evaluation_results.json has no per_sample data; rerun once with "
            "evaluation.force=true to create a reusable cache"
        )
    require_e_id = bool(cfg.data.get("require_e_id", False))
    rank_hard_negative_kinds = enabled_hard_negative_rank_kinds(cfg.loss.ranking)
    hard_negative_statuses = tuple(
        cfg.data.get("hard_negatives", {}).get("statuses", ["accepted"])
    )
    logger.info(
        "Validating cached predictions against %s (require_e_id=%s)...",
        cfg.data.test_json,
        require_e_id,
    )
    per_sample = enrich_per_sample_metadata(
        per_sample, cfg.data.test_json,
        require_e_id=require_e_id,
        hard_negative_kinds=rank_hard_negative_kinds,
        hard_negative_statuses=hard_negative_statuses,
    )
    results["per_sample"] = per_sample
    rank_samples = [
        sample
        for sample in per_sample
        if not sample.get("is_hard_negative", False)
        or (
            str(sample.get("hard_negative_kind") or "").upper()
            in rank_hard_negative_kinds
            and sample.get("implicit_label") in {0, 1}
        )
    ]
    logger.info(
        "Computing detailed analysis and %d-sample family bootstrap...",
        n_bootstrap,
    )
    results["detailed_analysis"] = compute_detailed_analysis(
        per_sample=rank_samples,
        score_key="s_imp",
        margin_imp=float(cfg.loss.ranking.margin_imp),
        margin_inter=float(cfg.loss.ranking.margin_inter),
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )
    # Cached files may contain ranking metrics produced by the former HN grid
    # protocol. Always refresh every score-only ranking field from per_sample so
    # cached and fresh evaluation use the same paired-intra protocol.
    def refresh_ranking_fields(
        destination: dict[str, Any], ranking: dict[str, Any]
    ) -> None:
        intra = ranking["intra_family"]
        inter = ranking["inter_family"]
        intra_total = int(intra["count"])
        inter_total = int(inter["count"])
        intra_accuracy = intra.get("accuracy")
        inter_accuracy = inter.get("accuracy")
        intra_value = float(intra_accuracy) if intra_accuracy is not None else 0.0
        inter_value = float(inter_accuracy) if inter_accuracy is not None else 0.0
        intra_correct = round(intra_value * intra_total)
        inter_correct = round(inter_value * inter_total)
        destination.update({
            "intra_family_accuracy": intra_value,
            "inter_family_accuracy": inter_value,
            "implicitness_accuracy": (
                (intra_correct + inter_correct)
                / max(intra_total + inter_total, 1)
            ),
            "balanced_implicitness_accuracy": (
                (intra_value + inter_value) / 2.0
            ),
            "intra_pairs": intra_total,
            "inter_pairs": inter_total,
            "hard_negative_ranking": ranking["hard_negatives"],
        })

    overall_ranking = results["detailed_analysis"]["overall"]["ranking"]
    if isinstance(results.get("learnable_score"), dict):
        refresh_ranking_fields(results["learnable_score"], overall_ranking)
    if isinstance(results.get("cosine_score"), dict):
        refresh_ranking_fields(results["cosine_score"], overall_ranking)
    for dataset, analysis in results["detailed_analysis"]["per_dataset"].items():
        destination = results.get("per_dataset", {}).get(dataset)
        if isinstance(destination, dict):
            refresh_ranking_fields(destination, analysis["ranking"])
    # Compute per-label metrics (H-VLI by hate type, FHM by gold_hate, Memotion by sarcasm)
    results["per_label"] = compute_per_label_metrics(
        [sample for sample in per_sample if not sample.get("is_hard_negative", False)],
        score_key="s_imp",
    )
    results["evaluation_metadata"] = {
        "test_json": str(current_test_path),
        "test_json_sha256": current_test_sha256,
        "score_mode": str(cfg.model.score_mode),
        "inference_source": inference_source,
        "bootstrap_samples": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "hard_negative_rank_kinds": sorted(rank_hard_negative_kinds),
        "hard_negative_rank_protocol": "source_paired_intra_v2",
    }
    return results


def _log_detailed_summary(detailed: dict[str, Any]) -> None:
    overall = detailed["overall"]
    logger.info("\nDetailed score analysis")
    logger.info("  implicit-explicit mean gap: %.4f", overall["implicit_explicit_mean_gap"])
    for name, contrast in overall["paired_type_contrasts"].items():
        if contrast.get("count", 0):
            ci = contrast["mean_95_bootstrap_ci"]
            logger.info(
                "  %s: n=%d, mean=%.4f, 95%% bootstrap CI=[%.4f, %.4f], P(>0)=%.4f",
                name,
                contrast["count"],
                contrast["mean"],
                ci[0],
                ci[1],
                contrast["fraction_positive"],
            )
    logger.info("  Per-dataset balanced rank accuracy:")
    for dataset, analysis in detailed["per_dataset"].items():
        logger.info(
            "    %s: n=%d, families=%d, balanced_acc=%s",
            dataset,
            analysis["num_samples"],
            analysis["num_families"],
            f"{analysis['ranking']['balanced_accuracy']:.4f}"
            if analysis["ranking"]["balanced_accuracy"] is not None else "N/A",
        )


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    """Main evaluation entry point."""
    evaluation_options = cfg.get("evaluation", {})
    force = bool(evaluation_options.get("force", False))
    n_bootstrap = int(evaluation_options.get("bootstrap_samples", 5000))
    bootstrap_seed = int(evaluation_options.get("bootstrap_seed", 42))
    runtime_test_json = evaluation_options.get("test_json", None)
    runtime_output_dir = evaluation_options.get("output_dir", None)
    runtime_image_root = cfg.get("data", {}).get("image_root", None)
    inference_batch_size = int(evaluation_options.get("batch_size", 64))
    if inference_batch_size < 1:
        raise ValueError("evaluation.batch_size must be at least 1")
    mixed_precision = bool(evaluation_options.get("mixed_precision", True))
    amp_dtype = str(evaluation_options.get("amp_dtype", "float16"))
    runtime_num_workers = evaluation_options.get("num_workers", None)
    prefetch_factor = int(evaluation_options.get("prefetch_factor", 2))
    if prefetch_factor < 1:
        raise ValueError("evaluation.prefetch_factor must be at least 1")
    # Backward compatibility for the temporary environment-variable override;
    # the explicit Hydra option takes precedence.
    runtime_test_json = runtime_test_json or os.environ.get("EVAL_TEST_JSON")

    checkpoint_path = cfg.get("checkpoint", {}).get("resume", None)
    if not checkpoint_path:
        raise ValueError(
            "Evaluation requires a trained checkpoint. Use checkpoint.resume=/path/to/checkpoint.pt"
        )
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()

    # Loading the small saved config is still required to recover test_json and
    # the exact margins, but no processor/model/checkpoint tensors are loaded on
    # the cache path.
    cfg = load_checkpoint_config(checkpoint_path)
    # Paper configs persist their canonical result directory beside the
    # checkpoint config. A command-line evaluation.output_dir still wins.
    if runtime_output_dir is None:
        runtime_output_dir = cfg.get("evaluation", {}).get("output_dir", None)
    test_json, results_dir = _resolve_evaluation_paths(
        checkpoint_path=checkpoint_path,
        saved_test_json=cfg.data.test_json,
        test_json_override=runtime_test_json,
        output_dir_override=runtime_output_dir,
    )
    cfg.data.test_json = str(test_json)
    results_path = results_dir / "evaluation_results.json"
    logger.info("Loaded saved config: %s", checkpoint_path.parent / "config.yaml")
    logger.info("Evaluation dataset: %s", test_json)
    logger.info("Results directory: %s", results_dir)

    if results_path.is_file() and not force:
        logger.info("Using cached per-sample inference from %s", results_path)
        with open(results_path, "r", encoding="utf-8") as handle:
            results = json.load(handle)
        results = _add_detailed_analysis(
            results,
            cfg,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            inference_source="cached evaluation_results.json",
        )
        _write_results(results, results_dir)
        registry_path = update_experiment_registry(cfg, results, results_dir)
        if registry_path:
            logger.info("Experiment registry updated: %s", registry_path)
        _log_detailed_summary(results["detailed_analysis"])
        logger.info("No model or dataset inference was run. Set evaluation.force=true to rerun.")
        return

    if force:
        logger.info("evaluation.force=true: ignoring any cached evaluation_results.json")
    logger.info(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # The backbone owns the matching processor; reuse it instead of loading the
    # same Hugging Face processor/tokenizer a second time.
    model = build_model(cfg)
    processor = model.backbone.processor
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_backbone = checkpoint.get("backbone_model_name")
    if checkpoint_backbone and checkpoint_backbone != cfg.backbone.model_name:
        raise ValueError(
            f"Checkpoint backbone {checkpoint_backbone!r} does not match config "
            f"backbone {cfg.backbone.model_name!r}"
        )
    load_trainable_state_dict(model, checkpoint_model_state(checkpoint))
    logger.info(f"Loaded checkpoint: {checkpoint_path}")

    model = model.to(device)
    qformer_tokenizer = model.backbone.qformer_tokenizer

    # Build test dataset
    test_json = cfg.data.test_json
    rank_hard_negative_kinds = enabled_hard_negative_rank_kinds(cfg.loss.ranking)
    hard_negative_statuses = tuple(
        cfg.data.get("hard_negatives", {}).get("statuses", ["accepted"])
    )
    test_dataset = SemanticFamilyDataset(
        json_path=test_json,
        processor=processor,
        max_text_length=cfg.data.max_text_length,
        qformer_tokenizer=qformer_tokenizer,
        require_e_id=bool(cfg.data.get("require_e_id", False)),
        include_hard_negatives=bool(rank_hard_negative_kinds),
        hard_negative_statuses=hard_negative_statuses,
        hard_negative_kinds=tuple(sorted(rank_hard_negative_kinds)),
        require_hard_negative_implicit_label=True,
        image_root=runtime_image_root or cfg.data.get("image_root", None),
    )

    # Score-only inference is sample-independent. A plain sample batch avoids
    # the training sampler's family/loss-group limits; family-aware rank and
    # pragmatic metrics are computed globally after all predictions are joined.
    inference_num_workers = int(
        cfg.data.num_workers
        if runtime_num_workers is None
        else runtime_num_workers
    )
    if inference_num_workers < 0:
        raise ValueError("evaluation.num_workers must be non-negative")
    collator = FamilyAwareCollator(
        pad_token_id=processor.tokenizer.pad_token_id or 0,
        build_negative_mask=False,
    )
    loader_options: dict[str, Any] = {
        "dataset": test_dataset,
        "batch_size": inference_batch_size,
        "shuffle": False,
        "drop_last": False,
        "collate_fn": collator,
        "num_workers": inference_num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": inference_num_workers > 0,
    }
    if inference_num_workers > 0:
        loader_options["prefetch_factor"] = prefetch_factor
    test_loader = DataLoader(**loader_options)
    logger.info(
        "Inference loader: sample_batch_size=%d, num_workers=%d, "
        "prefetch_factor=%s, mixed_precision=%s, amp_dtype=%s",
        inference_batch_size,
        inference_num_workers,
        prefetch_factor if inference_num_workers > 0 else "disabled",
        mixed_precision and device.type == "cuda",
        amp_dtype,
    )

    # Standard evaluation (learnable score)
    logger.info("\n" + "="*60)
    logger.info("Evaluation with Primary Score (%s)", model.scorer.score_mode)
    logger.info("="*60)
    metrics_learnable = evaluate(
        model,
        test_loader,
        device,
        use_cosine=False,
        rank_hard_negative_kinds=rank_hard_negative_kinds,
        margin_imp=float(cfg.loss.ranking.margin_imp),
        margin_inter=float(cfg.loss.ranking.margin_inter),
        mixed_precision=mixed_precision,
        amp_dtype=amp_dtype,
        configured_batch_size=inference_batch_size,
    )
    pragmatic_embeddings = metrics_learnable.pop("_pragmatic_embeddings")

    # Log overall metrics
    for k, v in metrics_learnable.items():
        if k not in ("per_sample", "per_dataset", "per_label"):
            logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Log per-dataset metrics
    per_dataset = metrics_learnable.get("per_dataset", {})
    if per_dataset:
        logger.info("\n  Per-dataset metrics:")
        for ds_name, ds_metrics in per_dataset.items():
            logger.info(f"    {ds_name}:")
            for k, v in ds_metrics.items():
                logger.info(f"      {k}: {v:.4f}" if isinstance(v, float) else f"      {k}: {v}")

    # Log per-label metrics
    per_label = metrics_learnable.get("per_label", {})
    if per_label:
        logger.info("\n  Per-label metrics:")
        for ds_name, label_metrics in per_label.items():
            logger.info(f"    {ds_name}:")
            for label, label_data in label_metrics.items():
                logger.info(f"      {label}: {label_data}")

    # W_t is trained only in cosine mode. Reporting it as an ablation for a
    # learnable-score checkpoint would otherwise evaluate an untrained map.
    metrics_cosine = None
    if model.scorer.score_mode == "cosine":
        metrics_cosine = metrics_learnable
    else:
        logger.info("Skipping cosine ablation: this checkpoint did not train W_t")

    # Optional descriptive HN score analysis. Rank correctness itself is
    # already reported above and in detailed_analysis.ranking.hard_negatives.
    logger.info("\n" + "="*60)
    logger.info("Counterfactual Evaluation")
    logger.info("="*60)
    if any(sample.get("is_hard_negative", False) for sample in test_dataset.samples):
        metrics_cf = evaluate_counterfactuals(
            metrics_learnable.get("per_sample", [])
        )
    else:
        logger.info("Skipped: no configured hard-negative rank members were loaded")
        metrics_cf = {
            "num_counterfactuals": 0,
            "mean_score_diff": 0.0,
            "std_score_diff": 0.0,
        }
    for k, v in metrics_cf.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    results = {
        "checkpoint_path": str(checkpoint_path),
        "learnable_score": {k: v for k, v in metrics_learnable.items() if k not in ("per_sample", "per_dataset", "per_label")},
        "cosine_score": (
            {k: v for k, v in metrics_cosine.items() if k not in ("per_sample", "per_dataset", "per_label")}
            if metrics_cosine is not None else None
        ),
        "counterfactual": metrics_cf,
        "per_sample": metrics_learnable.get("per_sample", []),
        "per_dataset": metrics_learnable.get("per_dataset", {}),
        "per_label": metrics_learnable.get("per_label", {}),
    }
    results = _add_detailed_analysis(
        results,
        cfg,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        inference_source="fresh model inference",
    )
    _write_results(results, results_dir)
    _write_pragmatic_embeddings(
        pragmatic_embeddings,
        results_dir=results_dir,
        checkpoint_path=checkpoint_path,
        test_json=test_json,
    )
    registry_path = update_experiment_registry(cfg, results, results_dir)
    if registry_path:
        logger.info("Experiment registry updated: %s", registry_path)
    _log_detailed_summary(results["detailed_analysis"])


if __name__ == "__main__":
    main()
