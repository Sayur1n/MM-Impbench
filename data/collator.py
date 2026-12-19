"""Family-aware collator for batching samples with masks.

Builds:
    - Standard batch tensors (pixel_values, input_ids, attention_mask)
    - family_ids: [B] integer family IDs
    - implicit_labels: [B] binary labels
    - sample_types: [B] type IDs (0-3)
    - negative_mask: [B, B] boolean mask for contrastive loss
    - is_hard_negative: [B] role mask for flattened THN/VHN members
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from .negative_mask import NegativeMaskBuilder


class FamilyAwareCollator:
    """Collates samples into family-aware batches.

    Handles:
        - Stacking image/text tensors
        - Building family-based positive/negative masks
        - Preserving flattened THN/VHN ownership and role metadata
    """

    def __init__(
        self,
        pad_token_id: int = 0,
        mask_builder: NegativeMaskBuilder | None = None,
        families_per_loss_group: int | None = None,
        build_negative_mask: bool = True,
    ):
        """
        Args:
            pad_token_id: token ID for padding (default 0)
            mask_builder: NegativeMaskBuilder instance for building masks.
                If None, uses simple family-based mask.
            families_per_loss_group: number of distinct contiguous families
                allowed to interact in one logical loss group. If None, the
                whole physical batch is one group (legacy/evaluation behavior).
            build_negative_mask: disable during score-only inference to avoid
                constructing an unused O(B^2) matrix.
        """
        self.pad_token_id = pad_token_id
        self.mask_builder = mask_builder or NegativeMaskBuilder(mode="family")
        self.families_per_loss_group = families_per_loss_group
        self.build_negative_mask = bool(build_negative_mask)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Args:
            samples: list of sample dicts from ImplicitDataset

        Returns:
            Batch dict with all tensors and masks
        """
        batch_size = len(samples)

        # BLIP images are fixed [C,H,W] tensors. Qwen3-VL emits a variable
        # number of flattened visual patches per image, accompanied by a grid.
        is_qwen3_vl = "image_grid_thw" in samples[0]
        if is_qwen3_vl:
            if not all("image_grid_thw" in sample for sample in samples):
                raise ValueError("image_grid_thw must be present for every sample or none")
            pixel_values = torch.cat([s["pixel_values"] for s in samples], dim=0)
        else:
            pixel_values = torch.stack([s["pixel_values"] for s in samples])
        if is_qwen3_vl:
            qformer_input_ids = pad_sequence(
                [s["qformer_input_ids"] for s in samples],
                batch_first=True,
                padding_value=int(self.pad_token_id),
            )
            qformer_attention_mask = pad_sequence(
                [s["qformer_attention_mask"] for s in samples],
                batch_first=True,
                padding_value=0,
            )
        else:
            qformer_input_ids = torch.stack([s["qformer_input_ids"] for s in samples])
            qformer_attention_mask = torch.stack([s["qformer_attention_mask"] for s in samples])

        # Stack metadata
        family_ids = torch.tensor([s["family_id"] for s in samples], dtype=torch.long)
        sampler_group_ids = [s.get("loss_group_id") for s in samples]
        if any(group_id is not None for group_id in sampler_group_ids):
            if not all(group_id is not None for group_id in sampler_group_ids):
                raise ValueError("loss_group_id must be present for every sample or none")
            loss_group_ids = torch.tensor(sampler_group_ids, dtype=torch.long)
        else:
            loss_group_ids = self._build_loss_group_ids(family_ids)
        implicit_labels = torch.tensor(
            [s["implicit_label"] for s in samples], dtype=torch.long
        )
        sample_types = torch.tensor([s["sample_type"] for s in samples], dtype=torch.long)
        sample_ids = [s["sample_id"] for s in samples]
        source_datasets = [s.get("source_dataset", "unknown") for s in samples]
        metadata_list = [s.get("metadata", {}) for s in samples]

        # Extract texts for BERT-based mask
        texts = [s.get("text", "") for s in samples]
        model_texts = [s.get("model_text", s.get("text", "")) for s in samples]
        augmentation_styles = [tuple(s.get("augmentation_styles", ())) for s in samples]
        style_rewrites = [s.get("style_rewrite", "") for s in samples]
        is_hard_negative = torch.tensor(
            [bool(s.get("is_hard_negative", False)) for s in samples],
            dtype=torch.bool,
        )
        hard_negative_kinds = [s.get("hard_negative_kind", "") for s in samples]
        hard_negative_source_types = [
            s.get("hard_negative_source_type", "") for s in samples
        ]
        family_origins = [s.get("family_origin", "implicit") for s in samples]

        # Build the global negative mask from regular members only. This is
        # important for BERT mode too: THN/VHN text must not indirectly change
        # whether two ordinary families are considered confirmed negatives.
        negative_mask = None
        if self.build_negative_mask:
            regular_indices = torch.where(~is_hard_negative)[0]
            negative_mask = torch.zeros((batch_size, batch_size), dtype=torch.bool)
            if regular_indices.numel() > 0:
                regular_negative_mask = self.mask_builder.build_mask(
                    family_ids=family_ids[regular_indices],
                    texts=[texts[index] for index in regular_indices.tolist()],
                    sample_types=sample_types[regular_indices].tolist(),
                )
                negative_mask[
                    regular_indices.unsqueeze(1), regular_indices.unsqueeze(0)
                ] = regular_negative_mask

        batch = {
            "pixel_values": pixel_values,
            "qformer_input_ids": qformer_input_ids,
            "qformer_attention_mask": qformer_attention_mask,
            "family_ids": family_ids,
            "loss_group_ids": loss_group_ids,
            "implicit_labels": implicit_labels,
            "sample_types": sample_types,
            "sample_ids": sample_ids,
            "source_datasets": source_datasets,
            "metadata_list": metadata_list,
            "model_texts": model_texts,
            "augmentation_styles": augmentation_styles,
            "style_rewrites": style_rewrites,
            "is_hard_negative": is_hard_negative,
            "hard_negative_kinds": hard_negative_kinds,
            "hard_negative_source_types": hard_negative_source_types,
            "family_origins": family_origins,
            "has_hard_negatives": bool(is_hard_negative.any()),
        }
        if is_qwen3_vl:
            pad_id = int(self.pad_token_id)
            batch.update({
                "image_grid_thw": torch.stack(
                    [s["image_grid_thw"] for s in samples]
                ),
                "joint_input_ids": pad_sequence(
                    [s["joint_input_ids"] for s in samples],
                    batch_first=True,
                    padding_value=pad_id,
                ),
                "joint_attention_mask": pad_sequence(
                    [s["joint_attention_mask"] for s in samples],
                    batch_first=True,
                    padding_value=0,
                ),
                "mm_token_type_ids": pad_sequence(
                    [s["mm_token_type_ids"] for s in samples],
                    batch_first=True,
                    padding_value=0,
                ),
            })
            if "image_only_input_ids" in samples[0]:
                if not all("image_only_input_ids" in sample for sample in samples):
                    raise ValueError(
                        "image_only_input_ids must be present for every sample or none"
                    )
                batch.update({
                    "image_only_input_ids": pad_sequence(
                        [s["image_only_input_ids"] for s in samples],
                        batch_first=True,
                        padding_value=pad_id,
                    ),
                    "image_only_attention_mask": pad_sequence(
                        [s["image_only_attention_mask"] for s in samples],
                        batch_first=True,
                        padding_value=0,
                    ),
                    "image_only_mm_token_type_ids": pad_sequence(
                        [s["image_only_mm_token_type_ids"] for s in samples],
                        batch_first=True,
                        padding_value=0,
                    ),
                })
        if negative_mask is not None:
            batch["negative_mask"] = negative_mask

        has_teacher = any("teacher_input_ids" in s for s in samples)
        if has_teacher:
            if not all("teacher_input_ids" in s for s in samples):
                raise ValueError("Teacher tensors must be present for every sample in a batch")
            if is_qwen3_vl:
                batch.update({
                    "teacher_input_ids": pad_sequence(
                        [s["teacher_input_ids"] for s in samples],
                        batch_first=True,
                        padding_value=int(self.pad_token_id),
                    ),
                    "teacher_attention_mask": pad_sequence(
                        [s["teacher_attention_mask"] for s in samples],
                        batch_first=True,
                        padding_value=0,
                    ),
                })
            else:
                batch.update({
                    "teacher_input_ids": torch.stack(
                        [s["teacher_input_ids"] for s in samples]
                    ),
                    "teacher_attention_mask": torch.stack(
                        [s["teacher_attention_mask"] for s in samples]
                    ),
                })

        return batch

    def _build_loss_group_ids(self, family_ids: torch.Tensor) -> torch.Tensor:
        """Assign each family to a logical group in first-seen order."""
        if self.families_per_loss_group is None:
            return torch.zeros_like(family_ids)
        if self.families_per_loss_group < 2:
            raise ValueError("families_per_loss_group must be at least 2")

        family_to_group: dict[int, int] = {}
        for family_id in family_ids.tolist():
            if family_id not in family_to_group:
                family_ordinal = len(family_to_group)
                family_to_group[family_id] = (
                    family_ordinal // self.families_per_loss_group
                )
        return torch.tensor(
            [family_to_group[family_id] for family_id in family_ids.tolist()],
            dtype=torch.long,
        )
