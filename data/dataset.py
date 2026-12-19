"""Dataset for multimodal implicitness scoring.

Supports family-based JSON data format:
[
    {
        "family_id": 1,
        "source_dataset": "H-VLI",
        "image_path": "/absolute/path/to/image.jpeg",
        "explicitation": "...",
        "target_group": "...",
        "implicit_type": "I-D",
        "members": [
            {"type": "I-D", "text": "...", "implicit": 1},
            {"type": "E-D", "text": "...", "implicit": 0},
            {"type": "E-ID", "text": "...", "implicit": 0},
            {"type": "I-ID", "text": "...", "implicit": 1}
        ],
        "hard_negative": {  # optional
            "image_path": "/absolute/path/to/hn_image.jpeg",
            "members": [...]
        }
    },
    ...
]
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)
from typing import Any, Optional, Sequence

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from transformers import Blip2Processor, BertTokenizer

from .text_augmentation import TextAugmenter

# Allow loading truncated images (browsers can handle them, so can we)
ImageFile.LOAD_TRUNCATED_IMAGES = True


# Type mapping
TYPE_TO_ID = {
    "E-ID": 0,
    "E-D": 1,
    "I-ID": 2,
    "I-D": 3,
    "THN": 4,
    "VHN": 5,
}
ID_TO_TYPE = {v: k for k, v in TYPE_TO_ID.items()}
_REGULAR_MEMBER_TYPES = frozenset({"E-ID", "E-D", "I-ID", "I-D"})
_HARD_NEGATIVE_TYPES = frozenset({"THN", "VHN"})
_TRAINABLE_STATUS = frozenset({"", "accepted"})


def _load_family_records(json_path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON array/object or the builder's one-family-per-line JSONL."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.casefold() == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("families"), list):
        return payload["families"]
    raise ValueError(f"Expected a family list in {path}")


def _normalize_family(family: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize historical training JSON and the builder export."""
    if "family_id" not in family:
        raise ValueError("Family record is missing family_id")
    image_path = family.get("image_path") or family.get("image")
    if not image_path:
        raise ValueError(f"Family {family['family_id']} is missing image/image_path")

    members = []
    seen_types = set()
    for member in family.get("members", []):
        member_type = str(member.get("type") or "")
        status = str(member.get("status") or "").casefold()
        text = str(member.get("text") or "").strip()
        if (
            member_type not in _REGULAR_MEMBER_TYPES
            or member_type in seen_types
            or status not in _TRAINABLE_STATUS
            or not text
        ):
            continue
        seen_types.add(member_type)
        members.append({
            **member,
            "type": member_type,
            "text": text,
            "implicit": int(member.get("implicit", member_type.startswith("I-"))),
        })
    if not members:
        logger.warning("Skipping family %s without accepted regular members", family["family_id"])
        return None

    source = family.get("source") or {}
    return {
        **family,
        "image_path": image_path,
        "source_dataset": family.get("source_dataset") or source.get("dataset") or "unknown",
        "family_origin": family.get("family_origin") or "implicit",
        "members": members,
    }


def load_normalized_family_records(json_path: str | Path) -> list[dict[str, Any]]:
    """Load families with exactly the same normalization used by the Dataset."""
    return [
        normalized
        for family in _load_family_records(json_path)
        if (normalized := _normalize_family(family)) is not None
    ]


def accepted_e_id_text(family: dict[str, Any]) -> str | None:
    """Return the normalized accepted E-ID text, if the family has one."""
    return next(
        (
            str(member.get("text") or "").strip()
            for member in family.get("members", [])
            if member.get("type") == "E-ID"
            and str(member.get("text") or "").strip()
        ),
        None,
    )


def teacher_anchor_text(family: dict[str, Any]) -> str | None:
    """Prefer the dedicated teacher anchor; support older E-ID-only exports."""
    anchor = str(family.get("anchor") or "").strip()
    anchor_status = str(family.get("anchor_status") or family.get("anchor_review_status") or "").casefold()
    if anchor and anchor_status in {"", "accepted"}:
        return anchor
    if anchor_status in {"pending", "rejected"}:
        return None
    return accepted_e_id_text(family)


def _accepted_style_variants(
    family: dict[str, Any],
) -> dict[str, tuple[dict[str, str], ...]]:
    """Group accepted, meaning-preserving style rewrites by source member."""
    grouped: dict[str, list[dict[str, str]]] = {}
    seen = set()
    for rewrite in family.get("style_rewrites") or []:
        source_type = str(
            rewrite.get("source_member_type") or rewrite.get("source_kind") or ""
        )
        status = str(rewrite.get("status") or "").casefold()
        style = str(rewrite.get("style") or "").strip()
        text = str(rewrite.get("text") or "").strip()
        key = (source_type, style, text)
        if (
            source_type not in _REGULAR_MEMBER_TYPES
            or status not in _TRAINABLE_STATUS
            or not style
            or not text
            or key in seen
        ):
            continue
        seen.add(key)
        grouped.setdefault(source_type, []).append({"style": style, "text": text})
    return {member_type: tuple(variants) for member_type, variants in grouped.items()}


def _accepted_hard_negatives(
    family: dict[str, Any],
    accepted_statuses: set[str],
) -> tuple[dict[str, Any], ...]:
    """Return at most one accepted THN and one accepted VHN/counterfactual per family."""
    records = family.get("hard_negatives")
    if records is None:
        counterfactual = family.get("counterfactual")
        if counterfactual is None:
            records = []
        elif isinstance(counterfactual, dict):
            records = [{**counterfactual, "kind": str(counterfactual.get("kind") or "VHN")}]
        else:
            records = [
                {**item, "kind": str(item.get("kind") or "VHN")}
                for item in counterfactual
            ]
    elif isinstance(records, dict):
        records = [records]
    selected: dict[str, dict[str, Any]] = {}
    for hard_negative in records:
        kind = str(hard_negative.get("kind") or "VHN").upper()
        status = str(hard_negative.get("status") or "").casefold()
        if kind not in _HARD_NEGATIVE_TYPES or kind in selected:
            continue
        if accepted_statuses and status and status not in accepted_statuses:
            continue
        selected[kind] = {**hard_negative, "kind": kind}
    return tuple(selected[kind] for kind in ("THN", "VHN") if kind in selected)


def _hard_negative_implicit_label(hard_negative: dict[str, Any]) -> int:
    """Map exported HN metadata to the numeric training label.

    Missing/unrecognised labels remain unresolved (-1), regardless of HN kind,
    and therefore cannot enter rank supervision.
    """
    value = hard_negative.get("implicit_label")
    normalized = str(value if value is not None else "").strip().casefold()
    if normalized in {"e", "explicit", "0", "false"}:
        return 0
    if normalized in {"i", "implicit", "1", "true"}:
        return 1
    return -1


class ImplicitDataset(Dataset):
    """Dataset for multimodal implicitness scoring.

    Each sample is a family with multiple members. The dataset returns
    individual members with their family context.

    Each returned item contains:
        - pixel_values: preprocessed image tensor
        - input_ids: tokenized text
        - attention_mask: text attention mask
        - family_id: integer family ID
        - implicit_label: 0 (explicit) or 1 (implicit)
        - sample_type: 0-3 for E-ID/E-D/I-ID/I-D
        - sample_id: string identifier (family_id + type)
        - source_dataset: which dataset this family comes from
    """

    def __init__(
        self,
        json_path: str | Path,
        processor: Blip2Processor,
        max_text_length: int = 128,
        family_to_id: dict[int, int] | None = None,
        qformer_tokenizer: BertTokenizer | None = None,
        include_teacher: bool = False,
        require_e_id: bool = False,
        text_augmenter: TextAugmenter | None = None,
        style_rewrite_probability: float = 0.0,
        include_hard_negatives: bool = False,
        hard_negative_statuses: Sequence[str] = ("accepted",),
        hard_negative_kinds: Sequence[str] = ("THN", "VHN"),
        require_hard_negative_implicit_label: bool = False,
        image_root: str | Path | None = None,
    ):
        """
        Args:
            json_path: path to family-based JSON file
            processor: BLIP-2 processor for image preprocessing
            max_text_length: max token length for text
            family_to_id: mapping from family_id to integer index.
                If None, built automatically from data.
            qformer_tokenizer: BERT tokenizer for Q-Former text input.
                If None, loads bert-base-uncased.
            include_teacher: whether to tokenize the family's dedicated anchor
                (falling back to accepted E-ID for older exports).
            require_e_id: keep only families with a non-empty accepted E-ID
                member. Enable this for every supervision mode when comparing
                contrastive and teacher runs on an identical family subset.
            text_augmenter: optional training-only augmenter for the member text.
                It never changes the stored clean text or teacher target.
            style_rewrite_probability: probability of replacing a regular
                member's text with one accepted curated style rewrite. Set to
                zero for validation/test.
            include_hard_negatives: flatten accepted THN/VHN records as
                owner-family samples. Their supervision role and optional
                implicitness label are carried separately.
            hard_negative_statuses: accepted hard-negative record statuses.
            hard_negative_kinds: HN kinds to flatten. This permits val/test to
                load only kinds enabled for ranking.
            require_hard_negative_implicit_label: skip HNs whose label cannot
                be parsed as 0/1. Enable for rank-only val/test loading.
        """
        super().__init__()
        self.processor = processor
        self.max_text_length = max_text_length
        self.include_teacher = include_teacher
        self.require_e_id = bool(require_e_id)
        self.text_augmenter = text_augmenter
        self.style_rewrite_probability = float(style_rewrite_probability)
        if not 0.0 <= self.style_rewrite_probability <= 1.0:
            raise ValueError("style_rewrite_probability must be in [0, 1]")
        self.include_hard_negatives = bool(include_hard_negatives)
        self.hard_negative_statuses = {
            str(status).casefold() for status in hard_negative_statuses
        }
        self.hard_negative_kinds = {
            str(kind).upper() for kind in hard_negative_kinds
        }
        self.require_hard_negative_implicit_label = bool(
            require_hard_negative_implicit_label
        )
        self.image_root = Path(image_root).expanduser() if image_root else None
        unknown_hard_negative_kinds = self.hard_negative_kinds - _HARD_NEGATIVE_TYPES
        if unknown_hard_negative_kinds:
            raise ValueError(
                "Unsupported hard-negative kinds: "
                f"{sorted(unknown_hard_negative_kinds)}"
            )

        # Q-Former uses BERT tokenizer (vocab_size=30522)
        if qformer_tokenizer is None:
            self.qformer_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        else:
            self.qformer_tokenizer = qformer_tokenizer

        # Load both the historical JSON array and the builder's JSONL export,
        # then normalize field names and derive labels from the four member
        # types when the new export does not materialize ``implicit``.
        self.families = load_normalized_family_records(json_path)

        # Teacher modes prefer the family's dedicated semantic anchor. Older
        # exports remain compatible through an accepted E-ID fallback.
        self.teacher_text_by_family: dict[Any, str] = {}
        if self.include_teacher or self.require_e_id:
            valid_families = []
            skipped_family_ids = []
            for family in self.families:
                teacher_text = teacher_anchor_text(family)
                if ((self.require_e_id and accepted_e_id_text(family) is None)
                        or (self.include_teacher and teacher_text is None)):
                    skipped_family_ids.append(family["family_id"])
                    continue
                if self.include_teacher:
                    self.teacher_text_by_family[family["family_id"]] = teacher_text
                valid_families.append(family)
            self.families = valid_families
            if skipped_family_ids:
                logger.warning(
                    "Skipped %d families without a non-empty accepted E-ID: %s",
                    len(skipped_family_ids),
                    skipped_family_ids,
                )

        # Build family ID mapping
        if family_to_id is not None:
            # Never mutate another split's mapping as a side effect.
            self.family_to_id = dict(family_to_id)
            # Add any new family IDs not in the provided mapping
            all_family_ids = set(f["family_id"] for f in self.families)
            max_existing = max(family_to_id.values()) if family_to_id else -1
            for fid in sorted(all_family_ids):
                if fid not in self.family_to_id:
                    max_existing += 1
                    self.family_to_id[fid] = max_existing
        else:
            unique_families = sorted(set(f["family_id"] for f in self.families))
            self.family_to_id = {fid: i for i, fid in enumerate(unique_families)}

        # Flatten to individual samples
        self.samples = []
        for family in self.families:
            family_idx = self.family_to_id[family["family_id"]]
            image_path = family["image_path"]
            teacher_text = self.teacher_text_by_family.get(family["family_id"], "")

            # Store metadata for per-dataset analysis
            metadata = family.get("metadata", {})

            style_variants_by_type = _accepted_style_variants(family)
            regular_samples = []
            for member in family["members"]:
                member_type = member["type"]
                sample = {
                    "family_id": family_idx,
                    "family_id_orig": family["family_id"],
                    "family_origin": family.get("family_origin", "implicit"),
                    "image_path": image_path,
                    "text": member["text"],
                    "teacher_text": teacher_text,
                    "type": member_type,
                    "sample_type": TYPE_TO_ID[member_type],
                    "implicit": member["implicit"],
                    "sample_id": f"{family['family_id']}_{member_type}",
                    "source_dataset": family.get("source_dataset", "unknown"),
                    "metadata": metadata,
                    "style_variants": style_variants_by_type.get(member_type, ()),
                    "is_hard_negative": False,
                    "hard_negative_kind": "",
                    "hard_negative_source_type": "",
                }
                regular_samples.append(sample)
                self.samples.append({
                    **sample,
                })

            if self.include_hard_negatives:
                source_type = family.get("source_member_type")
                source_sample = next(
                    (sample for sample in regular_samples if sample["type"] == source_type),
                    regular_samples[0] if regular_samples else None,
                )
                for hard_negative in _accepted_hard_negatives(
                    family, self.hard_negative_statuses
                ):
                    kind = hard_negative["kind"]
                    if kind not in self.hard_negative_kinds:
                        continue
                    hn_implicit_label = _hard_negative_implicit_label(hard_negative)
                    if (
                        self.require_hard_negative_implicit_label
                        and hn_implicit_label not in {0, 1}
                    ):
                        continue
                    hn_text = str(hard_negative.get("text") or "").strip()
                    if not hn_text and kind == "VHN" and source_sample is not None:
                        hn_text = source_sample["text"]
                    hn_image = (
                        hard_negative.get("image")
                        or hard_negative.get("image_path")
                        or image_path
                    )
                    if not hn_text or not hn_image:
                        logger.warning(
                            "Skipping incomplete %s hard negative for family %s",
                            kind,
                            family["family_id"],
                        )
                        continue
                    self.samples.append({
                        "family_id": family_idx,
                        "family_id_orig": family["family_id"],
                        "family_origin": family.get("family_origin", "implicit"),
                        "image_path": hn_image,
                        "text": hn_text,
                        "teacher_text": teacher_text,
                        "type": kind,
                        "sample_type": TYPE_TO_ID[kind],
                        "implicit": hn_implicit_label,
                        "sample_id": f"{family['family_id']}_HN_{kind}",
                        "source_dataset": family.get("source_dataset", "unknown"),
                        "metadata": metadata,
                        "style_variants": (),
                        "is_hard_negative": True,
                        "hard_negative_kind": kind,
                        # Both THN and VHN are paired only with the original
                        # member from which the counterfactual was derived.
                        "hard_negative_source_type": str(source_type or ""),
                        "hard_negative_implicit_label": hard_negative.get(
                            "implicit_label"
                        ),
                    })

        # Build reverse mapping for analysis
        self.id_to_family = {v: k for k, v in self.family_to_id.items()}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int | tuple[int, int]) -> dict[str, Any]:
        loss_group_id = None
        if isinstance(idx, tuple):
            idx, loss_group_id = idx
        sample = self.samples[idx]

        # Load and process image (supports repo-relative paths and optional image_root)
        image_path = Path(sample["image_path"])
        if not image_path.is_absolute() and not image_path.is_file() and self.image_root is not None:
            candidate = self.image_root / image_path
            if candidate.is_file():
                image_path = candidate
        image = Image.open(image_path).convert("RGB")

        # Augmentation affects only the model-facing member text.  Keep the
        # stored clean text for negative-mask semantics and keep the E-ID
        # teacher below completely unperturbed.
        selected_text = sample["text"]
        selected_style = ""
        if (
            not sample["is_hard_negative"]
            and sample["style_variants"]
            and random.random() < self.style_rewrite_probability
        ):
            variant = random.choice(sample["style_variants"])
            selected_text = variant["text"]
            selected_style = variant["style"]

        augmentation = (
            self.text_augmenter(selected_text)
            if self.text_augmenter is not None and not sample["is_hard_negative"]
            else None
        )
        model_text = augmentation.text if augmentation is not None else selected_text
        augmentation_styles = augmentation.styles if augmentation is not None else ()

        # BLIP-2 needs only a fixed image tensor. Unified VLMs additionally
        # need a visual grid and a chat-templated joint image+text sequence.
        is_qwen3_vl = bool(getattr(self.processor, "is_qwen3_vl", False))
        if is_qwen3_vl:
            image_encoding = self.processor.prepare_multimodal_sample(image, model_text)
        else:
            image_encoding = self.processor(images=image, return_tensors="pt")

        # Retrieval BLIP uses its BERT tokenizer. Qwen3-VL-Embedding must use
        # the same system instruction/chat template as its official EOS
        # embedding protocol; plain tokenizer IDs are not equivalent.
        is_qwen3_vl_embedding = bool(
            getattr(self.processor, "is_qwen3_vl_embedding", False)
        )
        if is_qwen3_vl_embedding:
            qformer_encoding = self.processor.prepare_text_sample(model_text)
        else:
            qformer_encoding = self.qformer_tokenizer(
                model_text,
                padding="max_length",
                max_length=self.max_text_length,
                truncation=True,
                return_tensors="pt",
            )

        # Remove batch dimension added by processor
        result = {
            "pixel_values": image_encoding["pixel_values"].squeeze(0),
            "qformer_input_ids": qformer_encoding["input_ids"].squeeze(0),
            "qformer_attention_mask": qformer_encoding["attention_mask"].squeeze(0),
            "family_id": sample["family_id"],
            "implicit_label": sample["implicit"],
            "sample_type": TYPE_TO_ID[sample["type"]],
            "sample_id": sample["sample_id"],
            "source_dataset": sample["source_dataset"],
            "text": sample["text"],  # clean text for masks/analysis
            "model_text": model_text,
            "augmentation_styles": augmentation_styles,
            "style_rewrite": selected_style,
            "is_hard_negative": sample["is_hard_negative"],
            "hard_negative_kind": sample["hard_negative_kind"],
            "hard_negative_source_type": sample.get(
                "hard_negative_source_type", ""
            ),
            "family_origin": sample["family_origin"],
            "metadata": sample.get("metadata", {}),
        }
        if is_qwen3_vl:
            # Qwen visual patches and joint prompt lengths vary. The collator
            # concatenates/pads these fields instead of stacking them.
            result.update({
                "image_grid_thw": image_encoding["image_grid_thw"].squeeze(0),
                "joint_input_ids": image_encoding["joint_input_ids"].squeeze(0),
                "joint_attention_mask": image_encoding[
                    "joint_attention_mask"
                ].squeeze(0),
                "mm_token_type_ids": image_encoding["mm_token_type_ids"].squeeze(0),
            })
            if is_qwen3_vl_embedding:
                result.update({
                    "image_only_input_ids": image_encoding[
                        "image_only_input_ids"
                    ].squeeze(0),
                    "image_only_attention_mask": image_encoding[
                        "image_only_attention_mask"
                    ].squeeze(0),
                    "image_only_mm_token_type_ids": image_encoding[
                        "image_only_mm_token_type_ids"
                    ].squeeze(0),
                })
        if loss_group_id is not None:
            result["loss_group_id"] = int(loss_group_id)

        if self.include_teacher:
            if is_qwen3_vl_embedding:
                teacher_encoding = self.processor.prepare_text_sample(
                    sample["teacher_text"]
                )
            else:
                teacher_encoding = self.qformer_tokenizer(
                    sample["teacher_text"],
                    padding="max_length",
                    max_length=self.max_text_length,
                    truncation=True,
                    return_tensors="pt",
                )
            result.update({
                "teacher_input_ids": teacher_encoding["input_ids"].squeeze(0),
                "teacher_attention_mask": teacher_encoding["attention_mask"].squeeze(0),
            })

        return result

    def get_family_stats(self) -> dict:
        """Return per-family statistics."""
        stats: dict[int, dict] = {}
        for family in self.families:
            fid = family["family_id"]
            if fid not in stats:
                stats[fid] = {
                    "count": 0,
                    "types": [],
                    "implicit_count": 0,
                    "explicit_count": 0,
                }
            for member in family["members"]:
                stats[fid]["count"] += 1
                stats[fid]["types"].append(member["type"])
                if member["implicit"]:
                    stats[fid]["implicit_count"] += 1
                else:
                    stats[fid]["explicit_count"] += 1
        return stats
