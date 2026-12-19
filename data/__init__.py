"""Data module for MM-ImpScore training and evaluation."""

from .dataset import ImplicitDataset
from .dataset_v3 import V3ImplicitDataset, accepted_v3_anchor
from .sampler import (
    DistributedFamilyBatchSampler,
    FamilyAwareBatchSampler,
    FamilyBatchLayout,
    SourceBalancedFamilyBatchSampler,
    resolve_family_batch_layout,
)
from .collator import FamilyAwareCollator
from .negative_mask import NegativeMaskBuilder
from .text_augmentation import (
    SUPPORTED_STYLES,
    TextAugmentationResult,
    TextAugmenter,
)

# Public alias for the paper's semantic-family dataset (strict anchor policy).
SemanticFamilyDataset = V3ImplicitDataset

__all__ = [
    "ImplicitDataset",
    "V3ImplicitDataset",
    "SemanticFamilyDataset",
    "accepted_v3_anchor",
    "DistributedFamilyBatchSampler",
    "FamilyAwareBatchSampler",
    "FamilyBatchLayout",
    "SourceBalancedFamilyBatchSampler",
    "resolve_family_batch_layout",
    "FamilyAwareCollator",
    "NegativeMaskBuilder",
    "SUPPORTED_STYLES",
    "TextAugmentationResult",
    "TextAugmenter",
]
