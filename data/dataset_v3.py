"""V3-only dataset policy layered on top of the frozen legacy dataset.

V1/V2 continue to import :mod:`data.dataset` directly.  V3 training imports
this module through ``train_v3.py`` so the new anchor contract cannot change
the sample population or teacher targets of historical experiments.
"""

from __future__ import annotations

import logging
from typing import Any

from .dataset import ImplicitDataset

logger = logging.getLogger(__name__)

_ACCEPTED_ANCHOR_STATUSES = frozenset({"", "accepted"})


def accepted_v3_anchor(family: dict[str, Any]) -> str | None:
    """Return a reviewed V3 anchor without falling back to an E-ID member."""
    anchor = str(family.get("anchor") or "").strip()
    status = str(
        family.get("anchor_status")
        or family.get("anchor_review_status")
        or ""
    ).casefold()
    if anchor and status in _ACCEPTED_ANCHOR_STATUSES:
        return anchor
    return None


class V3ImplicitDataset(ImplicitDataset):
    """Legacy-compatible loader with the strict V3 teacher-anchor contract.

    Every V3 supervision mode uses the same anchor-bearing family subset.
    Teacher modes use the dedicated anchor verbatim.  Style rewrites and hard
    negatives retain the legacy loader's data-driven behavior: any number of
    accepted style variants is supported, and a family with no THN/VHN simply
    contributes no hard-negative sample.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        anchor_by_family = {
            family["family_id"]: anchor
            for family in self.families
            if (anchor := accepted_v3_anchor(family)) is not None
        }
        original_family_count = len(self.families)
        self.families = [
            family
            for family in self.families
            if family["family_id"] in anchor_by_family
        ]
        self.samples = [
            sample
            for sample in self.samples
            if sample["family_id_orig"] in anchor_by_family
        ]

        if not self.families:
            raise ValueError("V3 dataset contains no family with an accepted anchor")

        # Rebuild contiguous IDs after applying the common V3 subset so logs,
        # samplers, and family counts all describe the actual training data.
        family_ids = sorted(anchor_by_family, key=str)
        self.family_to_id = {
            family_id: index for index, family_id in enumerate(family_ids)
        }
        self.id_to_family = {
            index: family_id for family_id, index in self.family_to_id.items()
        }
        for sample in self.samples:
            family_id = sample["family_id_orig"]
            sample["family_id"] = self.family_to_id[family_id]
            sample["teacher_text"] = anchor_by_family[family_id]

        if self.include_teacher:
            self.teacher_text_by_family = dict(anchor_by_family)

        skipped = original_family_count - len(self.families)
        logger.info(
            "V3 anchor policy: kept %d families and skipped %d without an "
            "accepted anchor; E-ID fallback is disabled",
            len(self.families),
            skipped,
        )

