"""Family-aware physical batching with explicit logical loss groups."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from torch.utils.data import Sampler


@dataclass(frozen=True)
class FamilyBatchLayout:
    """Resolved physical/semantic batch layout.

    ``families_per_loss_group`` controls which families may interact inside
    ranking/contrastive/margin losses. ``loss_groups_per_step`` only packs
    multiple independent groups into one model forward. ``members_per_family``
    is ``None`` for all available members.
    """

    families_per_loss_group: int
    loss_groups_per_step: int
    members_per_family: int | None
    legacy: bool = False

    @property
    def families_per_physical_batch(self) -> int:
        return self.families_per_loss_group * self.loss_groups_per_step

    @property
    def expected_samples_per_loss_group(self) -> int | None:
        if self.members_per_family is None:
            return None
        return self.families_per_loss_group * self.members_per_family


def resolve_family_batch_layout(training_cfg: Any) -> FamilyBatchLayout:
    """Resolve new explicit fields or a saved legacy checkpoint config.

    New configs must define all three fields together. Old checkpoint snapshots
    containing ``batch_size`` and ``families_per_batch`` preserve their original
    member-capping behavior with one loss group per physical step.
    """

    new_fields = {
        "families_per_loss_group",
        "loss_groups_per_step",
        "members_per_family",
    }
    present = {field for field in new_fields if training_cfg.get(field) is not None}
    if present:
        if present != new_fields:
            missing = sorted(new_fields - present)
            raise ValueError(
                "Explicit family batching requires all of "
                f"{sorted(new_fields)}; missing {missing}"
            )
        if (
            training_cfg.get("batch_size") is not None
            or training_cfg.get("families_per_batch") is not None
        ):
            raise ValueError(
                "Do not mix legacy batch_size/families_per_batch with explicit "
                "family batching fields"
            )
        members = training_cfg.members_per_family
        if isinstance(members, str):
            if members.casefold() != "all":
                raise ValueError("members_per_family must be 'all' or a positive integer")
            members = None
        elif members is not None:
            members = int(members)
        layout = FamilyBatchLayout(
            families_per_loss_group=int(training_cfg.families_per_loss_group),
            loss_groups_per_step=int(training_cfg.loss_groups_per_step),
            members_per_family=members,
        )
    else:
        batch_size = int(training_cfg.get("batch_size", 16))
        families_per_batch = int(training_cfg.get("families_per_batch", 4))
        if batch_size % families_per_batch != 0:
            raise ValueError(
                "Legacy batch_size must be divisible by families_per_batch; "
                f"got {batch_size} and {families_per_batch}"
            )
        layout = FamilyBatchLayout(
            families_per_loss_group=families_per_batch,
            loss_groups_per_step=1,
            members_per_family=batch_size // families_per_batch,
            legacy=True,
        )

    if layout.families_per_loss_group < 2:
        raise ValueError("families_per_loss_group must be at least 2")
    if layout.loss_groups_per_step < 1:
        raise ValueError("loss_groups_per_step must be at least 1")
    if layout.members_per_family is not None and layout.members_per_family < 2:
        raise ValueError("members_per_family must be 'all' or at least 2")
    return layout


class FamilyAwareBatchSampler(Sampler[list[tuple[int, int]]]):
    """Yield physical batches made of contiguous independent family groups."""

    def __init__(
        self,
        family_ids: list[int],
        layout: FamilyBatchLayout,
        drop_last: bool = False,
        shuffle: bool = True,
    ):
        self.layout = layout
        self.drop_last = drop_last
        self.shuffle = shuffle

        self.family_to_indices: dict[int, list[int]] = defaultdict(list)
        for index, family_id in enumerate(family_ids):
            self.family_to_indices[family_id].append(index)

        self.family_ids = list(self.family_to_indices)
        self.num_families = len(self.family_ids)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        families = self.family_ids.copy()
        if self.shuffle:
            random.shuffle(families)

        logical_groups = self._partition_logical_groups(families)
        groups_per_step = self.layout.loss_groups_per_step
        for start in range(0, len(logical_groups), groups_per_step):
            selected_groups = logical_groups[start:start + groups_per_step]
            if self.drop_last and len(selected_groups) < groups_per_step:
                continue

            batch: list[tuple[int, int]] = []
            for group_id, family_group in enumerate(selected_groups):
                for family_id in family_group:
                    indices = self.family_to_indices[family_id].copy()
                    if self.shuffle:
                        random.shuffle(indices)
                    if self.layout.members_per_family is not None:
                        indices = indices[:self.layout.members_per_family]
                    batch.extend((index, group_id) for index in indices)
            if batch:
                yield batch

    def __len__(self) -> int:
        logical_group_count = len(self._partition_logical_groups(self.family_ids))
        if self.drop_last:
            return logical_group_count // self.layout.loss_groups_per_step
        return math.ceil(logical_group_count / self.layout.loss_groups_per_step)

    def _partition_logical_groups(self, families: list[int]) -> list[list[int]]:
        """Partition families while avoiding a final one-family loss group."""
        size = self.layout.families_per_loss_group
        groups = [families[start:start + size] for start in range(0, len(families), size)]
        if not self.layout.legacy and len(groups) >= 2 and len(groups[-1]) == 1:
            combined = groups[-2] + groups[-1]
            if size >= 3:
                groups[-2] = combined[:size - 1]
                groups[-1] = combined[size - 1:]
            else:
                # Three families cannot form two groups with >=2 families.
                groups[-2] = combined
                groups.pop()
        return groups


class SourceBalancedFamilyBatchSampler(FamilyAwareBatchSampler):
    """Sample family slots with a controllable source-balance strength.

    A normal family epoch visits every family once, so large sources contribute
    more optimizer updates. This sampler keeps the same number of family slots
    and physical batches per epoch, but samples families with replacement.

    Let ``n_s`` be the number of families from source ``s``. Source selection
    follows ``p(s) proportional to n_s ** (1 - strength)``:

    - strength=0: the expected distribution matches uniform family sampling;
    - strength=1: every source has equal expected probability;
    - values in between provide partial rebalancing.

    A family is never repeated inside one physical batch, so duplicate owner
    IDs cannot leak across logical loss groups in the same forward pass.
    """

    def __init__(
        self,
        family_ids: list[int],
        source_datasets: Sequence[str],
        layout: FamilyBatchLayout,
        balance_strength: float = 1.0,
        epoch_families: int | None = None,
        drop_last: bool = False,
        shuffle: bool = True,
    ):
        if len(family_ids) != len(source_datasets):
            raise ValueError("family_ids and source_datasets must have equal length")
        if not 0.0 <= float(balance_strength) <= 1.0:
            raise ValueError("balance_strength must be in [0, 1]")
        if not shuffle:
            raise ValueError("source-balanced training requires shuffle=True")

        super().__init__(
            family_ids=family_ids,
            layout=layout,
            drop_last=drop_last,
            shuffle=shuffle,
        )
        self.balance_strength = float(balance_strength)
        self.epoch_families = int(
            self.num_families if epoch_families is None else epoch_families
        )
        if self.epoch_families < 2:
            raise ValueError("epoch_families must be at least 2")

        family_to_source: dict[int, str] = {}
        for family_id, source in zip(family_ids, source_datasets):
            normalized_source = str(source or "unknown")
            previous = family_to_source.setdefault(family_id, normalized_source)
            if previous != normalized_source:
                raise ValueError(
                    f"Family {family_id} spans multiple sources: "
                    f"{previous!r} and {normalized_source!r}"
                )
        self.family_to_source = family_to_source
        self.source_to_families: dict[str, list[int]] = defaultdict(list)
        for family_id in self.family_ids:
            self.source_to_families[family_to_source[family_id]].append(family_id)
        self.sources = sorted(self.source_to_families)
        self.source_family_counts = {
            source: len(self.source_to_families[source]) for source in self.sources
        }

        raw_weights = {
            source: count ** (1.0 - self.balance_strength)
            for source, count in self.source_family_counts.items()
        }
        normalizer = sum(raw_weights.values())
        self.source_probabilities = {
            source: raw_weights[source] / normalizer for source in self.sources
        }
        self.expected_family_exposure = {
            source: (
                self.epoch_families
                * self.source_probabilities[source]
                / self.source_family_counts[source]
            )
            for source in self.sources
        }
        self.last_epoch_source_draws: dict[str, int] = {}

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        realized_source_draws = {source: 0 for source in self.sources}
        self.last_epoch_source_draws = realized_source_draws
        group_sizes = [
            len(group)
            for group in self._partition_logical_groups(
                list(range(self.epoch_families))
            )
        ]
        groups_per_step = self.layout.loss_groups_per_step

        for start in range(0, len(group_sizes), groups_per_step):
            selected_sizes = group_sizes[start:start + groups_per_step]
            if self.drop_last and len(selected_sizes) < groups_per_step:
                continue

            used_in_physical_batch: set[int] = set()
            family_groups = [
                self._draw_family_group(
                    size,
                    used_in_physical_batch,
                    realized_source_draws,
                )
                for size in selected_sizes
            ]
            batch: list[tuple[int, int]] = []
            for group_id, family_group in enumerate(family_groups):
                for family_id in family_group:
                    indices = self.family_to_indices[family_id].copy()
                    random.shuffle(indices)
                    if self.layout.members_per_family is not None:
                        indices = indices[:self.layout.members_per_family]
                    batch.extend((index, group_id) for index in indices)
            if batch:
                yield batch

    def __len__(self) -> int:
        logical_group_count = len(
            self._partition_logical_groups(list(range(self.epoch_families)))
        )
        if self.drop_last:
            return logical_group_count // self.layout.loss_groups_per_step
        return math.ceil(logical_group_count / self.layout.loss_groups_per_step)

    def _draw_family_group(
        self,
        size: int,
        used_in_physical_batch: set[int],
        realized_source_draws: dict[str, int],
    ) -> list[int]:
        selected: list[int] = []
        while len(selected) < size:
            available_sources = [
                source
                for source in self.sources
                if any(
                    family_id not in used_in_physical_batch
                    for family_id in self.source_to_families[source]
                )
            ]
            if not available_sources:
                raise RuntimeError(
                    "Not enough distinct families to fill a physical batch"
                )
            source = random.choices(
                available_sources,
                weights=[self.source_probabilities[item] for item in available_sources],
                k=1,
            )[0]
            candidates = [
                family_id
                for family_id in self.source_to_families[source]
                if family_id not in used_in_physical_batch
            ]
            family_id = random.choice(candidates)
            selected.append(family_id)
            used_in_physical_batch.add(family_id)
            realized_source_draws[source] += 1
        return selected


class DistributedFamilyBatchSampler(Sampler[list[tuple[int, int]]]):
    """Shard complete family-aware physical batches across data-parallel ranks.

    The wrapped sampler first constructs the same deterministic global batch
    plan on every rank.  This wrapper then assigns whole physical batches to
    ranks, so neither a family nor a logical loss group can be split across
    devices.  Training drops at most ``world_size - 1`` trailing global
    batches so every rank performs the same number of optimizer steps.

    For validation, set ``drop_incomplete=False``. Ranks may then differ by one
    batch, which is safe because validation has no per-step gradient
    collectives; end-of-epoch metrics must be reduced from raw sums/counts.
    """

    def __init__(
        self,
        batch_sampler: Sampler[list[tuple[int, int]]],
        num_replicas: int,
        rank: int,
        seed: int = 0,
        drop_incomplete: bool = True,
    ) -> None:
        if num_replicas < 1:
            raise ValueError("num_replicas must be positive")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        self.batch_sampler = batch_sampler
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.drop_incomplete = bool(drop_incomplete)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _global_batches(self) -> list[list[tuple[int, int]]]:
        # Existing family samplers use Python's module-level RNG. Isolate it so
        # every rank obtains the same plan without perturbing textaug RNG state.
        state = random.getstate()
        try:
            random.seed(self.seed + self.epoch)
            batches = list(iter(self.batch_sampler))
        finally:
            random.setstate(state)
        if self.drop_incomplete:
            usable = len(batches) - len(batches) % self.num_replicas
            batches = batches[:usable]
        return batches

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        batches = self._global_batches()
        yield from batches[self.rank::self.num_replicas]

    def __len__(self) -> int:
        global_count = len(self.batch_sampler)
        if self.drop_incomplete:
            return global_count // self.num_replicas
        return math.ceil(max(global_count - self.rank, 0) / self.num_replicas)
