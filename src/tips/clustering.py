"""Deterministic structural clustering and cluster-disjoint data splits."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.cluster import Birch
from torch.utils.data import Sampler

SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_SPLIT_FRACTIONS = (0.90, 0.05, 0.05)


@dataclass(frozen=True, slots=True)
class StructuralClusters:
    """Structures sorted by id, each with the member that represents its cluster and the distance to it."""

    material_ids: tuple[str, ...]
    representative_ids: tuple[str, ...]
    distance_to_representative: npt.NDArray[np.float32]

    def __post_init__(self) -> None:
        length = len(self.material_ids)
        if len(self.representative_ids) != length:
            raise ValueError("Material and representative arrays must have equal lengths.")
        if self.distance_to_representative.shape != (length,):
            raise ValueError("Distance array has an incompatible shape.")


@dataclass(frozen=True, slots=True)
class ClusterSplit:
    """Clusters assigned to the data splits."""

    material_ids: tuple[str, ...]
    representative_ids: tuple[str, ...]
    cluster_sizes: npt.NDArray[np.int64]
    distance_to_representative: npt.NDArray[np.float32]
    splits: tuple[str, ...]

    def __post_init__(self) -> None:
        length = len(self.material_ids)
        if not (
            len(self.representative_ids)
            == len(self.splits)
            == self.cluster_sizes.size
            == self.distance_to_representative.size
            == length
        ):
            raise ValueError("Cluster split fields must have equal lengths.")
        if any(split not in SPLIT_NAMES for split in self.splits):
            raise ValueError("Cluster split contains an unknown split name.")

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "material_id": material_id,
                "representative_id": representative_id,
                "cluster_size": int(cluster_size),
                "distance_to_representative": float(distance),
                "split": split,
            }
            for material_id, representative_id, cluster_size, distance, split in zip(
                self.material_ids,
                self.representative_ids,
                self.cluster_sizes,
                self.distance_to_representative,
                self.splits,
                strict=True,
            )
        ]

    def counts(self) -> dict[str, int]:
        return {name: sum(split == name for split in self.splits) for name in SPLIT_NAMES}


def cluster_structures(
    material_ids: Sequence[str],
    invariant_embeddings: npt.ArrayLike,
    *,
    threshold: float = 0.15,
) -> StructuralClusters:
    """Cluster the embeddings with BIRCH. The member nearest to the centroid of a cluster represents it."""

    ids = np.asarray([str(material_id) for material_id in material_ids], dtype=str)
    embeddings = np.asarray(invariant_embeddings, dtype=np.float64)
    if ids.ndim != 1 or embeddings.ndim != 2 or embeddings.shape[0] != ids.size:
        raise ValueError("material_ids and invariant_embeddings must share their first size.")
    if ids.size == 0:
        raise ValueError("Cannot cluster an empty collection.")
    if len(set(ids.tolist())) != ids.size:
        raise ValueError("material_ids must be unique.")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("invariant_embeddings must be finite.")
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive and finite.")

    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    sorted_embeddings = embeddings[order]
    labels = Birch(threshold=float(threshold), n_clusters=None).fit_predict(sorted_embeddings)

    # Index of the representative of every structure.
    representatives = np.empty(sorted_ids.size, dtype=np.int64)
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        centroid = np.mean(sorted_embeddings[members], axis=0)
        distances = np.linalg.norm(sorted_embeddings[members] - centroid, axis=1)
        representatives[members] = members[int(np.argmin(distances))]
    distances = np.linalg.norm(sorted_embeddings - sorted_embeddings[representatives], axis=1)
    return StructuralClusters(
        material_ids=tuple(sorted_ids.tolist()),
        representative_ids=tuple(sorted_ids[representatives].tolist()),
        distance_to_representative=np.asarray(distances, dtype=np.float32),
    )


def allocate_cluster_splits(
    clusters: StructuralClusters,
    *,
    fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
) -> ClusterSplit:
    """Assign whole clusters to the splits, largest first, keeping the split sizes nearest to their targets."""

    split_fractions = np.asarray(fractions, dtype=np.float64)
    if split_fractions.shape != (len(SPLIT_NAMES),):
        raise ValueError(f"fractions must contain {len(SPLIT_NAMES)} entries.")
    if np.any(~np.isfinite(split_fractions)) or np.any(split_fractions <= 0.0):
        raise ValueError("Split fractions must be positive and finite.")
    if not np.isclose(split_fractions.sum(), 1.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("Split fractions must sum to one.")

    members: dict[str, list[int]] = {}
    for index, representative_id in enumerate(clusters.representative_ids):
        members.setdefault(representative_id, []).append(index)
    if len(members) < len(SPLIT_NAMES):
        raise ValueError("At least three structural clusters are required for a 90/5/5 split.")

    cluster_order = sorted(members, key=lambda key: (-len(members[key]), key))
    target_counts = split_fractions * len(clusters.material_ids)
    current_counts = np.zeros(len(SPLIT_NAMES), dtype=np.float64)
    cluster_to_split: dict[str, str] = {}
    denominator = np.maximum(target_counts, 1.0)
    assigned_cluster_counts = np.zeros(len(SPLIT_NAMES), dtype=np.int64)
    for cluster_position, representative_id in enumerate(cluster_order):
        size = len(members[representative_id])
        candidate_scores: list[tuple[float, float, int]] = []
        # The last clusters go to the splits that are still empty.
        empty_splits = np.flatnonzero(assigned_cluster_counts == 0).tolist()
        remaining_clusters = len(cluster_order) - cluster_position
        candidate_indices = empty_splits if len(empty_splits) == remaining_clusters else range(len(SPLIT_NAMES))
        for split_index in candidate_indices:
            candidate = current_counts.copy()
            candidate[split_index] += size
            normalized_error = float(np.sum((candidate - target_counts) ** 2 / denominator))
            overflow = float(np.maximum(candidate - target_counts, 0.0).sum())
            candidate_scores.append((normalized_error, overflow, split_index))
        _, _, chosen_index = min(candidate_scores)
        current_counts[chosen_index] += size
        assigned_cluster_counts[chosen_index] += 1
        cluster_to_split[representative_id] = SPLIT_NAMES[chosen_index]

    return ClusterSplit(
        material_ids=clusters.material_ids,
        representative_ids=clusters.representative_ids,
        cluster_sizes=np.asarray([len(members[key]) for key in clusters.representative_ids], dtype=np.int64),
        distance_to_representative=clusters.distance_to_representative,
        splits=tuple(cluster_to_split[key] for key in clusters.representative_ids),
    )


def build_structural_split(
    material_ids: Sequence[str],
    invariant_embeddings: npt.ArrayLike,
    *,
    threshold: float = 0.15,
    fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
) -> ClusterSplit:
    clusters = cluster_structures(material_ids, invariant_embeddings, threshold=threshold)
    return allocate_cluster_splits(clusters, fractions=fractions)


class ClusterBalancedSampler(Sampler[tuple[int, int]]):
    """Draw clusters uniformly, then a uniform member of each, and yield ``(index, position in the epoch)``.

    Ranks take interleaved draws of the same stream.
    """

    def __init__(
        self,
        representative_ids: Sequence[str],
        *,
        num_samples: int | None = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        representatives = [str(value) for value in representative_ids]
        if not representatives:
            raise ValueError("representative_ids cannot be empty.")
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("rank must lie in [0, world_size).")
        members: dict[str, list[int]] = {}
        for index, representative in enumerate(representatives):
            members.setdefault(representative, []).append(index)
        self.members = {key: np.asarray(value, dtype=np.int64) for key, value in members.items()}
        self.cluster_ids = tuple(sorted(self.members))
        self.num_samples = len(representatives) if num_samples is None else int(num_samples)
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(self.num_samples / self.world_size)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        generator = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        global_size = len(self) * self.world_size
        chosen_clusters = generator.integers(0, len(self.cluster_ids), size=global_size)
        indices = np.empty(global_size, dtype=np.int64)
        for position, cluster_index in enumerate(chosen_clusters):
            members = self.members[self.cluster_ids[int(cluster_index)]]
            indices[position] = members[int(generator.integers(0, members.size))]
        rank_indices = indices[self.rank :: self.world_size].tolist()
        return zip(rank_indices, range(self.rank, global_size, self.world_size), strict=True)


def cluster_weighted_mean(values: npt.ArrayLike, representative_ids: Sequence[str]) -> float:
    """Mean over the clusters of the mean over their members."""

    array = np.asarray(values, dtype=np.float64)
    representatives = np.asarray([str(value) for value in representative_ids], dtype=str)
    if array.shape != representatives.shape:
        raise ValueError("values and representative_ids must have equal one-dimensional shapes.")
    means = [np.mean(array[representatives == key]) for key in np.unique(representatives)]
    return float(np.mean(means))
