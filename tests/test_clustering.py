from __future__ import annotations

import numpy as np
import pytest

import tips.clustering as clustering_module
from tips.clustering import (
    ClusterBalancedSampler,
    allocate_cluster_splits,
    cluster_structures,
)


def test_clustering_is_input_order_independent_and_uses_centroid_member() -> None:
    ids = ["id-c", "id-a", "id-b", "id-z"]
    embeddings = np.asarray([[0.11, 0.0], [0.0, 0.0], [0.10, 0.0], [2.0, 0.0]])
    first = cluster_structures(ids, embeddings, threshold=0.15)
    permutation = [3, 1, 0, 2]
    second = cluster_structures(
        [ids[index] for index in permutation], embeddings[permutation], threshold=0.15
    )
    assert first.material_ids == second.material_ids
    assert first.representative_ids == second.representative_ids
    assert first.representative_ids[:3] == ("id-b", "id-b", "id-b")
    np.testing.assert_allclose(first.distance_to_representative, second.distance_to_representative)


def test_birch_members_are_not_reassigned_to_another_representative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FixedBirch:
        def __init__(self, **_: object) -> None:
            pass

        def fit_predict(self, values: np.ndarray) -> np.ndarray:
            assert values.shape == (4, 1)
            return np.asarray([0, 0, 1, 1])

    monkeypatch.setattr(clustering_module, "Birch", FixedBirch)
    result = cluster_structures(
        ["id-a", "id-b", "id-c", "id-d"],
        np.asarray([[0.0], [10.0], [4.9], [5.1]]),
    )
    assert result.representative_ids == ("id-a", "id-a", "id-c", "id-c")


def test_size_aware_split_is_cluster_disjoint_and_balanced() -> None:
    ids = [f"id-{index:03d}" for index in range(100)]
    embeddings = np.arange(100, dtype=np.float64)[:, None]
    clusters = cluster_structures(ids, embeddings, threshold=0.15)
    split = allocate_cluster_splits(clusters)
    assert split.counts() == {"train": 90, "validation": 5, "test": 5}
    representative_split: dict[str, str] = {}
    for representative, split_name in zip(split.representative_ids, split.splits, strict=True):
        representative_split.setdefault(representative, split_name)
        assert representative_split[representative] == split_name


def test_split_keeps_each_cohort_nonempty_with_large_clusters() -> None:
    ids = [f"a-{index}" for index in range(80)]
    ids += [f"b-{index}" for index in range(10)]
    ids += [f"c-{index}" for index in range(10)]
    embeddings = np.concatenate(
        (
            np.zeros((80, 1)),
            np.ones((10, 1)),
            np.full((10, 1), 2.0),
        )
    )
    split = allocate_cluster_splits(cluster_structures(ids, embeddings, threshold=0.15))
    assert all(split.counts()[name] > 0 for name in ("train", "validation", "test"))


def test_cluster_balanced_sampler_is_deterministic_and_balances_clusters() -> None:
    representatives = ["large"] * 90 + ["small"] * 10
    first = ClusterBalancedSampler(representatives, num_samples=5000, seed=12)
    second = ClusterBalancedSampler(representatives, num_samples=5000, seed=12)
    first_indices = list(first)
    assert first_indices == list(second)
    large_fraction = np.mean([representatives[index] == "large" for index, _ in first_indices])
    assert 0.47 < large_fraction < 0.53


def test_cluster_sampler_can_emit_rank_unique_draw_tokens() -> None:
    first = ClusterBalancedSampler(
        ["only"], num_samples=4, seed=9, rank=0, world_size=2
    )
    second = ClusterBalancedSampler(
        ["only"], num_samples=4, seed=9, rank=1, world_size=2
    )
    assert list(first) == [(0, 0), (0, 2)]
    assert list(second) == [(0, 1), (0, 3)]
