"""Batch and pair samplers of tips.training."""

from __future__ import annotations

import numpy as np
import pytest

from tips.clustering import ClusterBalancedSampler
from tips.data import (
    POLYMORPH_MD_ANCHOR,
    POLYMORPH_MD_PARTNER,
    POLYMORPH_QHA_ANCHOR,
    POLYMORPH_QHA_PARTNER,
)
from tips.fit.cache.qha_source import append_md_pair_queries
from tips.training import (
    AtomBudgetBatchSampler,
    PolymorphPairSampler,
    partner_rows,
)

FAMILY_CLUSTERS = ["big", "big", "big", "big", "c4", "c5", "c6"]
FAMILY_PARTNERS = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2], [5], [4], []]


def test_atom_budget_batch_sampler_obeys_all_limits() -> None:
    batches = list(
        AtomBudgetBatchSampler(
            iter([0, 1, 2, 3, 4]),
            [3, 4, 8, 2, 2],
            max_atoms=8,
            max_structures=2,
            edge_counts=[5, 7, 4, 6, 6],
            max_edges=12,
        )
    )
    assert batches == [[0, 1], [2], [3, 4]]

    draw_batches = list(
        AtomBudgetBatchSampler(
            iter([(0, 10), (1, 11), (2, 12)]),
            [3, 4, 8],
            max_atoms=8,
            max_structures=2,
        )
    )
    assert draw_batches == [[(0, 10), (1, 11)], [(2, 12)]]


def test_atom_budget_batch_sampler_keeps_polymorph_units_together() -> None:
    unit = [(1, 1, 2, 0), (2, 1, 1, 1)]
    batches = list(
        AtomBudgetBatchSampler(
            iter([(0, 0), unit, (3, 2)]), [3, 2, 2, 4], max_atoms=8, max_structures=2
        )
    )
    # The unit counts as one structure but with all its atoms, and is never split.
    assert batches == [[(0, 0), *unit], [(3, 2)]]
    tight = list(
        AtomBudgetBatchSampler(iter([(0, 0), unit]), [5, 2, 2, 4], max_atoms=8, max_structures=4)
    )
    assert tight == [[(0, 0)], unit]


def _sampler(**options) -> ClusterBalancedSampler:
    return ClusterBalancedSampler(FAMILY_CLUSTERS, num_samples=40000, seed=11, **options)


def _equal_weights(partners: list[list[int]]) -> tuple[list[list[int]], list[list[float]]]:
    return partners, [[1.0] * len(options) for options in partners]


def _units(sampler: PolymorphPairSampler, epoch: int = 3) -> list:
    sampler.set_epoch(epoch)
    return list(sampler)


def _pairs(units: list, role: int) -> list[tuple]:
    """``(draw, anchor entry, partner entry)`` of the pairs whose anchors have this role."""

    return [
        (unit[0], unit[index], unit[index + 1])
        for unit in units
        for index in range(1, len(unit), 2)
        if unit[index][3] == role
    ]


def _anchor_shares(pairs: list[tuple]) -> np.ndarray:
    return np.bincount([anchor[0] for _, anchor, _ in pairs], minlength=len(FAMILY_CLUSTERS)) / len(pairs)


def test_polymorph_pairs_follow_family_balance_and_pair_weights() -> None:
    # Rows 0-3 share a cluster (draw probability 1/16 each) and rows 4-6 have clusters of their own (1/4 each).
    # Families: {0, 1, 2, 3} (total probability 1/4) and {4, 5} (1/2). Row 6 has no partners.
    inner = _sampler()
    balanced = PolymorphPairSampler(
        inner, seed=11, md_partners=_equal_weights(FAMILY_PARTNERS), md_family_balance=1.0
    )
    units = _units(balanced)
    assert units == list(balanced) and len(balanced) == len(inner)  # fixed by seed and epoch
    assert [unit[0] for unit in units] == list(inner)
    pairs = _pairs(units, POLYMORPH_MD_ANCHOR)
    # A pair follows a draw with the draw probability of the rows with partners, 3/4.
    assert len(pairs) / len(units) == pytest.approx(0.75, abs=0.01)
    for draw, (row, key, partner, _), (other, other_key, back, other_role) in pairs:
        assert key == other_key == len(inner) + draw[1]
        assert other_role == POLYMORPH_MD_PARTNER and (other, back) == (partner, row)
        assert partner in FAMILY_PARTNERS[row]
    # Balance 1: both families get half of the pairs, within a family by draw probability.
    np.testing.assert_allclose(_anchor_shares(pairs), [1 / 8] * 4 + [1 / 4] * 2 + [0.0], atol=0.01)
    # Balance 0: by draw probability (1/16 and 1/4, normalized).
    natural = PolymorphPairSampler(inner, seed=11, md_partners=_equal_weights(FAMILY_PARTNERS))
    shares = _anchor_shares(_pairs(_units(natural), POLYMORPH_MD_ANCHOR))
    np.testing.assert_allclose(shares, [1 / 12] * 4 + [1 / 3] * 2 + [0.0], atol=0.01)
    # Weights act on whole pairs: with weight 1 for (0, 1) and 0.05 for the others, the pair a -> b has probability
    # p_a / n_a * w_ab / M, M = 2/48 + 10 * 0.05/48 + 2 * 0.0125.
    weights = [
        [1.0 if {row, other} == {0, 1} else 0.05 for other in options]
        for row, options in enumerate(FAMILY_PARTNERS)
    ]
    weighted = PolymorphPairSampler(inner, seed=11, md_partners=(FAMILY_PARTNERS, weights))
    pairs = _pairs(_units(weighted), POLYMORPH_MD_ANCHOR)
    total = 2 / 48 + 10 * 0.05 / 48 + 2 * 0.0125
    favored = np.mean([{anchor[0], anchor[2]} == {0, 1} for _, anchor, _ in pairs])
    assert favored == pytest.approx((2 / 48) / total, abs=0.01)
    np.testing.assert_allclose(_anchor_shares(pairs)[4:], [0.0125 / total] * 2 + [0.0], atol=0.01)


def test_polymorph_pairs_of_other_seeds_and_ranks_differ() -> None:
    inner, partners = _sampler(), _equal_weights(FAMILY_PARTNERS)
    units = _units(PolymorphPairSampler(inner, seed=11, md_partners=partners))
    reseeded = _units(PolymorphPairSampler(inner, seed=12, md_partners=partners))
    assert [unit[0] for unit in reseeded] == [unit[0] for unit in units] and reseeded != units
    ranked = _sampler(rank=1, world_size=2)
    ranked_units = _units(PolymorphPairSampler(ranked, seed=11, md_partners=partners))
    assert [unit[0] for unit in ranked_units] == list(ranked)
    keys = [anchor[1] for _, anchor, _ in _pairs(ranked_units, POLYMORPH_MD_ANCHOR)]
    assert min(keys) >= 2 * len(ranked) and all((key - 2 * len(ranked)) % 2 == 1 for key in keys)
    lonely = _units(PolymorphPairSampler(inner, seed=11, md_partners=_equal_weights([[]] * 7)))
    assert all(len(unit) == 1 for unit in lonely)


def test_qha_pairs_follow_the_md_pairs_and_leave_them_unchanged() -> None:
    # QHA partners: family {0, 1, 2} and pair {5, 6}.
    qha = [[1, 2], [0, 2], [0, 1], [], [], [6], [5]]
    inner, partners = _sampler(), _equal_weights(FAMILY_PARTNERS)
    md_units = _units(PolymorphPairSampler(inner, seed=11, md_partners=partners))
    both = PolymorphPairSampler(
        inner, seed=11, md_partners=partners, qha_partners=_equal_weights(qha), qha_rate=0.4, qha_family_balance=1.0
    )
    units = _units(both)
    assert len(both) == len(inner) and units == list(both)  # fixed by seed and epoch
    qha_roles = (POLYMORPH_QHA_ANCHOR, POLYMORPH_QHA_PARTNER)
    assert [[item for item in unit if len(item) == 2 or item[3] not in qha_roles] for unit in units] == md_units
    pairs = _pairs(units, POLYMORPH_QHA_ANCHOR)
    assert len(pairs) / len(units) == pytest.approx(0.4, abs=0.01)
    for draw, (row, key, partner, _), (other, other_key, back, other_role) in pairs:
        assert key == other_key == 2 * len(inner) + draw[1]
        assert other_role == POLYMORPH_QHA_PARTNER and (other, back) == (partner, row) and partner in qha[row]
    # Family balance 1: families {0, 1, 2} and {5, 6} get half of the pairs each.
    shares = _anchor_shares(pairs)
    assert shares[:3].sum() == pytest.approx(0.5, abs=0.02) and shares[5:].sum() == pytest.approx(0.5, abs=0.02)


def test_partner_rows_follow_the_order_of_the_materials() -> None:
    partners = {"a": ("b", "c"), "b": ("a",), "c": ("a",), "x": ("y",)}
    weights = {"a": (1.0, 0.2), "b": (1.0,), "c": (0.2,), "x": (0.5,)}
    rows, row_weights = partner_rows(["c", "a", "b", "z"], partners, weights)
    assert rows == [[1], [2, 0], [1], []] and row_weights == [[0.2], [1.0, 0.2], [1.0], []]


def test_md_pair_queries_are_appended_without_qha_targets() -> None:
    result = {
        "query_temperature_K": np.array([300.0, 600.0], dtype=np.float32),
        "query_pressure_GPa": np.array([1.0, 2.0], dtype=np.float32),
        "targets": np.ones((2, 6), dtype=np.float32),
        "target_valid": np.ones((2, 6), dtype=bool),
        "query_generation_failed": np.zeros(2, dtype=bool),
    }
    pairs = np.array([[500.0, 10.0, 0.08, 15.0, 14.0], [900.0, 30.0, 0.2, 15.5, 13.0]])
    out = append_md_pair_queries(result, pairs, 5, np.random.default_rng(0))
    assert out["query_temperature_K"].shape == (6,)
    assert out["md_pair_local_index"].shape == (2, 2)
    low, high = out["md_pair_local_index"].T
    assert np.all(out["query_pressure_GPa"][low] == 0.0)
    assert set(out["query_pressure_GPa"][high]) == {10.0, 30.0}
    assert not out["target_valid"][2:].any() and np.isnan(out["targets"][2:]).all()
    assert out["query_generation_failed"].shape == (6,)
    empty = append_md_pair_queries(result, None, 5, np.random.default_rng(0))
    assert empty["md_pair_local_index"].shape == (0, 2) and empty["md_dg"].shape == (0,)
