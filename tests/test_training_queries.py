"""Training queries of CachedResponseProvider: sampled states, MD labels, polymorph pairs and stored labels."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from cached_data import (
    CHUNK,
    cached_primitives,
    draw,
    md_gibbs,
    primitives_without_qha,
    qha_arrays,
    write_cache,
    write_polymorph_pairs,
)

from tips.clustering import ClusterBalancedSampler
from tips.data import (
    CACHE_LABEL_FIELDS,
    POLYMORPH_MD_ANCHOR,
    POLYMORPH_MD_PARTNER,
    POLYMORPH_QHA_ANCHOR,
    POLYMORPH_QHA_PARTNER,
    CachedQHADataset,
    _polymorph_pair_batch,
    collate_cached_qha,
)
from tips.fit.cache.cache_fixed_targets import cache_rank
from tips.fit.cache.precompute_training_queries import evaluate_draws
from tips.fit.cache.qha_fast import FastQueryBuilder
from tips.fit.cache.qha_source import (
    EV_A3_PER_GPA,
    CachedResponseProvider,
    QHAData,
    append_md_state_queries,
    derive_response_queries,
    fixed_target_cache_path,
    fixed_target_digest,
    md_state_log_theta_eff,
    write_precomputed_epoch,
)
from tips.training import AtomBudgetBatchSampler, PolymorphPairSampler, partner_rows


def assert_same_queries(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype
        np.testing.assert_array_equal(actual[name], value, err_msg=name)


def test_training_states_come_from_the_stream_of_the_draw() -> None:
    provider = CachedResponseProvider(train_queries_per_material=6, base_seed=7)
    arguments = draw(query_spec={"pressure_range_GPa": [0.0, 15.0]})  # every state is inside the volume window
    first = provider(cached_primitives(), **arguments)
    assert_same_queries(provider(cached_primitives(), **arguments), first)
    assert first["target_valid"].shape == (6, len(CACHE_LABEL_FIELDS)) and first["target_valid"].all()
    # A state is a temperature of the grid, then a uniform pressure.
    rng = np.random.default_rng(np.random.SeedSequence([7, 0, 3, 11]))
    grid = qha_arrays()["temperatures_K"]
    states = [(grid[rng.integers(1, grid.size - 1)], rng.uniform(0.0, 15.0)) for _ in range(6)]
    temperatures, pressures = np.asarray(states, dtype=np.float32).T
    np.testing.assert_array_equal(first["query_temperature_K"], temperatures)
    np.testing.assert_array_equal(first["query_pressure_GPa"], pressures)

    other_draw = provider(cached_primitives(), **arguments | {"draw_index": 12})
    provider.set_epoch(1)
    other_epoch = provider(cached_primitives(), **arguments)
    for other in (other_draw, other_epoch):
        assert not np.array_equal(first["query_pressure_GPa"], other["query_pressure_GPa"])


def test_states_outside_the_volume_window_are_drawn_again_then_masked() -> None:
    provider = CachedResponseProvider(max_resample_attempts=3)
    far = {"pressure_range_GPa": [35.0, 40.0]}  # the smallest volume is at about 21 GPa
    result = provider(cached_primitives(), **draw(query_spec=far))
    assert not result["target_valid"].any()
    assert result["query_generation_failed"].tolist() == [True]
    diagnostics = provider.diagnostics()
    assert diagnostics["retry_count"] == 2 and diagnostics["exhausted_query_count"] == 1
    assert diagnostics["window_rejection_count"] == 3


def test_theta_eff_of_md_states() -> None:
    reference = -3.0
    temperature = np.array([200.0, 800.0, 800.0])
    pressure = np.array([0.0, 0.0, 20.0])
    volume = np.array([10.0, 10.5, 9.0])
    theta = np.array([150.0, 150.0, 120.0])
    gibbs = [
        md_gibbs(reference, t, q, p * v * EV_A3_PER_GPA)
        for t, q, p, v in zip(temperature, theta, pressure, volume, strict=True)
    ]
    states = np.stack((temperature, pressure, gibbs, volume), axis=1)
    log_theta = md_state_log_theta_eff(states, reference)
    np.testing.assert_allclose(np.exp(log_theta), theta)
    # Without a volume the PV term stays in and raises theta_eff.
    plain = np.exp(md_state_log_theta_eff(states[:, :3], reference))
    np.testing.assert_allclose(plain[:2], theta[:2])
    assert plain[2] > 100.0 * theta[2]
    missing = states.copy()
    missing[2, 3] = np.nan
    assert md_state_log_theta_eff(missing, reference)[2] == pytest.approx(np.log(plain[2]))


def md_state_table(path: Path, states: list[tuple]) -> Path:
    """MD state labels ``(material, T, P, G, V)`` of training materials."""

    columns = ["material_id", "temperature_K", "pressure_GPa", "g_eV_per_atom", "v_A3_per_atom"]
    pd.DataFrame(states, columns=columns).assign(split="train").to_parquet(path)
    return path


def md_pair_table(path: Path, pairs: list[tuple]) -> Path:
    """MD pressure pairs ``(material, T, P, dG, V0, V)`` of training materials."""

    columns = ["material_id", "temperature_K", "pressure_GPa", "dg_eV_per_atom", "v0_A3_per_atom", "v_A3_per_atom"]
    pd.DataFrame(pairs, columns=columns).assign(split="train").to_parquet(path)
    return path


def test_md_state_queries_have_a_gibbs_label_only() -> None:
    result = {
        "query_temperature_K": np.array([300.0], dtype=np.float32),
        "query_pressure_GPa": np.array([1.0], dtype=np.float32),
        "targets": np.ones((1, len(CACHE_LABEL_FIELDS)), dtype=np.float32),
        "target_valid": np.ones((1, len(CACHE_LABEL_FIELDS)), dtype=bool),
        "query_generation_failed": np.zeros(1, dtype=bool),
    }
    states = np.array([[500.0, 0.0, -3.1], [900.0, 20.0, -2.9]])
    out = append_md_state_queries(result, states, 5, -3.0, np.random.default_rng(0))
    assert out["query_temperature_K"].shape == (3,)  # each state at most once
    assert sorted(out["targets"][1:, 0].round(6).tolist()) == pytest.approx([-0.1, 0.1])
    assert out["target_valid"][1:, 0].all() and not out["target_valid"][1:, 1:].any()
    assert out["query_generation_failed"].shape == (3,)
    repeated = append_md_state_queries(result, states, 8, -3.0, np.random.default_rng(0), replace=True)
    assert repeated["query_temperature_K"].shape == (9,)
    assert set(repeated["query_temperature_K"][1:].tolist()) == {500.0, 900.0}


def test_classical_and_md_queries_follow_the_quantum_ones(tmp_path: Path) -> None:
    primitives = cached_primitives()
    reference = primitives.reference_energy_eV_per_atom
    pd.DataFrame(
        {
            "material_id": ["id-a", "id-a", "id-b"],
            "split": ["train", "train", "test"],
            "temperature_K": [500.0, 900.0, 500.0],
            "pressure_GPa": [0.0, 10.0, 0.0],
            "g_eV_per_atom": [reference + 0.01, reference + 0.2, reference],
        }
    ).to_parquet(tmp_path / "states.parquet")
    provider = CachedResponseProvider(
        train_queries_per_material=4,
        base_seed=5,
        classical_queries_per_material=2,
        md_states_path=tmp_path / "states.parquet",
        md_states_per_material=8,
        md_pairs_path=md_pair_table(tmp_path / "pairs.parquet", [("id-a", 700.0, 20.0, 0.1, 10.0, 9.5)]),
        md_pairs_per_material=1,
    )
    out = provider(primitives, **draw())
    np.testing.assert_array_equal(out["query_mode"], [0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(out["query_temperature_K"][4:6], out["query_temperature_K"][:2])
    np.testing.assert_array_equal(out["query_pressure_GPa"][4:6], out["query_pressure_GPa"][:2])
    assert out["target_valid"][4:6, 0].all()
    # The labels are G - E_reference.
    assert sorted(out["targets"][6:8, 0].round(6).tolist()) == pytest.approx([0.01, 0.2])
    np.testing.assert_array_equal(out["md_pair_local_index"], [[8, 9]])
    assert out["query_generation_failed"].shape == (10,)
    assert out["targets"].shape[0] == out["target_valid"].shape[0] == 10


def test_materials_without_qha_labels_have_md_queries(tmp_path: Path) -> None:
    states = [("id-b", 900.0, 0.0, -8.10, 10.0), ("id-b", 1100.0, 0.0, -8.20, 10.0)]
    provider = CachedResponseProvider(
        md_states_path=md_state_table(tmp_path / "states.parquet", states), md_states_per_material=4
    )
    material = primitives_without_qha(-8.0)
    out = provider(material, **draw(material_id="id-b"))
    np.testing.assert_array_equal(out["query_mode"], [2, 2])
    assert sorted(out["targets"][:, 0].round(6).tolist()) == pytest.approx([-0.2, -0.1])
    assert out["target_valid"][:, 1:].sum() == 0
    test = provider(material, **draw(material_id="id-b", query_kind="test"))
    assert test["query_temperature_K"].shape == (0,)


def test_low_theta_eff_drops_the_md_states_of_a_material(tmp_path: Path) -> None:
    primitives = cached_primitives()
    reference = primitives.reference_energy_eV_per_atom
    work = 20.0 * 9.0 * EV_A3_PER_GPA
    # The reference of id-bad is off by 0.1 eV, so theta_eff is 11 K at 150 K. The PV work of id-pv hides 20 K.
    states = [
        ("id-a", 300.0, 0.0, md_gibbs(reference, 300.0, 150.0), 10.0),
        ("id-a", 900.0, 20.0, md_gibbs(reference, 900.0, 200.0, work), 9.0),
        ("id-bad", 150.0, 0.0, md_gibbs(reference, 150.0, 150.0) - 0.1, 10.0),
        ("id-bad", 1000.0, 0.0, md_gibbs(reference, 1000.0, 150.0) - 0.1, 10.2),
        ("id-pv", 300.0, 20.0, md_gibbs(reference, 300.0, 20.0, work), 9.0),
    ]
    settings = {
        "train_queries_per_material": 2,
        "base_seed": 5,
        "md_states_path": md_state_table(tmp_path / "states.parquet", states),
        "md_states_per_material": 8,
        "md_pairs_path": md_pair_table(tmp_path / "pairs.parquet", [("id-bad", 1000.0, 10.0, 0.1, 10.2, 9.6)]),
        "md_pairs_per_material": 1,
    }
    plain = CachedResponseProvider(**settings)
    checked = CachedResponseProvider(**settings, md_min_theta_eff_K=40.0)

    def md_state_count(out: dict[str, np.ndarray]) -> int:
        return int((out["target_valid"][:, 0] & (out["query_mode"] == 2)).sum())

    kept = checked(primitives, **draw(material_id="id-a"))
    assert md_state_count(kept) == 2
    assert_same_queries(kept, plain(primitives, **draw(material_id="id-a")))
    assert md_state_count(plain(primitives, **draw(material_id="id-pv"))) == 1
    assert md_state_count(checked(primitives, **draw(material_id="id-pv"))) == 0
    assert md_state_count(plain(primitives, **draw(material_id="id-bad"))) == 2
    dropped = checked(primitives, **draw(material_id="id-bad"))
    assert md_state_count(dropped) == 0
    # The reference cancels in the pressure pair, which stays.
    assert dropped["md_pair_local_index"].shape == (1, 2)
    md_only = checked(primitives_without_qha(reference), **draw(material_id="id-bad"))
    assert md_only["query_temperature_K"].shape == (2,) and not md_only["target_valid"].any()
    assert checked.diagnostics()["md_theta_rejection_count"] == 3


def test_polymorph_partners_share_their_md_states(tmp_path: Path) -> None:
    primitives = cached_primitives()
    reference = primitives.reference_energy_eV_per_atom
    gibbs = write_polymorph_pairs(tmp_path / "polymorphs.parquet", reference)
    settings = {
        "train_queries_per_material": 2,
        "base_seed": 5,
        "md_polymorph_pairs_path": tmp_path / "polymorphs.parquet",
        "md_polymorph_states_per_pair": 3,
    }
    provider = CachedResponseProvider(**settings)
    assert provider.polymorph_partners() == {"id-a": ("id-b",), "id-b": ("id-a",)}
    anchor = provider(primitives, polymorph=("id-b", POLYMORPH_MD_ANCHOR), **draw())
    partner = provider(primitives, polymorph=("id-a", POLYMORPH_MD_PARTNER), **draw(material_id="id-b", sample_index=1))
    for out, role in ((anchor, 0), (partner, 1)):
        np.testing.assert_array_equal(out["polymorph_local_index"], np.arange(3))
        assert out["query_temperature_K"].shape == (3,) and not out["target_valid"].any()
        assert (out["query_mode"] == 2).all() and (out["polymorph_role"] == role).all()
    for key in ("query_temperature_K", "query_pressure_GPa", "polymorph_key"):
        np.testing.assert_array_equal(anchor[key], partner[key])
    for side, out in (("id-a", anchor), ("id-b", partner)):
        temperatures = out["query_temperature_K"][out["polymorph_local_index"]]
        expected = [gibbs[side][float(t)] - reference for t in temperatures]
        np.testing.assert_allclose(out["polymorph_residual"], expected, atol=1.0e-6)
        assert out["polymorph_valid"].all()

    # A material with a wrong reference energy has no valid pair labels.
    state = ("id-b", 150.0, 0.0, md_gibbs(reference, 150.0, 150.0) - 0.1, 10.0)
    checked = CachedResponseProvider(
        **settings,
        md_states_path=md_state_table(tmp_path / "states.parquet", [state]),
        md_states_per_material=1,
        md_min_theta_eff_K=40.0,
    )
    failing = checked(primitives, polymorph=("id-a", POLYMORPH_MD_PARTNER), **draw(material_id="id-b"))
    assert not failing["polymorph_valid"].any()
    assert checked(primitives, polymorph=("id-b", POLYMORPH_MD_ANCHOR), **draw())["polymorph_valid"].all()


def polymorph_of(primitives):
    """Primitives of a second phase, with 5% more thermal free energy and 1% more volume."""

    return dataclasses.replace(
        primitives,
        free_energy_eV_per_atom=np.asarray(primitives.free_energy_eV_per_atom) * 1.05,
        entropy_eV_per_atom_K=np.asarray(primitives.entropy_eV_per_atom_K) * 1.05,
        volume_A3_per_atom=np.asarray(primitives.volume_A3_per_atom) * 1.01,
    )


def assert_pair_labels(out: dict, rows: np.ndarray, primitives, columns: tuple[tuple[str, str, int], ...]) -> None:
    """The pair labels in ``rows`` are the QHA labels at their states."""

    index = out["polymorph_local_index"][rows]
    expected = derive_response_queries(
        QHAData.from_cached_primitives(primitives),
        out["query_temperature_K"][index].astype(np.float64),
        out["query_pressure_GPa"][index].astype(np.float64),
        reference_energy_eV_per_atom=primitives.reference_energy_eV_per_atom,
    )
    for name, field, column in columns:
        valid = expected.valid[:, column]
        valid_name = "polymorph_valid" if name == "polymorph_residual" else f"{name}_valid"
        np.testing.assert_array_equal(out[valid_name][rows], valid)
        np.testing.assert_allclose(out[name][rows][valid], getattr(expected, field)[valid], rtol=1e-6)


GIBBS = ("polymorph_residual", "gibbs_residual_eV_per_atom", 0)
ENTROPY = ("polymorph_entropy", "entropy_eV_per_atom_K", 2)


def test_qha_pair_stream(tmp_path: Path) -> None:
    first = cached_primitives()
    second = polymorph_of(first)
    write_polymorph_pairs(tmp_path / "polymorphs.parquet", first.reference_energy_eV_per_atom)
    pd.DataFrame(
        {"a": ["id-a", "id-a"], "b": ["id-b", "id-c"], "near_degeneracy_meV": [0.0, 10.0]}
    ).to_parquet(tmp_path / "qha_pairs.parquet")
    provider = CachedResponseProvider(
        train_queries_per_material=2,
        base_seed=5,
        md_polymorph_pairs_path=tmp_path / "polymorphs.parquet",
        md_polymorph_states_per_pair=2,
        qha_pair_table_path=tmp_path / "qha_pairs.parquet",
        qha_pair_states=6,
        qha_pair_min_temperature_K=200.0,
        qha_pair_max_temperature_K=1500.0,
        qha_pair_max_pressure_GPa=15.0,
        qha_pair_zero_pressure_fraction=0.5,
    )
    # The pairs and weights of the stream come from its own table.
    assert provider.qha_pair_partners() == {"id-a": ("id-b", "id-c"), "id-b": ("id-a",), "id-c": ("id-a",)}
    assert provider.polymorph_partners() == {"id-a": ("id-b",), "id-b": ("id-a",)}
    weights = provider.qha_pair_partner_weights(5.0, 0.05)
    assert weights["id-a"] == pytest.approx((1.0, math.exp(-2.0)))
    assert weights["id-b"] == (1.0,) and weights["id-c"] == pytest.approx((math.exp(-2.0),))
    as_anchor = {"polymorph": ("id-b", POLYMORPH_QHA_ANCHOR)}
    anchor = provider(first, **as_anchor, **draw())
    partner = provider(second, polymorph=("id-a", POLYMORPH_QHA_PARTNER), **draw(material_id="id-b"))
    for out, primitives, role in ((anchor, first, 0), (partner, second, 1)):
        assert out["query_temperature_K"].shape == (6,)
        assert (out["polymorph_role"] == role).all() and out["polymorph_stream"].all()
        assert (out["query_mode"] == 0).all() and not out["target_valid"].any()
        temperature, pressure = out["query_temperature_K"], out["query_pressure_GPa"]
        assert ((temperature >= 200.0) & (temperature <= 1500.0)).all()
        assert np.allclose(temperature % 5.0, 0.0)
        assert 0 < int((pressure == 0.0).sum()) < 6
        assert_pair_labels(out, np.arange(6), primitives, (GIBBS, ENTROPY))
    for key in ("polymorph_key", "query_temperature_K", "query_pressure_GPa"):
        np.testing.assert_array_equal(anchor[key], partner[key])
    other = provider(first, **as_anchor, **draw(draw_index=8))
    assert not np.array_equal(other["query_temperature_K"], anchor["query_temperature_K"])

    # Together with an MD pair, only the rows of the stream have its flag and entropy labels.
    md_anchor = provider(first, polymorph=("id-b", POLYMORPH_MD_ANCHOR), **draw())
    md_partner = provider(first, polymorph=("id-a", POLYMORPH_MD_PARTNER), **draw(material_id="id-b"))
    samples = [md_anchor, md_partner, anchor, partner]
    sizes = [sample["query_temperature_K"].shape[0] for sample in samples]
    mixed = _polymorph_pair_batch(samples, np.cumsum([0, *sizes[:-1]]))
    stream = mixed["polymorph_qha_stream"].numpy()
    assert int(stream.sum()) == 6 and int((~stream).sum()) == 2
    valid = mixed["polymorph_ds_valid"].numpy()
    assert valid.any() and not valid[~stream].any()
    order = np.argsort(anchor["polymorph_key"])
    difference = (partner["polymorph_entropy"] - anchor["polymorph_entropy"])[order]
    np.testing.assert_allclose(
        mixed["polymorph_ds"].numpy()[valid], difference[valid[stream]], rtol=1e-5
    )
    # A temperature that the grid of one side lacks has no labels.
    coarse = dataclasses.replace(
        first,
        temperatures_K=np.asarray(first.temperatures_K)[::40],
        free_energy_eV_per_atom=np.asarray(first.free_energy_eV_per_atom)[::40],
        entropy_eV_per_atom_K=np.asarray(first.entropy_eV_per_atom_K)[::40],
    )
    sparse = provider(coarse, **as_anchor, **draw())
    on_grid = np.isin(sparse["query_temperature_K"].astype(np.float64), coarse.temperatures_K)
    assert not sparse["polymorph_valid"][~on_grid].any()


def pair_dataset(root: Path) -> tuple[CachedQHADataset, dict[str, dict[float, float]]]:
    write_cache(root / "cache")
    gibbs = write_polymorph_pairs(root / "polymorphs.parquet", -3.0)
    provider = CachedResponseProvider(
        train_queries_per_material=2,
        base_seed=3,
        md_polymorph_pairs_path=root / "polymorphs.parquet",
        md_polymorph_states_per_pair=3,
    )
    return CachedQHADataset(root / "cache", split="train", query_provider=provider), gibbs


def assert_matched_pairs(batch: dict, gibbs: dict[str, dict[float, float]]) -> None:
    """The six pair rows of a batch join equal states and hold G(partner) - G(anchor)."""

    pairs = batch["polymorph_pair_query_index"]
    assert pairs.shape == (6, 2)
    for key in ("query_temperature_K", "query_pressure_GPa", "query_mode"):
        assert torch.equal(batch[key][pairs[:, 0]], batch[key][pairs[:, 1]])
    names = [batch["material_id"][int(g)] for g in batch["query_to_graph"][pairs[:, 0]]]
    temperatures = batch["query_temperature_K"][pairs[:, 0]].tolist()
    sign = {"id-a": 1.0, "id-b": -1.0}
    expected = [
        sign[name] * (gibbs["id-b"][t] - gibbs["id-a"][t])
        for name, t in zip(names, temperatures, strict=True)
    ]
    np.testing.assert_allclose(batch["polymorph_dg"].numpy(), expected, atol=1.0e-6)
    assert batch["polymorph_valid"].all()


def test_polymorph_pairs_in_a_batch(tmp_path: Path) -> None:
    dataset, gibbs = pair_dataset(tmp_path)
    inner = ClusterBalancedSampler(dataset.representative_ids, seed=3)
    sampler = PolymorphPairSampler(
        inner, seed=3, md_partners=([[1], [0]], [[1.0], [1.0]]), md_family_balance=1.0
    )
    (indices,) = list(AtomBudgetBatchSampler(sampler, [2, 3], max_atoms=64, max_structures=8))
    roles = [index[3] if len(index) == 4 else None for index in indices]
    assert roles == [None, POLYMORPH_MD_ANCHOR, POLYMORPH_MD_PARTNER] * 2  # each draw is followed by a pair
    items = [dataset[index] for index in indices]
    for item, role in zip(items, roles, strict=True):
        if role is None:
            assert "polymorph_local_index" not in item and item["target_valid"].any()
        else:  # the shared states only
            assert item["query_temperature_K"].shape == (3,) and not item["target_valid"].any()
    batch = collate_cached_qha(items)
    assert_matched_pairs(batch, gibbs)
    pairs, graphs = batch["polymorph_pair_query_index"], batch["query_to_graph"]
    assert set(graphs[pairs[:, 0]].tolist()) == {1, 4} and set(graphs[pairs[:, 1]].tolist()) == {2, 5}


def test_weights_of_near_degenerate_partners(tmp_path: Path) -> None:
    rows = [
        # A sign change between 600 and 900 K at zero pressure: near-degeneracy 0.
        ("id-a", "id-b", 0.0, 300.0, 0.004),
        ("id-a", "id-b", 0.0, 600.0, 0.001),
        ("id-a", "id-b", 0.0, 900.0, -0.002),
        ("id-a", "id-b", 5.0, 300.0, 0.100),
        # 8 meV at zero pressure. The state at 5 GPa does not count.
        ("id-a", "id-c", 0.0, 300.0, -0.020),
        ("id-a", "id-c", 0.0, 900.0, -0.008),
        ("id-a", "id-c", 5.0, 300.0, 0.0),
        # No state at zero pressure: 30 meV at the lowest one, 2 GPa.
        ("id-b", "id-c", 2.0, 300.0, 0.030),
        ("id-b", "id-c", 8.0, 300.0, 0.0),
    ]
    table = pd.DataFrame(rows, columns=["a", "b", "pressure_GPa", "temperature_K", "dg"])
    table["g_a_eV_per_atom"] = -5.0
    table["g_b_eV_per_atom"] = -5.0 + table.pop("dg")
    table.to_parquet(tmp_path / "polymorphs.parquet")
    provider = CachedResponseProvider(
        md_polymorph_pairs_path=tmp_path / "polymorphs.parquet", md_polymorph_states_per_pair=2
    )
    assert provider.polymorph_near_degeneracy() == pytest.approx(
        {("id-a", "id-b"): 0.0, ("id-a", "id-c"): 8.0, ("id-b", "id-c"): 30.0}
    )
    near = math.exp(-8.0 / 5.0)
    weights = provider.polymorph_partner_weights(5.0, 0.05)
    assert provider.polymorph_partners()["id-a"] == ("id-b", "id-c")
    assert weights["id-a"] == pytest.approx((1.0, near))
    assert weights["id-b"] == pytest.approx((1.0, 0.05))  # exp(-30 / 5) is below the floor
    assert provider.polymorph_partner_weights(20.0, 0.5)["id-c"] == pytest.approx((math.exp(-8.0 / 20.0), 0.5))

    # Rows of a training set without id-b.
    partners, weights = partner_rows(["id-c", "id-a", "id-d"], provider.polymorph_partners(), weights)
    assert partners == [[1], [0], []]
    assert weights == [pytest.approx(row) for row in ([near], [near], [])]


def test_fixed_targets_are_cached(tmp_path: Path) -> None:
    spec = {"layout": "fixed_cartesian", "temperature_K": [1000.0], "pressure_GPa": [0.0]}
    arguments = draw(query_kind="validation", query_spec=spec)
    provider = CachedResponseProvider(fixed_cache_root=tmp_path, lazy_fixed_splits=("validation",))
    first = provider(cached_primitives(), **arguments)
    path = fixed_target_cache_path(tmp_path, material_id="id-a", query_kind="validation", query_spec=spec)
    assert path.is_file()
    assert_same_queries(provider(cached_primitives(), **arguments), first)
    assert provider.diagnostics()["fixed_cache_write_count"] == 1
    assert provider.diagnostics()["fixed_cache_hit_count"] == 1
    # Missing targets of a split that is not lazy are an error.
    strict = CachedResponseProvider(fixed_cache_root=tmp_path / "other", lazy_fixed_splits=())
    with pytest.raises(FileNotFoundError, match="cache_fixed_targets"):
        strict(cached_primitives(), **arguments)
    # Targets of other QHA data are refused.
    with np.load(path) as archive:
        stored = dict(archive)
    np.savez_compressed(path, **stored | {"primitive_digest": np.asarray("0" * 64)})
    with pytest.raises(ValueError, match="primitive_digest"):
        provider(cached_primitives(), **arguments)


def test_cache_fixed_targets(tmp_path: Path) -> None:
    cache_root, fixed_root = tmp_path / "cache", tmp_path / "fixed"
    write_cache(cache_root, ("validation", "validation"))
    options = {"cache_root": cache_root, "fixed_cache_root": fixed_root, "split": "validation", "overwrite": False}
    ranks = [cache_rank(SimpleNamespace(**options, rank=rank, world_size=2)) for rank in (0, 1)]
    assert [rank["fixed_cache_write_count"] for rank in ranks] == [1, 1]
    again = cache_rank(SimpleNamespace(**options, rank=0, world_size=1))
    assert again["record_count"] == again["fixed_cache_hit_count"] == 2
    spec = json.loads((cache_root / "manifest.json").read_text())["query_specs"]["validation"]
    digest = fixed_target_digest("validation", spec)
    assert again["query_digest"] == digest and (fixed_root / "validation" / digest).is_dir()
    assert (fixed_root / "_runs" / "validation" / digest / "rank-00001.json").is_file()


TABLE_SETTINGS = {
    "train_queries_per_material": 3,
    "base_seed": 5,
    "max_resample_attempts": 6,
    "classical_queries_per_material": 2,
}


def test_precomputed_queries_equal_the_online_ones(tmp_path: Path) -> None:
    write_cache(tmp_path / "cache")
    maker = CachedResponseProvider(**TABLE_SETTINGS)
    dataset = CachedQHADataset(tmp_path / "cache", split="train", query_provider=maker)
    table = tmp_path / "queries"
    write_precomputed_epoch(table, 1, 12, evaluate_draws(maker, dataset, 1, [(0, 4), (1, 9)]))
    manifest = {"settings": maker.training_query_settings(dataset.query_spec)}
    (table / "manifest.json").write_text(json.dumps(manifest))

    online = CachedResponseProvider(**TABLE_SETTINGS)
    stored = CachedResponseProvider(**TABLE_SETTINGS, precomputed_root=table)
    computed = []
    compute = stored.qha_training_queries

    def counted(*args, **kwargs):
        computed.append(kwargs["draw_index"])
        return compute(*args, **kwargs)

    stored.qha_training_queries = counted
    # Two stored draws, one that the table lacks, and a stored position with another material.
    for row, position in ((0, 4), (1, 9), (1, 5), (1, 4)):
        primitives = dataset._primitives(dataset._chunk(CHUNK), row)
        arguments = draw(
            material_id=dataset.rows[row]["material_id"],
            sample_index=row,
            draw_index=position,
            query_spec=dataset.query_spec,
        )
        for provider in (online, stored):
            provider.set_epoch(1)
        assert_same_queries(stored(primitives, **arguments), online(primitives, **arguments))
    assert computed == [5, 4]
    assert stored.diagnostics() == online.diagnostics()
    for change in ({"base_seed": 6}, {"classical_queries_per_material": 1}):
        other = CachedResponseProvider(**TABLE_SETTINGS | change, precomputed_root=table)
        with pytest.raises(ValueError, match="other settings"):
            other(primitives, **arguments)


def test_batched_queries_equal_the_online_ones(tmp_path: Path) -> None:
    write_cache(tmp_path / "cache")
    provider = CachedResponseProvider(**TABLE_SETTINGS)
    dataset = CachedQHADataset(tmp_path / "cache", split="train", query_provider=provider)
    draws = [(position % 2, position) for position in range(12)]
    builder = FastQueryBuilder(provider, dataset)
    entries = {entry[0]: entry for entry in builder.evaluate_epoch(2, draws)}
    builder.close()
    for position, *expected, queries, counts in evaluate_draws(provider, dataset, 2, draws):
        entry = entries[position]
        assert list(entry[1:4]) == expected and list(entry[5]) == counts
        assert entry[4].keys() == queries.keys()
        for name, value in queries.items():
            np.testing.assert_allclose(entry[4][name], value, rtol=0.0, atol=1e-16, err_msg=name)
