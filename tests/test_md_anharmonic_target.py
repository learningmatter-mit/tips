"""Anharmonic targets G_MD - G_cQHA: the builder, the provider's targets of drawn MD states, and the training loss."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from cached_data import draw, primitives_of, qha_arrays, write_cache

from tips.data import (
    CACHE_LABEL_FIELDS,
    MD_ANHARMONIC_TARGET_FIELD,
    CachedQHAPrimitives,
    collate_cached_qha,
)
from tips.fit.cache import build_md_anharmonic_targets as builder
from tips.fit.cache import qha_source as source
from tips.fit.cache.files import sha256_file
from tips.model import ModelConfig, ThermoModel
from tips.thermo import ThermoOutput
from tips.training import (
    ExperimentConfig,
    LoaderConfig,
    TrainingConfig,
    md_anharmonic_target_losses,
    md_anharmonic_target_rows,
    train,
    with_md_anharmonic_companions,
)

CachedResponseProvider = source.CachedResponseProvider
QHAData = source.QHAData
KB = source.KB_EV_PER_K
def _primitives(
    volume_range: tuple[float, float] = (8.8, 11.6), nodes: int = 13
) -> CachedQHAPrimitives:
    """QHA data of the classical spectrum theta(V) = 400 K (V/10)^-1.5 on a Vinet E(V) with V0 = 10 A^3.

    The entropy is the classical one at every temperature, so theta is recovered exactly.
    """

    volume = np.linspace(*volume_range, nodes)
    center = int(np.argmin(np.abs(volume - 10.0)))
    arrays = qha_arrays(volume, strain=(np.arange(nodes) - center) * 0.01)
    temperatures = arrays["temperatures_K"]
    log_theta = np.log(400.0) - 1.5 * np.log(volume / 10.0)
    positive = temperatures > 0.0
    log_t = np.log(np.where(positive, temperatures, 1.0))[:, None]
    arrays["entropy_ev_per_atom_K"] = np.where(
        positive[:, None], 3.0 * KB * (1.0 + log_t - log_theta[None, :]), 0.0
    )
    zero_point = 0.01 - 0.001 * (volume - 10.0)
    arrays["free_energy_ev_per_atom"] = zero_point[None, :] + np.where(
        positive[:, None], 3.0 * KB * temperatures[:, None] * (log_theta[None, :] - log_t), 0.0
    )
    return primitives_of(arrays)


def test_builder_matches_the_classical_labels_of_the_provider() -> None:
    primitives = _primitives()
    provider = CachedResponseProvider(classical_queries_per_material=4)
    temperatures = np.array([300.0, 1500.0, 1500.0, 3000.0])
    pressures = np.array([0.0, 0.0, 7.5, 20.0])
    result = {
        "query_temperature_K": temperatures.astype(np.float32),
        "query_pressure_GPa": pressures.astype(np.float32),
        "targets": np.zeros((4, len(CACHE_LABEL_FIELDS)), dtype=np.float32),
        "target_valid": np.zeros((4, len(CACHE_LABEL_FIELDS)), dtype=np.bool_),
    }
    qha = provider._source_qha(primitives)
    classical = provider._append_classical_queries(
        result, qha, primitives.reference_energy_eV_per_atom
    )
    expected = classical["targets"][4:, 0].astype(np.float64)
    expected_valid = classical["target_valid"][4:, 0]
    labels = builder.classical_state_labels(primitives, temperatures, pressures)
    assert expected_valid.all()
    np.testing.assert_array_equal(labels["fit_valid"] & labels["inside_grid"], expected_valid)
    residual = (labels["g_cqha_eV_per_atom"] - primitives.reference_energy_eV_per_atom).astype(
        np.float32
    )
    np.testing.assert_array_equal(residual, expected.astype(np.float32))
    np.testing.assert_allclose(
        labels["g_cqha_eV_per_atom"] - primitives.reference_energy_eV_per_atom,
        expected,
        rtol=0.0,
        atol=1e-7,
    )
    # On the temperature grid the surfaces are those of QHAData.classical_harmonic.
    log_theta = source._node_log_mean_phonon_temperature(qha)
    exact = builder.classical_surfaces(qha, log_theta, np.array([1500.0]))
    grid = qha.classical_harmonic()
    np.testing.assert_array_equal(
        exact.free_energy_eV_per_atom[0], grid.free_energy_eV_per_atom[300]
    )


def _reference_classical_qha(
    primitives: CachedQHAPrimitives, temperature: float
) -> tuple[float, float, bool]:
    """G, V and whether V is inside the grid, from one Vinet fit over all nodes at a linearly interpolated F(T)."""

    qha = QHAData.from_cached_primitives(primitives).classical_harmonic()
    temps, volumes = qha.temperatures_K, qha.volume_A3_per_atom
    free = np.array(
        [
            np.interp(temperature, temps, qha.free_energy_eV_per_atom[:, j])
            for j in range(volumes.size)
        ]
    )
    fit = source.fit_vinet(volumes, qha.energy_eV_per_atom + free)
    inside = bool(volumes.min() <= fit.volume_A3_per_atom <= volumes.max())
    return fit.energy_eV_per_atom, fit.volume_A3_per_atom, inside


def test_builder_matches_a_single_fit_over_all_nodes() -> None:
    primitives = _primitives()
    temperatures = np.array([250.0, 812.5, 1500.0, 2213.0])
    labels = builder.classical_state_labels(primitives, temperatures, np.zeros(4))
    for index, temperature in enumerate(temperatures):
        g, v, inside = _reference_classical_qha(primitives, float(temperature))
        assert inside and labels["inside_grid"][index]
        # The interpolation in T is second order in the 5 K step.
        assert labels["g_cqha_eV_per_atom"][index] == pytest.approx(g, abs=2e-5)
        assert labels["v_cqha_A3_per_atom"][index] == pytest.approx(v, rel=2e-4)
    # The Grueneisen parameter of 1.5 gives a positive thermal expansion.
    assert np.all(np.diff(labels["v_cqha_A3_per_atom"]) > 0.0)


def test_builder_masks_states_outside_the_grid() -> None:
    narrow = _primitives(volume_range=(9.6, 10.4), nodes=9)
    labels = builder.classical_state_labels(narrow, [300.0, 3000.0, 4100.0, 300.0], [0.0, 0.0, 0.0, 45.0])
    assert labels["fit_valid"][0] and labels["inside_grid"][0]
    # At 3000 K the volume is above 10.4 A^3.
    assert labels["fit_valid"][1] and not labels["inside_grid"][1]
    assert not labels["fit_valid"][2:].any() and np.isnan(labels["g_cqha_eV_per_atom"][2:]).all()


def _md_tables(tmp_path: Path) -> tuple[Path, Path]:
    """A state table of three training materials and a test one, and targets for all but the multi-state rows."""

    rows = []
    for material, temperatures in (
        ("m-a", (300.0, 600.0, 900.0, 1200.0, 1500.0)),
        ("m-b", (400.0, 800.0)),
        ("m-c", (500.0, 1000.0, 1500.0)),
        ("m-t", (300.0, 600.0)),
    ):
        for index, temperature in enumerate(temperatures):
            for pressure in (0.0, 10.0):
                rows.append(
                    {
                        "material_id": material,
                        "temperature_K": temperature + 0.137 * index,
                        "pressure_GPa": pressure,
                        "g_eV_per_atom": -3.0 - 1e-4 * temperature - 0.01 * pressure,
                        "multi_state": material == "m-b" and index == 1,
                        "split": "test" if material == "m-t" else "train",
                        "weight": 0.5 if material == "m-c" else 1.0,
                    }
                )
    states = pd.DataFrame(rows)
    path = tmp_path / "md_states.parquet"
    states.to_parquet(path, index=False)
    targets = states[["material_id", "temperature_K", "pressure_GPa"]].copy()
    targets.insert(0, "row", np.arange(len(targets), dtype=np.int64))
    targets["target_eV_per_atom"] = np.where(
        states.multi_state,
        np.nan,
        1e-3 * (np.arange(len(states)) + 1.0) * np.where(states.pressure_GPa > 0, -1, 1),
    )
    root = tmp_path / "targets"
    root.mkdir()
    targets.to_parquet(root / builder.TARGET_FILENAME, index=False)
    manifest = {
        "md_states_sha256": sha256_file(path),
        "md_states_rows": len(states),
        "cache_configuration_digest": "x",
        "target_rule": builder.TARGET_RULE,
    }
    (root / builder.MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return path, root


def _provider_settings(md_states: Path, **changes: object) -> dict[str, object]:
    return {
        "train_queries_per_material": 4,
        "base_seed": 7,
        "classical_queries_per_material": 2,
        "md_states_path": md_states,
        "md_states_per_material": 3,
    } | changes


def _call(provider: CachedResponseProvider, material: str, index: int) -> dict:
    return dict(provider(_primitives(), **draw(material_id=material, sample_index=1, draw_index=index)))


@pytest.mark.parametrize("weights", [None, "weight"])
def test_provider_targets_of_the_drawn_states(tmp_path: Path, weights: str | None) -> None:
    md_states, root = _md_tables(tmp_path)
    settings = _provider_settings(md_states, md_label_weight_column=weights)
    off = CachedResponseProvider(**settings)
    on = CachedResponseProvider(**settings, md_anharmonic_target_path=root)
    table = pd.read_parquet(md_states)
    target = pd.read_parquet(root / builder.TARGET_FILENAME)
    lookup = {
        (m, round(t, 6), p): v
        for m, t, p, v in zip(
            target.material_id, target.temperature_K, target.pressure_GPa, target.target_eV_per_atom
        )
    }
    seen = 0
    for material in ("m-a", "m-b", "m-c"):
        for index in range(6):
            expected, actual = _call(off, material, index), _call(on, material, index)
            assert MD_ANHARMONIC_TARGET_FIELD not in expected
            assert set(actual) == set(expected) | {MD_ANHARMONIC_TARGET_FIELD}
            for key, value in expected.items():
                np.testing.assert_array_equal(actual[key], value)
            field = actual[MD_ANHARMONIC_TARGET_FIELD]
            assert field.dtype == np.float32 and field.shape == actual["query_temperature_K"].shape
            md = actual["query_mode"] == 2
            assert np.isnan(field[~md]).all()
            for t, p, v in zip(
                actual["query_temperature_K"][md], actual["query_pressure_GPa"][md], field[md]
            ):
                match = table[
                    (table.material_id == material)
                    & np.isclose(table.temperature_K, t, atol=1e-3)
                    & (table.pressure_GPa == p)
                ]
                assert len(match) == 1
                wanted = lookup[(material, round(float(match.temperature_K.iloc[0]), 6), float(p))]
                if math.isnan(wanted):
                    assert math.isnan(v)
                else:
                    assert v == pytest.approx(wanted, rel=1e-6)
                    seen += 1
    assert seen > 10
    spec = {"pressure_range_GPa": [0.0, 40.0]}
    assert on.training_query_settings(spec) == off.training_query_settings(spec)


def test_provider_refuses_targets_of_another_state_table(tmp_path: Path) -> None:
    md_states, root = _md_tables(tmp_path)
    table = pd.read_parquet(md_states)
    table.loc[0, "g_eV_per_atom"] += 1e-3
    other = tmp_path / "other.parquet"
    table.to_parquet(other, index=False)
    with pytest.raises(ValueError, match="another MD state table"):
        CachedResponseProvider(**_provider_settings(other), md_anharmonic_target_path=root)


def _sample(queries: int, target: np.ndarray | None) -> dict:
    sample = {
        "material_id": "m",
        "representative_id": "m",
        "cluster_size": 1,
        "node_embeddings": torch.zeros(2, 4, 8),
        "atomic_numbers": torch.tensor([8, 14]),
        "positions_A": torch.zeros(2, 3),
        "cell_A": torch.eye(3),
        "pbc": torch.ones(3, dtype=torch.bool),
        "edge_index": torch.tensor([[0, 1], [1, 0]]),
        "edge_vectors_A": torch.zeros(2, 3),
        "cell_offsets": torch.zeros(2, 3),
        "static_energy_eV_per_atom": torch.tensor(0.0),
        "qha_reference_energy_eV_per_atom": torch.tensor(0.0),
        "foundation_alignment_error_eV_per_atom": torch.tensor(0.0),
        "melting_point_K": torch.tensor(1000.0),
        "query_temperature_K": torch.full((queries,), 300.0),
        "query_pressure_GPa": torch.zeros(queries),
        "targets": torch.zeros(queries, len(CACHE_LABEL_FIELDS)),
        "target_valid": torch.zeros(queries, len(CACHE_LABEL_FIELDS), dtype=torch.bool),
    }
    if target is not None:
        sample[MD_ANHARMONIC_TARGET_FIELD] = torch.as_tensor(target, dtype=torch.float32)
    return sample


def test_collation_fills_samples_without_targets_with_nan() -> None:
    batch = collate_cached_qha([_sample(2, None), _sample(3, np.array([np.nan, 2e-3, -1e-3]))])
    values = batch[MD_ANHARMONIC_TARGET_FIELD]
    assert values.shape == (5,) and values.dtype == torch.float32
    assert torch.isnan(values[:3]).all() and values[3].item() == pytest.approx(2e-3)
    assert MD_ANHARMONIC_TARGET_FIELD not in collate_cached_qha([_sample(2, None)])


def _batch() -> dict:
    return {
        "query_temperature_K": torch.tensor([300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0]),
        "query_pressure_GPa": torch.tensor([0.0, 0.0, 5.0, 0.0, 0.0, 0.0]),
        "query_to_graph": torch.tensor([0, 0, 0, 1, 1, 1]),
        "query_mode": torch.tensor([0, 2, 2, 1, 2, 2]),
        MD_ANHARMONIC_TARGET_FIELD: torch.tensor([1e-3, 2e-3, 3e-3, 4e-3, math.nan, -6e-3]),
    }


def test_rows_with_a_target() -> None:
    batch = _batch()
    rows, target = md_anharmonic_target_rows(batch)
    assert rows.tolist() == [1, 5] and target.tolist() == pytest.approx([2e-3, -6e-3])
    del batch[MD_ANHARMONIC_TARGET_FIELD]
    rows, target = md_anharmonic_target_rows(batch)
    assert rows.numel() == 0 and target.numel() == 0


def test_companion_queries_are_classical_harmonic_at_the_same_states() -> None:
    batch = _batch()
    model_batch = {
        **batch,
        "query_temperature_K": torch.cat((batch["query_temperature_K"], torch.tensor([50.0]))),
        "query_pressure_GPa": torch.cat((batch["query_pressure_GPa"], torch.tensor([30.0]))),
        "query_to_graph": torch.cat((batch["query_to_graph"], torch.tensor([1]))),
        "query_mode": torch.cat((batch["query_mode"], torch.tensor([3]))),
    }
    rows = torch.tensor([1, 5])
    out = with_md_anharmonic_companions(model_batch, batch, rows)
    assert out["query_temperature_K"][:7].equal(model_batch["query_temperature_K"])
    assert out["query_temperature_K"][7:].tolist() == [600.0, 1800.0]
    assert out["query_pressure_GPa"][-2:].tolist() == [0.0, 0.0]
    assert out["query_to_graph"][-2:].tolist() == [0, 1]
    assert out["query_mode"].tolist() == [0, 2, 2, 1, 2, 2, 3, 1, 1]


def _output(gibbs: torch.Tensor) -> ThermoOutput:
    zeros = torch.zeros_like(gibbs)
    return ThermoOutput(gibbs, zeros, zeros, zeros, zeros, zeros)


def test_huber_loss_is_quadratic_below_delta_and_l1_above() -> None:
    labeled = torch.tensor([0.0, 0.0105, 0.0, 0.0, 0.0, -0.0049], requires_grad=True)
    companion = torch.tensor([0.0100, -0.0040], requires_grad=True)
    rows, target = torch.tensor([1, 5]), torch.tensor([0.0, -0.0040])
    loss, terms, count = md_anharmonic_target_losses(_output(labeled), _output(companion), rows, target)
    # The errors are 0.5 meV (0.5 e^2 / delta) and 3.1 meV (e - delta / 2).
    expected = (0.5 * 0.0005**2 / 1e-3 + (0.0031 - 0.0005)) / 2.0
    assert count == 2 and float(loss) == pytest.approx(expected, rel=1e-5)
    assert float(terms["md_anh_l1"]) == pytest.approx((0.0005 + 0.0031) / 2.0, rel=1e-5)
    assert float(terms["md_anh_bias"]) == pytest.approx((0.0005 + 0.0031) / 2.0, rel=1e-5)
    loss.backward()
    # The gradient is e / delta below delta and sign(e) above it, over the count.
    assert labeled.grad[1].item() == pytest.approx(0.5 * 0.5, rel=1e-4)
    assert labeled.grad[5].item() == pytest.approx(0.5, rel=1e-4)
    assert companion.grad.tolist() == pytest.approx([-0.25, -0.5], rel=1e-4)
    assert labeled.grad[[0, 2, 3, 4]].abs().sum() == 0.0
    empty, empty_terms, none = md_anharmonic_target_losses(_output(labeled), None, rows[:0], target[:0])
    assert none == 0 and float(empty) == 0.0 and empty.requires_grad
    assert set(empty_terms) == set(terms)


def test_target_gradient_reaches_the_anharmonic_columns() -> None:
    torch.manual_seed(0)
    config = ModelConfig(
        hidden_dim=8,
        num_rbf=4,
        num_layers=1,
        backend="torch",
        thermal_basis="spectral",
        eos_form="gruneisen",
        anharmonic=True,
        anharmonic_offset=True,
        anharmonic_volume_coupling=True,
        zero_point="include",
    )
    model = ThermoModel(config).eval()
    embeddings = torch.randn(3, 4, config.embedding_dim)
    numbers = torch.tensor([8, 14, 8])
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    vectors = torch.randn(4, 3)
    coefficients = model.encode(
        embeddings, numbers, edges, vectors, torch.zeros(3, dtype=torch.long)
    )
    zero_pressure = coefficients.zero_pressure.detach().clone().requires_grad_(True)
    eos = coefficients.equation_of_state.detach().clone().requires_grad_(True)
    leaf = coefficients._replace(zero_pressure=zero_pressure, equation_of_state=eos)
    temperature = torch.tensor([800.0, 800.0])
    output = model.evaluate(
        leaf, temperature, torch.zeros(2), torch.zeros(2, dtype=torch.long), torch.tensor([2, 1])
    )
    difference = output.gibbs_residual_eV_per_atom[0] - output.gibbs_residual_eV_per_atom[1]
    difference.backward()
    anharmonic = slice(8, zero_pressure.shape[1])
    assert zero_pressure.grad[:, anharmonic].abs().sum() > 0.0
    # The other columns have a second-order gradient from the relaxation.
    assert zero_pressure.grad[:, :8].abs().max() < 0.1 * zero_pressure.grad[:, anharmonic].abs().max()


class _AnharmonicProvider:
    """One quantum, one classical and three MD queries per draw, with anharmonic targets of the MD ones."""

    md_anharmonic_target_path = "synthetic"

    def set_epoch(self, epoch: int) -> None:
        del epoch

    def __call__(self, primitives, *, material_id, sample_index, draw_index, query_kind, **_):
        del primitives, sample_index
        index = ord(material_id[-1])
        if query_kind != "train":
            temperature, pressure, mode = np.array([600.0]), np.array([0.0]), None
        else:
            temperature = np.array(
                [300.0 + 100.0 * (int(draw_index) % 5), 900.0, 700.0, 1300.0, 1300.0]
            )
            pressure = np.array([0.5 * (int(draw_index) % 3), 2.0, 0.0, 0.0, 4.0])
            mode = np.array([0, 1, 2, 2, 2])
        targets = np.zeros((temperature.size, len(CACHE_LABEL_FIELDS)))
        targets[:, 0] = -1.0e-5 * (1.0 + index % 3) * temperature
        targets[:, 1] = 10.0 + 0.5 * (index % 2) + 1.0e-4 * temperature - 0.05 * pressure
        valid = np.zeros(targets.shape, dtype=np.bool_)
        valid[:, :2] = True
        out = {
            "query_temperature_K": temperature,
            "query_pressure_GPa": pressure,
            "targets": targets,
            "target_valid": valid,
        }
        if mode is not None:
            out["query_mode"] = mode
            out[MD_ANHARMONIC_TARGET_FIELD] = np.array(
                [np.nan, np.nan, -2e-3 * (1 + index % 2), -6e-3, 1e-3], dtype=np.float32
            )
        return out


def _experiment(cache: Path, **training: object) -> ExperimentConfig:
    defaults = {
        "max_steps": 12,
        "warmup_steps": 2,
        "validation_interval": 6,
        "log_interval": 1,
        "gradient_skip_factor": 50.0,
    }
    model = ModelConfig(
        hidden_dim=8,
        num_rbf=4,
        num_layers=1,
        backend="torch",
        thermal_basis="spectral",
        eos_form="gruneisen",
        anharmonic=True,
        anharmonic_offset=True,
        anharmonic_volume_coupling=True,
        zero_point="include",
    )
    weight = float(training.get("md_anharmonic_target_weight", 0.0))
    provider = (
        {"md_anharmonic_target_path": "synthetic", "md_states_path": "synthetic", "md_states_per_material": 2}
        if weight > 0.0
        else {}
    )
    return ExperimentConfig(
        cache_root=cache,
        model=model,
        loader=LoaderConfig(max_atoms=64, max_structures=2, num_workers=0, pin_memory=False),
        training=TrainingConfig(**(defaults | training)),
        provider=provider,
    )


def _records(run: Path) -> list[dict]:
    return [
        {key: value for key, value in record.items() if key != "time_unix"}
        for record in map(json.loads, (run / "train.jsonl").read_text().splitlines())
        if record["event"] == "train"
    ]


def test_training_with_anharmonic_targets(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    write_cache(cache, ("train",) * 4 + ("validation",) * 2)
    physics = {"physics_classical_queries_per_structure": 2, "physics_mechanical_weight": 1.0}
    with pytest.warns(UserWarning, match="unused"):
        train(
            _experiment(cache, **physics),
            run_dir=tmp_path / "off",
            query_provider=_AnharmonicProvider(),
        )
    train(
        _experiment(cache, **physics, md_anharmonic_target_weight=1.0),
        run_dir=tmp_path / "on",
        query_provider=_AnharmonicProvider(),
    )
    off, on = _records(tmp_path / "off"), _records(tmp_path / "on")
    assert len(on) == 12
    for record in on:
        terms = record["field_l1"]
        assert terms["md_anh_l1"] > 0.0 and terms["md_anh_huber"] > 0.0
        # Two MD states per draw are at zero pressure.
        assert record["valid_counts"]["md_anh"] % 2 == 0 and record["valid_counts"]["md_anh"] > 0
    # The companion queries do not change the first forward pass.
    assert on[0]["field_l1"]["gibbs_residual_eV_per_atom"] == pytest.approx(
        off[0]["field_l1"]["gibbs_residual_eV_per_atom"], rel=1e-6
    )
    assert (
        on[-1]["field_l1"]["gibbs_residual_eV_per_atom"]
        != off[-1]["field_l1"]["gibbs_residual_eV_per_atom"]
    )


def _two_rank_worker(rank: int, store: str, results: str) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    try:
        labeled = torch.tensor([0.0, 0.004, -0.002], requires_grad=True)
        companion = torch.tensor([0.001, 0.0005], requires_grad=True)
        if rank == 0:  # errors of 3 meV (linear) and -0.5 meV (quadratic)
            rows, target = torch.tensor([1, 2]), torch.tensor([0.0, -0.002])
            loss, terms, count = md_anharmonic_target_losses(_output(labeled), _output(companion), rows, target)
        else:  # no state with a target
            loss, terms, count = md_anharmonic_target_losses(
                _output(labeled), None, torch.zeros(0, dtype=torch.long), torch.zeros(0)
            )
        loss.backward()
        Path(results, f"rank{rank}.json").write_text(
            json.dumps(
                {
                    "loss": float(loss.detach()),
                    "count": count,
                    "l1": float(terms["md_anh_l1"]),
                    "grad": labeled.grad.tolist(),
                }
            )
        )
    finally:
        dist.destroy_process_group()


def test_loss_is_normalized_over_the_global_batch(tmp_path: Path) -> None:
    from torch import multiprocessing

    multiprocessing.spawn(_two_rank_worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2)
    first, second = (json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1))
    huber = (0.003 - 0.0005) + 0.5 * 0.0005**2 / 1e-3  # |e| - delta/2 and e^2 / (2 delta)
    # The loss of a rank is its sum times world size / global count, so the average over ranks is the global mean.
    assert first["count"] == second["count"] == 2
    assert first["loss"] == pytest.approx(huber * 2 / 2, rel=1e-5) and second["loss"] == 0.0
    assert 0.5 * (first["loss"] + second["loss"]) == pytest.approx(huber / 2, rel=1e-5)
    assert (
        first["l1"] == pytest.approx(second["l1"]) == pytest.approx((0.003 + 0.0005) / 2, rel=1e-5)
    )
    assert second["grad"] == [0.0, 0.0, 0.0]
