"""The inference API: loading, relaxation, predictions, intervals and the model package."""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from torch import nn

from tips import api, package
from tips.api import (
    PRETRAINED_MODELS,
    STATISTICS,
    EnsemblePrediction,
    EnsemblePredictor,
    ThermoPredictor,
    load_ensemble,
    load_pretrained,
)
from tips.api.relaxation import _cell_filter
from tips.checkpoint import overlay_digest, save_model_bundle
from tips.data import CACHE_FORMAT_VERSION, CachedQHADataset
from tips.features import (
    FOUNDATION_MAX_ATOMIC_NUMBER,
    FeatureSpec,
    assemble_embeddings,
    atom_batches,
    check_structure,
    extract_features,
)
from tips.fit.cache import build_l2_sidecar, build_layer_sidecar, build_sidecar, prepare_cache
from tips.fit.train import uq, uq_risk
from tips.foundation import FrozenBatch
from tips.model import ModelConfig, ThermoModel
from tips.uncertainty import (
    CALIBRATED_FIELDS,
    DSPRiskModel,
    IntervalCalibrator,
    pooled_risk_features,
)


class FakeFoundation:
    def encode(self, structures):
        counts = torch.tensor([len(atoms) for atoms in structures], dtype=torch.long)
        total = int(counts.sum())
        return FrozenBatch(
            embeddings=torch.zeros(total, 4, 128),
            batch=torch.repeat_interleave(torch.arange(len(structures)), counts),
            atom_counts=counts,
            static_energy_eV=-2.0 * counts.float(),
        )


class FakeBlock(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x * (1.0 + 0.3 * self.index)) * (1.0 + self.index) + 0.01 * self.index


class FakeUMA:
    """Deterministic stand-in for FrozenFoundation with four backbone blocks.

    The features depend on the elements and the atom order only, not on the geometry."""

    def __init__(self) -> None:
        self.backbone = SimpleNamespace(blocks=nn.ModuleList(FakeBlock(i) for i in range(4)))
        self.calls = 0

    def encode(self, structures, *, channels: int = 4, blocks=()):
        self.calls += 1
        parts = []
        for atoms in structures:
            z = torch.as_tensor(atoms.numbers, dtype=torch.float32)[:, None, None]
            k = torch.arange(9 * 128, dtype=torch.float32).reshape(1, 9, 128)
            i = torch.arange(len(atoms), dtype=torch.float32)[:, None, None]
            parts.append(torch.sin(0.37 * z * (k + 1.0) / 128.0 + 0.11 * i) * (1.0 + 0.05 * z))
        x = torch.cat(parts)
        outputs = []
        for block in self.backbone.blocks:
            x = block(x)
            outputs.append(x)
        final = x / x.square().mean(dim=(1, 2), keepdim=True).sqrt()
        counts = torch.tensor([len(atoms) for atoms in structures], dtype=torch.long)
        energy = torch.tensor([-1.5 * len(a) - 0.01 * float(a.numbers.sum()) for a in structures])
        return FrozenBatch(
            embeddings=final[:, :channels].float(),
            batch=torch.repeat_interleave(torch.arange(len(structures)), counts),
            atom_counts=counts,
            static_energy_eV=energy.float(),
            block_embeddings=tuple(outputs[b][:, :channels].float() for b in blocks),
        )


def periodic_atom(symbol: str) -> Atoms:
    return Atoms(symbol, positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 8.0, pbc=True)


def crystals() -> list[Atoms]:
    rattled = bulk("NaCl", "rocksalt", a=5.6, cubic=True)
    rattled.rattle(stdev=0.05, seed=3)
    rattled.set_cell(rattled.cell.array @ np.array([[1.0, 0.02, 0.0], [0.0, 1.0, 0.03], [0, 0, 1]]))
    return [bulk("Fe", "bcc", a=2.87), bulk("MgO", "rocksalt", a=4.21), rattled]


def toy_config(**changes) -> ModelConfig:
    """A small model with the inputs and head form of the packaged models."""

    values = {
        "embedding_dim": 512,
        "hidden_dim": 16,
        "num_rbf": 8,
        "num_layers": 2,
        "backend": "torch",
        "thermal_basis": "spectral",
        "eos_form": "gruneisen",
        "zero_point": "include",
        "anharmonic": True,
        "anharmonic_bound_eV": 3.0,
        "gruneisen_log_scale_bound": 4.0,
        "spectral_linear_correction": False,
        "volume_anchor": "reference",
        "mass_prior": True,
        "l2_features": "norms",
        "trunk_norm": "joint",
        "response_derivatives": "reverse",
        "fused_query_modes": True,
    }
    values.update(changes)
    return ModelConfig(**values)


def toy_members(count: int = 3) -> list[ThermoModel]:
    models = []
    for seed in range(count):
        torch.manual_seed(seed)
        models.append(ThermoModel(toy_config()).eval())
    return models


TOY_SPEC = FeatureSpec(cutoff_A=6.0, layer_blocks=(0, 1, 2), l2=True, reference_volumes=True)


def test_predict_returns_batched_cartesian_grid_and_selected_fields():
    model = ThermoModel(ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1)).eval()
    predictor = ThermoPredictor(model, FakeFoundation(), device="cpu", metadata={})

    result = predictor.predict(
        [periodic_atom("H"), periodic_atom("He")],
        temperature_K=[300.0, 1000.0],
        pressure_GPa=[0.0, 10.0, 20.0],
        properties=["volume", "entropy"],
    )

    assert result.gibbs_free_energy_eV_per_atom.shape == (2, 2, 3)
    assert result.volume_A3_per_atom is not None
    assert result.entropy_J_per_mol_K is not None
    assert result.bulk_modulus_GPa is None
    np.testing.assert_allclose(result.electronic_energy_eV_per_atom, [-2.0, -2.0])
    assert np.isfinite(result.gibbs_free_energy_eV_per_atom).all()
    assert result.statistics == "quantum_harmonic" and result.atomwise is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"temperature_K": 4001.0}, "trained range"),
        ({"pressure_GPa": -1.0}, "trained range"),
        ({"statistics": "harmonic"}, "statistics must be one of"),
        ({"statistics": "quantum"}, "no 'quantum' statistics"),
        ({"level": "r2scan"}, "no 'r2scan' level"),
        ({"atomwise": True}, "gruneisen"),
    ],
)
def test_predict_rejects_requests_the_model_cannot_answer(options, message):
    model = ThermoModel(ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1)).eval()
    predictor = ThermoPredictor(model, FakeFoundation(), device="cpu", metadata={})
    with pytest.raises(ValueError, match=message):
        predictor.predict(periodic_atom("H"), **{"temperature_K": 300.0, **options})


def _write_fake_cache(root: Path, structures: list[Atoms], foundation: FakeUMA) -> str:
    """A cache of one chunk with its three sidecars, written by the cache scripts."""

    relative = "rank-00000/chunk-000000"
    (root / "cache" / "rank-00000").mkdir(parents=True)
    ids = [f"id-{index}" for index in range(len(structures))]
    batch = foundation.encode(structures)
    pointer = np.concatenate(([0], np.cumsum([len(atoms) for atoms in structures])))
    prepare_cache._write_chunk(
        chunk_path=root / "cache" / relative,
        records=[SimpleNamespace(material_id=i, melting_point_K=1500.0) for i in ids],
        structures=structures,
        qha_values=[None] * len(structures),
        embeddings=[batch.embeddings[a:b].numpy() for a, b in pairwise(pointer)],
        static_energy_eV=batch.static_energy_eV.numpy(),
        cutoff_A=6.0,
        configuration_digest="test",
    )
    rows = [
        {
            "material_id": material,
            "representative_id": material,
            "cluster_size": 1,
            "split": "train",
            "chunk_path": relative,
            "chunk_row": index,
            "has_qha": False,
        }
        for index, material in enumerate(ids)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "cache" / "split_manifest.parquet")
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": "test",
        "split_manifest": "split_manifest.parquet",
        "chunks": [{"path": relative, "record_count": len(ids)}],
        "query_specs": {"train": {"layout": "dynamic_paired"}},
    }
    (root / "cache" / "manifest.json").write_text(json.dumps(manifest))
    digest = json.dumps({"cache_configuration_digest": "test", "blocks": [0, 1, 2]})
    layers, _ = build_layer_sidecar.encode_chunk(foundation, [0, 1, 2], root / "cache", relative, 7)
    l2, _ = build_l2_sidecar.encode_chunk(foundation, root / "cache", relative, 7)
    for name, array in (("layers", layers), ("l2", l2)):
        file = "node_embeddings_layers.npy" if name == "layers" else "node_embeddings_l2.npy"
        build_l2_sidecar._atomic_save(root / name / relative / file, array)
        (root / name / "manifest.json").write_text(digest)
    build_sidecar.build_chunk((str(root / "cache"), str(root / "sidecar"), relative))
    (root / "sidecar" / "manifest.json").write_text(digest)
    return relative


def test_features_reproduce_the_training_cache_and_sidecars(tmp_path: Path):
    structures = crystals()
    foundation = FakeUMA()
    _write_fake_cache(tmp_path, structures, foundation)
    dataset = CachedQHADataset(
        tmp_path / "cache",
        split="train",
        query_grid="raw",
        sidecar_root=tmp_path / "sidecar",
        l2_root=tmp_path / "l2",
        layers_root=tmp_path / "layers",
        as_torch=False,
    )
    features = extract_features(foundation, structures, TOY_SPEC, max_atoms=7)
    assert features.embeddings.shape == (sum(map(len, structures)), 9, 512)
    for index in range(len(structures)):
        item = dataset[index]
        mine = features.structure(index)
        np.testing.assert_array_equal(mine["embeddings"].numpy(), item["node_embeddings"])
        # ASE leaves the order of the edges within a sender unspecified.
        shifts = np.asarray(item["cell_offsets"])
        sender, receiver = np.asarray(item["edge_index"])
        order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], receiver, sender))
        np.testing.assert_array_equal(mine["edge_index"].numpy(), item["edge_index"][:, order])
        np.testing.assert_array_equal(mine["edge_vectors"].numpy(), item["edge_vectors_A"][order])
        np.testing.assert_allclose(
            mine["reference_volume_A3"].numpy(), item["reference_volume_A3"], rtol=1e-5
        )
        counts = len(structures[index])
        assert float(features.static_energy_eV[index]) / counts == pytest.approx(
            float(item["static_energy_eV_per_atom"]), rel=1e-6
        )
    # One structure at a time gives the same inputs as a batched foundation call.
    single = extract_features(foundation, structures[2:], TOY_SPEC)
    np.testing.assert_array_equal(single.embeddings.numpy(), features.structure(2)["embeddings"])
    # Predictions from the API inputs match those from the cached training inputs.
    model = toy_members(1)[0]
    predictor = ThermoPredictor(model, foundation, device="cpu", metadata={})
    result = predictor.predict(structures, temperature_K=[300.0, 1200.0], pressure_GPa=[0.0, 5.0])
    for index in range(len(structures)):
        item = dataset[index]
        with torch.no_grad():
            coefficients = model.encode(
                torch.tensor(item["node_embeddings"]),
                torch.tensor(item["atomic_numbers"]),
                torch.tensor(item["edge_index"]),
                torch.tensor(item["edge_vectors_A"]),
                torch.zeros(len(item["atomic_numbers"]), dtype=torch.long),
                reference_volume_A3=torch.tensor(item["reference_volume_A3"]),
            )
            t = torch.tensor([300.0, 300.0, 1200.0, 1200.0])
            p = torch.tensor([0.0, 5.0, 0.0, 5.0])
            cached = model.evaluate(coefficients, t, p, torch.zeros(4, dtype=torch.long))
        np.testing.assert_allclose(
            result.gibbs_residual_eV_per_atom[index].reshape(-1),
            cached.gibbs_residual_eV_per_atom.numpy(),
            rtol=1e-5,
            atol=1e-7,
        )


def test_feature_spec_follows_the_model_and_its_layer_manifest(tmp_path: Path):
    assert FeatureSpec.for_model(toy_config()) == TOY_SPEC
    assert FeatureSpec.for_model(ModelConfig()) == FeatureSpec()
    (tmp_path / "manifest.json").write_text(json.dumps({"blocks": [1, 2, 3]}))
    spec = FeatureSpec.for_model(toy_config(), {"layers_root": str(tmp_path)})
    assert spec.layer_blocks == (1, 2, 3)
    assert atom_batches([3, 3, 8, 1, 1], 6) == [(0, 2), (2, 3), (3, 5)]
    final = torch.randn(4, 9, 128)
    embeddings = assemble_embeddings(final, (final * 3.0, final), l2=True)
    assert embeddings.shape == (4, 9, 384)
    assert not embeddings[:, 4:, 128:].any()
    # Block features are stored at unit per-atom RMS (to float16 precision).
    rms = embeddings[:, :4, 128:256].square().mean(dim=(1, 2)).sqrt()
    torch.testing.assert_close(rms, torch.ones(4), atol=1e-3, rtol=0.0)


def _fit_calibrators(names: list[str], seed: int = 0) -> dict[str, dict]:
    """Calibrators of tips.fit.train.uq with state bins and risk levels, fitted to synthetic data."""

    rng = np.random.default_rng(seed)
    calibrators = {}
    for offset, name in enumerate(names):
        n = 3000
        spread = np.exp(rng.normal(-1.0 + 0.3 * offset, 0.8, n))
        pressure = rng.choice([0.0, 2.0, 15.0, 35.0], n)
        temperature = rng.uniform(50.0, 2500.0, n)
        p_dsp = rng.beta(0.5, 5.0, n)
        error = (2.0 + 4.0 * p_dsp) * spread * rng.standard_normal(n) + 0.01 * temperature / 1e3
        bins = uq.DEFAULT_STATE_BINS[name]
        calibrators[name] = uq.fit_spread_calibrator(
            spread,
            np.abs(error),
            pressure=pressure,
            temperature=temperature,
            p_dsp=p_dsp,
            pressure_edges=bins["pressure"],
            temperature_edges=bins["temperature"],
            risk_edges=uq.Settings().risk_edges,
            min_rows=20,
        ).to_json()
        if offset % 3 == 0:  # widths proportional to the spread, as in the calibrators of the level experimental
            widths = {level: [knots[-1] / 2] for level, knots in calibrators[name]["knots_width"].items()}
            spreads = {level: [1.0] for level in widths}
            calibrators[name] |= {"method": "scale", "knots_spread": spreads, "knots_width": widths}
    return calibrators


def calibrator_names() -> list[str]:
    return [*uq.QHA_TYPES, "md_G_P0", "md_G_P"]


def test_interval_calibrator_reproduces_the_fit_module():
    rng = np.random.default_rng(7)
    n = 5000
    spread = np.exp(rng.normal(-1.0, 1.5, n))
    pressure = rng.choice([0.0, 5.0, 10.0, 25.0, 40.0], n)
    temperature = rng.uniform(5.0, 4000.0, n)
    p_dsp = np.where(rng.random(n) < 0.05, np.nan, rng.beta(0.5, 3.0, n))
    calibrators = _fit_calibrators(calibrator_names())
    for entry in PRETRAINED_MODELS.values():
        if entry.calibrators is not None and entry.calibrators.is_file():
            real = json.loads(entry.calibrators.read_text())
            calibrators.update({f"{entry.name}_{k}": v for k, v in real.items()})
    for name, value in calibrators.items():
        script, mine = uq.SpreadCalibrator.from_json(value), IntervalCalibrator.from_json(value)
        for level in script.levels:
            for risk in (None, p_dsp):
                expected = script.width(spread, level, pressure, temperature, risk)
                got = mine.half_width(
                    spread, level, pressure=pressure, temperature=temperature, p_dsp=risk
                )
                np.testing.assert_allclose(got, expected, rtol=1e-12, err_msg=name)
            # Arrays of any shape are handled elementwise.
            grid = mine.half_width(spread.reshape(50, 100), level, temperature=temperature[:100])
            np.testing.assert_allclose(
                grid.reshape(-1),
                script.width(spread, level, None, np.tile(temperature[:100], 50)),
                rtol=1e-12,
            )


class FakeRiskClassifier:
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        score = 1.0 / (1.0 + np.exp(-40.0 * features[:, 128:256].mean(axis=1)))
        return np.stack((1.0 - score, score), axis=1)


class IdentityCalibration:
    def predict(self, score: np.ndarray) -> np.ndarray:
        return np.asarray(score, dtype=float)


def _ensemble(calibrators: dict | None = None, risk: DSPRiskModel | None = None):
    return EnsemblePredictor(
        toy_members(3),
        FakeUMA(),
        device="cpu",
        feature_spec=TOY_SPEC,
        calibrators=calibrators,
        risk_model=risk,
    )


def test_ensemble_mean_spread_intervals_and_risk():
    raw = _fit_calibrators(calibrator_names())
    calibrators = {name: IntervalCalibrator.from_json(value) for name, value in raw.items()}
    risk = DSPRiskModel(FakeRiskClassifier(), IdentityCalibration(), flag_threshold=0.5)
    predictor = _ensemble(calibrators, risk)
    structures = crystals()
    temperatures, pressures = [300.0, 1200.0], [0.0, 5.0, 20.0]
    result = predictor.predict(
        structures, temperature_K=temperatures, pressure_GPa=pressures, properties="all"
    )
    assert isinstance(result, EnsemblePrediction)
    assert predictor.foundation.calls == 1  # one foundation pass serves every member
    members = result.members["gibbs_free_energy_eV_per_atom"]
    assert members.shape == (3, 3, 2, 3)
    np.testing.assert_allclose(result.gibbs_free_energy_eV_per_atom, members.mean(axis=0))
    np.testing.assert_allclose(
        result.spread["volume_A3_per_atom"],
        result.members["volume_A3_per_atom"].std(axis=0, ddof=1),
    )
    # Each member equals the single-model predictor with that model.
    for index, model in enumerate(predictor.models):
        single = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}).predict(
            structures, temperature_K=temperatures, pressure_GPa=pressures, properties="all"
        )
        for field in ("gibbs_free_energy_eV_per_atom", "bulk_modulus_GPa", "entropy_J_per_mol_K"):
            np.testing.assert_allclose(result.members[field][index], getattr(single, field))
    # A structure's prediction does not depend on the rest of the request.
    alone = predictor.predict(structures[1], temperature_K=temperatures, pressure_GPa=pressures)
    np.testing.assert_allclose(
        alone.gibbs_free_energy_eV_per_atom[0],
        result.gibbs_free_energy_eV_per_atom[1],
        rtol=1e-6,
    )
    # Risk: the classifier on pooled final-layer embeddings, flagged at the threshold.
    final = FakeUMA().encode(structures).embeddings.numpy()
    expected_p = risk.p_dsp(pooled_risk_features(final, [len(a) for a in structures]))
    np.testing.assert_allclose(result.p_dsp, expected_p)
    np.testing.assert_array_equal(result.risk_flag, expected_p >= 0.5)
    # Intervals: apply_calibrator of tips.fit.train.uq on the mean and spread (in calibrator units).
    state_t, state_p = np.meshgrid(temperatures, pressures, indexing="ij")
    flat_t = np.broadcast_to(state_t, result.gibbs_free_energy_eV_per_atom.shape).reshape(-1)
    flat_p = np.broadcast_to(state_p, result.gibbs_free_energy_eV_per_atom.shape).reshape(-1)
    flat_risk = np.repeat(result.p_dsp, state_t.size)
    for field, (name, factor) in CALIBRATED_FIELDS[("quantum_harmonic", "pbe")].items():
        mean, spread = getattr(result, field), result.spread[field]
        expected = uq.apply_calibrator(
            uq.SpreadCalibrator.from_json(raw[name]),
            mean.reshape(-1) * factor,
            spread.reshape(-1) * factor,
            flat_p,
            flat_t,
            flat_risk,
        )
        for key, bound in expected.items():
            np.testing.assert_allclose(
                result.intervals[field][key].reshape(-1), bound / factor, rtol=1e-10
            )
    lower, upper = result.interval("entropy_J_per_mol_K", 0.68)
    assert np.all(lower <= result.entropy_J_per_mol_K) and np.all(upper >= lower)


def test_finite_mean_averages_the_finite_members(monkeypatch):
    predictor = _ensemble()
    structures = crystals()
    grid = {"temperature_K": [300.0, 1200.0], "pressure_GPa": [0.0, 5.0, 20.0], "properties": "all", "atomwise": True}
    # Two members fail at structure 1, T = 300 K, and one returns an infinite volume at one state.
    original = api.predictor._model_outputs
    broken = {
        id(predictor.models[0]): [("gibbs_residual_eV_per_atom", (1, 0), np.nan), ("volume_A3_per_atom", (2, 1, 2), np.inf)],
        id(predictor.models[1]): [("gibbs_residual_eV_per_atom", (1, 0), np.nan)],
    }

    def failing(model, *args, **kwargs):
        outputs, local, flags = original(model, *args, **kwargs)
        for name, index, value in broken.get(id(model), []):
            outputs[name][index] = value
        return outputs, local, flags

    monkeypatch.setattr(api.predictor, "_model_outputs", failing)
    plain = predictor.predict(structures, **grid)
    result = predictor.predict(structures, finite_mean=True, **grid)
    assert np.isnan(plain.gibbs_free_energy_eV_per_atom[1, 0]).all() and np.isinf(plain.volume_A3_per_atom[2, 1, 2])
    for field, values in plain.members.items():
        count = np.isfinite(values).sum(axis=0)
        np.testing.assert_array_equal(result.finite_members[field], count)
        np.testing.assert_array_equal(result.few_finite_members[field], count < 1.5)
        full = count == 3
        np.testing.assert_array_equal(getattr(result, field)[full], getattr(plain, field)[full])
        np.testing.assert_array_equal(result.spread[field][full], plain.spread[field][full])
        for index in zip(*np.nonzero(~full), strict=True):
            finite = values[(slice(None), *index)]
            finite = finite[np.isfinite(finite)]
            assert getattr(result, field)[index] == pytest.approx(finite.mean(), rel=1e-15)
            expected = finite.std(ddof=1) if len(finite) > 1 else np.nan
            assert result.spread[field][index] == pytest.approx(expected, rel=1e-12, nan_ok=True)
    for name, value in result.atomwise.spread.items():
        np.testing.assert_array_equal(value, plain.atomwise.spread[name])


def test_ensemble_statistics_select_their_calibrators():
    raw = _fit_calibrators(calibrator_names())
    predictor = _ensemble({n: IntervalCalibrator.from_json(v) for n, v in raw.items()})
    structures = crystals()[:2]
    classical = predictor.predict(
        structures, temperature_K=[600.0], pressure_GPa=[0.0, 10.0], statistics="classical"
    )
    assert classical.statistics == "classical" and classical.p_dsp is None
    assert set(classical.intervals) == {
        "gibbs_residual_eV_per_atom",
        "gibbs_free_energy_eV_per_atom",
    }
    spread = classical.spread["gibbs_free_energy_eV_per_atom"]
    for column, name in ((0, "md_G_P0"), (1, "md_G_P")):
        script = uq.SpreadCalibrator.from_json(raw[name])
        expected = (
            script.width(
                spread[:, 0, column] * 1e3, 0.95, np.full(2, [0.0, 10.0][column]), np.full(2, 600.0)
            )
            / 1e3
        )
        bounds = classical.intervals["gibbs_free_energy_eV_per_atom"]
        np.testing.assert_allclose(
            bounds["hi95"][:, 0, column] - classical.gibbs_free_energy_eV_per_atom[:, 0, column],
            expected,
            rtol=1e-10,
        )
    quantum = predictor.predict(structures, temperature_K=[600.0], statistics="quantum")
    assert quantum.intervals == {} and quantum.interval("gibbs_free_energy_eV_per_atom") is None
    assert quantum.spread["gibbs_free_energy_eV_per_atom"].shape == (2, 1, 1)
    harmonic = predictor.predict(
        structures, temperature_K=[600.0], statistics=STATISTICS["quantum_harmonic"]
    )
    assert not np.allclose(
        harmonic.gibbs_free_energy_eV_per_atom, quantum.gibbs_free_energy_eV_per_atom
    )


def test_atomwise_contributions_sum_to_the_structure_values():
    predictor = _ensemble()
    structures = crystals()
    result = predictor.predict(
        structures,
        temperature_K=[300.0, 1500.0],
        pressure_GPa=[0.0, 10.0],
        properties=["volume", "entropy"],
        statistics="quantum",
        atomwise=True,
    )
    local = result.atomwise
    assert local is not None
    assert local.gibbs_residual_eV.shape == (sum(map(len, structures)), 2, 2)
    for index, atoms in enumerate(structures):
        part = local.of_structure(index)
        np.testing.assert_array_equal(part.atomic_numbers, atoms.numbers)
        np.testing.assert_allclose(
            part.gibbs_residual_eV.mean(axis=0),
            result.gibbs_residual_eV_per_atom[index],
            rtol=1e-5,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            part.entropy_J_per_mol_K.mean(axis=0),
            result.entropy_J_per_mol_K[index],
            rtol=1e-4,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            part.volume_A3.sum(axis=0),
            result.volume_A3_per_atom[index] * len(atoms),
            rtol=1e-5,
        )
        assert part.spread is not None and part.spread["volume_A3"].shape == part.volume_A3.shape
    single = ThermoPredictor(predictor.models[0], FakeUMA(), device="cpu", metadata={}).predict(
        structures[0], temperature_K=300.0, atomwise=True
    )
    assert single.atomwise is not None and single.atomwise.spread is None


def test_pooled_risk_features_match_uq_risk(tmp_path: Path):
    structures = crystals()
    _write_fake_cache(tmp_path, structures, FakeUMA())
    materials, expected = uq_risk.pooled_features(tmp_path / "cache")
    assert list(materials) == ["id-0", "id-1", "id-2"]
    final = FakeUMA().encode(structures).embeddings.numpy()
    np.testing.assert_array_equal(
        pooled_risk_features(final, [len(a) for a in structures]), expected
    )


def test_risk_model_round_trip(tmp_path: Path):
    import pickle

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 384)).astype(np.float32)
    y = (x[:, 0] + 0.5 * rng.normal(size=400) > 1.0).astype(int)
    classifier = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(x, y)
    calibration = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibration.fit(classifier.predict_proba(x)[:, 1], y)
    model = DSPRiskModel(classifier, calibration, flag_threshold=0.2, metadata={"seed": 0})
    path = model.save(tmp_path / "risk_model.npz")
    loaded = DSPRiskModel.load(path)
    # The arrays reproduce the predictions of scikit-learn exactly, NaN features included.
    probe = x[:200].copy()
    probe[:5, :3] = np.nan
    np.testing.assert_array_equal(model.p_dsp(probe), loaded.p_dsp(probe))
    np.testing.assert_array_equal(loaded.p_dsp(probe), calibration.predict(classifier.predict_proba(probe)[:, 1]))
    legacy = tmp_path / "legacy.pkl"
    legacy.write_bytes(pickle.dumps({"format_version": 1, "classifier": classifier, "calibration": calibration,
                                     "flag_threshold": 0.2, "metadata": {"seed": 0}}))
    np.testing.assert_array_equal(DSPRiskModel.from_pickle(legacy).p_dsp(probe), loaded.p_dsp(probe))
    assert loaded.flag_threshold == 0.2 and loaded.metadata == {"seed": 0}
    np.testing.assert_array_equal(loaded.flag(np.array([0.1, 0.2, np.nan])), [False, True, False])


@pytest.fixture
def fake_uma(monkeypatch):
    monkeypatch.setattr(api, "FrozenFoundation", lambda **_: FakeUMA())


def _save_members(root: Path, models: list[ThermoModel]) -> list[Path]:
    """Save the models as bundles with the training configuration that names their UMA blocks."""

    (root / "layers").mkdir()
    (root / "layers" / "manifest.json").write_text(json.dumps({"blocks": [0, 1, 2]}))
    paths = []
    for index, model in enumerate(models):
        path = save_model_bundle(root / f"member{index}", model)
        (path / "best.json").write_text(json.dumps({"config": {"layers_root": str(root / "layers")}}))
        paths.append(path)
    return paths


def test_load_ensemble_and_single_bundles(tmp_path: Path, fake_uma):
    paths = _save_members(tmp_path, toy_members(2))
    calibrator_path = tmp_path / "calibrators.json"
    calibrator_path.write_text(json.dumps(_fit_calibrators(["qha_G", "qha_V"])))
    ensemble = load_ensemble(paths, device="cpu", backend="torch", calibrators=calibrator_path)
    assert isinstance(ensemble, EnsemblePredictor) and ensemble.feature_spec == TOY_SPEC
    assert set(ensemble.calibrators) == {"qha_G", "qha_V"} and ensemble.risk_model is None
    result = ensemble.predict(crystals()[0], temperature_K=500.0, properties="all")
    assert set(result.intervals) == {
        "gibbs_residual_eV_per_atom",
        "gibbs_free_energy_eV_per_atom",
        "volume_A3_per_atom",
    }
    single = load_pretrained(path=paths[0], device="cpu", backend="torch")
    assert isinstance(single, ThermoPredictor) and single.feature_spec == TOY_SPEC
    np.testing.assert_allclose(
        single.predict(crystals()[0], temperature_K=500.0).gibbs_free_energy_eV_per_atom,
        result.members["gibbs_free_energy_eV_per_atom"][0],
    )


PACKAGE_TRUNKS = ("esen", "painn")


@pytest.mark.skipif(not (api.MODEL_DIR / "manifest.json").is_file(), reason="the model package is not available")
def test_installed_model_package_is_complete():
    """Every file has its recorded sha256, and each adapter pins the overlay it loads on by a relative path and digest."""

    assert package.verify(api.MODEL_DIR) == []
    for trunk in PACKAGE_TRUNKS:
        assert not PRETRAINED_MODELS[f"tip-{trunk}"].experimental.missing()
        for k in range(10):
            overlay = api.MODEL_DIR / trunk / "r2scan" / f"m{k}"
            assert json.loads((overlay / "r2scan_overlay.json").read_text())["base_bundle"] == f"../../base/m{k % 5}"
            directory = api.MODEL_DIR / trunk / "experimental" / f"m{k}"
            adapter = json.loads((directory / "experimental_adapter.json").read_text())
            assert adapter["base_bundle"] == f"../../r2scan/m{k}"
            assert adapter["base_overlay_sha256"] == overlay_digest(overlay)


@pytest.mark.parametrize("trunk", PACKAGE_TRUNKS)
def test_versioned_name_selects_the_matching_local_release(tmp_path, monkeypatch, trunk):
    current = tmp_path / "custom"
    other = tmp_path / "tip-0p1p2"
    current.mkdir()
    other.mkdir()
    (current / "manifest.json").write_text(json.dumps({"version": "0.1"}))
    (other / "manifest.json").write_text(
        json.dumps({"version": "0.1.2", "block_features_dtype": {trunk: "float16"}})
    )
    monkeypatch.setattr(api, "MODEL_DIR", current)
    name = f"tip-{trunk}"
    default = PRETRAINED_MODELS[name]
    assert api._pretrained_entry(f"{name}-0p1").package_dir == current
    pinned = api._pretrained_entry(f"{name}-0p1p2")
    assert pinned.name == f"{name}-0p1p2" and pinned.version == "0.1.2"
    assert pinned.package_dir == other and pinned.block_features_dtype == "float16"
    assert pinned.members[0] == other / trunk / "base/m0"
    assert pinned.overlays[0] == other / trunk / "r2scan/m0"
    assert pinned.experimental.adapters[0] == other / trunk / "experimental/m0"
    assert pinned.risk_model == other / trunk / "risk_model.npz"
    assert pinned.calibrators == other / trunk / "calibrators/pbe/calibrators.json"
    assert api._pretrained_entry(name) is default
    assert pinned.name not in PRETRAINED_MODELS


@pytest.mark.skipif(api.MODEL_VERSION != "0.1", reason="needs the TIP-0.1 model package")
@pytest.mark.parametrize("trunk", PACKAGE_TRUNKS)
def test_load_pinned_ensemble_from_sibling_package(tmp_path, monkeypatch, fake_uma, trunk):
    installed = tmp_path / "tip-0p1"
    installed.symlink_to(api.MODEL_DIR.absolute(), target_is_directory=True)
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path / "tip-0p2")
    name = f"tip-{trunk}-0p1"
    predictor = load_pretrained(name, device="cpu", backend="torch")
    assert predictor.metadata["name"] == name
    assert predictor.metadata["model_version"] == "0.1"
    assert Path(predictor.metadata["members"][0]) == installed / trunk / "r2scan/m0"
    assert predictor._melting_model_path == installed / "melting_model.npz"
    assert len(predictor.models) == 5 and predictor.risk_model is not None
    assert predictor._level_layers["experimental"][0].adapters[0] == installed / trunk / "experimental/m0"


def test_missing_package_is_downloaded(tmp_path, monkeypatch):
    def snapshot_download(repository, *, revision, allow_patterns, local_dir):
        assert (repository, allow_patterns) == ("recisic/tips", "tip-0p1/*")
        (local_dir / "tip-0p1").mkdir()
        (local_dir / "tip-0p1" / "manifest.json").write_text(json.dumps({"files": {}}))

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr(package, "MODEL_DIR", tmp_path / "tip-0p1")
    monkeypatch.setenv(package.MODEL_DIR_VARIABLE, str(tmp_path / "other"))
    assert not package.install()
    monkeypatch.delenv(package.MODEL_DIR_VARIABLE)
    assert package.install()
    assert not package.install()


def test_load_pretrained_errors_name_the_problem(tmp_path, monkeypatch):
    monkeypatch.setenv(package.MODEL_DIR_VARIABLE, str(tmp_path))
    with pytest.raises(KeyError, match="unknown pretrained model"):
        load_pretrained("tip-painn-latest", device="cpu")
    monkeypatch.setitem(PRETRAINED_MODELS, "tip-esen", api._packaged_model(tmp_path / "absent", "esen", {}))
    with pytest.raises(FileNotFoundError, match="TIPS_MODEL_DIR"):
        load_pretrained("tip-esen", device="cpu")
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path / "tip-0p2")
    with pytest.raises(FileNotFoundError, match="tip-0p1.*TIPS_MODEL_DIR"):
        load_pretrained("tip-esen-0p1", device="cpu")
    (tmp_path / "tip-0p1").mkdir()
    (tmp_path / "tip-0p1" / "manifest.json").write_text(json.dumps({"version": "0.2"}))
    with pytest.raises(ValueError, match="requires TIP 0.1.*manifest.json"):
        load_pretrained("tip-esen-0p1", device="cpu")


def test_missing_experimental_level_is_skipped(tmp_path, monkeypatch, fake_uma, compiled_kernels):
    layer = api.ExperimentalLayer(adapters=(tmp_path / "adapter",), overlays=(tmp_path / "overlay",))
    members = tuple(_save_members(tmp_path, toy_members(2)))
    entry = api.PretrainedEnsemble("toy", members, TOY_SPEC, experimental=layer)
    monkeypatch.setitem(PRETRAINED_MODELS, "toy", entry)
    with pytest.warns(UserWarning, match="experimental level .*adapter not found; skipped"):
        model = load_pretrained("toy", device="cpu", backend="torch")
    assert model.predict(crystals()[0], temperature_K=300.0).level == "pbe"
    with pytest.raises(ValueError, match="needs an experimental adapter"):
        model.predict(crystals()[0], temperature_K=300.0, level="experimental")


def test_model_dir_follows_the_environment(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(package.MODEL_DIR_VARIABLE, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert package.model_dir() == tmp_path / "cache" / "tips" / "models" / package.MODEL_NAME
    monkeypatch.setenv(package.MODEL_DIR_VARIABLE, str(tmp_path / "pkg"))
    assert package.model_dir() == tmp_path / "pkg"


def test_verify_reports_missing_and_changed_files(tmp_path: Path):
    """The manifest lists its files as records with a file name or as a mapping."""

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    records = [{"file": "a/x.bin", "sha256": digest, "size": 3, "role": "test"}]
    (tmp_path / "manifest.json").write_text(json.dumps({"version": "9", "files": records}))
    assert package.verify(tmp_path) == []
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"a/x.bin": {"sha256": digest}, "a/y.bin": {}}}))
    assert package.verify(tmp_path) == ["a/y.bin: missing"]
    (tmp_path / "a" / "x.bin").write_bytes(b"abd")
    assert package.verify(tmp_path, checksums=False) == ["a/y.bin: missing"]
    assert package.verify(tmp_path)[0] == "a/x.bin: sha256 differs from the manifest"


def gated_config(**changes) -> ModelConfig:
    """A small model with the instability-gated anharmonic offset of the packaged models."""

    values = {
        "anharmonic_offset": True,
        "anharmonic_offset_sign": "nonpositive",
        "instability_gate": "structure",
        "instability_gate_detach": True,
        "anharmonic_volume_coupling": True,
        "anharmonic_volume_exponent_init": 4.0,
    }
    values.update(changes)
    return toy_config(**values)


def gated_members(count: int = 2, **changes) -> list[ThermoModel]:
    models = []
    for seed in range(count):
        torch.manual_seed(100 + seed)
        model = ThermoModel(gated_config(**changes)).eval()
        with torch.no_grad():  # the output layers start at zero
            for parameter in model.head.instability_gate_head[-1].parameters():
                parameter.normal_(0.0, 0.5)
            adapter = model.head.experimental
            if adapter is not None:
                for network in adapter.networks.values():
                    for parameter in network[-1].parameters():
                        parameter.normal_(0.0, 0.5)
                if model.config.experimental_element_references:
                    adapter.element_reference_eV.normal_(0.0, 1.0)
                    adapter.element_reference_mask.fill_(True)
        models.append(model)
    return models


GATED_OPTIONS = [
    {},
    {"thermal_relaxation": "exact"},
    {"trunk": "esen", "l2_features": "none", "trunk_norm": "separate"},
    # An experimental adapter
    {
        "experimental_static_offset": True,
        "experimental_pressure_shift": True,
        "experimental_electronic": True,
        "experimental_spectral_local": True,
        "experimental_anharmonic_scale": True,
        "experimental_metal_offset": True,
        "experimental_element_references": True,
    },
]


@pytest.mark.parametrize("options", GATED_OPTIONS)
def test_gated_model_options_load_and_predict(tmp_path: Path, fake_uma, options):
    paths = _save_members(tmp_path, gated_members(2, **options))
    ensemble = load_ensemble(paths, device="cpu", backend="torch")
    assert ensemble.feature_spec == TOY_SPEC
    structures = crystals()
    temperatures, pressures = [10.0, 700.0, 2500.0], [0.0, 15.0, 40.0]
    features = ensemble.features(structures)
    state_t, state_p = np.meshgrid(temperatures, pressures, indexing="ij")
    t = torch.tensor(state_t.reshape(-1), dtype=torch.float32)
    p = torch.tensor(state_p.reshape(-1), dtype=torch.float32)
    for statistics, mode in STATISTICS.items():
        result = ensemble.predict(
            structures,
            temperature_K=temperatures,
            pressure_GPa=pressures,
            properties="all",
            statistics=statistics,
            atomwise=True,
        )
        for field, value in result.members.items():
            assert np.isfinite(value).all(), (statistics, field)
        # Each member equals its model evaluated on the same inputs.
        for k, model in enumerate(ensemble.models):
            for index in range(len(structures)):
                with torch.no_grad():
                    coefficients = model.encode(**features.structure(index))
                    query_mode = None if mode == 0 else torch.full_like(t, mode, dtype=torch.long)
                    direct = model.evaluate(
                        coefficients, t, p, torch.zeros_like(t, dtype=torch.long), query_mode
                    )
                for field, name, factor in (
                    ("gibbs_residual_eV_per_atom", "gibbs_residual_eV_per_atom", 1.0),
                    ("volume_A3_per_atom", "volume_A3_per_atom", 1.0),
                    ("entropy_J_per_mol_K", "entropy_eV_per_atom_K", api.J_PER_MOL_PER_EV),
                    ("bulk_modulus_GPa", "bulk_modulus_GPa", 1.0),
                ):
                    np.testing.assert_allclose(
                        result.members[field][k, index].reshape(-1),
                        getattr(direct, name).double().numpy() * factor,
                        # B is a second derivative in float32.
                        rtol=5e-4 if field == "bulk_modulus_GPa" else 1e-5,
                        atol=1e-7,
                        err_msg=f"{statistics} {field}",
                    )
        # The per-atom shares add up to the structure values.
        for index, atoms in enumerate(structures):
            part = result.atomwise.of_structure(index)
            np.testing.assert_allclose(
                part.gibbs_residual_eV.mean(axis=0),
                result.gibbs_residual_eV_per_atom[index],
                rtol=1e-5,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                part.volume_A3.sum(axis=0), result.volume_A3_per_atom[index] * len(atoms), rtol=1e-5
            )


def test_instability_returns_each_models_gate():
    models = gated_members(2)
    predictor = EnsemblePredictor(models, FakeUMA(), device="cpu", feature_spec=TOY_SPEC)
    structures = crystals()
    gate = predictor.instability(structures)
    assert gate.shape == (2, len(structures))
    assert np.all((gate > 0.0) & (gate < 1.0))
    features = predictor.features(structures)
    for index, model in enumerate(models):
        with torch.no_grad():
            logit = model.encode(**features.structures(0, len(structures))).instability_logit
        np.testing.assert_allclose(gate[index], torch.sigmoid(logit.double()).numpy(), rtol=1e-6)
    np.testing.assert_array_equal(predictor.instability(features), gate)
    layer = models[0].head.instability_gate_head[-1]
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(-30.0)
    assert predictor.instability(structures)[0].max() < 1e-12
    with torch.no_grad():
        layer.bias.fill_(30.0)
    assert predictor.instability(structures)[0].min() > 1.0 - 1e-12
    no_gate = EnsemblePredictor(toy_members(2), FakeUMA(), device="cpu", feature_spec=TOY_SPEC)
    assert np.isnan(no_gate.instability(structures)).all()


def test_gated_instability_gate_reaches_the_physical_statistics():
    model = gated_members(1)[0]
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={})
    structures = crystals()
    layer = model.head.instability_gate_head[-1]
    values = {}
    for bias in (-30.0, 30.0):  # gate closed, gate open
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.fill_(bias)
        values[bias] = {
            statistics: predictor.predict(
                structures, temperature_K=[300.0, 1500.0], pressure_GPa=[0.0, 20.0], statistics=s
            ).gibbs_free_energy_eV_per_atom
            for statistics, s in (("harmonic", "quantum_harmonic"), ("physical", "quantum"))
        }
        values[bias]["classical"] = predictor.predict(
            structures, temperature_K=[300.0, 1500.0], statistics="classical"
        ).gibbs_free_energy_eV_per_atom
    # The offset is nonpositive and absent from the harmonic statistics.
    np.testing.assert_array_equal(values[-30.0]["harmonic"], values[30.0]["harmonic"])
    for statistics in ("physical", "classical"):
        shift = values[30.0][statistics] - values[-30.0][statistics]
        assert np.abs(shift).max() > 1e-7 and shift.mean() < 0.0, statistics


# (rtol, atol) between batch compositions, whose float32 rounding differs. C_P and alpha are second derivatives.
BATCH_TOLERANCE = {
    "gibbs_residual_eV_per_atom": (1e-5, 5e-6),
    "volume_A3_per_atom": (2e-5, 0.0),
    "entropy_J_per_mol_K": (1e-5, 3e-4),
    "heat_capacity_cp_J_per_mol_K": (1e-5, 6e-4),
    "bulk_modulus_GPa": (2e-5, 0.0),
    "thermal_expansion_1_per_K": (1e-5, 1e-9),
}


def _batch_mates() -> list[Atoms]:
    skewed = bulk("NaCl", "rocksalt", a=5.64) * (2, 1, 1)
    cell = skewed.cell.array.copy()
    cell[0] += 0.35 * cell[1]
    skewed.set_cell(cell, scale_atoms=True)
    skewed.rattle(stdev=0.05, seed=3)
    return [*crystals(), skewed, bulk("Cu", "fcc", a=3.6)]


@pytest.mark.parametrize("trunk", ["painn", "esen"])
def test_batched_trunk_keeps_structures_independent(trunk, monkeypatch):
    """A structure's prediction does not depend on the other structures of the request or their order."""

    options = {"trunk": "esen", "l2_features": "none", "trunk_norm": "separate"} if trunk == "esen" else {}
    model = gated_members(1, **options)[0]
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={})
    structures = _batch_mates()
    batches = []
    encode = model.encode

    def counting(*args, **kwargs):
        batches.append(int(kwargs["batch"].max()) + 1)
        return encode(*args, **kwargs)

    monkeypatch.setattr(model, "encode", counting)
    features = predictor.features(structures)
    with torch.no_grad():
        together = api._encode(model, features, predictor.max_trunk_edges)
        apart = api._encode(model, features, 1)  # every structure its own batch
    assert batches == [len(structures)] + [1] * len(structures)
    assert torch.equal(together.atom_to_graph, apart.atom_to_graph)
    for name in ("zero_pressure", "equation_of_state", "instability_logit"):
        torch.testing.assert_close(
            getattr(together, name), getattr(apart, name), rtol=1e-5, atol=1e-6, msg=name
        )
    kwargs = {
        "temperature_K": [10.0, 700.0, 2500.0],
        "pressure_GPa": [0.0, 15.0, 40.0],
        "properties": "all",
        "statistics": "quantum",
    }
    batches.clear()
    joint = predictor.predict(structures, **kwargs)
    assert batches == [len(structures)]
    shuffled = predictor.predict([*structures[::-1], structures[1]], **kwargs)
    alone = [predictor.predict(atoms, **kwargs) for atoms in structures]
    for field, (rtol, atol) in BATCH_TOLERANCE.items():
        values = getattr(joint, field)
        others = getattr(shuffled, field)
        np.testing.assert_allclose(others[: len(structures)][::-1], values, rtol=rtol, atol=atol)
        np.testing.assert_allclose(others[-1], values[1], rtol=rtol, atol=atol)
        for index, single in enumerate(alone):
            np.testing.assert_allclose(
                getattr(single, field)[0], values[index], rtol=rtol, atol=atol, err_msg=field
            )


def _spacegroup(atoms: Atoms, symprec: float = 1e-3) -> str:
    import spglib

    return spglib.get_spacegroup(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers), symprec=symprec
    )


def test_atomic_numbers_outside_the_foundation_table_raise_before_the_foundation_runs():
    def structure(z):
        positions = [(0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)]
        cell = [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]]
        return Atoms(numbers=[z, 8, 8], scaled_positions=positions, cell=cell, pbc=True)

    def untouched(*_args, **_kwargs):
        pytest.fail("the foundation ran")

    foundation = SimpleNamespace(encode=untouched, calculator=untouched)
    check_structure(structure(FOUNDATION_MAX_ATOMIC_NUMBER))
    for z in (0, FOUNDATION_MAX_ATOMIC_NUMBER + 1, 118):
        with pytest.raises(ValueError, match="atomic numbers must lie in"):
            extract_features(foundation, [structure(z)], FeatureSpec())
        with pytest.raises(ValueError, match="atomic numbers must lie in"):
            api._StructurePredictor.relax(SimpleNamespace(foundation=foundation), structure(z))


def test_relax_fixes_the_space_group_like_the_training_structures():
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True).repeat((2, 1, 1))
    atoms.positions += np.random.default_rng(0).uniform(-0.003, 0.003, size=atoms.positions.shape)
    assert _spacegroup(atoms) == "P1 (1)"  # the noise lies between 0.001 A and the 0.01 A tolerance
    options = {"fmax_eV_per_A": 1e-3, "max_steps": 500, "relax_cell": True}

    fixed = api.relaxation._relax_structure(atoms, EMT(), fix_symmetry=True, symprec_A=None, **options)
    assert fixed.converged and fixed.symprec_A == 0.01
    assert _spacegroup(fixed.atoms) == "Fm-3m (225)"
    assert not fixed.atoms.constraints and fixed.atoms.calc is None
    assert atoms.calc is None and not atoms.constraints  # the input is untouched

    explicit = api.relaxation._relax_structure(atoms, EMT(), fix_symmetry=True, symprec_A=0.02, **options)
    assert explicit.symprec_A == 0.02
    free = api.relaxation._relax_structure(atoms, EMT(), fix_symmetry=False, symprec_A=None, **options)
    assert free.converged and free.symprec_A is None
    np.testing.assert_allclose(free.atoms.get_volume(), fixed.atoms.get_volume(), rtol=1e-3)


def _emt_properties(atoms: Atoms):
    """Energy, forces and stress from a new EMT calculator, since a reused neighbor list changes the last bits."""

    plain = atoms.copy()
    plain.set_constraint()
    plain.calc = EMT()
    return plain.get_potential_energy(), plain.get_forces(), plain.get_stress()


def _fresh_emt():
    """An ASE calculator without state that gives :func:`_emt_properties`."""

    class FreshEMT(Calculator):
        implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            energy, forces, stress = _emt_properties(self.atoms)
            self.results = {"energy": energy, "free_energy": energy, "forces": forces, "stress": stress}

    return FreshEMT()


def _relax_inputs() -> list[Atoms]:
    rng = np.random.default_rng(0)
    out = []
    for symbol, kind, a, repeat in (
        ("Cu", "fcc", 3.7, (2, 1, 1)),
        ("Al", "fcc", 4.0, (1, 1, 2)),
        ("Ni", "bcc", 2.9, (2, 2, 1)),
        ("Au", "fcc", 4.2, (1, 1, 1)),
        ("Pt", "hcp", 2.8, (1, 1, 1)),
        ("Ag", "sc", 2.8, (2, 1, 1)),
    ):
        atoms = bulk(symbol, kind, a=a, cubic=kind in ("fcc", "bcc")).repeat(repeat)
        atoms.positions += rng.uniform(-0.003, 0.003, size=atoms.positions.shape)
        atoms.set_cell(atoms.cell.array @ (np.eye(3) + rng.uniform(-0.02, 0.02, (3, 3))), scale_atoms=True)
        out.append(atoms)
    return out


def _same_relaxation(single, batched) -> bool:
    return (
        single.steps == batched.steps
        and single.converged == batched.converged
        and single.symprec_A == batched.symprec_A
        and single.maximum_force_eV_per_A == batched.maximum_force_eV_per_A
        and np.array_equal(single.atoms.positions, batched.atoms.positions)
        and np.array_equal(single.atoms.cell.array, batched.atoms.cell.array)
        and not batched.atoms.constraints
        and batched.atoms.calc is None
    )


@pytest.mark.parametrize("fix_symmetry", [True, False])
@pytest.mark.parametrize("relax_cell", [True, False])
def test_batched_relaxation_reproduces_single_relaxations(fix_symmetry, relax_cell):
    """The trajectories are identical, also when structures wait for a slot in the batch."""

    options = {
        "fmax_eV_per_A": 1e-2,
        "max_steps": 300,
        "relax_cell": relax_cell,
        "fix_symmetry": fix_symmetry,
        "symprec_A": None,
    }
    structures = _relax_inputs()
    before = [atoms.copy() for atoms in structures]
    singles = [api.relaxation._relax_structure(atoms, _fresh_emt(), **options) for atoms in structures]
    sizes = []

    def evaluate(items):
        sizes.append(len(items))
        return [_emt_properties(atoms) for atoms in items]

    batched = api.relaxation._relax_structures(structures, evaluate, max_atoms=10, max_structures=3, **options)
    assert all(_same_relaxation(s, b) for s, b in zip(singles, batched, strict=True))
    assert max(sizes) == 3 and sum(sizes) == sum(s.steps + 1 for s in singles)  # one evaluation per step
    for atoms, original in zip(structures, before, strict=True):  # the inputs are untouched
        assert atoms == original and atoms.calc is None and not atoms.constraints


def test_relax_of_several_structures_batches_the_evaluations():
    structures = _relax_inputs()
    calls = []

    def evaluate(items):
        calls.append(len(items))
        return [_emt_properties(atoms) for atoms in items]

    foundation = SimpleNamespace(evaluate=evaluate, calculator=_fresh_emt)
    predictor = SimpleNamespace(foundation=foundation, max_relax_atoms=64, max_relax_structures=512)
    options = {"fmax_eV_per_A": 1e-2, "max_steps": 300}
    batched = api._StructurePredictor.relax(predictor, structures, **options)
    assert isinstance(batched, list) and len(batched) == len(structures)
    singles = [api._StructurePredictor.relax(predictor, atoms, **options) for atoms in structures]
    assert all(isinstance(single, api.RelaxationResult) for single in singles)
    assert all(_same_relaxation(s, b) for s, b in zip(singles, batched, strict=True))
    assert calls[0] == len(structures) and len(calls) == max(s.steps for s in singles) + 1
    assert api._StructurePredictor.relax(predictor, structures[:1], **options)[0].steps == singles[0].steps
    bad = structures[0].copy()
    bad.numbers[0] = 0
    calls.clear()
    with pytest.raises(ValueError, match="atomic numbers must lie in"):
        api._StructurePredictor.relax(predictor, [structures[1], bad], **options)
    assert not calls  # every input is checked before the first evaluation


def test_batched_relaxation_halves_a_batch_that_runs_out_of_memory():
    structures = _relax_inputs()
    options = {"fmax_eV_per_A": 1e-2, "max_steps": 300, "relax_cell": True, "fix_symmetry": True, "symprec_A": None}

    def evaluate(items):
        return [_emt_properties(atoms) for atoms in items]

    reference = api.relaxation._relax_structures(structures, evaluate, max_atoms=64, max_structures=64, **options)
    sizes = []

    def small_batches_only(items):
        if len(items) > 2:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        sizes.append(len(items))
        return evaluate(items)

    split = api.relaxation._relax_structures(structures, small_batches_only, max_atoms=64, max_structures=64, **options)
    assert max(sizes) == 2
    assert all(_same_relaxation(r, s) for r, s in zip(reference, split, strict=True))

    def never(items):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    with pytest.raises(torch.OutOfMemoryError):
        api.relaxation._relax_structures(structures, never, max_atoms=64, max_structures=64, **options)


def test_batched_relaxation_names_the_structure_that_fails():
    structures = _relax_inputs()[:3]

    def evaluate(items):
        out = []
        for atoms in items:
            energy, forces, stress = _emt_properties(atoms)
            out.append((energy, forces[:1] if atoms.get_chemical_symbols()[0] == "Ni" else forces, stress))
        return out

    options = {"fmax_eV_per_A": 1e-2, "max_steps": 300, "relax_cell": True, "fix_symmetry": False, "symprec_A": None}
    with pytest.raises(Exception) as caught:
        api.relaxation._relax_structures(structures, evaluate, max_atoms=64, max_structures=64, **options)
    assert "while relaxing structure 2" in getattr(caught.value, "__notes__", [])


def test_cell_filter_scaling_option():
    """The cell variables scale with the number of atoms (ASE's default) unless ``exp_cell_factor`` is given."""

    atoms = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 2))
    assert float(_cell_filter(atoms, None).exp_cell_factor) == float(len(atoms))
    assert float(_cell_filter(atoms, 1.0).exp_cell_factor) == 1.0
