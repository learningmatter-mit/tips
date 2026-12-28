"""The validity flags of each level come from the response of that level."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_api import TOY_SPEC, FakeUMA, crystals, toy_config
from test_experimental import QUERIES, _models, _randomize, _set_bias
from test_model import REFERENCE_VOLUMES, _graph_inputs

from tips import api, thermo
from tips.api import (
    VALIDITY_STATE_FIELDS,
    EnsemblePredictor,
    ThermoPredictor,
    _validity_flags,
)
from tips.model import (
    ENTROPY_NEGATIVE_TOLERANCE,
    QUERY_MODE_EXPERIMENTAL,
    ThermodynamicHead,
    ThermoModel,
)
from tips.thermo import ResponseDiagnostics, ThermoOutput

FIELDS = ("gibbs_free_energy_eV_per_atom", "volume_A3_per_atom", "entropy_J_per_mol_K", "heat_capacity_cp_J_per_mol_K",
          "bulk_modulus_GPa", "thermal_expansion_1_per_K")
TEMPERATURES = [300.0, 1000.0, 1700.0, 2500.0, 3200.0, 4000.0]


def _exact_adapter(seed: int = 0) -> ThermoModel:
    """A small model with the exact volume relaxation and an experimental adapter."""

    torch.manual_seed(seed)
    base = ThermoModel(toy_config(thermal_relaxation="exact")).eval()
    adapter = {"experimental_static_offset": True, "experimental_pressure_shift": True, "experimental_electronic": True}
    model = ThermoModel(replace(base.config, **adapter)).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    torch.manual_seed(11 + seed)
    _randomize(model, scale=0.1)
    return model


def _unstable_at_experimental_level(monkeypatch: pytest.MonkeyPatch, structure: int = 0) -> None:
    """Give the atoms of one structure a large Grueneisen parameter and a small B' at level "experimental" only, so that
    its free energy has no minimum at high temperature."""

    original = ThermodynamicHead.experimental_terms

    def unstable(self, coefficients):
        terms = original(self, coefficients)
        eos = (coefficients.equation_of_state if terms.equation_of_state is None else terms.equation_of_state).clone()
        rows = coefficients.atom_to_graph == structure
        eos[rows, 7] += 4.0
        eos[rows, 6] -= 3.0
        return terms._replace(equation_of_state=eos)

    monkeypatch.setattr(ThermodynamicHead, "experimental_terms", unstable)


def _own_roots(model: ThermoModel, coefficients, t, p, graphs, mode: int) -> thermo.RelaxationRoot:
    """The relaxation root that ``evaluate`` finds for each query."""

    seen = []
    original = thermo.rows.gruneisen_relaxation_root

    def record(*args, **kwargs):
        root = original(*args, **kwargs)
        seen.append(root)
        return root

    thermo.rows.gruneisen_relaxation_root = record
    try:
        with torch.no_grad():
            model.evaluate(coefficients, t, p, graphs, torch.full_like(graphs, mode))
    finally:
        thermo.rows.gruneisen_relaxation_root = original
    assert len(seen) == 1
    n = t.shape[0]
    root = seen[0]
    return thermo.RelaxationRoot(*(value[:n] for value in root))


def test_missing_minimum_is_flagged_at_the_experimental_level(monkeypatch) -> None:
    """The flags follow the relaxation root of the experimental response (as for PmFe2), while the level that the adapter
    corrects has a minimum at every state."""

    model = _exact_adapter()
    _unstable_at_experimental_level(monkeypatch)
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    structures = crystals()
    grid = {"temperature_K": TEMPERATURES, "pressure_GPa": [0.0, 5.0], "properties": "all"}
    result = predictor.predict(structures, level="experimental", **grid)
    flags = result.validity
    # the root at every state, in the order structure, T, P
    features = predictor.features(structures)
    with torch.no_grad():
        raw = api._encode(model, features, predictor.max_trunk_edges)
    t_grid, p_grid = np.meshgrid(np.asarray(TEMPERATURES, np.float32), np.asarray([0.0, 5.0], np.float32),
                                 indexing="ij")
    count = len(structures)
    t = torch.as_tensor(np.tile(t_grid.reshape(-1), count))
    p = torch.as_tensor(np.tile(p_grid.reshape(-1), count))
    graphs = torch.arange(count).repeat_interleave(t_grid.size)
    root = _own_roots(model, raw, t, p, graphs, QUERY_MODE_EXPERIMENTAL)
    shape = flags.no_minimum.shape
    np.testing.assert_array_equal(flags.no_minimum, (~root.valid).numpy().reshape(shape))
    np.testing.assert_array_equal(flags.minimum_on_bound, root.on_bound.numpy().reshape(shape))
    np.testing.assert_array_equal(flags.curvature_nonpositive, (root.curvature <= 0.0).numpy().reshape(shape))
    assert flags.no_minimum[0].any()
    assert not flags.no_minimum[1:].any()
    assert (flags.minimum_on_bound | flags.curvature_nonpositive)[0].any()
    assert not (flags.minimum_on_bound & ~flags.no_minimum).any()
    assert not (flags.curvature_nonpositive & ~flags.no_minimum).any()
    # the level that the adapter corrects, here the base, is stable
    with torch.no_grad():
        corrected = model.head.level_coefficients(raw, "pbe")
        _, below = model.head.query_validity(corrected, t, p, graphs, torch.full_like(graphs, 3))
    assert not below.no_minimum.any()
    pbe = predictor.predict(structures, level="pbe", statistics="quantum", **grid).validity
    assert not pbe.no_minimum.any() and not pbe.volume_runaway.any()
    # an ensemble sets a flag where any member does
    other = _exact_adapter(seed=1)
    ensemble = EnsemblePredictor([model, other], FakeUMA(), device="cpu", feature_spec=TOY_SPEC)
    joint = ensemble.predict(structures, level="experimental", **grid).validity
    single = ThermoPredictor(other, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC).predict(
        structures, level="experimental", **grid).validity
    for name in VALIDITY_STATE_FIELDS:
        np.testing.assert_array_equal(getattr(joint, name), getattr(flags, name) | getattr(single, name), err_msg=name)
    np.testing.assert_array_equal(joint.state, flags.state | single.state)


def test_query_validity_returns_the_values_of_evaluate() -> None:
    """Exactly, for each query mode and for a batch that mixes modes. The flags of a mixed batch are those of each mode."""

    model = _exact_adapter()
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    with torch.no_grad():
        raw = api._encode(model, predictor.features(crystals()), predictor.max_trunk_edges)
    t = torch.tensor([300.0, 900.0, 1500.0, 2500.0, 3500.0, 600.0])
    p = torch.tensor([0.0, 5.0, 0.0, 20.0, 1.0, 40.0])
    graphs = torch.tensor([0, 1, 2, 0, 1, 2])
    for mode in (0, 1, 2, 3, 4):
        modes = torch.full_like(graphs, mode)
        with torch.no_grad():
            expected = model.evaluate(raw, t, p, graphs, modes)
            output, _ = model.head.query_validity(raw, t, p, graphs, modes)
        for name in ThermoOutput._fields:
            torch.testing.assert_close(getattr(output, name), getattr(expected, name), rtol=0.0, atol=0.0)
    mixed = torch.tensor([4, 3, 4, 0, 4, 1])
    with torch.no_grad():
        expected = model.evaluate(raw, t, p, graphs, mixed)
        output, checks = model.head.query_validity(raw, t, p, graphs, mixed)
    for name in ThermoOutput._fields:
        torch.testing.assert_close(getattr(output, name), getattr(expected, name), rtol=0.0, atol=0.0)
    for mode in (4, 3, 0, 1):
        rows = torch.nonzero(mixed == mode, as_tuple=True)[0]
        with torch.no_grad():
            _, alone = model.head.query_validity(raw, t[rows], p[rows], graphs[rows], mixed[rows])
        for name in checks._fields:
            torch.testing.assert_close(getattr(checks, name)[rows], getattr(alone, name), msg=name)


def test_volume_runaway_and_negative_entropy_flags(monkeypatch) -> None:
    """``volume_runaway``: V outside exp(+-c) V_M(P), with the strain cap c and the static volume V_M, or not finite.
    ``entropy_negative``: S < -ENTROPY_NEGATIVE_TOLERANCE, for quantum statistics only."""

    model = _exact_adapter()
    cap = thermo.EXACT_RELAXATION_STRAIN_CAP
    reference = torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    volume = torch.tensor([10.0, 10.0 * math.exp(cap) * 1.001, 10.0 * math.exp(-cap) * 0.999, math.nan, 362.0, 10.0])
    entropy = torch.tensor([1e-4, -2.0 * ENTROPY_NEGATIVE_TOLERANCE, -0.5 * ENTROPY_NEGATIVE_TOLERANCE, 0.0, 6e-3,
                            -1e-3])
    ones = torch.ones(6)

    def crafted(self, coefficients, temperature_K, pressure_GPa, query_to_graph=None, query_mode=None):
        output = ThermoOutput(ones, volume, entropy, ones, ones, ones)
        return output, ResponseDiagnostics(-ones, torch.zeros(6, dtype=torch.bool), torch.zeros(6, dtype=torch.bool),
                                           torch.zeros(6, dtype=torch.bool), reference)

    monkeypatch.setattr(ThermodynamicHead, "respond_with_diagnostics", crafted)
    for mode, quantum in ((0, True), (1, False), (2, False), (3, True), (4, True)):
        modes = torch.full((6,), mode)
        _, checks = model.head.query_validity(None, ones, ones, None, modes)
        assert checks.volume_runaway.tolist() == [False, True, True, True, True, False]
        expected = [False, True, False, False, False, True] if quantum else [False] * 6
        assert checks.entropy_negative.tolist() == expected, mode
        assert checks.volume_nonpositive.tolist() == [False] * 6
    _, checks = model.head.query_validity(None, ones, ones, None, None)  # no modes: quantum harmonic
    assert checks.entropy_negative.tolist() == [False, True, False, False, False, True]


def test_nonfinite_values_mark_the_state(monkeypatch) -> None:
    """A NaN or infinite value sets ``nonfinite`` for every statistics, and one failing member marks the state of an
    ensemble."""

    model = _exact_adapter()
    reference = torch.full((5,), 10.0)
    gibbs = torch.tensor([0.0, 0.0, math.nan, 0.0, 0.0])
    volume = torch.tensor([10.0, math.nan, 10.0, math.inf, 10.0])
    entropy = torch.tensor([1e-4, 1e-4, 1e-4, 1e-4, -math.inf])
    ones = torch.ones(5)

    def crafted(self, coefficients, temperature_K, pressure_GPa, query_to_graph=None, query_mode=None):
        output = ThermoOutput(gibbs, volume, entropy, ones, ones, ones)
        return output, ResponseDiagnostics(-ones, torch.zeros(5, dtype=torch.bool), torch.zeros(5, dtype=torch.bool),
                                           torch.zeros(5, dtype=torch.bool), reference)

    with monkeypatch.context() as patch:
        patch.setattr(ThermodynamicHead, "respond_with_diagnostics", crafted)
        for mode in (0, 1, 2, 3, 4):
            _, checks = model.head.query_validity(None, ones, ones, None, torch.full((5,), mode))
            assert checks.nonfinite.tolist() == [False, True, True, True, True], mode
            assert checks.volume_nonpositive.tolist() == [False] * 5
    # an ensemble member with a NaN V at the first state of the first structure
    other = _exact_adapter(seed=1)
    original = ThermodynamicHead.respond_with_diagnostics

    def nan_volume(coefficients, temperature_K, pressure_GPa, query_to_graph=None, query_mode=None):
        output, diagnostics = original(other.head, coefficients, temperature_K, pressure_GPa, query_to_graph, query_mode)
        bad = output.volume_A3_per_atom.clone()
        bad[0] = math.nan
        return output._replace(volume_A3_per_atom=bad), diagnostics

    monkeypatch.setattr(other.head, "respond_with_diagnostics", nan_volume)
    ensemble = EnsemblePredictor([model, other], FakeUMA(), device="cpu", feature_spec=TOY_SPEC)
    grid = {"temperature_K": [300.0, 1000.0], "pressure_GPa": [0.0], "properties": "all"}
    flags = ensemble.predict(crystals(), level="pbe", **grid).validity
    assert flags.nonfinite[0, 0, 0] and flags.state[0, 0, 0] and flags.volume_runaway[0, 0, 0]
    assert flags.member_fraction["nonfinite"][0, 0, 0] == 0.5
    assert int(flags.nonfinite.sum()) == 1


def test_state_joins_all_flags_but_volume_runaway() -> None:
    """``ValidityFlags.state`` joins all flags except ``volume_runaway``, which marks only V, B and alpha as unreliable."""

    shape = (2, 3, 2)
    zeros = np.zeros(shape, dtype=bool)
    dimensionality = [SimpleNamespace(low_dimensional=False, dimtype="3D") for _ in range(shape[0])]

    def at(b: int, t: int, p: int) -> np.ndarray:
        flag = zeros.copy()
        flag[b, t, p] = True
        return flag

    runaway = at(0, 1, 0)
    member = {name: zeros for name in VALIDITY_STATE_FIELDS} | {"volume_runaway": runaway}
    flags = _validity_flags([member], dimensionality)
    assert flags.volume_runaway[0, 1, 0] and not flags.state.any()
    for name in VALIDITY_STATE_FIELDS:
        if name == "volume_runaway":
            continue
        one = _validity_flags([member | {name: at(1, 2, 1)}], dimensionality)
        np.testing.assert_array_equal(one.state, at(1, 2, 1), err_msg=name)
    melted = replace(flags, above_melting=at(1, 0, 1))
    np.testing.assert_array_equal(melted.state, at(1, 0, 1))
    # an ensemble sets a flag where any member does
    other = {name: zeros for name in VALIDITY_STATE_FIELDS} | {"volume_runaway": runaway | at(1, 1, 1)}
    joint = _validity_flags([member, other], dimensionality)
    np.testing.assert_array_equal(joint.volume_runaway, runaway | at(1, 1, 1))
    fraction = joint.member_fraction["volume_runaway"]
    assert fraction[0, 1, 0] == 1.0 and fraction[1, 1, 1] == 0.5
    assert not joint.state.any()


def test_experimental_diagnostics_are_those_at_the_shifted_pressure() -> None:
    """B = -V / (dV/dP), and the static volume is that of the pressure with the adapter's shift."""

    _, model = _models(experimental_pressure_shift=True)
    _set_bias(model, "pressure_shift", 1.5)
    coefficients = model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)
    t, p, graphs = QUERIES
    with torch.no_grad():
        output, diagnostics = model.head.respond_with_diagnostics(
            coefficients, t, p, graphs, torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL))
        setup = model.head._experimental_setup(coefficients, p, graphs)
        _, cold = thermo.atomwise_thermodynamic_response(
            setup.zero_pressure, setup.coefficients.equation_of_state, setup.coefficients.atom_to_graph,
            torch.zeros_like(t), setup.pressure_GPa, graphs, return_diagnostics=True, **setup.arguments)
    assert bool((setup.pressure_GPa > p + 1.0).all())
    derivative = diagnostics.volume_pressure_derivative_A3_per_GPa
    torch.testing.assert_close(output.bulk_modulus_GPa, -output.volume_A3_per_atom / derivative, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(diagnostics.static_volume_A3_per_atom, cold.static_volume_A3_per_atom, rtol=1e-6,
                               atol=1e-6)


def test_minimum_needs_a_curvature_above_the_floor(monkeypatch) -> None:
    """A root whose curvature is at most EXACT_RELAXATION_MIN_CURVATURE times the static curvature sum V_M B_M is no
    minimum: its values are those at the fixed position. The floor changes no other state."""

    model = _exact_adapter()
    _unstable_at_experimental_level(monkeypatch)
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    structures = crystals()
    with torch.no_grad():
        raw = api._encode(model, predictor.features(structures), predictor.max_trunk_edges)
    t = torch.arange(300.0, 4001.0, 100.0).repeat(len(structures))
    graphs = torch.arange(len(structures)).repeat_interleave(t.shape[0] // len(structures))
    p = torch.zeros_like(t)
    four = torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL)

    def evaluate():
        root = _own_roots(model, raw, t, p, graphs, QUERY_MODE_EXPERIMENTAL)
        with torch.no_grad():
            output, checks = model.head.query_validity(raw, t, p, graphs, four)
        return root, output, checks

    root, output, checks = evaluate()
    assert bool((root.curvature_floor > 0.0).all())
    assert not bool((root.valid & (root.curvature <= root.curvature_floor)).any())
    np.testing.assert_array_equal(checks.curvature_nonpositive.numpy(), (root.curvature <= root.curvature_floor).numpy())
    np.testing.assert_array_equal(checks.no_minimum.numpy(), (~root.valid).numpy())
    # without a floor the values are the same, since no state of this grid lies between zero and the floor
    monkeypatch.setattr(thermo.relaxation, "EXACT_RELAXATION_MIN_CURVATURE", 0.0)
    zero_root, zero_output, _ = evaluate()
    between = (zero_root.curvature > 0.0) & (zero_root.curvature <= root.curvature_floor)
    assert not bool(between.any())
    for name in ThermoOutput._fields:
        torch.testing.assert_close(getattr(zero_output, name), getattr(output, name), rtol=0.0, atol=0.0)
    # a floor above some of the curvatures, which are 1.0-2.1 times the static one
    monkeypatch.setattr(thermo.relaxation, "EXACT_RELAXATION_MIN_CURVATURE", 1.05)
    high_root, high_output, high_checks = evaluate()
    moved = root.valid & ~high_root.valid
    assert bool(moved.any()) and not bool((high_root.valid & ~root.valid).any())
    torch.testing.assert_close(high_root.position, root.position, rtol=0.0, atol=0.0)
    assert bool(high_checks.no_minimum[moved].all()) and bool(high_checks.curvature_nonpositive[moved].all())
    kept = ~moved
    for name in ThermoOutput._fields:
        torch.testing.assert_close(getattr(high_output, name)[kept], getattr(output, name)[kept], rtol=0.0, atol=0.0)
    # V at the fixed position is close to V at the minimum
    torch.testing.assert_close(high_output.volume_A3_per_atom[moved], output.volume_A3_per_atom[moved], rtol=1e-3,
                               atol=0.0)
