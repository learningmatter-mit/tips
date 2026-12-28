"""The level "r2scan": the overlay on a base model (ModelConfig.r2scan_*) with its components and bundles, experimental
adapters stacked on it, and the API's level argument."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from adapter_utils import fit_args
from test_api import TOY_SPEC, FakeUMA, _fit_calibrators, crystals, toy_config, toy_members
from test_experimental import QUERIES, _base_config, _randomize
from test_model import REFERENCE_VOLUMES, _graph_inputs

from tips import api
from tips.api import EnsemblePredictor, PretrainedEnsemble, ThermoPredictor, load_pretrained
from tips.checkpoint import (
    ADAPTER_CONFIG_FILENAME,
    R2SCAN_CONFIG_FILENAME,
    attach_experimental_adapter,
    attach_static_component,
    attach_static_teacher_composition,
    bundle_root,
    load_model_bundle,
    overlay_digest,
    overlay_fields,
    save_experimental_adapter,
    save_model_bundle,
    save_overlay,
)
from tips.fit.adapter.frozen_inputs import FrozenInputs
from tips.fit.adapter.metrics import evaluate_queries
from tips.fit.adapter.start import experimental_model
from tips.fit.level.distill_losses import pressure_bounds
from tips.model import (
    EXPERIMENTAL_PRESSURE_BOUND_GPA,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM_PHYSICAL,
    QUERY_MODES,
    R2SCAN_EOS_DERIVATIVE_BOUND,
    R2SCAN_EOS_LOG_BULK_BOUND,
    ThermoModel,
    scaled_spectrum_columns,
    spectral_log_scale,
    uma_invariants,
)
from tips.thermo import GPA_A3_TO_EV, spectral_parameters
from tips.uncertainty import IntervalCalibrator

OVERLAY = {"r2scan_overlay": True, "r2scan_overlay_width": 16, "r2scan_overlay_layers": 2}
PRESSURE = {**OVERLAY, "r2scan_pressure_shift": True}
METAL_RULE = {"r2scan_metal_gate": "spectral", "r2scan_metal_rule": "composition", "r2scan_metal_spectral": "composition"}
METALS = torch.tensor([14, 8, 14, 6, 13, 29, 30])  # structure 0 holds nonmetals, structure 1 (Al, Cu, Zn) is all-metal


# ------------------------------------------------------------------------------------------------ models and checks
def _with(model: ThermoModel, **changes) -> ThermoModel:
    """``model`` with configuration changes and its own weights."""

    changed = ThermoModel(replace(model.config, **changes)).eval()
    assert not changed.load_state_dict(model.state_dict(), strict=False).unexpected_keys
    return changed


def _models(**changes) -> tuple[ThermoModel, ThermoModel]:
    """A base model (its gate moved off the start) and the same weights with an r2SCAN overlay."""

    torch.manual_seed(4)
    base = ThermoModel(_base_config(**changes)).eval()
    with torch.no_grad():
        for parameter in base.head.instability_gate_head[-1].parameters():
            parameter.normal_(0.0, 0.5)
    return base, _with(base, **OVERLAY)


def _pressure_models() -> tuple[ThermoModel, ThermoModel]:
    """A base model and the same weights with an r2SCAN overlay with the volume part (pressure shift)."""

    base, _ = _models()
    return base, _with(base, **PRESSURE)


def _shift(model: ThermoModel, scale: float = 0.5, bias: float = 0.0) -> None:
    """A random output layer of the spectral part plus a uniform raw shift ``bias``."""

    final = model.head.r2scan.network[-1]
    with torch.no_grad():
        final.weight.normal_(0.0, scale)
        final.bias.fill_(bias)


def _push(model: ThermoModel, bias: float, scale: float = 0.0) -> None:
    """The volume part's raw outputs: ``bias`` plus a random part (about 2 GPa per unit before saturation)."""

    final = model.head.r2scan.pressure_network[-1]
    with torch.no_grad():
        final.weight.normal_(0.0, scale)
        final.bias.fill_(bias)


def _shifted_level(**changes) -> ThermoModel:
    """A level with nonzero spectral and volume parts; ``changes`` add components at their (zero) start."""

    _, model = _pressure_models()
    _shift(model, scale=0.05, bias=1.0)
    _push(model, 1.0, scale=0.3)
    return _with(model, **changes) if changes else model


def _encode(model: ThermoModel, numbers: torch.Tensor | None = None):
    inputs = list(_graph_inputs())
    inputs[1] = inputs[1] if numbers is None else numbers
    return model.encode(*inputs, reference_volume_A3=REFERENCE_VOLUMES)


def _coefficients(model: ThermoModel, numbers: torch.Tensor | None = None, level: str = "r2scan"):
    with torch.no_grad():
        return model.head.level_coefficients(_encode(model, numbers), level)


def _evaluate(model: ThermoModel, mode: int, level: str = "pbe", dt: float = 0.0, dp: float = 0.0,
              numbers: torch.Tensor | None = None):
    coefficients = _encode(model, numbers) if mode == QUERY_MODE_EXPERIMENTAL else _coefficients(model, numbers, level)
    t, p, graphs = QUERIES
    with torch.no_grad():
        return model.evaluate(coefficients, t + dt, p + dp, graphs, torch.full_like(graphs, mode))


def _assert_same(actual, expected) -> None:
    for value, reference in zip(actual, expected, strict=True):
        assert torch.equal(value, reference)


def _assert_maxwell(model: ThermoModel, mode: int, numbers: torch.Tensor | None = None) -> None:
    """S = -dG/dT, V = dG/dP and C_P = T dS/dT at level r2scan (all queries but the coldest)."""

    def at(dt: float = 0.0, dp: float = 0.0):
        output = _evaluate(model, mode, "r2scan", dt, dp, numbers)
        return type(output)(*(value[1:].double() for value in output))

    out = at()
    entropy = -(at(2.0).gibbs_residual_eV_per_atom - at(-2.0).gibbs_residual_eV_per_atom) / 4.0
    volume = (at(dp=0.05).gibbs_residual_eV_per_atom - at(dp=-0.05).gibbs_residual_eV_per_atom) / 0.1 / GPA_A3_TO_EV
    slope = (at(5.0).entropy_eV_per_atom_K - at(-5.0).entropy_eV_per_atom_K) / 10.0
    torch.testing.assert_close(out.entropy_eV_per_atom_K, entropy, rtol=2e-4, atol=2e-7)
    torch.testing.assert_close(out.volume_A3_per_atom, volume, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out.heat_capacity_cp_eV_per_atom_K, QUERIES[0][1:].double() * slope, rtol=2e-3,
                               atol=1e-8)


def _assert_shares_add_up(model: ThermoModel, coefficients, modes: torch.Tensor | int) -> None:
    """The per-atom shares average to the responses, and their parts sum to the shares."""

    t, p, graphs = QUERIES
    modes = torch.full_like(graphs, modes) if isinstance(modes, int) else modes
    with torch.no_grad():
        full = model.evaluate(coefficients, t, p, graphs, modes)
        parts = model.atomwise_contributions(coefficients, t, p, graphs, modes)
    counts = torch.bincount(parts.query_index, minlength=t.shape[0])
    for values, field in ((parts.gibbs_residual_eV, full.gibbs_residual_eV_per_atom),
                          (parts.entropy_eV_per_K, full.entropy_eV_per_atom_K),
                          (parts.volume_A3, full.volume_A3_per_atom)):
        mean = values.new_zeros(t.shape).index_add_(0, parts.query_index, values) / counts
        torch.testing.assert_close(mean, field, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(parts.gibbs_parts_eV.sum(dim=1), parts.gibbs_residual_eV)
    torch.testing.assert_close(parts.entropy_parts_eV_per_K.sum(dim=1), parts.entropy_eV_per_K)


def _structure_mean(values: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    return values.new_zeros(2).index_add_(0, batch, values) / torch.bincount(batch)


# ------------------------------------------------------------------------------------------------ spectral part
@pytest.mark.parametrize(("fields", "message"), [
    ({"r2scan_pressure_shift": True}, "r2scan_pressure_shift needs"),
    ({**OVERLAY, "r2scan_overlay_layers": 0}, "positive"),
    ({**OVERLAY, "r2scan_metal_gate": "spectral"}, "needs r2scan_metal_rule=composition"),
    ({**OVERLAY, "r2scan_eos_shift": True, "r2scan_eos_volume": "kept"}, "needs r2scan_pressure_shift"),
])
def test_level_configuration_errors(fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _base_config(**fields)


@pytest.mark.parametrize(("without", "fields", "added"), [
    ({}, OVERLAY, "head.r2scan."), (OVERLAY, PRESSURE, "head.r2scan.pressure_network.")])
def test_added_parts_keep_the_initialization_of_the_others(without: dict, fields: dict, added: str) -> None:
    states = []
    for changes in (without, fields):
        torch.manual_seed(2)
        states.append(ThermoModel(_base_config(**changes)).state_dict())
    plain, extended = states
    assert all(torch.equal(value, extended[name]) for name, value in plain.items())
    assert all(name.startswith(added) for name in set(extended) - set(plain))


@pytest.mark.parametrize("mode", QUERY_MODES)
def test_overlay_starts_at_the_base_and_leaves_level_pbe(mode: int) -> None:
    base, overlaid = _models()
    reference = _evaluate(base, mode)
    _assert_same(_evaluate(overlaid, mode, "r2scan"), reference)
    _shift(overlaid)
    _assert_same(_evaluate(overlaid, mode, "pbe"), reference)
    moved = _evaluate(overlaid, mode, "r2scan")
    assert not torch.allclose(moved.gibbs_residual_eV_per_atom, reference.gibbs_residual_eV_per_atom)


def test_overlay_scales_each_atoms_spectrum_from_its_own_invariants() -> None:
    _, model = _models()
    _shift(model)
    embeddings, numbers, edges, vectors, batch = _graph_inputs()
    coefficients = _encode(model)
    overlay = model.head.r2scan
    standardized = (uma_invariants(embeddings, model.config) - overlay.uma_mean) / overlay.uma_std
    torch.testing.assert_close(coefficients.r2scan, overlay.network(standardized))
    log_scale = spectral_log_scale(coefficients.r2scan[:, 0])
    assert bool((log_scale.abs() > 1e-3).all())
    shifted = model.head.level_coefficients(coefficients, "r2scan")
    minimum = model.config.einstein_temperature_min
    before, weights = spectral_parameters(coefficients.zero_pressure[:, :8], einstein_temperature_min=minimum)
    after, weights_after = spectral_parameters(shifted.zero_pressure[:, :8], einstein_temperature_min=minimum)
    torch.testing.assert_close(after - minimum, (before - minimum) * log_scale.exp().unsqueeze(1), rtol=1e-5, atol=1e-9)
    # The mixture weights, the corrections, the anharmonic columns and the equation of state stay.
    assert torch.equal(shifted.zero_pressure[:, 3:], coefficients.zero_pressure[:, 3:]) and torch.equal(weights,
                                                                                                        weights_after)
    assert torch.equal(shifted.equation_of_state, coefficients.equation_of_state) and shifted.r2scan is None
    with pytest.raises(ValueError, match="apply once"):
        model.head.level_coefficients(shifted, "r2scan")
    # New embeddings of structure 1's atoms leave structure 0's shifts alone.
    moved = embeddings.clone()
    moved[4:] = torch.randn_like(moved[4:])
    other = model.encode(moved, numbers, edges, vectors, batch, reference_volume_A3=REFERENCE_VOLUMES)
    torch.testing.assert_close(other.r2scan[:4], coefficients.r2scan[:4])
    assert not torch.allclose(other.r2scan[4:], coefficients.r2scan[4:])


@pytest.mark.parametrize("mode", QUERY_MODES)
def test_stiffer_spectrum_lowers_the_entropy(mode: int) -> None:
    _, model = _models()
    _shift(model, scale=0.05, bias=2.0)
    _assert_maxwell(model, mode)
    entropy, base = (_evaluate(model, mode, level).entropy_eV_per_atom_K[1:] for level in ("r2scan", "pbe"))
    assert bool((entropy < base).all())


# ------------------------------------------------------------------------------------------------ bundles
@pytest.mark.parametrize("changes", [
    {},
    {"r2scan_eos_shift": True},
    {"r2scan_eos_shift": True, "r2scan_eos_volume": "kept", **METAL_RULE},
], ids=lambda changes: "+".join(changes).replace("r2scan_", "") or "volume")
def test_overlay_bundle_round_trip(tmp_path: Path, changes: dict) -> None:
    model = _shifted_level(**changes)
    for name, value in model.state_dict().items():
        if name.startswith("head.r2scan."):
            value += 0.05 * torch.rand_like(value)
    base_dir = save_model_bundle(tmp_path / "base", _models()[0])
    overlay_dir = save_overlay(tmp_path / "r2scan", model, "r2scan", base_bundle=base_dir, metadata={"fit": 1})
    loaded, metadata = load_model_bundle(overlay_dir, backend="torch")
    assert loaded.config == model.config and metadata["r2scan_overlay"]["metadata"] == {"fit": 1}
    assert bundle_root(overlay_dir, metadata) == base_dir
    assert all(torch.equal(loaded.state_dict()[name], value) for name, value in model.state_dict().items())
    for mode in (0, 3):
        _assert_same(_evaluate(loaded, mode, "r2scan"), _evaluate(model, mode, "r2scan"))


def test_overlay_bundle_checks_its_component_layout(tmp_path: Path) -> None:
    base_dir = save_model_bundle(tmp_path / "base", _models()[0])
    overlay_dir = save_overlay(tmp_path / "r2scan", _shifted_level(), "r2scan", base_bundle=base_dir)
    payload = json.loads((overlay_dir / R2SCAN_CONFIG_FILENAME).read_text())
    assert payload["components"] == [{"name": "spectral", "columns": [0, 1]}, {"name": "volume", "columns": [1, 2]}]
    payload["components"].pop()
    (overlay_dir / R2SCAN_CONFIG_FILENAME).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="records the components"):
        load_model_bundle(overlay_dir, backend="torch")


def test_adapter_and_overlay_bundles_check_the_levels_below_them(tmp_path: Path) -> None:
    base, _ = _models()
    level = _shifted_level()
    base_dir = save_model_bundle(tmp_path / "base", base)
    overlay_dir = save_overlay(tmp_path / "r2scan", level, "r2scan", base_bundle=base_dir)
    for model, below, name in ((level, overlay_dir, "stacked"), (base, base_dir, "plain")):
        adapted = _with(model, experimental_static_offset=True)
        save_experimental_adapter(tmp_path / name, adapted, base_bundle=below)
        assert load_model_bundle(tmp_path / name, backend="torch")[0].config.levels == adapted.config.levels
    for directory, other in ((tmp_path / "stacked", base_dir), (tmp_path / "plain", overlay_dir),
                             (overlay_dir, tmp_path / "plain")):
        with pytest.raises(ValueError, match="fitted on the levels"):
            load_model_bundle(directory, backend="torch", base_bundle=other)


# ------------------------------------------------------------------------------------------------ volume part
@pytest.mark.parametrize("mode", QUERY_MODES)
def test_pressure_shift_is_a_legendre_shift_that_keeps_the_static_energy(mode: int) -> None:
    """G(T, P + p) - [H_s(p) - H_s(0)]: V, S, C_P, B and alpha are those at P + p."""

    base, model = _pressure_models()
    _assert_same(_evaluate(model, mode, "r2scan"), _evaluate(base, mode))  # zero raw outputs
    _push(model, 1.5)  # about 3 GPa
    coefficients = _coefficients(model)
    p = coefficients.pressure_shift
    assert p.shape == (2,) and bool((p > 2.0).all() & (p < 3.1).all())
    t, pressure, graphs = QUERIES
    modes = torch.full_like(graphs, mode)
    with torch.no_grad():
        moved = model.evaluate(coefficients, t, pressure, graphs, modes)
        reference = base.evaluate(_encode(base), t, pressure + p[graphs], graphs, modes)
    for name in ("volume_A3_per_atom", "entropy_eV_per_atom_K", "heat_capacity_cp_eV_per_atom_K", "bulk_modulus_GPa",
                 "thermal_expansion_1_per_K"):
        torch.testing.assert_close(getattr(moved, name), getattr(reference, name), rtol=1e-6, atol=0.0)
    enthalpy = -coefficients.level_offset
    torch.testing.assert_close(enthalpy, model.head.static_enthalpy(coefficients, p))
    torch.testing.assert_close(
        moved.gibbs_residual_eV_per_atom,
        reference.gibbs_residual_eV_per_atom - _structure_mean(enthalpy, coefficients.atom_to_graph)[graphs],
        rtol=1e-6, atol=1e-7)
    start = _evaluate(base, mode)
    assert bool((moved.volume_A3_per_atom < start.volume_A3_per_atom).all())
    if mode in (0, 3):  # quantum statistics: the contracted cell is stiffer
        assert bool((moved.entropy_eV_per_atom_K[1:] < start.entropy_eV_per_atom_K[1:]).all())
    if mode == 0:  # at T = 0 only the zero-point energy changes
        zero, both = torch.zeros(2), torch.arange(2)
        with torch.no_grad():
            cold = model.evaluate(coefficients, zero, zero, both, torch.zeros_like(both)).gibbs_residual_eV_per_atom
            gain = cold - base.evaluate(_encode(base), zero, zero, both,
                                        torch.zeros_like(both)).gibbs_residual_eV_per_atom
        assert bool((gain > 0.0).all() & (gain < 0.05).all())


@pytest.mark.parametrize("mode", [0, 2, 3])
def test_pressure_shift_level_is_maxwell_consistent_and_splits_per_atom(mode: int) -> None:
    model = _shifted_level()
    _assert_maxwell(model, mode)
    _assert_shares_add_up(model, _coefficients(model), mode)


# ------------------------------------------------------------------------------------------------ equation of state and metals
def test_eos_component_shifts_the_equation_of_state() -> None:
    """B0 exp(dlnB0) and B' + dB', each shift b tanh(r / b) of its raw column."""

    model = _shifted_level()
    shifted = _with(model, r2scan_eos_shift=True)
    for mode in (0, 3):
        _assert_same(_evaluate(shifted, mode, "r2scan"), _evaluate(model, mode, "r2scan"))  # zero outputs
    with torch.no_grad():
        shifted.head.r2scan.eos_network[-1].bias.copy_(torch.tensor([0.1, 0.4]))
    old, new = _encode(shifted).equation_of_state.double(), _coefficients(shifted).equation_of_state.double()
    offset = shifted.config.bulk_init_offset_GPa
    bulk, derivative = (b * math.tanh(r / b) for r, b in (
        (0.1, R2SCAN_EOS_LOG_BULK_BOUND), (0.4, R2SCAN_EOS_DERIVATIVE_BOUND)))
    torch.testing.assert_close(F.softplus(new[:, 3] + offset), F.softplus(old[:, 3] + offset) * math.exp(bulk))
    torch.testing.assert_close(F.softplus(new[:, 6]), F.softplus(old[:, 6]) + derivative)
    others = [0, 1, 2, 4, 5, 7, 8]
    assert torch.equal(new[:, others], old[:, others])
    _assert_maxwell(shifted, 3)


def test_all_metal_structures_take_the_spectral_shift_of_the_metal_table() -> None:
    """The composition mean of a per-element table replaces the network's shift, and the volume part stays."""

    model = _shifted_level()
    gated = _with(model, **METAL_RULE)
    encoded, full, start = _encode(gated, METALS), _coefficients(model, METALS), _coefficients(gated, METALS)
    metal = encoded.atom_to_graph == 1
    assert torch.equal(start.zero_pressure[metal], encoded.zero_pressure[metal])  # the table starts at zero
    with torch.no_grad():
        gated.head.r2scan.metal_element_shift[[13, 29, 30, 8, 14]] = torch.tensor([0.05, 0.10, -0.02, 0.3, -0.3])
    shift = torch.full((3,), (0.05 + 0.10 - 0.02) / 3.0)
    for numbers in (METALS, torch.tensor([14, 8, 14, 6, 30, 13, 29])):  # one composition, two arrangements
        level, plain = _coefficients(gated, numbers), _encode(gated, numbers)
        torch.testing.assert_close(level.zero_pressure[metal],
                                   scaled_spectrum_columns(plain.zero_pressure[metal], shift))
    level = _coefficients(gated, METALS)
    torch.testing.assert_close(level.zero_pressure[~metal], full.zero_pressure[~metal])
    for name in ("equation_of_state", "pressure_shift", "level_offset"):
        assert torch.equal(getattr(level, name), getattr(full, name)), name


# ------------------------------------------------------------------------------------------------ static component
DISTILLED_TERMS = {
    "experimental_static_offset": True,
    "experimental_static_features": "uma",
    "experimental_static_local": True,
    "experimental_static_width": 24,
    "experimental_static_layers": 2,
    "experimental_composition_offset": True,
    "experimental_hubbard_offset": True,
    "experimental_pressure_shift": True,
    "experimental_electronic": True,
}
ELEMENTS = {6: 0.02, 8: -0.1, 13: -0.03, 14: 0.05}


def _distilled(tmp_path: Path, base: ThermoModel):
    """The directories of a base bundle and of a random adapter with a distilled adapter's terms on it."""

    adapted = _with(base, **DISTILLED_TERMS)
    _randomize(adapted)
    with torch.no_grad():
        adapted.head.experimental.hubbard_offset_eV.normal_()
        adapted.head.experimental.static_uma_mean.normal_(0.0, 0.1)
    base_dir = save_model_bundle(tmp_path / "base", base)
    return base_dir, save_experimental_adapter(tmp_path / "distilled", adapted, base_bundle=base_dir)


def _with_static(model: ThermoModel, **changes) -> ThermoModel:
    """``model`` with experimental_* options changed in the static component's fields."""

    fields = {**json.loads(model.config.r2scan_static), **changes}
    return _with(model, r2scan_static=json.dumps(fields, sort_keys=True))


def _static_column(model: ThermoModel, numbers: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return _encode(model, numbers).r2scan[:, -1]


def _element_constants(numbers: torch.Tensor) -> torch.Tensor:
    return torch.tensor([ELEMENTS.get(int(z), 0.0) for z in numbers])


def test_static_component_gives_the_distilled_static_offset(tmp_path: Path) -> None:
    """The adapter's static energy terms plus the per-element constants, constant in T and P; its pressure and
    electronic terms are left out."""

    base, _ = _pressure_models()
    model = _shifted_level()
    _, adapter_dir = _distilled(tmp_path, base)
    static = attach_static_component(model, adapter_dir, ELEMENTS).eval()
    assert static.head.r2scan.static.terms == ("static_offset", "composition_offset", "hubbard_offset")
    distilled, _ = load_model_bundle(adapter_dir, backend="torch")
    with torch.no_grad():
        expected = distilled.head.experimental_terms(_encode(distilled)).static_offset_eV
        coefficients = _encode(static)
    expected = expected + _element_constants(_graph_inputs()[1])
    assert torch.equal(coefficients.r2scan[:, -1], expected)
    level, without = _coefficients(static), _coefficients(model)
    torch.testing.assert_close(level.level_offset - without.level_offset, expected)
    with pytest.raises(ValueError, match="2 columns, this overlay 3"):  # outputs without the static column
        static.head.level_coefficients(coefficients._replace(r2scan=coefficients.r2scan[:, :2]), "r2scan")
    mean = _structure_mean(expected, level.atom_to_graph)[QUERIES[2]]
    for mode in QUERY_MODES:
        a, b = _evaluate(static, mode, "r2scan"), _evaluate(model, mode, "r2scan")
        torch.testing.assert_close(a.gibbs_residual_eV_per_atom - b.gibbs_residual_eV_per_atom, mean, rtol=1e-5,
                                   atol=1e-6)
        for name in ("volume_A3_per_atom", "entropy_eV_per_atom_K", "heat_capacity_cp_eV_per_atom_K"):
            assert torch.equal(getattr(a, name), getattr(b, name))


def test_structure_mask_zeroes_the_structure_term_of_all_metal_compositions(tmp_path: Path) -> None:
    """experimental_structure_mask "all_metal" in the experimental adapter and in the level's static component."""

    base, _ = _pressure_models()
    model = _shifted_level()
    _, adapter_dir = _distilled(tmp_path, base)
    distilled, _ = load_model_bundle(adapter_dir, backend="torch")
    adapter = _with(distilled, experimental_structure_mask="all_metal")
    with torch.no_grad():
        plain, masked = (m.head.experimental_terms(_encode(m, METALS)) for m in (distilled, adapter))
    metal = _graph_inputs()[4] == 1
    assert bool((plain.structure_offset_eV[metal] != 0.0).all()) and not masked.structure_offset_eV[metal].any()
    assert torch.equal(masked.composition_offset_eV, plain.composition_offset_eV)
    assert torch.equal(masked.static_offset_eV[~metal], plain.static_offset_eV[~metal])
    torch.testing.assert_close(masked.static_offset_eV[metal],
                               plain.static_offset_eV[metal] - plain.structure_offset_eV[metal])
    static = attach_static_component(model, adapter_dir, ELEMENTS).eval()
    column = _static_column(_with_static(static, experimental_structure_mask="all_metal"), METALS)
    assert torch.equal(column[~metal], _static_column(static, METALS)[~metal])
    torch.testing.assert_close(column[metal], masked.composition_offset_eV[metal] + _element_constants(METALS)[metal])


def test_structure_mask_fill_takes_the_teachers_composition_energy(tmp_path: Path) -> None:
    """A static component whose structure offset carries the whole teacher (its composition network is zero): masked
    structures take an attached composition-only fit; with a bound B its deviation d becomes B tanh(d / B)."""

    base, _ = _pressure_models()
    model = _shifted_level()
    base_dir, adapter_dir = _distilled(tmp_path, base)
    distilled, _ = load_model_bundle(adapter_dir, backend="torch")
    static = attach_static_component(model, adapter_dir, ELEMENTS).eval()
    with torch.no_grad():
        final = static.head.r2scan.static.networks["composition"][-1]
        final.weight.zero_()
        final.bias.zero_()
        teacher = distilled.head.experimental_terms(_encode(distilled, METALS)).composition_offset_eV
    metal = _graph_inputs()[4] == 1
    with pytest.raises(ValueError, match="identically zero"):  # masked structures would have no energy at all
        save_overlay(tmp_path / "refused", _with_static(static, experimental_structure_mask="all_metal"), "r2scan",
                     base_bundle=base_dir)
    taught = attach_static_teacher_composition(static, adapter_dir)
    full = _static_column(static, METALS)
    assert torch.equal(_static_column(taught, METALS), full)
    fill = {"experimental_structure_mask": "all_metal", "experimental_structure_mask_fill": "teacher_composition"}
    values = _static_column(_with_static(taught, **fill), METALS)
    assert torch.equal(values[~metal], full[~metal])
    torch.testing.assert_close(values[metal], teacher[metal] + _element_constants(METALS)[metal])
    bound = 0.02
    bounded = _with_static(taught, **fill, experimental_structure_mask_bound_meV=1000.0 * bound)
    soft = _static_column(bounded, METALS)
    assert torch.equal(soft[~metal], full[~metal])
    deviation = (full[metal] - values[metal]).mean()
    torch.testing.assert_close(soft[metal], full[metal] - deviation + bound * torch.tanh(deviation / bound))
    loaded, _ = load_model_bundle(save_overlay(tmp_path / "bounded", bounded, "r2scan", base_bundle=base_dir),
                                  backend="torch")
    assert torch.equal(_static_column(loaded, METALS), soft)


# ------------------------------------------------------------------------------------------------ experimental adapters
def _structure_first(tmp_path: Path, base: ThermoModel):
    """The directories of a base bundle, of a distilled adapter whose structure offset carries the static energy (its
    composition network is zero) and of its composition-only fit."""

    base_dir, distilled = _distilled(tmp_path, base)
    adapted, _ = load_model_bundle(distilled, backend="torch")
    with torch.no_grad():
        adapted.head.experimental.networks["composition"][-1].weight.zero_()
        adapted.head.experimental.networks["composition"][-1].bias.zero_()
    distilled = save_experimental_adapter(tmp_path / "distilled", adapted, base_bundle=base_dir)
    aux = _with(base, experimental_composition_offset=True, experimental_static_width=24, experimental_static_layers=2)
    _randomize(aux)
    return base_dir, distilled, save_experimental_adapter(tmp_path / "aux", aux, base_bundle=base_dir)


def _with_filled_static(model: ThermoModel, distilled: Path, teacher: Path) -> ThermoModel:
    taught = attach_static_teacher_composition(attach_static_component(model, distilled, ELEMENTS), teacher)
    return _with_static(taught, experimental_structure_mask="all_metal",
                        experimental_structure_mask_fill="teacher_composition",
                        experimental_structure_mask_bound_meV=20.0)


def _level(tmp_path: Path):
    """(base, level, overlay directory, distilled adapter, its composition-only fit) of a saved r2scan level: spectral
    and volume parts, a shifted equation of state, a metal table and a masked static component."""

    base, _ = _pressure_models()
    shifted = _with(_shifted_level(), **METAL_RULE, r2scan_eos_shift=True)
    with torch.no_grad():
        shifted.head.r2scan.eos_network[-1].bias.copy_(torch.tensor([0.1, 0.4]))
        shifted.head.r2scan.metal_element_shift.fill_(0.1)
    base_dir, distilled, teacher = _structure_first(tmp_path, base)
    level = _with_filled_static(shifted, distilled, teacher)
    overlay_dir = save_overlay(tmp_path / "r2scan", level, "r2scan", base_bundle=base_dir)
    return base, load_model_bundle(overlay_dir, backend="torch")[0], overlay_dir, distilled, teacher


ADDED_TERMS = "--add-terms metal_offset,anharmonic_scale,teacher_composition,teacher_scale,spectral_local"


def _stacked_args(adapter: Path, options: str = f"{ADDED_TERMS} --drop-terms static_offset,electronic"):
    """The options of an adapter fit on the r2scan level."""

    return fit_args(f"--init-adapter {adapter} --stack-level r2scan --element-references "
                    f"--spectral-inputs composition {options}")


def _assert_starts_at_the_level(model: ThermoModel, level: ThermoModel) -> None:
    """The experimental mode equals the level's quantum-physical one."""

    _assert_same(_evaluate(model, QUERY_MODE_EXPERIMENTAL, numbers=METALS),
                 _evaluate(level, QUERY_MODE_QUANTUM_PHYSICAL, "r2scan", numbers=METALS))


def test_experimental_adapter_on_the_r2scan_level(tmp_path: Path) -> None:
    """The adapter starts at the level's quantum-physical mode, takes the level's spectrum as context, leaves the levels
    below unchanged and saves and loads as a stack."""

    base, _ = _pressure_models()
    model = _shifted_level()
    stacked = _with(model, experimental_static_offset=True, experimental_pressure_shift=True)
    for value, expected in zip(_evaluate(stacked, QUERY_MODE_EXPERIMENTAL), _evaluate(model, 3, "r2scan"), strict=True):
        torch.testing.assert_close(value, expected, rtol=2e-6, atol=1e-8)
    _randomize(stacked)
    for mode in QUERY_MODES:
        _assert_same(_evaluate(stacked, mode, "pbe"), _evaluate(base, mode))
        _assert_same(_evaluate(stacked, mode, "r2scan"), _evaluate(model, mode, "r2scan"))
    coefficients = _encode(stacked)
    theta, _ = spectral_parameters(_coefficients(stacked).zero_pressure[:, :8],
                                   einstein_temperature_min=stacked.config.einstein_temperature_min)
    torch.testing.assert_close(stacked.head.experimental_context(coefficients)[:, :3],
                               torch.log(theta * (stacked.config.temperature_scale_K / 300.0)))
    with pytest.raises(ValueError, match="r2scan overlay outputs"):
        stacked.head.experimental_terms(coefficients._replace(r2scan=None))
    _assert_shares_add_up(stacked, coefficients, QUERY_MODE_EXPERIMENTAL)
    base_dir = save_model_bundle(tmp_path / "base", base)
    overlay_dir = save_overlay(tmp_path / "r2scan", model, "r2scan", base_bundle=base_dir)
    adapter_dir = save_experimental_adapter(tmp_path / "adapter", stacked, base_bundle=overlay_dir)
    loaded, metadata = load_model_bundle(adapter_dir, backend="torch")
    assert loaded.config.levels == ("pbe", "r2scan", "experimental") and bundle_root(adapter_dir, metadata) == base_dir
    for mode in (0, 3, QUERY_MODE_EXPERIMENTAL):
        _assert_same(_evaluate(loaded, mode, "r2scan"), _evaluate(stacked, mode, "r2scan"))


def test_stacked_adapter_fit_starts_at_the_r2scan_level(tmp_path: Path) -> None:
    """--stack-level r2scan: the start takes out of the distilled adapter what the level holds (structure and
    Sommerfeld terms, +U, pressure shift), its class factors scale the level's teacher composition, and training moves
    the experimental mode only."""

    _, level, _, distilled, teacher_dir = _level(tmp_path)
    args = _stacked_args(distilled)
    args.teacher_composition = str(teacher_dir)
    model = experimental_model(level, args).eval()
    adapter = model.head.experimental
    assert not model.config.experimental_static_offset and model.config.experimental_static_features == "head"
    assert model.config.experimental_teacher_scope == "not_all_metal"
    assert not adapter.hubbard_offset_eV.any() and not adapter.teacher_scale.any()
    layer, rows = adapter.output_layer("pressure_shift")
    assert not layer.weight[rows].any() and not layer.bias[rows].any()
    held = level.head.r2scan.static.networks["teacher_composition"].state_dict()
    assert all(torch.equal(value, held[name]) for name,
               value in adapter.networks["teacher_composition"].state_dict().items())
    _assert_starts_at_the_level(model, level)
    start = _evaluate(model, QUERY_MODE_EXPERIMENTAL, numbers=METALS)
    with torch.no_grad():
        adapter.teacher_scale.normal_()
        adapter.metal_offset_eV.normal_(0.0, 0.1)
        adapter.anharmonic_scale_log.normal_(0.0, 0.3)
        layer.weight[rows] = 0.3 * torch.randn_like(layer.weight[rows])
        adapter.networks["spectral_local"][-1].weight.normal_(0.0, 0.3)
        teacher = model.head.experimental_energies(_encode(model, METALS))["teacher_composition"]
    moved = _evaluate(model, QUERY_MODE_EXPERIMENTAL, numbers=METALS)
    assert not torch.allclose(moved.gibbs_residual_eV_per_atom, start.gibbs_residual_eV_per_atom)
    for mode in (0, QUERY_MODE_QUANTUM_PHYSICAL):
        for name in ("pbe", "r2scan"):
            _assert_same(_evaluate(model, mode, name, numbers=METALS), _evaluate(level, mode, name, numbers=METALS))
    metal = _graph_inputs()[4] == 1
    assert not teacher[metal].any() and bool((teacher[~metal] != 0.0).all())
    _assert_shares_add_up(model, _encode(model, METALS), QUERY_MODE_EXPERIMENTAL)
    with pytest.raises(ValueError, match="holds the structure term"):
        experimental_model(level, _stacked_args(distilled, f"{ADDED_TERMS} --drop-terms electronic"))


def _set_pressure(model: ThermoModel, bias: float) -> None:
    layer, columns = model.head.experimental.output_layer("pressure_shift")
    with torch.no_grad():
        layer.weight[columns] = 0.0
        layer.bias[columns] = bias


@pytest.mark.parametrize(("push", "adapter_push"), [(-200.0, -200.0), (200.0, 200.0), (-200.0, 200.0), (0.0, -200.0)])
def test_stacked_pressure_shift_is_saturated_with_the_levels(push: float, adapter_push: float) -> None:
    """The level's and the adapter's pressure shifts together stay above -min(B0 / B') / 2, half way to the end of the
    softest atom's Murnaghan isotherm, and below 25 GPa; values and gradients stay finite."""

    level = _shifted_level()
    _push(level, push)
    stacked = _with(level, experimental_static_offset=True, experimental_pressure_shift=True)
    _set_pressure(stacked, adapter_push)
    terms = stacked.head.experimental_terms(_encode(stacked))
    coefficients = _coefficients(stacked)
    lower, _ = pressure_bounds(stacked, coefficients)
    total = terms.level_pressure_GPa + terms.pressure_GPa
    assert bool((total >= lower * (1.0 + 1.0e-5)).all()) and bool((total <= EXPERIMENTAL_PRESSURE_BOUND_GPA
                                                                   * 1.0001).all())
    _randomize(stacked, scale=0.05)
    _set_pressure(stacked, adapter_push)
    t, p, graphs = QUERIES
    out = stacked.evaluate(_encode(stacked), t, p, graphs, torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL))
    assert all(bool(torch.isfinite(value).all()) for value in out)
    sum(value.sum() for value in out).backward()
    gradients = [q.grad for q in stacked.head.experimental.parameters() if q.grad is not None]
    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)


def test_frozen_inputs_of_an_overlay_bundle(tmp_path: Path) -> None:
    """FrozenInputs keeps the base's head inputs and coefficients and adds the overlay's raw outputs; on a zero overlay
    an adapter predicts what it predicts on the base."""

    cpu = torch.device("cpu")
    base, level, _, distilled, _ = _level(tmp_path)
    embeddings, _, edges, vectors, _ = _graph_inputs()
    features = {
        "polymorph_id": ["a", "b"], "embeddings": embeddings, "atomic_numbers": METALS, "edge_index": edges,
        "edge_vectors_A": vectors, "node_ptr": torch.tensor([0, 4, 7]), "edge_ptr": torch.tensor([0, 6, 10]),
        "static_energy_eV": torch.tensor([-4.0, -3.0], dtype=torch.float64), "reference_volume_A3": REFERENCE_VOLUMES,
    }
    plain, stacked = (FrozenInputs(model, features, cpu) for model in (base, level))
    for name in ("scalar", "zero", "eos", "logit"):
        assert torch.equal(getattr(stacked, name), getattr(plain, name)), name
    raw = _encode(level, METALS).r2scan
    assert plain.r2scan is None and torch.equal(stacked.r2scan, raw)
    _, coefficients, _ = stacked.subset(["b", "a"])
    assert torch.equal(coefficients.r2scan, torch.cat((raw[4:], raw[:4])))
    _, zero = _pressure_models()
    adapted = experimental_model(base, fit_args(f"--init-adapter {distilled}")).eval()
    state = {k: v for k, v in adapted.state_dict().items() if k.startswith("head.experimental.")}
    on_zero = attach_experimental_adapter(zero, state, overlay_fields(adapted.config, "experimental")).eval()
    q = pd.DataFrame({"polymorph_id": ["a", "b", "a", "b"], "T": [5.0, 300.0, 900.0, 1500.0],
                      "P": [0.0, 0.0, 5.0, 20.0]})
    expected, actual = (evaluate_queries(model, FrozenInputs(below, features, cpu, model.config), q)
                        for model, below in ((adapted, base), (on_zero, zero)))
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


# ------------------------------------------------------------------------------------------------ API
def _overlaid_members(count: int = 2, adapter: bool = False) -> list[ThermoModel]:
    """Toy members with a randomized r2SCAN overlay (and an experimental adapter)."""

    models = []
    for seed, model in enumerate(toy_members(count)):
        extra = {"experimental_static_offset": True, "experimental_pressure_shift": True} if adapter else {}
        overlaid = _with(model, **OVERLAY, **extra)
        torch.manual_seed(100 + seed)
        _shift(overlaid, scale=0.05, bias=1.5)  # stiffer
        if adapter:
            _randomize(overlaid)
        models.append(overlaid)
    return models


def test_predict_selects_statistics_and_level() -> None:
    structures = crystals()
    base = ThermoPredictor(toy_members(1)[0], FakeUMA(), device="cpu", metadata={})
    model = _overlaid_members(1)[0]
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={})
    grid = {"temperature_K": [300.0, 1500.0], "pressure_GPa": [0.0, 10.0], "properties": "all"}
    for statistics in ("quantum_harmonic", "classical_harmonic", "classical", "quantum"):
        pbe = predictor.predict(structures, statistics=statistics, **grid)
        assert pbe.level == "pbe" and pbe.statistics == statistics
        np.testing.assert_array_equal(
            pbe.gibbs_free_energy_eV_per_atom,
            base.predict(structures, statistics=statistics, **grid).gibbs_free_energy_eV_per_atom,
        )
        r2scan = predictor.predict(structures, statistics=statistics, level="r2scan", **grid)
        assert r2scan.level == "r2scan" and r2scan.statistics == statistics
        assert np.all(r2scan.entropy_J_per_mol_K < pbe.entropy_J_per_mol_K)  # the overlay stiffens
    with pytest.raises(ValueError, match="no 'r2scan' level"):
        base.predict(structures, temperature_K=300.0, level="r2scan")


def test_the_experimental_level_has_quantum_statistics_only() -> None:
    structures = crystals()[:2]
    predictor = ThermoPredictor(_overlaid_members(1, adapter=True)[0], FakeUMA(), device="cpu", metadata={})
    grid = {"temperature_K": [300.0, 1500.0], "pressure_GPa": [0.0, 5.0], "properties": "all"}
    experimental = predictor.predict(structures, level="experimental", **grid)
    assert (experimental.statistics, experimental.level) == ("quantum", "experimental")
    with pytest.raises(ValueError, match="statistics 'quantum' only"):
        predictor.predict(structures, statistics="quantum_harmonic", level="experimental", **grid)
    r2scan = predictor.predict(structures, statistics="quantum", level="r2scan", **grid)
    assert not np.allclose(experimental.gibbs_free_energy_eV_per_atom, r2scan.gibbs_free_energy_eV_per_atom)


def _static_level_members(tmp_path: Path, count: int = 2) -> tuple[list[ThermoModel], list[ThermoModel]]:
    """Toy members with a pressure-shift r2SCAN overlay, without and with a distilled static component."""

    plain, static = [], []
    for index, member in enumerate(toy_members(count)):
        overlaid = _with(member, **PRESSURE)
        torch.manual_seed(20 + index)
        _shift(overlaid, scale=0.05, bias=1.0)
        _push(overlaid, 1.0, scale=0.3)
        _, distilled, _ = _structure_first(tmp_path / f"member{index}", member)
        plain.append(overlaid)
        static.append(attach_static_component(overlaid, distilled, ELEMENTS).eval())
    return plain, static


def test_level_static_energy_is_reported_apart_on_request(tmp_path: Path) -> None:
    """predict(level_static=True): level_static_energy_eV_per_atom is the atom mean of the overlay's static component,
    and the residual leaves it out; G and the other fields stay."""

    plain, static = _static_level_members(tmp_path)
    structures = crystals()
    grid = {"temperature_K": [0.0, 300.0, 1500.0], "pressure_GPa": [0.0, 10.0], "properties": "all"}
    predictor = ThermoPredictor(static[0], FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    default = predictor.predict(structures, level="r2scan", atomwise=True, **grid)
    split = predictor.predict(structures, level="r2scan", atomwise=True, level_static=True, **grid)
    assert default.level_static_energy_eV_per_atom is None
    features = predictor.features(structures)
    with torch.no_grad():
        coefficients = api._encode(static[0], features, predictor.max_trunk_edges)
        per_atom = static[0].head.level_static_energy(coefficients, "r2scan").double().numpy()
    counts = features.atom_counts.numpy()
    expected = np.add.reduceat(per_atom, np.concatenate(([0], np.cumsum(counts)[:-1]))) / counts
    level_static = split.level_static_energy_eV_per_atom
    np.testing.assert_array_equal(level_static, expected)
    assert np.all(np.abs(level_static) > 1e-3)
    np.testing.assert_array_equal(split.gibbs_free_energy_eV_per_atom, default.gibbs_free_energy_eV_per_atom)
    np.testing.assert_array_equal(split.gibbs_residual_eV_per_atom,
                                  default.gibbs_residual_eV_per_atom - level_static[:, None, None])
    total = split.electronic_energy_eV_per_atom[:, None, None] + level_static[:, None,
                                                                              None] + split.gibbs_residual_eV_per_atom
    np.testing.assert_allclose(total, split.gibbs_free_energy_eV_per_atom, rtol=0.0, atol=1e-12)
    for name in ("volume_A3_per_atom", "entropy_J_per_mol_K", "heat_capacity_cp_J_per_mol_K", "bulk_modulus_GPa",
                 "thermal_expansion_1_per_K", "electronic_energy_eV_per_atom"):
        np.testing.assert_array_equal(getattr(split, name), getattr(default, name))
    for name in ("compliance_nonnegative", "no_minimum", "low_dimensional"):
        np.testing.assert_array_equal(getattr(split.validity, name), getattr(default.validity, name))
    without = ThermoPredictor(plain[0], FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    thermal = without.predict(structures, level="r2scan", **grid).gibbs_residual_eV_per_atom
    np.testing.assert_allclose(split.gibbs_residual_eV_per_atom, thermal, rtol=0.0, atol=2e-6)
    for index in range(len(structures)):
        local = split.atomwise.of_structure(index)
        np.testing.assert_allclose(local.gibbs_residual_eV.mean(axis=0), split.gibbs_residual_eV_per_atom[index],
                                   rtol=1e-6, atol=1e-6)  # a float32 decomposition
    pbe = predictor.predict(structures, level="pbe", level_static=True, **grid)
    np.testing.assert_array_equal(pbe.level_static_energy_eV_per_atom, np.zeros(len(structures)))
    np.testing.assert_array_equal(pbe.gibbs_residual_eV_per_atom,
                                  predictor.predict(structures, **grid).gibbs_residual_eV_per_atom)
    # The ensemble has no interval for the residual without the static energy.
    raw = _fit_calibrators(["qha_G", "qha_S", "qha_Cp"])
    calibrators = {f"r2scan_{q}": IntervalCalibrator.from_json(raw[f"qha_{q}"]) for q in ("G", "S", "Cp")}
    ensemble = EnsemblePredictor(static, FakeUMA(), device="cpu", feature_spec=TOY_SPEC, calibrators=calibrators)
    both = ensemble.predict(structures, level="r2scan", level_static=True, **grid)
    reference = ensemble.predict(structures, level="r2scan", **grid)
    assert both.members["level_static_energy_eV_per_atom"].shape == (2, len(structures))
    np.testing.assert_array_equal(both.level_static_energy_eV_per_atom,
                                  both.members["level_static_energy_eV_per_atom"].mean(axis=0))
    np.testing.assert_array_equal(both.gibbs_free_energy_eV_per_atom, reference.gibbs_free_energy_eV_per_atom)
    assert "gibbs_residual_eV_per_atom" in reference.intervals and "gibbs_residual_eV_per_atom" not in both.intervals
    np.testing.assert_array_equal(both.intervals["gibbs_free_energy_eV_per_atom"]["hi95"],
                                  reference.intervals["gibbs_free_energy_eV_per_atom"]["hi95"])


def test_ensemble_intervals_are_keyed_by_statistics_and_level() -> None:
    names = ["qha_G", "qha_V", "qha_S", "qha_Cp", "md_G_P0", "md_G_P", "r2scan_G", "r2scan_S", "r2scan_Cp"]
    raw = _fit_calibrators(["qha_G", "qha_V", "qha_S", "qha_Cp", "md_G_P0", "md_G_P", "qha_B", "qha_alpha"])
    raw.update({f"r2scan_{q}": raw[f"qha_{q}"] for q in ("G", "S", "Cp")})
    calibrators = {name: IntervalCalibrator.from_json(raw[name]) for name in names}
    predictor = EnsemblePredictor(
        _overlaid_members(2), FakeUMA(), device="cpu", feature_spec=TOY_SPEC, calibrators=calibrators
    )
    structures = crystals()[:2]
    grid = {"temperature_K": [600.0], "pressure_GPa": [0.0], "properties": "all"}
    pbe = predictor.predict(structures, **grid)
    r2scan = predictor.predict(structures, level="r2scan", **grid)
    energy = {"gibbs_residual_eV_per_atom", "gibbs_free_energy_eV_per_atom"}
    assert set(pbe.intervals) == energy | {"volume_A3_per_atom", "entropy_J_per_mol_K", "heat_capacity_cp_J_per_mol_K"}
    assert set(r2scan.intervals) == energy | {"entropy_J_per_mol_K", "heat_capacity_cp_J_per_mol_K"}
    assert predictor.predict(structures, statistics="classical", level="r2scan", **grid).intervals == {}
    spread = r2scan.spread["entropy_J_per_mol_K"]
    half = calibrators["r2scan_S"].half_width(spread, 0.95, pressure=np.zeros_like(spread),
                                              temperature=np.full_like(spread, 600.0))
    np.testing.assert_allclose(r2scan.interval("entropy_J_per_mol_K")[1] - r2scan.entropy_J_per_mol_K, half, rtol=1e-9)


@pytest.fixture
def training_record(tmp_path: Path, monkeypatch) -> str:
    """The best.json that names a base's embedding layers, with a fake UMA for the API."""

    monkeypatch.setattr(api, "FrozenFoundation", lambda **_: FakeUMA())
    (tmp_path / "layers").mkdir()
    (tmp_path / "layers" / "manifest.json").write_text(json.dumps({"blocks": [0, 1, 2]}))
    return json.dumps({"config": {"layers_root": str(tmp_path / "layers")}})


def test_load_pretrained_attaches_the_registered_overlays(tmp_path: Path, monkeypatch, training_record: str) -> None:
    members, overlays = [], []
    for index, model in enumerate(_overlaid_members(2)):
        plain = ThermoModel(toy_config()).eval()
        plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("head.r2scan.")})
        path = save_model_bundle(tmp_path / f"member{index}", plain)
        (path / "best.json").write_text(training_record)
        members.append(path)
        overlays.append(save_overlay(tmp_path / f"r2scan{index}", model, "r2scan", base_bundle=path))
    raw = _fit_calibrators(["qha_G", "qha_S"])
    (tmp_path / "calibrators.json").write_text(json.dumps(raw))
    (tmp_path / "r2scan.json").write_text(json.dumps({"r2scan_S": raw["qha_S"]}))
    entry = PretrainedEnsemble(
        name="toy",
        members=tuple(members),
        feature_spec=TOY_SPEC,
        calibrators=tmp_path / "calibrators.json",
        overlays=tuple(overlays),
        overlay_calibrators=tmp_path / "r2scan.json",
    )
    monkeypatch.setitem(api.PRETRAINED_MODELS, "toy", entry)
    ensemble = load_pretrained("toy", device="cpu", backend="torch")
    assert set(ensemble.calibrators) == {"qha_G", "qha_S", "r2scan_S"}
    assert all(model.config.levels == ("pbe", "r2scan") for model in ensemble.models)
    result = ensemble.predict(crystals()[0], temperature_K=500.0, level="r2scan", properties="entropy")
    assert set(result.intervals) == {"entropy_J_per_mol_K"}
    single = api.load_model(overlays[0], device="cpu", backend="torch")
    assert single.feature_spec == TOY_SPEC and single.model.config.levels == ("pbe", "r2scan")
    # Missing overlays drop the level and its calibrators.
    monkeypatch.setitem(api.PRETRAINED_MODELS, "toy", replace(entry, overlays=(tmp_path / "x", tmp_path / "y")))
    with pytest.warns(UserWarning, match="overlays"):
        plain = load_pretrained("toy", device="cpu", backend="torch")
    assert set(plain.calibrators) == {"qha_G", "qha_S"}
    assert all(model.config.levels == ("pbe",) for model in plain.models)


def test_stacked_bundle_is_pinned_to_the_overlay_it_was_fitted_on(tmp_path: Path, monkeypatch,
                                                                  training_record: str) -> None:
    """An adapter on the r2scan level names its overlay by path and digest: another overlay registered for the member
    leaves its predictions, and an overlay changed in place is refused."""

    member = toy_members(1)[0]
    base_dir = save_model_bundle(tmp_path / "member", member)
    (base_dir / "best.json").write_text(training_record)
    first, second = _overlaid_members(2)
    first_dir = save_overlay(tmp_path / "r2scan-a", first, "r2scan", base_bundle=base_dir)
    second_dir = save_overlay(tmp_path / "r2scan-b", second, "r2scan", base_bundle=base_dir)
    assert overlay_digest(first_dir) != overlay_digest(second_dir) and overlay_digest(base_dir) is None
    stacked = _with(first, experimental_static_offset=True, experimental_pressure_shift=True)
    _randomize(stacked)
    adapter_dir = save_experimental_adapter(tmp_path / "adapter", stacked, base_bundle=first_dir)
    payload = json.loads((adapter_dir / ADAPTER_CONFIG_FILENAME).read_text())
    assert payload["base_bundle"] == str(first_dir) and payload["base_overlay_sha256"] == overlay_digest(first_dir)
    structures = crystals()[:2]
    grid = {"temperature_K": [300.0, 1200.0], "pressure_GPa": [0.0, 5.0], "properties": "all"}
    before = api.load_model(adapter_dir, device="cpu", backend="torch").predict(structures, level="experimental",
                                                                                **grid)
    entry = PretrainedEnsemble(name="toy", members=(base_dir, base_dir), feature_spec=TOY_SPEC, calibrators=None,
                               overlays=(second_dir, second_dir))
    monkeypatch.setitem(api.PRETRAINED_MODELS, "toy", entry)
    registered = load_pretrained("toy", device="cpu", backend="torch")
    reference = api.load_model(second_dir, device="cpu", backend="torch").predict(structures, level="r2scan", **grid)
    np.testing.assert_array_equal(registered.predict(structures, level="r2scan", **grid).gibbs_free_energy_eV_per_atom,
                                  reference.gibbs_free_energy_eV_per_atom)
    after = api.load_model(adapter_dir, device="cpu", backend="torch").predict(structures, level="experimental", **grid)
    for field in ("gibbs_free_energy_eV_per_atom", "entropy_J_per_mol_K", "volume_A3_per_atom"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
    save_overlay(first_dir, second, "r2scan", base_bundle=base_dir)
    with pytest.raises(ValueError, match="has changed since"):
        load_model_bundle(adapter_dir, backend="torch")


def test_stacked_adapter_saves_loads_and_predicts_through_the_api(tmp_path: Path, training_record: str) -> None:
    member = toy_members(1)[0]
    overlaid = _with(member, **PRESSURE, **METAL_RULE)
    _shift(overlaid, scale=0.05, bias=1.0)
    base_dir, distilled, teacher = _structure_first(tmp_path, member)
    (base_dir / "best.json").write_text(training_record)
    overlay_dir = save_overlay(tmp_path / "r2scan", _with_filled_static(overlaid, distilled, teacher), "r2scan",
                               base_bundle=base_dir)
    model = experimental_model(load_model_bundle(overlay_dir, backend="torch")[0], _stacked_args(distilled)).eval()
    adapter = model.head.experimental
    with torch.no_grad():
        adapter.teacher_scale.normal_()
        adapter.metal_offset_eV.normal_(0.0, 0.05)
        adapter.output_layer("pressure_shift")[0].weight.normal_(0.0, 0.1)
    adapter_dir = save_experimental_adapter(tmp_path / "adapter", model, base_bundle=overlay_dir)
    loaded = api.load_model(adapter_dir, device="cpu", backend="torch")
    assert loaded.model.config.levels == ("pbe", "r2scan", "experimental")
    memory = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=loaded.feature_spec)
    overlay = api.load_model(overlay_dir, device="cpu", backend="torch")
    structures = crystals()
    grid = {"temperature_K": [300.0, 1500.0], "pressure_GPa": [0.0, 5.0], "properties": "all"}
    for name in ("experimental", "r2scan", "pbe"):
        new = loaded.predict(structures, level=name, **grid)
        old = memory.predict(structures, level=name, **grid)
        for field in ("gibbs_free_energy_eV_per_atom", "entropy_J_per_mol_K", "heat_capacity_cp_J_per_mol_K",
                      "volume_A3_per_atom"):
            np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
        if name != "experimental":
            np.testing.assert_array_equal(new.gibbs_free_energy_eV_per_atom,
                                          overlay.predict(structures, level=name, **grid).gibbs_free_energy_eV_per_atom)
    experimental = loaded.predict(structures, level="experimental", **grid)
    r2scan = loaded.predict(structures, level="r2scan", **grid)
    assert not np.allclose(experimental.gibbs_free_energy_eV_per_atom, r2scan.gibbs_free_energy_eV_per_atom)
    # As the starting point of another fit it keeps its values.
    again = experimental_model(load_model_bundle(overlay_dir, backend="torch")[0], _stacked_args(adapter_dir, ""))
    for name, value in model.state_dict().items():
        if name.startswith("head.experimental."):
            assert torch.equal(again.state_dict()[name], value), name
