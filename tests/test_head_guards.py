"""Penalties on mechanically unstable states and classical C_P, their queries, and respond_with_diagnostics."""

import math

import pytest
import torch

from tips.model import QUERY_MODE_CLASSICAL_PHYSICAL, ModelConfig, ThermodynamicHead
from tips.thermo import BOLTZMANN_EV_PER_K, ResponseDiagnostics, ThermoCoefficients, ThermoOutput
from tips.training import (
    MECHANICAL_PENALTY_PRESSURE_GPa,
    TrainingConfig,
    anharmonic_cubic_ridge,
    classical_cp_penalty,
    mechanical_penalty,
    unlabeled_queries,
)

WEIGHTS = {"volume_A3_per_atom": 0.25, "heat_capacity_cp_eV_per_atom_K": 289.456, "entropy_eV_per_atom_K": 1447.28}


def _output(volume, heat_capacity):
    zeros = torch.zeros_like(volume)
    return ThermoOutput(zeros, volume, zeros, heat_capacity, zeros + 100.0, zeros)


def test_mechanical_penalty_counts_positive_compliance_and_negative_volume() -> None:
    volume = torch.tensor([10.0, -2.0, 12.0, 8.0])
    compliance = torch.tensor([-0.1, -0.1, 0.05, -0.2])
    diagnostics = ResponseDiagnostics(compliance, torch.tensor([False, False, True, False]))
    total, terms = mechanical_penalty(_output(volume, torch.ones(4)), diagnostics, WEIGHTS, 2.0)
    expected_compliance = 0.05 / 4 * MECHANICAL_PENALTY_PRESSURE_GPa
    torch.testing.assert_close(terms["physics_positive_compliance"], torch.tensor(expected_compliance))
    torch.testing.assert_close(terms["physics_negative_volume"], torch.tensor(0.5))
    torch.testing.assert_close(total, torch.tensor(2.0 * 0.25 * (expected_compliance + 0.5)))
    torch.testing.assert_close(terms["physics_unstable_rate"], torch.tensor(0.5))
    torch.testing.assert_close(terms["physics_no_minimum_rate"], torch.tensor(0.25))
    stable = ResponseDiagnostics(-torch.ones(4), None)
    total, terms = mechanical_penalty(_output(torch.full((4,), 9.0), torch.ones(4)), stable, WEIGHTS, 2.0)
    assert float(total) == 0.0 and "physics_no_minimum_rate" not in terms


def test_classical_cp_penalty_has_no_entropy_term() -> None:
    ceiling = 6.0 * BOLTZMANN_EV_PER_K
    heat = torch.tensor([-1e-5, 2e-4, ceiling + 1e-5, 3e-4])
    total, terms = classical_cp_penalty(_output(torch.ones(4), heat), WEIGHTS, 1.0, 6.0)
    torch.testing.assert_close(terms["physics_classical_negative_cp"], torch.tensor(1e-5 / 4))
    torch.testing.assert_close(terms["physics_classical_excess_cp"], torch.tensor(1e-5 / 4), rtol=1e-3, atol=1e-12)
    torch.testing.assert_close(total, torch.tensor(289.456 * 2e-5 / 4), rtol=1e-3, atol=1e-12)
    assert set(terms) == {
        "physics_classical_negative_cp", "physics_classical_excess_cp", "physics_classical_negative_cp_rate"
    }


def test_anharmonic_cubic_ridge_uses_the_bounded_coefficient() -> None:
    raw = torch.tensor([0.0, 1.0, -30.0])
    terms = anharmonic_cubic_ridge(raw, 3.0)
    cubic = 3.0 * torch.tanh(raw / 3.0)
    torch.testing.assert_close(terms["anharmonic_cubic_l2"], cubic.square().mean())
    assert float(terms["anharmonic_cubic_l2"]) < 9.0


def test_unlabeled_queries_cover_the_cold_compressed_and_classical_states() -> None:
    training = TrainingConfig(
        physics_cold_queries_per_structure=3, physics_classical_queries_per_structure=2,
        physics_query_modes=(0, 3), physics_classical_temperature_range_K=(300.0, 4000.0),
    )
    batch = {"node_to_graph": torch.tensor([0, 0, 1, 2, 2])}
    generator = torch.Generator().manual_seed(0)
    parts = unlabeled_queries(training, batch, generator)
    (cold_t, cold_p, cold_g, cold_m, cold_c), (hot_t, hot_p, _, hot_m, hot_c) = parts
    assert cold_t.shape == (9,) and bool((cold_t == 5.0).all()) and not cold_c
    assert bool(((cold_p >= 10.0) & (cold_p <= 40.0)).all())
    assert cold_g.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2] and cold_m.tolist() == [0, 3, 0, 3, 0, 3, 0, 3, 0]
    assert hot_c and bool((hot_m == QUERY_MODE_CLASSICAL_PHYSICAL).all())
    assert bool(((hot_t >= 300.0) & (hot_t <= 4000.0)).all()) and bool(((hot_p >= 0.0) & (hot_p <= 40.0)).all())


def test_classical_query_temperatures_stop_at_a_multiple_of_the_melting_estimate() -> None:
    """Without a melting estimate the temperatures reach the top of the range."""

    batch = {"node_to_graph": torch.tensor([0, 1, 1, 2, 3]),
             "melting_point_K": torch.tensor([600.0, 1500.0, float("nan"), 100.0])}
    base = {"physics_classical_queries_per_structure": 400, "physics_classical_temperature_range_K": (300.0, 4000.0)}
    capped = TrainingConfig(**base, physics_classical_temperature_melting_factor=2.0)
    (temperature, _, graph, _, classical), = unlabeled_queries(capped, batch, torch.Generator().manual_seed(0))
    assert classical
    upper = torch.tensor([1200.0, 3000.0, 4000.0, 300.0])
    for index in range(4):
        rows = temperature[graph == index]
        assert bool((rows >= 300.0).all()) and bool((rows <= upper[index]).all())
        assert float(rows.max()) >= 300.0 + 0.9 * (float(upper[index]) - 300.0)


def _head(**overrides):
    config = ModelConfig(
        thermal_basis="spectral", eos_form="gruneisen", anharmonic=True, anharmonic_offset=True,
        anharmonic_volume_coupling=True, anharmonic_bound_eV=3.0, zero_point="include", fused_query_modes=True,
        response_derivatives="reverse", gruneisen_log_scale_bound=4.0, **overrides,
    )
    return ThermodynamicHead(config)


def _coefficients(width: int, seed: int = 0) -> ThermoCoefficients:
    generator = torch.Generator().manual_seed(seed)
    atoms = 7
    zero = 0.3 * torch.randn(atoms, width, generator=generator, dtype=torch.float32)
    eos = 0.1 * torch.randn(atoms, 9, generator=generator, dtype=torch.float32)
    eos[:, 0] += 2.6
    eos[:, 3] += 60.0 * torch.rand(atoms, generator=generator, dtype=torch.float32)
    eos[:, 6] += 1.0 + torch.rand(atoms, generator=generator, dtype=torch.float32)
    return ThermoCoefficients(zero, eos, torch.tensor([0, 0, 0, 1, 1, 2, 2]))


HEAD_GUARDS = {"pressure_derivative_floor": 2.0, "gruneisen_q_min": -1.0, "gruneisen_q_max": 3.0,
               "gruneisen_compression_cap": 1.0, "anharmonic_zero_point": True}


@pytest.mark.parametrize(
    "relaxation, options",
    [
        ("atom", {}),
        ("exact", {}),
        ("exact", HEAD_GUARDS),
    ],
)
def test_respond_with_diagnostics_matches_forward(relaxation: str, options: dict) -> None:
    """The responses equal those of forward, and dV/dP gives the bulk modulus."""

    head = _head(thermal_relaxation=relaxation, **options)
    coefficients = _coefficients(12)
    t = torch.tensor([50.0, 300.0, 900.0, 1500.0, 2200.0, 700.0])
    p = torch.tensor([0.0, 5.0, 20.0, 40.0, 10.0, 1.0])
    graphs = torch.tensor([0, 1, 2, 0, 1, 2])
    modes = torch.tensor([0, 1, 2, 3, 0, 3])
    output = head(coefficients, t, p, graphs, modes)
    diagnosed, diagnostics = head.respond_with_diagnostics(coefficients, t, p, graphs, modes)
    for left, right in zip(output, diagnosed, strict=True):
        torch.testing.assert_close(right, left, rtol=0.0, atol=0.0)
    compliance = diagnostics.volume_pressure_derivative_A3_per_GPa
    torch.testing.assert_close(-output.volume_A3_per_atom / compliance, output.bulk_modulus_GPa, rtol=1e-5, atol=1e-3)
    assert (diagnostics.no_minimum is None) == (relaxation != "exact")
    assert all(math.isfinite(float(value.sum())) for value in diagnosed)
