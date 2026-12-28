"""Calibration of phase boundaries with known equilibrium points."""

from __future__ import annotations

import numpy as np
import pytest

import tips
from tips import api
from tips.calibration import GPA_PER_MEV_A3, EquilibriumPoint, calibrate_phase_offsets

GPA_A3_PER_EV = 1000.0 * GPA_PER_MEV_A3
J_PER_MOL_PER_EV = 96485.33212331002
PHASES = ("quartz", "coesite", "stishovite")
# Synthetic G_k(T, P) = e + a T + b T^2 + v P + c P^2 + d T P (eV/atom, K, GPa) with quartz -> coesite near 3 GPa and
# coesite -> stishovite near 6-7 GPa.  Columns: e, a, b, v, c, d.
COEFFICIENTS = np.array(
    [
        [0.000, 0.0, 1.0e-9, 0.0, 0.0, 0.0],
        [0.015, 3.0e-6, 1.2e-9, -0.9 / GPA_A3_PER_EV, 2.0e-5, 2.0e-8],
        [0.090, 3.0e-5, 1.5e-9, -3.9 / GPA_A3_PER_EV, 1.0e-4, 6.0e-8],
    ]
)
# Errors of the model: static (eV/atom) and entropy (eV/K per atom).
STATIC_ERROR = np.array([0.0, 0.004, -0.006])
ENTROPY_ERROR = np.array([0.0, 2.0e-6, -3.0e-6])
TEMPERATURES = np.array([300.0, 600.0, 1000.0, 1500.0, 2000.0])


def _terms(temperature, pressure):
    T, P = np.asarray(temperature, dtype=float)[None, :, None], np.asarray(pressure, dtype=float)[None, None, :]
    return (*COEFFICIENTS.T[:, :, None, None], T, P)


def truth(temperature, pressure):
    e, a, b, v, c, d, T, P = _terms(temperature, pressure)
    return e + a * T + b * T**2 + v * P + c * P**2 + d * T * P


def volume(temperature, pressure):
    """dG/dP in A^3/atom."""

    _, _, _, v, c, d, T, P = _terms(temperature, pressure)
    return (v + 2 * c * P + d * T) * GPA_A3_PER_EV


def entropy(temperature, pressure):
    """-dG/dT in J/(mol K) per atom."""

    _, a, b, _, _, d, T, P = _terms(temperature, pressure)
    return -(a + 2 * b * T + d * P) * J_PER_MOL_PER_EV


def known_point(low: int, high: int, temperature: float, **uncertainty) -> EquilibriumPoint:
    """The true equilibrium of two phases at one temperature, by bisection."""

    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        g = truth([temperature], [mid])[:, 0, 0]
        lo, hi = (mid, hi) if g[high] > g[low] else (lo, mid)
    return EquilibriumPoint(PHASES[low], PHASES[high], temperature, 0.5 * (lo + hi), **uncertainty)


def model_grid(points=()):
    """Predicted G on a grid that contains the points, and the grid as keywords."""

    pressures = np.unique(np.concatenate([np.linspace(0.0, 12.0, 25), [point.pressure_GPa for point in points]]))
    gibbs = truth(TEMPERATURES, pressures) + STATIC_ERROR[:, None, None]
    return gibbs, {"temperature_K": TEMPERATURES, "pressure_GPa": pressures}


def weighted_least_squares(design, weights, gap):
    """Offsets from the normal equations in the gauge ``sum(offsets) = 0``, the minimum-norm solution."""

    gauge = np.ones((1, design.shape[1]))
    lhs = np.block([[design.T @ (weights[:, None] * design), gauge.T], [gauge, np.zeros((1, 1))]])
    return np.linalg.solve(lhs, np.append(-(design.T @ (weights * gap)), 0.0))[:-1]


def gap_at(gibbs, grid, point):
    """Calibrated ``G_high - G_low`` at a point on the temperature grid."""

    row = list(TEMPERATURES).index(point.temperature_K)
    low, high = (gibbs[PHASES.index(name), row] for name in (point.low, point.high))
    return np.interp(point.pressure_GPa, grid["pressure_GPa"], high - low)


def test_one_point_per_boundary_recovers_the_whole_diagram() -> None:
    points = [known_point(0, 1, 600.0), known_point(1, 2, 1500.0)]
    gibbs, grid = model_grid(points)
    calibration = calibrate_phase_offsets(gibbs, PHASES, points, **grid)
    assert calibration.rank == 2
    np.testing.assert_allclose(calibration.residuals_eV_per_atom, 0.0, atol=1e-13)
    np.testing.assert_allclose(calibration.gap_eV_per_atom, [0.004, -0.010], atol=1e-12)
    for low, high, expected in ((0, 1, -0.004), (1, 2, 0.010), (0, 2, 0.006)):
        assert calibration.reaction_offset(PHASES[low], PHASES[high]) == pytest.approx(expected, abs=1e-12)
    assert calibration.is_determined("quartz", "stishovite")
    # Calibrated minus true G is one constant for all phases, so every boundary is the true one.
    difference = calibration.apply(gibbs) - truth(*grid.values())
    np.testing.assert_allclose(np.ptp(difference, axis=0), 0.0, atol=1e-13)
    assert calibration.offsets_eV_per_atom.sum() == pytest.approx(0.0, abs=1e-14)


def test_points_between_grid_nodes_interpolate_bilinearly() -> None:
    gibbs, grid = model_grid()
    calibration = calibrate_phase_offsets(gibbs, PHASES, [EquilibriumPoint("quartz", "coesite", 1234.0, 3.21)], **grid)
    rows = [np.interp(3.21, grid["pressure_GPa"], row) for row in gibbs[1] - gibbs[0]]
    expected = np.interp(1234.0, TEMPERATURES, rows)
    assert calibration.gap_eV_per_atom[0] == pytest.approx(expected, abs=1e-15)
    assert calibration.reaction_offset("quartz", "coesite") == pytest.approx(-expected, abs=1e-15)


def test_inconsistent_points_give_the_weighted_least_squares_compromise() -> None:
    gibbs, grid = model_grid()
    gibbs = gibbs + np.random.default_rng(0).normal(0.0, 0.003, size=(3, 1, 1))
    points = [
        EquilibriumPoint("quartz", "coesite", 600.0, 3.0, weight=1.0),
        EquilibriumPoint("coesite", "stishovite", 1500.0, 6.5, weight=2.0),
        EquilibriumPoint("stishovite", "quartz", 1000.0, 5.0, weight=0.5),
        EquilibriumPoint("quartz", "coesite", 1500.0, 3.5, weight=1.5),
    ]
    calibration = calibrate_phase_offsets(gibbs, PHASES, points, **grid)
    design, gap, offsets = calibration.design, calibration.gap_eV_per_atom, calibration.offsets_eV_per_atom
    weights = np.array([point.weight for point in points])
    np.testing.assert_allclose(offsets, weighted_least_squares(design, weights, gap), atol=1e-13)
    np.testing.assert_allclose(calibration.residuals_eV_per_atom, gap + design @ offsets)
    assert calibration.rank == 2 and np.abs(calibration.residuals_eV_per_atom).max() > 1e-4


def test_one_boundary_at_several_temperatures_gives_the_weighted_mean() -> None:
    gibbs, grid = model_grid()
    weights = {300.0: 1.0, 1000.0: 3.0, 2000.0: 2.0}
    points = [EquilibriumPoint("quartz", "coesite", T, 3.0, weight=w) for T, w in weights.items()]
    calibration = calibrate_phase_offsets(gibbs, PHASES, points, **grid)
    expected = -np.average(calibration.gap_eV_per_atom, weights=list(weights.values()))
    assert calibration.reaction_offset("quartz", "coesite") == pytest.approx(expected, abs=1e-14)
    assert not calibration.is_determined("quartz", "stishovite")
    assert calibration.offset("stishovite") == 0.0


def test_assemblages_and_undetermined_directions() -> None:
    temperatures, pressures = np.array([500.0, 1500.0]), np.array([0.0, 10.0, 20.0])
    gibbs = np.zeros((4, 2, 3))
    gibbs[0] = 0.010 - 0.001 * pressures[None, :]
    gibbs[1] = 0.002
    gibbs[2] = -0.004 - 0.0001 * temperatures[:, None]
    mixture = {"B": 0.5, "C": 0.5}
    point = EquilibriumPoint("A", mixture, 1500.0, 10.0)
    grid = {"temperature_K": temperatures, "pressure_GPa": pressures}
    calibration = calibrate_phase_offsets(gibbs, "ABCD", [point], **grid)
    gap = 0.5 * (0.002 - 0.004 - 0.15)
    assert calibration.gap_eV_per_atom[0] == pytest.approx(gap, abs=1e-15)
    assert calibration.reaction_offset("A", mixture) == pytest.approx(-gap)
    assert calibration.is_determined(mixture, "A")
    assert not calibration.is_determined("B", "C") and not calibration.is_determined("A", "D")
    assert calibration.offset("D") == 0.0


def test_uncertainties_in_pressure_and_temperature_units() -> None:
    points = [
        known_point(0, 1, 600.0, pressure_uncertainty_GPa=0.1),
        known_point(1, 2, 1500.0, pressure_uncertainty_GPa=0.5),
        EquilibriumPoint(
            "quartz", "stishovite", 1000.0, 5.0, pressure_uncertainty_GPa=0.2, temperature_uncertainty_K=30.0
        ),
    ]
    gibbs, grid = model_grid(points)
    gibbs[2] += 0.002  # makes the loop inconsistent
    V, S = volume(*grid.values()), entropy(*grid.values())
    calibration = calibrate_phase_offsets(gibbs, PHASES, points, **grid, volume_A3_per_atom=V, entropy_J_per_mol_K=S)
    dV, dS = (np.array([gap_at(values, grid, point) for point in points]) for values in (V, S))
    sigma_P = np.array([point.pressure_uncertainty_GPa for point in points])
    sigma = np.hypot(dV * sigma_P / GPA_A3_PER_EV, dS * np.array([0.0, 0.0, 30.0]) / J_PER_MOL_PER_EV)
    np.testing.assert_allclose(calibration.uncertainty_eV_per_atom, sigma, rtol=1e-12)
    expected = weighted_least_squares(calibration.design, 1.0 / sigma**2, calibration.gap_eV_per_atom)
    np.testing.assert_allclose(calibration.offsets_eV_per_atom, expected, atol=1e-12)
    # The less certain coesite-stishovite point takes more of the inconsistency, in GPa.
    misfit = np.abs(calibration.residuals_eV_per_atom * GPA_A3_PER_EV / dV)
    assert misfit[0] < misfit[1]


@pytest.mark.parametrize(
    ("point", "message"),
    [
        (EquilibriumPoint("quartz", "coesite", 2500.0, 3.0), "outside the prediction grid"),
        (EquilibriumPoint("quartz", {"coesite": 0.9}, 1000.0, 3.0), "sum to 1"),
        (EquilibriumPoint("quartz", "coesite", 1000.0, 3.0, pressure_uncertainty_GPa=0.1), "predicted volumes"),
    ],
)
def test_invalid_points_raise(point: EquilibriumPoint, message: str) -> None:
    gibbs, grid = model_grid()
    with pytest.raises(ValueError, match=message):
        calibrate_phase_offsets(gibbs, PHASES, [point], **grid)


def _prediction(gibbs, grid, members=None):
    fields = {
        **grid,
        "atom_counts": np.array([6, 12, 6]),
        "electronic_energy_eV_per_atom": np.zeros(3),
        "gibbs_residual_eV_per_atom": gibbs,
        "gibbs_free_energy_eV_per_atom": gibbs,
        "volume_A3_per_atom": volume(*grid.values()),
        "entropy_J_per_mol_K": None,
        "heat_capacity_cp_J_per_mol_K": None,
        "bulk_modulus_GPa": None,
        "thermal_expansion_1_per_K": None,
        "statistics": "quantum",
    }
    if members is None:
        return api.ThermoPrediction(**fields)
    spread = {"gibbs_free_energy_eV_per_atom": members.std(axis=0, ddof=1)}
    return api.EnsemblePrediction(
        **fields, members={"gibbs_free_energy_eV_per_atom": members}, spread=spread, intervals={}
    )


def test_offsets_from_a_prediction() -> None:
    gibbs, grid = model_grid()
    points = [
        EquilibriumPoint("quartz", "coesite", 1000.0, 3.0),
        EquilibriumPoint("coesite", "stishovite", 1000.0, 6.0),
    ]
    prediction = _prediction(gibbs, grid)
    calibration = tips.calibrate_phase_offsets(prediction, PHASES, points)
    expected = calibrate_phase_offsets(gibbs, PHASES, points, **grid)
    np.testing.assert_allclose(calibration.offsets_eV_per_atom, expected.offsets_eV_per_atom, atol=1e-15)
    np.testing.assert_allclose(calibration.apply(prediction), expected.apply(gibbs))
    # Pressure uncertainties use the volumes of the prediction.
    point = EquilibriumPoint("quartz", "coesite", 1000.0, 3.0, pressure_uncertainty_GPa=0.2)
    weighted = calibrate_phase_offsets(prediction, PHASES, [point])
    sigma = abs(gap_at(volume(*grid.values()), grid, point)) * 0.2 / GPA_A3_PER_EV
    np.testing.assert_allclose(weighted.uncertainty_eV_per_atom, sigma)


# ------------------------------------------------------------------------------------------- entropy offsets


def entropy_grid():
    points = [known_point(*point) for point in ((0, 1, 600.0), (0, 1, 1500.0), (1, 2, 1000.0), (1, 2, 2000.0))]
    gibbs, grid = model_grid(points)
    return gibbs - TEMPERATURES[None, :, None] * ENTROPY_ERROR[:, None, None], grid, points


def test_two_temperatures_per_boundary_also_recover_entropy_errors() -> None:
    gibbs, grid, points = entropy_grid()
    calibration = calibrate_phase_offsets(gibbs, PHASES, points, entropy=True, **grid)
    assert (calibration.rank, calibration.entropy_rank) == (2, 2)
    np.testing.assert_allclose(calibration.residuals_eV_per_atom, 0.0, atol=1e-13)
    difference = calibration.apply(gibbs, temperature_K=TEMPERATURES) - truth(*grid.values())
    np.testing.assert_allclose(np.ptp(difference, axis=0), 0.0, atol=1e-12)
    dS = calibration.entropy_offsets_J_per_mol_K
    np.testing.assert_allclose(dS[1:] - dS[0], -ENTROPY_ERROR[1:] * J_PER_MOL_PER_EV, rtol=1e-9)
    assert calibration.is_entropy_determined("quartz", "stishovite")
    expected = -(STATIC_ERROR[1] - 1000.0 * ENTROPY_ERROR[1])
    assert calibration.reaction_offset("quartz", "coesite", temperature_K=1000.0) == pytest.approx(expected, abs=1e-12)
    constant = calibrate_phase_offsets(gibbs, PHASES, points, **grid)
    assert np.abs(constant.residuals_eV_per_atom).max() > 1e-4


def test_entropy_offsets_need_points_at_two_temperatures() -> None:
    gibbs, grid, points = entropy_grid()
    one_each = [points[0], points[2]]
    with_entropy = calibrate_phase_offsets(gibbs, PHASES, one_each, entropy=True, **grid)
    without = calibrate_phase_offsets(gibbs, PHASES, one_each, **grid)
    assert with_entropy.entropy_rank == 0 and not with_entropy.entropy_offsets_J_per_mol_K.any()
    np.testing.assert_allclose(with_entropy.apply(gibbs), without.apply(gibbs), atol=1e-15)
    # Quartz-coesite at two temperatures, coesite-stishovite at one.
    mixed = calibrate_phase_offsets(gibbs, PHASES, points[:3], entropy=True, **grid)
    dS = mixed.entropy_offsets_J_per_mol_K
    assert mixed.entropy_rank == 1
    assert mixed.is_entropy_determined("quartz", "coesite")
    assert not mixed.is_entropy_determined("coesite", "stishovite")
    assert dS[1] - dS[0] == pytest.approx(-ENTROPY_ERROR[1] * J_PER_MOL_PER_EV, rel=1e-9)
    assert dS[2] - dS[1] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(mixed.residuals_eV_per_atom, 0.0, atol=1e-13)


@pytest.mark.parametrize("fit_entropy", [False, True])
def test_each_ensemble_member_meets_the_points(fit_entropy: bool) -> None:
    gibbs, grid, points = entropy_grid()
    points = points if fit_entropy else [points[0], points[2]]
    rng = np.random.default_rng(2)
    members = gibbs + rng.normal(0.0, 0.002, size=(4, 3, 1, 1))
    if fit_entropy:
        members += rng.normal(0.0, 1e-6, size=(4, 3, 1, 1)) * TEMPERATURES[:, None]
    else:
        members += rng.normal(0.0, 1e-4, size=members.shape)
    ensemble = _prediction(members.mean(axis=0), grid, members)
    calibration = calibrate_phase_offsets(ensemble, PHASES, points, entropy=fit_entropy)
    np.testing.assert_allclose(
        calibration.member_offsets_eV_per_atom.mean(axis=0), calibration.offsets_eV_per_atom, atol=1e-14
    )
    calibrated = calibration.apply(ensemble, members=True)
    np.testing.assert_allclose(calibrated.mean(axis=0), calibration.apply(ensemble), atol=1e-14)
    gaps = [gap_at(member, grid, point) for member in calibrated for point in points]
    np.testing.assert_allclose(gaps, 0.0, atol=1e-13)
