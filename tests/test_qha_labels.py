"""QHA labels: Vinet fits, the central window fits, label quality checks and the classical-harmonic surfaces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cached_data import draw, primitives_of, qha_arrays
from scipy.optimize import minimize_scalar

from tips.data import CACHE_LABEL_FIELDS
from tips.fit.cache.qha_source import (
    EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
    EV_A3_PER_GPA,
    GPA_PER_EV_A3,
    KB_EV_PER_K,
    CachedResponseProvider,
    QHAData,
    ResponseQueries,
    VinetParameters,
    central_branch_nodes,
    central_window,
    derive_response_queries,
    fit_vinet,
    fit_vinet_central_with_diagnostics,
    fixed_target_algorithm_digest,
    ill_posed_fit_reasons,
    label_nodes,
    outside_volume_window,
    vinet_energy,
    zero_point_monotone_nodes,
)

# A wide compression grid: linear strain -0.18 to 0.03, V0 = 10 A^3.
WIDE_STRAIN = np.round(np.arange(-0.18, 0.0301, 0.01), 2)
WIDE_VOLUME = 10.0 * (1.0 + WIDE_STRAIN) ** 3
BASE_EOS = VinetParameters(-3.0, 10.0, 0.6, 4.5)


def mixed_energy(volume: np.ndarray) -> np.ndarray:
    """A smooth curve whose B' drifts with compression, so that no single Vinet curve fits the wide grid."""

    return 0.5 * vinet_energy(volume, VinetParameters(-3.0, 10.0, 0.6, 2.5)) + 0.5 * vinet_energy(
        volume, VinetParameters(-3.0, 10.0, 0.6, 8.0)
    )


def wide_arrays(energy: np.ndarray) -> dict[str, np.ndarray]:
    return qha_arrays(WIDE_VOLUME, energy, WIDE_STRAIN)


def with_falling_zero_point(arrays: dict[str, np.ndarray], extra: np.ndarray | float = 0.0) -> dict[str, np.ndarray]:
    """``arrays`` with the zero-point energy 0.01 + 0.001 (10 - V) eV/atom plus ``extra``."""

    free_energy = arrays["free_energy_ev_per_atom"]
    zero_point = 0.01 + 0.001 * (10.0 - WIDE_VOLUME) + extra
    return arrays | {"free_energy_ev_per_atom": free_energy - free_energy[0] + zero_point[None, :]}


def label_queries(qha: QHAData, temperatures: list[float], pressures: list[float]) -> ResponseQueries:
    """Labels with the energy of the center node as the reference."""

    reference = float(qha.energy_eV_per_atom[qha.center_index])
    return derive_response_queries(qha, temperatures, pressures, reference_energy_eV_per_atom=reference)


def fixed_grid(kind: str, temperatures: list[float], pressures: list[float]) -> dict:
    spec = {"layout": "fixed_cartesian", "temperature_K": temperatures, "pressure_GPa": pressures}
    return draw(material_id="id-w", query_kind=kind, query_spec=spec)


def test_direct_pressure_fit() -> None:
    qha = QHAData.from_arrays(qha_arrays())
    temperature = 1000.0
    pressure = 20.0
    result = label_queries(qha, [temperature], [pressure])
    assert result.valid.shape == (1, len(CACHE_LABEL_FIELDS))
    assert result.valid.all()

    temperature_index = int(np.searchsorted(qha.temperatures_K, temperature))
    reference_volume = fit_vinet(qha.volume_A3_per_atom, qha.energy_eV_per_atom).volume_A3_per_atom
    pressure_shifted = (
        qha.thermal_helmholtz_eV_per_atom()[temperature_index]
        + pressure * qha.volume_A3_per_atom * EV_A3_PER_GPA
    )
    direct, _ = fit_vinet_central_with_diagnostics(
        qha.volume_A3_per_atom, pressure_shifted, reference_volume_A3_per_atom=reference_volume
    )
    assert direct.valid and direct.parameters is not None
    assert result.gibbs_residual_eV_per_atom[0] == pytest.approx(
        direct.parameters.energy_eV_per_atom - qha.energy_eV_per_atom[qha.center_index]
    )
    assert result.volume_A3_per_atom[0] == pytest.approx(direct.parameters.volume_A3_per_atom)
    assert result.bulk_modulus_GPa[0] == pytest.approx(
        direct.parameters.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3
    )
    assert result.entropy_eV_per_atom_K[0] == pytest.approx(4.0e-5)
    assert result.heat_capacity_cp_eV_per_atom_K[0] == pytest.approx(4.0e-5)
    assert result.thermal_expansion_1_per_K[0] == pytest.approx(0.0, abs=1.0e-9)


def test_derivatives_are_masked_at_the_ends_of_the_temperature_grid() -> None:
    qha = QHAData.from_arrays(qha_arrays())
    endpoints = label_queries(qha, [0.0, 4000.0], [0.0, 0.0])
    assert endpoints.valid[:, [0, 1, 2, 4]].all()
    assert not endpoints.valid[:, [3, 5]].any()


def test_fit_gates() -> None:
    volume = np.linspace(9.0, 11.0, 9)
    low_bulk_energy = vinet_energy(volume, VinetParameters(-1.0, 10.0, 0.01, 4.0))
    low_bulk, _ = fit_vinet_central_with_diagnostics(volume, low_bulk_energy, reference_volume_A3_per_atom=10.0)
    assert not low_bulk.valid
    assert "bulk_modulus" in low_bulk.invalid_reasons

    noisy_energy = vinet_energy(volume, VinetParameters(-1.0, 10.0, 1.0, 4.0))
    noisy_energy = noisy_energy + np.asarray([0.02, -0.02] * 4 + [0.02])
    noisy, _ = fit_vinet_central_with_diagnostics(volume, noisy_energy, reference_volume_A3_per_atom=10.0)
    assert noisy.residual_norm_eV_per_atom > EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM
    assert "residual_norm" in noisy.invalid_reasons


def test_labels_with_a_negative_entropy_stay() -> None:
    arrays = qha_arrays()
    temperatures = arrays["temperatures_K"]
    volume_count = arrays["volume_A3_per_atom"].size
    arrays["entropy_ev_per_atom_K"] = np.broadcast_to(
        -4.0e-8 * temperatures[:, None], (temperatures.size, volume_count)
    ).copy()
    response = label_queries(QHAData.from_arrays(arrays), [1000.0], [0.0])
    assert response.valid.all()
    assert response.entropy_eV_per_atom_K[0] < 0.0
    assert response.heat_capacity_cp_eV_per_atom_K[0] < 0.0


def test_volume_window() -> None:
    temperatures = np.array([0.0, 5.0, 10.0])
    volumes = np.array([9.0, 10.0, 11.0, 12.0])
    surface = np.zeros((3, 4))
    qha = QHAData(
        temperatures_K=temperatures,
        linear_strain=np.array([-1.0, 0.0, 1.0, 2.0]),
        volume_A3_per_atom=volumes,
        energy_eV_per_atom=np.zeros(4),
        free_energy_eV_per_atom=surface,
        entropy_eV_per_atom_K=surface,
        heat_capacity_cv_eV_per_atom_K=surface,
    )
    flags = outside_volume_window(qha, [8.9, 9.0, 10.5, 12.0, 12.1, np.nan])
    assert flags.tolist() == [True, False, False, False, True, True]


def test_classical_harmonic_surfaces_of_an_einstein_solid() -> None:
    k = KB_EV_PER_K
    arrays = qha_arrays()
    theta = 300.0 * (arrays["volume_A3_per_atom"] / 10.0) ** -2.0
    t = np.maximum(arrays["temperatures_K"], 1.0e-9)[:, None]
    x = np.minimum(theta[None, :] / t, 500.0)
    log_term = np.log1p(-np.exp(-x))
    arrays["free_energy_ev_per_atom"] = 3.0 * k * (theta[None, :] / 2.0 + t * log_term)
    entropy = 3.0 * k * (x / np.expm1(x) - log_term)
    arrays["entropy_ev_per_atom_K"] = np.where(arrays["temperatures_K"][:, None] > 0.0, entropy, 0.0)
    classical = QHAData.from_arrays(arrays).classical_harmonic()
    row = int(np.flatnonzero(classical.temperatures_K == 2000.0)[0])
    np.testing.assert_allclose(
        classical.free_energy_eV_per_atom[row], 3.0 * k * 2000.0 * np.log(theta / 2000.0), atol=1e-6
    )
    np.testing.assert_allclose(
        classical.entropy_eV_per_atom_K[row], 3.0 * k * (1.0 + np.log(2000.0 / theta)), atol=1e-9
    )
    assert not classical.free_energy_eV_per_atom[0].any()
    assert not classical.entropy_eV_per_atom_K[0].any()
    np.testing.assert_array_equal(classical.energy_eV_per_atom, arrays["energy_ev_per_atom"])


def test_digest_of_the_released_fixed_targets() -> None:
    assert fixed_target_algorithm_digest() == "d48610c14953faae21c54b666a4c253a96eda7cb6afec390b15c2c584946773d"


def test_central_fit_labels_a_wide_compression_grid(tmp_path: Path) -> None:
    arrays = wide_arrays(mixed_energy(WIDE_VOLUME))
    qha = label_nodes(QHAData.from_arrays(arrays))
    np.testing.assert_array_equal(qha.volume_A3_per_atom, WIDE_VOLUME)
    temperatures = [300.0, 300.0, 300.0, 300.0, 1500.0, 1500.0]
    pressures = [0.0, 10.0, 25.0, 40.0, 5.0, 30.0]
    central = label_queries(qha, temperatures, pressures)
    assert central.valid.all()
    reference = float(qha.energy_eV_per_atom[qha.center_index])
    for index, (temperature, pressure) in enumerate(zip(temperatures, pressures, strict=True)):
        # Only the zero-point energy depends on volume, so the state is the minimum of E(V) + E_zp(V) + PV.
        def enthalpy(volume: float, pressure: float = pressure) -> float:
            zero_point = 0.01 + 0.001 * (volume - 10.0)
            return float(mixed_energy(np.asarray([volume]))[0]) + zero_point + pressure * volume * EV_A3_PER_GPA

        best = minimize_scalar(
            enthalpy, bounds=(5.0, 11.5), method="bounded", options={"xatol": 1.0e-10}
        )
        step = 1.0e-3
        curvature = (enthalpy(best.x + step) - 2.0 * best.fun + enthalpy(best.x - step)) / step**2
        thermal = -2.0e-8 * temperature**2
        assert central.gibbs_residual_eV_per_atom[index] == pytest.approx(
            best.fun + thermal - reference, abs=2.0e-4
        )
        assert central.volume_A3_per_atom[index] == pytest.approx(best.x, rel=5.0e-4)
        assert central.bulk_modulus_GPa[index] == pytest.approx(
            best.x * curvature * GPA_PER_EV_A3, rel=0.02
        )
        assert central.entropy_eV_per_atom_K[index] == pytest.approx(4.0e-8 * temperature)
        assert central.heat_capacity_cp_eV_per_atom_K[index] == pytest.approx(4.0e-8 * temperature)
        assert central.thermal_expansion_1_per_K[index] == pytest.approx(0.0, abs=1.0e-9)

    provider = CachedResponseProvider(
        train_queries_per_material=8,
        fixed_cache_root=tmp_path / "fixed-targets",
        lazy_fixed_splits=("test",),
    )
    assert provider(primitives_of(arrays), **draw())["target_valid"][:, 0].all()
    test = provider(primitives_of(arrays), **fixed_grid("test", [300.0, 1000.0], [0.0, 20.0, 40.0]))
    assert test["target_valid"][:, [0, 1, 2, 4]].all()


def test_central_window_fits_far_from_the_minimum() -> None:
    # A start with V0 at the smallest volume could end at a negative B0 here.
    energy = vinet_energy(WIDE_VOLUME, BASE_EOS)
    for start in (0, 5, 13):
        window = slice(start, start + 9)
        result, used = fit_vinet_central_with_diagnostics(
            WIDE_VOLUME, energy, reference_volume_A3_per_atom=10.0, window=window
        )
        assert used == window and result.valid and result.parameters is not None
        assert result.parameters.volume_A3_per_atom == pytest.approx(10.0, rel=1.0e-6)
        assert result.parameters.bulk_modulus_eV_per_A3 == pytest.approx(0.6, rel=1.0e-5)
        assert result.parameters.bulk_derivative == pytest.approx(4.5, rel=1.0e-5)
    assert central_window(22, 18) == slice(13, 22)
    assert central_window(22, 1) == slice(0, 9)
    assert central_window(7, 3) == slice(0, 7)
    # The gate is a residual norm of 5 meV over the 9 nodes.
    noise = np.asarray([1.0, -1.0] * 4 + [1.0]) * 1.0e-3
    window = slice(13, 22)
    quiet, _ = fit_vinet_central_with_diagnostics(
        WIDE_VOLUME,
        energy + np.pad(noise, (13, 0)),
        reference_volume_A3_per_atom=10.0,
        window=window,
    )
    loud, _ = fit_vinet_central_with_diagnostics(
        WIDE_VOLUME,
        energy + 3.0 * np.pad(noise, (13, 0)),
        reference_volume_A3_per_atom=10.0,
        window=window,
    )
    assert quiet.valid
    assert loud.invalid_reasons == ("residual_norm",)


def test_central_branch_drops_nodes_past_a_kink(tmp_path: Path) -> None:
    kink = 13  # strain -0.05, about 19 GPa on the base curve
    below = WIDE_VOLUME < WIDE_VOLUME[kink]
    base = vinet_energy(WIDE_VOLUME, BASE_EOS)
    # A denser phase below the kink volume lowers the pressure there, so the branch ends at the kink.
    dense = VinetParameters(-3.0, 9.0, 0.6, 4.5)
    joined = (
        vinet_energy(WIDE_VOLUME[kink : kink + 1], BASE_EOS)[0]
        - vinet_energy(WIDE_VOLUME[kink : kink + 1], dense)[0]
    )
    transformed = base.copy()
    transformed[below] = vinet_energy(WIDE_VOLUME[below], dense) + joined
    arrays = wide_arrays(transformed)
    qha = QHAData.from_arrays(arrays)
    branch = qha.nodes(central_branch_nodes(qha))
    assert branch.volume_A3_per_atom[0] == WIDE_VOLUME[kink]
    assert branch.volume_A3_per_atom[-1] == WIDE_VOLUME[-1]
    # Without the branch, the denser phase would give the labels at 40 GPa.
    unguarded = label_queries(qha, [300.0], [40.0])
    assert unguarded.valid[0, 1] and unguarded.volume_A3_per_atom[0] < WIDE_VOLUME[kink]
    provider = CachedResponseProvider(
        train_queries_per_material=64,
        mask_fixed_targets=True,
        fixed_cache_root=tmp_path / "fixed-targets",
        lazy_fixed_splits=("validation",),
    )
    primitives = primitives_of(arrays)
    validation = provider(
        primitives, **fixed_grid("validation", [300.0], [0.0, 5.0, 10.0, 30.0, 40.0])
    )
    assert validation["target_valid"][:3, 0].all()
    assert not validation["target_valid"][3:].any()
    train = provider(primitives, **draw())
    labeled = train["target_valid"][:, 1]
    assert labeled.any()
    assert np.all(train["targets"][labeled, 1] >= WIDE_VOLUME[kink])

    # A kink that keeps E(V) convex ends the branch within two nodes, because the window fits get worse.
    stiff = base.copy()
    stiff[below] += 0.2 * (WIDE_VOLUME[kink] - WIDE_VOLUME[below]) ** 2
    pressure = -np.diff(stiff) / np.diff(WIDE_VOLUME)
    assert np.all(pressure[:-1] > pressure[1:])
    first = central_branch_nodes(QHAData.from_arrays(wide_arrays(stiff))).start
    assert kink - 2 <= first <= kink

    # A flat E(V) has no stable branch, so there are no labels.
    flat = primitives_of(wide_arrays(np.full(WIDE_VOLUME.size, -3.0)))
    failing = CachedResponseProvider()
    assert not failing(flat, **draw())["target_valid"].any()
    assert failing.diagnostics()["static_reference_failure_count"] == 1


def test_labels_of_ill_posed_fits_are_dropped() -> None:
    volume = WIDE_VOLUME[10:]
    # B' outside (0, 20] fits well, but is not physical.
    for derivative in (25.0, -0.5):
        energy = vinet_energy(volume, VinetParameters(-3.0, 10.0, 0.6, derivative))
        result, _ = fit_vinet_central_with_diagnostics(
            volume, energy, reference_volume_A3_per_atom=10.0
        )
        assert result.valid and result.parameters is not None
        assert result.parameters.bulk_derivative == pytest.approx(derivative, rel=1.0e-4)
        assert ill_posed_fit_reasons(volume, energy, result.parameters) == ("bulk_derivative",)
    # A dip at the node next to V0 passes the residual gate, but halves the curvature of the nodes.
    energy = vinet_energy(volume, VinetParameters(-3.0, 10.0, 0.05, 4.5))
    node = int(np.argmin(np.abs(volume - 10.0)))
    dipped = energy.copy()
    dipped[node] -= 1.0e-3
    result, _ = fit_vinet_central_with_diagnostics(
        volume, dipped, reference_volume_A3_per_atom=10.0
    )
    assert result.valid and result.parameters is not None
    assert ill_posed_fit_reasons(volume, dipped, result.parameters) == ("node_curvature",)
    clean, _ = fit_vinet_central_with_diagnostics(volume, energy, reference_volume_A3_per_atom=10.0)
    assert clean.parameters is not None
    assert ill_posed_fit_reasons(volume, energy, clean.parameters) == ()

    # A bad free energy at one temperature removes that state, and alpha and C_P at the next temperature.
    arrays = qha_arrays()
    temperatures = arrays["temperatures_K"]
    bad = int(np.searchsorted(temperatures, 1005.0))
    grid_volume = arrays["volume_A3_per_atom"]
    nearest = int(np.argmin(np.abs(grid_volume - 10.0)))
    arrays["free_energy_ev_per_atom"] = arrays["free_energy_ev_per_atom"].copy()
    arrays["free_energy_ev_per_atom"][bad, nearest] += 0.004  # within the residual gate
    qha = QHAData.from_arrays(arrays)
    labels = label_queries(qha, [1000.0, 1005.0], [0.0, 0.0])
    assert labels.valid[0].tolist() == [True, True, True, False, True, False]
    assert not labels.valid[1].any()
    stiff = qha_arrays()
    stiff["energy_ev_per_atom"] = vinet_energy(grid_volume, VinetParameters(-3.0, 10.0, 1.0, 25.0))
    assert not label_queries(QHAData.from_arrays(stiff), [300.0], [5.0]).valid.any()


def test_labels_end_where_the_zero_point_energy_rises(tmp_path: Path) -> None:
    kink = 13  # strain -0.05, about 19 GPa
    arrays = wide_arrays(vinet_energy(WIDE_VOLUME, BASE_EOS))
    softening = np.where(np.arange(WIDE_VOLUME.size) < kink, 0.002 * (np.arange(WIDE_VOLUME.size) - kink), 0.0)
    wiggle = np.where(np.arange(WIDE_VOLUME.size) % 2 == 0, 4.0e-4, 0.0)  # within the tolerance of 0.5 meV
    gentle = QHAData.from_arrays(with_falling_zero_point(arrays, wiggle))
    assert zero_point_monotone_nodes(gentle) == slice(0, WIDE_VOLUME.size)
    arrays = with_falling_zero_point(arrays, softening)
    assert zero_point_monotone_nodes(QHAData.from_arrays(arrays)) == slice(kink, WIDE_VOLUME.size)

    provider = CachedResponseProvider(
        train_queries_per_material=32,
        fixed_cache_root=tmp_path / "fixed-targets",
        lazy_fixed_splits=("validation",),
        mask_fixed_targets=True,
    )
    primitives = primitives_of(arrays)
    result = provider(primitives, **fixed_grid("validation", [300.0], [0.0, 10.0, 30.0, 40.0]))
    assert result["target_valid"][:2, 0].all()
    assert not result["target_valid"][2:].any()
    train = provider(primitives, **draw())
    labeled = train["target_valid"][:, 1]
    assert labeled.any()
    assert np.all(train["targets"][labeled, 1] >= WIDE_VOLUME[kink])


def test_an_ill_posed_static_fit_keeps_the_states_with_good_fits() -> None:
    # A bump of 2 meV at the minimum passes the residual gate, but the static fit is ill-posed.
    energy = vinet_energy(WIDE_VOLUME, BASE_EOS)
    center = int(np.flatnonzero(WIDE_STRAIN == 0.0)[0])
    energy[center] += 0.002
    arrays = with_falling_zero_point(wide_arrays(energy))
    qha = label_nodes(QHAData.from_arrays(arrays))
    np.testing.assert_array_equal(qha.volume_A3_per_atom, WIDE_VOLUME)
    assert label_queries(qha, [300.0] * 3, [0.0, 10.0, 30.0]).valid[:, 0].tolist() == [False, True, True]
    provider = CachedResponseProvider(train_queries_per_material=16)
    assert provider(primitives_of(arrays), **draw())["target_valid"][:, 0].any()
    assert provider.diagnostics()["static_reference_failure_count"] == 0
