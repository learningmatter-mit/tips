"""Exact relaxation of a structure in one strain, and the guard options."""

from __future__ import annotations

import math

import pytest
import torch
from thermo_cases import (
    COUPLED,
    EXACT,
    GRUNEISEN,
    GRUNEISEN_FORMS,
    Atoms,
    assert_fields_close,
    close,
    float64,  # noqa: F401
    random_atoms,
)

from tips.thermo import (
    GPA_A3_TO_EV,
    anharmonic_free_energy,
    atomwise_relaxation_root,
    compression_seen,
    gruneisen_vibration,
    gruneisen_volume_exponent,
    spectral_free_energy,
    spectral_thermal_energy,
    spectral_zero_point_energy,
    zero_pressure_width,
)
from tips.thermo.relaxation import gruneisen_relaxation_path

parametrize = pytest.mark.parametrize


# ------------------------------------------------------------------------------------------- the exact minimum


def _scan_minimum(atoms: Atoms) -> torch.Tensor:
    """Gibbs energy per atom of each query from a scan of the strain and a golden-section search."""

    states, options, rows = atoms.rows()
    path = gruneisen_relaxation_path(*states, rows.query_index, **options)

    def energy(x: torch.Tensor) -> torch.Tensor:
        parts = path.energy(x[rows.query_index]) - path.static_work + path.static.static_eV
        return path.group_sum(parts)[:8].nan_to_num(math.inf) / rows.query_counts

    low, high = -0.3, 0.3
    grid = torch.linspace(low, high, 2001)
    with torch.no_grad():
        start = grid[torch.stack([energy(x.expand(8)) for x in grid]).argmin(dim=0)]
        step, ratio = grid[1] - grid[0], (math.sqrt(5.0) - 1.0) / 2.0
        low, high = (start - step).clamp_min(low), (start + step).clamp_max(high)
        for _ in range(60):
            left, right = high - ratio * (high - low), low + ratio * (high - low)
            go_left = energy(left) < energy(right)
            low, high = torch.where(go_left, low, left), torch.where(go_left, right, high)
        return energy(0.5 * (low + high))


def test_exact_relaxation_matches_a_strain_scan() -> None:
    atoms = random_atoms(COUPLED | EXACT, seed=3)
    out, diagnostics = atoms(return_diagnostics=True)
    valid = ~diagnostics.no_minimum
    assert valid.sum() >= 6
    expected = _scan_minimum(atoms)
    close(out.gibbs_residual_eV_per_atom[valid].detach(), expected[valid], rtol=0.0, atol=1e-9)


@parametrize("name", ["exact", "exact-components", "exact-guarded"])
def test_minima_are_mechanically_stable(name: str) -> None:
    atoms = random_atoms(GRUNEISEN_FORMS[name], seed=3)
    out, diagnostics = atoms(return_diagnostics=True)
    keep = ~diagnostics.no_minimum
    assert keep.sum() >= 6 and all(value.isfinite().all() for value in out)
    assert (out.bulk_modulus_GPa[keep] > 0.0).all()
    assert (diagnostics.volume_pressure_derivative_A3_per_GPa[keep] < 0.0).all()
    root = atomwise_relaxation_root(
        atoms.zero, atoms.eos, atoms.atom_to_graph, atoms.t, atoms.p, atoms.graphs, **atoms.options
    )
    assert torch.equal(root.valid, keep) and (root.curvature[keep] > 0.0).all()


def test_missing_minimum_is_flagged_and_finite() -> None:
    # At 3000 K the thermal pressure of these soft atoms (B0 ~ 2 GPa) exceeds what their isotherms hold within the cap.
    atoms = random_atoms(GRUNEISEN | EXACT)
    atoms.eos[:, 3] = 2.0
    atoms.eos[:, 7:] = torch.tensor([3.0, 0.0])
    out, diagnostics = atoms.at([(3000.0, 0.0), (10.0, 0.0)], one_structure=True)(return_diagnostics=True)
    assert diagnostics.no_minimum.tolist() == [True, False]
    assert all(value.isfinite().all() for value in out)


def _relaxation_energy(atoms: Atoms, **changes: object) -> torch.Tensor:
    parts = atoms.contributions(**changes)
    return torch.zeros_like(atoms.t).index_add_(0, parts.query_index, parts.gibbs_parts_eV[:, 2])


def test_one_common_volume_relaxes_less_than_independent_atoms() -> None:
    atoms = random_atoms(GRUNEISEN, seed=3).at([(1500.0, 0.0), (1500.0, 10.0)], one_structure=True)
    exact, independent = _relaxation_energy(atoms, **EXACT), _relaxation_energy(atoms)
    assert (exact > independent).all() and (exact <= 0.0).all()


def test_exact_relaxation_starts_at_second_order_in_the_thermal_pressure() -> None:
    options = GRUNEISEN | {"statistics": "classical"}
    atoms = random_atoms(options, seed=3).at([(100.0, 5.0), (50.0, 5.0)], one_structure=True)
    exact, (terms, query) = _relaxation_energy(atoms, **EXACT), atoms.terms()
    stiffness = torch.zeros(2).index_add_(0, query, terms.volume_A3 * terms.bulk_modulus_GPa) * GPA_A3_TO_EV
    second_order = -torch.zeros(2).index_add_(0, query, terms.gamma_energy_eV).square() / (2.0 * stiffness)
    # The relaxation scales as T^2 and the error as T^3.
    error = (second_order - exact).abs()
    assert error[1] / error[0] < 0.6 * exact[1] / exact[0]


# ---------------------------------------------------------------------------- volume slope and guard options


@parametrize(
    "options",
    [
        {"statistics": "quantum_zp"},
        {"statistics": "quantum"},
        {"statistics": "classical"},
        {"statistics": "quantum_zp", "linear_correction": True},
        {"statistics": "quantum_zp", "anharmonic": True, "anharmonic_offset": True, "anharmonic_volume_coupling": True},
        {
            "statistics": "quantum_zp",
            "anharmonic": True,
            "anharmonic_volume_coupling": True,
            "anharmonic_zero_point": True,
            "compression_cap": 0.4,
        },
        {"statistics": "quantum_zp", "negative_bound": 2.0, "spectral_components": True, "exponent_range": (-1.0, 3.0)},
        {
            "statistics": "quantum_zp",
            "anharmonic": True,
            "classical": torch.arange(64) % 3 == 0,
            "anharmonic_rows": torch.arange(64) % 2 == 0,
        },
    ],
    ids=str,
)
def test_volume_slope_is_the_log_volume_derivative_of_the_free_energy(options: dict) -> None:
    flags = [options.get(name, False) for name in ("anharmonic", "anharmonic_offset", "anharmonic_volume_coupling")]
    generator = torch.Generator().manual_seed(17)
    zero = 0.5 * torch.randn(64, zero_pressure_width("spectral", *flags), generator=generator)
    eos = 0.5 * torch.randn(64, 9, generator=generator)
    t = 10.0 + 3000.0 * torch.rand(64, generator=generator)
    log_ratio = 0.6 * torch.rand(64, generator=generator) - 0.45
    options = {"linear_correction": False, "log_scale_bound": 4.0, "anharmonic_bound_eV": 3.0} | options

    def free_energy(value: torch.Tensor) -> torch.Tensor:
        return gruneisen_vibration(zero, eos, t, value, **options).free_energy_eV

    _, derivative = torch.func.jvp(free_energy, (log_ratio,), (torch.ones(64),))
    exact = gruneisen_vibration(zero, eos, t, log_ratio, volume_slope=True, **options).volume_slope_eV
    close(exact, -derivative, rtol=1e-9, atol=1e-12)


def test_exponent_range_and_compression_cap() -> None:
    raw = torch.linspace(-20.0, 20.0, 401)
    q = gruneisen_volume_exponent(raw, (-1.0, 3.0))
    assert q.min() > -1.0 and q.max() < 3.0 and abs(q[200]) < 1e-15
    close(gruneisen_volume_exponent(raw), 3.0 * torch.tanh(raw / 3.0))
    log_ratio = torch.linspace(-4.0, 1.0, 101, requires_grad=True)
    seen, slope = compression_seen(log_ratio, 1.5)
    assert seen.min() > -1.5
    close(slope, torch.autograd.grad(seen.sum(), log_ratio)[0])


def test_anharmonic_zero_point_subtraction_vanishes_at_zero_temperature() -> None:
    atoms = random_atoms(GRUNEISEN | EXACT | {"anharmonic": True, "anharmonic_bound_eV": 3.0}).at([(1.0e-3, 7.0)])
    zero, t = atoms.zero, atoms.t
    phi_0 = spectral_zero_point_energy(zero)
    close(spectral_thermal_energy(zero, t / 4000.0, statistics="quantum_zp"), phi_0, rtol=1e-12, atol=1e-15)
    assert not anharmonic_free_energy(zero, phi_0, 3.0, phi_0).any()
    options = {"statistics": "quantum_zp", "anharmonic": True, "anharmonic_bound_eV": 3.0}
    harmonic = spectral_free_energy(zero[:, :8], t, statistics="quantum_zp")
    close(spectral_free_energy(zero, t, anharmonic_reference=phi_0, **options), harmonic, rtol=1e-12, atol=1e-12)
    assert (spectral_free_energy(zero, t, **options) - harmonic).abs().max() > 1e-4
    left, right = atoms(zero=zero[:, :8], anharmonic=False), atoms(anharmonic_zero_point=True)
    assert_fields_close(left[:2], right[:2], rtol=1e-10, atol=1e-10)
