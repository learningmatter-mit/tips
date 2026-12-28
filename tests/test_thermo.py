"""Thermodynamics of the model: bases, isotherms, the Grueneisen form and the derivatives of its Gibbs energy."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from scipy.integrate import quad
from thermo_cases import (
    ANHARMONIC,
    CASES,
    COUPLED,
    EXACT,
    GRUNEISEN,
    GRUNEISEN_FORMS,
    POLYNOMIAL_FORMS,
    Atoms,
    assert_fields_close,
    check_derivatives,
    check_gradients,
    close,
    float64,  # noqa: F401
    gibbs_from_equations,
    random_atoms,
)

from tips.thermo import (
    ANHARMONIC_BOUND_EV,
    ANHARMONIC_OFFSET_BOUND_EV,
    ANHARMONIC_VOLUME_EXPONENT_BOUND,
    ANHARMONIC_VOLUME_LOG_BOUND,
    BOLTZMANN_EV_PER_K,
    GPA_A3_TO_EV,
    GRUNEISEN_OFFSET,
    GRUNEISEN_Q_BOUND,
    anharmonic_free_energy,
    anharmonic_volume_scale,
    atomwise_cold_equation_of_state,
    atomwise_static_isotherm,
    debye_function_3,
    einstein_reduced_energy,
    gibbs_free_energy,
    murnaghan_volume_and_integral,
    spectral_free_energy,
    spectral_parameters,
    spectral_thermal_energy,
    static_energy,
    zero_pressure_width,
)

parametrize = pytest.mark.parametrize
ANHARMONIC_FLAGS = ("anharmonic", "anharmonic_offset", "anharmonic_volume_coupling")


def cases(*names: str):
    return parametrize("options", [CASES[name] for name in names], ids=names)


# ----------------------------------------------------------------- responses of every form of the Gibbs energy


@cases(*CASES)
def test_responses_are_derivatives_of_the_gibbs_energy(options: dict) -> None:
    check_derivatives(random_atoms(options))


def _gradients(atoms: Atoms, zero, eos, **changes):
    """Responses, and coefficient gradients of a weighted sum of their squares."""

    out = atoms(zero=zero, eos=eos, **changes)
    weights = torch.linspace(0.5, 2.0, len(out))
    return out, torch.autograd.grad(sum(w * v.square().sum() for w, v in zip(weights, out, strict=True)), (zero, eos))


@cases(*CASES)
def test_reverse_and_forward_derivatives_agree(options: dict) -> None:
    atoms = random_atoms(options, seed=7)
    leaves = atoms.zero.clone().requires_grad_(), atoms.eos.clone().requires_grad_()
    forward, forward_gradients = _gradients(atoms, *leaves, derivatives="jvp")
    reverse, reverse_gradients = _gradients(atoms, *leaves)
    assert_fields_close(forward, reverse, rtol=1e-9, atol=1e-13)
    assert_fields_close(forward_gradients, reverse_gradients, rtol=1e-8, atol=1e-12)
    with torch.no_grad():
        for derivatives in ("jvp", "reverse"):
            detached = atoms(derivatives=derivatives)
            assert not any(value.requires_grad for value in detached)
            assert_fields_close(forward, detached, rtol=1e-9, atol=1e-13)


@cases(
    "polynomial",
    "classical",
    "coupled",
    "exact",
    "exact-guarded",
)
def test_coefficient_gradients_match_finite_differences(options: dict) -> None:
    columns = [("zero", 0), ("zero", 4), ("eos", 0), ("eos", 3), ("eos", 6), ("eos", 7), ("eos", 8)]
    columns += [("zero", column) for column in (8, 9, 11) if options.get("anharmonic_volume_coupling")]
    check_gradients(random_atoms(options, seed=8), columns)


@cases(*GRUNEISEN_FORMS)
def test_contributions_average_to_the_responses(options: dict) -> None:
    atoms = random_atoms(options)
    out, parts = atoms(), atoms.contributions()
    assert torch.equal(parts.graph_index, atoms.atom_to_graph[parts.atom_index])
    assert torch.equal(parts.graph_index, atoms.graphs[parts.query_index])
    counts = torch.bincount(parts.query_index)
    assert torch.equal(counts, torch.bincount(atoms.atom_to_graph)[atoms.graphs])
    slack = 1e3 if options.get("thermal_relaxation") == "exact" else 1.0  # the root is solved to a tolerance
    for values, split, field, rtol, atol in (
        (parts.gibbs_residual_eV, parts.gibbs_parts_eV, out.gibbs_residual_eV_per_atom, 1e-11, 1e-13),
        (parts.entropy_eV_per_K, parts.entropy_parts_eV_per_K, out.entropy_eV_per_atom_K, 1e-11 * slack, 1e-13),
        (parts.volume_A3, parts.volume_parts_A3, out.volume_A3_per_atom, 1e-11 * slack, 1e-10),
    ):
        mean = torch.zeros_like(atoms.t).index_add_(0, parts.query_index, values) / counts
        close(mean, field.detach(), rtol=rtol, atol=atol)
        close(split.sum(dim=1), values, rtol=1e-12, atol=1e-14)
    assert not parts.entropy_parts_eV_per_K[:, 0].any()  # static
    terms, _ = atoms.terms()
    close(parts.volume_parts_A3[:, 0], terms.volume_A3, rtol=1e-11, atol=0.0)


@cases("spectral-anharmonic", "anharmonic", "coupled")
def test_mixed_query_modes_match_separate_evaluations(options: dict) -> None:
    atoms = random_atoms(options, seed=3)
    leaves = atoms.zero.clone().requires_grad_(), atoms.eos.clone().requires_grad_()
    mixed, mixed_gradients = _gradients(atoms, *leaves)
    gradients = [torch.zeros_like(leaf) for leaf in leaves]
    for mode in range(4):
        anharmonic, classical = mode >= 2, mode in (1, 2)
        flags = {name: anharmonic for name in ANHARMONIC_FLAGS if options.get(name)}
        rows = torch.arange(mode, 8, 4)
        part = replace(atoms, t=atoms.t[rows], p=atoms.p[rows], graphs=atoms.graphs[rows])
        zero = leaves[0][:, : zero_pressure_width("spectral", *flags.values())]
        statistics = "classical" if classical else "quantum_zp"
        out = part(
            zero=zero, eos=leaves[1], statistics=statistics, classical=None, anharmonic_rows=None, **flags
        )
        assert_fields_close([value[rows] for value in mixed], out, rtol=1e-12, atol=1e-15)
        weights = torch.linspace(0.5, 2.0, len(out))
        loss = sum(w * value.square().sum() for w, value in zip(weights, out, strict=True))
        for total, gradient in zip(gradients, torch.autograd.grad(loss, leaves), strict=True):
            total += gradient
    assert_fields_close(gradients, mixed_gradients, rtol=1e-10, atol=1e-14)


@cases("polynomial", "gruneisen", "exact")
def test_a_structure_of_identical_atoms_responds_like_one_atom(options: dict) -> None:
    atoms = random_atoms(options)
    copies = torch.arange(3).repeat_interleave(3)

    def pick(index, graphs):
        reference = atoms.options["reference_volume_A3"][index]
        return atoms(zero=atoms.zero[index], eos=atoms.eos[index], atom_to_graph=graphs, reference_volume_A3=reference)

    single = pick(torch.arange(3), torch.arange(3))
    assert_fields_close(single, pick(copies, copies), rtol=1e-8, atol=1e-11)


@cases("polynomial", "gruneisen")
def test_a_structure_averages_the_responses_of_its_atoms(options: dict) -> None:
    atoms = random_atoms(options)
    states = [(1100.0, 9.0), (300.0, 20.0)]
    together, separate = atoms.at(states, one_structure=True)(), atoms.at(states)()
    for left, right in zip(together[:4], separate[:4], strict=True):  # G, V, S, C_P
        close(left, right.reshape(9, 2).mean(dim=0))


@parametrize("statistics", ["quantum_zp", "classical"])
@cases("gruneisen", "signed", "components")
def test_gibbs_energy_matches_its_equations(options: dict, statistics: str) -> None:
    harmonic = dict.fromkeys(ANHARMONIC_FLAGS, False)
    changes = {"statistics": statistics, "gruneisen_log_scale_bound": 0.5, "linear_correction": False}
    atoms = random_atoms(options | harmonic | changes, seed=2)
    expected, _ = gibbs_from_equations(atoms)
    close(atoms().gibbs_residual_eV_per_atom, expected, rtol=1e-10, atol=1e-13)


def test_float32_responses_stay_finite_at_extreme_states() -> None:
    # At 5 K theta / T exceeds the Debye cap, where second derivatives of 1 / expm1(t) overflow float32.
    states = [(t, p) for t in (5.0, 20.0, 300.0, 4000.0) for p in (0.0, 40.0)]
    atoms = random_atoms(GRUNEISEN | ANHARMONIC, seed=11).at(states)
    atoms.zero[:, :3] += 3.0
    zero, eos = (value.float().requires_grad_() for value in (atoms.zero, atoms.eos))
    reference = atoms.options["reference_volume_A3"].float()
    out = atoms(zero=zero, eos=eos, t=atoms.t.float(), p=atoms.p.float(), reference_volume_A3=reference)
    fields = torch.stack(tuple(out))
    assert fields.dtype == torch.float32 and fields.isfinite().all()
    assert all(gradient.isfinite().all() for gradient in torch.autograd.grad(fields.abs().sum(), (zero, eos)))


@parametrize(
    ("changes", "message"),
    [
        ({"derivatives": "finite_differences"}, "derivatives"),
        ({"thermal_relaxation": "crystal"}, "thermal_relaxation"),
        ({"eos_form": "polynomial", "thermal_relaxation": "exact"}, "gruneisen"),
        ({"gruneisen_exponent_range": (0.5, 3.0)}, "contain zero"),
    ],
)
def test_invalid_options_raise(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        random_atoms(COUPLED)(**changes)


# ------------------------------------------------------------------------------------------------ thermal bases


@cases("polynomial")
def test_residual_vanishes_at_zero_temperature_and_pressure(options: dict) -> None:
    out = random_atoms(options).at([(0.0, 0.0)])()
    assert not out.gibbs_residual_eV_per_atom.any()
    assert all(value.isfinite().all() for value in out)


@cases("polynomial", "spectral", "gruneisen")
def test_only_the_polynomial_basis_breaks_the_third_law(options: dict) -> None:
    out = random_atoms(options).at([(0.05, 20.0)])()
    values = torch.stack((out.entropy_eV_per_atom_K, out.heat_capacity_cp_eV_per_atom_K, out.thermal_expansion_1_per_K))
    if options["thermal_basis"] == "polynomial":
        assert (values[[0, 2]].abs() > 1e-9).all()
    else:
        assert (values.abs() < 1e-12).all()


def test_einstein_reduced_energy_limits() -> None:
    theta = torch.tensor([0.05])
    # t - theta / 2 + theta^2 / (12 t) + O(theta^4 / t^3)
    expected = 0.9 - theta / 2 + theta**2 / (12 * 0.9)
    close(einstein_reduced_energy(theta, torch.tensor([0.9])), expected, rtol=0, atol=1e-7)
    assert not einstein_reduced_energy(theta, torch.zeros(1)).any()


def test_debye_function_matches_quadrature() -> None:
    xs = [1.0e-4, 0.3, 1.0, 4.0, 15.0, 59.0, 61.0, 400.0]
    expected = [3.0 / x**3 * quad(lambda t: t**3 / math.expm1(t), 0.0, x)[0] for x in xs]
    close(debye_function_3(torch.tensor(xs)), torch.tensor(expected), rtol=1e-10, atol=0.0)


def test_overflow_safe_debye_integrand_keeps_the_value() -> None:
    x = torch.cat((torch.logspace(-4, 3, 400), torch.tensor([60.0, 61.0])))
    close(debye_function_3(x, overflow_safe=True), debye_function_3(x), rtol=1e-13, atol=0.0)
    single = x.float().requires_grad_()
    (first,) = torch.autograd.grad(debye_function_3(single, overflow_safe=True).sum(), single, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), single)
    assert second.isfinite().all()


def _harmonic_atoms(**options: object) -> Atoms:
    """Atoms with a harmonic spectrum and no temperature-dependent isotherm, so that C_P = C_V."""

    atoms = random_atoms(POLYNOMIAL_FORMS["spectral"] | options, seed=3)
    atoms.zero[:, 6:8] = 0.0
    atoms.eos[:, [1, 2, 4, 5, 7, 8]] = 0.0
    return atoms


def test_harmonic_heat_capacity_goes_from_the_debye_to_the_classical_limit() -> None:
    out = _harmonic_atoms().at([(t, 0.0) for t in (1.0, 3.0, 30.0, 300.0, 3000.0)], one_structure=True)()
    cv = out.heat_capacity_cp_eV_per_atom_K.detach() / BOLTZMANN_EV_PER_K
    assert (out.entropy_eV_per_atom_K >= 0).all()
    assert ((cv >= 0) & (cv <= 3.0 + 1e-9)).all()
    assert abs(cv[1] / cv[0] / 27.0 - 1.0) < 1e-3  # T^3
    assert abs(cv[-1] - 3.0) < 0.02


def test_quantum_and_classical_statistics_meet_at_high_temperature() -> None:
    def gibbs(statistics: str, t: float) -> torch.Tensor:
        atoms = _harmonic_atoms(statistics=statistics).at([(t, 0.0), (t, 15.0)], one_structure=True)
        return atoms().gibbs_residual_eV_per_atom

    # The difference decays like theta^2 / T.
    gaps = [(gibbs("quantum_zp", t) - gibbs("classical", t)).abs() for t in (2000.0, 8000.0)]
    ratio = gaps[1] / gaps[0]
    assert ((ratio > 0.2) & (ratio < 0.3)).all()
    theta, weights = spectral_parameters(_harmonic_atoms().zero)
    zero_point = 3.0 * BOLTZMANN_EV_PER_K * 4000.0 * (weights * theta * torch.tensor([0.375, 0.5, 0.5])).sum(dim=1)
    close(gibbs("quantum_zp", 0.0) - gibbs("quantum", 0.0), zero_point.mean().expand(2))


def test_low_temperature_heat_capacity_needs_no_linear_correction() -> None:
    zero = torch.zeros(1, 8)
    zero[0, 3:8] = torch.tensor([-4.0, 4.0, 0.0, 0.2, 0.5])  # mostly one Einstein mode, a large linear correction
    eos = torch.tensor([[2.2, 0.0, 0.0, 4.5, 0.0, 0.0, 1.1, 0.0, 0.0]])
    t = torch.tensor([5.0, 10.0, 20.0, 40.0, 80.0, 150.0])
    single = torch.zeros(1, dtype=torch.long)
    atoms = Atoms(zero, eos, single, t, torch.zeros(6), single.expand(6), {"thermal_basis": "spectral"})
    assert (atoms(linear_correction=True).heat_capacity_cp_eV_per_atom_K < 0.0).any()
    safe = atoms(linear_correction=False)
    assert (safe.heat_capacity_cp_eV_per_atom_K > 0.0).all() and (safe.entropy_eV_per_atom_K > 0.0).all()


@parametrize("bound", [ANHARMONIC_BOUND_EV, 1.0])
def test_anharmonic_terms_are_bounded_and_cubic_in_temperature(bound: float) -> None:
    zero = torch.cat((torch.zeros(2, 8), torch.tensor([[0.02, -0.01], [50.0, 0.0]])), dim=1)
    t = torch.full((2,), 1500.0)
    options = {"statistics": "classical", "anharmonic_bound_eV": bound}
    change = spectral_free_energy(zero, t, anharmonic=True, **options) - spectral_free_energy(zero[:, :8], t, **options)
    phi = 1500.0 / 4000.0
    a2, a3 = (bound * torch.tanh(zero[:, column] / bound) for column in (8, 9))
    close(change, a2 * phi**2 + a3 * phi**3)


def test_anharmonic_offset_shifts_the_gibbs_energy_only() -> None:
    options = GRUNEISEN | {"anharmonic": True, "anharmonic_offset": True, "statistics": "classical"}
    atoms = random_atoms(options, seed=5).at([(10.0, 0.0), (500.0, 5.0), (1500.0, 20.0)])
    atoms.zero[1, 10] = 50.0  # beyond the bound
    plain = atoms.zero.clone()
    plain[:, 10] = 0.0
    base, moved = atoms(zero=plain), atoms()
    offset = ANHARMONIC_OFFSET_BOUND_EV * torch.tanh(atoms.zero[:, 10] / ANHARMONIC_OFFSET_BOUND_EV)
    close(moved.gibbs_residual_eV_per_atom - base.gibbs_residual_eV_per_atom, offset.repeat_interleave(3))
    assert_fields_close(base[1:], moved[1:], rtol=1e-7, atol=1e-7)


# -------------------------------------------------------------------------------------------- static isotherms


def test_reference_volume_anchors_the_static_volume() -> None:
    atoms = random_atoms(POLYNOMIAL_FORMS["polynomial"]).at([(0.0, 0.0)])
    reference = atoms.options["reference_volume_A3"]
    atoms.eos[:, :3] = 0.0
    close(atoms().volume_A3_per_atom, reference)
    atoms.eos[:, 0] = 50.0  # saturates ln(V0 / V_ref) at 0.25
    close(atoms().volume_A3_per_atom, reference * math.exp(0.25) + 1.0e-6, rtol=1e-9, atol=0)


# Typical solids, a soft and a stiff one, B' near its floor and large, and a collapsed atom.
SOLIDS = [
    [13.0, 20.0, 9.0, 30.0, 11.0, 40.0],  # V0, A^3
    [75.0, 20.0, 250.0, 8.0, 120.0, 0.05],  # B0, GPa
    [4.75, 8.0, 3.2, 1.002, 14.0, 1.5],  # B'
]


def test_static_energy_is_the_potential_of_the_isotherm() -> None:
    solid = torch.tensor([[10.0, 20.0, 15.0], [100.0, 30.0, 60.0], [4.5, 1.0000001, 2.0]])
    pressure = torch.tensor([3.0, 0.0, 25.0])
    integral, volume, _ = murnaghan_volume_and_integral(*solid, pressure)
    log_ratio = torch.log(volume / solid[0]).requires_grad_()
    energy = static_energy(*solid, log_ratio)
    (slope,) = torch.autograd.grad(energy.sum(), log_ratio)
    work = pressure * volume * GPA_A3_TO_EV
    close(slope, -work, rtol=1e-8, atol=1e-12)
    close(energy.detach() + work, integral, rtol=1e-9, atol=1e-12)


def test_cold_properties_are_the_zero_temperature_limit() -> None:
    atoms = random_atoms(GRUNEISEN | {"statistics": "quantum"}, seed=5)
    options = {"reference_volume_A3": atoms.options["reference_volume_A3"], "bulk_init_offset_GPa": 100.0}
    pressure = torch.tensor([0.0, 10.0, 30.0, 5.0, 40.0], requires_grad=True)
    nodes = torch.tensor([0, 0, 0, 1, 2])
    static = atomwise_static_isotherm(atoms.eos, atoms.atom_to_graph, pressure, nodes, **options)
    out = atoms(t=torch.zeros(5), p=pressure.detach(), graphs=nodes, bulk_init_offset_GPa=100.0)
    close(static.enthalpy_eV_per_atom, out.gibbs_residual_eV_per_atom)
    close(static.volume_A3_per_atom, out.volume_A3_per_atom)
    (slope,) = torch.autograd.grad(static.enthalpy_eV_per_atom.sum(), pressure)
    close(slope / GPA_A3_TO_EV, static.volume_A3_per_atom.detach())
    assert static.enthalpy_eV_per_atom[0] == 0.0
    empty = atomwise_static_isotherm(atoms.eos, atoms.atom_to_graph, torch.zeros(0), nodes[:0])
    assert empty.enthalpy_eV_per_atom.shape == empty.volume_A3_per_atom.shape == (0,)

    cold = atomwise_cold_equation_of_state(atoms.eos, atoms.atom_to_graph, **options)
    step = 1.0e-3
    states = {"t": torch.zeros(6), "p": torch.tensor([0.0, 2 * step]).repeat(3), "graphs": torch.arange(6) // 2}
    out = atoms(**states, bulk_init_offset_GPa=100.0)
    bulk = out.bulk_modulus_GPa.reshape(3, 2)
    close(cold.volume_A3_per_atom, out.volume_A3_per_atom[::2])
    close(cold.bulk_modulus_GPa, bulk[:, 0])
    close(cold.bulk_derivative, (bulk[:, 1] - bulk[:, 0]) / (2 * step), rtol=1e-3, atol=1e-6)


# ---------------------------------------------------------------------------------------------- Grueneisen form


@parametrize("bound", [None, 0.05])
def test_harmonic_atoms_keep_entropy_and_heat_capacity_positive(bound: float | None) -> None:
    options = GRUNEISEN | {"statistics": "quantum", "gruneisen_log_scale_bound": bound}
    states = [(t, p) for t in (2.0, 10.0, 50.0, 300.0, 1000.0) for p in (0.0, 10.0, 25.0, 40.0)]
    atoms = random_atoms(options).at(states)
    atoms.zero[:, 6:8] = 0.0
    out = atoms()
    assert (out.entropy_eV_per_atom_K >= 0.0).all()
    assert (out.heat_capacity_cp_eV_per_atom_K >= 0.0).all()
    assert (out.bulk_modulus_GPa > 0.0).all()
    unbounded = atoms(gruneisen_log_scale_bound=None)
    cold = atoms.p == 0.0  # no compression
    close(out.gibbs_residual_eV_per_atom[cold], unbounded.gibbs_residual_eV_per_atom[cold])


def test_log_scale_bound_keeps_a_collapsed_atom_finite() -> None:
    # A soft atom of a diverged run (B0 0.025 GPa, B' 1.5, gamma 0.32, q -1.34) compresses to V / V0 ~ 0.006 at 33 GPa,
    # where ln(theta(V) / theta(V0)) ~ 200.
    eos = torch.tensor([[10.0, 0.0, 0.0, -3.72, 0.0, 0.0, -0.433, -2.175, -1.441]], dtype=torch.float32)
    t, p = torch.tensor([[5.0, 81.0, 611.0, 2966.0], [33.0, 33.0, 33.0, 25.0]], dtype=torch.float32)
    single = torch.zeros(1, dtype=torch.long)
    zero = random_atoms(GRUNEISEN, seed=3).zero[:1].float()
    atoms = Atoms(zero, eos.requires_grad_(), single, t, p, single.expand(4), GRUNEISEN)
    assert not torch.stack(tuple(atoms(gruneisen_log_scale_bound=None))).isfinite().all()
    fields = torch.stack(tuple(atoms(gruneisen_log_scale_bound=4.0)))
    assert fields.isfinite().all()
    assert torch.autograd.grad(fields.sum(), eos)[0].isfinite().all()


def test_volume_is_quadratic_in_the_thermal_pressure_ratio() -> None:
    # With classical statistics (E = 3 kT) V = V_M (1 + eps + c eps^2), eps = P_th / B_M, c = q + (B' - 1) / 2.  For
    # c < 0 the volume turns over at eps = 1 / (2 |c|) and the expansion becomes negative.
    options = GRUNEISEN | {"statistics": "classical", "gruneisen_log_scale_bound": None}
    atoms = random_atoms(options, seed=6)
    atoms.zero[:, 6:8] = 0.0
    atoms.eos[:4, 3] = torch.tensor([10.0, 20.0, 40.0, 80.0])
    atoms.eos[:4, 6:9] = torch.tensor([-2.0, 1.5, -6.0])  # B' ~ 1.13, gamma ~ 2.8, q ~ -2.9
    atoms.options["reference_volume_A3"][:4] = 8.0
    atoms = atoms.at([(300.0, 0.0), (1500.0, 5.0), (3000.0, 20.0)])
    out, (terms, _) = atoms(), atoms.terms()
    ratio = terms.gamma_energy_eV / (terms.volume_A3 * GPA_A3_TO_EV) / terms.bulk_modulus_GPa
    q = GRUNEISEN_Q_BOUND * torch.tanh(atoms.eos[atoms.graphs, 8] / GRUNEISEN_Q_BOUND)
    curvature = q + 0.5 * (terms.pressure_derivative - 1.0)
    close(out.volume_A3_per_atom, terms.volume_A3 * (1.0 + ratio + curvature * ratio.square()), rtol=1e-10, atol=1e-12)
    turned = curvature * ratio < -0.5
    assert turned.any() and (out.thermal_expansion_1_per_K[turned] < 0.0).all()


# --------------------------------------------------------------------------- volume dependence of the anharmonic terms


def test_volume_coupling_scales_the_anharmonic_terms() -> None:
    atoms = random_atoms(COUPLED, seed=6)
    atoms = replace(atoms, p=torch.where(torch.arange(8) < 4, atoms.p, 0.0))
    coupled, query = atoms.terms()
    plain, _ = atoms.terms(zero=atoms.zero[:, :11], anharmonic_volume_coupling=False)
    for name in ("static_eV", "volume_A3", "bulk_modulus_GPa"):
        assert torch.equal(getattr(coupled, name), getattr(plain, name))

    atom = atoms.contributions().atom_index
    zero, eos, t = atoms.zero[atom], atoms.eos[atom], atoms.t[query]
    log_ratio = torch.log(plain.volume_A3 / plain.reference_volume_A3)
    k = ANHARMONIC_VOLUME_EXPONENT_BOUND * torch.tanh(zero[:, 11] / ANHARMONIC_VOLUME_EXPONENT_BOUND)
    bounded = torch.tanh(k * log_ratio / ANHARMONIC_VOLUME_LOG_BOUND)
    scale = torch.exp(ANHARMONIC_VOLUME_LOG_BOUND * bounded)
    gamma = torch.nn.functional.softplus(eos[:, 7] + GRUNEISEN_OFFSET)
    q = GRUNEISEN_Q_BOUND * torch.tanh(eos[:, 8] / GRUNEISEN_Q_BOUND)
    theta_scale = torch.exp(4.0 * torch.tanh(-gamma * torch.expm1(q * log_ratio) / q / 4.0))
    classical, physical = (atoms.options[name][query] for name in ("classical", "anharmonic_rows"))
    phi = spectral_thermal_energy(
        zero, t / 4000.0, statistics="quantum_zp", theta_scale=theta_scale, classical=classical
    )
    anharmonic = torch.where(physical, anharmonic_free_energy(zero, phi, 3.0), 0.0)
    close(coupled.vibrational_eV - plain.vibrational_eV, (scale - 1.0) * anharmonic, rtol=1e-9, atol=1e-13)
    # The thermal pressure gains -dF_anh / d ln V = -k (1 - tanh^2) F_anh.
    explicit = -k * (1.0 - bounded.square()) * scale * anharmonic
    close(coupled.gamma_energy_eV - plain.gamma_energy_eV, explicit, rtol=1e-9, atol=1e-13)
    moved = physical & (atoms.p[query] > 0.0)
    assert (coupled.vibrational_eV - plain.vibrational_eV)[moved].abs().min() > 1e-6


def test_volume_coupling_with_zero_exponent_is_the_uncoupled_model() -> None:
    atoms = random_atoms(COUPLED | EXACT, seed=9)
    atoms.zero[:, 11] = 0.0
    plain = atoms(zero=atoms.zero[:, :11], anharmonic_volume_coupling=False)
    assert_fields_close(plain, atoms(), rtol=1e-12, atol=1e-15)


def test_volume_coupling_is_bounded_for_a_collapsed_atom() -> None:
    log_ratio = torch.tensor([0.0, -0.1, -0.4, -3.0, -50.0])
    limit = math.exp(ANHARMONIC_VOLUME_LOG_BOUND) + 1e-12
    for raw in (-200.0, -3.0, 3.0, 200.0):
        leaf = log_ratio.clone().requires_grad_()
        coupling = anharmonic_volume_scale(torch.full((5,), raw), leaf)
        assert ((coupling.scale <= limit) & (coupling.scale >= 1 / limit)).all() and coupling.scale[0] == 1.0
        (slope,) = torch.autograd.grad(torch.log(coupling.scale).sum(), leaf)
        close(coupling.exponent, slope, rtol=1e-9, atol=1e-12)
    atoms = random_atoms(COUPLED, seed=2).at([(1500.0, 40.0)])
    atoms.zero[:, 8:] = torch.tensor([0.5, 0.5, 0.0, -20.0])
    atoms.eos[:, 3] = -30.0  # B0 ~ 1e-3 GPa
    assert torch.stack(tuple(atoms())).isfinite().all()


def test_gibbs_free_energy_of_rows_is_the_structure_of_one_atom() -> None:
    atoms = random_atoms(GRUNEISEN).at([(700.0, 12.0)])
    rows = gibbs_free_energy(atoms.zero, atoms.eos, atoms.t, atoms.p, **atoms.options)
    close(rows, atoms().gibbs_residual_eV_per_atom, rtol=1e-12, atol=1e-15)
