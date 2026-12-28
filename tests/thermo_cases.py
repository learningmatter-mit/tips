"""Coefficients, option sets and checks shared by the tests of tips.thermo."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pytest
import torch
from torch import Tensor

from tips.thermo import (
    BOLTZMANN_EV_PER_K,
    GPA_A3_TO_EV,
    GRUNEISEN_OFFSET,
    GRUNEISEN_Q_BOUND,
    atomwise_contributions,
    atomwise_thermodynamic_response,
    gruneisen_negative_offset,
    gruneisen_terms,
    murnaghan_volume_and_integral,
    spectral_component_energies,
    spectral_free_energy,
    static_parameters,
    zero_pressure_width,
)
from tips.thermo.rows import AtomRows, expand_atom_rows

close = torch.testing.assert_close


@pytest.fixture(autouse=True)
def float64():
    """New tensors are float64 in the modules that import this fixture."""

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


# ------------------------------------------------------------------------------------------------ options

GRUNEISEN = {
    "thermal_basis": "spectral",
    "eos_form": "gruneisen",
    "statistics": "quantum_zp",
    "linear_correction": False,
    "gruneisen_log_scale_bound": 4.0,
}
ANHARMONIC = {"anharmonic": True, "anharmonic_offset": True, "anharmonic_bound_eV": 3.0}
COUPLED = GRUNEISEN | ANHARMONIC | {"anharmonic_volume_coupling": True}
SIGNED = {"gruneisen_negative_bound": 2.0}
COMPONENTS = SIGNED | {"gruneisen_spectral_components": True}
EXACT = {"thermal_relaxation": "exact"}
GUARDED = {
    "pressure_derivative_floor": 2.0,
    "gruneisen_exponent_range": (-1.0, 3.0),
    "gruneisen_compression_cap": 1.0,
    "anharmonic_zero_point": True,
}

POLYNOMIAL_FORMS = {
    "polynomial": {"thermal_basis": "polynomial"},
    "spectral": {"thermal_basis": "spectral", "statistics": "quantum_zp"},
    "spectral-anharmonic": {"thermal_basis": "spectral", "statistics": "quantum_zp", **ANHARMONIC},
}
GRUNEISEN_FORMS = {
    "gruneisen": GRUNEISEN | {"gruneisen_log_scale_bound": None, "linear_correction": True},
    "classical": GRUNEISEN | {"statistics": "classical"},
    "anharmonic": GRUNEISEN | ANHARMONIC,
    "coupled": COUPLED,
    "signed": COUPLED | SIGNED,
    "components": COUPLED | COMPONENTS,
    "guarded": COUPLED | GUARDED,
    "exact": COUPLED | EXACT,
    "exact-components": COUPLED | EXACT | COMPONENTS,
    "exact-guarded": COUPLED | EXACT | GUARDED,
}
CASES = POLYNOMIAL_FORMS | GRUNEISEN_FORMS


# ------------------------------------------------------------------------------------------------ atoms


@dataclass(frozen=True)
class Atoms:
    """Coefficients of atoms, state queries and options.  A call can replace each of them."""

    zero: Tensor
    eos: Tensor
    atom_to_graph: Tensor
    t: Tensor
    p: Tensor
    graphs: Tensor
    options: dict[str, object] = field(default_factory=dict)

    def _call(self, function, changes: dict[str, object]):
        inputs = {name: changes.pop(name, getattr(self, name)) for name in self.__dataclass_fields__}
        options = inputs.pop("options") | changes
        return function(*inputs.values(), **options)

    def __call__(self, **changes: object):
        return self._call(atomwise_thermodynamic_response, {"derivatives": "reverse"} | changes)

    def contributions(self, **changes: object):
        return self._call(atomwise_contributions, changes)

    def rows(self, **changes: object) -> tuple[tuple[Tensor, Tensor, Tensor, Tensor], dict[str, object], AtomRows]:
        """Coefficients, temperature and pressure of every atom of every query, and the options of its terms."""

        rows = self._call(expand_atom_rows, changes)
        states = (rows.row_temperature(rows.temperature), rows.row_pressure(rows.pressure))
        return (rows.zero, rows.eos, *states), {**rows.options.gruneisen, **rows.values}, rows

    def terms(self, **changes: object):
        """:func:`tips.thermo.gruneisen_terms` of :meth:`rows`, and the query of each row."""

        states, options, rows = self.rows(**changes)
        return gruneisen_terms(*states, **options), rows.query_index

    def at(self, states: list[tuple[float, float]], *, one_structure: bool = False) -> Atoms:
        """All atoms at every ``(T, P)`` state, each as its own structure or together as one, in one query mode."""

        atoms = torch.arange(self.zero.shape[0])
        atom_to_graph = torch.zeros_like(atoms) if one_structure else atoms
        structures = int(atom_to_graph.max()) + 1
        t, p = torch.tensor(states).repeat(structures, 1).unbind(dim=1)
        graphs = torch.arange(structures).repeat_interleave(len(states))
        options = {name: value for name, value in self.options.items() if name not in ("classical", "anharmonic_rows")}
        return Atoms(self.zero, self.eos, atom_to_graph, t, p, graphs, options)


def random_atoms(options: dict[str, object], seed: int = 4) -> Atoms:
    """Nine random atoms in three structures at eight queries.

    With anharmonic terms the queries alternate between quantum, classical, classical + anharmonic and
    quantum + anharmonic, as the model evaluates them together.
    """

    width = zero_pressure_width(
        options["thermal_basis"],
        options.get("anharmonic", False),
        options.get("anharmonic_offset", False),
        options.get("anharmonic_volume_coupling", False),
    )
    generator = torch.Generator().manual_seed(seed)
    zero = 0.3 * torch.randn(9, width, generator=generator)
    eos = 0.1 * torch.randn(9, 9, generator=generator)
    eos[:, 0] += 2.6
    eos[:, 3] += 60.0 * torch.rand(9, generator=generator)  # B0 up to 60 GPa
    eos[:, 6] += 1.0 + torch.rand(9, generator=generator)
    eos[:, 7:] = torch.randn(9, 2, generator=generator)
    if options.get("anharmonic_volume_coupling"):
        zero[:, -1] *= 10.0
    if options.get("gruneisen_negative_bound"):
        eos[::3, 7] = torch.tensor([raw_gamma(gamma) for gamma in (-1.9, -1.1, -0.3)])
    if options.get("gruneisen_spectral_components"):
        eos[:, [2, 5]] *= 15.0
    options = options | {"reference_volume_A3": 8.0 + 8.0 * torch.rand(9, generator=generator)}
    if options.get("anharmonic"):
        modes = torch.arange(8) % 4
        options |= {"classical": (modes == 1) | (modes == 2), "anharmonic_rows": modes >= 2}
    return Atoms(
        zero,
        eos,
        torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2]),
        torch.tensor([60.0, 300.0, 900.0, 1600.0, 2500.0, 450.0, 1200.0, 2000.0]),
        torch.tensor([0.5, 3.0, 15.0, 35.0, 8.0, 0.5, 25.0, 1.0]),
        torch.tensor([0, 1, 2, 0, 1, 2, 2, 1]),
        options,
    )


# ------------------------------------------------------------------------------------------------- checks


def assert_fields_close(left, right, rtol: float, atol: float) -> None:
    for a, b in zip(left, right, strict=True):
        close(b.detach(), a.detach(), rtol=rtol, atol=atol)


def check_derivatives(atoms: Atoms) -> None:
    """S, C_P, V, B and alpha against finite differences, and the Maxwell relation dS/dP = -dV/dT.

    Queries without a free-energy minimum are left out.
    """

    out, diagnostics = atoms(return_diagnostics=True)
    keep = slice(None) if diagnostics.no_minimum is None else ~diagnostics.no_minimum
    t, volume = atoms.t[keep], out.volume_A3_per_atom[keep]
    t_step, p_step = 0.05, 2.0e-4
    plus, minus = (atoms(t=atoms.t + step) for step in (t_step, -t_step))
    up, down = (atoms(p=atoms.p + step) for step in (p_step, -p_step))

    def slope(name: str, high, low, step: float) -> Tensor:
        return (getattr(high, name) - getattr(low, name))[keep] / (2 * step)

    gibbs = [value.gibbs_residual_eV_per_atom[keep] for value in (plus, out, minus)]
    expected = {
        "entropy_eV_per_atom_K": (-slope("gibbs_residual_eV_per_atom", plus, minus, t_step), 1e-6, 1e-10),
        "heat_capacity_cp_eV_per_atom_K": (-t * (gibbs[0] - 2 * gibbs[1] + gibbs[2]) / t_step**2, 1e-4, 1e-9),
        "volume_A3_per_atom": (slope("gibbs_residual_eV_per_atom", up, down, p_step) / GPA_A3_TO_EV, 1e-7, 1e-8),
        "bulk_modulus_GPa": (-volume / slope("volume_A3_per_atom", up, down, p_step), 1e-6, 1e-6),
        "thermal_expansion_1_per_K": (slope("volume_A3_per_atom", plus, minus, t_step) / volume, 1e-5, 1e-11),
    }
    for name, (value, rtol, atol) in expected.items():
        close(getattr(out, name)[keep], value, rtol=rtol, atol=atol, msg=lambda text, name=name: f"{name}: {text}")
    entropy_slope = slope("entropy_eV_per_atom_K", up, down, p_step) / GPA_A3_TO_EV
    close(entropy_slope, -out.thermal_expansion_1_per_K[keep] * volume, rtol=1e-5, atol=1e-11)


def check_gradients(atoms: Atoms, columns: list[tuple[str, int]]) -> None:
    """Coefficient gradients of a loss on all properties against finite differences, one column at a time."""

    weights = (1.0, 0.1, 1.0e3, 1.0e3, 1.0e-2, 1.0e4)
    no_minimum = atoms(return_diagnostics=True)[1].no_minimum
    keep = 1.0 if no_minimum is None else (~no_minimum).to(atoms.t.dtype)

    def loss(**coefficients: Tensor) -> Tensor:
        return sum(w * (value * keep).sum() for w, value in zip(weights, atoms(**coefficients), strict=True))

    leaves = {name: getattr(atoms, name).clone().requires_grad_() for name in ("zero", "eos")}
    gradients = dict(zip(leaves, torch.autograd.grad(loss(**leaves), tuple(leaves.values())), strict=True))
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients.values())
    rtol, atol = (1e-6, 1e-7) if no_minimum is None else (1e-5, 1e-6)
    signs = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    for name, column in columns:
        step = torch.zeros_like(getattr(atoms, name))
        step[:, column] = 1.0e-6 * signs
        shifted = [loss(**{name: getattr(atoms, name) + sign * step}) for sign in (1.0, -1.0)]
        expected = (shifted[0] - shifted[1]) / 2.0
        close((gradients[name] * step).sum() / 1.0e-6, expected / 1.0e-6, rtol=rtol, atol=atol)


# ------------------------------------------------------------------------------------ equations of the model


def static_state(eos: Tensor, reference: Tensor | None, p: Tensor, **decode: float):
    """``V0, B0, B'`` of raw rows, and the pressure integral, volume and bulk modulus at ``p``."""

    parameters = static_parameters(eos, reference_volume_A3=reference, **decode)
    return parameters, murnaghan_volume_and_integral(*parameters, p)


def raw_gamma(gamma: float, bound: float = 2.0) -> float:
    """Raw column 7 that decodes to ``gamma > -bound``."""

    return math.log(math.expm1(gamma + bound)) - gruneisen_negative_offset(bound)


def gibbs_from_equations(atoms: Atoms) -> tuple[Tensor, Tensor]:
    """Gibbs energy per atom of the queries, and ``gamma(V)`` of the rows ``[rows, 1 or 3]``.

    Written out from the equations for a harmonic spectrum on the Murnaghan isotherm with the "atom" relaxation.
    """

    options = atoms.options
    index = [(query, atom) for query, g in enumerate(atoms.graphs) for atom in torch.where(atoms.atom_to_graph == g)[0]]
    query, atom = (torch.tensor(column) for column in zip(*index, strict=True))
    zero, eos, t, p = atoms.zero[atom], atoms.eos[atom], atoms.t[query], atoms.p[query]
    (volume0, _, _), (integral, volume, bulk) = static_state(eos, options["reference_volume_A3"][atom], p)

    m = options.get("gruneisen_negative_bound", 0.0)
    raw = eos[:, 7:8]
    if options.get("gruneisen_spectral_components"):
        raw = raw + torch.stack((torch.zeros_like(p), eos[:, 2], eos[:, 5]), dim=1)
    gamma = torch.nn.functional.softplus(raw + (gruneisen_negative_offset(m) if m else GRUNEISEN_OFFSET)) - m
    q = GRUNEISEN_Q_BOUND * torch.tanh(eos[:, 8:9] / GRUNEISEN_Q_BOUND)
    compression = torch.log(volume / volume0).unsqueeze(1)
    limit = options["gruneisen_log_scale_bound"]
    bounded = torch.tanh(-gamma * torch.expm1(q * compression) / q / limit)
    gamma = gamma * torch.exp(q * compression) * (1.0 - bounded.square())
    spectrum = {"statistics": options["statistics"], "theta_scale": torch.exp(limit * bounded)}
    vibrational = spectral_free_energy(zero, t, linear_correction=False, **spectrum)
    energies = 3.0 * BOLTZMANN_EV_PER_K * 4000.0 * spectral_component_energies(zero, t / 4000.0, **spectrum)

    strain = (gamma * energies).sum(dim=1) / (volume * GPA_A3_TO_EV) / bulk
    gibbs = integral + vibrational - volume * bulk * GPA_A3_TO_EV * strain.square() / 2.0
    return gibbs.new_zeros(atoms.t.shape).index_add_(0, query, gibbs) / torch.bincount(query), gamma
