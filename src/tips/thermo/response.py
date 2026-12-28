"""Thermodynamic response of whole structures.

The Gibbs energy of a query is the mean over the atoms of its structure.  All other properties are its derivatives:

    V = dG/dP,  S = -dG/dT,  C_P = -T d2G/dT2,  B = -V / (dV/dP),  alpha = (dV/dT) / V.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor

from .coefficients import GPA_A3_TO_EV
from .equation_of_state import gruneisen_static_state
from .relaxation import RelaxationRoot
from .rows import AtomRows, expand_atom_rows

# "jvp" nests forward-mode torch.func.jvp, "reverse" uses autograd.grad.  Both agree up to rounding, and reverse mode is
# several times faster.
RESPONSE_DERIVATIVES = ("jvp", "reverse")


class ThermoOutput(NamedTuple):
    """Properties per atom of each query, ``[queries]``."""

    gibbs_residual_eV_per_atom: Tensor
    volume_A3_per_atom: Tensor
    entropy_eV_per_atom_K: Tensor
    heat_capacity_cp_eV_per_atom_K: Tensor
    bulk_modulus_GPa: Tensor
    thermal_expansion_1_per_K: Tensor


class ResponseDiagnostics(NamedTuple):
    """Validity of each query's response, ``[queries]``."""

    volume_pressure_derivative_A3_per_GPa: Tensor  # unclamped, positive where the state is unstable
    # Exact relaxation only (tips.thermo.relaxation.RelaxationRoot).
    no_minimum: Tensor | None
    minimum_on_bound: Tensor | None = None
    curvature_nonpositive: Tensor | None = None  # at or below the curvature floor
    static_volume_A3_per_atom: Tensor | None = None  # at the query's pressure ("gruneisen" form)


def require_autograd() -> None:
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "TIP responses (V, S, Cp, B, alpha) are autograd derivatives of G and come out as zeros under "
            "torch.inference_mode(); evaluate under torch.no_grad() instead."
        )


def atomwise_thermodynamic_response(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    query_to_graph: Tensor,
    *,
    derivatives: str = "jvp",
    return_diagnostics: bool = False,
    **arguments: object,
) -> ThermoOutput | tuple[ThermoOutput, ResponseDiagnostics]:
    """Properties of structure ``query_to_graph`` at each query's temperature and pressure.

    The coefficients are per atom.  ``arguments`` are those of :func:`tips.thermo.rows.expand_atom_rows`: optional
    tensors per atom or per query, and the fields of :class:`tips.thermo.gibbs.GibbsOptions`.  A query depends on its
    own state only, so one call can mix statistics (``classical``) and anharmonic terms (``anharmonic_rows``).
    """

    require_autograd()
    if derivatives not in RESPONSE_DERIVATIVES:
        raise ValueError(f"derivatives must be one of {RESPONSE_DERIVATIVES}")
    reverse = derivatives == "reverse"
    rows = expand_atom_rows(
        zero_pressure_coefficients,
        eos_coefficients,
        atom_to_graph,
        temperature_K,
        pressure_GPa,
        query_to_graph,
        overflow_safe=reverse,
        **arguments,
    )
    # The minimum is located once.  All derivatives come from the step of exact_relaxation.
    root = rows.relaxation_root() if rows.options.thermal_relaxation == "exact" else None
    output, compliance = (_reverse_mode_response if reverse else _forward_mode_response)(rows, root)
    return (output, _diagnostics(rows, root, compliance)) if return_diagnostics else output


def _expansion(volume: Tensor, volume_temperature_derivative: Tensor) -> Tensor:
    return volume_temperature_derivative / volume.clamp_min(1.0e-12)


def _bulk_modulus(volume: Tensor, volume_pressure_derivative: Tensor) -> Tensor:
    return -volume / volume_pressure_derivative.clamp_max(-1.0e-12)


def _polynomial_functions(rows: AtomRows) -> tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
    """``V(T)`` of the "polynomial" form at the queries' pressure, and ``B`` from ``V``, both in closed form."""

    row_pressure = rows.row_pressure(rows.pressure)

    def volume_at(query_temperature: Tensor) -> Tensor:
        return rows.query_mean(rows.polynomial_isotherm(query_temperature, row_pressure)[0])

    def bulk_modulus(volume: Tensor) -> Tensor:
        atom_volume, atom_bulk = rows.polynomial_isotherm(rows.temperature, row_pressure)
        compliance = rows.query_mean(atom_volume / atom_bulk)
        return volume / compliance.clamp_min(1.0e-12)

    return volume_at, bulk_modulus


def _forward_mode_response(rows: AtomRows, root: RelaxationRoot | None) -> tuple[ThermoOutput, Tensor]:
    """The response and ``dV/dP`` by nested forward-mode derivatives."""

    temperature, pressure = rows.temperature, rows.pressure
    tangent = torch.ones_like(temperature)

    def derivative(function: Callable[[Tensor], Tensor], at: Tensor) -> tuple[Tensor, Tensor]:
        return torch.func.jvp(function, (at,), (tangent,))

    def potential(query_temperature: Tensor) -> Tensor:
        return rows.gibbs(query_temperature, pressure, root)

    gibbs, gibbs_t = derivative(potential, temperature)
    _, gibbs_tt = derivative(lambda value: derivative(potential, value)[1], temperature)
    if rows.options.eos_form == "gruneisen":

        def volume_at(query_temperature: Tensor, query_pressure: Tensor) -> Tensor:
            slope = derivative(lambda value: rows.gibbs(query_temperature, value, root), query_pressure)[1]
            return slope / GPA_A3_TO_EV

        volume, volume_t = derivative(lambda value: volume_at(value, pressure), temperature)
        _, volume_p = derivative(lambda value: volume_at(temperature, value), pressure)
        bulk_modulus = _bulk_modulus(volume, volume_p)
    else:
        murnaghan_volume, murnaghan_bulk_modulus = _polynomial_functions(rows)
        volume, volume_t = derivative(murnaghan_volume, temperature)
        bulk_modulus = murnaghan_bulk_modulus(volume)
        volume_p = -volume / bulk_modulus
    output = ThermoOutput(
        gibbs, volume, -gibbs_t, -temperature * gibbs_tt, bulk_modulus, _expansion(volume, volume_t)
    )
    return output, volume_p


def _query_derivatives(output: Tensor, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """Derivatives of each query's output in its own state (the outputs are separable), kept differentiable."""

    return torch.autograd.grad(
        output,
        inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        allow_unused=True,
        materialize_grads=True,
    )


def _reverse_mode_response(rows: AtomRows, root: RelaxationRoot | None) -> tuple[ThermoOutput, Tensor]:
    """The response and ``dV/dP`` by reverse-mode derivatives, detached outside grad mode."""

    track = torch.is_grad_enabled()
    pressure = rows.pressure
    with torch.enable_grad():
        query_temperature = rows.temperature.detach().requires_grad_()
        if rows.options.eos_form == "gruneisen":
            # A pressure that carries gradients keeps them (the experimental adapter's pressure shift).
            query_pressure = pressure if track and pressure.requires_grad else pressure.detach().requires_grad_()
            gibbs = rows.gibbs(query_temperature, query_pressure, root)
            gibbs_t, gibbs_p = _query_derivatives(gibbs, (query_temperature, query_pressure))
            (gibbs_tt,) = _query_derivatives(gibbs_t, (query_temperature,))
            volume = gibbs_p / GPA_A3_TO_EV
            volume_t, volume_p = _query_derivatives(volume, (query_temperature, query_pressure))
            bulk_modulus = _bulk_modulus(volume, volume_p)
        else:
            murnaghan_volume, murnaghan_bulk_modulus = _polynomial_functions(rows)
            gibbs = rows.gibbs(query_temperature, pressure, root)
            (gibbs_t,) = _query_derivatives(gibbs, (query_temperature,))
            (gibbs_tt,) = _query_derivatives(gibbs_t, (query_temperature,))
            volume = murnaghan_volume(query_temperature)
            (volume_t,) = _query_derivatives(volume, (query_temperature,))
            bulk_modulus = murnaghan_bulk_modulus(volume)
            volume_p = -volume / bulk_modulus
        output = ThermoOutput(
            gibbs, volume, -gibbs_t, -rows.temperature * gibbs_tt, bulk_modulus, _expansion(volume, volume_t)
        )
    if not track:
        output, volume_p = ThermoOutput(*(value.detach() for value in output)), volume_p.detach()
    return output, volume_p


def _diagnostics(rows: AtomRows, root: RelaxationRoot | None, compliance: Tensor) -> ResponseDiagnostics:
    no_minimum = on_bound = nonpositive = static_volume = None
    if root is not None:
        queries = rows.temperature.shape[0]
        no_minimum = ~root.valid[:queries]
        on_bound = root.on_bound[:queries]
        nonpositive = root.curvature[:queries] <= root.curvature_floor[:queries]
    if rows.options.eos_form == "gruneisen":
        with torch.no_grad():
            static = gruneisen_static_state(
                rows.eos,
                rows.row_pressure(rows.pressure),
                reference_volume_A3=rows.reference_volume_A3,
                **rows.options.decode,
            )
            static_volume = rows.query_mean(static.volume_A3)
    return ResponseDiagnostics(compliance, no_minimum, on_bound, nonpositive, static_volume)


def atomwise_relaxation_root(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    query_to_graph: Tensor,
    **arguments: object,
) -> RelaxationRoot:
    """Minimum of the exact relaxation of each query, ``[queries]``, whatever ``thermal_relaxation`` the model uses.

    ``arguments`` as in :func:`atomwise_thermodynamic_response`.
    """

    rows = expand_atom_rows(
        zero_pressure_coefficients,
        eos_coefficients,
        atom_to_graph,
        temperature_K,
        pressure_GPa,
        query_to_graph,
        **{"thermal_basis": "spectral", "eos_form": "gruneisen", **arguments, "thermal_relaxation": "exact"},
    )
    return RelaxationRoot(*(value[: temperature_K.shape[0]] for value in rows.relaxation_root()))
