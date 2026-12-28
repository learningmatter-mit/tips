"""Query mode 4 of ThermodynamicHead: the response of mode 3 with the experimental corrections.

The corrected coefficients are evaluated at ``P + p`` with the pressure shift p of the adapter, and the T = 0 change
``G(0, p) - G(0, 0)`` is subtracted. Energy offsets and the electronic and magnetic terms do not depend on P.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor

from ..thermo import (
    GPA_A3_TO_EV,
    AtomContributions,
    ResponseDiagnostics,
    ThermoCoefficients,
    ThermoOutput,
    _expanded_atom_queries,
    atomwise_contributions,
    atomwise_relaxation_root,
    atomwise_thermodynamic_response,
)
from .constants import QUERY_MODE_QUANTUM_PHYSICAL
from .response import (
    VIBRATIONAL_PART,
    query_means,
    relaxation_root_flags,
    with_shares,
)
from .thermal_terms import ExperimentalTerms, _thermal_term_rows, experimental_thermal_terms


class ExperimentalSetup(NamedTuple):
    """Inputs of the mode-3 evaluation behind the experimental mode."""

    terms: ExperimentalTerms
    coefficients: ThermoCoefficients  # with the equation of state of the level below
    zero_pressure: Tensor  # corrected columns
    arguments: dict[str, object]
    pressure_GPa: Tensor  # with the shifts per structure of the level below and of the adapter
    atom_shift: dict[str, Tensor]  # their shifts per atom


class ElectronicPressure(NamedTuple):
    """Electronic thermal pressure ``p = -g G_el / V_r`` of each query (experimental_electronic_pressure_exponent g)."""

    pressure_GPa: Tensor
    slope_GPa_per_K: Tensor
    curvature_GPa_per_K2: Tensor
    reference_volume_A3: Tensor  # V_r, the mean reference volume per atom


def constant_energy(terms: ExperimentalTerms, atom_index: Tensor) -> Tensor:
    """Energy (eV) of rows of atoms that is constant in T and P."""

    constant = (terms.static_offset_eV - terms.pressure_constant_eV).index_select(0, atom_index)
    if terms.level_offset_eV is not None:
        constant = constant + terms.level_offset_eV.to(constant.dtype).index_select(0, atom_index)
    return constant


class ExperimentalResponseMixin:
    """Evaluation of queries of the experimental mode, already checked and with one structure index each."""

    def _experimental_setup(
        self, coefficients: ThermoCoefficients, pressure_GPa: Tensor, query_to_graph: Tensor
    ) -> ExperimentalSetup:
        terms = self.experimental_terms(coefficients)
        coefficients = coefficients._replace(equation_of_state=terms.equation_of_state)
        zero_pressure, arguments = self._response_arguments(
            coefficients._replace(zero_pressure=terms.zero_pressure), QUERY_MODE_QUANTUM_PHYSICAL
        )
        if terms.level_pressure_GPa is not None:
            shift = terms.level_pressure_GPa.to(pressure_GPa.dtype)
            pressure_GPa = pressure_GPa + shift.index_select(0, query_to_graph)
        atoms = terms.level_atom_pressure_GPa
        if terms.atom_pressure_GPa is None:
            pressure_GPa = pressure_GPa + terms.pressure_GPa.index_select(0, query_to_graph)
        else:
            atoms = terms.atom_pressure_GPa if atoms is None else terms.atom_pressure_GPa + atoms
        atom_shift = {} if atoms is None else {"atom_pressure_offset": atoms}
        return ExperimentalSetup(terms, coefficients, zero_pressure, arguments, pressure_GPa, atom_shift)

    def _evaluate_setup(
        self,
        function: Callable[..., object],
        setup: ExperimentalSetup,
        electronic: ElectronicPressure | None,
        temperature_K: Tensor,
        query_to_graph: Tensor,
        **options: object,
    ) -> object:
        """A response function of tips.thermo at the shifted pressure, lowered by the electronic one."""

        pressure = setup.pressure_GPa
        if electronic is not None:
            pressure = pressure - electronic.pressure_GPa.to(pressure.dtype)
        return function(
            setup.zero_pressure,
            setup.coefficients.equation_of_state,
            setup.coefficients.atom_to_graph,
            temperature_K,
            pressure,
            query_to_graph,
            **options,
            **setup.arguments,
            **setup.atom_shift,
        )

    def _electronic_pressure(
        self, setup: ExperimentalSetup, temperature_K: Tensor, query_to_graph: Tensor
    ) -> ElectronicPressure | None:
        """From the Sommerfeld, DOS and saturating terms, without the magnetic one."""

        exponent = self.config.experimental_electronic_pressure_exponent
        if exponent <= 0.0:
            return None
        terms, coefficients = setup.terms, setup.coefficients
        if coefficients.reference_volume is None:
            raise ValueError("experimental_electronic_pressure_exponent needs per-atom reference volumes")
        atom_index, query_index, counts = _expanded_atom_queries(coefficients.atom_to_graph, query_to_graph)
        electronic, dos0, dos1, _, _, capped, cap = _thermal_term_rows(terms, atom_index)
        temperature = temperature_K.index_select(0, query_index)
        gibbs, entropy, heat_capacity = experimental_thermal_terms(
            temperature,
            electronic,
            dos_gamma0_eV_per_K2=dos0,
            dos_gamma1_eV_per_K2=dos1,
            capped_electronic_eV_per_K2=capped,
            capped_electronic_cap_eV_per_K=cap,
        )
        counts = counts.to(gibbs.dtype)
        volume = coefficients.reference_volume.index_select(0, atom_index).to(gibbs.dtype)
        reference = query_means(volume, query_index, counts)
        factor = exponent / (GPA_A3_TO_EV * reference)
        return ElectronicPressure(
            -factor * query_means(gibbs, query_index, counts),
            factor * query_means(entropy, query_index, counts),
            factor * query_means(heat_capacity, query_index, counts) / temperature_K.to(gibbs.dtype).clamp_min(1.0e-6),
            reference,
        )

    @staticmethod
    def _with_electronic_pressure(
        output: ThermoOutput, electronic: ElectronicPressure, temperature_K: Tensor
    ) -> ThermoOutput:
        """Complete a response evaluated at ``P - p`` with p the electronic pressure (the terms' G, S, C_P come later).

        ``G + p V_r``, ``S + (V - V_r) p'``, ``C_P + T [2 V alpha p' + V p'^2 / B + (V - V_r) p'']`` and
        ``alpha + p' / B``, primes for d/dT."""

        pressure, slope, curvature, reference = electronic
        volume, bulk = output.volume_A3_per_atom, output.bulk_modulus_GPa
        alpha = output.thermal_expansion_1_per_K
        temperature = temperature_K.to(volume.dtype)
        change = 2.0 * volume * alpha * slope + volume * slope * slope / bulk + (volume - reference) * curvature
        return output._replace(
            gibbs_residual_eV_per_atom=output.gibbs_residual_eV_per_atom + GPA_A3_TO_EV * pressure * reference,
            entropy_eV_per_atom_K=output.entropy_eV_per_atom_K + GPA_A3_TO_EV * (volume - reference) * slope,
            heat_capacity_cp_eV_per_atom_K=output.heat_capacity_cp_eV_per_atom_K + GPA_A3_TO_EV * temperature * change,
            thermal_expansion_1_per_K=alpha + slope / bulk,
        )

    def _experimental_response(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor,
        diagnostics: bool,
    ) -> tuple[ThermoOutput, ResponseDiagnostics | None]:
        """Outputs of the experimental mode, and the diagnostics of the evaluation behind them."""

        setup = self._experimental_setup(coefficients, pressure_GPa, query_to_graph)
        terms, batch = setup.terms, setup.coefficients.atom_to_graph
        electronic = self._electronic_pressure(setup, temperature_K, query_to_graph)
        output = self._evaluate_setup(
            atomwise_thermodynamic_response,
            setup,
            electronic,
            temperature_K,
            query_to_graph,
            derivatives=self.config.response_derivatives,
            return_diagnostics=diagnostics,
        )
        output, diagnosed = output if diagnostics else (output, None)
        if electronic is not None:
            output = self._with_electronic_pressure(output, electronic, temperature_K)

        atom_index, query_index, counts = _expanded_atom_queries(batch, query_to_graph)
        gibbs, entropy, heat_capacity = experimental_thermal_terms(
            temperature_K.index_select(0, query_index), *_thermal_term_rows(terms, atom_index)
        )
        counts = counts.to(output.gibbs_residual_eV_per_atom.dtype)
        gibbs = query_means(gibbs + constant_energy(terms, atom_index), query_index, counts)
        output = output._replace(
            gibbs_residual_eV_per_atom=output.gibbs_residual_eV_per_atom + gibbs,
            entropy_eV_per_atom_K=output.entropy_eV_per_atom_K + query_means(entropy, query_index, counts),
            heat_capacity_cp_eV_per_atom_K=output.heat_capacity_cp_eV_per_atom_K
            + query_means(heat_capacity, query_index, counts),
        )
        return output, diagnosed

    def _experimental_relaxation_flags(
        self, coefficients: ThermoCoefficients, temperature_K: Tensor, pressure_GPa: Tensor, query_to_graph: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        setup = self._experimental_setup(coefficients, pressure_GPa, query_to_graph)
        electronic = self._electronic_pressure(setup, temperature_K, query_to_graph)
        root = self._evaluate_setup(atomwise_relaxation_root, setup, electronic, temperature_K, query_to_graph)
        return relaxation_root_flags(root)

    def _experimental_contributions(
        self, coefficients: ThermoCoefficients, temperature_K: Tensor, pressure_GPa: Tensor, query_to_graph: Tensor
    ) -> AtomContributions:
        """Per-atom shares of the experimental mode, energy offsets in the static part and the thermal terms in the
        vibrational part."""

        setup = self._experimental_setup(coefficients, pressure_GPa, query_to_graph)
        terms = setup.terms
        electronic = self._electronic_pressure(setup, temperature_K, query_to_graph)
        parts = self._evaluate_setup(atomwise_contributions, setup, electronic, temperature_K, query_to_graph)
        atom_index, query_index = parts.atom_index, parts.query_index
        if electronic is not None:
            volume = parts.volume_A3
            reference = setup.coefficients.reference_volume.index_select(0, atom_index).to(volume.dtype)
            pressure = electronic.pressure_GPa.index_select(0, query_index).to(volume.dtype)
            slope = electronic.slope_GPa_per_K.index_select(0, query_index).to(volume.dtype)
            gibbs = GPA_A3_TO_EV * pressure * reference
            entropy = GPA_A3_TO_EV * (volume - reference) * slope
            parts = with_shares(parts, VIBRATIONAL_PART, gibbs, entropy)
        temperature = temperature_K.index_select(0, query_index)
        gibbs, entropy, _ = experimental_thermal_terms(temperature, *_thermal_term_rows(terms, atom_index))
        dtype = parts.gibbs_parts_eV.dtype
        constant, gibbs, entropy = constant_energy(terms, atom_index).to(dtype), gibbs.to(dtype), entropy.to(dtype)
        zeros = torch.zeros_like(constant)
        return parts._replace(
            gibbs_residual_eV=parts.gibbs_residual_eV + (constant + gibbs),
            entropy_eV_per_K=parts.entropy_eV_per_K + entropy,
            gibbs_parts_eV=parts.gibbs_parts_eV + torch.stack((constant, gibbs, zeros), dim=1),
            entropy_parts_eV_per_K=parts.entropy_parts_eV_per_K + torch.stack((zeros, entropy, zeros), dim=1),
        )
