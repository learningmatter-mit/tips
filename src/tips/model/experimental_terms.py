"""Experimental corrections of ThermodynamicHead: inputs of the adapter and decoding of its raw columns."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ..thermo import (
    ANHARMONIC_OFFSET_COLUMN,
    GRUNEISEN_OFFSET,
    GRUNEISEN_Q_BOUND,
    SPECTRAL_ZERO_PRESSURE_COLUMNS,
    ThermoCoefficients,
    anharmonic_offset_eV,
    anharmonic_volume_exponent,
    gibbs_free_energy,
    spectral_parameters,
)
from .adapter import ExperimentalAdapter
from .columns import (
    _saturated_atom_pressure,
    _saturated_pressure,
    bounded_output,
    positive_output,
    scaled_spectrum_columns,
    spectral_log_scale,
)
from .constants import (
    ELEMENT_ELECTRONIC_J_PER_MOL_EV,
    EXPERIMENTAL_ELECTRONIC_SCALE,
    EXPERIMENTAL_MAGNETIC_SCALE,
    EXPERIMENTAL_PRESSURE_SCALE_GPA,
    EXPERIMENTAL_STATIC_BOUND_EV,
    EXPERIMENTAL_STATIC_SCALE_EV,
    EXPERIMENTAL_TSTAR_MAX_K,
    QUERY_MODE_QUANTUM_PHYSICAL,
)
from .layers import graph_count, replaced_columns, structure_means
from .thermal_terms import ExperimentalTerms

_ANHARMONIC_COLUMNS = slice(8, 10)  # raw a2 and a3 in the zero-pressure columns


class ExperimentalTermsMixin:
    """``self.experimental`` is the ExperimentalAdapter, ``coefficients.experimental`` its raw outputs."""

    @property
    def _adapter_level(self) -> str:
        """The level the adapter corrects: the top one below "experimental"."""

        return [level for level in self.config.levels if level != "experimental"][-1]

    def _experimental_base(self, coefficients: ThermoCoefficients) -> ThermoCoefficients:
        return self.level_coefficients(coefficients, self._adapter_level)

    # Adapter inputs

    def experimental_context(self, coefficients: ThermoCoefficients) -> Tensor:
        """``[atoms, EXPERIMENTAL_CONTEXT_WIDTH]`` decoded coefficients of the level the adapter corrects, of order 1.

        Columns: ln theta (per 300 K) and weights of the spectrum, ln V0 (per 20 A^3), ln B0 (per 100 GPa), B' - 4,
        gamma - 1.5, q, 10 a2, 10 a3, 10 a0 (eV), k / 4 and the instability logit / 4 (0 for absent terms). The logit is
        that of the atom's neighborhood with experimental_local_rules."""

        local = self.experimental is not None and self.experimental.local_rules
        return self._context(self._experimental_base(coefficients), local=local)

    def _context(self, coefficients: ThermoCoefficients, local: bool = False) -> Tensor:
        """experimental_context of the given coefficients, with the neighborhoods' logits if ``local``."""

        config = self.config
        zero, eos = coefficients.zero_pressure, coefficients.equation_of_state
        theta, weights = spectral_parameters(
            zero[:, :SPECTRAL_ZERO_PRESSURE_COLUMNS], einstein_temperature_min=config.einstein_temperature_min
        )
        zeros = zero.new_zeros(zero.shape[0])
        volume0, bulk0, derivative = self._murnaghan(coefficients)
        logit = zeros
        if local and coefficients.instability_logit is not None:
            if coefficients.local_instability_logit is None:
                raise ValueError("experimental_local_rules needs local_instability_logit from ThermoModel.encode")
            logit = coefficients.local_instability_logit.to(zero.dtype)
        elif coefficients.instability_logit is not None:
            logit = coefficients.instability_logit.index_select(0, coefficients.atom_to_graph)
        log_theta = torch.log(theta * (config.temperature_scale_K / 300.0))
        bound = float(config.anharmonic_bound_eV)
        offset, exponent = zeros, zeros
        if config.anharmonic_offset:
            offset = 10.0 * anharmonic_offset_eV(zero[:, ANHARMONIC_OFFSET_COLUMN])
        if config.anharmonic_volume_coupling:
            exponent = anharmonic_volume_exponent(zero[:, -1]) / 4.0
        scalars = (
            torch.log(volume0 / 20.0),
            torch.log(bulk0 / 100.0),
            derivative - 4.0,
            F.softplus(eos[:, 7] + GRUNEISEN_OFFSET) - 1.5,
            GRUNEISEN_Q_BOUND * torch.tanh(eos[:, 8] / GRUNEISEN_Q_BOUND),
            10.0 * bound * torch.tanh(zero[:, 8] / bound),
            10.0 * bound * torch.tanh(zero[:, 9] / bound),
            offset,
            exponent,
            logit / 4.0,
        )
        return torch.cat((log_theta, weights, torch.stack(scalars, dim=1)), dim=1)

    def experimental_features(self, features: Tensor, static_inputs: Tensor | None = None) -> Tensor:
        """``features`` for experimental_raw: the head's inputs, then the UMA invariants if the adapter uses them."""

        if self.experimental is None or not self.experimental.static_uma_width:
            return features
        if static_inputs is None:
            raise ValueError("this experimental adapter needs the UMA invariants (static_inputs)")
        return torch.cat((features, static_inputs.to(features.dtype)), dim=1)

    def experimental_raw(
        self,
        features: Tensor,
        coefficients: ThermoCoefficients,
        atomic_numbers: Tensor | None = None,
    ) -> Tensor:
        """Raw adapter outputs ``[atoms, n_outputs]`` (see ExperimentalAdapter.forward)."""

        if self.experimental is None or not self.experimental.n_outputs:
            raise ValueError("this model has no experimental correction terms")
        return self.experimental(
            features,
            self.experimental_context(coefficients),
            coefficients.atom_to_graph,
            atomic_numbers,
            local_composition=coefficients.local_composition,
            local_mean_composition=coefficients.local_mean_composition,
            local_mean_inputs=coefficients.local_mean_inputs,
            atom_lattice=coefficients.atom_lattice,
        )

    def _experimental_columns(self, coefficients: ThermoCoefficients) -> Tensor:
        adapter = self.experimental
        if adapter is None:
            raise ValueError("this model has no experimental adapter")
        raw = coefficients.experimental
        shape = (coefficients.zero_pressure.shape[0], adapter.n_outputs)
        if adapter.n_outputs and (raw is None or raw.shape != shape):
            raise ValueError("coefficients lack this model's experimental adapter outputs")
        return raw

    # Energy

    def experimental_energies(self, coefficients: ThermoCoefficients) -> dict[str, Tensor]:
        """Static energy terms (eV) of each atom by name, those of EXPERIMENTAL_ENERGY_TERMS that are enabled."""

        raw = self._experimental_columns(coefficients)
        return self._energy_terms(self.experimental, raw, coefficients.atom_to_graph)

    def _energy_terms(
        self,
        adapter: ExperimentalAdapter,
        raw: Tensor,
        batch: Tensor,
        gap_mean: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Decode the static energy terms of an adapter's raw outputs.

        ``gap_mean`` replaces the structure means in the bound of experimental_structure_mask_bound_meV."""

        columns = adapter.columns

        def column(term: str) -> Tensor:
            return raw[:, columns[term]][:, 0]

        def offset(term: str) -> Tensor:
            return bounded_output(column(term), EXPERIMENTAL_STATIC_SCALE_EV, EXPERIMENTAL_STATIC_BOUND_EV)

        energies = {term: offset(term) for term in ("static_offset", "composition_offset") if term in columns}
        for term in ("hubbard_offset", "metal_offset"):
            if term in columns:
                energies[term] = column(term)
        if "teacher_composition" in columns:
            teacher = offset("teacher_composition")
            energies["teacher_composition"] = column("teacher_scale") * teacher
            if "structure_mask" in columns:
                # On all-metal atoms (mask m) the mean deviation d of the static offset from the teacher is bounded:
                # E - d + B tanh(d / B), without the teacher term.
                mask, static = column("structure_mask"), energies["static_offset"]
                deviation = mask * (static - teacher)
                if gap_mean is None:
                    mean = structure_means(deviation, batch).index_select(0, batch)
                else:
                    mean = gap_mean(deviation)
                shifted = static - mean + bounded_output(mean, 1.0, adapter.structure_mask_bound_eV)
                energies["static_offset"] = mask * shifted + (1.0 - mask) * static
                energies["teacher_composition"] = (1.0 - mask) * energies["teacher_composition"]
        return energies

    # Pressure

    def experimental_pressure(self, coefficients: ThermoCoefficients, atom: bool = False) -> Tensor:
        """Pressure shift p (GPa) of each structure, the mean of the atoms' outputs after saturation.

        The upper bound is EXPERIMENTAL_PRESSURE_BOUND_GPA and the lower one a fraction of the softest B0 / B', both for
        the sum with the shift of the level below. With experimental_local_rules each atom has its own shift, bounded by
        the softest atom of its neighborhood (``local_softness``). ``atom`` returns those, else their mean. The shift
        requested is the structure's mean, or the atom's own with experimental_local_request "atom"."""

        local = self.experimental is not None and self.experimental.local_rules
        if atom and not local:
            raise ValueError("per-atom pressure shifts need experimental_local_rules")
        raw = self._experimental_columns(coefficients)
        if local and coefficients.local_softness is None:
            raise ValueError("experimental_local_rules needs local_softness, which ThermoModel.encode sets")
        if coefficients.r2scan is not None:
            coefficients = self._experimental_base(coefficients)
        batch, zero = coefficients.atom_to_graph, coefficients.zero_pressure
        n_graphs = graph_count(batch)
        softness = coefficients.local_softness
        if not local:
            _, bulk0, derivative = self._murnaghan(coefficients)
            softness = bulk0 / derivative

        if "pressure_shift" not in self.experimental.columns:
            return zero.new_zeros(zero.shape[0] if atom else n_graphs)
        requested = EXPERIMENTAL_PRESSURE_SCALE_GPA * raw[:, self.experimental.columns["pressure_shift"]][:, 0]
        per_atom = local and self.config.experimental_local_request == "atom"
        if not per_atom:
            requested = structure_means(requested, batch, n_graphs)
        if local:
            requested = requested if per_atom else requested.index_select(0, batch)
            offset = self.level_atom_pressure(coefficients)
            offset = None if offset is None else offset.to(requested.dtype)
            shifts = _saturated_atom_pressure(requested, softness.to(requested.dtype), offset)
            return shifts if atom else structure_means(shifts, batch, n_graphs)
        if coefficients.atom_pressure_shift is not None:
            raise ValueError("r2scan_volume_local needs an adapter with experimental_local_rules")
        return _saturated_pressure(requested, softness, batch, n_graphs, coefficients.pressure_shift)

    # All terms

    def experimental_terms(self, coefficients: ThermoCoefficients) -> ExperimentalTerms:
        """Decoded corrections of encoded coefficients, with the coefficients of the level they apply to."""

        adapter = self.experimental
        raw = self._experimental_columns(coefficients)
        coefficients = self._experimental_base(coefficients)
        output = {term: raw[:, columns] for term, columns in adapter.columns.items()}
        batch = coefficients.atom_to_graph
        zeros = coefficients.zero_pressure.new_zeros(batch.shape[0])

        energies = self.experimental_energies(coefficients)
        values = list(energies.values())
        static_offset = sum(values[1:], start=values[0]) if values else zeros
        pressure = self.experimental_pressure(coefficients)
        atom_pressure = self.experimental_pressure(coefficients, atom=True) if adapter.local_rules else None

        # T = 0 Gibbs energies are compared at the pressure shift of the level below.
        level_shift = self.level_atom_pressure(coefficients)
        level_shift = zeros if level_shift is None else level_shift.to(zeros.dtype)
        zero_pressure, local_log_scale = self._corrected_spectrum(output, coefficients)
        pressure_constant = zeros
        if "pressure_shift" in output:
            corrected = coefficients._replace(zero_pressure=zero_pressure)
            moved = pressure.index_select(0, batch) if atom_pressure is None else atom_pressure
            pressure_constant = self._zero_temperature_gibbs(
                corrected, moved + level_shift
            ) - self._zero_temperature_gibbs(corrected, level_shift)

        magnetic, tstar = self._magnetic_terms(output)
        return ExperimentalTerms(
            static_offset,
            pressure,
            pressure_constant,
            zero_pressure=zero_pressure,
            structure_offset_eV=energies.get("static_offset"),
            composition_offset_eV=energies.get("composition_offset"),
            hubbard_offset_eV=energies.get("hubbard_offset"),
            metal_offset_eV=energies.get("metal_offset"),
            magnetic_entropy_kB=magnetic,
            magnetic_tstar_K=tstar,
            spectral_local_log_scale=local_log_scale,
            atom_pressure_GPa=atom_pressure,
            level_pressure_GPa=coefficients.pressure_shift,
            level_atom_pressure_GPa=coefficients.atom_pressure_shift,
            level_offset_eV=coefficients.level_offset,
            equation_of_state=coefficients.equation_of_state,
            **self._electronic_terms(output, zeros),
        )

    def _corrected_spectrum(
        self, output: dict[str, Tensor], coefficients: ThermoCoefficients
    ) -> tuple[Tensor, Tensor | None]:
        """Zero-pressure columns with the anharmonic and spectral corrections, and the log factor of the latter."""

        columns = coefficients.zero_pressure
        if "anharmonic_scale" in output:
            # a = B tanh(raw / B) times f: raw moves by B [atanh(f t) - atanh(t)] with t = tanh(raw / B)
            bound, limit = float(self.config.anharmonic_bound_eV), 1.0 - 1.0e-6
            factor = torch.exp(output["anharmonic_scale"])
            ratio = torch.tanh(columns[:, _ANHARMONIC_COLUMNS] / bound)
            scaled = torch.atanh((factor * ratio).clamp(-limit, limit))
            shift = bound * (scaled - torch.atanh(ratio.clamp(-limit, limit)))
            columns = replaced_columns(columns, _ANHARMONIC_COLUMNS, columns[:, _ANHARMONIC_COLUMNS] + shift)
        if "spectral_local" not in output:
            return columns, None
        log_scale = spectral_log_scale(output["spectral_local"][:, 0])
        return scaled_spectrum_columns(columns, log_scale), log_scale

    def _electronic_terms(self, output: dict[str, Tensor], zeros: Tensor) -> dict[str, Tensor | None]:
        """Electronic fields of ExperimentalTerms."""

        electronic = zeros
        if "electronic" in output:
            electronic = positive_output(output["electronic"][:, 0], EXPERIMENTAL_ELECTRONIC_SCALE)

        element_gamma = capped_gamma = cap = None
        if "element_electronic" in output:  # each element's own gamma replaces the other Sommerfeld terms by its weight
            raw, weight = output["element_electronic"][:, 0], output["element_electronic"][:, 1]
            element_gamma = positive_output(raw, weight * EXPERIMENTAL_ELECTRONIC_SCALE)
            electronic = electronic * (1.0 - weight).to(electronic.dtype)
            if self.config.experimental_element_electronic_cap_J > 0.0:  # as the saturating term
                capped_gamma = element_gamma
                cap = weight * (self.config.experimental_element_electronic_cap_J / ELEMENT_ELECTRONIC_J_PER_MOL_EV)
            else:
                electronic = electronic + element_gamma.to(electronic.dtype)

        gamma0 = gamma1 = None
        if "electronic_dos" in output:
            log_scale, mask = output["electronic_scale"][:, 0], output["electronic_scale"][:, 1]
            factor = torch.exp(log_scale) * mask
            base = positive_output(output["electronic_dos"][:, 0], EXPERIMENTAL_ELECTRONIC_SCALE)
            extra = positive_output(output["electronic_dos"][:, 1], EXPERIMENTAL_ELECTRONIC_SCALE)
            gamma0 = factor * base
            gamma1 = factor * (base / 9.0 + extra)  # g1 >= g0 / 9 keeps C_P nonnegative
        return {
            "electronic_eV_per_K2": electronic,
            "element_electronic_eV_per_K2": element_gamma,
            "capped_electronic_eV_per_K2": capped_gamma,
            "capped_electronic_cap_eV_per_K": cap,
            "dos_gamma0_eV_per_K2": gamma0,
            "dos_gamma1_eV_per_K2": gamma1,
        }

    def _magnetic_terms(self, output: dict[str, Tensor]) -> tuple[Tensor | None, Tensor | None]:
        """Magnetic entropy ln(1 + beta) (k_B) and critical temperature T* (K) of each atom, None if disabled."""

        magnetic = tstar = None
        if "magnetic" in output:
            magnetic = positive_output(output["magnetic"][:, 0], EXPERIMENTAL_MAGNETIC_SCALE)
            if "magnetic_scale" in output:
                magnetic = magnetic * torch.exp(output["magnetic_scale"][:, 0])
        if "magnetic_tstar" in output:
            tstar = torch.exp(output["magnetic_tstar"][:, 0].clamp(max=math.log(EXPERIMENTAL_TSTAR_MAX_K)))
        return magnetic, tstar

    def _zero_temperature_gibbs(self, coefficients: ThermoCoefficients, pressure_GPa: Tensor) -> Tensor:
        """Gibbs energy (eV) of each atom at T = 0 and its own pressure in query mode 3."""

        zero_pressure, arguments = self._response_arguments(coefficients, QUERY_MODE_QUANTUM_PHYSICAL)
        exact = arguments.pop("thermal_relaxation") == "exact"
        return gibbs_free_energy(
            zero_pressure,
            coefficients.equation_of_state,
            torch.zeros_like(pressure_GPa),
            pressure_GPa,
            relaxation_groups=coefficients.atom_to_graph if exact else None,
            **arguments,
        )
