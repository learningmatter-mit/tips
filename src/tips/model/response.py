"""Evaluation of ThermodynamicHead at (T, P) queries: outputs, validity flags and per-atom contributions.

This module covers query modes 0-3. Queries of the experimental mode go to ``experimental_response``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from ..thermo import (
    EXACT_RELAXATION_STRAIN_CAP,
    AtomContributions,
    RelaxationRoot,
    ResponseDiagnostics,
    ThermoCoefficients,
    ThermoOutput,
    atomwise_contributions,
    atomwise_relaxation_root,
    atomwise_thermodynamic_response,
    zero_pressure_width,
)
from .constants import (
    QUERY_MODE_CLASSICAL,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM,
    QUERY_MODE_QUANTUM_PHYSICAL,
    QUERY_MODES,
)
from .diagnostics import ENTROPY_NEGATIVE_TOLERANCE, QueryValidity, _merged_diagnostics
from .layers import graph_count, structure_means

STATIC_PART, VIBRATIONAL_PART = 0, 1  # columns of AtomContributions.gibbs_parts_eV and entropy_parts_eV_per_K


def query_means(values: Tensor, query_index: Tensor, counts: Tensor) -> Tensor:
    """Means of atom rows over each query, with ``counts`` the (floating-point) number of rows of each query."""

    return values.new_zeros(counts.shape[0]).index_add_(0, query_index, values).to(counts.dtype) / counts


def merged_rows(parts: Sequence[tuple[Tensor, Sequence[Tensor]]], n_queries: int) -> list[Tensor]:
    """Join the fields of disjoint query subsets, each given with its indices."""

    fields = [value.new_zeros(n_queries) for value in parts[0][1]]
    for indices, part in parts:
        fields = [full.index_copy(0, indices, value) for full, value in zip(fields, part, strict=True)]
    return fields


def with_shares(
    parts: AtomContributions, column: int, gibbs: Tensor, entropy: Tensor | None = None
) -> AtomContributions:
    """Add an energy (eV) and entropy (eV/K) of each row to one part and to the totals."""

    def added(values: Tensor, share: Tensor) -> Tensor:
        extra = torch.zeros_like(values)
        extra[:, column] = share
        return values + extra

    parts = parts._replace(
        gibbs_residual_eV=parts.gibbs_residual_eV + gibbs.to(parts.gibbs_residual_eV.dtype),
        gibbs_parts_eV=added(parts.gibbs_parts_eV, gibbs),
    )
    if entropy is None:
        return parts
    return parts._replace(
        entropy_eV_per_K=parts.entropy_eV_per_K + entropy.to(parts.entropy_eV_per_K.dtype),
        entropy_parts_eV_per_K=added(parts.entropy_parts_eV_per_K, entropy),
    )


def relaxation_root_flags(root: RelaxationRoot) -> tuple[Tensor, Tensor, Tensor]:
    """``(no minimum, minimum on the strain cap, curvature not positive)`` of each query."""

    return ~root.valid, root.on_bound, root.curvature <= root.curvature_floor


class ResponseMixin:
    """Public methods take one-dimensional temperatures (K) and pressures (GPa).

    ``query_to_graph`` is the structure of each query (None: one query per structure, in order) and ``query_mode`` its
    mode (QUERY_MODES or QUERY_MODE_EXPERIMENTAL, None: QUERY_MODE_QUANTUM)."""

    def forward(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> ThermoOutput:
        return self._respond(coefficients, temperature_K, pressure_GPa, query_to_graph, query_mode, False)[0]

    def respond_with_diagnostics(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> tuple[ThermoOutput, ResponseDiagnostics]:
        """The outputs of ``forward`` with the diagnostics of the volume relaxation (thermo.ResponseDiagnostics)."""

        return self._respond(coefficients, temperature_K, pressure_GPa, query_to_graph, query_mode, True)

    def _respond(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None,
        query_mode: Tensor | None,
        diagnostics: bool,
    ) -> tuple[ThermoOutput, ResponseDiagnostics | None]:
        queries = self._state_queries(coefficients, temperature_K, pressure_GPa, query_to_graph)
        rows, outputs, diagnosed = [], [], []
        for indices, experimental, group in self._query_groups(query_mode, *queries):
            respond = self._experimental_response if experimental else self._mode_response
            output, part = respond(coefficients, *group, diagnostics=diagnostics)
            if indices is None:
                return output, part
            rows.append(indices)
            outputs.append(output)
            diagnosed.append(part)
        n_queries = queries[0].shape[0]
        output = ThermoOutput(*merged_rows(list(zip(rows, outputs, strict=True)), n_queries))
        merged = _merged_diagnostics(list(zip(rows, diagnosed, strict=True)), n_queries) if diagnostics else None
        return output, merged

    # Queries

    def _state_queries(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Check the queries and return them as float32 temperatures and pressures and long structure indices."""

        zero_pressure, batch = coefficients.zero_pressure, coefficients.atom_to_graph
        if temperature_K.ndim != 1 or pressure_GPa.ndim != 1:
            raise ValueError("temperature_K and pressure_GPa must be one-dimensional")
        if temperature_K.shape != pressure_GPa.shape:
            raise ValueError("temperature_K and pressure_GPa must have the same shape")
        n_atoms = zero_pressure.shape[0]
        if coefficients.equation_of_state.shape[0] != n_atoms:
            raise ValueError("coefficient groups must have the same atom count")
        if batch.shape != (n_atoms,):
            raise ValueError("atom_to_graph must have one entry per coefficient row")
        if n_atoms == 0:
            raise ValueError("at least one atom is required")
        if zero_pressure.dtype != torch.float32 or coefficients.equation_of_state.dtype != torch.float32:
            raise ValueError("model coefficients must use float32")
        n_queries = temperature_K.shape[0]
        if query_to_graph is not None:
            if query_to_graph.ndim != 1 or query_to_graph.shape[0] != n_queries:
                raise ValueError("query_to_graph must have one entry per state query")
            if query_to_graph.dtype != torch.long:
                raise ValueError("query_to_graph must use torch.long indices")
            if query_to_graph.device != zero_pressure.device:
                raise ValueError("query_to_graph and coefficients must be on the same device")
        # graph count and query index range in one host synchronization
        ranges = [batch.max()]
        if query_to_graph is not None and n_queries:
            ranges += [query_to_graph.min(), query_to_graph.max()]
        last_graph, *query_range = torch.stack(ranges).tolist()
        if query_to_graph is None:
            if n_queries != last_graph + 1:
                raise ValueError("query_to_graph is required unless there is exactly one query per structure")
            query_to_graph = torch.arange(n_queries, device=zero_pressure.device, dtype=torch.long)
        if query_range and (query_range[0] < 0 or query_range[1] > last_graph):
            raise ValueError("query_to_graph contains an out-of-range structure index")
        temperature_K = temperature_K.to(device=zero_pressure.device, dtype=torch.float32)
        pressure_GPa = pressure_GPa.to(device=zero_pressure.device, dtype=torch.float32)
        return temperature_K, pressure_GPa, query_to_graph

    def _query_groups(
        self, query_mode: Tensor | None, *queries: Tensor
    ) -> list[tuple[Tensor | None, bool, tuple[Tensor | None, ...]]]:
        """``(indices, experimental, queries)`` with the queries of the experimental mode apart from the others.

        The mode is the last query field of the other group. Without experimental queries there is one group with
        indices None."""

        rows = None
        if query_mode is not None and self.experimental is not None:
            if query_mode.shape != queries[0].shape:
                raise ValueError("query_mode must have one entry per state query")
            rows = query_mode.to(device=queries[0].device) == QUERY_MODE_EXPERIMENTAL
        if rows is None or not bool(rows.any()):
            return [(None, False, (*queries, query_mode))]
        experimental, others = torch.nonzero(rows, as_tuple=True)[0], torch.nonzero(~rows, as_tuple=True)[0]
        groups = [(experimental, True, tuple(value.index_select(0, experimental) for value in queries))]
        if others.numel():
            groups.append((others, False, tuple(value.index_select(0, others) for value in (*queries, query_mode))))
        return groups

    def _mode_groups(
        self, query_mode: Tensor | None, like: Tensor, fused: bool
    ) -> list[tuple[Tensor | None, int, Tensor | None]]:
        """``(indices, mode, fused modes)`` of the evaluations that cover queries of modes 0-3.

        With ``fused`` one evaluation covers all modes. Indices None stand for all queries."""

        if query_mode is None:
            return [(None, QUERY_MODE_QUANTUM, None)]
        if query_mode.shape != like.shape:
            raise ValueError("query_mode must have one entry per state query")
        query_mode = query_mode.to(device=like.device, dtype=torch.long)
        if fused:
            present = self._present_modes(query_mode)
            return [(None, QUERY_MODE_QUANTUM, None if present == [QUERY_MODE_QUANTUM] else query_mode)]
        modes = [int(mode) for mode in torch.unique(query_mode).tolist()]
        if modes == [QUERY_MODE_QUANTUM]:
            return [(None, QUERY_MODE_QUANTUM, None)]
        return [(torch.nonzero(query_mode == mode, as_tuple=True)[0], mode, None) for mode in modes]

    def _present_modes(self, query_mode: Tensor) -> list[int]:
        """The query modes present, each checked (one host synchronization)."""

        present = torch.stack([(query_mode == mode).any() for mode in QUERY_MODES])
        unknown = ((query_mode < 0) | (query_mode >= len(QUERY_MODES))).any()
        experimental = (query_mode == QUERY_MODE_EXPERIMENTAL).any()
        *flags, unknown, experimental = torch.cat((present, torch.stack((unknown, experimental)))).tolist()
        if experimental:
            self.mode_settings(QUERY_MODE_EXPERIMENTAL)  # names the missing adapter
        if unknown:
            raise ValueError("query_mode contains an unknown query mode")
        used = [mode for mode, flag in zip(QUERY_MODES, flags, strict=True) if flag]
        for mode in used:
            self.mode_settings(mode)
        return used

    def mode_settings(self, mode: int) -> tuple[str, bool]:
        """Statistics and anharmonic flag of a query mode. The experimental mode has those of mode 3."""

        if mode == QUERY_MODE_EXPERIMENTAL:
            if self.experimental is None:
                raise ValueError("the experimental query mode needs a model with an experimental adapter")
            mode = QUERY_MODE_QUANTUM_PHYSICAL
        quantum = "quantum_zp" if self.config.zero_point == "include" else "quantum"
        settings = {
            QUERY_MODE_QUANTUM: (quantum, False),
            QUERY_MODE_CLASSICAL: ("classical", False),
            QUERY_MODE_CLASSICAL_PHYSICAL: ("classical", True),
            QUERY_MODE_QUANTUM_PHYSICAL: (quantum, True),
        }
        if mode not in settings:
            raise ValueError(f"unknown query mode {mode}")
        statistics, anharmonic = settings[mode]
        if mode != QUERY_MODE_QUANTUM and self.config.thermal_basis != "spectral":
            raise ValueError("classical and physical query modes require the spectral basis")
        if anharmonic and not self.config.anharmonic:
            raise ValueError("physical query modes need a model built with anharmonic=True")
        return statistics, anharmonic

    # Modes 0-3

    def _response_arguments(
        self, coefficients: ThermoCoefficients, mode: int, query_mode: Tensor | None = None
    ) -> tuple[Tensor, dict[str, object]]:
        """Zero-pressure columns and keyword arguments of the atomwise response functions for a query mode.

        With ``query_mode`` they cover all modes at once: quantum statistics except on classical queries, and the
        anharmonic columns on physical queries only."""

        config = self.config
        statistics, anharmonic = self.mode_settings(mode)
        rows: dict[str, Tensor | None] = {}
        if query_mode is not None:
            anharmonic = config.anharmonic
            rows["classical"] = (query_mode == QUERY_MODE_CLASSICAL) | (query_mode == QUERY_MODE_CLASSICAL_PHYSICAL)
            if anharmonic:
                rows["anharmonic_rows"] = query_mode >= QUERY_MODE_CLASSICAL_PHYSICAL
        offset = anharmonic and config.anharmonic_offset
        coupling = anharmonic and config.anharmonic_volume_coupling
        width = zero_pressure_width(config.thermal_basis, anharmonic, offset, coupling)
        return coefficients.zero_pressure[:, :width], {
            "temperature_scale_K": config.temperature_scale_K,
            "einstein_temperature_min": config.einstein_temperature_min,
            **self._floor_arguments(),
            "thermal_basis": config.thermal_basis,
            "eos_form": config.eos_form,
            "linear_correction": config.spectral_linear_correction,
            "statistics": statistics,
            "anharmonic": anharmonic,
            "anharmonic_bound_eV": config.anharmonic_bound_eV,
            "anharmonic_offset": offset,
            "gruneisen_log_scale_bound": config.gruneisen_log_scale_bound,
            "gruneisen_negative_bound": config.gruneisen_negative_bound,
            "gruneisen_spectral_components": config.gruneisen_spectral_components,
            "thermal_relaxation": config.thermal_relaxation,
            "gruneisen_exponent_range": config.gruneisen_q_range,
            "gruneisen_compression_cap": config.gruneisen_compression_cap,
            "anharmonic_zero_point": anharmonic and config.anharmonic_zero_point,
            "anharmonic_volume_coupling": coupling,
            **rows,
            **self._anchor_arguments(coefficients),
        }

    def _level_queries(
        self, coefficients: ThermoCoefficients, pressure_GPa: Tensor, query_to_graph: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Pressures with the level's shift per structure, and the argument with its shift per atom."""

        if coefficients.pressure_shift is not None:
            shift = coefficients.pressure_shift.to(pressure_GPa.dtype)
            pressure_GPa = pressure_GPa + shift.index_select(0, query_to_graph)
        atom_shift = coefficients.atom_pressure_shift
        return pressure_GPa, {} if atom_shift is None else {"atom_pressure_offset": atom_shift}

    def _evaluate_modes(
        self,
        function: Callable[..., object],
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor,
        groups: list[tuple[Tensor | None, int, Tensor | None]],
        **options: object,
    ) -> list[object]:
        """A response function of tips.thermo for each group of ``_mode_groups``."""

        pressure_GPa, atom_shift = self._level_queries(coefficients, pressure_GPa, query_to_graph)
        results = []
        for indices, mode, fused in groups:
            queries = (temperature_K, pressure_GPa, query_to_graph)
            if indices is not None:
                queries = tuple(value.index_select(0, indices) for value in queries)
            zero_pressure, arguments = self._response_arguments(coefficients, mode, fused)
            results.append(
                function(
                    zero_pressure,
                    coefficients.equation_of_state,
                    coefficients.atom_to_graph,
                    *queries,
                    **options,
                    **arguments,
                    **atom_shift,
                )
            )
        return results

    def _mode_response(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor,
        query_mode: Tensor | None,
        diagnostics: bool,
    ) -> tuple[ThermoOutput, ResponseDiagnostics | None]:
        """Outputs of queries of modes 0-3 for the coefficients of a level (level_coefficients)."""

        fused = self.config.fused_query_modes and self.config.thermal_basis == "spectral"
        groups = self._mode_groups(query_mode, temperature_K, fused)
        results = self._evaluate_modes(
            atomwise_thermodynamic_response,
            coefficients,
            temperature_K,
            pressure_GPa,
            query_to_graph,
            groups,
            derivatives=self.config.response_derivatives,
            return_diagnostics=diagnostics,
        )
        outputs, diagnosed = zip(*results, strict=True) if diagnostics else (results, [None])
        output, merged = outputs[0], diagnosed[0]
        if groups[0][0] is not None:
            n_queries, rows = temperature_K.shape[0], [indices for indices, _, _ in groups]
            output = ThermoOutput(*merged_rows(list(zip(rows, outputs, strict=True)), n_queries))
            if diagnostics:
                merged = _merged_diagnostics(list(zip(rows, diagnosed, strict=True)), n_queries)
        if coefficients.level_offset is not None:
            gibbs, batch = output.gibbs_residual_eV_per_atom, coefficients.atom_to_graph
            offset = structure_means(coefficients.level_offset.to(gibbs.dtype), batch, graph_count(batch))
            output = output._replace(gibbs_residual_eV_per_atom=gibbs + offset.index_select(0, query_to_graph))
        return output, merged

    # Validity

    def query_validity(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> tuple[ThermoOutput, QueryValidity]:
        """The outputs of ``forward`` with their QueryValidity flags."""

        queries = (temperature_K, pressure_GPa, query_to_graph, query_mode)
        output, diagnostics = self.respond_with_diagnostics(coefficients, *queries)
        flags = (diagnostics.no_minimum, diagnostics.minimum_on_bound, diagnostics.curvature_nonpositive)
        if diagnostics.no_minimum is None:  # a relaxation other than the exact one
            flags = self.relaxation_flags(coefficients, *queries)
        no_minimum = flags[0]
        no_minimum, on_bound, nonpositive = (
            torch.zeros_like(no_minimum) if value is None else value for value in flags
        )
        volume = output.volume_A3_per_atom
        runaway = ~torch.isfinite(volume)
        reference = diagnostics.static_volume_A3_per_atom
        if reference is not None:
            cap = EXACT_RELAXATION_STRAIN_CAP
            ratio = volume.to(reference.dtype) / reference
            inside = (ratio >= math.exp(-cap)) & (ratio <= math.exp(cap))
            runaway = runaway | (torch.isfinite(reference) & ~inside)
        quantum = torch.ones_like(no_minimum)
        if query_mode is not None:
            modes = query_mode.to(device=no_minimum.device, dtype=torch.long)
            quantum = (modes != QUERY_MODE_CLASSICAL) & (modes != QUERY_MODE_CLASSICAL_PHYSICAL)
        validity = QueryValidity(
            compliance_nonnegative=diagnostics.volume_pressure_derivative_A3_per_GPa >= 0.0,
            volume_nonpositive=volume <= 0.0,
            heat_capacity_negative=output.heat_capacity_cp_eV_per_atom_K < 0.0,
            no_minimum=no_minimum,
            minimum_on_bound=on_bound,
            curvature_nonpositive=nonpositive,
            volume_runaway=runaway,
            entropy_negative=quantum & (output.entropy_eV_per_atom_K < -ENTROPY_NEGATIVE_TOLERANCE),
            nonfinite=torch.stack([~torch.isfinite(value) for value in output]).any(dim=0),
        )
        return output, validity

    def relaxation_flags(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``(no minimum, minimum on the strain cap, curvature not positive)`` of the exact volume relaxation.

        For any thermal_relaxation of the model. All False without the gruneisen form. An experimental query is flagged
        if any of the responses it combines is."""

        queries = self._state_queries(coefficients, temperature_K, pressure_GPa, query_to_graph)
        n_queries = queries[0].shape[0]
        if self.config.eos_form != "gruneisen" or self.config.thermal_basis != "spectral":
            return tuple(torch.zeros(n_queries, dtype=torch.bool, device=queries[0].device) for _ in range(3))
        parts = []
        for indices, experimental, group in self._query_groups(query_mode, *queries):
            if experimental:
                flags = self._experimental_relaxation_flags(coefficients, *group)
            else:
                flags = self._mode_relaxation_flags(coefficients, *group)
            if indices is None:
                return flags
            parts.append((indices, flags))
        return tuple(merged_rows(parts, n_queries))

    def _mode_relaxation_flags(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor,
        query_mode: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        groups = self._mode_groups(query_mode, temperature_K, self.config.fused_query_modes)
        queries = (temperature_K, pressure_GPa, query_to_graph)
        roots = self._evaluate_modes(atomwise_relaxation_root, coefficients, *queries, groups)
        flags = [relaxation_root_flags(root) for root in roots]
        if groups[0][0] is None:
            return flags[0]
        rows = [indices for indices, _, _ in groups]
        return tuple(merged_rows(list(zip(rows, flags, strict=True)), temperature_K.shape[0]))

    # Contributions

    def contributions(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> AtomContributions:
        """Per-atom shares of G, S and V, one row per atom and query, whose means are the outputs of ``forward``."""

        if self.config.eos_form != "gruneisen":
            raise ValueError("atomwise contributions need eos_form gruneisen")
        queries = self._state_queries(coefficients, temperature_K, pressure_GPa, query_to_graph)
        parts = []
        for indices, experimental, group in self._query_groups(query_mode, *queries):
            if experimental:
                part = self._experimental_contributions(coefficients, *group)
            else:
                part = self._mode_contributions(coefficients, *group)
            if indices is None:
                return part
            parts.append(part._replace(query_index=indices.index_select(0, part.query_index)))
        return AtomContributions(*(torch.cat(values) for values in zip(*parts, strict=True)))

    def _mode_contributions(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor,
        query_mode: Tensor | None,
    ) -> AtomContributions:
        """``contributions`` of queries of modes 0-3, evaluated together."""

        groups = self._mode_groups(query_mode, temperature_K, fused=True)
        queries = (temperature_K, pressure_GPa, query_to_graph)
        (parts,) = self._evaluate_modes(atomwise_contributions, coefficients, *queries, groups)
        if coefficients.level_offset is not None:
            offset = coefficients.level_offset.index_select(0, parts.atom_index).to(parts.gibbs_parts_eV.dtype)
            parts = with_shares(parts, STATIC_PART, offset)
        return parts
