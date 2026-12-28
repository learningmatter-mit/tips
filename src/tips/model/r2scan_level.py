"""The r2SCAN level of ThermodynamicHead: base coefficients changed by the raw outputs of the overlay."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..thermo import ThermoCoefficients, murnaghan_volume_and_integral
from .columns import (
    _saturated_atom_pressure,
    _saturated_pressure,
    bounded_output,
    scaled_spectrum_columns,
    shifted_eos_columns,
    spectral_log_scale,
)
from .constants import (
    EXPERIMENTAL_PRESSURE_SCALE_GPA,
    QUERY_MODE_EXPERIMENTAL,
    R2SCAN_EOS_DERIVATIVE_BOUND,
    R2SCAN_EOS_LOG_BULK_BOUND,
)
from .elements import METALLICITY_NONMETALS
from .layers import graph_count, structure_means
from .overlay import R2SCAN_COMPONENTS
from .regions import Neighborhood, pooled_extreme, sphere_means


class R2ScanLevelMixin:
    """``self.r2scan`` is the LevelOverlay, ``coefficients.r2scan`` its raw outputs."""

    # Raw outputs

    def r2scan_raw(
        self,
        features: Tensor,
        overlay_inputs: Tensor | None,
        coefficients: ThermoCoefficients,
        atomic_numbers: Tensor | None,
        pooling: Neighborhood | None = None,
    ) -> Tensor:
        """Raw overlay outputs ``[atoms, raw_width]`` from the head's ``features`` and the UMA invariants.

        First the networks, then the metal columns and the static energy. ``coefficients`` are the base's."""

        overlay = self.r2scan
        if overlay is None:
            raise ValueError("this model has no r2scan overlay")
        if overlay_inputs is None:
            raise ValueError("the r2scan overlay needs the UMA invariants (overlay_inputs)")
        raw = overlay(overlay_inputs)
        if atomic_numbers is None and any(R2SCAN_COMPONENTS[name].source == "features" for name in overlay.components):
            raise ValueError("the composition components of the r2scan overlay need atomic_numbers")
        parts = [raw]
        if "metal_composition" in overlay.columns:
            local, batch = self.config.r2scan_metal_local, coefficients.atom_to_graph
            metal = self.local_metal(coefficients) if local else self.composition_metal(atomic_numbers, batch)
            parts.append(metal.unsqueeze(1).to(raw.dtype))
        if "metal_shift" in overlay.columns:
            numbers = atomic_numbers.long().to(raw.device)
            shift = overlay.metal_element_shift.index_select(0, numbers)
            if self.config.r2scan_metal_anchor:
                shift = self.metal_anchor_blend(shift, numbers, pooling)
            parts.append(shift.unsqueeze(1).to(raw.dtype))
        raw = torch.cat(parts, dim=1)
        if self.config.r2scan_local_means:
            raw = self._sphere_columns(raw, pooling, coefficients)
        if overlay.static is not None:
            static = self.static_energy(features, overlay_inputs, coefficients, atomic_numbers, pooling=pooling)
            raw = torch.cat((raw, static.unsqueeze(1).to(raw.dtype)), dim=1)
        return raw

    @staticmethod
    def composition_metal(atomic_numbers: Tensor, batch: Tensor) -> Tensor:
        """Per atom: 1.0 if its structure has no METALLICITY_NONMETALS element, else 0.0."""

        nonmetal = torch.isin(atomic_numbers.long(), torch.tensor(METALLICITY_NONMETALS, device=atomic_numbers.device))
        zeros = torch.zeros(graph_count(batch), dtype=torch.long, device=batch.device)
        return (zeros.index_add_(0, batch, nonmetal.long()) == 0).to(torch.float32).index_select(0, batch)

    def local_metal(self, coefficients: ThermoCoefficients) -> Tensor:
        """Per atom: 1 - min(1, n) with n the soft count of METALLICITY_NONMETALS in its first shell."""

        local = coefficients.local_composition
        if local is None:
            raise ValueError("r2scan_metal_local needs local_composition, which ThermoModel.encode sets")
        mask = torch.zeros(local.shape[1], dtype=local.dtype, device=local.device)
        mask[[z for z in METALLICITY_NONMETALS if z < local.shape[1]]] = 1.0
        return 1.0 - (local @ mask).clamp(max=1.0)

    def metal_anchor_blend(self, table: Tensor, atomic_numbers: Tensor, pooling: Neighborhood | None) -> Tensor:
        """Spectral shift t + f^n (a - t) of each atom, n = r2scan_metal_anchor.

        t is its element's ``table`` value, a the element's anchor and f its element's fraction in the cutoff sphere."""

        if pooling is None:
            raise ValueError("r2scan_metal_anchor needs each atom's cutoff sphere (pooling)")
        offset = self.r2scan.metal_anchor_offset.index_select(0, atomic_numbers).to(table.dtype)
        passes, n_elements = int(self.config.r2scan_local_passes), self.config.max_atomic_number + 1
        composition = sphere_means(
            None, pooling, passes, "balanced", atomic_numbers=atomic_numbers, n_elements=n_elements
        )
        own = F.one_hot(atomic_numbers, n_elements).to(composition.dtype)
        # from the other elements' fractions, so f is exactly 1 in a pure sphere
        fraction = (1.0 - (composition * (1.0 - own)).sum(dim=1)).clamp(0.0, 1.0).to(table.dtype)
        return table + fraction.pow(self.config.r2scan_metal_anchor) * offset

    def _sphere_columns(self, raw: Tensor, pooling: Neighborhood | None, coefficients: ThermoCoefficients) -> Tensor:
        """Replace the volume, eos and metal_shift columns by means over the cutoff spheres (r2scan_local_means).

        The first eos column holds the raw value that decodes to the mean of the decoded ones. With r2scan_volume_local
        the volume column is already saturated, at the softest B0 / B' of the sphere."""

        if pooling is None:
            raise ValueError("r2scan_local_means needs each atom's cutoff sphere (pooling)")
        columns = self.r2scan.columns
        passes = int(self.config.r2scan_local_passes)

        def smooth(values: Tensor) -> Tensor:
            return sphere_means(values.unsqueeze(1), pooling, passes, "balanced").squeeze(1)

        parts = list(raw.unbind(dim=1))
        for name in ("volume", "metal_shift"):
            if name in columns:
                parts[columns[name].start] = smooth(parts[columns[name].start])
        if "eos" in columns:
            bound, start = R2SCAN_EOS_LOG_BULK_BOUND, columns["eos"].start
            limit = bound * (1.0 - 1.0e-6)
            mean = smooth(bounded_output(parts[start], 1.0, bound))
            parts[start] = bound * torch.atanh(mean.clamp(-limit, limit) / bound)
        if "volume" in columns and self.config.r2scan_volume_local:
            base = coefficients._replace(r2scan=None)
            if "eos" in columns and self.config.r2scan_eos_volume != "kept":
                shifted = coefficients._replace(r2scan=torch.stack(parts, dim=1))
                base = base._replace(equation_of_state=self.overlay_equation_of_state(shifted))
            start = columns["volume"].start
            softest = pooled_extreme(self._softness(base).to(parts[start].dtype), pooling, "amin")
            shift = _saturated_atom_pressure(EXPERIMENTAL_PRESSURE_SCALE_GPA * parts[start], softest)
            parts[start] = shift / EXPERIMENTAL_PRESSURE_SCALE_GPA
        return torch.stack(parts, dim=1)

    def static_energy(
        self,
        features: Tensor,
        invariants: Tensor,
        coefficients: ThermoCoefficients,
        atomic_numbers: Tensor | None,
        pooling: Neighborhood | None = None,
    ) -> Tensor:
        """Energy of each atom (eV) from the overlay's static adapter, plus the constant of its element."""

        adapter = self.r2scan.static
        if atomic_numbers is None:
            raise ValueError("the r2scan static component needs atomic_numbers")
        inputs = features
        if adapter.static_uma_width:
            inputs = torch.cat((features, invariants.to(features.dtype)), dim=1)
        passes, weights = adapter.local_means_passes, adapter.local_means_weights
        sphere = gap_mean = None
        if adapter.local_means:
            if pooling is None:
                raise ValueError("r2scan_static_local needs each atom's cutoff sphere (pooling)")
            sphere = sphere_means(
                None, pooling, passes, weights, atomic_numbers=atomic_numbers, n_elements=adapter.n_elements
            ).to(features.dtype)

            def gap_mean(gap: Tensor) -> Tensor:  # the atom's own gap without r2scan_static_bound_sphere
                if not self.config.r2scan_static_bound_sphere:
                    return gap
                return sphere_means(gap.unsqueeze(1), pooling, passes, weights).squeeze(1)

        raw = adapter(
            inputs,
            self._context(coefficients, local=adapter.local_rules),
            coefficients.atom_to_graph,
            atomic_numbers,
            local_composition=coefficients.local_composition,
            local_mean_composition=sphere,
        )
        energies = self._energy_terms(adapter, raw, coefficients.atom_to_graph, gap_mean)
        first, *others = energies.values()
        constant = self.r2scan.element_offset_eV.index_select(0, atomic_numbers.long())
        return sum(others, start=first) + constant.to(first.dtype)

    # The level's coefficients

    def level_coefficients(self, coefficients: ThermoCoefficients, level: str) -> ThermoCoefficients:
        """Coefficients of a level for query modes 0-3, from the encoded ones: "pbe" (unchanged) or "r2scan".

        The r2scan level has the scaled spectrum and equation of state, the pressure shift and the energy
        ``level_offset`` (static energy minus the static enthalpy of the pressure shift). Its ``r2scan`` is None, so the
        overlay cannot be applied twice."""

        if level == "pbe":
            return coefficients
        if level != "r2scan":
            raise ValueError(
                f"level {level!r} is not one of 'pbe' and 'r2scan' (the level 'experimental' is query mode "
                f"{QUERY_MODE_EXPERIMENTAL} of the encoded coefficients)"
            )
        if self.r2scan is None:
            raise ValueError("the r2scan level needs a model with an r2scan overlay")
        if coefficients.r2scan is None:
            raise ValueError("coefficients lack the r2scan overlay outputs (encode with this model; they apply once)")
        if coefficients.r2scan.shape[1] != self.r2scan.raw_width:
            raise ValueError(
                f"the r2scan overlay outputs have {coefficients.r2scan.shape[1]} columns, this overlay "
                f"{self.r2scan.raw_width} (components {list(self.r2scan.components)})"
            )
        config, columns = self.config, self.r2scan.columns
        log_scale = self._level_log_scale(coefficients)
        if "eos" in columns and config.r2scan_eos_volume != "kept":  # before the volume part, which depends on it
            coefficients = coefficients._replace(equation_of_state=self.overlay_equation_of_state(coefficients))
        pressure = offset = None
        if "volume" in columns:
            coefficients, pressure = self._level_volume(coefficients)
            offset = -self.static_enthalpy(coefficients, pressure, atom=config.r2scan_volume_local)
        if "static" in columns:
            static = coefficients.r2scan[:, columns["static"].start]
            offset = static if offset is None else static + offset.to(static.dtype)
        return coefficients._replace(
            zero_pressure=scaled_spectrum_columns(coefficients.zero_pressure, log_scale),
            r2scan=None,
            pressure_shift=None if config.r2scan_volume_local else pressure,
            atom_pressure_shift=pressure if config.r2scan_volume_local else None,
            level_offset=offset,
        )

    def _overlay_column(self, coefficients: ThermoCoefficients, name: str) -> Tensor:
        """First raw column of an overlay component."""

        if self.r2scan is None or coefficients.r2scan is None or name not in self.r2scan.columns:
            raise ValueError(f"this needs the r2scan overlay's outputs of the component {name}")
        return coefficients.r2scan[:, self.r2scan.columns[name].start]

    def _level_log_scale(self, coefficients: ThermoCoefficients) -> Tensor:
        """ln of the factor on each atom's vibrational temperatures.

        With P(metal) = m it is (1 - m) times the network's shift plus m times the shift of all-metal structures."""

        log_scale = spectral_log_scale(self._overlay_column(coefficients, "spectral"))
        if self.config.r2scan_metal_gate:
            metal = self._overlay_column(coefficients, "metal_composition")
            log_scale = log_scale * (1.0 - metal)
            if "metal_shift" in self.r2scan.columns:
                shift = self._overlay_column(coefficients, "metal_shift")
                if not self.config.r2scan_metal_local:
                    batch = coefficients.atom_to_graph
                    shift = structure_means(shift, batch).index_select(0, batch)
                log_scale = log_scale + metal * shift
        return log_scale

    def _level_volume(self, coefficients: ThermoCoefficients) -> tuple[ThermoCoefficients, Tensor]:
        """Pressure shift (GPa) of each structure, or of each atom with r2scan_volume_local.

        With r2scan_eos_volume "kept" B0 and the shift are both scaled by exp(dlnB0), which keeps the cell at P = 0."""

        config, batch = self.config, coefficients.atom_to_graph
        local = config.r2scan_volume_local
        pressure = self.overlay_atom_pressure(coefficients) if local else self.overlay_pressure(coefficients)
        if config.r2scan_eos_volume != "kept":
            return coefficients, pressure
        log_bulk = self.overlay_log_bulk(coefficients).to(pressure.dtype)
        if not local:
            log_bulk = structure_means(log_bulk, batch)
        atom_log_bulk = log_bulk if local else log_bulk.index_select(0, batch)
        eos = coefficients.equation_of_state
        eos = shifted_eos_columns(eos, atom_log_bulk.to(eos.dtype), bulk_init_offset_GPa=config.bulk_init_offset_GPa)
        return coefficients._replace(equation_of_state=eos), pressure * torch.exp(log_bulk)

    def level_static_energy(self, coefficients: ThermoCoefficients, level: str) -> Tensor | None:
        """Static energy (eV) of each atom within the ``level_offset`` of a level, from encoded coefficients.

        None for "pbe" and for an overlay without a static component."""

        if level == "pbe":
            return None
        if level != "r2scan":
            raise ValueError(f"the static energy of level {level!r} is not separated (levels 'pbe' and 'r2scan')")
        if self.r2scan is None or coefficients.r2scan is None:
            raise ValueError("the r2scan static energy needs an r2scan overlay and its encoded outputs")
        return self._overlay_column(coefficients, "static") if "static" in self.r2scan.columns else None

    @staticmethod
    def level_atom_pressure(coefficients: ThermoCoefficients) -> Tensor | None:
        """Pressure shift (GPa) of each atom at a level, None without one."""

        if coefficients.atom_pressure_shift is not None:
            return coefficients.atom_pressure_shift
        if coefficients.pressure_shift is not None:
            return coefficients.pressure_shift.index_select(0, coefficients.atom_to_graph)
        return None

    def static_enthalpy(self, coefficients: ThermoCoefficients, pressure_GPa: Tensor, atom: bool = False) -> Tensor:
        """``int_0^p V dP`` (eV) of each atom at the pressure of its structure, or its own with ``atom``."""

        volume0, bulk0, derivative = self._murnaghan(coefficients)
        pressure = pressure_GPa if atom else pressure_GPa.index_select(0, coefficients.atom_to_graph)
        return murnaghan_volume_and_integral(volume0, bulk0, derivative, pressure.to(volume0.dtype))[0]

    # Decoded components

    def overlay_log_bulk(self, coefficients: ThermoCoefficients) -> Tensor:
        """dlnB0 of each atom."""

        column = self._overlay_column(coefficients, "eos").to(coefficients.equation_of_state.dtype)
        return bounded_output(column, 1.0, R2SCAN_EOS_LOG_BULK_BOUND)

    def overlay_equation_of_state(self, coefficients: ThermoCoefficients) -> Tensor:
        """Equation-of-state columns with the changes of ln B0 and B'."""

        eos = coefficients.equation_of_state
        raw = coefficients.r2scan[:, self.r2scan.columns["eos"]].to(eos.dtype)
        log_bulk = bounded_output(raw[:, 0], 1.0, R2SCAN_EOS_LOG_BULK_BOUND)
        derivative = bounded_output(raw[:, 1], 1.0, R2SCAN_EOS_DERIVATIVE_BOUND)
        return shifted_eos_columns(eos, log_bulk, derivative, bulk_init_offset_GPa=self.config.bulk_init_offset_GPa)

    def overlay_pressure(self, coefficients: ThermoCoefficients) -> Tensor:
        """Pressure shift (GPa) of each structure: the mean output, saturated at the softest atom's B0 / B'."""

        batch, n_graphs = coefficients.atom_to_graph, graph_count(coefficients.atom_to_graph)
        _, bulk0, derivative = self._murnaghan(coefficients)
        column = self._overlay_column(coefficients, "volume").to(coefficients.zero_pressure.dtype)
        requested = structure_means(EXPERIMENTAL_PRESSURE_SCALE_GPA * column, batch, n_graphs)
        return _saturated_pressure(requested, bulk0 / derivative, batch, n_graphs)

    def overlay_atom_pressure(self, coefficients: ThermoCoefficients) -> Tensor:
        """Pressure shift (GPa) of each atom, saturated at its own B0 / B' (by _sphere_columns with local means)."""

        column = self._overlay_column(coefficients, "volume").to(coefficients.zero_pressure.dtype)
        if self.config.r2scan_local_means:
            return EXPERIMENTAL_PRESSURE_SCALE_GPA * column
        _, bulk0, derivative = self._murnaghan(coefficients)
        return _saturated_atom_pressure(EXPERIMENTAL_PRESSURE_SCALE_GPA * column, bulk0 / derivative)
