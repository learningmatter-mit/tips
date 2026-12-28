"""Analytic thermodynamic head: atomwise coefficients from the trunk's scalars, and the responses computed from them.

This module has the networks and the encoding. The mixins hold the r2SCAN level (``r2scan_level``), the experimental
corrections (``experimental_terms``) and the evaluation of states (``response``, ``experimental_response``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..thermo import (
    ANHARMONIC_OFFSET_COLUMN,
    ANHARMONIC_VOLUME_EXPONENT_BOUND,
    ColdEquationOfState,
    SpectralMoments,
    StaticIsotherm,
    ThermoCoefficients,
    anharmonic_offset_eV,
    anharmonic_volume_exponent,
    atomwise_cold_equation_of_state,
    atomwise_spectral_moments,
    atomwise_static_isotherm,
    gruneisen_parameters,
    static_parameters,
    zero_pressure_width,
)
from .adapter import ExperimentalAdapter
from .columns import MASS_PRIOR_REFERENCE_U, NONPOSITIVE_OFFSET_RAW_SHIFT
from .config import ModelConfig
from .experimental_response import ExperimentalResponseMixin
from .experimental_terms import ExperimentalTermsMixin
from .inputs import uma_invariant_count
from .layers import graph_count, replaced_columns, structure_means, zero_output_mlp
from .overlay import LevelOverlay
from .painn import LatentState
from .r2scan_level import R2ScanLevelMixin
from .regions import (
    Neighborhood,
    neighborhood_composition,
    pooled_extreme,
    pooled_means,
    sphere_means,
)
from .response import ResponseMixin


class AnalyticCoefficientHead(nn.Module):
    """MLP with ``hidden_layers`` hidden SiLU layers of width ``hidden_dim`` and no output bias."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, hidden_layers: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.network = nn.Sequential(*layers, nn.Linear(hidden_dim, output_dim, bias=False))

    def forward(self, scalar: Tensor) -> Tensor:
        return self.network(scalar)


class ThermodynamicHead(
    R2ScanLevelMixin, ExperimentalTermsMixin, ExperimentalResponseMixin, ResponseMixin, nn.Module
):
    """Map invariant atom features to analytic coefficients, and coefficients to thermodynamic functions."""

    # Set by ForcedInstabilityGate: replaces the instability gate of every atom. Not saved.
    forced_instability_gate: float | None = None

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        config = ModelConfig() if config is None else config
        self.config = config
        hidden = config.hidden_dim
        uma_width = uma_invariant_count(config) * config.embedding_dim

        # The creation order of the networks fixes their random initialization.
        self.n_zero_pressure = zero_pressure_width(
            config.thermal_basis, config.anharmonic, config.anharmonic_offset, config.anharmonic_volume_coupling
        )
        # raw shift of the volume exponent k that makes it start at anharmonic_volume_exponent_init
        bound = ANHARMONIC_VOLUME_EXPONENT_BOUND
        self.volume_exponent_shift = bound * math.atanh(config.anharmonic_volume_exponent_init / bound)
        self.zero_pressure_head = AnalyticCoefficientHead(hidden, hidden, self.n_zero_pressure)
        # V0, B0 and B', each constant, linear and quadratic in T. gamma and q use columns 7 and 8.
        self.equation_of_state_head = AnalyticCoefficientHead(hidden, hidden, 9)
        with torch.no_grad():
            final = self.equation_of_state_head.network[-1].weight
            for row in (2, 5, 8):  # quadratic in T
                final[row].zero_()
            if config.volume_anchor == "reference":  # start at the reference volume
                final[0].zero_()
            final = self.zero_pressure_head.network[-1].weight
            if config.anharmonic_offset:
                final[ANHARMONIC_OFFSET_COLUMN].zero_()
            if config.anharmonic_volume_coupling:
                final[-1].zero_()
        if config.mass_prior:
            from ase.data import atomic_masses

            masses = torch.as_tensor(atomic_masses[: config.max_atomic_number + 1], dtype=torch.float32)
            shift = torch.zeros(config.max_atomic_number + 1, self.n_zero_pressure)
            shift[:, :3] = -0.5 * torch.log(masses / MASS_PRIOR_REFERENCE_U).unsqueeze(1)  # vibrational temperatures
            self.register_buffer("mass_shift", shift, persistent=False)
        if config.instability_gate != "none":
            self.instability_gate_head = zero_output_mlp(2 * hidden, hidden, 1, 1)
        self.experimental: ExperimentalAdapter | None = None
        if config.has_experimental_adapter:
            self.experimental = ExperimentalAdapter(config, hidden)
        self.thermal_uma_width = 0
        self.thermal_uma_outputs = 0
        if config.thermal_uma_features:
            self.thermal_uma_width = uma_width
            all_columns = config.thermal_uma_columns == "all"
            self.thermal_uma_outputs = (
                self.n_zero_pressure if all_columns else zero_pressure_width(config.thermal_basis)
            )
            self.thermal_uma_head = AnalyticCoefficientHead(
                hidden + uma_width, hidden, self.thermal_uma_outputs, config.thermal_uma_layers
            )
            with torch.no_grad():
                self.thermal_uma_head.network[-1].weight.zero_()
            self.register_buffer("thermal_uma_mean", torch.zeros(uma_width))  # standardization, set by the trainer
            self.register_buffer("thermal_uma_std", torch.ones(uma_width))
        self.r2scan: LevelOverlay | None = None
        if config.r2scan_overlay:
            self.r2scan = LevelOverlay(config, hidden)

    # Encoding

    def coefficients(
        self,
        state: LatentState,
        batch: Tensor,
        reference_volume_A3: Tensor | None = None,
        atomic_numbers: Tensor | None = None,
        static_inputs: Tensor | None = None,
        thermal_inputs: Tensor | None = None,
        overlay_inputs: Tensor | None = None,
        neighborhood: Neighborhood | None = None,
        pooling: Neighborhood | None = None,
        local_means: tuple[int, str] | None = None,
        atom_lattice: Tensor | None = None,
    ) -> ThermoCoefficients:
        """Coefficients of the base level "pbe", with the raw outputs of the r2SCAN overlay and experimental adapter.

        ``static_inputs``, ``thermal_inputs`` and ``overlay_inputs`` are the UMA invariants for the adapter,
        thermal_uma_features and the overlay. ``neighborhood`` (first shell), ``pooling`` (cutoff sphere),
        ``local_means`` (passes and weights of the adapter's sphere means) and ``atom_lattice`` come from
        encode_regions, for this model or for an adapter that is still to be fitted."""

        config = self.config
        features = state.scalar
        zero_pressure = self._raw_zero_pressure(features, atomic_numbers, thermal_inputs)
        gate_logit = None
        if config.anharmonic_offset_sign == "nonpositive":
            zero_pressure, gate_logit = self._nonpositive_offset(zero_pressure, features, batch, pooling)
        equation_of_state = self.equation_of_state_head(features)
        coefficients = ThermoCoefficients(
            zero_pressure, equation_of_state, batch, reference_volume_A3, gate_logit, atom_lattice=atom_lattice
        )
        if neighborhood is not None:
            if atomic_numbers is None:
                raise ValueError("the neighborhood inputs need atomic_numbers")
            composition = neighborhood_composition(neighborhood, atomic_numbers, config.max_atomic_number + 1)
            logit = self.local_instability_logit(features, pooling)
            coefficients = coefficients._replace(local_composition=composition, local_instability_logit=logit)
        if self.r2scan is not None:
            raw = self.r2scan_raw(features, overlay_inputs, coefficients, atomic_numbers, pooling=pooling)
            coefficients = coefficients._replace(r2scan=raw)
        if neighborhood is not None:
            softness = self.local_softness(coefficients, neighborhood)
            coefficients = coefficients._replace(local_softness=softness)
            if local_means is not None:
                composition, inputs = self.local_mean_inputs(
                    features, coefficients, atomic_numbers, pooling, *local_means
                )
                coefficients = coefficients._replace(local_mean_composition=composition, local_mean_inputs=inputs)
        if self.experimental is not None and self.experimental.n_outputs:
            inputs = self.experimental_features(features, static_inputs)
            coefficients = coefficients._replace(
                experimental=self.experimental_raw(inputs, coefficients, atomic_numbers)
            )
        return coefficients

    def _raw_zero_pressure(
        self, features: Tensor, atomic_numbers: Tensor | None, thermal_inputs: Tensor | None
    ) -> Tensor:
        columns = self.zero_pressure_head(features)
        if self.thermal_uma_outputs:
            corrected = slice(0, self.thermal_uma_outputs)
            correction = self.thermal_uma_correction(features, thermal_inputs)
            columns = replaced_columns(columns, corrected, columns[:, corrected] + correction)
        if self.config.mass_prior:
            if atomic_numbers is None:
                raise ValueError("mass_prior needs atomic_numbers")
            columns = columns + self.mass_shift.index_select(0, atomic_numbers).to(columns.dtype)
        if self.volume_exponent_shift != 0.0:
            columns = torch.cat((columns[:, :-1], columns[:, -1:] + self.volume_exponent_shift), dim=1)
        return columns

    def thermal_uma_correction(self, features: Tensor, invariants: Tensor | None) -> Tensor:
        """``[atoms, thermal_uma_outputs]`` added to the first zero-pressure columns (thermal_uma_features)."""

        if invariants is None:
            raise ValueError("thermal_uma_features needs the UMA invariants (thermal_inputs)")
        if invariants.shape[1] != self.thermal_uma_width:
            raise ValueError(
                f"thermal_uma_features needs {self.thermal_uma_width} invariant columns, got {invariants.shape[1]}"
            )
        dtype = features.dtype
        inputs = (invariants.to(dtype) - self.thermal_uma_mean.to(dtype)) / self.thermal_uma_std.to(dtype)
        return self.thermal_uma_head(torch.cat((features, inputs), dim=1))

    # Anharmonic offset and instability gate

    def _nonpositive_offset(
        self, zero_pressure: Tensor, scalar: Tensor, batch: Tensor, pooling: Neighborhood | None
    ) -> tuple[Tensor, Tensor | None]:
        """Set the offset column to ``-gate * softplus(output + shift)``. Returns the columns and the gate logits."""

        column = ANHARMONIC_OFFSET_COLUMN
        offset = -F.softplus(zero_pressure[:, column] + NONPOSITIVE_OFFSET_RAW_SHIFT)
        logit = None
        if self.config.instability_gate != "none":
            logit = self.instability_logit(scalar, batch)
            if self.config.instability_gate_local:
                if pooling is None:
                    raise ValueError("instability_gate_local needs each atom's cutoff sphere (pooling)")
                gate = torch.sigmoid(self.local_instability_logit(scalar, pooling))
            else:
                gate = torch.sigmoid(logit).index_select(0, batch)
            if self.config.instability_gate_detach:
                gate = gate.detach()
            if self.forced_instability_gate is not None:
                gate = torch.full_like(gate, self.forced_instability_gate)
            offset = gate * offset
        return replaced_columns(zero_pressure, slice(column, column + 1), offset.unsqueeze(1)), logit

    def instability_logit(self, scalar: Tensor, batch: Tensor) -> Tensor:
        """Instability logit of each structure, from the mean and maximum of its atoms' states."""

        shape = (graph_count(batch), scalar.shape[1])
        index = batch.unsqueeze(1).expand(-1, scalar.shape[1])
        maxima = scalar.new_full(shape, -torch.inf).scatter_reduce(0, index, scalar, reduce="amax")
        pooled = torch.cat((structure_means(scalar, batch, shape[0]), maxima), dim=1)
        return self.instability_gate_head(pooled).squeeze(1)

    def local_instability_logit(self, scalar: Tensor, neighborhood: Neighborhood) -> Tensor | None:
        """Instability logit of each atom's neighborhood: the gate network with the pooling restricted to it."""

        if self.config.instability_gate == "none":
            return None
        neighbors = scalar.index_select(0, neighborhood.sender)
        means = pooled_means(scalar, neighborhood, neighbors)
        maxima = pooled_extreme(scalar, neighborhood, "amax", neighbors)
        return self.instability_gate_head(torch.cat((means, maxima), dim=1)).squeeze(1)

    # Inputs of the experimental adapter from each atom's neighborhood

    def local_softness(self, coefficients: ThermoCoefficients, neighborhood: Neighborhood) -> Tensor:
        """Softest B0 / B' (GPa) in each atom's first shell, the bound of negative pressure shifts."""

        return pooled_extreme(self._softness(coefficients), neighborhood, "amin")

    def local_mean_inputs(
        self,
        features: Tensor,
        coefficients: ThermoCoefficients,
        atomic_numbers: Tensor,
        pooling: Neighborhood,
        passes: int,
        weights: str,
    ) -> tuple[Tensor, Tensor]:
        """Means over each atom's cutoff sphere for experimental_local_means, by regions.sphere_means.

        Returns the element fractions ``[atoms, elements]`` and the means of the shared adapter inputs, the
        layer-normalized ``features`` and the context."""

        if atomic_numbers is None:
            raise ValueError("experimental_local_means needs atomic_numbers")
        context = self._context(self._experimental_base(coefficients), local=True)
        shared = torch.cat((F.layer_norm(features, (features.shape[1],)), context.to(features.dtype)), dim=1)
        n_elements = self.config.max_atomic_number + 1
        composition = sphere_means(
            None, pooling, passes, weights, atomic_numbers=atomic_numbers, n_elements=n_elements
        )
        return composition.to(features.dtype), sphere_means(shared, pooling, passes, weights)

    # Decoded coefficients

    def _murnaghan(self, coefficients: ThermoCoefficients) -> tuple[Tensor, Tensor, Tensor]:
        """Static V0 (A^3), B0 (GPa) and B' of each atom."""

        return static_parameters(
            coefficients.equation_of_state, **self._floor_arguments(), **self._anchor_arguments(coefficients)
        )

    def _softness(self, coefficients: ThermoCoefficients) -> Tensor:
        """B0 / B' (GPa) of each atom at the level the experimental adapter corrects.

        The Murnaghan isotherm ends at P = -B0 / B'."""

        if coefficients.r2scan is not None:
            coefficients = self._experimental_base(coefficients)
        _, bulk0, derivative = self._murnaghan(coefficients)
        return bulk0 / derivative

    def _floor_arguments(self) -> dict[str, float]:
        config = self.config
        return {
            "volume_floor_A3": config.volume_floor_A3,
            "bulk_floor_GPa": config.bulk_floor_GPa,
            "bulk_init_offset_GPa": config.bulk_init_offset_GPa,
            "pressure_derivative_floor": config.pressure_derivative_floor,
        }

    def _anchor_arguments(self, coefficients: ThermoCoefficients) -> dict[str, object]:
        if self.config.volume_anchor == "none":
            return {}
        if coefficients.reference_volume is None:
            raise ValueError("volume_anchor 'reference' needs per-atom reference volumes")
        return {
            "reference_volume_A3": coefficients.reference_volume,
            "anchor_log_volume_bound": self.config.anchor_log_volume_bound,
        }

    def anharmonic_offset_eV(self, coefficients: ThermoCoefficients) -> Tensor:
        """Anharmonic offset a0 (eV) of each atom in the physical query modes (2 and 3)."""

        if not self.config.anharmonic_offset:
            raise ValueError("this model has no anharmonic offset")
        return anharmonic_offset_eV(coefficients.zero_pressure[:, ANHARMONIC_OFFSET_COLUMN])

    def anharmonic_volume_exponent(self, coefficients: ThermoCoefficients) -> Tensor:
        """Volume exponent k of each atom's anharmonic terms."""

        if not self.config.anharmonic_volume_coupling:
            raise ValueError("this model has no anharmonic volume coupling")
        return anharmonic_volume_exponent(coefficients.zero_pressure[:, -1])

    def gruneisen_parameters(self, coefficients: ThermoCoefficients) -> Tensor:
        """Grueneisen parameters at V0: ``[atoms]``, or ``[atoms, 3]`` with gruneisen_spectral_components."""

        config = self.config
        if config.eos_form != "gruneisen":
            raise ValueError("Grueneisen parameters need eos_form gruneisen")
        return gruneisen_parameters(
            coefficients.equation_of_state, config.gruneisen_negative_bound, config.gruneisen_spectral_components
        )

    def cold_equation_of_state(self, coefficients: ThermoCoefficients) -> ColdEquationOfState:
        """V0, B0 and B' of each structure at zero temperature and pressure."""

        return atomwise_cold_equation_of_state(
            coefficients.equation_of_state,
            coefficients.atom_to_graph,
            **self._floor_arguments(),
            **self._anchor_arguments(coefficients),
        )

    def static_isotherm(
        self, coefficients: ThermoCoefficients, pressure_GPa: Tensor, node_to_graph: Tensor
    ) -> StaticIsotherm:
        """Static enthalpy ``int_0^P V dP`` and volume per atom of structure ``node_to_graph`` at each pressure."""

        device = coefficients.equation_of_state.device
        return atomwise_static_isotherm(
            coefficients.equation_of_state,
            coefficients.atom_to_graph,
            pressure_GPa.to(device=device, dtype=torch.float32),
            node_to_graph.to(device=device),
            **self._floor_arguments(),
            **self._anchor_arguments(coefficients),
        )

    def spectral_moments(
        self,
        coefficients: ThermoCoefficients,
        pressure_GPa: Tensor,
        node_to_graph: Tensor,
        temperatures_K: tuple[float, ...] = (),
    ) -> SpectralMoments:
        """Moments of the harmonic spectrum of structure ``node_to_graph`` at each static pressure.

        With ``temperatures_K`` also the harmonic entropies there."""

        config = self.config
        if config.thermal_basis != "spectral" or config.eos_form != "gruneisen":
            raise ValueError("spectral moments need the spectral basis and the gruneisen form")
        device = coefficients.equation_of_state.device
        return atomwise_spectral_moments(
            coefficients.zero_pressure,
            coefficients.equation_of_state,
            coefficients.atom_to_graph,
            pressure_GPa.to(device=device),
            node_to_graph.to(device=device),
            tuple(float(value) for value in temperatures_K),
            temperature_scale_K=config.temperature_scale_K,
            einstein_temperature_min=config.einstein_temperature_min,
            log_scale_bound=config.gruneisen_log_scale_bound,
            negative_bound=config.gruneisen_negative_bound,
            spectral_components=config.gruneisen_spectral_components,
            exponent_range=config.gruneisen_q_range,
            compression_cap=config.gruneisen_compression_cap,
            **self._floor_arguments(),
            **self._anchor_arguments(coefficients),
        )
