"""The records returned by ``predict``: values, member statistics, intervals and validity flags."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..uncertainty import level_tag
from .query import DEFAULT_LEVEL, DEFAULT_STATISTICS

# Faraday constant: 1 eV per particle in J/mol.
J_PER_MOL_PER_EV = 96_485.332_123_310_02


@dataclass(frozen=True, slots=True)
class AtomwisePrediction:
    """Per-atom shares of G, S and V, arrays ``[atoms, nT, nP]`` over the atoms of all structures in input order.

    - ``structure_index``, ``atomic_numbers``: the structure and the element of each row, ``[atoms]``;
    - ``gibbs_residual_eV``: averages over a structure's atoms to its ``gibbs_residual_eV_per_atom``;
    - ``entropy_J_per_mol_K``: averages to the structure's entropy per atom;
    - ``volume_A3``: sums to the structure's volume;
    - ``spread``: for an ensemble, the member standard deviation by field name (the values are member means).
    """

    structure_index: np.ndarray
    atomic_numbers: np.ndarray
    gibbs_residual_eV: np.ndarray
    entropy_J_per_mol_K: np.ndarray
    volume_A3: np.ndarray
    spread: Mapping[str, np.ndarray] | None = None

    def of_structure(self, index: int) -> AtomwisePrediction:
        """The rows of structure ``index``."""

        rows = self.structure_index == index
        return AtomwisePrediction(
            structure_index=self.structure_index[rows],
            atomic_numbers=self.atomic_numbers[rows],
            gibbs_residual_eV=self.gibbs_residual_eV[rows],
            entropy_J_per_mol_K=self.entropy_J_per_mol_K[rows],
            volume_A3=self.volume_A3[rows],
            spread=(
                None
                if self.spread is None
                else {name: value[rows] for name, value in self.spread.items()}
            ),
        )


@dataclass(frozen=True, slots=True)
class ValidityFlags:
    """Where a prediction leaves the model's valid domain (True = flagged).

    Per state, ``[B, nT, nP]``:

    - ``compliance_nonnegative``: dV/dP >= 0, mechanically unstable;
    - ``volume_nonpositive``: V <= 0;
    - ``heat_capacity_negative``: C_P < 0;
    - ``no_minimum``: the free energy has no minimum in volume within the strain cap (0.3 in ln V), for either reason:
      ``minimum_on_bound``, the search ended on the cap, or ``curvature_nonpositive``, the curvature where the search
      ended is at most 0.1 % of the static curvature;
    - ``entropy_negative``: S < 0 in quantum statistics;
    - ``nonfinite``: G, V, S, C_P, B or alpha is NaN or infinite;
    - ``above_melting``: T > 1.5 T_m(P), only with ``predict(melting=True)``;
    - ``volume_runaway``: V differs from the static volume at the same pressure by more than the strain cap. V, B and
      alpha are unreliable there, G and S are not affected. This flag is advisory and is left out of ``state``.

    Per structure, ``[B]``:

    - ``low_dimensional``: a layered, chain or molecular crystal, bound by dispersion that the labels lack;
    - ``dimensionality``: the dimensionalities of its bonded components, "3D", "2D", "03D" (0D and 3D), ... or ""
      when it cannot be classified (:mod:`tips.dimensionality`);
    - ``element_reference_unsupported``: only at level "experimental" with element references, the structure has an
      element whose reference energy the training data do not determine for its bonding class (all-metal or with a
      nonmetal), so formation energies are unsupported;
    - ``outside_compound_range``: only at level "experimental", a nonmetal is more dilute around a metal than in any
      training compound of that metal (e.g. one interstitial O atom in a metal cell).

    ``melting_temperature_K`` ``[B, nP]`` is T_m(P) with ``melting=True`` (member mean for an ensemble).
    An ensemble sets a flag when any member does, and ``member_fraction`` holds the fraction of members by flag name.
    """

    compliance_nonnegative: np.ndarray
    volume_nonpositive: np.ndarray
    heat_capacity_negative: np.ndarray
    no_minimum: np.ndarray
    low_dimensional: np.ndarray
    dimensionality: np.ndarray
    member_fraction: Mapping[str, np.ndarray] | None = None
    above_melting: np.ndarray | None = None
    melting_temperature_K: np.ndarray | None = None
    element_reference_unsupported: np.ndarray | None = None
    outside_compound_range: np.ndarray | None = None
    minimum_on_bound: np.ndarray | None = None
    curvature_nonpositive: np.ndarray | None = None
    volume_runaway: np.ndarray | None = None
    entropy_negative: np.ndarray | None = None
    nonfinite: np.ndarray | None = None

    @property
    def state(self) -> np.ndarray:
        """Whether any per-state flag except the advisory ``volume_runaway`` is set, ``[B, nT, nP]``."""

        flagged = self.compliance_nonnegative | self.volume_nonpositive | self.heat_capacity_negative | self.no_minimum
        for extra in (self.minimum_on_bound, self.curvature_nonpositive, self.entropy_negative, self.nonfinite,
                      self.above_melting):
            if extra is not None:
                flagged = flagged | extra
        return flagged


# The per-state fields of ValidityFlags that the head computes, in the order of tips.model.QueryValidity.
VALIDITY_STATE_FIELDS = (
    "compliance_nonnegative",
    "volume_nonpositive",
    "heat_capacity_negative",
    "no_minimum",
    "minimum_on_bound",
    "curvature_nonpositive",
    "volume_runaway",
    "entropy_negative",
    "nonfinite",
)


@dataclass(frozen=True, slots=True)
class ThermoPrediction:
    """Predicted thermodynamics on a temperature-pressure grid.

    State fields have shape ``[B, nT, nP]`` (structures, temperatures, pressures). Properties that were not requested
    are None.

    - ``temperature_K`` ``[nT]``, ``pressure_GPa`` ``[nP]``: the grid;
    - ``atom_counts`` ``[B]``: atoms per structure;
    - ``electronic_energy_eV_per_atom`` ``[B]``: static energy of the structure from UMA;
    - ``gibbs_residual_eV_per_atom``: G minus that static energy;
    - ``gibbs_free_energy_eV_per_atom``: G;
    - ``volume_A3_per_atom``: V;
    - ``entropy_J_per_mol_K``: S, per mole of atoms;
    - ``heat_capacity_cp_J_per_mol_K``: C_P, per mole of atoms;
    - ``bulk_modulus_GPa``: isothermal bulk modulus B;
    - ``thermal_expansion_1_per_K``: volumetric thermal expansion alpha;
    - ``statistics``, ``level``: the statistics and the level of theory of the values;
    - ``atomwise``: per-atom shares (:class:`AtomwisePrediction`), with ``predict(atomwise=True)``;
    - ``validity``: :class:`ValidityFlags`, unless ``predict(validity=False)``;
    - ``element_reference_eV_per_atom`` ``[B]``: at level "experimental", the composition average of the elements'
      reference energies, NaN when an element has none. G minus this value is comparable with tabulated G - H_SER;
    - ``level_static_energy_eV_per_atom`` ``[B]``: with ``predict(level_static=True)``, the static energy of the level
      relative to UMA (zero at level "pbe"). The Gibbs residual then leaves it out: G = electronic energy + level
      static energy + residual.
    """

    temperature_K: np.ndarray
    pressure_GPa: np.ndarray
    atom_counts: np.ndarray
    electronic_energy_eV_per_atom: np.ndarray
    gibbs_residual_eV_per_atom: np.ndarray
    gibbs_free_energy_eV_per_atom: np.ndarray
    volume_A3_per_atom: np.ndarray | None
    entropy_J_per_mol_K: np.ndarray | None
    heat_capacity_cp_J_per_mol_K: np.ndarray | None
    bulk_modulus_GPa: np.ndarray | None
    thermal_expansion_1_per_K: np.ndarray | None
    statistics: str = DEFAULT_STATISTICS
    atomwise: AtomwisePrediction | None = None
    element_reference_eV_per_atom: np.ndarray | None = None
    level: str = DEFAULT_LEVEL
    validity: ValidityFlags | None = None
    level_static_energy_eV_per_atom: np.ndarray | None = None

    def totals(self) -> dict[str, np.ndarray]:
        """G (eV) and the requested V (A^3), S (eV/K) and C_P (eV/K) per cell, ``[B, nT, nP]``."""

        factor = self.atom_counts[:, None, None]
        values = {
            "gibbs_free_energy_eV": self.gibbs_free_energy_eV_per_atom * factor,
        }
        if self.volume_A3_per_atom is not None:
            values["volume_A3"] = self.volume_A3_per_atom * factor
        if self.entropy_J_per_mol_K is not None:
            values["entropy_eV_per_K"] = self.entropy_J_per_mol_K / J_PER_MOL_PER_EV * factor
        if self.heat_capacity_cp_J_per_mol_K is not None:
            values["heat_capacity_cp_eV_per_K"] = (
                self.heat_capacity_cp_J_per_mol_K / J_PER_MOL_PER_EV * factor
            )
        return values


@dataclass(frozen=True, slots=True, kw_only=True)
class EnsemblePrediction(ThermoPrediction):
    """Prediction of an ensemble. The fields of :class:`ThermoPrediction` hold the member mean.

    By field name (e.g. ``"gibbs_free_energy_eV_per_atom"``), in that field's unit:

    - ``members``: member values ``[members, B, nT, nP]`` (``element_reference_eV_per_atom``: ``[members, B]``). Take
      differences between structures per member, since member errors are correlated;
    - ``spread``: member standard deviation (ddof=1);
    - ``intervals``: calibrated bounds ``lo68``, ``hi68``, ``lo95`` and ``hi95`` (see :meth:`interval`).

    Per structure, None without a risk model:

    - ``p_dsp``: calibrated probability that the structure looks like a dynamically stabilized phase, for which the
      member spread underestimates the error;
    - ``risk_flag``: ``p_dsp`` at or above the threshold (0.1).

    With ``predict(finite_mean=True)``, by field name:

    - ``finite_members``: number of members with a finite value, over which mean and spread are taken;
    - ``few_finite_members``: whether fewer than half of the members are finite.
    """

    members: Mapping[str, np.ndarray]
    spread: Mapping[str, np.ndarray]
    intervals: Mapping[str, Mapping[str, np.ndarray]]
    p_dsp: np.ndarray | None = None
    risk_flag: np.ndarray | None = None
    finite_members: Mapping[str, np.ndarray] | None = None
    few_finite_members: Mapping[str, np.ndarray] | None = None

    def interval(self, field: str, confidence_level: float = 0.95) -> tuple[np.ndarray, np.ndarray] | None:
        """Calibrated ``(lower, upper)`` bounds of ``field``, or None where no calibrator exists.

        ``confidence_level`` is 0.68 or 0.95. Calibrated are G, V, S, C_P, B and alpha in "quantum_harmonic" statistics
        at levels "pbe" and "r2scan" and G in "classical" statistics at level "pbe". The calibration of level "r2scan"
        was done at P = 0.
        """

        bounds = self.intervals.get(field)
        tag = level_tag(confidence_level)
        if bounds is None or f"lo{tag}" not in bounds:
            return None
        return bounds[f"lo{tag}"], bounds[f"hi{tag}"]
