"""Units, the coefficient record the network emits, and the layout of its zero-pressure columns."""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor

BOLTZMANN_EV_PER_K = 8.617_333_262_145e-5
GPA_A3_TO_EV = 0.006_241_509_074_460_763

# Temperature dependence of the zero-pressure Gibbs energy (tips.thermo.spectrum).
THERMAL_BASES = ("polynomial", "spectral")

# Zero-pressure columns of the spectral basis: raw Debye and two Einstein temperatures (0-2), three mixture logits
# (3-5), and the corrections c1 and c2 (6, 7).  The optional anharmonic columns follow (tips.thermo.anharmonic):
# a2 and a3 (8, 9), a0 (10), and the volume exponent k, always last.
SPECTRAL_ZERO_PRESSURE_COLUMNS = 8
ANHARMONIC_COLUMNS = 2
ANHARMONIC_OFFSET_COLUMN = 10


class ThermoCoefficients(NamedTuple):
    """Coefficients of a batch of structures, independent of temperature and pressure; ``[atoms]`` unless noted.

    The fields after ``reference_volume`` are None unless the option of ModelConfig named beside them is set.
    """

    zero_pressure: Tensor  # [atoms, zero_pressure_width]
    # [atoms, 9]: three columns each for V0, B0 and B'.  The gruneisen form reads columns 7, 8, 2 and 5 as the
    # Grueneisen parameter, its volume exponent and the offsets of its spectral components.
    equation_of_state: Tensor
    atom_to_graph: Tensor  # int64 index of each atom's structure
    reference_volume: Tensor | None = None  # A^3, anchors V0
    # [structures]: logit of the instability gate, already applied to the offset a0 (instability_gate).
    instability_logit: Tensor | None = None
    # [atoms, outputs]: raw outputs of the experimental adapter (experimental_*) and of the r2SCAN overlay
    # (r2scan_overlay).
    experimental: Tensor | None = None
    r2scan: Tensor | None = None
    # Set by ThermodynamicHead.level_coefficients.  A level is evaluated at P + pressure_shift ([structures], GPa) and
    # adds the atom mean of level_offset (eV).
    pressure_shift: Tensor | None = None
    level_offset: Tensor | None = None
    # Adapter inputs from each atom's surroundings (experimental_local_rules), replacing the structure's values:
    # soft element counts over the atom and its first shell ([atoms, elements]), the instability logit of the pooled
    # trunk states, and the smallest B0 / B' (GPa) in the shell, which bounds the atom's pressure shift.
    local_composition: Tensor | None = None
    local_instability_logit: Tensor | None = None
    local_softness: Tensor | None = None
    # Weighted means over each atom's cutoff sphere (experimental_local_means): element fractions [atoms, elements]
    # and the adapter's shared inputs [atoms, head width + context width].
    local_mean_composition: Tensor | None = None
    local_mean_inputs: Tensor | None = None
    # GPa, in place of pressure_shift where a level's volume part is per atom (r2scan_volume_local).
    atom_pressure_shift: Tensor | None = None
    # int64 lattice type, 1 + the index in tips.model.ELEMENT_STRUCTURE_TYPES (experimental_magnetic_tstar_inputs).
    atom_lattice: Tensor | None = None


def zero_pressure_width(
    thermal_basis: str,
    anharmonic: bool = False,
    anharmonic_offset: bool = False,
    anharmonic_volume_coupling: bool = False,
) -> int:
    """Number of zero-pressure columns per atom."""

    if thermal_basis not in THERMAL_BASES:
        raise ValueError(f"thermal_basis must be one of {THERMAL_BASES}, got {thermal_basis!r}")
    if anharmonic and thermal_basis != "spectral":
        raise ValueError("anharmonic terms require the spectral basis")
    if anharmonic_offset and not anharmonic:
        raise ValueError("the anharmonic offset needs the anharmonic terms")
    if anharmonic_volume_coupling and not anharmonic:
        raise ValueError("the anharmonic volume coupling needs the anharmonic terms")
    if thermal_basis != "spectral":
        return 5
    return (
        SPECTRAL_ZERO_PRESSURE_COLUMNS
        + (ANHARMONIC_COLUMNS if anharmonic else 0)
        + (1 if anharmonic_offset else 0)
        + (1 if anharmonic_volume_coupling else 0)
    )
