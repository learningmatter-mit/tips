"""Einstein-crystal reference, center-of-mass correction, and switching work (eV, angstrom, amu, K)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .fl_config import _finite_float, _positive_float

BOLTZMANN_EV_K = 8.617333262145e-5
HBAR_EV_S = 6.582119569e-16
EV_PER_ANGSTROM2_TO_N_PER_M = 16.02176634
AMU_KG = 1.66053906660e-27
GPA_ANGSTROM3_TO_EV = 0.006241509074


@dataclass(frozen=True)
class SwitchingEstimate:
    """Free energy and dissipation of one forward and backward switching pair."""

    forward_work_eV: float
    backward_work_eV: float
    delta_free_energy_eV: float
    dissipation_eV: float


def _numeric_array(values: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional sequence")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def switching_free_energy(forward_work_eV: float, backward_work_eV: float) -> SwitchingEstimate:
    """Combine signed switching works: dF = (Wf - Wb) / 2, dissipation = (Wf + Wb) / 2."""

    forward = _finite_float(forward_work_eV, "forward_work_eV")
    backward = _finite_float(backward_work_eV, "backward_work_eV")
    return SwitchingEstimate(
        forward_work_eV=forward,
        backward_work_eV=backward,
        delta_free_energy_eV=0.5 * (forward - backward),
        dissipation_eV=0.5 * (forward + backward),
    )


def _oscillators(spring_constants_eV_A2: Sequence[float], masses_amu: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Check and return one positive spring constant and mass per atom."""

    springs = _numeric_array(spring_constants_eV_A2, "spring_constants_eV_A2")
    masses = _numeric_array(masses_amu, "masses_amu")
    if springs.shape != masses.shape or np.any(springs <= 0.0) or np.any(masses <= 0.0):
        raise ValueError("spring constants and masses must be positive and have identical shapes")
    return springs, masses


def einstein_free_energy(
    temperature_K: float,
    spring_constants_eV_A2: Sequence[float],
    masses_amu: Sequence[float],
) -> float:
    """Classical Helmholtz free energy of an Einstein crystal, 3 kT sum ln(hbar omega_i / kT)."""

    temperature = _positive_float(temperature_K, "temperature_K")
    springs, masses = _oscillators(spring_constants_eV_A2, masses_amu)
    omega_s = np.sqrt(springs * EV_PER_ANGSTROM2_TO_N_PER_M / (masses * AMU_KG))
    kbt = BOLTZMANN_EV_K * temperature
    return float(3.0 * kbt * np.log(HBAR_EV_S * omega_s / kbt).sum())


def center_of_mass_correction(
    temperature_K: float,
    primitive_cell_volume_A3: float,
    spring_constants_eV_A2: Sequence[float],
    masses_amu: Sequence[float],
) -> float:
    """Free energy of releasing the fixed center of mass, -kT ln[V (2 pi s^2)^(-3/2)].

    ``s^2 = kT sum_i mu_i^2 / k_i`` with mass fractions ``mu_i``, and V is the primitive cell volume.
    """

    temperature = _positive_float(temperature_K, "temperature_K")
    volume = _positive_float(primitive_cell_volume_A3, "primitive_cell_volume_A3")
    springs, masses = _oscillators(spring_constants_eV_A2, masses_amu)
    mass_fractions = masses / masses.sum()
    variance_A2 = BOLTZMANN_EV_K * temperature * np.sum(mass_fractions**2 / springs)
    dimensionless = volume * (2.0 * math.pi * variance_A2) ** (-1.5)
    if not math.isfinite(dimensionless) or dimensionless <= 0.0:
        raise ValueError("center-of-mass correction has a nonpositive or nonfinite argument")
    return float(-BOLTZMANN_EV_K * temperature * math.log(dimensionless))


def spring_constants_from_msd(temperature_K: float, msd_by_type_A2: Mapping[str, float]) -> dict[str, float]:
    """Isotropic spring constants k = 3 kT / <|dr|^2> of each spring type."""

    temperature = _positive_float(temperature_K, "temperature_K")
    if not msd_by_type_A2:
        raise ValueError("msd_by_type_A2 must not be empty")
    springs: dict[str, float] = {}
    for label, value in msd_by_type_A2.items():
        msd = _positive_float(value, f"msd_by_type_A2.{label}")
        springs[str(label)] = 3.0 * BOLTZMANN_EV_K * temperature / msd
    return springs


def _sample_statistics(values: Sequence[float]) -> dict[str, float | int]:
    array = _numeric_array(values, "values")
    mean = float(array.mean())
    standard_deviation = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "count": len(array),
        "mean": mean,
        "sample_standard_deviation": standard_deviation,
        "standard_error": standard_deviation / math.sqrt(len(array)),
    }
