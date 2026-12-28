"""Switching schedule, protocol work, free-energy estimates and their convergence tests."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from .common import _finite, _positive, _positive_int

GPA_ANGSTROM3_TO_EV = 0.006241509074
BOLTZMANN_EV_K = 8.617333262145e-5
HBAR_EV_S = 6.582119569e-16
EV_PER_ANGSTROM2_TO_N_PER_M = 16.02176634
AMU_KG = 1.66053906660e-27


def polynomial_lambda(progress: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
    """Ninth-order smoothstep, with four vanishing derivatives at both ends."""

    values = np.asarray(progress, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("schedule progress must be finite and in [0, 1]")
    result = values**5 * (
        70.0 * values**4 - 315.0 * values**3 + 540.0 * values**2 - 420.0 * values + 126.0
    )
    result = np.clip(result, 0.0, 1.0)
    if values.ndim == 0:
        return float(result)
    return result


def switching_schedule(
    steps: int, direction: Literal["forward", "reverse"] = "forward"
) -> np.ndarray:
    """Return ``steps + 1`` lambda values including both endpoints."""

    count = _positive_int(steps, "steps")
    schedule = np.asarray(polynomial_lambda(np.linspace(0.0, 1.0, count + 1)))
    schedule[0], schedule[-1] = 0.0, 1.0
    if direction == "forward":
        return schedule
    if direction == "reverse":
        return schedule[::-1].copy()
    raise ValueError("direction must be 'forward' or 'reverse'")


def switching_steps(switching_ps: float, timestep_fs: float) -> int:
    duration = _positive(switching_ps, "switching_ps")
    timestep = _positive(timestep_fs, "timestep_fs")
    exact = duration * 1000.0 / timestep
    steps = round(exact)
    if steps <= 0 or not math.isclose(exact, steps, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError("switching time must be an integer number of timesteps")
    return steps


def signed_protocol_work(
    lambdas: Sequence[float] | np.ndarray,
    energy_gaps_eV: Sequence[float] | np.ndarray,
) -> float:
    """Work of discrete lambda jumps, ``W = sum_i (lambda[i+1] - lambda[i]) gap[i]``.

    ``energy_gaps_eV[i]`` is ``U_B(x_i) - U_A(x_i)`` just before jump ``i``. A decreasing lambda
    path gives the work of the B-to-A process.
    """

    lam = np.asarray(lambdas, dtype=np.float64)
    gaps = np.asarray(energy_gaps_eV, dtype=np.float64)
    if lam.ndim != 1 or gaps.ndim != 1 or lam.size != gaps.size + 1:
        raise ValueError("lambdas must contain exactly one more value than energy_gaps_eV")
    if not np.all(np.isfinite(lam)) or not np.all(np.isfinite(gaps)):
        raise ValueError("work inputs must be finite")
    differences = np.diff(lam)
    if not (np.all(differences >= 0.0) or np.all(differences <= 0.0)):
        raise ValueError("lambda path must be monotonic")
    return float(np.dot(differences, gaps))


def bidirectional_estimate(forward_work_eV: float, reverse_work_eV: float) -> dict[str, float]:
    """Free-energy difference ``(W_f - W_r)/2`` and mean dissipated work ``(W_f + W_r)/2``.

    ``W_f`` is the work of A to B and ``W_r`` the work of B to A, each with the sign of its own process.
    """

    forward = _finite(forward_work_eV, "forward_work_eV")
    reverse = _finite(reverse_work_eV, "reverse_work_eV")
    delta = 0.5 * (forward - reverse)
    dissipation = 0.5 * (forward + reverse)
    return {
        "forward_work_eV": forward,
        "reverse_work_eV": reverse,
        "reverse_work_oriented_A_to_B_eV": -reverse,
        "delta_free_energy_A_to_B_eV": delta,
        "mean_dissipation_eV": dissipation,
        "forward_dissipation_eV": forward - delta,
        "reverse_dissipation_eV": reverse + delta,
        "hysteresis_eV": forward + reverse,
    }


def sample_statistics(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("statistics require a nonempty one-dimensional finite sample")
    standard_deviation = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "sample_standard_deviation": standard_deviation,
        "standard_error": standard_deviation / math.sqrt(array.size),
    }


# ---- absolute free energy from the Einstein crystal ----


def _springs_and_masses(
    spring_constants_eV_A2: Sequence[float] | np.ndarray, masses_amu: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    springs = np.asarray(spring_constants_eV_A2, dtype=np.float64)
    masses = np.asarray(masses_amu, dtype=np.float64)
    if springs.shape != masses.shape or springs.ndim != 1 or springs.size == 0:
        raise ValueError("springs and masses must be nonempty vectors with identical shapes")
    if not all(np.all(np.isfinite(values) & (values > 0.0)) for values in (springs, masses)):
        raise ValueError("springs and masses must be finite and positive")
    return springs, masses


def einstein_free_energy(
    temperature_K: float,
    spring_constants_eV_A2: Sequence[float] | np.ndarray,
    masses_amu: Sequence[float] | np.ndarray,
) -> float:
    """Classical free energy of distinguishable oscillators, ``3 kT sum_i ln(hbar omega_i / kT)`` [eV]."""

    temperature = _positive(temperature_K, "temperature_K")
    springs, masses = _springs_and_masses(spring_constants_eV_A2, masses_amu)
    angular_frequency_s = np.sqrt(springs * EV_PER_ANGSTROM2_TO_N_PER_M / (masses * AMU_KG))
    kbt = BOLTZMANN_EV_K * temperature
    return float(3.0 * kbt * np.log(HBAR_EV_S * angular_frequency_s / kbt).sum())


def fixed_com_correction(
    temperature_K: float,
    primitive_cell_volume_A3: float,
    spring_constants_eV_A2: Sequence[float] | np.ndarray,
    masses_amu: Sequence[float] | np.ndarray,
) -> float:
    """Correction for sampling with a fixed center of mass, ``-kT ln[V_p (2 pi s^2)^(-3/2)]`` [eV].

    ``V_p`` is the primitive-cell volume and ``s^2 = kT sum_i (m_i/M)^2 / k_i`` the variance of the
    center of mass of the Einstein crystal.
    """

    temperature = _positive(temperature_K, "temperature_K")
    volume = _positive(primitive_cell_volume_A3, "primitive_cell_volume_A3")
    springs, masses = _springs_and_masses(spring_constants_eV_A2, masses_amu)
    fractions = masses / masses.sum()
    variance_A2 = BOLTZMANN_EV_K * temperature * np.sum(fractions**2 / springs)
    dimensionless = volume * (2.0 * math.pi * variance_A2) ** (-1.5)
    if not math.isfinite(dimensionless) or dimensionless <= 0.0:
        raise ValueError("invalid fixed-COM correction argument")
    return float(-BOLTZMANN_EV_K * temperature * math.log(dimensionless))


def absolute_free_energy_from_fl(
    *,
    forward_physical_to_einstein_eV: float,
    reverse_einstein_to_physical_eV: float,
    einstein_reference_eV: float,
    fixed_com_correction_eV: float,
    pressure_GPa: float,
    volume_A3: float,
) -> dict[str, float]:
    """Return the fixed-volume ``F`` and ``F + PV`` from the signed Frenkel-Ladd work."""

    estimate = bidirectional_estimate(
        forward_physical_to_einstein_eV, reverse_einstein_to_physical_eV
    )
    delta_einstein_minus_physical = estimate["delta_free_energy_A_to_B_eV"]
    helmholtz = (
        _finite(einstein_reference_eV, "einstein_reference_eV")
        - delta_einstein_minus_physical
        + _finite(fixed_com_correction_eV, "fixed_com_correction_eV")
    )
    pv = _finite(pressure_GPa, "pressure_GPa") * _positive(volume_A3, "volume_A3")
    pv *= GPA_ANGSTROM3_TO_EV
    return {
        **estimate,
        "delta_einstein_minus_physical_eV": delta_einstein_minus_physical,
        "helmholtz_fixed_volume_eV": helmholtz,
        "pressure_volume_eV": pv,
        "gibbs_saddle_eV": helmholtz + pv,
    }


# ---- convergence over replicas and switching times ----

# Two-sided 95% critical values by degrees of freedom.
_STUDENT_T_95 = {
    1: 12.706204736,
    2: 4.302652730,
    3: 3.182446305,
    4: 2.776445105,
    5: 2.570581836,
    6: 2.446911851,
    7: 2.364624252,
    8: 2.306004135,
    9: 2.262157163,
    10: 2.228138852,
    20: 2.085963447,
    30: 2.042272456,
}


def student_t_critical_95(sample_count: int) -> float:
    """Two-sided 95% Student t value of a sample mean, interpolated between 10, 20 and 30 degrees of
    freedom and Gaussian (1.96) above 30."""

    degrees = _positive_int(sample_count, "sample_count") - 1
    if degrees <= 0:
        return math.inf
    if degrees in _STUDENT_T_95:
        return _STUDENT_T_95[degrees]
    if degrees > max(_STUDENT_T_95):
        return 1.959963985
    lower = max(value for value in _STUDENT_T_95 if value < degrees)
    upper = min(value for value in _STUDENT_T_95 if value > degrees)
    fraction = (degrees - lower) / (upper - lower)
    return _STUDENT_T_95[lower] * (1.0 - fraction) + _STUDENT_T_95[upper] * fraction


def paired_convergence(
    current_by_replica_eV: Mapping[int, float],
    reference_by_replica_eV: Mapping[int, float],
    *,
    atom_count: int,
    tolerance_meV_per_atom: float,
    required_replicas: int = 4,
) -> dict[str, Any]:
    """Mean per-replica shift from a reference switching time with its Student t 95% interval.

    Equivalent within the tolerance when every required replica is matched and the interval lies
    inside plus or minus ``tolerance_meV_per_atom``.
    """

    count_atoms = _positive_int(atom_count, "atom_count")
    required = _positive_int(required_replicas, "required_replicas")
    tolerance = _positive(tolerance_meV_per_atom, "tolerance_meV_per_atom")
    matched = sorted(set(current_by_replica_eV) & set(reference_by_replica_eV))
    result: dict[str, Any] = {
        "matched_replicas": matched,
        "count": len(matched),
        "mean_shift_meV_per_atom": None,
        "standard_error_meV_per_atom": None,
        "student_t_critical_95": None,
        "ci95_half_width_meV_per_atom": None,
        "ci95_meV_per_atom": None,
        "tolerance_meV_per_atom": tolerance,
        "all_required_replicas": len(matched) == required,
        "equivalent_within_tolerance": False,
    }
    if not matched:
        return result
    statistics = sample_statistics(
        [
            1000.0
            * (float(current_by_replica_eV[index]) - float(reference_by_replica_eV[index]))
            / count_atoms
            for index in matched
        ]
    )
    mean, error = float(statistics["mean"]), float(statistics["standard_error"])
    result.update(mean_shift_meV_per_atom=mean, standard_error_meV_per_atom=error)
    if len(matched) > 1:
        critical = student_t_critical_95(len(matched))
        half_width = critical * error
        result.update(
            student_t_critical_95=critical,
            ci95_half_width_meV_per_atom=half_width,
            ci95_meV_per_atom=[mean - half_width, mean + half_width],
            equivalent_within_tolerance=(
                len(matched) == required and abs(mean) + half_width <= tolerance
            ),
        )
    return result


def dissipation_convergence(
    values_by_replica_eV: Mapping[int, float],
    *,
    atom_count: int,
    tolerance_meV_per_atom: float,
    required_replicas: int = 4,
) -> dict[str, Any]:
    """Mean dissipated work with its Student t 95% interval.

    It passes when every required replica is present, the interval lies inside plus or minus the
    tolerance, and the mean is not significantly negative.
    """

    count_atoms = _positive_int(atom_count, "atom_count")
    required = _positive_int(required_replicas, "required_replicas")
    tolerance = _positive(tolerance_meV_per_atom, "tolerance_meV_per_atom")
    replicas = sorted(values_by_replica_eV)
    result: dict[str, Any] = {
        "replicas": replicas,
        "count": len(replicas),
        "mean_meV_per_atom": None,
        "standard_error_meV_per_atom": None,
        "ci95_meV_per_atom": None,
        "ci95_lower_meV_per_atom": None,
        "ci95_upper_meV_per_atom": None,
        "tolerance_meV_per_atom": tolerance,
        "all_required_replicas": len(replicas) == required,
        "significantly_negative": False,
        "ci_within_tolerance": False,
        "passes": False,
        "within_tolerance": False,
    }
    if not replicas:
        return result
    statistics = sample_statistics(
        [1000.0 * float(values_by_replica_eV[index]) / count_atoms for index in replicas]
    )
    mean, error = float(statistics["mean"]), float(statistics["standard_error"])
    result.update(
        mean_meV_per_atom=mean, standard_error_meV_per_atom=error, student_t_critical_95=None
    )
    if len(replicas) > 1:
        critical = student_t_critical_95(len(replicas))
        lower, upper = mean - critical * error, mean + critical * error
        within = len(replicas) == required and lower >= -tolerance and upper <= tolerance
        result.update(
            student_t_critical_95=critical,
            ci95_meV_per_atom=[lower, upper],
            ci95_lower_meV_per_atom=lower,
            ci95_upper_meV_per_atom=upper,
            significantly_negative=upper < 0.0,
            ci_within_tolerance=within,
            within_tolerance=within,
            passes=within and not upper < 0.0,
        )
    return result


def first_converged_tail(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """Return the shortest switching time from which *key* holds for every longer one too."""

    ordered = sorted(rows, key=lambda item: float(item["switching_ps"]))
    for index, row in enumerate(ordered):
        if all(bool(later[key]) for later in ordered[index:]):
            return float(row["switching_ps"])
    return None
