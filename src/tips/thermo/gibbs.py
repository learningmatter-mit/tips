"""Gibbs energy of an atom at ``(T, P)`` and its options.

    G = int_0^P V_M dP + F(T, V_M(P)) + relaxation

in eV relative to the static energy at ``V0``, with the static isotherm ``V_M`` (:mod:`tips.thermo.equation_of_state`),
the vibrational free energy ``F`` at the compressed volume (:mod:`tips.thermo.gruneisen`) and the thermal expansion
(:mod:`tips.thermo.relaxation`).  This is the "gruneisen" form.  The "polynomial" form adds ``F(T)`` at zero pressure
to a Murnaghan isotherm whose parameters depend on the temperature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor

from .anharmonic import ANHARMONIC_BOUND_EV
from .equation_of_state import EOS_FORMS, decode_murnaghan_parameters, murnaghan_volume_and_integral
from .gruneisen import gruneisen_terms
from .relaxation import (
    THERMAL_RELAXATIONS,
    RelaxationRoot,
    atom_relaxation,
    exact_relaxation,
    gruneisen_relaxation_path,
    gruneisen_relaxation_root,
)
from .spectrum import einstein_free_energy, spectral_free_energy, spectral_thermal_energy


@dataclass(frozen=True)
class GibbsOptions:
    """Options of the Gibbs energy that are the same for all rows.

    ``ModelConfig`` has fields of the same or a similar name.  ``thermal_relaxation``, the ``gruneisen_*`` options,
    ``anharmonic_volume_coupling`` and ``anharmonic_zero_point`` need the "gruneisen" form.
    """

    thermal_basis: str = "polynomial"
    eos_form: str = "polynomial"
    # Vibrational free energy (spectrum.spectral_free_energy, anharmonic).
    temperature_scale_K: float = 4000.0
    einstein_temperature_min: float = 1.0e-4  # in units of temperature_scale_K
    statistics: str = "quantum"
    linear_correction: bool = True
    anharmonic: bool = False
    anharmonic_bound_eV: float = ANHARMONIC_BOUND_EV
    anharmonic_offset: bool = False
    anharmonic_volume_coupling: bool = False
    anharmonic_zero_point: bool = False
    # Decoding of V0, B0 and B' (equation_of_state.decode_murnaghan_parameters).
    volume_floor_A3: float = 1.0e-6
    bulk_floor_GPa: float = 1.0e-3
    bulk_init_offset_GPa: float = 0.0
    pressure_derivative_floor: float = 1.001
    anchor_log_volume_bound: float = 0.25
    # Volume dependence of the spectrum (gruneisen.gruneisen_vibration, without the prefix).
    gruneisen_log_scale_bound: float | None = None
    gruneisen_negative_bound: float = 0.0
    gruneisen_spectral_components: bool = False
    gruneisen_exponent_range: tuple[float, float] | None = None
    gruneisen_compression_cap: float | None = None
    thermal_relaxation: str = "atom"  # tips.thermo.relaxation

    def __post_init__(self) -> None:
        for name, choices in (("eos_form", EOS_FORMS), ("thermal_relaxation", THERMAL_RELAXATIONS)):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {getattr(self, name)!r}")
        if not 0.0 <= self.gruneisen_negative_bound < math.inf:
            raise ValueError("gruneisen_negative_bound must be nonnegative and finite")
        if self.eos_form == "gruneisen":
            if self.thermal_basis != "spectral":
                raise ValueError("the gruneisen equation of state needs the spectral basis")
        else:
            for name, off in (
                ("thermal_relaxation", "atom"),
                ("anharmonic_volume_coupling", False),
                ("anharmonic_zero_point", False),
                ("gruneisen_negative_bound", 0.0),
                ("gruneisen_spectral_components", False),
                ("gruneisen_exponent_range", None),
                ("gruneisen_compression_cap", None),
            ):
                if getattr(self, name) != off:
                    raise ValueError(f"{name}={getattr(self, name)!r} needs the gruneisen equation of state")

    def _select(self, *names: str) -> dict[str, object]:
        return {name: getattr(self, name) for name in names}

    @property
    def decode(self) -> dict[str, object]:
        """Keywords of :func:`tips.thermo.equation_of_state.decode_murnaghan_parameters`."""

        return self._select(
            "volume_floor_A3",
            "bulk_floor_GPa",
            "bulk_init_offset_GPa",
            "pressure_derivative_floor",
            "anchor_log_volume_bound",
        )

    @property
    def spectrum(self) -> dict[str, object]:
        """Keywords shared by the functions of :mod:`tips.thermo.spectrum`."""

        return self._select("temperature_scale_K", "einstein_temperature_min", "statistics")

    @property
    def corrections(self) -> dict[str, object]:
        """Keywords of the polynomial and anharmonic terms."""

        return self._select("linear_correction", "anharmonic", "anharmonic_bound_eV", "anharmonic_offset")

    @property
    def gruneisen(self) -> dict[str, object]:
        """Keywords of :func:`tips.thermo.gruneisen.gruneisen_terms`."""

        return {
            **self.decode,
            **self.spectrum,
            **self.corrections,
            **self._select("anharmonic_volume_coupling", "anharmonic_zero_point"),
            "log_scale_bound": self.gruneisen_log_scale_bound,
            "negative_bound": self.gruneisen_negative_bound,
            "spectral_components": self.gruneisen_spectral_components,
            "exponent_range": self.gruneisen_exponent_range,
            "compression_cap": self.gruneisen_compression_cap,
        }


def gibbs_free_energy(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    *,
    relaxation_groups: Tensor | None = None,
    relaxation_root: RelaxationRoot | None = None,
    reference_volume_A3: Tensor | None = None,
    classical: Tensor | None = None,
    anharmonic_rows: Tensor | None = None,
    overflow_safe: bool = False,
    **options: object,
) -> Tensor:
    """Gibbs energy of each row, eV per atom, ``[rows]``.

    ``options`` are the fields of :class:`GibbsOptions`.  Without ``relaxation_groups`` each row relaxes by itself
    ("atom"), otherwise the rows of each group relax together ("exact").  The per-row tensors are the reference
    volume (A^3) and the flags of classical statistics and of the anharmonic terms.  ``overflow_safe`` is explained in
    :func:`tips.thermo.spectrum.debye_function_3`.
    """

    return evaluate_gibbs(
        GibbsOptions(thermal_relaxation="atom" if relaxation_groups is None else "exact", **options),
        zero_pressure_coefficients,
        eos_coefficients,
        temperature_K,
        pressure_GPa,
        relaxation_groups=relaxation_groups,
        relaxation_root=relaxation_root,
        reference_volume_A3=reference_volume_A3,
        classical=classical,
        anharmonic_rows=anharmonic_rows,
        overflow_safe=overflow_safe,
    )


def evaluate_gibbs(
    options: GibbsOptions,
    zero: Tensor,
    eos: Tensor,
    temperature: Tensor,
    pressure: Tensor,
    *,
    relaxation_groups: Tensor | None,
    relaxation_root: RelaxationRoot | None,
    reference_volume_A3: Tensor | None,
    classical: Tensor | None,
    anharmonic_rows: Tensor | None,
    overflow_safe: bool,
) -> Tensor:
    """:func:`gibbs_free_energy` with validated options."""

    if options.eos_form == "gruneisen":
        return gruneisen_gibbs_free_energy(
            options,
            zero,
            eos,
            temperature,
            pressure,
            relaxation_groups,
            relaxation_root,
            reference_volume_A3=reference_volume_A3,
            classical=classical,
            anharmonic_rows=anharmonic_rows,
            overflow_safe=overflow_safe,
        )
    variable = temperature_variable(options, zero, temperature, classical, overflow_safe)
    if options.thermal_basis == "spectral":
        thermal = spectral_free_energy(
            zero,
            temperature,
            temperature_variable=variable,
            classical=classical,
            anharmonic_rows=anharmonic_rows,
            overflow_safe=overflow_safe,
            **options.spectrum,
            **options.corrections,
        )
    else:
        if options.anharmonic:
            raise ValueError("anharmonic terms require the spectral basis")
        thermal = einstein_free_energy(
            zero,
            temperature,
            temperature_scale_K=options.temperature_scale_K,
            einstein_temperature_min=options.einstein_temperature_min,
        )
    return thermal + polynomial_isotherm(options, eos, variable, pressure, reference_volume_A3)[0]


def temperature_variable(
    options: GibbsOptions, zero: Tensor, temperature: Tensor, classical: Tensor | None, overflow_safe: bool
) -> Tensor:
    """Variable of the temperature polynomials: ``t``, or the harmonic energy per mode of the "spectral" basis."""

    reduced = temperature / float(options.temperature_scale_K)
    if options.thermal_basis == "spectral":
        return spectral_thermal_energy(
            zero,
            reduced,
            statistics=options.statistics,
            einstein_temperature_min=options.einstein_temperature_min,
            classical=classical,
            overflow_safe=overflow_safe,
        )
    if classical is not None:
        raise ValueError("per-query classical statistics require the spectral basis")
    return reduced


def polynomial_isotherm(
    options: GibbsOptions, eos: Tensor, variable: Tensor, pressure: Tensor, reference_volume_A3: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    """``(int_0^P V dP [eV], V, B)`` of the "polynomial" form at the temperature variable."""

    parameters = decode_murnaghan_parameters(eos, variable, reference_volume_A3=reference_volume_A3, **options.decode)
    return murnaghan_volume_and_integral(*parameters, pressure)


def gruneisen_gibbs_free_energy(
    options: GibbsOptions,
    zero: Tensor,
    eos: Tensor,
    temperature: Tensor,
    pressure: Tensor,
    relaxation_groups: Tensor | None,
    relaxation_root: RelaxationRoot | None,
    **rows: object,
) -> Tensor:
    """Gibbs energy of the "gruneisen" form, eV per atom, ``[rows]``.

    ``G = int_0^P V_M dP + F(T, V_M(P)) - V_M P_th^2 / (2 B_M)``, the last term being the "atom" relaxation.  With
    ``gamma > 0`` the harmonic part keeps ``S >= 0`` and ``C_V >= 0`` at every pressure, and the relaxation of a single
    atom adds to both.  Atoms or components whose ``gamma`` differ in sign can lower them.
    """

    if options.thermal_relaxation == "exact":
        arguments = (zero, eos, temperature, pressure, relaxation_groups)
        keywords = {**options.gruneisen, **rows}
        if relaxation_root is None:
            relaxation_root = gruneisen_relaxation_root(*arguments, **keywords)
        return exact_relaxation(gruneisen_relaxation_path(*arguments, **keywords), relaxation_root)
    terms = gruneisen_terms(zero, eos, temperature, pressure, **options.gruneisen, **rows)
    return terms.static_eV + terms.vibrational_eV + atom_relaxation(terms)
