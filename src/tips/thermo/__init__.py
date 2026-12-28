"""Thermodynamics of the model: from per-atom coefficients to G, V, S, C_P, B and alpha at a temperature and pressure.

The network emits coefficients that do not depend on the state (:class:`ThermoCoefficients`).  For the released models
each atom has the Gibbs energy

    G(T, P) = int_0^P V_M dP + F(T, V_M(P)) + relaxation,

all in eV per atom, and the other properties of a structure are derivatives of the atoms' mean.

- ``equation_of_state``: static isotherm ``V_M(P)`` (Murnaghan)
- ``spectrum``, ``anharmonic``: vibrational free energy ``F`` (Debye and Einstein modes, anharmonic terms)
- ``gruneisen``: its volume dependence
- ``relaxation``: thermal expansion
- ``gibbs``: ``G`` of an atom and all options
- ``rows``, ``response``, ``contributions``, ``structure``: properties per structure and per atom
"""

# ruff: noqa: F401

from .anharmonic import (
    ANHARMONIC_BOUND_EV,
    ANHARMONIC_OFFSET_BOUND_EV,
    ANHARMONIC_VOLUME_EXPONENT_BOUND,
    ANHARMONIC_VOLUME_LOG_BOUND,
    anharmonic_free_energy,
    anharmonic_offset_eV,
    anharmonic_volume_exponent,
    anharmonic_volume_scale,
)
from .coefficients import (
    ANHARMONIC_OFFSET_COLUMN,
    BOLTZMANN_EV_PER_K,
    GPA_A3_TO_EV,
    SPECTRAL_ZERO_PRESSURE_COLUMNS,
    ThermoCoefficients,
    zero_pressure_width,
)
from .contributions import AtomContributions, atomwise_contributions
from .equation_of_state import (
    decode_murnaghan_parameters,
    murnaghan_volume_and_integral,
    static_energy,
    static_parameters,
)
from .gibbs import GibbsOptions, gibbs_free_energy
from .gruneisen import (
    GRUNEISEN_OFFSET,
    GRUNEISEN_Q_BOUND,
    compression_seen,
    gruneisen_negative_offset,
    gruneisen_parameter,
    gruneisen_parameters,
    gruneisen_terms,
    gruneisen_vibration,
    gruneisen_volume_exponent,
)
from .relaxation import (
    EXACT_RELAXATION_STRAIN_CAP,
    RelaxationRoot,
    atom_relaxation,
)
from .response import (
    ResponseDiagnostics,
    ThermoOutput,
    atomwise_relaxation_root,
    atomwise_thermodynamic_response,
)
from .rows import _expanded_atom_queries, expand_atom_rows
from .spectrum import (
    SPECTRAL_TEMPERATURE_OFFSETS,
    debye_function_3,
    einstein_reduced_energy,
    spectral_component_energies,
    spectral_free_energy,
    spectral_parameters,
    spectral_thermal_energy,
    spectral_zero_point_energy,
)
from .structure import (
    ColdEquationOfState,
    SpectralMoments,
    StaticIsotherm,
    atomwise_cold_equation_of_state,
    atomwise_spectral_moments,
    atomwise_static_isotherm,
)
