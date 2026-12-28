"""The thermodynamic model: atomic embeddings and a graph in, Gibbs energy and its derivatives out.

- ``config``, ``config_rules``: ModelConfig and its validation
- ``painn``, ``esen``: the trunks
- ``elements``, ``regions``, ``lattice``: element classes, neighborhoods and their means, lattice types
- ``head`` with ``response``: atomwise coefficients and the analytic response at (T, P)
- ``overlay``, ``r2scan_level``: the r2SCAN level
- ``adapter``, ``adapter_rules``, ``experimental_terms``, ``experimental_response``: the experimental level
- ``thermo_model``: ThermoModel, the trunk and head together
- ``support``, ``diagnostics``: checks of a model's coverage and of a prediction's relaxation
"""

# ruff: noqa: F401

from ..accelerated import BackendName
from ..thermo import (
    ANHARMONIC_OFFSET_COLUMN,
    BOLTZMANN_EV_PER_K,
    AtomContributions,
    ThermoCoefficients,
)
from .adapter import ExperimentalAdapter
from .columns import (
    MASS_PRIOR_REFERENCE_U,
    _saturated_atom_pressure,
    scaled_spectrum_columns,
    spectral_log_scale,
)
from .config import EXECUTION_FIELDS, STATIC_COMPONENT_FIELDS, ModelConfig
from .constants import (
    ELEMENT_ELECTRONIC_J_PER_MOL_EV,
    ELEMENT_STRUCTURE_TYPES,
    EXPERIMENTAL_DOS_TC_K,
    EXPERIMENTAL_ELECTRONIC_SCALE,
    EXPERIMENTAL_ELECTRONIC_START,
    EXPERIMENTAL_LOCAL_POOLING_TAPER_A,
    EXPERIMENTAL_LOCAL_SHELL,
    EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH,
    EXPERIMENTAL_MAGNETIC_SCALE,
    EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION,
    EXPERIMENTAL_POSITIVE_GAIN,
    EXPERIMENTAL_PRESSURE_BOUND_GPA,
    EXPERIMENTAL_PRESSURE_SCALE_GPA,
    EXPERIMENTAL_STATIC_BOUND_EV,
    EXPERIMENTAL_STATIC_SCALE_EV,
    EXPERIMENTAL_TERM_COLUMNS,
    EXPERIMENTAL_TERM_GROUPS,
    EXPERIMENTAL_TERMS,
    LEVELS,
    MAGNETIC_SITE_OFF_RAW,
    QUERY_MODE_CLASSICAL,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM,
    QUERY_MODE_QUANTUM_PHYSICAL,
    QUERY_MODES,
    R2SCAN_EOS_DERIVATIVE_BOUND,
    R2SCAN_EOS_LOG_BULK_BOUND,
)
from .diagnostics import ENTROPY_NEGATIVE_TOLERANCE, QueryValidity
from .elements import (
    ELEMENT_ELECTRONIC_ELEMENTS,
    HUBBARD_ANIONS,
    HUBBARD_ELEMENTS,
    MAGNETIC_FAMILIES,
    MAGNETIC_SITE_ELEMENTS,
    METALLICITY_NONMETALS,
    STATIC_SCALE_ANIONS,
    STATIC_SCALE_CLASSES,
    STATIC_SCALE_NONMETALS,
)
from .esen import ESENTrunk
from .head import ThermodynamicHead
from .inputs import (
    direct_head_inputs,
    uma_invariants,
)
from .lattice import element_atom_types, encode_regions
from .overlay import LevelOverlay
from .painn import (
    EquivariantRMSNorm,
    GaussianRBF,
    PaiNNMessage,
    PaiNNTrunk,
)
from .regions import (
    balanced_composition,
    balanced_means,
    balanced_pooling,
    local_pooling,
    local_shell,
    neighborhood_composition,
    pooled_composition,
    pooled_means,
    sphere_means,
)
from .support import (
    outside_compound_range,
    structure_mask_problems,
    unsupported_element_structures,
)
from .thermal_terms import (
    ExperimentalTerms,
    capped_electronic_terms,
    electronic_dos_terms,
    experimental_thermal_terms,
    ihj_magnetic_terms,
)
from .thermo_model import ForcedInstabilityGate, ThermoModel
