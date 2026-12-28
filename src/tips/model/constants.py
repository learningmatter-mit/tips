"""Terms, options, units and bounds of the model components, the query modes and the levels of theory."""

from __future__ import annotations

# Query modes: quantum harmonic, classical harmonic, classical with the anharmonic term (MD), quantum with it.
QUERY_MODE_QUANTUM = 0
QUERY_MODE_CLASSICAL = 1
QUERY_MODE_CLASSICAL_PHYSICAL = 2
QUERY_MODE_QUANTUM_PHYSICAL = 3
QUERY_MODES = (
    QUERY_MODE_QUANTUM,
    QUERY_MODE_CLASSICAL,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_QUANTUM_PHYSICAL,
)
# Mode 3 corrected by the experimental adapter.
QUERY_MODE_EXPERIMENTAL = 4
# Levels of theory in stacking order: the base model, its r2SCAN overlay (modes 0-3) and the experimental adapter
# (mode 4). Each level corrects the coefficients of the one below it.
LEVELS = ("pbe", "r2scan", "experimental")

# Correction terms of the experimental adapter (ModelConfig.experimental_<term>) in output-column order, and the number
# of raw output columns of each.
EXPERIMENTAL_TERM_COLUMNS = {
    "static_offset": 1,
    "pressure_shift": 1,
    "electronic": 1,
    "composition_offset": 1,
    "hubbard_offset": 1,
    "metal_offset": 1,
    "electronic_dos": 2,
    "electronic_scale": 2,
    "magnetic": 1,
    "magnetic_scale": 1,
    "anharmonic_scale": 1,
    "teacher_composition": 1,
    "teacher_scale": 1,
    "spectral_local": 1,
    "magnetic_tstar": 1,
    "element_electronic": 2,
}
EXPERIMENTAL_TERMS = tuple(EXPERIMENTAL_TERM_COLUMNS)
# Network or constant table that produces each term. Terms of one group share an MLP and are trained or frozen together.
EXPERIMENTAL_TERM_GROUPS = {
    term: "thermal" if term in ("pressure_shift", "electronic") else term.removesuffix("_offset")
    for term in EXPERIMENTAL_TERMS
}
# The groups in output-column order.
EXPERIMENTAL_GROUP_ORDER = tuple(dict.fromkeys(EXPERIMENTAL_TERM_GROUPS.values()))
# Groups whose raw columns come from stored per-element or per-class values.
EXPERIMENTAL_CONSTANT_GROUPS = (
    "hubbard", "metal", "electronic_scale", "magnetic_scale", "anharmonic_scale", "teacher_scale", "element_electronic",
)
# Groups whose MLP takes only each atom's element and the composition.
EXPERIMENTAL_COMPOSITION_GROUPS = ("composition", "teacher_composition", "magnetic_tstar")
# Terms that add a static energy (constant in T and P).
EXPERIMENTAL_ENERGY_TERMS = (
    "static_offset", "composition_offset", "hubbard_offset", "metal_offset", "teacher_composition",
)

# Units and bounds of the adapter terms. r is a raw output, zero at the start of training.
# Static offset dE = B tanh(s r / B) eV.
EXPERIMENTAL_STATIC_SCALE_EV = 0.1
EXPERIMENTAL_STATIC_BOUND_EV = 2.0
# Pressure shift: the structure mean of s r_i (GPa), at most U, and below zero at least this fraction of the softest
# min_i B0_i / B'_i (a Murnaghan isotherm ends at P = -B0 / B').
EXPERIMENTAL_PRESSURE_SCALE_GPA = 2.0
EXPERIMENTAL_PRESSURE_BOUND_GPA = 25.0
EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION = 0.5
# Electronic gamma = s softplus(k r + c) (eV/K^2 per atom, 1e-8 is 0.96 mJ/(K^2 mol-atom)). c starts gamma at 1e-4 s.
EXPERIMENTAL_ELECTRONIC_SCALE = 1.0e-8
EXPERIMENTAL_POSITIVE_GAIN = 5.0
EXPERIMENTAL_ELECTRONIC_START = 1.0e-4
# Electronic DOS term: gamma0 = s softplus(k r0 + c), gamma1 = gamma0 / 9 + s softplus(k r1 + c), and the crossover
# temperature Tc of x = T^2 / (T^2 + Tc^2).
EXPERIMENTAL_DOS_TC_K = 3000.0
# J/mol per eV, for ModelConfig.experimental_element_electronic_cap_J.
ELEMENT_ELECTRONIC_J_PER_MOL_EV = 96_485.332_123_310_02
# Spectral scale dln(theta) = B tanh(s r / B).
EXPERIMENTAL_SPECTRAL_SCALE = 0.1
EXPERIMENTAL_SPECTRAL_BOUND = 0.5
# Magnetic term: L = ln(beta + 1) = s softplus(k r + c) (k_B per atom).
EXPERIMENTAL_MAGNETIC_SCALE = 1.0
# Raw magnetic output of a gated site. Its softplus underflows to exactly zero.
MAGNETIC_SITE_OFF_RAW = -1.0e4
# Ordering temperature T* = min(exp(r), max) K, and the Inden-Hillert-Jarl shape parameter p.
EXPERIMENTAL_TSTAR_MAX_K = 5000.0
EXPERIMENTAL_IHJ_P = 0.28
# Decoded coefficients in the adapter's input: log spectrum temperatures (3), mixture weights (3), ln V0, ln B0, B',
# gamma, q, a2, a3, a0, k, the instability logit.
EXPERIMENTAL_CONTEXT_WIDTH = 16

# First shell of an atom: cut in d_ij / (r_i + r_j) with covalent radii, and the half-width of its smooth step.
EXPERIMENTAL_LOCAL_SHELL = 1.35
EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH = 0.05
# Cutoff sphere of an atom: weight 1 up to the cutoff minus this taper (A), then a cosine step to 0.
EXPERIMENTAL_LOCAL_POOLING_TAPER_A = 1.0

# Lattice types by the number of nearest neighbors: 8, 12 or anything else. Nearest neighbors lie within
# ELEMENT_STRUCTURE_SHELL times the shortest bond (the second shell is at 1.155 in bcc and 1.414 in close packing).
ELEMENT_STRUCTURE_TYPES = ("bcc", "close_packed", "complex")
ELEMENT_STRUCTURE_SHELL = 1.10

# Bounds B of the overlay's shifts B tanh(r / B) of ln B0 and B', and the floor of the shifted B'.
R2SCAN_EOS_LOG_BULK_BOUND = 0.5
R2SCAN_EOS_DERIVATIVE_BOUND = 2.0
R2SCAN_EOS_DERIVATIVE_MIN = 0.05
