"""Units, the constants of the label rules, and the rules as recorded in digests and settings."""

from __future__ import annotations

import math
from typing import Any

EV_A3_PER_GPA = 0.006_241_509_074_460_763
GPA_PER_EV_A3 = 1.0 / EV_A3_PER_GPA
KB_EV_PER_K = 8.617_333_262_145e-5
EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM = 0.005
EOS_MIN_BULK_MODULUS_GPA = 5.0
EOS_MAX_REFERENCE_VOLUME_RATIO = 1.25
# An isotherm is fitted on the CENTRAL_FIT_HALF_WIDTH nodes on either side of its lowest node. The bound on the residual
# norm applies to this window (written here as an RMS per node of a full window).
CENTRAL_FIT_HALF_WIDTH = 4
CENTRAL_FIT_MAX_RESIDUAL_RMS_EV_PER_ATOM = EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM / math.sqrt(
    2 * CENTRAL_FIT_HALF_WIDTH + 1
)
CENTRAL_FIT_VERSION = "central-window-convex-branch-v1"
# Ill-posed fits (vinet.ill_posed_fit_reasons), and the largest rise of the zero-point energy with volume between
# neighboring label nodes (vinet.zero_point_monotone_nodes).
LABEL_QC_MAX_BULK_DERIVATIVE = 20.0
LABEL_QC_NODE_CURVATURE_RATIO = (0.5, 2.0)
LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM = 5.0e-4
LABEL_QC_VERSION = "ill-posed-fit-zero-point-run-v1"
TRAIN_PRESSURE_RANGE_GPA = (0.0, 40.0)
DEFAULT_MAX_RESAMPLE_ATTEMPTS = 50

# The label rules as recorded with training queries and anharmonic targets.
LABEL_SETTINGS = {
    "reference_fit": "central",
    "label_qc": "strict_states",
    "volume_window": "mask",
    "volume_window_tolerance": 0.0,
}


def central_fit_specification() -> dict[str, Any]:
    """The isotherm fits as recorded in digests and query-table settings."""

    return {
        "version": CENTRAL_FIT_VERSION,
        "nodes": "central_branch_convex_fd_pressure_then_sliding_window_vinet",
        "window": "half_width_nodes_either_side_of_the_lowest_node_shifted_inside_the_branch",
        "half_width": CENTRAL_FIT_HALF_WIDTH,
        "residual_gate": "established_norm_bound_over_the_window",
        "maximum_residual_rms_full_window_eV_per_atom": CENTRAL_FIT_MAX_RESIDUAL_RMS_EV_PER_ATOM,
        "initial_guess": "parabola_through_the_lowest_node",
        "derivative_stencil_window": "window_of_the_query_fit",
        "volume_window": "branch_nodes",
    }


def label_qc_specification() -> dict[str, Any]:
    """The label checks as recorded in digests and query-table settings."""

    return {
        "version": LABEL_QC_VERSION,
        "ill_posed_fit": "query_and_derivative_stencil_fits_reference_unchecked",
        "bulk_derivative_range_exclusive_lower": [0.0, LABEL_QC_MAX_BULK_DERIVATIVE],
        "node_curvature_ratio_exclusive": list(LABEL_QC_NODE_CURVATURE_RATIO),
        "node_curvature": "volume_times_second_divided_difference_at_the_node_nearest_V0",
        "zero_point_nodes": "largest_run_with_zero_strain_intersected_with_the_label_nodes",
        "maximum_zero_point_rise_eV_per_atom": LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM,
    }


# Melting point at the query pressure (melting.melting_pressure_scaling).
MELTING_PRESSURE_RULE = "lindemann_label_nodes_static_isotherm_log_mean_phonon_temperature_v1"
# Lowest cap of the melting-limited query temperatures (K).
MELTING_MIN_CAP_K = 300.0

# Query modes of tips.model: quantum, classical harmonic, classical with anharmonicity.
QUERY_MODE_QUANTUM = 0
QUERY_MODE_CLASSICAL = 1
QUERY_MODE_CLASSICAL_PHYSICAL = 2
