"""Node classes and fit domains of the quasi-harmonic labels.

``node_class`` compares the correction of the acoustic sum rule (ASR) with absolute bounds. Force constants stiffen
under compression, so the same relative correction can exceed an absolute bound there. ``node_class_relative_asr``, the
rule of the training labels, therefore also accepts a node by the relative size of its correction, and a node whose few
soft modes have almost no weight. The fit domain is the run of stable nodes through zero strain.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

STABLE, UNRESOLVED, UNSTABLE, SKIPPED, FAILED, STATIC_ONLY = 1, 0, -1, -2, -3, -4
NODE_CLASS_CODES = {
    "stable": STABLE,
    "unresolved": UNRESOLVED,
    "unstable": UNSTABLE,
    "skipped": SKIPPED,
    "failed": FAILED,
    "static_only": STATIC_ONLY,
}
RELATIVE_ASR_RULE = {
    "rule": "relative-asr-soft-v1",
    "max_relative": 0.433,
    "bounds": {
        "raw_translational_max_abs_eV_A2": 0.0007,
        "traditional_translational_max_abs_eV_A2": 1e-11,
        "correction_max_abs_eV_A2": 0.1,
        "correction_rms_eV_A2": 0.007,
        "correction_relative_rms": 0.025,
        "traditional_closest_three_Gamma_max_abs_thz": 0.001,
    },
    "minimum_frequency_THz": -0.02,
    "marginal_minimum_frequency_THz": -0.3,
    "marginal_omitted_fraction": 0.003,
}


def fit_domain(strains: list[float], classes: dict[float, str], minimum_volumes: int = 4) -> dict[str, Any]:
    """The longest run of stable nodes through zero strain on the sorted grid ``strains``.

    ``classes`` gives the class name for each strain. A strain without a class ends the run.
    """

    grid = [round(float(value), 12) for value in strains]
    if not grid or grid != sorted(grid) or len(grid) != len(set(grid)) or 0.0 not in grid:
        raise ValueError("fit_domain_invalid_grid")
    rounded = {round(float(key), 12): value for key, value in classes.items()}
    zero_class = rounded.get(0.0, "missing")
    selected = set()
    blocked: dict[str, dict | None] = {"compression": None, "expansion": None}
    if zero_class == "stable":
        selected.add(0.0)
        center = grid.index(0.0)
        arms = {"compression": range(center - 1, -1, -1), "expansion": range(center + 1, len(grid))}
        for direction, indices in arms.items():
            for index in indices:
                node_class = rounded.get(grid[index], "missing")
                if node_class != "stable":
                    blocked[direction] = {"linear_strain": grid[index], "node_class": node_class}
                    break
                selected.add(grid[index])
    selection = [value for value in grid if value in selected]
    eligible = len(selection) >= minimum_volumes
    if zero_class != "stable":
        outcome = f"center_{zero_class}_qha_ineligible"
    elif not eligible:
        outcome = "fewer_than_four_center_connected_stable_volumes"
    else:
        outcome = "fit_eligible"
    return {
        "center_class": zero_class,
        "selected_linear_strain": selection,
        "selected_node_count": len(selection),
        "first_blocking_node_by_arm": blocked,
        "fit_eligible": eligible,
        "outcome": outcome,
    }


def relative_asr_class(node: dict[str, Any], rule: dict[str, Any] = RELATIVE_ASR_RULE) -> int:
    """The class code of a node row under the relative-ASR rule. Codes other than stable and unresolved stay."""

    code = int(node["node_class"])
    qc = node.get("qc") or {}
    if code not in (STABLE, UNRESOLVED) or not np.isfinite(float(qc.get("correction_rms_eV_A2", math.nan))):
        return code
    bounds = rule["bounds"]
    relative_rms = float(qc["correction_relative_rms"])
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_rms = float(np.float64(qc["correction_rms_eV_A2"]) / np.float64(relative_rms))
        relative_max = float(np.float64(qc["correction_max_abs_eV_A2"]) / np.float64(raw_rms))
    strict = bool(node.get("strict_asr_passes")) and float(qc["traditional_translational_max_abs_eV_A2"]) <= float(
        bounds["traditional_translational_max_abs_eV_A2"]
    )
    gamma = float(qc["traditional_closest_three_Gamma_max_abs_thz"]) <= float(
        bounds["traditional_closest_three_Gamma_max_abs_thz"]
    )
    relative_rms_ok = relative_rms <= float(bounds["correction_relative_rms"])
    absolute = (
        float(qc["correction_max_abs_eV_A2"]) <= float(bounds["correction_max_abs_eV_A2"])
        and float(qc["correction_rms_eV_A2"]) <= float(bounds["correction_rms_eV_A2"])
    )
    relative = relative_rms == 0.0 or relative_max <= float(rule["max_relative"])
    checks = strict and gamma and relative_rms_ok and (absolute or relative)
    frequency = float(node["minimum_frequency_THz"])
    omitted = node.get("omitted_weight_fraction")
    omitted = 1.0 if omitted is None or not np.isfinite(float(omitted)) else float(omitted)
    soft_ok = frequency >= float(rule["minimum_frequency_THz"]) and bool(node.get("within_frequency_tolerance"))
    marginal = (
        float(rule["marginal_minimum_frequency_THz"]) <= frequency < float(rule["minimum_frequency_THz"])
        and omitted <= float(rule["marginal_omitted_fraction"])
    )
    return STABLE if checks and (soft_ok or marginal) else UNRESOLVED


def class_name(code: int) -> str:
    return {value: key for key, value in NODE_CLASS_CODES.items()}.get(int(code), "unresolved")
