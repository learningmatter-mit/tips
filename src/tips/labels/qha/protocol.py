"""The protocol of the quasi-harmonic labels: model, strain grid, relaxations, phonons and outputs.

``DEFAULT_PROTOCOL`` is the protocol of the training labels, and ``configs/labels/qha.yaml`` has the same values.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

_RELAXATION_IDEMPOTENCE = {
    "maximum_atomic_displacement_A": 0.01,
    "maximum_cell_shape_change_frobenius": 0.001,
    "maximum_energy_change_ev_per_atom": 0.0001,
    "maximum_volume_fraction_change": 0.0001,
}
_MAPPING = {"search_angle_tol_deg": 15, "search_ltol": 0.3, "search_stol": 0.5}

DEFAULT_PROTOCOL: dict[str, Any] = {
    "model": {
        "name": "uma-s-1p1",
        "task": "omat",
        "checkpoint_sha256": "07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a",
        "inference": {
            "execution_mode": "general",
            "tf32": False,
            "base_precision_dtype": "float32",
            "activation_checkpointing": False,
            "merge_mole": True,
            "compile": False,
            "external_graph_gen": False,
            "internal_graph_gen_version": 2,
        },
        "force_batch_atoms": 4800,
    },
    "strain_grid": {"start": -0.12, "stop": 0.06, "step": 0.01},
    "compression_floor_minimum": -0.25,
    "center_gate": "soft_mode",
    "phonons": {
        "minimum_supercell_length_A": 22.0,
        "maximum_supercell_atoms": 2400,
        "displacement_A": 0.005,
        "mesh_spacing_inv_A": 0.008333333333333333,
        "minimum_frequency_THz": -0.02,
        "asr_bounds": {
            "raw_translational_max_abs_eV_A2": 0.0007,
            "traditional_translational_max_abs_eV_A2": 1e-12,
            "correction_max_abs_eV_A2": 0.1,
            "correction_rms_eV_A2": 0.007,
            "correction_relative_rms": 0.025,
            "traditional_closest_three_Gamma_max_abs_thz": 0.001,
        },
    },
    "structure": {
        "center_relaxation": {
            "fixed_cell_maximum_steps": 60,
            "fixed_cell_projected_fmax_ev_per_A": 0.02,
            "idempotence": dict(_RELAXATION_IDEMPOTENCE),
            "maximum_chunks": 4,
            "maximum_projected_deviatoric_stress_gpa": 0.05,
            "maximum_projected_hydrostatic_stress_gpa": 0.05,
            "maximum_step_A": 0.05,
            "maximum_steps": 900,
            "maximum_target_volume_relative_error": 0.0001,
            "projected_fmax_ev_per_A": 0.001,
        },
        "fixed_volume_relaxation": {
            "fixed_cell_maximum_steps": 60,
            "fixed_cell_projected_fmax_ev_per_A": 0.02,
            "idempotence": dict(_RELAXATION_IDEMPOTENCE),
            "maximum_chunks": 4,
            "maximum_projected_deviatoric_stress_gpa": 0.05,
            "maximum_projected_hydrostatic_stress_gpa": 0.05,
            "maximum_step_A": 0.05,
            "maximum_steps": 600,
            "maximum_target_volume_relative_error": 0.0001,
            "projected_fmax_ev_per_A": 0.001,
        },
        "checked_logm": {"max_cache_entries": 64, "residual_ceiling": 1e-10},
        "phase_definition": {
            "maximum_initial_symmetrization_cell_shape_change": 0.001,
            "maximum_initial_symmetrization_displacement_A": 0.01,
            "maximum_initial_symmetrization_volume_fraction": 0.001,
        },
        "volume_path": {
            "adaptive_trigger": {
                "maximum_deviatoric_log_strain_norm": 0.01,
                "maximum_internal_displacement_A": 0.01,
            },
            "fixed_grid_endpoint_diagnostic": {
                "gauge_clean_comparison": {"mapping": dict(_MAPPING)},
                "relaxation_tightening": {
                    "additional_chunks": 2,
                    "force_tolerance_factor": 0.5,
                    "idempotence_tolerance_factor": 0.5,
                    "maximum_steps_factor": 2,
                    "optimizer_step_factor": 0.5,
                },
                "same_volume_agreement": {
                    "mapping": dict(_MAPPING),
                    "maximum_deviatoric_log_strain_norm": 0.001,
                    "maximum_energy_difference_ev_per_atom": 0.0001,
                    "maximum_internal_displacement_A": 0.01,
                    "maximum_volume_fraction_difference": 0.0001,
                },
            },
        },
    },
    "outputs": {
        "temperatures_K": {"start": 0.0, "stop": 4000.0, "step": 5.0},
        "pressures_GPa": {"start": 0.0, "stop": 40.0, "step": 5.0},
        "node_classes": "relative_asr",
        "reference_fit": "central",
        "label_qc": "strict_states",
        "zero_point": "include",
        "volume_window": "mask",
    },
}


def _merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """The protocol of a YAML file (keys it omits come from :data:`DEFAULT_PROTOCOL`), or the default."""

    if path is None:
        return copy.deepcopy(DEFAULT_PROTOCOL)
    import yaml

    with open(path) as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise TypeError(f"protocol file must hold a mapping: {path}")
    return _merge(DEFAULT_PROTOCOL, values)


def load_mapping(path: str | Path | None, key: str) -> dict[str, float]:
    """A mapping of material id to number from a YAML or JSON file (the whole file or its ``key`` entry)."""

    if path is None:
        return {}
    import yaml

    with open(path) as handle:
        values = yaml.safe_load(handle) or {}
    values = values.get(key, values) if isinstance(values, dict) else {}
    return {str(name): float(value) for name, value in values.items()}


def load_floors(path: str | Path | None) -> dict[str, float]:
    """Linear strain down to which each material is compressed, by material id, from a Parquet table with the columns
    ``material_id`` and ``compression_floor``."""

    if path is None:
        return {}
    import pandas as pd

    return pd.read_parquet(path).set_index("material_id")["compression_floor"].to_dict()
