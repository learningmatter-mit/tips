"""Inputs and retained records of single temperature states.

NPT writes ``input/supercell.extxyz``, ``input/source.json``, and ``config.json`` below the state
directory. The bundle keeps the averaged structure, from which FL starts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_gates import assess_npt
from .campaign_relaxation import _reference_label, _relaxation_enabled
from .campaign_settings import (
    DEFAULT_MAXIMUM_SUPERCELL_ATOMS,
    DatasetCampaignError,
    _calibration_tolerance,
    _contains_hydrogen,
    _npt_gate_settings,
    _stage_sample_stride,
    _stage_timestep_fs,
    _steps,
)
from .campaign_store import (
    _atoms_to_extxyz_bytes,
    _bundle_path,
    _load_base_cell,
    _material_identity,
    _write_bytes_once,
    _write_json_once,
)
from .fl_config import _CONFIG_FORMAT, NPTScientificRejection
from .retention import RetentionError, payload_bytes, put_state
from .spring_groups import SPRING_GROUP_ARRAY
from .symmetry_supercell import (
    SymmetrySupercellError,
    crystal_system_from_space_group,
    face_heights,
    requires_symmetry_aligned_supercell,
    shortest_lattice_translation,
    symmetry_compatible_supercell,
)


def _frenkel_ladd_config(
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    *,
    structure_path: Path,
    output_directory: Path,
    primitive_cell_volume_A3: float,
    npt_mode: str | None = None,
) -> dict[str, Any]:
    """Frenkel-Ladd configuration of a state: the NPT stage with ``npt_mode``, else fixed-cell FL."""

    settings = campaign["settings"]
    stage = "fl" if npt_mode is None else "npt"
    timestep_fs = _stage_timestep_fs(settings, stage, hydrogen=_contains_hydrogen(task))
    sample_stride = _stage_sample_stride(settings, timestep_fs)

    def steps(duration: str) -> int:
        return _steps(float(settings[duration]), timestep_fs)

    config: dict[str, Any] = {
        "format": _CONFIG_FORMAT,
        "structure": str(structure_path.resolve()),
        "output_directory": str(output_directory.resolve()),
        "temperature_K": float(condition["temperature_K"]),
        "timestep_fs": timestep_fs,
        "equilibration_steps": steps("endpoint_equilibration_ps"),
        "switching_steps": steps("switching_ps"),
        "model": settings["model"],
        "repeat": [1, 1, 1],
        "replicas": int(settings["replicas"]),
        "replicas_per_gpu": int(settings["replicas_per_gpu"]),
        "base_seed": int(condition["base_seed"]),
        "schedule": "polynomial",
        "cell_mode": "fixed" if npt_mode is None else "npt",
        "calibration": {
            "equilibration_steps": steps("calibration_equilibration_ps"),
            "sampling_steps": steps("calibration_sampling_ps"),
            "sample_stride": sample_stride,
            "temperature_damping_fs": float(settings["thermostat_damping_fs"]),
            "maximum_mean_site_displacement_A": _npt_gate_settings(campaign)["maximum_mean_site_displacement_A"],
            **_calibration_tolerance(campaign),
        },
        "primitive_cell_volume_A3": float(primitive_cell_volume_A3),
        "report_gibbs": True,
        "thermo_interval": 1000,
        "max_com_drift_A": 1.0e-6,
    }
    if stage == "fl" and settings.get("fl_langevin_gjf"):
        config["langevin_gjf"] = True
    pressure_GPa = float(condition.get("pressure_GPa", 0.0))
    if npt_mode is not None:
        config["npt"] = {
            "mode": npt_mode,
            "target_pressure_GPa": pressure_GPa,
            "equilibration_steps": steps("npt_equilibration_ps"),
            "sampling_steps": steps("npt_sampling_ps"),
            "sample_stride": sample_stride,
            "pressure_damping_fs": float(settings["pressure_damping_fs"]),
        }
    elif pressure_GPa:
        # Fixed-cell FL uses only this pressure, for G = F + P * V at the NPT mean cell.
        config["npt"] = {"target_pressure_GPa": pressure_GPa}
    return config


def _task_npt_mode(campaign: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    """NPT mode of a task, which must be the crystal system of its space group."""

    plan = task.get("npt") or {}
    if {campaign["settings"].get("npt_strain_policy"), plan.get("strain_policy")} != {"crystal-system"}:
        raise DatasetCampaignError(f"task has no crystal-system NPT policy: {task['mpid']}")
    expected = crystal_system_from_space_group(int(task["source"]["symmetry_orbits"]["space_group_number"]))
    if plan.get("mode") != expected:
        raise DatasetCampaignError(f"task NPT mode {plan.get('mode')!r} disagrees with {expected!r}: {task['mpid']}")
    return expected


def _common_npt_supercell_matrix(campaign: Mapping[str, Any], task: Mapping[str, Any]) -> np.ndarray | None:
    """Repeat matrix that all states of a material share, or None if its cell needs no alignment."""

    if not requires_symmetry_aligned_supercell(_task_npt_mode(campaign, task)):
        return None
    matrix = task["npt"].get("repeat_matrix")
    if matrix is None:
        raise DatasetCampaignError(f"task has no aligned-supercell repeat matrix: {task['mpid']}")
    return np.asarray(matrix, dtype=np.int64)


def _starting_cell(
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    structures: Mapping[str, np.ndarray],
    relaxed_references: Mapping[str, Any] | None,
) -> Any:
    """Base cell of a state with its spring groups, from the relaxed references or the QHA dataset."""

    label = _reference_label(condition)
    if relaxed_references is None:
        if condition["warm_start"]["selected_linear_strain"] is None:
            raise DatasetCampaignError(f"pressure reference {label!r} requires pre-NPT relaxation")
        base_cell = _load_base_cell(structures, label)
    elif label in relaxed_references:
        base_cell = relaxed_references[label].copy()
    else:
        raise DatasetCampaignError(f"pre-NPT relaxation has no {label!r} reference for {task['mpid']}")
    orbits = task["source"]["symmetry_orbits"]
    if not np.array_equal(base_cell.numbers, orbits["base_cell_atomic_numbers"]):
        raise DatasetCampaignError(f"atom order of {label!r} differs from center_second for {task['mpid']}")
    groups = np.asarray(orbits["base_cell_atom_spring_group_ids"], dtype=np.int64)
    base_cell.set_array(SPRING_GROUP_ARRAY, groups)
    return base_cell


def _npt_supercell(
    task: Mapping[str, Any], base_cell: Any, npt_mode: str, repeat_matrix: np.ndarray | None
) -> tuple[Any, dict[str, Any]]:
    """NPT supercell and its record: aligned with the barostat axes if the mode needs it, else the QHA cell."""

    from ase.build import make_supercell

    mpid = task["mpid"]
    orbits = task["source"]["symmetry_orbits"]
    target_A = float(task["supercell_target_A"])
    if not requires_symmetry_aligned_supercell(npt_mode):
        matrix = np.asarray(task["supercell_matrix"], dtype=np.int64)
        supercell = make_supercell(base_cell, matrix.T)
        if len(supercell) != int(task["supercell_natoms"]):
            raise DatasetCampaignError(
                f"supercell atom count mismatch for {mpid}: {len(supercell)} != {task['supercell_natoms']}"
            )
        return supercell, {
            "source": "qha-l22",
            "crystal_system": npt_mode,
            "lammps_npt_policy": npt_mode,
            "minimum_length_target_A": target_A,
            "source_qha_supercell_matrix": task["supercell_matrix"],
            "ase_supercell_matrix": matrix.T.tolist(),
            "supercell_atom_count": len(supercell),
            "primitive_cell_count": int(task["matrix_determinant"]) * int(orbits["translation_multiplicity"]),
            "minimum_face_height_A": float(np.min(face_heights(supercell.cell.array))),
            "shortest_lattice_translation_A": shortest_lattice_translation(supercell.cell.array),
        }

    # The relaxed reference decides these failures, so a retry cannot succeed and the state is rejected.
    try:
        supercell, aligned = symmetry_compatible_supercell(
            base_cell,
            minimum_length_A=target_A,
            symmetry_tolerance_A=float(orbits["symmetry_selection"]["selected_tolerance_A"]),
            repeat_matrix=repeat_matrix,
        )
    except SymmetrySupercellError as error:
        raise NPTScientificRejection(
            "symmetry-aligned-cell",
            f"cannot construct a symmetry-aligned NPT cell for {mpid}: {error}",
            diagnostics={"error": str(error), "expected_crystal_system": npt_mode},
        ) from error
    observed = aligned["crystal_system"]
    if observed != npt_mode:
        raise NPTScientificRejection(
            "symmetry-aligned-cell",
            f"aligned NPT cell changed crystal system for {mpid}",
            diagnostics={"expected_crystal_system": npt_mode, "observed_crystal_system": observed},
        )
    record = {key: value for key, value in aligned.items() if key != "spring_orbits"}
    record["source"] = "symmetry-aligned-conventional"
    record["matrix_scope"] = "archived-0-GPa-center"
    record["source_qha_supercell_matrix"] = task["supercell_matrix"]
    return supercell, record


def _materialize_state(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    structures: Mapping[str, np.ndarray],
    relaxed_references: Mapping[str, Any] | None,
    npt_supercell_matrix: np.ndarray | None,
) -> Path:
    """Write the NPT inputs of a state below ``root`` and return its configuration path."""

    base_cell = _starting_cell(task, condition, structures, relaxed_references)
    npt_mode = _task_npt_mode(campaign, task)
    supercell, npt_supercell = _npt_supercell(task, base_cell, npt_mode, npt_supercell_matrix)
    maximum_atoms = int(campaign["settings"].get("maximum_supercell_atoms", DEFAULT_MAXIMUM_SUPERCELL_ATOMS))
    target_A = float(task["supercell_target_A"])
    if len(supercell) > maximum_atoms:
        raise NPTScientificRejection(
            "supercell-atom-cap",
            f"{task['mpid']} requires {len(supercell)} atoms to meet the "
            f"{target_A:g} A cell target; cap is {maximum_atoms}",
            diagnostics={
                "required_supercell_atoms": len(supercell),
                "maximum_supercell_atoms": maximum_atoms,
                "minimum_supercell_length_A": target_A,
            },
        )
    state = root / str(condition["relative_directory"])
    structure_path = state / "input" / "supercell.extxyz"
    _write_bytes_once(structure_path, _atoms_to_extxyz_bytes(supercell))
    orbits = task["source"]["symmetry_orbits"]
    multiplicity = int(orbits["translation_multiplicity"])
    base_cell_volume_A3 = float(base_cell.get_volume())
    primitive_cell_volume_A3 = base_cell_volume_A3 / multiplicity
    source = "qha-dataset" if relaxed_references is None else "microuma-symmetry-relaxed"
    if npt_supercell_matrix is not None:
        source += "+symmetry-aligned-conventional"
    source_record = {
        "mpid": task["mpid"],
        "composition": task["composition"],
        "temperature_K": condition["temperature_K"],
        **({"pressure_GPa": condition["pressure_GPa"]} if "pressure_GPa" in condition else {}),
        "warm_start": condition["warm_start"],
        "npt_reference": {**_npt_reference(condition), "source": source},
        "npt_strain": dict(task["npt"]),
        "supercell_matrix": task["supercell_matrix"],
        "npt_supercell": npt_supercell,
        "base_cell_volume_A3": base_cell_volume_A3,
        "primitive_cell_volume_A3": primitive_cell_volume_A3,
        "translation_multiplicity": multiplicity,
        "supercell_atoms": len(supercell),
        "symmetry_orbits": orbits,
    }
    _write_json_once(state / "input" / "source.json", source_record)
    config = _frenkel_ladd_config(
        campaign,
        task,
        condition,
        structure_path=structure_path,
        output_directory=state / "run",
        primitive_cell_volume_A3=primitive_cell_volume_A3,
        npt_mode=npt_mode,
    )
    config_path = state / "config.json"
    _write_json_once(config_path, config)
    return config_path


def _npt_reference(condition: Mapping[str, Any]) -> dict[str, Any]:
    strain = condition["warm_start"]["selected_linear_strain"]
    return {
        "source": "microuma-symmetry-relaxed",
        "relative_qha_linear_strain": None if strain is None else float(strain),
        "relaxed_reference_label": _reference_label(condition),
    }


def _put_bundle_state(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    payloads: Mapping[str, bytes] | None = None,
) -> None:
    """Merge an ``npt`` or ``fl`` record into the bundle, with the settings of the state."""

    metadata = {
        "base_seed": int(condition["base_seed"]),
        "model": str(campaign["settings"]["model"]),
        "settings": dict(campaign["settings"]),
        "warm_start": dict(condition["warm_start"]),
        "npt": dict(task["npt"]),
    }
    if "pressure_GPa" in condition:
        metadata["pressure_GPa"] = float(condition["pressure_GPa"])
    if _relaxation_enabled(campaign):
        metadata["npt_reference"] = _npt_reference(condition)
    try:
        put_state(
            _bundle_path(root, task),
            material=_material_identity(task),
            temperature_K=float(condition["temperature_K"]),
            record={"metadata": metadata, **record},
            payloads=payloads,
        )
    except RetentionError as error:
        raise DatasetCampaignError(str(error)) from error


def _persist_npt_handoff(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    state: Path,
    npt: Mapping[str, Any],
) -> None:
    """Gate a completed NPT stage and keep its averaged structure and last snapshot in the bundle."""

    stage = state / "run" / "01-npt"
    gate = assess_npt(
        npt,
        stage / "cell_samples.dat",
        mode=_task_npt_mode(campaign, task),
        **_npt_gate_settings(campaign),
    )
    cell = np.asarray(npt["averaged_cell_A"], dtype=np.float64)
    source = json.loads((state / "input" / "source.json").read_text(encoding="utf-8"))
    primitive_cells = int(source["npt_supercell"]["primitive_cell_count"])
    record = {
        "status": "passed" if gate["passed"] else "rejected",
        "averaged_cell_A": cell.tolist(),
        "primitive_cell_volume_A3": float(np.linalg.det(cell) / primitive_cells),
        "mean_pressure_GPa": float(npt["mean_pressure_GPa"]),
        "sample_count": int(npt["sample_count"]),
        "strain_policy": dict(task["npt"]),
        "npt_supercell": dict(source["npt_supercell"]),
        "site_motion": dict(npt["site_motion"]),
        "gate": gate,
    }
    payloads = {
        "fl_reference_extxyz": (stage / "fl-reference.extxyz").read_bytes(),
        "final_npt_snapshot_lammps": (stage / "final.dump").read_bytes(),
    }
    _put_bundle_state(root, campaign, task, condition, {"npt": record}, payloads=payloads)


def _materialize_fl_handoff(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    bundle_state: Mapping[str, Any],
    payloads: Mapping[str, np.ndarray],
) -> Path:
    """Write the FL inputs of an accepted NPT state below ``root`` and return its configuration path."""

    npt = bundle_state.get("npt")
    if npt is None or npt.get("status") != "passed":
        raise DatasetCampaignError("FL task has no accepted NPT state in its bundle")
    structure_path = root / "input" / "fl-reference.extxyz"
    try:
        reference = payload_bytes(payloads, bundle_state["payloads"]["fl_reference_extxyz"])
    except RetentionError as error:
        raise DatasetCampaignError(str(error)) from error
    _write_bytes_once(structure_path, reference)
    config = _frenkel_ladd_config(
        campaign,
        task,
        condition,
        structure_path=structure_path,
        output_directory=root / "run",
        primitive_cell_volume_A3=float(npt["primitive_cell_volume_A3"]),
    )
    config_path = root / "config.json"
    _write_json_once(config_path, config)
    return config_path


def _pick(record: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: record[key] for key in keys if key in record}


def _compact_fl_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Parts of a Frenkel-Ladd result that the bundle keeps."""

    diagnostics = result.get("diagnostics", {})
    calibration = diagnostics.get("calibration")
    if calibration is not None:
        calibration = _pick(
            calibration,
            (
                "msd_by_spring_type_A2",
                "atom_counts_by_spring_type",
                "spring_constants_eV_A2",
                "spring_type_labels",
                "type_elements",
                "diagnostics",
            ),
        )
    replica_keys = (
        "replica",
        "seed",
        "forward_work_eV",
        "backward_work_eV",
        "delta_free_energy_eV",
        "dissipation_eV",
        "center_of_mass_drift_A",
        "maximum_site_displacement_A",
        "migrated_atom_count",
        "stable_site_identity",
    )
    return {
        "status": "complete",
        "atom_count": int(result["atom_count"]),
        "primitive_cell_volume_A3": float(result["primitive_cell_volume_A3"]),
        "supercell_volume_A3": float(result["supercell_volume_A3"]),
        "prepared_cell_A": result.get("prepared_cell_A"),
        "spring_type_labels": result.get("spring_type_labels"),
        "type_elements": result.get("type_elements"),
        "spring_grouping": result.get("spring_grouping"),
        "spring_constants_eV_A2": result["spring_constants_eV_A2"],
        "calibration": calibration,
        "replicas": [_pick(replica, replica_keys) for replica in result.get("replicas", [])],
        "work": result["work"],
        "free_energy": result["free_energy"],
        "diagnostics": _pick(diagnostics, ("maximum_center_of_mass_drift_A", "maximum_site_displacement_A")),
    }
