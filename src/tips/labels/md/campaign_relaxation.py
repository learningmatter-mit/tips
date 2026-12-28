"""Relax a material's NPT starting structures with microUMA and keep them in its bundle."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_sampling import _pressure_label, _strain_label
from .campaign_settings import DatasetCampaignError
from .campaign_store import (
    _atoms_from_extxyz_bytes,
    _atoms_to_extxyz_bytes,
    _bundle_metadata,
    _bundle_path,
    _bundle_payloads,
    _load_base_cell,
    _put_material_record,
)
from .fl_lammps_run import _resolve_model
from .relaxation import (
    RelaxationConvergenceError,
    RelaxationSettings,
    relax_frenkel_ladd_references,
)
from .retention import RetentionError, payload_bytes
from .spring_groups import SPRING_GROUP_ARRAY, SpringGroupingError, symmetry_spring_groups


def _make_pre_npt_calculator(model: str) -> Any:
    """ASE calculator of a pretrained microUMA model or a weights file."""

    from tips.microuma.native import NativeMicroUMACalculator
    from tips.microuma.pretrained import native_library_path

    return NativeMicroUMACalculator(
        core_path=native_library_path(),
        weights_path=_resolve_model(model),
        device=0,
        neighbor_backend="auto",
    )


def _relaxation_enabled(campaign: Mapping[str, Any]) -> bool:
    configured = campaign["settings"].get("pre_npt_relaxation")
    return isinstance(configured, Mapping) and configured.get("enabled") is True


def _pre_npt_settings(campaign: Mapping[str, Any], task: Mapping[str, Any]) -> RelaxationSettings:
    """Relaxation settings of a campaign, at the symmetry tolerance selected for the material."""

    configured = campaign["settings"]["pre_npt_relaxation"]
    values = {name: configured.get(name, default) for name, default in asdict(RelaxationSettings()).items()}
    selection = task["source"]["symmetry_orbits"]["symmetry_selection"]
    values["symmetry_symprec_A"] = selection["selected_tolerance_A"]
    try:
        return RelaxationSettings(**values)
    except (TypeError, ValueError) as error:
        raise DatasetCampaignError(f"invalid pre-NPT relaxation settings for {task['mpid']}") from error


def _reference_label(condition: Mapping[str, Any]) -> str:
    """Label of the relaxed reference that a state starts from."""

    warm_start = condition["warm_start"]
    strain = warm_start["selected_linear_strain"]
    if strain is None:
        return _pressure_label(float(warm_start["selected_reference_pressure_GPa"]))
    return _strain_label(float(strain))


def _pre_npt_references(task: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Strains and pressures (GPa) of the references that the states of a material start from."""

    strains: dict[str, float] = {}
    pressures: dict[str, float] = {}
    for condition in task["conditions"]:
        warm_start = condition["warm_start"]
        strain = warm_start["selected_linear_strain"]
        references = pressures if strain is None else strains
        value = float(warm_start["selected_reference_pressure_GPa"] if strain is None else strain)
        label = _reference_label(condition)
        if not math.isclose(references.setdefault(label, value), value, rel_tol=0.0, abs_tol=1.0e-12):
            raise DatasetCampaignError(f"conflicting warm-start label {label!r}")
    return strains, pressures


def _relaxed_orbit_metadata(
    structures: Mapping[str, Any], task: Mapping[str, Any], tolerance_A: float
) -> dict[str, Any]:
    """Check that relaxation kept every spring group, label the atoms, and return the center's symmetry."""

    source = task["source"]["symmetry_orbits"]
    expected = np.asarray(source["base_cell_atom_spring_group_ids"], dtype=np.int64)
    multiplicity = int(source["translation_multiplicity"])

    def failure(label: str, reason: str, **details: Any) -> RelaxationConvergenceError:
        return RelaxationConvergenceError(label, {"reason": reason, "mpid": str(task["mpid"]), **details})

    symmetry = {}
    for label, atoms in structures.items():
        if not np.array_equal(atoms.numbers, source["base_cell_atomic_numbers"]):
            raise failure(label, "atom-order-changed")
        try:
            observed, symmetry[label] = symmetry_spring_groups(atoms, tolerance_A)
        except SpringGroupingError as error:
            raise failure(label, "relaxed-symmetry-unresolved", message=str(error)) from error
        for group in np.unique(expected):
            if len(np.unique(observed[expected == group])) != 1:
                raise failure(label, "pinned-symmetry-orbit-split", source_spring_group=int(group))
        observed_multiplicity = int(symmetry[label]["translation_multiplicity"])
        if observed_multiplicity != multiplicity:
            raise failure(
                label,
                "translation-multiplicity-changed",
                source_translation_multiplicity=multiplicity,
                relaxed_translation_multiplicity=observed_multiplicity,
            )
        atoms.set_array(SPRING_GROUP_ARRAY, expected.copy())
    return symmetry["center"]


def _retained_references(root: Path, task: Mapping[str, Any], labels: list[str]) -> dict[str, Any] | None:
    """Relaxed references of an earlier run. Raises if that run rejected the material."""

    metadata = _bundle_metadata(root, task)
    retained = {} if metadata is None else metadata.get("pre_npt_relaxation", {})
    if retained.get("status") == "rejected":
        rejection = retained["rejection"]
        raise RelaxationConvergenceError(rejection.get("label", "unknown"), rejection.get("diagnostics", {}))
    if retained.get("status") != "complete":
        return None
    payloads = _bundle_payloads(root, task)
    try:
        names = {"center": retained["center"], **{label: retained["references"][label] for label in labels}}
        return {
            label: _atoms_from_extxyz_bytes(payload_bytes(payloads, retained["payloads"][name]))
            for label, name in names.items()
        }
    except (KeyError, RetentionError) as error:
        raise DatasetCampaignError(f"incomplete pre-NPT relaxation in {_bundle_path(root, task)}: {error}") from error


def _ensure_pre_npt_relaxation(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    structures: Mapping[str, np.ndarray],
) -> dict[str, Any] | None:
    """Relaxed references by label, computed once per material, or None if the campaign skips relaxation."""

    if not _relaxation_enabled(campaign):
        return None
    settings = _pre_npt_settings(campaign, task)
    strains, pressures = _pre_npt_references(task)
    labels = [*strains, *pressures]
    retained = _retained_references(root, task, labels)
    if retained is not None:
        return retained

    source = task["source"]["symmetry_orbits"]
    center = _load_base_cell(structures, "center_second")
    center.set_array(SPRING_GROUP_ARRAY, np.asarray(source["base_cell_atom_spring_group_ids"], dtype=np.int64))
    model = str(campaign["settings"]["model"])
    with contextlib.closing(_make_pre_npt_calculator(model)) as calculator:
        relaxed, diagnostics = relax_frenkel_ladd_references(
            center, calculator, strains, pressures_GPa=pressures, settings=settings
        )
    symmetry = _relaxed_orbit_metadata(relaxed, task, settings.symmetry_symprec_A)
    names = {label: f"reference__{label}" for label in labels}
    names.update({label: "relaxed_center" for label, strain in strains.items() if abs(strain) <= 1.0e-15})
    references = {"relaxed_center": relaxed["center"]}
    for label in labels:
        references.setdefault(names[label], relaxed[label])
    record = {
        "status": "complete",
        "model": model,
        "source_structure_label": "center_second",
        "center": "relaxed_center",
        "references": names,
        "symmetry": {
            "pinned_tolerance_A": settings.symmetry_symprec_A,
            "input_space_group_number": int(source["space_group_number"]),
            "relaxed_center_space_group_number": int(symmetry["space_group_number"]),
            "spring_orbits_preserved": True,
        },
        "diagnostics": diagnostics,
    }
    payloads = {name: _atoms_to_extxyz_bytes(atoms) for name, atoms in references.items()}
    _put_material_record(root, task, "pre_npt_relaxation", record, payloads)
    return {label: relaxed[label] for label in labels}
