"""Create a campaign: select the materials and states and write the indexed NPT task manifest."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_sampling import (
    StateSampling,
    _formula_shard,
    _reduced_formula,
    _warm_start,
    load_state_list,
)
from .campaign_settings import (
    CAMPAIGN_FORMAT,
    DEFAULT_FL_GATE_SETTINGS,
    DEFAULT_MAXIMUM_SUPERCELL_ATOMS,
    DEFAULT_NPT_GATE_SETTINGS,
    DatasetCampaignError,
    _default_pre_npt_relaxation,
    _positive,
    _positive_int,
    _steps,
    _validate_stage_timesteps,
)
from .campaign_store import (
    QHA_DATASET_LAYOUT,
    _iter_dataset_rows,
    _load_base_cell,
    _read_archive,
    _write_indexed_jsonl,
)
from .fl_records import _atomic_json
from .retention import material_bucket, temperature_key
from .spring_groups import (
    SYMMETRY_SELECTION_RULE,
    SYMMETRY_TOLERANCES_A,
    SpringGroupingError,
    spglib_version,
    symmetry_spring_groups,
)
from .symmetry_supercell import (
    SymmetrySupercellError,
    crystal_system_from_space_group,
    requires_symmetry_aligned_supercell,
    symmetry_compatible_repeat_matrix,
)


def _npt_cell_plan(center: Any, symmetry_orbits: Mapping[str, Any], minimum_length_A: float) -> dict[str, Any]:
    """NPT mode of a material and, when its crystal system needs an aligned cell, the repeat matrix.

    The matrix is sized on the relaxed 0 GPa center and used at every temperature and pressure.
    """

    crystal_system = crystal_system_from_space_group(int(symmetry_orbits["space_group_number"]))
    plan: dict[str, Any] = {
        "strain_policy": "crystal-system",
        "crystal_system": crystal_system,
        "mode": crystal_system,
    }
    if requires_symmetry_aligned_supercell(crystal_system):
        plan["repeat_matrix"] = symmetry_compatible_repeat_matrix(
            {"center_second": center},
            minimum_length_A=minimum_length_A,
            symmetry_tolerance_A=float(symmetry_orbits["symmetry_selection"]["selected_tolerance_A"]),
        ).tolist()
    return plan


def _select_rows(
    rows: Iterable[Mapping[str, Any]],
    sampling: StateSampling,
    *,
    require_qha: bool,
    require_stable_center: bool,
    material_ids: set[str] | None,
    limit: int | None,
    formula_shard: tuple[int, int] | None,
) -> Iterable[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Yield the dataset rows that pass the filters, with their parsed QHA result."""

    selected = 0
    for row in rows:
        if material_ids is not None and str(row["mpid"]) not in material_ids:
            continue
        if not sampling.includes(row):
            continue
        if formula_shard is not None:
            index, count = formula_shard
            if _formula_shard(_reduced_formula(str(row["composition"])), count) != index:
                continue
        if require_qha and row.get("qha_available") is not True:
            continue
        result = json.loads(str(row["result_json"]))
        if require_stable_center and result.get("fit_domain", {}).get("center_class") != "stable":
            continue
        if limit is not None and selected >= limit:
            return
        yield row, result
        selected += 1


def _material_task(
    dataset_root: Path,
    row: Mapping[str, Any],
    result: Mapping[str, Any],
    sampling: StateSampling,
    symmetry_tolerance_A: float | None,
    first_state_index: int,
) -> dict[str, Any]:
    """NPT task of one material: its supercell, symmetry orbits, and states with their warm starts."""

    mpid = str(row["mpid"])
    matrix = np.asarray(result["supercell"]["phonopy_matrix"], dtype=np.int64)
    if matrix.shape != (3, 3) or round(abs(np.linalg.det(matrix))) != int(row["matrix_determinant"]):
        raise DatasetCampaignError(f"invalid supercell matrix for {mpid}")
    offsets = {key: int(row[key]) for key in ("structures_offset", "structures_length")}
    center = _load_base_cell(_read_archive(dataset_root, "structures", *offsets.values()), "center_second")
    target_A = float(result["supercell"]["target_A"])
    try:
        _, symmetry_orbits = symmetry_spring_groups(center, symmetry_tolerance_A)
        npt_plan = _npt_cell_plan(center, symmetry_orbits, target_A)
    except (SpringGroupingError, SymmetrySupercellError) as error:
        raise DatasetCampaignError(f"cannot prepare the NPT cell of {mpid}: {error}") from error
    has_qha = row.get("qha_available") is True
    qha = _read_archive(dataset_root, "qha", int(row["qha_offset"]), int(row["qha_length"])) if has_qha else None
    conditions = []
    for index, (temperature_K, pressure_GPa) in enumerate(sampling.states(row), start=first_state_index):
        seed = sampling.base_seed + 997 * index
        if seed + 10_000 + 3 * 104_729 >= 900_000_000:
            raise DatasetCampaignError("campaign seed range exceeds the LAMMPS limit")
        directory = Path("states") / material_bucket(mpid) / mpid / temperature_key(temperature_K)
        condition = {
            "temperature_K": temperature_K,
            "relative_directory": str(directory),
            "base_seed": seed,
            "warm_start": _warm_start(qha, temperature_K, pressure_GPa),
        }
        if sampling.samples_pressure:
            condition["pressure_GPa"] = pressure_GPa
        conditions.append(condition)
    fit_domain = result.get("fit_domain", {})
    return {
        "mpid": mpid,
        "composition": str(row["composition"]),
        "source_row_index": int(row["row_index"]),
        "source": {
            **offsets,
            "center_class": fit_domain.get("center_class"),
            "qha_fit_available": bool(row.get("qha_available")),
            "qha_unavailable_reason": None if has_qha else fit_domain.get("outcome"),
            "symmetry_orbits": {**symmetry_orbits, "reference_structure_label": "center_second"},
        },
        "supercell_matrix": matrix.tolist(),
        "supercell_natoms": int(row["supercell_natoms"]),
        "matrix_determinant": int(row["matrix_determinant"]),
        "supercell_target_A": target_A,
        "npt": npt_plan,
        "conditions": conditions,
    }


def _campaign_records(
    dataset_root: Path, sampling: StateSampling, symmetry_tolerance_A: float | None, **filters: Any
) -> Iterable[dict[str, Any]]:
    """Yield the NPT task of every selected material. ``filters`` go to :func:`_select_rows`."""

    materials = states = 0
    for row, result in _select_rows(_iter_dataset_rows(dataset_root), sampling, **filters):
        task = _material_task(dataset_root, row, result, sampling, symmetry_tolerance_A, states)
        materials += 1
        states += len(task["conditions"])
        yield task
    if sampling.listed is not None and materials != len(sampling.listed):
        raise DatasetCampaignError(
            f"state list names {len(sampling.listed)} materials but only {materials} were selected; "
            "check that every listed material is in the dataset and passes its filters"
        )


def _open_dataset(dataset_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Path and record count of a QHA dataset."""

    dataset = Path(dataset_root).expanduser().resolve(strict=True)
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetCampaignError(f"missing QHA dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not str(manifest.get("format", "")).endswith(QHA_DATASET_LAYOUT):
        raise DatasetCampaignError("unsupported QHA dataset format")
    return {"path": str(dataset), "record_count": int(manifest["record_count"])}


def _spring_grouping(symmetry_tolerance_A: float | None) -> dict[str, Any]:
    """Record of how the campaign groups the atoms."""

    automatic = symmetry_tolerance_A is None
    return {
        "method": "spglib-crystallographic-orbits",
        "spglib_version": spglib_version(),
        "reference_structure_label": "center_second",
        "symmetry_selection": {
            "evaluated_tolerances_A": list(SYMMETRY_TOLERANCES_A) if automatic else [symmetry_tolerance_A],
            "rule": SYMMETRY_SELECTION_RULE if automatic else "explicit-fixed-tolerance",
        },
        "spring_group_ids": "one-based-contiguous-by-minimum-base-cell-index",
    }


def _existing_campaign(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """Return the campaign recorded at ``path`` if it has the same inputs."""

    if not path.exists():
        return None
    existing = json.loads(path.read_text(encoding="utf-8"))
    # The FL gate may be revised after initialization, so it does not identify the campaign.
    recorded = {**existing, "settings": {**existing.get("settings", {}), "fl_gate": None}}
    requested = {**identity, "settings": {**identity["settings"], "fl_gate": None}}
    for count in ("npt_material_tasks", "npt_state_tasks"):
        recorded.pop(count, None)
    if recorded != requested:
        raise DatasetCampaignError(f"campaign already exists with different inputs: {path.parent}")
    return existing


def _listed_states(state_list: str | os.PathLike[str] | None, replaced: Mapping[str, Any]) -> tuple[Any, Any]:
    """States of a state list and their summary, which exclude the ``replaced`` options."""

    if state_list is None:
        return None, None
    given = [name for name, value in replaced.items() if value is not None]
    if given:
        raise DatasetCampaignError(f"state_list replaces {', '.join(given)}")
    return load_state_list(state_list)


def initialize_campaign(
    dataset_root: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    *,
    temperatures_K: Sequence[float] | None = None,
    temperature_fractions: Sequence[float] | None = None,
    require_qha: bool = False,
    require_stable_center: bool = False,
    material_ids: Sequence[str] | None = None,
    limit: int | None = None,
    model: str = "omat-uma50",
    npt_equilibration_ps: float = 20.0,
    npt_sampling_ps: float = 40.0,
    calibration_equilibration_ps: float = 5.0,
    calibration_sampling_ps: float = 10.0,
    endpoint_equilibration_ps: float = 5.0,
    switching_ps: float = 30.0,
    replicas: int = 3,
    replicas_per_gpu: int = 3,
    maximum_supercell_atoms: int = DEFAULT_MAXIMUM_SUPERCELL_ATOMS,
    timestep_fs: float = 1.0,
    base_seed: int = 1_000_003,
    symmetry_tolerance_A: float | None = None,
    pressure_range_GPa: Sequence[float] | None = None,
    npt_timestep_fs: float | None = None,
    hydrogen_timestep_fs: float | None = None,
    fl_langevin_gjf: bool = False,
    melting_point_factor: float | None = None,
    seed_by_formula: bool = False,
    formula_shard: Sequence[int] | None = None,
    state_list: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Create a campaign from a QHA dataset and return its manifest.

    Temperatures are drawn, one per stratum, on [100 K, Tm + 500 K], or on [100 K, factor Tm] with
    ``melting_point_factor``, which skips materials with Tm at or below 100 K. ``pressure_range_GPa``
    draws one pressure per state. ``seed_by_formula`` gives polymorphs the same states.
    ``formula_shard`` (index, count) splits a dataset without dividing a formula. ``state_list``
    names a file of explicit states (:func:`load_state_list`) that replaces all of these.

    ``timestep_fs`` applies to calibration and switching, ``npt_timestep_fs`` to NPT, and
    ``hydrogen_timestep_fs`` caps both for materials with hydrogen.
    """

    replaced = {
        "formula_shard": formula_shard,
        "limit": limit,
        "material_ids": material_ids,
        "melting_point_factor": melting_point_factor,
        "pressure_range_GPa": pressure_range_GPa,
        "seed_by_formula": seed_by_formula or None,
        "temperature_fractions": temperature_fractions,
        "temperatures_K": temperatures_K,
    }
    listed, listed_summary = _listed_states(state_list, replaced)
    sampling = StateSampling(
        base_seed=_positive_int(base_seed, "base_seed"),
        temperatures_K=temperatures_K,
        temperature_fractions=None if temperatures_K is not None else temperature_fractions,
        melting_point_factor=melting_point_factor,
        pressure_range_GPa=pressure_range_GPa,
        seed_by_formula=seed_by_formula,
        listed=listed,
        listed_summary=listed_summary,
    )
    dataset = _open_dataset(dataset_root)
    if symmetry_tolerance_A is not None:
        symmetry_tolerance_A = _positive(symmetry_tolerance_A, "symmetry_tolerance_A")
    selection = {
        "required_center_class": "stable" if require_stable_center else None,
        "require_qha": bool(require_qha),
        "material_ids": None if material_ids is None else sorted(set(material_ids)),
        "limit": limit,
        **sampling.record(),
    }
    if formula_shard is not None:
        index, count = (int(value) for value in formula_shard)
        if not 0 <= index < count:
            raise DatasetCampaignError("formula_shard must satisfy 0 <= index < count")
        formula_shard = (index, count)
        selection["formula_shard"] = {
            "index": index,
            "count": count,
            "rule": "sha256(reduced formula, elements sorted) mod count",
        }

    timestep_fs = _positive(timestep_fs, "timestep_fs")
    settings = {
        "model": str(model),
        "timestep_fs": timestep_fs,
        "npt_strain_policy": "crystal-system",
        "npt_equilibration_ps": _positive(npt_equilibration_ps, "npt_equilibration_ps"),
        "npt_sampling_ps": _positive(npt_sampling_ps, "npt_sampling_ps"),
        "calibration_equilibration_ps": _positive(calibration_equilibration_ps, "calibration_equilibration_ps"),
        "calibration_sampling_ps": _positive(calibration_sampling_ps, "calibration_sampling_ps"),
        "endpoint_equilibration_ps": _positive(endpoint_equilibration_ps, "endpoint_equilibration_ps"),
        "switching_ps": _positive(switching_ps, "switching_ps"),
        "replicas": _positive_int(replicas, "replicas"),
        "replicas_per_gpu": _positive_int(replicas_per_gpu, "replicas_per_gpu"),
        "maximum_supercell_atoms": _positive_int(maximum_supercell_atoms, "maximum_supercell_atoms"),
        "base_seed": sampling.base_seed,
        "target_pressure_GPa": None if sampling.samples_pressure else 0.0,
        # Samples 0.1 ps apart, counted in steps of timestep_fs.
        "npt_sample_stride": _steps(0.1, timestep_fs),
        "thermostat_damping_fs": 100.0,
        "pressure_damping_fs": 1000.0,
        "npt_gate": dict(DEFAULT_NPT_GATE_SETTINGS),
        "fl_gate": dict(DEFAULT_FL_GATE_SETTINGS),
        "pre_npt_relaxation": _default_pre_npt_relaxation(),
    }
    if npt_timestep_fs is not None:
        settings["npt_timestep_fs"] = _positive(npt_timestep_fs, "npt_timestep_fs")
    if hydrogen_timestep_fs is not None:
        settings["hydrogen_timestep_fs"] = _positive(hydrogen_timestep_fs, "hydrogen_timestep_fs")
    if fl_langevin_gjf:
        settings["fl_langevin_gjf"] = True
    _validate_stage_timesteps(settings)
    if settings["replicas_per_gpu"] > settings["replicas"]:
        raise DatasetCampaignError("replicas_per_gpu must not exceed replicas")

    identity = {
        "format": CAMPAIGN_FORMAT,
        "dataset": dataset,
        "selection": selection,
        "settings": settings,
        "spring_grouping": _spring_grouping(symmetry_tolerance_A),
    }
    root = Path(output_root).expanduser().resolve()
    manifest_path = root / "campaign.json"
    existing = _existing_campaign(manifest_path, identity)
    if existing is not None:
        return existing
    if root.exists() and any(root.iterdir()):
        raise DatasetCampaignError(f"refusing to initialize nonempty campaign root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    records = _campaign_records(
        Path(dataset["path"]),
        sampling,
        symmetry_tolerance_A,
        require_qha=require_qha,
        require_stable_center=require_stable_center,
        material_ids=None if material_ids is None else set(material_ids),
        limit=limit,
        formula_shard=formula_shard,
    )
    task_count = _write_indexed_jsonl(root, "npt", records)
    if task_count == 0:
        raise DatasetCampaignError("selection produced no material tasks")
    identity["npt_material_tasks"] = task_count
    identity["npt_state_tasks"] = sampling.state_count(task_count)
    _atomic_json(manifest_path, identity)
    (root / "logs").mkdir()
    (root / "tmp").mkdir()
    return identity
