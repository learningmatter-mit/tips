"""Run the switching replicas and combine their works into a free energy."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .fl_config import FLScientificRejection, FrenkelLaddConfig, FrenkelLaddError
from .fl_lammps_run import _run_lammps, _validate_stage_performance
from .fl_records import _atomic_json, _update_stage
from .fl_stage_output import _switching_stage_result
from .fl_thermodynamics import (
    GPA_ANGSTROM3_TO_EV,
    _numeric_array,
    _sample_statistics,
    center_of_mass_correction,
    einstein_free_energy,
    switching_free_energy,
)

logger = logging.getLogger(__name__)

_RUN_FORMAT = "microuma-frenkel-ladd-run-v1"


def _site_loss_reason(hydrogen_group_exchange: bool) -> str:
    return "switching-hydrogen-group-exchange" if hydrogen_group_exchange else "switching-site-identity-loss"


def _aggregate_replica_performance(replicas: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Timing statistics over the replicas that recorded their performance."""

    records = [item["performance"] for item in replicas if isinstance(item.get("performance"), Mapping)]
    if not records:
        return None
    metrics = (
        "process_wall_seconds",
        "loop_seconds",
        "steps_per_second",
        "atom_steps_per_second",
        "simulated_ns_per_day",
    )
    values = {metric: [float(record[metric]) for record in records] for metric in metrics}
    return {
        **{metric: _sample_statistics(values[metric]) for metric in metrics},
        "replicas_with_timing": len(records),
        "total_process_wall_seconds": float(sum(values["process_wall_seconds"])),
    }


@dataclass(frozen=True)
class _SwitchingTask:
    replica_name: str
    stage_directory: Path
    input_path: Path


def _execute_switching_replica(
    task: _SwitchingTask,
    *,
    runtime: Mapping[str, Any],
    config: FrenkelLaddConfig,
    masses_by_type: Sequence[float],
    type_elements: Sequence[str],
    expected_atoms: int,
) -> dict[str, Any]:
    """Run one replica, check its center of mass and reference sites, and record the outcome."""

    result: dict[str, Any] | None = None
    try:
        performance = _run_lammps(runtime, config, task.input_path, task.stage_directory)
        _validate_stage_performance(
            performance,
            expected_steps=2 * (config.equilibration_steps + config.switching_steps),
            expected_atoms=expected_atoms,
        )
        result = _switching_stage_result(task.stage_directory, masses_by_type, type_elements, expected_atoms)
        result["performance"] = performance
        if result["center_of_mass_drift_A"] > config.max_com_drift_A:
            raise FrenkelLaddError(
                f"{task.replica_name} center of mass drifted "
                f"{result['center_of_mass_drift_A']:.6g} A, above the "
                f"{config.max_com_drift_A:.6g} A limit"
            )
        if result["migrated_atom_count"]:
            raise FLScientificRejection(
                _site_loss_reason(result["hydrogen_group_exchange"]),
                f"{task.replica_name} ended with {result['migrated_atom_count']} atoms nearer "
                "another reference site than their own",
                diagnostics={
                    "replica": task.replica_name,
                    "migrated_atom_count": result["migrated_atom_count"],
                    "maximum_site_displacement_A": result["maximum_site_displacement_A"],
                },
            )
        _atomic_json(task.stage_directory / "result.json", result)
        _update_stage(task.stage_directory, status="complete", result=result, error=None)
        return result
    except Exception as error:
        updates: dict[str, Any] = {} if result is None else {"result": result}
        if isinstance(error, FLScientificRejection):
            updates.update(status="rejected", rejection=error.to_dict(), error=None)
        else:
            updates.update(status="failed", error=f"{type(error).__name__}: {error}")
        _update_stage(task.stage_directory, **updates)
        raise


def _raise_batch_errors(errors: Mapping[str, Exception]) -> None:
    """Combine the errors of concurrent replicas. A scientific rejection outranks a failure."""

    rejections = {name: error for name, error in errors.items() if isinstance(error, FLScientificRejection)}
    failures = {name: error for name, error in errors.items() if name not in rejections}
    if rejections:
        diagnostics: dict[str, Any] = {
            "rejected_replica_count": len(rejections),
            "replicas": [{"replica": name, **error.to_dict()} for name, error in sorted(rejections.items())],
        }
        if failures:
            diagnostics["concurrent_technical_failures"] = [
                {"replica": name, "error_type": type(error).__name__, "message": str(error)}
                for name, error in sorted(failures.items())
            ]
        hydrogen_only = all(error.reason == _site_loss_reason(True) for error in rejections.values())
        raise FLScientificRejection(
            _site_loss_reason(hydrogen_only),
            f"{len(rejections)} switching replica(s) lost reference-site identity",
            diagnostics=diagnostics,
        ) from next(iter(rejections.values()))
    if failures:
        details = "; ".join(f"{name}: {error}" for name, error in sorted(failures.items()))
        raise FrenkelLaddError(
            "one or more concurrent switching replicas failed; completed replicas were "
            f"preserved and a rerun will resume incomplete stages: {details}"
        ) from next(iter(failures.values()))


def _execute_switching_tasks(tasks: Sequence[_SwitchingTask], *, workers: int, **settings: Any) -> None:
    """Run the replicas, ``workers`` at a time. ``settings`` go to :func:`_execute_switching_replica`."""

    if workers == 1:
        for task in tasks:
            _execute_switching_replica(task, **settings)
        return
    for offset in range(0, len(tasks), workers):
        errors: dict[str, Exception] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="microuma-fl") as executor:
            futures = {
                executor.submit(_execute_switching_replica, task, **settings): task.replica_name
                for task in tasks[offset : offset + workers]
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    logger.debug("Replica %s failed", futures[future], exc_info=True)
                    errors[futures[future]] = error
        _raise_batch_errors(errors)


def _load_replicas(root: Path, expected_replicas: int) -> list[dict[str, Any]]:
    """Read the completed replicas and recompute their free energies from the works."""

    paths = sorted((root / "03-switching").glob("replica-*/result.json"))
    if len(paths) != expected_replicas:
        raise FrenkelLaddError(f"expected {expected_replicas} completed switching replicas, found {len(paths)}")
    replicas = []
    for path in paths:
        replica = json.loads(path.read_text(encoding="utf-8"))
        try:
            estimate = switching_free_energy(replica["forward_work_eV"], replica["backward_work_eV"])
        except (KeyError, TypeError, ValueError) as error:
            raise FrenkelLaddError(f"invalid switching result: {path}") from error
        replica["delta_free_energy_eV"] = estimate.delta_free_energy_eV
        replica["dissipation_eV"] = estimate.dissipation_eV
        stage_path = path.with_name("stage.json")
        if stage_path.is_file():
            stage = json.loads(stage_path.read_text(encoding="utf-8"))
            if stage.get("status") != "complete":
                raise FrenkelLaddError(f"switching stage is not complete: {path.parent}")
            replica.setdefault("seed", stage.get("inputs", {}).get("seed"))
        replica.setdefault("replica", path.parent.name)
        replicas.append(replica)
    return replicas


def _reject_migrated_replicas(replicas: Sequence[Mapping[str, Any]]) -> None:
    migrated = [item for item in replicas if item.get("migrated_atom_count", 0)]
    if migrated:
        raise FLScientificRejection(
            _site_loss_reason(all(item.get("hydrogen_group_exchange") for item in migrated)),
            "one or more switching replicas lost reference-site identity",
            diagnostics={
                "rejected_replica_count": len(migrated),
                "replicas": [
                    {
                        "replica": str(item["replica"]),
                        "migrated_atom_count": int(item["migrated_atom_count"]),
                        "maximum_site_displacement_A": float(item.get("maximum_site_displacement_A", 0.0)),
                    }
                    for item in migrated
                ],
            },
        )


def analyze_frenkel_ladd(run_directory: str | os.PathLike[str]) -> dict[str, Any]:
    """Combine the completed switching replicas of a run into ``result.json``.

    F = F_Einstein - (W_forward - W_backward) / 2 + F_COM for each replica, and G = F + PV.
    """

    root = Path(run_directory).expanduser().resolve(strict=True)
    documents = []
    for name in ("analysis-inputs.json", "config.snapshot.json", "provenance.json"):
        if not (root / name).is_file():
            raise FrenkelLaddError(f"run directory is missing {name}: {root}")
        documents.append(json.loads((root / name).read_text(encoding="utf-8")))
    inputs, snapshot, provenance = documents
    replicas = _load_replicas(root, int(snapshot["replicas"]))
    drifts = _numeric_array([item["center_of_mass_drift_A"] for item in replicas], "center_of_mass_drift_A")
    maximum_com_drift = float(drifts.max())
    if maximum_com_drift > float(snapshot.get("max_com_drift_A", math.inf)):
        raise FrenkelLaddError(f"center-of-mass drift {maximum_com_drift:.6g} A exceeds configured limit")
    _reject_migrated_replicas(replicas)

    spring_type_labels = list(inputs.get("spring_type_labels", inputs["elements"]))
    springs_by_type = [inputs["spring_constants_eV_A2"][label] for label in spring_type_labels]
    type_index = np.asarray(inputs["atom_types"], dtype=np.int64) - 1
    springs = np.asarray(springs_by_type, dtype=np.float64)[type_index]
    masses = np.asarray(inputs["masses_by_type_amu"], dtype=np.float64)[type_index]
    einstein = einstein_free_energy(inputs["temperature_K"], springs, masses)
    com = center_of_mass_correction(inputs["temperature_K"], inputs["primitive_cell_volume_A3"], springs, masses)
    atom_count = int(inputs["atom_count"])

    def replica_statistics(key: str) -> dict[str, float | int]:
        return _sample_statistics([item[key] for item in replicas])

    def per_atom(statistics: Mapping[str, float | int]) -> dict[str, float | int]:
        return {key: (value if key == "count" else float(value) / atom_count) for key, value in statistics.items()}

    raw_values = [einstein - item["delta_free_energy_eV"] for item in replicas]
    raw = _sample_statistics(raw_values)
    helmholtz = _sample_statistics([value + com for value in raw_values])
    free_energy = {
        "einstein_reference_eV": einstein,
        "einstein_reference_eV_per_atom": einstein / atom_count,
        "center_of_mass_correction_eV": com,
        "center_of_mass_correction_eV_per_atom": com / atom_count,
        "raw_physical_eV": raw,
        "raw_physical_eV_per_atom": per_atom(raw),
        "canonical_helmholtz_eV": helmholtz,
        "canonical_helmholtz_eV_per_atom": per_atom(helmholtz),
    }
    if inputs["cell_mode"] == "npt" or bool(inputs["report_gibbs"]):
        pv = float(inputs["target_pressure_GPa"]) * float(inputs["supercell_volume_A3"]) * GPA_ANGSTROM3_TO_EV
        gibbs = {**helmholtz, "mean": float(helmholtz["mean"]) + pv}
        free_energy["pressure_volume_eV"] = pv
        free_energy["canonical_gibbs_eV"] = gibbs
        free_energy["canonical_gibbs_eV_per_atom"] = per_atom(gibbs)
    result: dict[str, Any] = {
        "format": _RUN_FORMAT,
        "status": "complete",
        "temperature_K": inputs["temperature_K"],
        "atom_count": atom_count,
        "primitive_cell_volume_A3": inputs["primitive_cell_volume_A3"],
        "supercell_volume_A3": inputs["supercell_volume_A3"],
        "prepared_cell_A": inputs.get("prepared_cell_A"),
        "repeat": inputs.get("repeat"),
        "spring_type_labels": spring_type_labels,
        "spring_grouping": inputs.get("spring_grouping"),
        "type_elements": inputs.get("type_elements", inputs["elements"]),
        "spring_constants_eV_A2": inputs["spring_constants_eV_A2"],
        "replicas": replicas,
        "work": {
            "forward_eV": replica_statistics("forward_work_eV"),
            "backward_eV": replica_statistics("backward_work_eV"),
            "delta_einstein_minus_physical_eV": replica_statistics("delta_free_energy_eV"),
            "dissipation_eV": replica_statistics("dissipation_eV"),
        },
        "free_energy": free_energy,
        "diagnostics": {
            "maximum_center_of_mass_drift_A": maximum_com_drift,
            "maximum_site_displacement_A": max(
                float(item.get("maximum_site_displacement_A", 0.0)) for item in replicas
            ),
            "calibration": inputs.get("calibration"),
            "npt": inputs.get("npt"),
        },
        "provenance": provenance,
    }
    performance = _aggregate_replica_performance(replicas)
    if performance is not None:
        performance["replicas_per_gpu"] = int(snapshot.get("replicas_per_gpu", 1))
        result["performance"] = performance
    _atomic_json(root / "result.json", result)
    return result
