"""One material from its structure to the per-node labels.

1. The center relaxed at zero pressure under the space group of the input, the strain path relaxed at fixed volume,
   and the branch of the path that is connected to the center (:mod:`.structure`).
2. One supercell matrix for the nodes of the branch (:mod:`.supercell`). Nodes above the atom cap are static-only.
3. Forces of the displaced supercells, the center first. If the center has a mode below -0.02 THz, the other nodes
   are skipped (center gate).
4. Phonons of every node with forces (:mod:`.phonons`), the node classes and the fit domains (:mod:`.judge`).
"""

from __future__ import annotations

import math
import time
import traceback
from typing import Any

import numpy as np
from ase import Atoms

from tips.labels.qha import judge, phonons, structure, supercell
from tips.labels.qha.relax import tag_bulk


def material_strain_grid(protocol: dict, floor: float | None) -> list[float]:
    """The base linear-strain grid, extended in compression to ``floor`` (at most to -25 %)."""

    grid = protocol["strain_grid"]
    start, stop, step = float(grid["start"]), float(grid["stop"]), float(grid["step"])
    count = round((stop - start) / step)
    base = [round(start + index * step, 12) for index in range(count + 1)]
    if floor is None:
        return base
    floor = max(float(floor), float(protocol["compression_floor_minimum"]))
    extra = []
    value = round(base[0] - step, 12)
    while value >= floor - 1.0e-12:
        extra.append(value)
        value = round(value - step, 12)
    return sorted(extra) + base


def _node_row(node: dict, natoms: int) -> dict[str, Any]:
    pair, relaxed = node["pair"], node["pair"]["second_relaxation"]
    pressure = relaxed["projected_hydrostatic_stress_gpa"]
    return {
        "linear_strain": float(node["strain"]),
        "volume_A3_per_atom": relaxed["actual_volume_A3"] / natoms,
        "static_energy_eV_per_atom": relaxed["energy_ev_per_atom"],
        "static_pressure_GPa": math.nan if pressure is None else pressure,
        "relaxation_valid": bool(node["pair_valid"]),
        "relaxation_converged": relaxed["optimizer_converged"],
        "relaxation_chunks": pair["chunk_count"],
        "phase_relation": node["relation"]["status"],
        "phase_preserved": bool(node["relation"]["accepted"]),
    }


def _structure_rows(route: dict, natoms: int) -> list[dict[str, Any]]:
    selected = set(route["branch"]["selected_linear_strain"])
    rows = []
    for node in route["nodes"]:
        if node.get("pair") is None:
            continue
        row = _node_row(node, natoms)
        row["in_center_connected_branch"] = node["strain"] in selected
        row["phonon_status"] = "outside_branch"
        row["node_class"] = None
        row["cell"] = np.asarray(node["atoms"].cell.array, dtype=float).ravel().tolist()
        row["positions"] = np.asarray(node["atoms"].positions, dtype=float).ravel().tolist()
        rows.append(row)
    return rows


def _analyze(node: dict, specification: dict, arrays: dict | None, failure: str | None, settings: dict) -> dict:
    if arrays is None:
        return phonons.failed_node(failure or "force_calculation_unavailable")
    try:
        return phonons.analyze_node(node["atoms"], specification, arrays, settings)
    except Exception as exc:  # noqa: BLE001 - a failed node is data
        return phonons.failed_node(f"{type(exc).__name__}:{exc}")


def _node_forces(nodes: list[dict], specification: dict, evaluator, settings: dict, center_gate: str) -> dict[str, Any]:
    """Forces of the nodes, the center first, with the result of the center if the soft-mode gate analyzed it."""

    forces: dict[float, dict | None] = {}
    failures: dict[float, str] = {}
    analyzed: dict[float, dict] = {}
    gate: dict[str, Any] = {"gated": False}
    displacement = float(settings["displacement_A"])
    for node in sorted(nodes, key=lambda row: abs(row["strain"]) > 1e-12):
        strain = node["strain"]
        if gate["gated"]:
            forces[strain] = None
            continue
        try:
            forces[strain] = phonons.node_forces(node["atoms"], specification, evaluator, displacement)
        except Exception as exc:  # noqa: BLE001 - a force failure is a failed node
            forces[strain] = None
            failures[strain] = f"{type(exc).__name__}:{exc}"
        if len(forces) == 1 and center_gate == "soft_mode":
            result = _analyze(node, specification, forces[strain], failures.get(strain), settings)
            analyzed[strain] = result
            minimum = result.get("minimum_frequency_thz")
            gate = {
                "gated": bool(result.get("failure") is None and minimum is not None
                              and float(minimum) < float(settings["minimum_frequency_THz"])),
                "center_minimum_frequency_THz": minimum,
            }
    return {"forces": forces, "failures": failures, "analyzed": analyzed, "gate": gate}


def _analyze_nodes(nodes: list[dict], specification: dict, evaluated: dict, settings: dict) -> tuple[dict, bool]:
    """Phonon results by strain, and whether no node failed before the stable run ended on each arm."""

    results = dict(evaluated["analyzed"])
    center = [node for node in nodes if abs(node["strain"]) <= 1e-12]
    arms = [] if evaluated["gate"]["gated"] else [
        sorted((node for node in nodes if node["strain"] < 0.0), key=lambda row: -row["strain"]),
        sorted((node for node in nodes if node["strain"] > 0.0), key=lambda row: row["strain"]),
    ]
    complete, center_stable = True, True
    for arm in (center, *arms):
        connected = center_stable
        for node in arm:
            strain = node["strain"]
            if strain not in results:
                results[strain] = _analyze(node, specification, evaluated["forces"].get(strain), None, settings)
            if connected and results[strain].get("failure") is not None:
                complete = False
            connected = connected and results[strain]["node_class"] == "stable"
        if arm is center:
            center_stable = connected
    return results, complete


def _add_phonons(row: dict[str, Any], result: dict | None) -> None:
    """Add the phonon results and the engine's node class to a node row. ``None`` is a node skipped by the gate."""

    if result is None:
        row["phonon_status"], row["node_class"] = "skipped_center_gate", judge.SKIPPED
    elif result.get("failure") is not None or not result.get("thermal"):
        row["phonon_status"], row["node_class"] = "failed", judge.FAILED
        row["phonon_failure"] = result.get("failure")
    else:
        row.update(_phonon_columns(result))
        row["phonon_status"] = result["node_class"]
        row["node_class"] = judge.NODE_CLASS_CODES[result["node_class"]]


def _relative_asr_domain(rows: list[dict[str, Any]], grid: list[float]) -> dict[str, Any]:
    """Add the node classes of the relative-ASR rule to the rows and return their fit domain."""

    classes = {}
    for row in rows:
        row["node_class_relative_asr"] = row["node_class"]
        if row["node_class"] in (judge.STABLE, judge.UNRESOLVED):
            row["node_class_relative_asr"] = judge.relative_asr_class(row)
            classes[row["linear_strain"]] = judge.class_name(row["node_class_relative_asr"])
    return judge.fit_domain(grid, classes)


def run_material(material_id: str, atoms: Atoms, protocol: dict, model, *, floor: float | None = None,
                 log=print) -> dict[str, Any]:
    """Labels of one material: ``nodes`` (rows of static data, phonons and classes) and the ``material`` record.

    ``model`` is a :class:`tips.labels.qha.calculator.MaterialModel`. A failure of the relaxations, the supercell or
    the forces gives ``status = "failed"`` and the relaxed nodes so far.
    """

    started = time.time()
    record: dict[str, Any] = {"material_id": material_id, "status": "failed", "failure": None,
                              "natoms": len(atoms), "numbers": [int(value) for value in atoms.numbers]}
    rows: list[dict[str, Any]] = []
    calc = evaluator = None
    try:
        strains = material_strain_grid(protocol, floor)
        record["requested_linear_strain"] = strains
        calc, evaluator = model.fresh()
        source = tag_bulk(atoms.copy())
        source.set_constraint([])
        gpu_started = time.time()
        route = structure.run_route(source, calc, strains, protocol["structure"])
        branch = route["branch"]
        record.update(
            symprec_A=route["symmetry"]["symprec_A"],
            spacegroup=route["symmetry"]["spacegroup"],
            pinned_operation_count=route["symmetry"]["pinned_operation_count"],
            structural_outcome=branch["structural_outcome"],
            branch_terminations=branch["terminations"],
            edges_checked=sum(decision["triggered"] for decision in route["decisions"]),
            edge_outcomes=[decision["outcome"] for decision in route["decisions"]],
        )
        rows = _structure_rows(route, len(atoms))
        if not branch["complete"]:
            raise RuntimeError("structural_route_incomplete")
        retained = [node for node in route["nodes"] if node["strain"] in set(branch["selected_linear_strain"])]
        if sum(abs(node["strain"]) <= 1.0e-12 for node in retained) != 1:
            raise RuntimeError("no_center_connected_structural_nodes")
        settings = protocol["phonons"]
        specification, kept, static_only = supercell.with_compression_fallback(
            retained, float(settings["minimum_supercell_length_A"]), int(settings["maximum_supercell_atoms"])
        )
        record["supercell"] = specification
        record["static_only_linear_strain"] = [node["strain"] for node in static_only]
        by_strain = {row["linear_strain"]: row for row in rows}
        for node in static_only:
            by_strain[node["strain"]].update(phonon_status="static_only", node_class=judge.STATIC_ONLY)

        evaluated = _node_forces(kept, specification, evaluator, settings, protocol["center_gate"])
        record["center_gate"] = evaluated["gate"]
        record["gpu_wall_s"] = time.time() - gpu_started
        if evaluated["failures"]:
            record["force_failures"] = {str(strain): message for strain, message in evaluated["failures"].items()}
            raise RuntimeError("force_calculation_incomplete")
        # The phonons need no GPU.
        calc = evaluator = None
        model.release()

        results, complete = _analyze_nodes(kept, specification, evaluated, settings)
        grid = sorted(node["strain"] for node in kept)
        record["fit_domain"] = judge.fit_domain(grid, {key: value["node_class"] for key, value in results.items()})
        for strain in grid:
            _add_phonons(by_strain[strain], results.get(strain))
        record["fit_domain_relative_asr"] = _relative_asr_domain(rows, grid)
        record["analysis_complete"] = complete
        record["status"] = "complete"
    except Exception as exc:  # noqa: BLE001 - a failed material is recorded and the shard continues
        record["failure"] = f"{type(exc).__name__}:{exc}"
        record["traceback"] = traceback.format_exc()
        log(f"[failed] {material_id}: {record['failure']}")
    finally:
        calc = evaluator = None
        model.release()
    record["wall_s"] = time.time() - started
    rows.sort(key=lambda value: value["linear_strain"])
    for index, row in enumerate(rows):
        row["material_id"] = material_id
        row["node_index"] = index
    return {"material": record, "nodes": rows}


def _phonon_columns(result: dict) -> dict[str, Any]:
    thermal = result["thermal"]
    return {
        "minimum_frequency_THz": float(result["minimum_frequency_thz"]),
        "decision_basis": result["decision_basis"],
        "strict_asr_passes": bool(result["strict_asr_passes"]),
        "asr_projection": bool(result["asr_projection"]),
        "failed_checks": ",".join(result["failed_checks"]),
        "within_frequency_tolerance": bool(result["within_frequency_tolerance"]),
        "zero_point_energy_eV_per_atom": float(thermal["zero_point_energy_ev_per_atom"]),
        "integrated_mode_count_per_atom": float(thermal["integrated_mode_count_per_atom"]),
        "log_mode_energy_sum_per_atom": float(thermal["log_mode_energy_sum_per_atom"]),
        "mean_square_mode_energy_eV2": (
            math.nan if thermal["mean_square_mode_energy_ev2"] is None
            else float(thermal["mean_square_mode_energy_ev2"])
        ),
        "omitted_weight_fraction": float(thermal["omitted_weight_fraction"]),
        "negative_mode_count": int(thermal["negative_mode_count"]),
        "mesh": thermal["mesh"],
        "mesh_symmetry": thermal["mesh_symmetry"],
        "n_ir_qpoints": thermal["n_ir_qpoints"],
        "qc": dict(result["qc"]),
        "f_vib_eV_per_atom": thermal["free_energy_ev_per_atom"].tolist(),
        "entropy_eV_per_atom_K": thermal["entropy_ev_per_atom_K"].tolist(),
        "heat_capacity_cv_eV_per_atom_K": thermal["heat_capacity_cv_ev_per_atom_K"].tolist(),
    }
