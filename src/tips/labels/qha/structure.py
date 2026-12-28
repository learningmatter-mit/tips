"""The strain path of a material and the branch of it that is connected to the center.

The input is relaxed at zero pressure (the center) and then at the fixed volume of every node of the strain grid. Each
arm (compression, expansion) starts from the center, takes the previous node as the start of the next one, and stops
at the first failed relaxation. If the atoms or the cell shape jump between two adjacent nodes, the pair is relaxed
again in the reverse direction with tighter settings, and :func:`fixed_grid_decision` classifies it.

The branch ends on each arm at the first edge that terminates it. Its nodes go to the phonon stage if they relaxed and
kept every symmetry operation of the input. A failed relaxation inside the branch makes the material fail.
"""

from __future__ import annotations

import copy
import math
from itertools import pairwise
from typing import Any

import numpy as np
from ase import Atoms

from tips.labels.qha import relax, symmetry


def continuation_arms(strains: list[float]) -> tuple[list[float], list[float]]:
    """The negative and the positive strains, each ordered from the center outward."""

    values = [float(value) for value in strains]
    if len(values) != len(set(values)) or values.count(0.0) != 1:
        raise ValueError("strain_grid_requires_one_unique_zero")
    return sorted((value for value in values if value < 0.0), reverse=True), sorted(v for v in values if v > 0.0)


def compare_structures(left: Atoms, right: Atoms, mapping: dict) -> dict[str, Any]:
    """Compare two periodic structures independently of basis, atom order, origin and rotation.

    The displacements come from pymatgen's ``StructureMatcher``. The difference of the cell shapes is the smallest
    deviatoric logarithmic strain over the unimodular lattice mappings that the search window allows.
    """

    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    if len(left) != len(right) or sorted(left.numbers) != sorted(right.numbers):
        return {"mapping_found": False, "reason": "composition_or_cell_size_mismatch"}
    ltol = float(mapping["search_ltol"])
    stol = float(mapping["search_stol"])
    angle = float(mapping["search_angle_tol_deg"])
    matcher = StructureMatcher(
        ltol=ltol, stol=stol, angle_tol=angle, primitive_cell=False, scale=False, attempt_supercell=False,
        allow_subset=False,
    )
    adaptor = AseAtomsAdaptor()
    left_structure = adaptor.get_structure(left)
    right_structure = adaptor.get_structure(right)
    distances = matcher.get_rms_dist(left_structure, right_structure)
    if distances is None:
        return {"mapping_found": False, "reason": "no_species_preserving_periodic_mapping_within_search_window"}

    left_cell = np.asarray(left_structure.lattice.matrix, dtype=float)
    right_cell = np.asarray(right_structure.lattice.matrix, dtype=float)
    left_volume = abs(float(np.linalg.det(left_cell)))
    right_volume = abs(float(np.linalg.det(right_cell)))
    if left_volume <= 0.0 or right_volume <= 0.0:
        raise ValueError("nonpositive_cell_volume")
    right_normalized = right_cell / right_volume ** (1.0 / 3.0)
    candidates = []
    for aligned_left, _rotation, basis in left_structure.lattice.find_all_mappings(
        right_structure.lattice, ltol=ltol, atol=angle, skip_rotation_matrix=True
    ):
        if not math.isclose(abs(float(np.linalg.det(basis))), 1.0, rel_tol=0.0, abs_tol=1e-8):
            continue
        aligned = np.asarray(aligned_left.matrix, dtype=float) / left_volume ** (1.0 / 3.0)
        singular = np.linalg.svd(np.linalg.solve(aligned, right_normalized), compute_uv=False)
        if np.any(singular <= 0.0):
            continue
        stretches = np.log(singular)
        candidates.append(float(np.linalg.norm(stretches - np.mean(stretches))))
    if not candidates:
        return {"mapping_found": False, "reason": "no_unimodular_lattice_mapping_within_search_window"}
    length = (0.5 * (left_volume + right_volume) / len(left)) ** (1.0 / 3.0)
    return {
        "mapping_found": True,
        "volume_fraction_difference": abs(right_volume - left_volume) / left_volume,
        "deviatoric_log_strain_norm": min(candidates),
        "maximum_internal_displacement_A": float(distances[1]) * length,
        "rms_internal_displacement_A": float(distances[0]) * length,
    }


def edge_triggered(comparison: dict, trigger: dict) -> list[str]:
    """Reasons to check an edge in the reverse direction. An edge without a reason is continuous."""

    if comparison.get("mapping_found") is not True:
        return ["periodic_mapping"]
    reasons = []
    if comparison["maximum_internal_displacement_A"] > float(trigger["maximum_internal_displacement_A"]):
        reasons.append("internal_coordinate_increment")
    if comparison["deviatoric_log_strain_norm"] > float(trigger["maximum_deviatoric_log_strain_norm"]):
        reasons.append("cell_shape_increment")
    return reasons


def same_volume_agreement(left: Atoms, left_energy: float, right: Atoms, right_energy: float, gate: dict) -> dict:
    """Whether two structures relaxed at the same volume along different paths are the same state."""

    comparison = compare_structures(left, right, gate["mapping"])
    failed = []
    if comparison.get("mapping_found") is not True:
        failed.append("periodic_mapping")
    else:
        if comparison["volume_fraction_difference"] > float(gate["maximum_volume_fraction_difference"]):
            failed.append("volume")
        if comparison["maximum_internal_displacement_A"] > float(gate["maximum_internal_displacement_A"]):
            failed.append("internal_coordinates")
        if comparison["deviatoric_log_strain_norm"] > float(gate["maximum_deviatoric_log_strain_norm"]):
            failed.append("cell_shape")
    energy_difference = abs(float(left_energy) - float(right_energy))
    if energy_difference > float(gate["maximum_energy_difference_ev_per_atom"]):
        failed.append("energy")
    return {
        **comparison,
        "energy_difference_ev_per_atom": energy_difference,
        "tolerances": {
            "maximum_energy_difference_ev_per_atom": float(gate["maximum_energy_difference_ev_per_atom"]),
            "maximum_internal_displacement_A": float(gate["maximum_internal_displacement_A"]),
            "maximum_deviatoric_log_strain_norm": float(gate["maximum_deviatoric_log_strain_norm"]),
        },
        "failed_gates": failed,
        "agreed": not failed,
    }


def _structurally_distinct(comparison: dict) -> bool:
    if comparison.get("mapping_found") is not True:
        return True
    tolerances = comparison["tolerances"]
    return bool(
        comparison["maximum_internal_displacement_A"] > tolerances["maximum_internal_displacement_A"]
        or comparison["deviatoric_log_strain_norm"] > tolerances["maximum_deviatoric_log_strain_norm"]
    )


def _termination(status: str, last: float, first: float | None, reason: str | None) -> dict:
    return {
        "status": status,
        "last_center_connected_linear_strain": last,
        "first_excluded_linear_strain": first,
        "reason": reason,
    }


def _boundary_confirmation(interval: dict) -> dict:
    """Whether the child lost pinned operations in the same way on the forward and the reverse path."""

    parent = float(interval["parent"])
    child = float(interval["child"])
    if abs(child) <= abs(parent) or (parent != 0.0 and parent * child <= 0.0):
        return {"status": "not_outward_from_center", "confirmed": False}
    confirmation = interval["confirmation"]
    nodes = confirmation["nodes"]
    forward_parent, forward_child = nodes["forward_parent"], nodes["forward_child"]
    reverse_parent, reverse_child = nodes["reverse_parent"], nodes["reverse_child"]
    if not all(node.get("numerically_complete") is True for node in nodes.values()):
        return {"status": "forward_or_reverse_endpoint_incomplete", "confirmed": False}
    parent_contained = bool(forward_parent["relation"]["accepted"] and reverse_parent["relation"]["accepted"])

    def certificate(node: dict) -> dict:
        return (node["evidence"] or {}).get("operation_set_containment", {})

    forward_certificate, reverse_certificate = certificate(forward_child), certificate(reverse_child)
    child_lost = all(value.get("verified") is False for value in (forward_certificate, reverse_certificate))
    if not parent_contained or not child_lost:
        return {"status": "not_a_contained_parent_to_noncontained_child_transition", "confirmed": False}
    same = ("reason", "pinned_operation_set_sha256", "observed_operation_set_sha256", "pinned_operation_count",
            "observed_operation_count", "unmatched_pinned_operation_indices")
    repeatable = bool(
        forward_certificate["reason"] == "pinned_operation_set_not_injected"
        and all(forward_certificate.get(key) == reverse_certificate.get(key) for key in same)
        and forward_certificate["unmatched_pinned_operation_indices"]
    )
    rows = confirmation["rows"]
    agreement = all(
        rows[key].get("numerically_complete") is True and rows[key].get("comparison", {}).get("agreed") is True
        for key in ("parent", "child")
    )
    confirmed = repeatable and agreement
    return {"status": ("confirmed_repeatable" if confirmed else "unconfirmed") + "_outward_operation_set_loss",
            "confirmed": confirmed}


def fixed_grid_decision(interval: dict, energy_gate: float, jump_threshold_A: float) -> dict:
    """Classify an edge from the two reverse relaxations.

    The branch continues if the reverse path rejoins the forward one, or if only the cell shape changed and the
    reverse state is metastable. It ends at the parent after an abrupt jump to a structure of different energy, or
    after a loss of pinned operations that both paths show. Other edges are pending.
    """

    parent = float(interval["parent"])
    child = float(interval["child"])
    rows = interval["confirmation"]["rows"]
    child_row, parent_row = rows["child"], rows["parent"]
    complete = all(row["numerically_complete"] and row["phase_preserved"] for row in (child_row, parent_row))
    child_agreed = bool(complete and child_row["comparison"].get("agreed") is True)
    parent_agreed = bool(complete and parent_row["comparison"].get("agreed") is True)
    parent_distinct = bool(complete and _structurally_distinct(parent_row["comparison"]))
    parent_separated = bool(
        complete and float(parent_row["comparison"].get("energy_difference_ev_per_atom", math.inf)) > float(energy_gate)
    )
    forward = interval["forward_comparison"]
    mapped = forward.get("mapping_found") is True
    abrupt = mapped and forward["maximum_internal_displacement_A"] > jump_threshold_A
    if child_agreed and parent_agreed:
        outcome = "fixed_grid_reverse_rejoins_center_branch"
        termination = _termination("not_terminated_by_structure", child, None, None)
    elif child_agreed and parent_distinct and parent_separated and abrupt:
        outcome = "fixed_grid_energy_separated_branch_confirmed"
        termination = _termination(
            "terminated", parent, child,
            "abrupt_forward_jump_and_endpoint_reverse_confirm_distinct_energy_separated_structure",
        )
    elif child_agreed and parent_distinct and parent_separated and mapped:
        outcome = "fixed_grid_forward_cell_shape_continuation_with_reverse_metastability"
        termination = _termination("not_terminated_by_structure", child, None, None)
    else:
        outcome = "unresolved_fixed_grid_reverse_confirmation"
        termination = _termination(
            "pending", parent, child,
            "endpoint_reverse_numerical_or_phase_evidence_incomplete"
            if not complete
            else "endpoint_reverse_structure_or_energy_evidence_ambiguous",
        )
    boundary = _boundary_confirmation(interval)
    if boundary["confirmed"]:
        outcome = "fixed_grid_operation_set_containment_loss_confirmed"
        termination = _termination("terminated", parent, child, "repeatable_outward_operation_set_containment_loss")
    return {
        "parent": parent, "child": child, "outcome": outcome, "triggered": True, "termination": termination,
        "boundary": boundary["status"],
    }


def coarse_decision(parent: float, child: float, parent_node: dict, child_node: dict, has_edge: bool) -> dict:
    """An edge without a reverse check. It is continuous if both nodes relaxed and kept the phase."""

    numerical = bool(parent_node.get("pair_valid") is True and child_node.get("pair_valid") is True)
    phase = bool(parent_node["relation"]["accepted"] and child_node["relation"]["accepted"])
    if numerical and phase and has_edge:
        outcome = "coarse_center_continuity_within_trigger"
        termination = _termination("not_terminated_by_structure", child, None, None)
    else:
        outcome = "unresolved_phase_relation" if numerical and not phase else "unresolved_baseline_numerical_failure"
        termination = _termination("pending", parent, child, outcome)
    return {"parent": parent, "child": child, "outcome": outcome, "triggered": False, "termination": termination}


def mark_center_lineage(decisions: list[dict]) -> None:
    """Mark in place the edges up to the first termination on each arm."""

    for direction in (-1, 1):
        arm = sorted(
            (row for row in decisions if math.copysign(1.0, float(row["child"])) == direction),
            key=lambda row: abs(float(row["child"])),
        )
        connected = True
        for row in arm:
            row["relevant"] = connected
            if connected and row["termination"]["status"] in {"terminated", "pending"}:
                connected = False


def apply_pending_buffer(decisions: list[dict], grid: list[float]) -> None:
    """Move a pending boundary one grid node inside the parent, in place."""

    values = {float(value) for value in grid}
    values.add(0.0)
    for row in decisions:
        termination = row["termination"]
        if row.get("relevant") is not True or termination["status"] != "pending":
            continue
        parent, child = float(row["parent"]), float(row["child"])
        if abs(child) <= abs(parent) or (parent != 0.0 and parent * child <= 0.0):
            raise RuntimeError("non_outward_fixed_grid_interval")
        if parent > 0.0:
            inward = max((value for value in values if 0.0 <= value < parent), default=None)
        elif parent < 0.0:
            inward = min((value for value in values if parent < value <= 0.0), default=None)
        else:
            inward = None
        last = termination["last_center_connected_linear_strain"]
        termination["unbuffered_last_center_connected_linear_strain"] = last
        if inward is not None:
            termination["last_center_connected_linear_strain"] = float(inward)
            termination["first_excluded_linear_strain"] = parent


def select_branch(nodes: list[dict], decisions: list[dict]) -> dict[str, Any]:
    """The strains of the nodes for the phonon stage and the structural outcome.

    ``nodes`` are all nodes of the strain grid. ``decisions`` holds one result of :func:`coarse_decision` or
    :func:`fixed_grid_decision` per edge, in the order of the arms.
    """

    mark_center_lineage(decisions)
    apply_pending_buffer(decisions, [float(node["strain"]) for node in nodes])
    negative, positive = -math.inf, math.inf
    terminations = []
    for row in decisions:
        termination = row["termination"]
        if row.get("relevant") is not True or termination["status"] not in {"terminated", "pending"}:
            continue
        terminations.append(copy.deepcopy(termination))
        boundary = float(termination["last_center_connected_linear_strain"])
        if float(row["child"]) < float(row["parent"]):
            negative = max(negative, boundary)
        else:
            positive = min(positive, boundary)
    selected, in_range = [], []
    for node in sorted(nodes, key=lambda row: float(row["strain"])):
        strain = float(node["strain"])
        if negative <= strain <= positive:
            in_range.append(node)
            if node.get("pair_valid") is True and node["relation"]["accepted"]:
                selected.append(strain)
    relevant = [row for row in decisions if row.get("relevant") is True]
    pending = any(row["termination"]["status"] == "pending" for row in relevant)
    numerical_failure = any(node.get("pair_valid") is not True for node in in_range) or any(
        row["outcome"] == "unresolved_baseline_numerical_failure" for row in relevant
    )
    phase_unresolved = any(
        node.get("pair_valid") is True and not node["relation"]["accepted"] for node in in_range
    ) or any(row["outcome"] == "unresolved_phase_relation" for row in relevant)
    if numerical_failure:
        outcome = "execution_failure"
    elif phase_unresolved:
        outcome = "unresolved_phase_relation"
    elif pending:
        outcome = "unresolved_structural_interval"
    elif {float(node["strain"]) for node in nodes} <= set(selected):
        outcome = "full_center_connected_span"
    else:
        outcome = "partial_center_connected_span"
    return {
        "selected_linear_strain": selected,
        "negative_linear_strain_limit": None if negative == -math.inf else negative,
        "positive_linear_strain_limit": None if positive == math.inf else positive,
        "terminations": terminations,
        "structural_outcome": outcome,
        "complete": not numerical_failure,
    }


def _evidence(atoms: Atoms, context: dict) -> dict:
    return symmetry.phase_evidence(atoms, context["pinned_identity"], context["pinned_set"], context["symprec_A"])


def _relaxed_node(strain: float, atoms: Atoms, pair: dict, valid: bool, context: dict) -> dict:
    evidence = _evidence(atoms, context)
    return {"strain": strain, "atoms": atoms, "pair": pair, "pair_valid": valid, "evidence": evidence,
            "relation": symmetry.phase_relation(evidence, context["pinned_count"])}


def _failed_node(strain: float) -> dict:
    return {"strain": strain, "atoms": None, "pair": None, "pair_valid": False, "evidence": None,
            "relation": symmetry.phase_relation(None, 1)}


def _pin_symmetry(atoms: Atoms) -> tuple[Atoms, dict[str, Any]]:
    """The symmetrized input, and the operations and tolerance that all nodes are relaxed and compared with."""

    choice = symmetry.select_symmetry_tolerance(atoms)
    symprec = choice["symprec_A"]
    identity = symmetry.canonical_identity(atoms, symprec)
    template, pinned = symmetry.pinned_symmetry(atoms, symprec)
    count = int(symmetry.canonical_identity(template, symprec)["operation_count_input_cell"])
    return template, {
        "symprec_A": symprec,
        "spacegroup": choice["spacegroup"],
        "constraint": pinned,
        "pinned_identity": symmetry.identity_key(identity),
        "pinned_set": symmetry.pinned_operation_set(pinned, symprec),
        "pinned_count": count,
    }


def _symmetrization_valid(atoms: Atoms, template: Atoms, limits: dict) -> bool:
    volume_change = abs(atoms.get_volume() - template.get_volume()) / atoms.get_volume()
    return bool(
        relax.maximum_displacement(atoms, template) <= float(limits["maximum_initial_symmetrization_displacement_A"])
        and relax.cell_shape_change(atoms.cell.array, template.cell.array)
        <= float(limits["maximum_initial_symmetrization_cell_shape_change"])
        and volume_change <= float(limits["maximum_initial_symmetrization_volume_fraction"])
    )


def _endpoint(node: dict) -> dict:
    return {"numerically_complete": node["pair_valid"], "evidence": node["evidence"], "relation": node["relation"]}


def _compare_endpoints(forward: dict, reverse: dict, gate: dict) -> dict:
    complete = forward["pair_valid"] and reverse["pair_valid"]
    comparison = {"agreed": False, "mapping_found": False, "failed_gates": ["numerical_completion"]}
    if complete:
        energies = [node["pair"]["second_relaxation"]["energy_ev_per_atom"] for node in (forward, reverse)]
        comparison = same_volume_agreement(forward["atoms"], energies[0], reverse["atoms"], energies[1], gate)
    return {
        "numerically_complete": complete,
        "phase_preserved": bool(forward["relation"]["accepted"] and reverse["relation"]["accepted"]),
        "comparison": comparison,
    }


def run_route(atoms: Atoms, calc, strains: list[float], protocol: dict) -> dict[str, Any]:
    """Relax the strain path of one material and select the branch that is connected to the center.

    ``strains`` is the linear-strain grid with 0, and ``protocol`` the ``structure`` settings of
    :mod:`tips.labels.qha.protocol`. The result has the nodes, the decision for each edge and the branch.
    """

    template, context = _pin_symmetry(atoms)
    logm, pinned = protocol["checked_logm"], context["constraint"]
    settings, fixed_settings = protocol["center_relaxation"], protocol["fixed_volume_relaxation"]
    relaxed, pair = relax.relax_pair(template, calc, None, settings, logm, pinned)
    center = _relaxed_node(0.0, relaxed, pair, relax.pair_valid(pair, settings, fixed_volume=False), context)
    center_volume = float(relaxed.get_volume())

    def relax_node(start: Atoms, strain: float, settings: dict) -> dict:
        target = center_volume * (1.0 + strain) ** 3
        try:
            relaxed, pair = relax.relax_pair(start, calc, target, settings, logm, pinned)
        except Exception:  # noqa: BLE001 - a relaxation that raises is a failed node
            return _failed_node(strain)
        return _relaxed_node(strain, relaxed, pair, relax.pair_valid(pair, settings, fixed_volume=True), context)

    nodes = {0.0: center}
    arms = continuation_arms(strains)
    symmetrization_valid = _symmetrization_valid(atoms, template, protocol["phase_definition"])
    for arm in arms:
        parent = center
        for strain in arm:
            run = parent["pair_valid"] and symmetrization_valid
            parent = relax_node(parent["atoms"], strain, fixed_settings) if run else _failed_node(strain)
            nodes[strain] = parent

    diagnostic = protocol["volume_path"]["fixed_grid_endpoint_diagnostic"]
    trigger = protocol["volume_path"]["adaptive_trigger"]
    gate = diagnostic["same_volume_agreement"]
    reverse_settings = relax.tightened(fixed_settings, diagnostic["relaxation_tightening"])

    def check_edge(parent: dict, child: dict) -> dict:
        ends = {"parent": parent["strain"], "child": child["strain"]}
        if not parent["pair_valid"] or not child["pair_valid"]:
            return coarse_decision(**ends, parent_node=parent, child_node=child, has_edge=False)
        mapping = diagnostic["gauge_clean_comparison"]["mapping"]
        comparison = compare_structures(parent["atoms"], child["atoms"], mapping)
        if not edge_triggered(comparison, trigger):
            return coarse_decision(**ends, parent_node=parent, child_node=child, has_edge=True)
        reverse_child = relax_node(child["atoms"], child["strain"], reverse_settings)
        reverse_parent = _failed_node(parent["strain"])
        if reverse_child["pair_valid"]:
            reverse_parent = relax_node(reverse_child["atoms"], parent["strain"], reverse_settings)
        confirmation = {
            "nodes": {"forward_child": _endpoint(child), "forward_parent": _endpoint(parent),
                      "reverse_child": _endpoint(reverse_child), "reverse_parent": _endpoint(reverse_parent)},
            "rows": {"child": _compare_endpoints(child, reverse_child, gate),
                     "parent": _compare_endpoints(parent, reverse_parent, gate)},
        }
        return fixed_grid_decision(
            {**ends, "forward_comparison": comparison, "confirmation": confirmation},
            energy_gate=float(gate["maximum_energy_difference_ev_per_atom"]),
            jump_threshold_A=float(trigger["maximum_internal_displacement_A"]),
        )

    decisions = []
    for arm in arms:
        for parent, child in pairwise([0.0, *arm]):
            decisions.append(check_edge(nodes[parent], nodes[child]))
            if not nodes[parent]["pair_valid"] or not nodes[child]["pair_valid"]:
                break
    node_list = [nodes[strain] for strain in sorted(nodes)]
    return {
        "symmetry": {"symprec_A": context["symprec_A"], "spacegroup": context["spacegroup"],
                     "pinned_operation_count": context["pinned_count"]},
        "nodes": node_list,
        "decisions": decisions,
        "branch": select_branch(node_list, decisions),
    }
