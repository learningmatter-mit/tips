"""Symmetry of the strain nodes: the operations of the input and the check that a relaxed node still has them.

All nodes of a material are relaxed under the space-group operations of the input (ASE's ``FixSymmetry``). A relaxed
node keeps the phase of the input if every one of these pinned operations is found again among its own operations,
after removal of the origin shift. Its space group may then be the same or a proper supergroup.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixSymmetry

SYMMETRY_TOLERANCES_A = (1.0e-4, 1.0e-3, 1.0e-2)


def _spglib_cell(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(atoms.cell.array, dtype=float),
        np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float),
        np.asarray(atoms.get_atomic_numbers(), dtype=int),
    )


def canonical_identity(atoms: Atoms, symprec_A: float) -> dict[str, Any]:
    """Space group, composition and orbits (element, multiplicity, site point group), per primitive cell."""

    import spglib
    from ase.geometry import find_mic

    lattice, positions, numbers = _spglib_cell(atoms)
    cell = (lattice, positions, numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=float(symprec_A))
    symmetry = spglib.get_symmetry(cell, symprec=float(symprec_A))
    if dataset is None or symmetry is None:
        return {"valid": False, "reason": "spglib_dataset_unavailable"}

    mapping = np.asarray(dataset.mapping_to_primitive, dtype=int)
    primitive_atoms = len(np.unique(mapping))
    if primitive_atoms <= 0 or len(atoms) % primitive_atoms:
        return {"valid": False, "reason": "nonintegral_translation_index"}
    translation_index = len(atoms) // primitive_atoms
    composition_counts = Counter(int(number) for number in numbers)
    if any(count % translation_index for count in composition_counts.values()):
        return {"valid": False, "reason": "nonintegral_primitive_composition"}
    primitive_composition = tuple(
        sorted((number, count // translation_index) for number, count in composition_counts.items())
    )

    orbits = np.asarray(dataset.crystallographic_orbits, dtype=int)
    rotations = np.asarray(symmetry["rotations"], dtype=int)
    translations = np.asarray(symmetry["translations"], dtype=float)
    orbit_rows = []
    tolerance = float(symprec_A) + 1e-10
    for orbit in np.unique(orbits):
        indices = np.flatnonzero(orbits == orbit)
        orbit_numbers = {int(numbers[index]) for index in indices}
        if len(orbit_numbers) != 1 or len(indices) % translation_index:
            return {"valid": False, "reason": "invalid_crystallographic_orbit"}
        representative = int(indices[0])
        fixed_rotations = {}
        for rotation, translation in zip(rotations, translations, strict=True):
            transformed = rotation @ positions[representative] + translation
            displacement = (transformed - positions[representative]) @ lattice
            _vector, distance = find_mic(displacement, lattice, pbc=True)
            if float(distance) <= tolerance:
                fixed_rotations[tuple(int(value) for value in rotation.ravel())] = rotation
        if not fixed_rotations:
            return {"valid": False, "reason": "empty_site_stabilizer"}
        _symbol, pointgroup_number, _transform = spglib.get_pointgroup(
            np.asarray(list(fixed_rotations.values()), dtype=int)
        )
        orbit_rows.append((next(iter(orbit_numbers)), len(indices) // translation_index, int(pointgroup_number)))
    return {
        "valid": True,
        "international_number": int(dataset.number),
        "primitive_composition": primitive_composition,
        "orbit_topology": tuple(sorted(orbit_rows)),
        "operation_count_input_cell": len(rotations),
        "symprec_A": float(symprec_A),
    }


def identity_key(identity: dict[str, Any]) -> list | None:
    """The part of an identity that is compared between structures, or None for an invalid identity."""

    if not identity["valid"]:
        return None
    return [identity["international_number"], identity["primitive_composition"], identity["orbit_topology"]]


def pinned_symmetry(template: Atoms, symprec_A: float) -> tuple[Atoms, FixSymmetry]:
    """The structure symmetrized by ``FixSymmetry``, and the constraint for all strain nodes."""

    reference = template.copy()
    reference.set_constraint([])
    constraint = FixSymmetry(reference, symprec=symprec_A)
    constraint.atoms = reference.copy()
    return reference, constraint


def select_symmetry_tolerance(atoms: Atoms) -> dict[str, Any]:
    """The spglib tolerance: 1e-3 A if the space group is the same at 1e-4, 1e-3 and 1e-2 A, else 1e-4 A.

    Raises ``ValueError`` if a tolerance gives no valid identity, or if ``FixSymmetry`` misses an operation.
    """

    identities = []
    for tolerance in SYMMETRY_TOLERANCES_A:
        identities.append(canonical_identity(atoms, tolerance))
        if not identities[-1]["valid"]:
            raise ValueError(f"invalid_input_symmetry_at:{tolerance}")
    stable = len({identity["international_number"] for identity in identities}) == 1
    selected = identities[1 if stable else 0]
    _, pinned = pinned_symmetry(atoms, selected["symprec_A"])
    if len(pinned.rotations) != selected["operation_count_input_cell"]:
        raise ValueError("input_symmetry_not_supported_by_fixsymmetry")
    return {"symprec_A": selected["symprec_A"], "spacegroup": selected["international_number"],
            "operation_count": selected["operation_count_input_cell"]}


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _normalized_translation(translation) -> list[float]:
    values = np.mod(np.asarray(translation, dtype=float), 1.0)
    values[np.isclose(values, 1.0, rtol=0.0, atol=1e-12)] = 0.0
    values[np.isclose(values, 0.0, rtol=0.0, atol=1e-12)] = 0.0
    return np.round(values, 12).tolist()


def _operations(rotations, translations) -> list[dict[str, Any]]:
    operations = [
        {
            "rotation_fractional": np.asarray(rotation, dtype=int).tolist(),
            "translation_fractional": _normalized_translation(translation),
        }
        for rotation, translation in zip(rotations, translations, strict=True)
    ]
    return sorted(operations, key=_canonical_json)


def _by_rotation(operations: list[dict[str, Any]]) -> dict[tuple[int, ...], list[tuple[int, dict]]]:
    groups: dict[tuple[int, ...], list[tuple[int, dict]]] = {}
    for index, operation in enumerate(operations):
        key = tuple(np.asarray(operation["rotation_fractional"], dtype=int).ravel())
        groups.setdefault(key, []).append((index, operation))
    return groups


def pinned_operation_set(constraint: FixSymmetry, tolerance_A: float) -> dict[str, Any]:
    """The operations of the constraint in fractional coordinates, with their reference positions."""

    payload = {
        "matching_tolerance_A": float(tolerance_A),
        "reference_scaled_positions": constraint.atoms.get_scaled_positions(wrap=False).tolist(),
        "reference_atomic_numbers": constraint.atoms.get_atomic_numbers().tolist(),
        "operations": _operations(constraint.rotations, constraint.translations),
    }
    payload["operation_set_sha256"] = hashlib.sha256(_canonical_json(payload).encode()).hexdigest()
    return payload


def _assign(pinned_group: list, observed_group: list, origin_shift: np.ndarray, cell: np.ndarray) -> list[tuple]:
    """Pair the operations of one rotation: (pinned index, observed index, difference of the translations [A])."""

    from scipy.optimize import linear_sum_assignment

    rotation = np.asarray(pinned_group[0][1]["rotation_fractional"], dtype=float)
    costs = np.empty((len(pinned_group), len(observed_group)), dtype=float)
    for row, (_index, operation) in enumerate(pinned_group):
        adjusted = np.asarray(operation["translation_fractional"], dtype=float) + origin_shift - rotation @ origin_shift
        for column, (_observed_index, candidate) in enumerate(observed_group):
            delta = np.asarray(candidate["translation_fractional"], dtype=float) - adjusted
            delta -= np.rint(delta)
            costs[row, column] = float(np.linalg.norm(delta @ cell))
    return [(pinned_group[row][0], observed_group[column][0], float(costs[row, column]))
            for row, column in zip(*linear_sum_assignment(costs), strict=True)]


def containment_certificate(atoms: Atoms, pinned: dict[str, Any], symprec_A: float) -> dict[str, Any]:
    """Match every pinned operation to a different operation that spglib finds for ``atoms``.

    The origin shift from the reference is the circular mean of the fractional displacements. Two operations match if
    they have the same rotation and their translations agree within the symmetry tolerance.
    """

    import spglib

    reference_scaled = np.asarray(pinned["reference_scaled_positions"], dtype=float)
    current_scaled = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    if not np.array_equal(pinned["reference_atomic_numbers"], atoms.numbers):
        return {"verified": False, "reason": "reference_candidate_atom_order_mismatch"}
    angles = 2.0 * np.pi * (current_scaled - reference_scaled)
    origin_shift = np.arctan2(np.mean(np.sin(angles), axis=0), np.mean(np.cos(angles), axis=0)) / (2.0 * np.pi)
    symmetry = spglib.get_symmetry(_spglib_cell(atoms), symprec=float(symprec_A))
    if symmetry is None:
        return {"verified": False, "reason": "candidate_symmetry_operations_unavailable"}
    observed = _operations(symmetry["rotations"], symmetry["translations"])
    observed_by_rotation = _by_rotation(observed)
    tolerance_A = float(pinned["matching_tolerance_A"])
    cell = np.asarray(atoms.cell.array, dtype=float)

    unmatched = set(range(len(pinned["operations"])))
    for rotation, pinned_group in _by_rotation(pinned["operations"]).items():
        observed_group = observed_by_rotation.get(rotation, [])
        if len(observed_group) >= len(pinned_group):
            pairs = _assign(pinned_group, observed_group, origin_shift, cell)
            unmatched -= {index for index, _observed_index, residual in pairs if residual <= tolerance_A}
    return {
        "verified": not unmatched,
        "reason": "pinned_operation_set_not_injected" if unmatched else None,
        "pinned_operation_set_sha256": pinned["operation_set_sha256"],
        "observed_operation_set_sha256": hashlib.sha256(_canonical_json(observed).encode()).hexdigest(),
        "pinned_operation_count": len(pinned["operations"]),
        "observed_operation_count": len(observed),
        "unmatched_pinned_operation_indices": sorted(unmatched),
    }


def phase_evidence(atoms: Atoms, pinned_identity: list, pinned: dict[str, Any], symprec_A: float) -> dict[str, Any]:
    """The identity of a node, whether it equals the pinned identity, and the containment certificate."""

    identity = canonical_identity(atoms, symprec_A)
    return {
        "identity": identity,
        "matches_pinned_identity": identity_key(identity) == pinned_identity,
        "operation_set_containment": containment_certificate(atoms, pinned, symprec_A),
    }


def phase_relation(evidence: dict[str, Any] | None, pinned_count: int) -> dict[str, Any]:
    """Classify a node relative to the pinned operations.

    A node is accepted if it contains every pinned operation and is an ``exact_match`` (same identity and operation
    count) or a ``certified_proper_supergroup`` (a multiple of the operation count).
    """

    if evidence is None:
        return {"status": "unresolved_missing_phase_evidence", "accepted": False}
    containment = evidence["operation_set_containment"]
    observed = evidence["identity"].get("operation_count_input_cell")
    contained = bool(
        containment["verified"]
        and containment["pinned_operation_count"] == pinned_count
        and containment["observed_operation_count"] == observed
    )
    if not contained:
        status = "rejected_operation_set_not_contained"
    elif evidence["matches_pinned_identity"]:
        status = "exact_match" if observed == pinned_count else "unresolved_inconsistent_exact_match_evidence"
    elif observed == pinned_count:
        status = "unresolved_equal_count_canonical_mismatch"
    else:
        status = "unresolved_incompatible_operation_count" if observed % pinned_count else "certified_proper_supergroup"
    return {
        "status": status,
        "accepted": status in ("exact_match", "certified_proper_supergroup"),
        "containment_verified": contained,
        "observed_operation_count": observed,
    }
