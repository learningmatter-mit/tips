"""One supercell matrix per material for the phonons of its strain nodes.

The matrix is a general integer matrix. The supercell of every node needs face heights and a shortest lattice
translation of at least the target length (22 A). The search goes through ascending determinants and tries the integer
matrices next to the map onto a cube, for three reference cells and their Minkowski-reduced forms. A diagonal matrix is
the fallback. While the matrix exceeds the atom cap, the most compressed node is dropped and becomes static-only.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from functools import cache
from typing import Any

import numpy as np
from ase.geometry import minkowski_reduce

FACE_TOLERANCE_A = 1e-8


def face_heights(cell: np.ndarray) -> np.ndarray:
    reciprocal = np.linalg.inv(np.asarray(cell, dtype=float)).T
    return 1.0 / np.linalg.norm(reciprocal, axis=1)


def shortest_lattice_translation(cell: np.ndarray) -> float:
    reduced, _ = minkowski_reduce(np.asarray(cell, dtype=float))
    return float(np.linalg.norm(np.asarray(reduced)[0]))


def _diagonal_matrix(cells: np.ndarray, target_A: float) -> np.ndarray:
    heights = np.min([face_heights(cell) for cell in cells], axis=0)
    return np.diag(np.maximum(np.ceil(target_A / heights - 1e-12).astype(int), 1))


@cache
def _integer_deltas(radius: int) -> np.ndarray:
    values = range(-radius, radius + 1)
    return np.asarray(list(itertools.product(values, repeat=9)), dtype=np.int16).reshape(-1, 3, 3)


def _local_operations(cell: np.ndarray, determinant: int, radius: int) -> np.ndarray:
    cell = np.asarray(cell, dtype=float)
    scale = (determinant * abs(np.linalg.det(cell))) ** (1.0 / 3.0)
    start = np.rint(scale * np.linalg.inv(cell)).astype(int)
    operations = start[None, :, :] + _integer_deltas(radius)
    operations = operations[np.abs(np.rint(np.linalg.det(operations)).astype(int)) == determinant]
    if not len(operations):
        return operations
    operations[np.linalg.det(operations) < 0] *= -1
    return operations


def _worst_face_heights(operations: np.ndarray, cells: np.ndarray, block: int = 4096) -> np.ndarray:
    scores = []
    for start in range(0, len(operations), block):
        transformed = np.einsum("nij,kjl->nkil", operations[start : start + block], cells)
        heights = 1.0 / np.linalg.norm(np.swapaxes(np.linalg.inv(transformed), -1, -2), axis=-1)
        scores.append(np.min(heights, axis=(1, 2)))
    return np.concatenate(scores) if scores else np.asarray([], dtype=float)


def _reference_indices(cells: np.ndarray, zero_index: int) -> list[int]:
    volumes = np.abs(np.linalg.det(cells))
    thinnest = np.asarray([np.min(face_heights(cell)) for cell in cells])
    return sorted({int(np.argmin(volumes)), int(zero_index), int(np.argmin(thinnest))})


def _candidates(cells: np.ndarray, references: list[int], determinant: int, radius: int) -> np.ndarray:
    found = []
    for index in references:
        cell = cells[index]
        found.append(_local_operations(cell, determinant, radius))
        reduced, unimodular = minkowski_reduce(cell)
        found.append(_local_operations(np.asarray(reduced), determinant, radius) @ np.asarray(unimodular, dtype=int))
    found = [value for value in found if len(value)]
    if not found:
        return np.empty((0, 3, 3), dtype=int)
    return np.unique(np.concatenate(found), axis=0)


def _path_geometry(matrix: np.ndarray, cells: np.ndarray) -> tuple[float, float]:
    transformed = [matrix @ cell for cell in cells]
    return (
        float(min(np.min(face_heights(cell)) for cell in transformed)),
        float(min(shortest_lattice_translation(cell) for cell in transformed)),
    )


def _safe_diagonal(cells: np.ndarray, target_A: float) -> np.ndarray:
    diagonal = _diagonal_matrix(cells, target_A)
    face, translation = _path_geometry(diagonal, cells)
    if face + FACE_TOLERANCE_A >= target_A and translation + FACE_TOLERANCE_A >= target_A:
        return diagonal
    shortest = min(shortest_lattice_translation(cell) for cell in cells)
    return max(1, math.ceil(target_A / shortest - 1.0e-12)) * np.eye(3, dtype=int)


def _select(cells: np.ndarray, target_A: float, zero_index: int, radius: int) -> dict[str, Any]:
    references = _reference_indices(cells, zero_index)
    fallback = _safe_diagonal(cells, target_A)
    fallback_determinant = round(abs(np.linalg.det(fallback)))
    lower = max(1, math.ceil(target_A**3 / float(np.min(np.abs(np.linalg.det(cells)))) - 1.0e-12))
    matrix, determinant = fallback, fallback_determinant
    for trial in range(lower, fallback_determinant):
        candidates = _candidates(cells, references, trial, radius)
        scores = _worst_face_heights(candidates, cells)
        valid = np.flatnonzero(scores + FACE_TOLERANCE_A >= target_A)
        ranked = (candidates[index] for index in valid[np.argsort(-scores[valid], kind="stable")])
        found = next((candidate for candidate in ranked
                      if _path_geometry(candidate, cells)[1] + FACE_TOLERANCE_A >= target_A), None)
        if found is not None:
            matrix, determinant = found, trial
            break
    face, shortest = _path_geometry(matrix, cells)
    if not (face + FACE_TOLERANCE_A >= target_A and shortest + FACE_TOLERANCE_A >= target_A):
        raise RuntimeError("supercell_geometry_target_not_achieved")
    return {"matrix": np.asarray(matrix, dtype=int), "determinant": int(determinant), "worst_face_A": face,
            "worst_shortest_translation_A": shortest}


def select_matrix(cells: np.ndarray, target_A: float, primitive_natoms: int, atom_cap: int, zero_index: int) -> dict:
    """The best matrix for the ``cells`` (row vectors) of all nodes. Above the atom cap the search radius is 2."""

    cells = np.asarray(cells, dtype=float)
    attempts = []
    for radius in (1, 2):
        selected = _select(cells, target_A, zero_index, radius)
        natoms = int(primitive_natoms * selected["determinant"])
        attempts.append({**selected, "supercell_natoms": natoms, "feasible": natoms <= atom_cap})
        if natoms <= atom_cap:
            break
    chosen = attempts[-1]
    if not chosen["feasible"]:
        chosen = min(attempts, key=lambda row: row["supercell_natoms"])
    return chosen


def specification(cells: np.ndarray, zero_index: int, primitive_natoms: int, target_A: float, atom_cap: int) -> dict:
    """The supercell for a set of node cells. The matrix is in phonopy's convention, ``matrix.T @ cell``."""

    selected = select_matrix(cells, target_A, primitive_natoms, atom_cap, zero_index)
    if not selected["feasible"]:
        raise RuntimeError(f"no_feasible_L{target_A:g}_supercell")
    matrix = np.asarray(selected["matrix"], dtype=np.int64).T
    determinant = round(abs(np.linalg.det(matrix)))
    return {
        "target_A": float(target_A),
        "phonopy_matrix": matrix.tolist(),
        "matrix_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
        "matrix_determinant": int(determinant),
        "supercell_natoms": int(primitive_natoms * determinant),
        "path_min_face_height_A": float(selected["worst_face_A"]),
        "path_min_shortest_translation_A": float(selected["worst_shortest_translation_A"]),
    }


def with_compression_fallback(nodes: list[dict], target_A: float, atom_cap: int) -> tuple[dict, list[dict], list[dict]]:
    """The supercell, the nodes it covers and the most compressed nodes that were dropped to reach the atom cap."""

    kept = sorted(nodes, key=lambda row: row["strain"])
    dropped: list[dict] = []
    while True:
        zero = next(index for index, row in enumerate(kept) if abs(row["strain"]) <= 1e-12)
        cells = np.asarray([row["atoms"].cell.array for row in kept], dtype=np.float64)
        try:
            return specification(cells, zero, len(kept[zero]["atoms"]), target_A, atom_cap), kept, dropped
        except RuntimeError:
            compression = [row for row in kept if row["strain"] < -1.0e-12]
            if not compression:
                raise
            deepest = min(compression, key=lambda row: row["strain"])
            kept.remove(deepest)
            dropped.append(deepest)
