"""Harmonic phonons of one strain node: forces, force constants, the acoustic sum rule (ASR) and the thermal sums.

Phonopy builds compact force constants from the forces of plus-minus displacements and symmetrizes them. If the sum
rule still fails its strict bound, :func:`_projected_force_constants` projects the force constants in the full space.
The thermal sums run over the positive modes of an even Monkhorst-Pack mesh, which excludes Gamma. A node is stable if
the sum rule and the bounds on its correction hold and no mode lies below the permitted frequency.
"""

from __future__ import annotations

import copy
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from typing import Any

import numpy as np
from ase import Atoms

KB_EV_PER_K = 8.617333262e-5
THZ_TO_EV = 4.135667696e-3
STRICT_ASR_TOLERANCE_EV_A2 = 1.0e-12
SYMMETRIZATION_LEVEL = 10
MAXIMUM_SPACE_GROUP_PROJECTIONS = 2
TRANSLATION_EQUIVALENCE_TOLERANCE_EV_A2 = STRICT_ASR_TOLERANCE_EV_A2 / 8
QPOINT_BATCH_SIZE = 8192
MAXIMUM_KERNEL_ELEMENTS = 1_000_000
THERMAL_WORKERS = 4
RAW_TRANSLATIONAL_CHECK = "raw_translational_max_abs_eV_A2"
QC_NAMES = (
    "raw_translational_max_abs_eV_A2",
    "traditional_translational_max_abs_eV_A2",
    "correction_max_abs_eV_A2",
    "correction_rms_eV_A2",
    "correction_relative_rms",
    "traditional_closest_three_Gamma_max_abs_thz",
)


def temperature_grid() -> np.ndarray:
    """0 to 4000 K in steps of 5 K."""

    return np.linspace(0.0, 4000.0, 801, dtype=np.float64)


def phonopy_object(atoms: Atoms, phonopy_matrix, displacement_A: float, expected_natoms: int | None = None):
    """Phonopy with plus-minus displacements for the cell and ASE masses of one node."""

    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    matrix = np.asarray(phonopy_matrix, dtype=np.int64)
    unit = PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        cell=atoms.get_cell().array,
        scaled_positions=atoms.get_scaled_positions(),
        masses=atoms.get_masses(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        phonon = Phonopy(unit, supercell_matrix=matrix, primitive_matrix="auto", lang="Rust")
    if getattr(phonon, "lang", None) != "Rust":
        raise RuntimeError("phonopy_rust_backend_required")
    if float(np.max(np.abs(phonon.supercell.cell - matrix.T @ atoms.cell.array))) >= 1e-8:
        raise RuntimeError("phonopy_matrix_convention_failure")
    if expected_natoms is not None and len(phonon.supercell) != int(expected_natoms):
        raise RuntimeError("phonon_supercell_atom_count_mismatch")
    phonon.generate_displacements(distance=displacement_A, is_plusminus=True)
    return phonon


def displaced_supercells(phonon) -> list[Atoms]:
    cells = []
    for supercell in phonon.supercells_with_displacements:
        displaced = Atoms(numbers=supercell.numbers, scaled_positions=supercell.scaled_positions,
                          cell=supercell.cell, pbc=True)
        displaced.info["charge"] = 0
        displaced.info["spin"] = 0
        cells.append(displaced)
    return cells


def node_forces(atoms: Atoms, specification: dict, evaluator, displacement_A: float) -> dict[str, np.ndarray]:
    """Forces [eV/A] of the displaced supercells of one node, and Phonopy's displacements [A]."""

    phonon = phonopy_object(atoms, specification["phonopy_matrix"], displacement_A, specification["supercell_natoms"])
    forces = evaluator.forces(displaced_supercells(phonon))
    arrays = {
        "forces": np.asarray(forces, dtype=np.float64),
        "displacements": np.asarray(phonon.displacements, dtype=np.float64),
    }
    if not np.isfinite(arrays["forces"]).all():
        raise RuntimeError("phonon_nonfinite_force")
    return arrays


def _compact(phonon, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    expected = (len(phonon.primitive), len(phonon.supercell), 3, 3)
    if array.shape != expected:
        raise ValueError(f"compact_force_constant_shape_failure:expected={expected}:actual={array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("nonfinite_compact_force_constants")
    return np.array(array, dtype=np.float64, order="C", copy=True)


def compact_asr(phonon, force_constants: np.ndarray) -> dict[str, Any]:
    """Sum-rule residuals of compact force constants: the row sums and Phonopy's drift over both atom indices."""

    from phonopy.harmonic.force_constants import get_drift_force_constants

    values = _compact(phonon, force_constants)
    direct = np.sum(values, axis=1, dtype=np.float64)
    first, second, _, _ = get_drift_force_constants(values.copy(), primitive=phonon.primitive)
    residuals = {
        "direct_row_sum_max_abs_eV_A2": float(np.max(np.abs(direct))),
        "mapping_aware_first_index_sum_max_abs_eV_A2": float(abs(first)),
        "mapping_aware_second_index_sum_max_abs_eV_A2": float(abs(second)),
    }
    return {
        "residuals": residuals,
        "passes": all(np.isfinite(value) and value <= STRICT_ASR_TOLERANCE_EV_A2 for value in residuals.values()),
    }


def _canonical_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    result = np.empty((array.shape[0], 3, 3), dtype=np.float64)
    for atom in range(array.shape[0]):
        for alpha in range(3):
            for beta in range(3):
                result[atom, alpha, beta] = math.fsum(map(float, array[atom, :, alpha, beta]))
    return result


def canonical_compact_asr(phonon, force_constants: np.ndarray) -> dict[str, Any]:
    """Sum-rule residuals over both atom indices with correctly rounded sums (``math.fsum``)."""

    import phonopy._phonopy as phonoc
    from phonopy.harmonic.force_constants import get_nsym_list_and_s2pp

    values = _compact(phonon, force_constants)
    primitive = phonon.primitive
    s2pp_map, nsym_list = get_nsym_list_and_s2pp(primitive.s2p_map, primitive.p2p_map, primitive.atomic_permutations)
    first = np.array(values, dtype=np.float64, order="C", copy=True)
    phonoc.transpose_compact_fc(first, primitive.atomic_permutations, s2pp_map, primitive.p2s_map, nsym_list)
    second = first.copy()
    phonoc.transpose_compact_fc(second, primitive.atomic_permutations, s2pp_map, primitive.p2s_map, nsym_list)
    residuals = {
        "direct": float(np.max(np.abs(_canonical_rows(values)))),
        "first": float(np.max(np.abs(_canonical_rows(first)))),
        "second": float(np.max(np.abs(_canonical_rows(second)))),
    }
    return {
        "residuals": residuals,
        "passes": all(np.isfinite(value) and value <= STRICT_ASR_TOLERANCE_EV_A2 for value in residuals.values()),
    }


def _full_asr_passes(full: np.ndarray) -> bool:
    values = np.asarray(full, dtype=np.float64)
    longdouble = values.astype(np.longdouble)
    residuals = (
        np.max(np.abs(np.sum(values, axis=1, dtype=np.float64))),
        np.max(np.abs(np.sum(values, axis=0, dtype=np.float64))),
        np.max(np.abs(np.sum(longdouble, axis=1, dtype=np.longdouble))),
        np.max(np.abs(np.sum(longdouble, axis=0, dtype=np.longdouble))),
    )
    return all(float(value) <= STRICT_ASR_TOLERANCE_EV_A2 for value in residuals)


def _qfq_permutation(full: np.ndarray) -> np.ndarray:
    """``Q Phi Q`` (no uniform translation in either index), averaged over index permutation, in long double."""

    values = np.asarray(full, dtype=np.float64)
    values = values.astype(np.longdouble)
    row_mean = np.mean(values, axis=1, dtype=np.longdouble)
    column_mean = np.mean(values, axis=0, dtype=np.longdouble)
    global_mean = np.mean(values, axis=(0, 1), dtype=np.longdouble)
    projected = values - row_mean[:, None, :, :] - column_mean[None, :, :, :] + global_mean[None, None, :, :]
    projected = (projected + projected.transpose(1, 0, 3, 2)) / np.longdouble(2)
    return np.asarray(projected, dtype=np.float64, order="C")


def _qfq_compact(phonon, compact: np.ndarray) -> np.ndarray:
    """Apply :func:`_qfq_permutation` to compact force constants and check the result against the strict bound."""

    from phonopy.harmonic.force_constants import compact_fc_to_full_fc, full_fc_to_compact_fc

    level10 = _compact(phonon, compact)
    projected_full = _qfq_permutation(compact_fc_to_full_fc(phonon.primitive, level10))
    projected = _compact(phonon, full_fc_to_compact_fc(phonon.primitive, projected_full))
    reexpanded = compact_fc_to_full_fc(phonon.primitive, projected)
    checks = {
        "standard_compact_asr": compact_asr(phonon, projected)["passes"],
        "canonical_compact_asr": canonical_compact_asr(phonon, projected)["passes"],
        "projected_full_space_asr": _full_asr_passes(projected_full),
        "compact_reexpanded_full_space_asr": _full_asr_passes(reexpanded),
        "permutation_symmetry": float(np.max(np.abs(reexpanded - reexpanded.transpose(1, 0, 3, 2))))
        <= STRICT_ASR_TOLERANCE_EV_A2,
        "compact_full_consistency": float(np.max(np.abs(reexpanded - projected_full))) <= STRICT_ASR_TOLERANCE_EV_A2,
    }
    if not all(checks.values()):
        raise RuntimeError("asr_projection_postcondition_failure:" + ",".join(k for k, v in checks.items() if not v))
    return projected


def _space_group_average(phonon, full: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Phonopy's average of the full force constants over the space group, in Phonopy's order of contractions.

    Operations that differ by a pure translation are evaluated once if the translations leave the force constants
    unchanged and the error of this cannot change the comparison with the strict bound.
    """

    from phonopy.utils import similarity_transformation

    reference = np.asarray(full, dtype=np.float64, order="C")
    operations = phonon.symmetry.symmetry_operations
    rotations = np.asarray(operations["rotations"], dtype=np.int64)
    mappings = np.asarray(phonon.symmetry.atomic_permutations, dtype=np.int64)
    lattice = np.asarray(phonon.supercell.cell.T, dtype=np.float64)
    cartesian = np.asarray([similarity_transformation(lattice, rotation).T for rotation in rotations], dtype=np.float64)
    inverses = np.asarray([np.linalg.inv(rotation) for rotation in cartesian], dtype=np.float64)

    def average(indices: list[int]) -> np.ndarray:
        accumulated = np.zeros_like(reference)
        for index in indices:
            mapping = mappings[index]
            mapped = np.take(np.take(reference, mapping, axis=0), mapping, axis=1)
            transformed = np.dot(cartesian[index], np.dot(mapped, inverses[index]))
            accumulated += np.transpose(transformed, (1, 2, 0, 3))
        accumulated /= len(indices)
        return accumulated

    reduction = _translation_reduction(reference, rotations, mappings)
    indices = reduction["operation_indices"]
    averaged = average(indices)
    maximum = float(np.max(np.abs(averaged - reference)))
    scale = max(1.0, float(np.max(np.abs(reference))))
    residual = reduction["maximum_translation_residual"] or 0.0
    bound = float(3.0 * residual + 64.0 * np.finfo(np.float64).eps * scale)
    certified = bool(reduction["applied"] and abs(maximum - STRICT_ASR_TOLERANCE_EV_A2) > bound)
    if (not certified or maximum > STRICT_ASR_TOLERANCE_EV_A2) and len(indices) != len(rotations):
        indices = list(range(len(rotations)))
        averaged = average(indices)
        maximum = float(np.max(np.abs(averaged - reference)))
    return averaged, {
        "exact": len(indices) == len(rotations),
        "passes": maximum <= STRICT_ASR_TOLERANCE_EV_A2,
        "maximum_covariance_residual_eV_A2": maximum,
    }


def _translation_reduction(reference: np.ndarray, rotations: np.ndarray, mappings: np.ndarray) -> dict[str, Any]:
    """One operation index for each rotation, if the translations allow the reduction, or all indices."""

    fallback = {"operation_indices": list(range(len(rotations))), "applied": False,
                "maximum_translation_residual": None}
    groups: dict[bytes, list[int]] = {}
    for index, rotation in enumerate(rotations):
        groups.setdefault(np.asarray(rotation, dtype="<i8").tobytes(), []).append(index)
    grouped = list(groups.values())
    translation_group = groups.get(np.eye(3, dtype="<i8").tobytes())
    if (
        translation_group is None
        or any(len(group) != len(translation_group) for group in grouped)
        or len(grouped) * len(translation_group) != len(rotations)
    ):
        return fallback
    translation_mappings = {np.asarray(mappings[index], dtype="<i8").tobytes() for index in translation_group}
    maximum = 0.0
    for index in translation_group:
        mapping = mappings[index]
        mapped = np.take(np.take(reference, mapping, axis=0), mapping, axis=1)
        maximum = max(maximum, float(np.max(np.abs(mapped - reference))))
        if maximum > TRANSLATION_EQUIVALENCE_TOLERANCE_EV_A2:
            return {**fallback, "maximum_translation_residual": maximum}
    atom_indices = np.arange(len(reference), dtype=np.int64)
    for group in grouped:
        representative = mappings[group[0]]
        inverse = np.empty_like(representative)
        inverse[representative] = atom_indices
        for index in group:
            mapping = mappings[index]
            if (
                np.asarray(mapping[inverse], dtype="<i8").tobytes() not in translation_mappings
                and np.asarray(inverse[mapping], dtype="<i8").tobytes() not in translation_mappings
            ):
                return {**fallback, "maximum_translation_residual": maximum}
    return {"operation_indices": [group[0] for group in grouped], "applied": True,
            "maximum_translation_residual": maximum}


def _projected_force_constants(phonon, level10: np.ndarray) -> np.ndarray:
    """Alternate the ``Q Phi Q`` projection with the space-group average until both conditions hold."""

    from phonopy.harmonic.force_constants import compact_fc_to_full_fc, full_fc_to_compact_fc

    projected = _qfq_compact(phonon, level10)
    group_average, covariance = _space_group_average(phonon, compact_fc_to_full_fc(phonon.primitive, projected))
    iterations = 0
    while covariance["passes"] is not True:
        if iterations >= MAXIMUM_SPACE_GROUP_PROJECTIONS:
            raise RuntimeError("asr_projection_iteration_limit_failure:point_group_covariance")
        if covariance["exact"] is not True:
            raise RuntimeError("asr_projection_requires_exact_group_average")
        iterations += 1
        projected = _qfq_compact(phonon, full_fc_to_compact_fc(phonon.primitive, group_average))
        group_average, covariance = _space_group_average(phonon, compact_fc_to_full_fc(phonon.primitive, projected))
    return projected


def force_constants(atoms: Atoms, specification: dict, displacement_A: float, arrays: dict[str, np.ndarray]):
    """Phonopy, the raw and the corrected compact force constants [eV/A^2], and whether the projection was needed.

    The displacements stored with the forces replace the ones that Phonopy generates again, after a check that they
    agree to 1e-12 A.
    """

    phonon = phonopy_object(atoms, specification["phonopy_matrix"], displacement_A, specification["supercell_natoms"])
    generated = np.asarray(phonon.displacements, dtype=np.float64)
    evaluated = np.asarray(arrays["displacements"], dtype=np.float64)
    forces = np.asarray(arrays["forces"], dtype=np.float64)
    if (
        generated.shape != evaluated.shape
        or forces.shape != (len(generated), len(phonon.supercell), 3)
        or not np.array_equal(generated[:, 0], evaluated[:, 0])
    ):
        raise RuntimeError("phonon_displacement_replay_failure")
    if float(np.max(np.abs(generated[:, 1:] - evaluated[:, 1:]))) > 1.0e-12:
        raise RuntimeError("phonon_displacement_replay_vector_tolerance_failure")
    dataset = copy.deepcopy(phonon.dataset)
    for row, displacement in zip(dataset["first_atoms"], evaluated, strict=True):
        row["displacement"] = displacement[1:].tolist()
    phonon.dataset = dataset
    phonon.forces = list(forces)
    phonon.produce_force_constants(calculate_full_force_constants=False)
    raw = _compact(phonon, phonon.force_constants)
    phonon.symmetrize_force_constants(level=SYMMETRIZATION_LEVEL, show_drift=False)
    level10 = _compact(phonon, phonon.force_constants)
    if compact_asr(phonon, level10)["passes"]:
        return phonon, raw, level10, False
    return phonon, raw, _projected_force_constants(phonon, level10), True


def correction_envelope(phonon, raw: np.ndarray, traditional: np.ndarray, bounds: dict[str, float]) -> dict[str, Any]:
    """Six measures of the ASR correction of the full force constants, and the names of those above their bound."""

    from phonopy.harmonic.force_constants import compact_fc_to_full_fc

    raw_full = compact_fc_to_full_fc(phonon.primitive, raw)
    corrected_full = compact_fc_to_full_fc(phonon.primitive, traditional)
    delta = corrected_full - raw_full
    raw_rms = float(np.sqrt(np.mean(raw_full**2)))
    correction_rms = float(np.sqrt(np.mean(delta**2)))
    phonon.force_constants = traditional
    phonon.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=False)
    gamma = np.asarray(phonon.qpoints.frequencies, dtype=np.float64)[0]
    closest = np.argsort(np.abs(gamma), kind="stable")[:3]
    values = {
        "raw_translational_max_abs_eV_A2": float(np.max(np.abs(np.sum(raw_full, axis=1)))),
        "traditional_translational_max_abs_eV_A2": float(np.max(np.abs(np.sum(corrected_full, axis=1)))),
        "correction_max_abs_eV_A2": float(np.max(np.abs(delta))),
        "correction_rms_eV_A2": correction_rms,
        "correction_relative_rms": correction_rms / raw_rms if raw_rms else 0.0,
        "traditional_closest_three_Gamma_max_abs_thz": float(np.max(np.abs(gamma[closest]))),
    }
    failed = [name for name in QC_NAMES if not values[name] <= float(bounds[name])]
    return {"values": values, "failed_checks": failed}


def even_mesh(cell: np.ndarray, spacing_inv_A: float) -> tuple[int, int, int]:
    """The smallest even mesh with a reciprocal spacing (without 2 pi) of at most ``spacing_inv_A``."""

    reciprocal = np.linalg.inv(np.asarray(cell, dtype=float)).T
    mesh = np.maximum(1, np.ceil(np.linalg.norm(reciprocal, axis=1) / spacing_inv_A).astype(int))
    mesh += mesh % 2
    return tuple(int(value) for value in mesh)


def _partition(energies: np.ndarray, weights: np.ndarray, temperatures: np.ndarray):
    """Sums of ``kT ln(1 - exp(-x))``, S and C_V over the modes, with x = energy / kT."""

    free = np.zeros(len(temperatures))
    entropy = np.zeros(len(temperatures))
    capacity = np.zeros(len(temperatures))
    block = MAXIMUM_KERNEL_ELEMENTS // len(temperatures)
    column = temperatures[:, None]
    for mode_start in range(0, len(energies), block):
        mode_stop = min(mode_start + block, len(energies))
        x = energies[None, mode_start:mode_stop] / (KB_EV_PER_K * column)
        one_minus = -np.expm1(-x)
        exp_negative = np.exp(-x)
        selected = weights[mode_start:mode_stop]
        free += (KB_EV_PER_K * column * np.log(one_minus)) @ selected
        entropy += (KB_EV_PER_K * (x * exp_negative / one_minus - np.log(one_minus))) @ selected
        capacity += (KB_EV_PER_K * x**2 * exp_negative / one_minus**2) @ selected
    return free, entropy, capacity


def reduce_thermal(batches, n_atoms_primitive: int, expected_weight: float) -> dict[str, Any]:
    """F (with the zero-point energy), S and C_V per atom at :func:`temperature_grid`.

    ``batches`` gives q-points, frequencies [THz] and weights. Only modes above 0 THz contribute, and at Gamma the three
    modes closest to zero are left out.
    """

    temperatures = temperature_grid()
    positive = temperatures[1:]
    size = math.ceil(len(positive) / THERMAL_WORKERS)
    blocks = [slice(start, start + size) for start in range(0, len(positive), size)]
    free_sum = np.zeros(len(positive))
    entropy_sum = np.zeros(len(positive))
    capacity_sum = np.zeros(len(positive))
    zero_point_sum = 0.0
    log_energy_sum = 0.0
    square_energy_sum = 0.0
    bands = 3 * n_atoms_primitive
    total_weight = 0.0
    retained_weight = 0.0
    integrated_weight = 0.0
    negative_count = 0
    minimum = math.inf
    gamma_removed = False
    for qpoints, frequencies, weights in batches:
        qpoints = np.asarray(qpoints, dtype=np.float64)
        frequencies = np.asarray(frequencies, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.int64)
        if frequencies.ndim != 2 or frequencies.shape[1] != bands or not np.all(np.isfinite(frequencies)):
            raise ValueError("frequency_batch_must_be_finite_qpoint_by_3n_array")
        total_weight += float(np.sum(weights))
        mode_weights = np.broadcast_to(weights[:, None], frequencies.shape)
        retained = np.ones(frequencies.shape, dtype=bool)
        wrapped = qpoints - np.rint(qpoints)
        gamma_rows = np.flatnonzero(np.all(np.abs(wrapped) <= 1.0e-12, axis=1))
        if len(gamma_rows):
            if gamma_removed or len(gamma_rows) > 1:
                raise ValueError("multiple_gamma_rows")
            branches = np.argsort(np.abs(frequencies[gamma_rows[0]]), kind="stable")[:3]
            retained[gamma_rows[0], branches] = False
            gamma_removed = True
        kept_frequencies = frequencies[retained]
        kept_weights = mode_weights[retained]
        retained_weight += float(np.sum(kept_weights))
        negative_count += int(np.count_nonzero(kept_frequencies < 0.0))
        if len(kept_frequencies):
            minimum = min(minimum, float(np.min(kept_frequencies)))
        integrated = kept_frequencies > 0.0
        integrated_weight += float(np.sum(kept_weights[integrated]))
        energies = THZ_TO_EV * kept_frequencies[integrated]
        selected_weights = kept_weights[integrated]
        zero_point_sum += float(np.dot(0.5 * energies, selected_weights))
        log_energy_sum += float(np.dot(np.log(energies), selected_weights))
        square_energy_sum += float(np.dot(energies**2, selected_weights))
        with ThreadPoolExecutor(max_workers=THERMAL_WORKERS) as executor:
            parts = list(executor.map(_partition, repeat(energies), repeat(selected_weights),
                                      [positive[block] for block in blocks]))
        for block, (free, entropy, capacity) in zip(blocks, parts, strict=True):
            free_sum[block] += free
            entropy_sum[block] += entropy
            capacity_sum[block] += capacity
    if total_weight <= 0.0 or not math.isclose(total_weight, expected_weight, rel_tol=0.0,
                                               abs_tol=max(1.0e-12, 1.0e-12 * expected_weight)):
        raise ValueError("total_qpoint_weight_does_not_match_expected_value")
    normalization = total_weight * n_atoms_primitive
    zero_point = zero_point_sum / normalization
    free_energy = np.empty(len(temperatures))
    entropy = np.zeros(len(temperatures))
    capacity = np.zeros(len(temperatures))
    free_energy[0] = zero_point
    free_energy[1:] = (zero_point_sum + free_sum) / normalization
    entropy[1:] = entropy_sum / normalization
    capacity[1:] = capacity_sum / normalization
    return {
        "temperatures_K": temperatures,
        "free_energy_ev_per_atom": free_energy,
        "entropy_ev_per_atom_K": entropy,
        "heat_capacity_cv_ev_per_atom_K": capacity,
        "zero_point_energy_ev_per_atom": zero_point,
        "integrated_mode_count_per_atom": integrated_weight / normalization,
        "log_mode_energy_sum_per_atom": log_energy_sum / normalization,
        "mean_square_mode_energy_ev2": square_energy_sum / integrated_weight if integrated_weight > 0.0 else None,
        "minimum_frequency_thz": minimum if math.isfinite(minimum) else None,
        "negative_mode_count": negative_count,
        "omitted_weight_fraction": (
            (retained_weight - integrated_weight) / retained_weight if retained_weight > 0.0 else 0.0
        ),
        "gamma_sampled": gamma_removed,
    }


def mesh_thermal(phonon, mesh: tuple[int, int, int]) -> dict[str, Any]:
    """The thermal sums over Phonopy's Monkhorst-Pack mesh.

    On some meshes Phonopy cannot use the point group and falls back to time reversal alone (``mesh_symmetry``).
    """

    from phonopy.phonon.mesh import MeshSymmetryFallbackWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        phonon.init_mesh(np.asarray(mesh, dtype=np.int64), is_time_reversal=True, is_mesh_symmetry=True,
                         with_eigenvectors=False, with_group_velocities=False, is_gamma_center=False,
                         use_iter_mesh=True)
    fallback = any(issubclass(item.category, MeshSymmetryFallbackWarning) for item in caught)
    qpoints = np.asarray(phonon.mesh.qpoints, dtype=np.float64, order="C")
    weights = np.asarray(phonon.mesh.weights, dtype=np.int64, order="C")
    actual = np.asarray(phonon.mesh.mesh_numbers, dtype=np.int64)
    if qpoints.shape != (len(weights), 3) or int(np.sum(weights)) != int(np.prod(actual)):
        raise RuntimeError("mesh_grid_contract_failure")
    bands = 3 * len(phonon.primitive)

    def batches():
        for start in range(0, len(qpoints), QPOINT_BATCH_SIZE):
            stop = min(start + QPOINT_BATCH_SIZE, len(qpoints))
            phonon.run_qpoints(qpoints[start:stop], with_eigenvectors=False)
            frequencies = np.asarray(phonon.qpoints.frequencies, dtype=np.float64)
            if frequencies.shape != (stop - start, bands) or not np.isfinite(frequencies).all():
                raise RuntimeError("mesh_frequency_contract_failure")
            yield qpoints[start:stop], frequencies, weights[start:stop]

    thermal = reduce_thermal(batches(), len(phonon.primitive), float(np.sum(weights)))
    thermal["mesh"] = [int(value) for value in mesh]
    thermal["n_ir_qpoints"] = len(qpoints)
    thermal["mesh_symmetry"] = "time_reversal_only" if fallback else "point_group_and_time_reversal"
    return thermal


def analyze_node(atoms: Atoms, specification: dict, arrays: dict[str, np.ndarray], settings: dict) -> dict[str, Any]:
    """Force constants, sum-rule checks and thermal sums of one node from its forces, and the node class."""

    phonon, raw, corrected, projected = force_constants(atoms, specification, float(settings["displacement_A"]), arrays)
    envelope = correction_envelope(phonon, raw, corrected, settings["asr_bounds"])
    mesh = even_mesh(phonon.primitive.cell, float(settings["mesh_spacing_inv_A"]))
    thermal = mesh_thermal(phonon, mesh)
    minimum = float(thermal["minimum_frequency_thz"])
    permitted = float(settings["minimum_frequency_THz"])
    failed = sorted(envelope["failed_checks"])
    if set(failed) - {RAW_TRANSLATIONAL_CHECK}:
        node_class, basis = "unresolved", "asr_or_nonraw_correction_failure"
    elif minimum < permitted:
        node_class, basis = "unresolved", "fine_mesh_below_permitted_soft_mode_tolerance"
    else:
        node_class = "stable"
        basis = "fine_mesh_soft_mode_tolerated" if minimum < 0.0 else "fine_mesh_within_production_frequency_tolerance"
    return {
        "node_class": node_class,
        "decision_basis": basis,
        "minimum_frequency_thz": minimum,
        "strict_asr_passes": True,  # a node that fails the strict check has no result
        "asr_projection": projected,
        "failed_checks": failed,
        "qc": envelope["values"],
        "thermal": thermal,
        "within_frequency_tolerance": minimum >= permitted,
    }


def failed_node(failure: str) -> dict[str, Any]:
    return {"node_class": "unresolved", "failure": failure, "thermal": None}

