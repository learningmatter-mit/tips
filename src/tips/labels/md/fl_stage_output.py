"""Parse the files that LAMMPS writes in each stage and check that atoms keep their reference sites.

An atom loses its site when it ends nearer to another reference site than to its own.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .fl_config import FLScientificRejection, FrenkelLaddConfig, FrenkelLaddError
from .fl_lammps_input import _RESULT_PREFIX
from .fl_thermodynamics import spring_constants_from_msd, switching_free_energy


def _parse_cell_samples(path: Path) -> tuple[np.ndarray, float, int]:
    """Average the NPT samples: cell rows in the LAMMPS orientation, pressure (GPa), and sample count."""

    try:
        data = np.loadtxt(path, comments="#", ndmin=2)
    except (OSError, ValueError) as error:
        raise FrenkelLaddError(f"cannot parse NPT cell samples {path}: {error}") from error
    if data.shape[1] < 8 or data.shape[0] < 1:
        raise FrenkelLaddError(f"NPT cell sample file has too little data: {path}")
    if data.shape[0] > 1 and data[0, 0] == 0:
        data = data[1:]
    values = data[:, -7:]
    if not np.isfinite(values).all() or np.any(values[:, :3] <= 0.0):
        raise FrenkelLaddError(f"NPT cell samples contain nonfinite values or nonpositive lengths: {path}")
    lx, ly, lz, xy, xz, yz, pressure_bar = values.mean(axis=0)

    def on_boundary(tilt: float, length: float) -> float:
        # A hexagonal cell lies on LAMMPS' half-box tilt boundary, and averaging printed values
        # can move it off by round-off. LAMMPS accepts larger tilts.
        return math.copysign(0.5 * length, tilt) if abs(abs(tilt) / length - 0.5) <= 1.0e-6 else tilt

    xy, xz, yz = on_boundary(xy, lx), on_boundary(xz, lx), on_boundary(yz, ly)
    cell = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=np.float64)
    return cell, float(pressure_bar / 10_000.0), int(data.shape[0])


def _dump_box_cell(bounds: np.ndarray) -> np.ndarray:
    """Convert LAMMPS dump box bounds to row vectors in the LAMMPS orientation."""

    if bounds.shape == (3, 2):
        xy = xz = yz = 0.0
    elif bounds.shape == (3, 3):
        xy, xz, yz = (float(value) for value in bounds[:, 2])
    else:
        raise ValueError("box bounds must have two or three columns")
    xlo = bounds[0, 0] - min(0.0, xy, xz, xy + xz)
    xhi = bounds[0, 1] - max(0.0, xy, xz, xy + xz)
    ylo = bounds[1, 0] - min(0.0, yz)
    yhi = bounds[1, 1] - max(0.0, yz)
    return np.array(
        [[xhi - xlo, 0.0, 0.0], [xy, yhi - ylo, 0.0], [xz, yz, bounds[2, 1] - bounds[2, 0]]],
        dtype=np.float64,
    )


def _read_custom_dump_frames(path: Path) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Read every frame of a LAMMPS custom dump as ``(cell, columns, data)``."""

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    frames: list[tuple[np.ndarray, list[str], np.ndarray]] = []
    index = 0
    while index < len(lines):
        if lines[index].strip() != "ITEM: TIMESTEP":
            index += 1
            continue
        try:
            atom_count = int(lines[index + 3])
            if not lines[index + 4].startswith("ITEM: BOX BOUNDS"):
                raise ValueError("missing box bounds")
            cell = _dump_box_cell(np.array([line.split() for line in lines[index + 5 : index + 8]], dtype=np.float64))
            if not lines[index + 8].startswith("ITEM: ATOMS "):
                raise ValueError("missing atom header")
            header = lines[index + 8].split()[2:]
            records = [line.split() for line in lines[index + 9 : index + 9 + atom_count]]
            data = np.array(records, dtype=np.float64)
            if data.shape != (atom_count, len(header)) or not np.isfinite(data).all():
                raise ValueError("incomplete or nonfinite atom data")
        except (IndexError, ValueError) as error:
            raise FrenkelLaddError(f"malformed LAMMPS dump frame in {path}: {error}") from error
        if "id" in header:
            data = data[np.argsort(data[:, header.index("id")])]
        frames.append((cell, header, data))
        index += 9 + atom_count
    if not frames:
        raise FrenkelLaddError(f"LAMMPS custom dump contains no atom records: {path}")
    return frames


def _columns(path: Path, header: Sequence[str], data: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Select named dump columns, shape ``(atoms, len(names))``."""

    missing = [name for name in names if name not in header]
    if missing:
        raise FrenkelLaddError(f"LAMMPS dump {path} is missing: {', '.join(missing)}")
    return data[:, [header.index(name) for name in names]]


def _read_dump_columns(path: Path, names: Sequence[str], atom_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell, atom types, and the named columns of the last dump frame."""

    cell, header, data = _read_custom_dump_frames(path)[-1]
    ids, types = _columns(path, header, data, ["id", "type"]).astype(np.int64).T
    if not np.array_equal(ids, np.arange(1, atom_count + 1)):
        raise FrenkelLaddError(f"LAMMPS dump {path} does not hold atoms 1 to {atom_count}")
    return cell, types, _columns(path, header, data, names)


def _read_blocks(path: Path, fix: str, atom_count: int) -> np.ndarray:
    """Block-averaged positions, shape ``(blocks, atoms, 3)``."""

    names = [f"f_{fix}[{index}]" for index in range(1, 4)]
    blocks = [_columns(path, header, data, names) for _, header, data in _read_custom_dump_frames(path)]
    if any(len(block) != atom_count for block in blocks):
        raise FrenkelLaddError(f"LAMMPS dump {path} does not have {atom_count} atoms in every frame")
    return np.array(blocks)


def _site_nearest_distances(sites: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Periodic distance of each site to the nearest other site or its own image."""

    from ase import Atoms
    from ase.neighborlist import neighbor_list

    atoms = Atoms(positions=sites, cell=cell, pbc=True)
    maximum_cutoff = 1.01 * float(np.linalg.norm(np.asarray(cell, dtype=np.float64), axis=1).min())
    cutoff = min(3.0, maximum_cutoff)
    while True:
        first, distances = neighbor_list("id", atoms, cutoff)
        nearest = np.full(len(atoms), np.inf)
        np.minimum.at(nearest, first, distances)
        if np.isfinite(nearest).all():
            return nearest
        if cutoff >= maximum_cutoff:
            raise FrenkelLaddError("a reference site has no finite periodic neighbor")
        cutoff = min(maximum_cutoff, 2.0 * cutoff)


def _periodic_nearest_site(sites: np.ndarray, cell: np.ndarray):
    """Return a function that gives the periodically nearest site of each position.

    In the Minkowski-reduced cell, the images shifted by up to two cell vectors contain the nearest
    site of every wrapped position.
    """

    import itertools

    from ase.geometry.minkowski_reduction import minkowski_reduce
    from scipy.spatial import cKDTree

    reduced, _ = minkowski_reduce(np.asarray(cell, dtype=np.float64))
    inverse = np.linalg.inv(reduced)

    def wrap(points: np.ndarray) -> np.ndarray:
        fractional = np.asarray(points, dtype=np.float64) @ inverse
        return (fractional - np.floor(fractional)) @ reduced

    shifts = np.array(list(itertools.product(range(-2, 3), repeat=3)), dtype=np.float64)
    images = (wrap(sites)[None, :, :] + (shifts @ reduced)[:, None, :]).reshape(-1, 3)
    tree = cKDTree(images)

    def nearest(positions: np.ndarray) -> np.ndarray:
        return tree.query(wrap(positions))[1] % len(sites)

    return nearest


def _site_identity_lost(
    displacements: np.ndarray, sites: np.ndarray, cell: np.ndarray, site_nearest: np.ndarray
) -> np.ndarray:
    """Mark atoms that are nearer to another reference site than to their own in any frame.

    ``displacements`` are unwrapped and relative to the own site, shape ``(frames, atoms, 3)``. Atoms
    within half the distance to the nearest other site cannot have lost theirs and are skipped.
    """

    lost = np.zeros(len(sites), dtype=bool)
    nearest = None
    for frame in displacements:
        candidates = np.flatnonzero(np.linalg.norm(frame, axis=1) >= 0.5 * site_nearest)
        if candidates.size == 0:
            continue
        if nearest is None:
            nearest = _periodic_nearest_site(sites, cell)
        lost[candidates] |= nearest(sites[candidates] + frame[candidates]) != candidates
    return lost


def _hydrogen_group_exchange(
    lost: np.ndarray,
    hydrogen: np.ndarray,
    sites: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
) -> bool:
    """Whether every lost atom is hydrogen that stayed nearest its reference heavy atom (an NH2 flip, say)."""

    from ase.geometry import get_distances

    indices = np.flatnonzero(lost)
    heavy = np.flatnonzero(~hydrogen)
    if indices.size == 0 or heavy.size == 0 or not np.all(hydrogen[indices]):
        return False
    _, reference = get_distances(sites[indices], sites[heavy], cell=cell, pbc=True)
    _, current = get_distances(positions[indices], positions[heavy], cell=cell, pbc=True)
    return bool(np.array_equal(reference.argmin(axis=1), current.argmin(axis=1)))


def _analyze_npt_site_moments(
    path: Path,
    initial_path: Path,
    atoms: Any,
    averaged_cell_A: np.ndarray,
    blocks_path: Path,
) -> dict[str, Any]:
    """Measure non-affine site motion and count atoms that left their site in any block.

    The dumps hold scaled positions, which the averaged cell maps to angstroms.
    """

    names = [f"f_fl_site_average[{index}]" for index in range(1, 10)]
    _, atom_types, moments = _read_dump_columns(path, names, len(atoms))
    _, initial_types, initial_scaled = _read_dump_columns(initial_path, ["xsu", "ysu", "zsu"], len(atoms))
    if not np.array_equal(initial_types, atom_types):
        raise FrenkelLaddError("NPT atom types changed during sampling")

    mean_scaled = np.ascontiguousarray(moments[:, :3])
    second = np.zeros((len(atoms), 3, 3), dtype=np.float64)
    for column, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)), start=3):
        second[:, a, b] = second[:, b, a] = moments[:, column]
    covariance = second - mean_scaled[:, :, None] * mean_scaled[:, None, :]
    diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    tolerance = 1.0e-10 * max(1.0, float(np.abs(second).max(initial=1.0)))
    if np.any(diagonal < -tolerance):
        raise FrenkelLaddError("NPT site moments produced negative coordinate variances")
    indices = np.arange(3)
    covariance[:, indices, indices] = np.maximum(diagonal, 0.0)

    cell = np.asarray(averaged_cell_A, dtype=np.float64)
    atom_msd = np.maximum(np.einsum("nij,ij->n", covariance, cell @ cell.T), 0.0)
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    reference_scaled = initial_scaled - np.average(initial_scaled, axis=0, weights=masses)
    displacement = (mean_scaled - reference_scaled) @ cell
    center_shift = np.average(displacement, axis=0, weights=masses)
    displacement -= center_shift
    mean_norm = np.linalg.norm(displacement, axis=1)

    block_shifts = [
        (block - reference_scaled) @ cell for block in _read_blocks(blocks_path, "fl_site_blocks", len(atoms))
    ]
    blocks = np.array([shift - np.average(shift, axis=0, weights=masses) for shift in block_shifts])
    sites = reference_scaled @ cell
    lost = _site_identity_lost(blocks, sites, cell, _site_nearest_distances(sites, cell))
    return {
        "coordinate_frame": "scaled-unwrapped mapped through averaged cell; instantaneous mass COM removed",
        "maximum_mean_nonaffine_displacement_A": float(mean_norm.max()),
        "maximum_atom_rms_nonaffine_displacement_A": float(np.sqrt(atom_msd).max()),
        "mean_nonaffine_displacement_A": float(mean_norm.mean()),
        "mean_atom_msd_nonaffine_A2": float(atom_msd.mean()),
        "center_of_mass_shift_A": center_shift.tolist(),
        "site_identity_block_count": len(blocks),
        "site_identity_lost_atom_count": int(np.count_nonzero(lost)),
        "maximum_block_site_displacement_A": float(np.linalg.norm(blocks, axis=2).max()),
    }


def _analyze_calibration_dump(
    path: Path,
    atoms: Any,
    spring_type_labels: Sequence[str],
    config: FrenkelLaddConfig,
) -> dict[str, Any]:
    """Convert the averaged moments to spring constants, or reject a state whose atoms left their sites."""

    names = [f"f_fl_average[{index}]" for index in range(1, 7)]
    _, atom_types, moments = _read_dump_columns(path, names, len(atoms))
    cell, initial_types, initial = _read_dump_columns(path.with_name("initial.dump"), ["xu", "yu", "zu"], len(atoms))
    if not np.array_equal(initial_types, atom_types):
        raise FrenkelLaddError("spring calibration atom types changed during sampling")
    variance = moments[:, 3:] - moments[:, :3] ** 2
    if np.any(variance < -1.0e-10 * np.maximum(1.0, np.abs(variance).max(initial=1.0))):
        raise FrenkelLaddError("spring calibration produced negative coordinate variances")
    atom_msd = np.maximum(variance, 0.0).sum(axis=1)
    msd: dict[str, float] = {}
    counts: dict[str, int] = {}
    for atom_type, label in enumerate(spring_type_labels, 1):
        selected = atom_msd[atom_types == atom_type]
        if not selected.any():
            raise FrenkelLaddError(f"spring calibration has no motion of atom type {atom_type} ({label})")
        msd[label] = float(selected.mean())
        counts[label] = int(selected.size)
    springs = spring_constants_from_msd(config.temperature_K, msd)

    blocks = _read_blocks(path.with_name("blocks.dump"), "fl_blocks", len(atoms))
    lost = _site_identity_lost(blocks - initial, initial, cell, _site_nearest_distances(initial, cell))
    lost_count = int(np.count_nonzero(lost))
    mean_displacement = np.linalg.norm(moments[:, :3] - initial, axis=1)
    calibration = config.calibration
    limit = calibration.maximum_mean_site_displacement_A
    shifted = int(np.count_nonzero(mean_displacement > limit))
    largest = float(mean_displacement.max())
    diagnostics = {
        "maximum_atom_rms_displacement_A": float(np.sqrt(atom_msd.max())),
        "maximum_mean_site_displacement_A": largest,
        "mean_site_displacement_limit_A": limit,
        "shifted_atom_count": shifted,
        "site_identity_block_count": len(blocks),
        "site_identity_lost_atom_count": lost_count,
        "stable_site_identity": lost_count == 0 and shifted == 0,
    }
    stable = shifted == 0
    tolerance = ""
    if calibration.tolerated_shifted_atoms:
        tolerated = calibration.tolerated_shifted_atoms
        tolerated_displacement = calibration.tolerated_mean_site_displacement_A
        diagnostics["tolerated_shifted_atoms"] = tolerated
        diagnostics["tolerated_mean_site_displacement_A"] = tolerated_displacement
        stable = shifted <= tolerated and largest <= tolerated_displacement
        tolerance = f" ({tolerated} tolerated within {tolerated_displacement:.6g} A)"
    if lost_count or not stable:
        raise FLScientificRejection(
            "calibration-site-instability",
            f"spring calibration indicates site instability: {lost_count} atoms left their "
            f"reference site and {shifted} mean positions moved more than {limit:.6g} A{tolerance}",
            diagnostics=diagnostics,
        )
    return {
        "msd_by_spring_type_A2": msd,
        "atom_counts_by_spring_type": counts,
        "spring_constants_eV_A2": springs,
        "diagnostics": diagnostics,
    }


def _parse_switch_result(screen_path: Path) -> dict[str, float]:
    """Read the last result line of the native switching fix and check it against its works."""

    text = screen_path.read_text(encoding="utf-8", errors="replace")
    lines = re.findall(rf"^{re.escape(_RESULT_PREFIX)}\s+(.*)$", text, re.MULTILINE)
    if not lines:
        raise FrenkelLaddError(f"LAMMPS output has no {_RESULT_PREFIX} record: {screen_path}")
    try:
        record = {
            key: float(value)
            for key, separator, value in (token.partition("=") for token in lines[-1].split())
            if separator
        }
    except ValueError as error:
        raise FrenkelLaddError(f"invalid switching result: {lines[-1]}") from error
    required = {
        "lambda",
        "delta_lambda",
        "einstein_energy_eV",
        "physical_energy_eV",
        "forward_work_eV",
        "backward_work_eV",
        "native_delta_free_energy_eV",
        "native_dissipation_eV",
    }
    if not required <= set(record) or not all(math.isfinite(value) for value in record.values()):
        raise FrenkelLaddError(f"switching result is incomplete or nonfinite: {lines[-1]}")
    estimate = switching_free_energy(record["forward_work_eV"], record["backward_work_eV"])
    for name in ("delta_free_energy_eV", "dissipation_eV"):
        value = getattr(estimate, name)
        if abs(record[f"native_{name}"] - value) > 1.0e-10 * max(1.0, abs(value)):
            raise FrenkelLaddError(f"native {name} disagrees with the forward and backward works")
        record[name] = value
    if abs(record["lambda"]) > 1.0e-12:
        raise FrenkelLaddError("switching trajectory did not finish at lambda=0")
    return record


def _switching_stage_result(
    stage_directory: Path,
    masses_by_type: Sequence[float],
    type_elements: Sequence[str],
    atom_count: int,
) -> dict[str, Any]:
    """Works of one replica, its center-of-mass drift, and the atoms that ended on another site."""

    native = _parse_switch_result(stage_directory / "screen.log")
    axes = ["xu", "yu", "zu"]
    cell, types, initial = _read_dump_columns(stage_directory / "initial.dump", axes, atom_count)
    _, final_types, final = _read_dump_columns(stage_directory / "final.dump", axes, atom_count)
    if not np.array_equal(types, final_types):
        raise FrenkelLaddError("switching atom types changed during the trajectory")
    masses = np.asarray(masses_by_type, dtype=np.float64)[types - 1]
    initial_com = np.sum(initial * masses[:, None], axis=0) / masses.sum()
    final_com = np.sum(final * masses[:, None], axis=0) / masses.sum()
    com_displacement = final_com - initial_com
    displacements = final - initial
    lost = _site_identity_lost(displacements[None], initial, cell, _site_nearest_distances(initial, cell))
    migrated = int(np.count_nonzero(lost))
    hydrogen = np.asarray(type_elements)[types - 1] == "H"
    return {
        **native,
        "center_of_mass_initial_A": initial_com.tolist(),
        "center_of_mass_final_A": final_com.tolist(),
        "center_of_mass_displacement_A": com_displacement.tolist(),
        "center_of_mass_drift_A": float(np.linalg.norm(com_displacement)),
        "maximum_site_displacement_A": float(np.linalg.norm(displacements, axis=1).max()),
        "migrated_atom_count": migrated,
        "hydrogen_group_exchange": _hydrogen_group_exchange(lost, hydrogen, initial, final, cell),
        "stable_site_identity": migrated == 0,
    }
