"""Accept or reject NPT and Frenkel-Ladd states."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_settings import DatasetCampaignError
from .fl_config import _KELVIN_COMPONENTS, npt_barostat_spec


def _fl_dissipation_rejection(campaign: Mapping[str, Any], compact: Mapping[str, Any]) -> dict[str, Any] | None:
    """Rejection of a result whose mean dissipation exceeds the campaign limit, if the campaign sets one."""

    configured = campaign["settings"].get("fl_gate")
    if configured is None:
        return None
    limit = float(configured["maximum_dissipation_meV_per_atom"])
    dissipation = 1000.0 * float(compact["work"]["dissipation_eV"]["mean"]) / int(compact["atom_count"])
    if abs(dissipation) <= limit:
        return None
    return {
        "reason": "fl-dissipation",
        "message": f"mean FL dissipation {dissipation:.3f} meV/atom exceeds {limit:g} meV/atom",
        "diagnostics": {
            "mean_dissipation_meV_per_atom": dissipation,
            "maximum_dissipation_meV_per_atom": limit,
        },
    }


def _judge_fl(campaign: Mapping[str, Any], compact: Mapping[str, Any]) -> dict[str, Any]:
    """Record of a completed FL result: the result, or its rejection by the dissipation limit."""

    rejection = _fl_dissipation_rejection(campaign, compact)
    if rejection is None:
        return {**compact, "status": "complete"}
    return {"status": "rejected", "rejection": rejection, "result": compact}


def _cells_from_samples(path: Path) -> np.ndarray:
    """Cells of the production samples in the LAMMPS orientation, shape ``(samples, 3, 3)``."""

    try:
        data = np.loadtxt(path, comments="#", ndmin=2)
    except (OSError, ValueError) as error:
        raise DatasetCampaignError(f"cannot read NPT cell trace: {path}") from error
    if len(data) and data[0, 0] == 0:
        data = data[1:]
    if data.shape[0] < 4 or data.shape[1] < 8 or not np.isfinite(data).all():
        raise DatasetCampaignError(f"NPT cell trace needs four finite production samples: {path}")
    lx, ly, lz, xy, xz, yz = data[:, -7:-1].T
    cells = np.zeros((len(data), 3, 3), dtype=np.float64)
    cells[:, 0, 0], cells[:, 1, 1], cells[:, 2, 2] = lx, ly, lz
    cells[:, 1, 0], cells[:, 2, 0], cells[:, 2, 1] = xy, xz, yz
    return cells


def _kelvin_hencky(cell: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Hencky strain between two cells in Kelvin order: xx, yy, zz, sqrt(2) (yz, xz, xy)."""

    deformation = cell.T @ np.linalg.inv(reference.T)
    eigenvalues, eigenvectors = np.linalg.eigh(deformation.T @ deformation)
    if np.any(eigenvalues <= 0.0):
        raise DatasetCampaignError("NPT block mean produced a singular deformation")
    strain = (eigenvectors * (0.5 * np.log(eigenvalues))) @ eigenvectors.T
    shear = math.sqrt(2.0) * strain[[1, 0, 0], [2, 2, 1]]
    return np.concatenate([np.diag(strain), shear])


def assess_npt(
    result: Mapping[str, Any],
    cell_samples: str | os.PathLike[str],
    *,
    mode: str,
    maximum_volume_block_difference_fraction: float = 0.005,
    maximum_strain_block_difference: float = 2.0e-3,
    maximum_mean_site_displacement_A: float = 0.3,
) -> dict[str, Any]:
    """Compare the two halves of the NPT cell trace and check that the atoms kept their sites.

    The strain test uses the Hencky strain between the half means, projected on the strain components
    that the barostat ``mode`` moves.
    """

    cells = _cells_from_samples(Path(cell_samples))
    halves = np.array_split(cells, [len(cells) // 2])
    first, second = (half.mean(axis=0) for half in halves)
    volumes = np.asarray([np.abs(np.linalg.det(half)).mean() for half in halves])
    volume_difference = float(abs(volumes[1] - volumes[0]) / volumes.mean())
    strain = _kelvin_hencky(second, first)
    groups = npt_barostat_spec(mode).kelvin_component_groups
    components = [[_KELVIN_COMPONENTS.index(name) for name in group] for group in groups]
    maximum_strain = max(abs(float(np.mean(strain[indices]))) for indices in components)
    site = result["site_motion"]
    mean_shift = float(site["maximum_mean_nonaffine_displacement_A"])
    lost = int(site["site_identity_lost_atom_count"])
    failures = []
    if volume_difference > maximum_volume_block_difference_fraction:
        failures.append("volume-block-drift")
    if maximum_strain > maximum_strain_block_difference:
        failures.append("strain-block-drift")
    if mean_shift > maximum_mean_site_displacement_A:
        failures.append("mean-site-shift")
    if lost:
        failures.append("site-identity")
    return {
        "passed": not failures,
        "failure_reasons": failures,
        "npt_mode": mode,
        "active_strain_component_groups": [list(group) for group in groups],
        "volume_block_difference_fraction": volume_difference,
        "maximum_active_hencky_strain_block_difference": maximum_strain,
        "maximum_mean_nonaffine_displacement_A": mean_shift,
        "maximum_atom_rms_nonaffine_displacement_A": float(site["maximum_atom_rms_nonaffine_displacement_A"]),
        "site_identity_lost_atom_count": lost,
    }


def _current_fl_gate(campaign: Mapping[str, Any], retained: Mapping[str, Any]) -> Mapping[str, Any]:
    """Judge a retained FL result by the campaign's current dissipation limit, which may have changed.

    A dissipation rejection retains its result, so a higher limit can accept it.
    """

    dissipation_rejected = (retained.get("rejection") or {}).get("reason") == "fl-dissipation"
    if retained.get("status") == "complete":
        compact = retained
    elif retained.get("status") == "rejected" and dissipation_rejected and "result" in retained:
        compact = retained["result"]
    else:
        return retained
    return _judge_fl(campaign, compact)
