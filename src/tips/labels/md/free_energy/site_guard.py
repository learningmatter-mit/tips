"""Site-identity guard: every atom must keep its own lattice site.

The guard removes the mass-weighted common translation of the displacements ``u_i`` from the ideal
sites and asks whether the labeled atom-to-site map is still the unique minimum-cost periodic
bijection. With the cost ``sum_i |r_i - s_p(i)|^2``, every other bijection ``p`` must cost more than
the identity by ``MARGIN_EPSILON_FRACTION * d_nn^2``, where ``d_nn`` is the ideal nearest-site
distance. A bound on each row certifies ordinary vibrations, and an assignment solve decides the rest.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from ase.geometry import find_mic

from .common import CampaignError
from .estimators import switching_schedule

GUARD_METHOD = "periodic-minimum-cost-bijective-assignment-every-step-v1"
MARGIN_EPSILON_FRACTION = 1.0e-6
MAX_REPORTED_FAILURE_INDICES = 32
SCHEDULE_ROUNDOFF_ULPS = 1024


def _site_guard_inputs() -> dict[str, Any]:
    return {
        "method": GUARD_METHOD,
        "epsilon_fraction": MARGIN_EPSILON_FRACTION,
        "frequency": "every-integration-step",
    }


def guarded_switching_schedule(steps: int, direction: Literal["forward", "reverse"]) -> np.ndarray:
    """Switching schedule made exactly monotonic and exact at both ends; fails beyond roundoff."""

    grid = np.asarray(switching_schedule(steps, direction), dtype=np.float64)
    tolerance = SCHEDULE_ROUNDOFF_ULPS * np.finfo(np.float64).eps
    if not np.all(np.isfinite(grid)) or np.any(grid < -tolerance) or np.any(grid > 1.0 + tolerance):
        raise CampaignError("switching schedule leaves [0, 1] beyond roundoff tolerance")
    np.clip(grid, 0.0, 1.0, out=grid)
    first, last, sign, accumulate = (
        (0.0, 1.0, 1.0, np.maximum) if direction == "forward" else (1.0, 0.0, -1.0, np.minimum)
    )
    grid[0], grid[-1] = first, last
    if np.any(sign * np.diff(grid) < -tolerance):
        raise CampaignError(f"{direction} switching schedule is nonmonotonic beyond roundoff")
    accumulate.accumulate(grid, out=grid)
    grid[0], grid[-1] = first, last
    return grid


# ---- one configuration ----


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise CampaignError(f"{name} must be finite") from error
    if not math.isfinite(result):
        raise CampaignError(f"{name} must be finite")
    return result


def _minimum_image(vectors: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    mic, _ = find_mic(np.asarray(vectors, dtype=np.float64), cell, pbc=pbc)
    result = np.asarray(mic, dtype=np.float64)
    if result.shape != np.asarray(vectors).shape or not np.all(np.isfinite(result)):
        raise CampaignError("periodic minimum-image calculation returned invalid vectors")
    return result


def periodic_site_identity_guard(
    atoms: Any,
    reference_scaled_positions: Sequence[Sequence[float]] | np.ndarray,
    ideal_nearest_neighbor_A: float,
    *,
    epsilon_fraction: float = MARGIN_EPSILON_FRACTION,
    element_nearest_neighbor_A: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Decide whether the atoms sit on their own sites, and return the margins of the decision.

    All sites compete for an atom. With ``element_nearest_neighbor_A``, only the sites of its own
    element compete, and each element has its own nearest-site distance.
    """

    reference = np.asarray(reference_scaled_positions, dtype=np.float64)
    atom_count = len(atoms)
    if reference.shape != (atom_count, 3) or not np.all(np.isfinite(reference)):
        raise CampaignError("one finite reference site is required per labeled atom")
    nearest = _finite(ideal_nearest_neighbor_A, "ideal_nearest_neighbor_A")
    epsilon = _finite(epsilon_fraction, "epsilon_fraction")
    if nearest <= 0.0 or not 0.0 < epsilon < 1.0:
        raise CampaignError("nearest-neighbor distance and margin epsilon are invalid")
    cell = np.asarray(atoms.cell, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or not np.any(pbc):
        raise CampaignError("site guard requires a finite periodic cell")
    positions = np.asarray(atoms.positions, dtype=np.float64)
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(masses) & (masses > 0.0)):
        raise CampaignError("site guard received invalid positions or masses")

    sites = reference @ cell
    own_raw = _minimum_image(positions - sites, cell, pbc)
    common_translation = np.sum(own_raw * masses[:, None], axis=0) / masses.sum()
    own_vectors = _minimum_image(own_raw - common_translation, cell, pbc)
    own_squared = np.einsum("ij,ij->i", own_vectors, own_vectors)
    state = (sites, own_vectors, own_squared, cell, pbc, epsilon)
    if element_nearest_neighbor_A is None:
        result = _all_site_assignment(*state, nearest)
    else:
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        spacing = np.asarray(
            [float(element_nearest_neighbor_A.get(int(number), math.inf)) for number in numbers]
        )
        if np.any(~(spacing > 0.0)):
            raise CampaignError("element nearest-site spacings must be positive")
        result = _same_element_assignment(*state, numbers, spacing)
    rms = float(np.sqrt(np.mean(own_squared)))
    return {
        **result,
        "mass_weighted_common_translation_A": common_translation.tolist(),
        "epsilon_fraction": epsilon,
        "ideal_nearest_neighbor_distance_A": nearest,
        "maximum_d_own_A": float(np.sqrt(own_squared).max(initial=0.0)),
        "rms_displacement_A": rms,
        "lindemann_ratio": rms / nearest,
    }


def _all_site_assignment(
    sites: np.ndarray,
    own_vectors: np.ndarray,
    own_squared: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    epsilon: float,
    nearest: float,
) -> dict[str, Any]:
    """Certify the identity among all sites; margins are in units of ``nearest^2``."""

    atom_count = len(sites)
    scale = nearest * nearest
    ratios = np.sqrt(own_squared) / nearest
    # For d < d_nn/2 the triangle inequality gives d_other^2 - d_own^2 >= d_nn^2 - 2 d_nn d_own.
    margins = 1.0 - 2.0 * ratios
    competitors = np.flatnonzero(margins <= epsilon)
    nearest_other = np.full(atom_count, -1, dtype=np.int64)
    for atom_index in competitors:
        vectors = _minimum_image(sites[atom_index] + own_vectors[atom_index] - sites, cell, pbc)
        squared = np.einsum("ij,ij->i", vectors, vectors)
        squared[atom_index] = math.inf
        other = nearest_other[atom_index] = int(np.argmin(squared))
        margins[atom_index] = (squared[other] - own_squared[atom_index]) / scale

    # Any other bijection moves at least two rows, so the two smallest margins bound its excess cost.
    gap = math.inf if atom_count < 2 else float(np.partition(margins, 1)[:2].sum())
    certified, optimal = gap > epsilon, True
    exact, tested_gap = not certified, None
    assignment = np.arange(atom_count, dtype=np.int64)
    if exact:
        tested_gap, best, tolerance = _best_reassignment(
            sites, own_vectors, cell, pbc, scale, epsilon
        )
        optimal = tested_gap >= -tolerance
        certified = tested_gap > epsilon + tolerance
        gap = epsilon + tolerance if certified else tested_gap
        if not certified:
            assignment = best
    return _assignment_record(
        assignment,
        margins,
        nearest_other,
        competitors,
        ratios,
        gap=gap,
        tested_gap=tested_gap,
        exact=exact,
        optimal=optimal,
        certified=certified,
    )


def _same_element_assignment(
    sites: np.ndarray,
    own_vectors: np.ndarray,
    own_squared: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    epsilon: float,
    numbers: np.ndarray,
    spacing: np.ndarray,
) -> dict[str, Any]:
    """Certify the identity among the sites of each element, one element block at a time.

    Margins are in units of the squared nearest-site distance of the element. An element with a
    single atom has infinite spacing and no competitor.
    """

    atom_count = numbers.size
    finite = np.isfinite(spacing)
    ratios = np.where(finite, np.sqrt(own_squared) / np.where(finite, spacing, 1.0), 0.0)
    margins = np.where(finite, 1.0 - 2.0 * ratios, math.inf)
    competitors = np.flatnonzero(margins <= epsilon)
    nearest_other = np.full(atom_count, -1, dtype=np.int64)
    for atom_index in competitors:
        same = np.flatnonzero(numbers == numbers[atom_index])
        aligned = sites[atom_index] + own_vectors[atom_index]
        vectors = _minimum_image(aligned - sites[same], cell, pbc)
        squared = np.einsum("ij,ij->i", vectors, vectors)
        squared[same == atom_index] = math.inf
        best = int(np.argmin(squared))
        nearest_other[atom_index] = int(same[best])
        margins[atom_index] = (squared[best] - own_squared[atom_index]) / spacing[atom_index] ** 2

    optimal, tested_gap = True, None
    assignment = np.arange(atom_count, dtype=np.int64)
    blocks = [np.flatnonzero(numbers == number) for number in np.unique(numbers)]
    gaps = [
        float(np.partition(margins[rows], 1)[:2].sum())
        if rows.size >= 2 and np.isfinite(spacing[rows[0]])
        else math.inf
        for rows in blocks
    ]
    exact = not min(gaps) > epsilon
    for block, rows in enumerate(blocks):
        if gaps[block] > epsilon:
            continue
        block_gap, best_columns, tolerance = _best_reassignment(
            sites[rows], own_vectors[rows], cell, pbc, float(spacing[rows[0]] ** 2), epsilon
        )
        optimal &= bool(block_gap >= -tolerance)
        if tested_gap is None or block_gap < tested_gap:
            tested_gap = block_gap
        if block_gap > epsilon + tolerance:
            gaps[block] = epsilon + tolerance
        else:
            gaps[block] = block_gap
            assignment[rows] = rows[best_columns]
    gap = min(gaps)
    record = _assignment_record(
        assignment,
        margins,
        nearest_other,
        competitors,
        ratios,
        gap=gap,
        tested_gap=tested_gap,
        exact=exact,
        optimal=optimal,
        certified=gap > epsilon,
    )
    return {**record, "site_competitors": "same-element"}


def _best_reassignment(
    sites: np.ndarray,
    own_vectors: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    scale: float,
    epsilon: float,
) -> tuple[float, np.ndarray, float]:
    """Cheapest bijection that moves at least one atom.

    Returns its cost above the identity in units of *scale* (infinite when every row is far from a
    tie), the site index of each atom, and the numerical tolerance of the cost.
    """

    from scipy.optimize import linear_sum_assignment

    count = len(sites)
    aligned = sites + own_vectors
    costs = np.empty((count, count), dtype=np.float64)
    # Chunks bound the memory of the minimum-image search in cells of about 1,000 atoms.
    chunk = 16
    for start in range(0, count, chunk):
        vectors = aligned[start : start + chunk, None, :] - sites[None, :, :]
        images = _minimum_image(vectors.reshape(-1, 3), cell, pbc).reshape(vectors.shape)
        costs[start : start + chunk] = np.einsum("ijk,ijk->ij", images, images)
    identity_cost = float(np.trace(costs))
    row_margins = costs - np.diag(costs)[:, None]
    np.fill_diagonal(row_margins, math.inf)
    tolerance = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(identity_cost)) / scale
    best_gap = math.inf
    best = np.arange(count, dtype=np.int64)
    # A reassignment within the gap has at least one row with half of it or less.
    for row in np.flatnonzero(row_margins.min(axis=1) / scale <= 0.5 * (epsilon + tolerance)):
        diagonal = float(costs[row, row])
        costs[row, row] = math.inf
        rows, columns = linear_sum_assignment(costs)
        gap = (float(costs[rows, columns].sum()) - identity_cost) / scale
        costs[row, row] = diagonal
        if gap < best_gap:
            best_gap = gap
            best = np.empty(count, dtype=np.int64)
            best[rows] = columns
    return best_gap, best, tolerance


def _assignment_record(
    assignment: np.ndarray,
    margins: np.ndarray,
    nearest_other: np.ndarray,
    competitors: np.ndarray,
    ratios: np.ndarray,
    *,
    gap: float,
    tested_gap: float | None,
    exact: bool,
    optimal: bool,
    certified: bool,
) -> dict[str, Any]:
    failed = np.flatnonzero(assignment != np.arange(assignment.size))
    weakest = int(np.argmin(margins))
    other = int(nearest_other[weakest])
    return {
        "stable_site_identity": bool(optimal and certified and failed.size == 0),
        "assignment_identity_optimal": bool(optimal),
        "assignment_unique_with_hysteresis": bool(certified),
        "assignment_check_mode": (
            "exact-periodic-hungarian" if exact else "two-row-margin-lower-bound"
        ),
        "assignment_gap_lower_bound_normalized": gap,
        "minimum_tested_assignment_gap_normalized": tested_gap,
        "migrated_atom_count": int(failed.size),
        "migrated_atom_indices": failed[:MAX_REPORTED_FAILURE_INDICES].tolist(),
        "migrated_atom_indices_truncated": failed.size > MAX_REPORTED_FAILURE_INDICES,
        "minimum_normalized_margin": gap,
        "minimum_local_normalized_margin": float(margins[weakest]),
        "minimum_margin_atom_index": weakest,
        "minimum_margin_is_exact_competitor": other >= 0,
        "minimum_margin_nearest_other_site_index": None if other < 0 else other,
        "exact_competitor_atom_count": int(competitors.size),
        "maximum_d_own_over_d_nn": float(ratios.max(initial=0.0)),
    }


# ---- history of a trajectory ----

# Running maxima of a history and the diagnostic each one follows.
_MAXIMA = {
    "maximum_d_own_A": "maximum_d_own_A",
    "maximum_d_own_over_d_nn": "maximum_d_own_over_d_nn",
    "maximum_rms_displacement_A": "rms_displacement_A",
    "maximum_lindemann_ratio": "lindemann_ratio",
}
_MINIMA = ("minimum_normalized_margin", "minimum_local_normalized_margin")


def new_guard_history() -> dict[str, Any]:
    return {
        "checks": 0,
        **dict.fromkeys(_MINIMA, math.inf),
        "exact_hungarian_checks": 0,
        "maximum_migrated_atom_count": 0,
        **dict.fromkeys(_MAXIMA, 0.0),
        "sum_rms_displacement_A": 0.0,
        "sum_squared_rms_displacement_A2": 0.0,
        "final": None,
        "first_failure": None,
    }


def update_guard_history(
    history: dict[str, Any], diagnostic: Mapping[str, Any], *, step: int
) -> None:
    history["checks"] += 1
    for key in _MINIMA:
        history[key] = min(float(history[key]), float(diagnostic[key]))
    if diagnostic["assignment_check_mode"] == "exact-periodic-hungarian":
        history["exact_hungarian_checks"] += 1
    history["maximum_migrated_atom_count"] = max(
        history["maximum_migrated_atom_count"], diagnostic["migrated_atom_count"]
    )
    for key, source in _MAXIMA.items():
        history[key] = max(float(history[key]), float(diagnostic[source]))
    rms = float(diagnostic["rms_displacement_A"])
    history["sum_rms_displacement_A"] += rms
    history["sum_squared_rms_displacement_A2"] += rms * rms
    history["final"] = {"step": step, **diagnostic}
    if not diagnostic["stable_site_identity"] and history["first_failure"] is None:
        history["first_failure"] = {"step": step, **diagnostic}


def guard_history_summary(history: Mapping[str, Any]) -> dict[str, Any]:
    checks = int(history["checks"])
    final = history.get("final")
    if checks <= 0 or not isinstance(final, Mapping):
        raise CampaignError("site guard history is empty")
    second_moment = float(history["sum_squared_rms_displacement_A2"]) / checks
    stable = history.get("first_failure") is None
    return {
        "stable_site_identity": stable,
        "assignment_identity_optimal": stable,
        "assignment_unique_with_hysteresis": stable,
        "checks": checks,
        "minimum_normalized_margin": float(history["minimum_normalized_margin"]),
        "minimum_local_normalized_margin": float(history["minimum_local_normalized_margin"]),
        "exact_hungarian_checks": int(history["exact_hungarian_checks"]),
        "maximum_migrated_atom_count": int(history["maximum_migrated_atom_count"]),
        "first_failure": history.get("first_failure"),
        "maximum_d_own_A": float(history["maximum_d_own_A"]),
        "maximum_d_own_over_d_nn": float(history["maximum_d_own_over_d_nn"]),
        "rms_displacement_A": {
            "mean": float(history["sum_rms_displacement_A"]) / checks,
            "root_mean_square": math.sqrt(max(0.0, second_moment)),
            "maximum": float(history["maximum_rms_displacement_A"]),
            "final": float(final["rms_displacement_A"]),
        },
        "lindemann_ratio": {
            "maximum": float(history["maximum_lindemann_ratio"]),
            "final": float(final["lindemann_ratio"]),
        },
        "final": dict(final),
    }


def _certificate_holds(site: Any, checks: int) -> bool:
    """Whether the guard summary in a stage result covers *checks* checks without a failure."""

    return (
        isinstance(site, Mapping)
        and site.get("stable_site_identity") is True
        and site.get("first_failure") is None
        and site.get("maximum_migrated_atom_count") == 0
        and site.get("checks") == checks
        and _finite(site.get("minimum_normalized_margin"), "minimum_normalized_margin")
        > MARGIN_EPSILON_FRACTION
    )


# ---- checks of a loaded checkpoint ----


def _load_guard_history(
    arrays: Mapping[str, np.ndarray], completed_steps: int, interval: int = 1
) -> dict[str, Any]:
    """Guard history of a checkpoint, which must cover every checked step without a failure."""

    try:
        history = json.loads(str(np.asarray(arrays["guard_history_json"]).item()))
    except (TypeError, ValueError) as error:
        raise CampaignError("checkpoint has invalid guard history") from error
    if not isinstance(history, dict):
        raise CampaignError("checkpoint guard history must be an object")
    if completed_steps % interval or int(history.get("checks", -1)) != (
        completed_steps // interval + 1
    ):
        raise CampaignError("checkpoint site-guard history is not complete")
    if history.get("first_failure") is not None:
        raise CampaignError("refusing to resume a trajectory after a site-identity failure")
    summary = guard_history_summary(history)
    if (
        summary["maximum_migrated_atom_count"] != 0
        or summary["minimum_normalized_margin"] <= MARGIN_EPSILON_FRACTION
    ):
        raise CampaignError("checkpoint site-guard certificate is invalid")
    return history


def _validate_checkpoint_atoms(atoms: Any, label: str) -> None:
    cell = np.asarray(atoms.cell, dtype=np.float64)
    if (
        not all(np.all(np.isfinite(v)) for v in (atoms.positions, atoms.get_momenta(), cell))
        or abs(float(np.linalg.det(cell))) <= 0.0
    ):
        raise CampaignError(f"{label} checkpoint has invalid atomic state")


def _validate_resumed_guard_state(
    history: Mapping[str, Any], diagnostic: Mapping[str, Any], completed_steps: int
) -> None:
    """Compare the last recorded diagnostic with the one recomputed from the checkpoint coordinates."""

    final = history.get("final")
    if not isinstance(final, Mapping) or final.get("step") != completed_steps:
        raise CampaignError("checkpoint final site-guard record has the wrong step")
    if not diagnostic.get("stable_site_identity"):
        raise CampaignError("checkpoint coordinates fail the current site-identity guard")
    for key in (*_MINIMA, "maximum_d_own_A", "rms_displacement_A", "lindemann_ratio"):
        if not math.isclose(
            _finite(final.get(key), f"checkpoint final {key}"),
            _finite(diagnostic.get(key), f"recomputed final {key}"),
            rel_tol=1.0e-11,
            abs_tol=1.0e-12,
        ):
            raise CampaignError(f"checkpoint final site-guard diagnostic changed: {key}")
    for key in (
        "stable_site_identity",
        "assignment_identity_optimal",
        "assignment_unique_with_hysteresis",
        "assignment_check_mode",
        "migrated_atom_count",
    ):
        if final.get(key) != diagnostic.get(key):
            raise CampaignError(f"checkpoint final site-guard diagnostic changed: {key}")
