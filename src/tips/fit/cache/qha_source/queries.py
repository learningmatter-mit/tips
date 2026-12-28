"""Query dictionaries of a draw, and the MD states and pressure pairs appended to them."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import CACHE_LABEL_FIELDS, MD_ANHARMONIC_TARGET_FIELD

from .md_tables import MD_PAIR_FIELDS
from .settings import EV_A3_PER_GPA, KB_EV_PER_K

Queries = dict[str, npt.NDArray[Any]]


def empty_queries() -> Queries:
    """A draw without queries."""

    n_fields = len(CACHE_LABEL_FIELDS)
    return {
        "query_temperature_K": np.zeros(0, dtype=np.float32),
        "query_pressure_GPa": np.zeros(0, dtype=np.float32),
        "targets": np.zeros((0, n_fields), dtype=np.float32),
        "target_valid": np.zeros((0, n_fields), dtype=np.bool_),
        "query_generation_failed": np.zeros(0, dtype=np.bool_),
    }


def append_queries(
    result: Queries,
    temperature_K: npt.NDArray[Any],
    pressure_GPa: npt.NDArray[Any],
    targets: npt.NDArray[Any] | None = None,
    valid: npt.NDArray[np.bool_] | None = None,
) -> Queries:
    """``result`` with further queries, without labels by default."""

    k = temperature_K.shape[0]
    shape = (k, result["targets"].shape[1])
    added = {
        "query_temperature_K": temperature_K.astype(np.float32),
        "query_pressure_GPa": pressure_GPa.astype(np.float32),
        "targets": np.full(shape, np.nan, dtype=result["targets"].dtype) if targets is None else targets,
        "target_valid": np.zeros(shape, dtype=np.bool_) if valid is None else valid,
    }
    out = dict(result)
    for name, values in added.items():
        out[name] = np.concatenate((result[name], values))
    if "query_generation_failed" in result:
        failed = np.asarray(result["query_generation_failed"], dtype=np.bool_)
        out["query_generation_failed"] = np.concatenate((failed, np.zeros(k, np.bool_)))
    if MD_ANHARMONIC_TARGET_FIELD in result:
        missing = np.full(k, np.nan, dtype=np.float32)
        out[MD_ANHARMONIC_TARGET_FIELD] = np.concatenate((result[MD_ANHARMONIC_TARGET_FIELD], missing))
    return out


def thin_rows(
    weights: npt.NDArray[np.float64], rng: np.random.Generator
) -> npt.NDArray[np.bool_]:
    """Keep each row with probability equal to its weight, so a weight scales the row's expected share of its loss."""

    return rng.random(weights.shape[0]) < weights


def md_state_log_theta_eff(
    states: npt.NDArray[np.float64], reference_energy_eV_per_atom: float
) -> npt.NDArray[np.float64]:
    """``ln theta_eff`` of MD states ``[T, P, g(, V)]``.

    A classical harmonic solid has ``F - E_static = 3 kB T ln(theta_log / T)``, so
    ``theta_eff = T exp((g - P V - E_ref) / (3 kB T))``. For P > 0 this overestimates the zero-pressure value, more so
    without a volume, where ``P V`` is not subtracted.
    """

    temperature = states[:, 0]
    free_energy = states[:, 2].copy()
    if states.shape[1] > 3:
        work = states[:, 1] * states[:, 3] * EV_A3_PER_GPA
        free_energy -= np.where(np.isfinite(work), work, 0.0)
    return np.log(temperature) + (free_energy - float(reference_energy_eV_per_atom)) / (
        3.0 * KB_EV_PER_K * temperature
    )


def append_md_state_queries(
    result: Queries,
    states: npt.NDArray[np.float64] | None,
    count: int,
    reference_energy_eV_per_atom: float,
    rng: np.random.Generator,
    replace: bool = False,
    weights: npt.NDArray[np.float64] | None = None,
    anharmonic_targets: npt.NDArray[np.float64] | None = None,
) -> Queries:
    """Append MD states, whose only label is the Gibbs residual G - E_reference.

    At most ``count`` distinct states are drawn, or exactly ``count`` with ``replace``. ``weights`` (per state, in
    [0, 1]) then thins them (:func:`thin_rows`). ``anharmonic_targets`` (per state, eV/atom, NaN where there is none)
    adds MD_ANHARMONIC_TARGET_FIELD for every query of the result, without further random draws.
    """

    if states is None or count == 0 or len(states) == 0:
        return result
    size = count if replace else min(count, len(states))
    index = rng.choice(len(states), size=size, replace=replace)
    if weights is not None:
        index = index[thin_rows(weights[index], rng)]
    selected = states[index]
    k = selected.shape[0]
    n_fields = result["targets"].shape[1]
    targets = np.full((k, n_fields), np.nan, dtype=result["targets"].dtype)
    targets[:, 0] = selected[:, 2] - float(reference_energy_eV_per_atom)
    valid = np.zeros((k, n_fields), dtype=np.bool_)
    valid[:, 0] = True
    out = append_queries(result, selected[:, 0], selected[:, 1], targets, valid)
    if anharmonic_targets is not None:
        before = np.full(int(result["query_temperature_K"].shape[0]), np.nan, dtype=np.float32)
        added = np.asarray(anharmonic_targets, dtype=np.float64)[index].astype(np.float32)
        out[MD_ANHARMONIC_TARGET_FIELD] = np.concatenate((before, added))
    return out


def append_md_pair_queries(
    result: Queries,
    pairs: npt.NDArray[np.float64] | None,
    count: int,
    rng: np.random.Generator,
    replace: bool = False,
    weights: npt.NDArray[np.float64] | None = None,
) -> Queries:
    """Append the queries (T, 0) and (T, P) of up to ``count`` MD pairs, without QHA targets.

    ``md_pair_local_index`` holds the two query indices of each pair, and ``md_dg``, ``md_v0`` and ``md_v`` its labels.
    They are empty for materials without pairs. ``replace`` and ``weights`` act as in :func:`append_md_state_queries`.
    """

    start = int(result["query_temperature_K"].shape[0])
    if pairs is None or count == 0 or len(pairs) == 0:
        selected = np.zeros((0, len(MD_PAIR_FIELDS)), dtype=np.float64)
    else:
        size = count if replace else min(count, len(pairs))
        index = rng.choice(len(pairs), size=size, replace=replace)
        if weights is not None:
            index = index[thin_rows(weights[index], rng)]
        selected = pairs[index]
    k = selected.shape[0]
    temperature = np.repeat(selected[:, 0], 2).astype(np.float32)
    pressure = np.stack((np.zeros(k), selected[:, 1]), axis=1).reshape(-1).astype(np.float32)
    out = append_queries(result, temperature, pressure)
    out["md_pair_local_index"] = start + np.stack(
        (2 * np.arange(k), 2 * np.arange(k) + 1), axis=1
    ).astype(np.int64)
    out["md_dg"] = selected[:, 2].astype(np.float32)
    out["md_v0"] = selected[:, 3].astype(np.float32)
    out["md_v"] = selected[:, 4].astype(np.float32)
    return out
