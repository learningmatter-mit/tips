"""Benchmark section of the same-formula MD pairs: signs, errors, ground states and crossing temperatures of dG."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from tips.fit.train.benchmark_metrics import (
    crossing_metrics,
    ground_state_accuracy,
    md_crossing_pairs,
    pair_state_metrics,
    polymorph_pair_states,
    sign_accuracy_table,
    sign_changes,
)
from tips.fit.train.benchmark_queries import (
    CATEGORIES,
    Predictions,
    concat,
    grid_queries,
    log,
    state_queries,
)

CROSSING_GRID_POINTS = 101


def clean_zero_pressure(states: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Zero-pressure states of the pairs' materials without the flagged ones and those above the termination
    pressure."""

    keep = (states.p_mGPa == 0) & ~states.above_p_term & ~states.multi_state
    return states[keep & states.material_id.isin(set(pairs.a) | set(pairs.b))]


def crossing_grid_queries(table: pd.DataFrame, mode: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per formula, a linear temperature grid over the shared windows of its MD-crossing pairs."""

    grids: dict[str, np.ndarray] = {}
    frames = []
    for formula, group in table[table.md_crosses].groupby("formula_key"):
        grid = np.round(np.linspace(group.T_first.min(), group.T_last.max(), CROSSING_GRID_POINTS), 3)
        grids[formula] = grid
        materials = sorted(set(group.a) | set(group.b))
        frames.append(grid_queries(materials, grid, "temperature_K", 0.0, [mode]))
    return concat(frames), grids


def polymorph_queries(
    states: pd.DataFrame, mode: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[pd.DataFrame]]:
    """The pair states of the section, the temperature grid of each formula and the queries."""

    pairs = polymorph_pair_states(states)
    log(
        f"MD polymorph pair states: {len(pairs)} ({(pairs.p_mGPa == 0).sum()} at P = 0), "
        f"{pd.concat([pairs.a, pairs.b]).nunique()} materials"
    )
    queries = [state_queries(pairs, mode, material=side) for side in ("a", "b")]
    queries.append(state_queries(clean_zero_pressure(states, pairs), mode, pressure=0.0))
    crossing = md_crossing_pairs(pairs[~pairs.multi])
    grid_frame, grids = crossing_grid_queries(crossing, mode) if len(crossing) else (pd.DataFrame(), {})
    return pairs, grids, [*queries, grid_frame]


def model_crossings(
    table: pd.DataFrame, grids: dict[str, np.ndarray], lookup: Predictions, mode: int
) -> pd.DataFrame:
    """``T_model`` and ``T_bound`` for MD-crossing pairs (see benchmark_metrics.crossing_metrics).

    The model's dG is evaluated on the formula's grid inside each pair's shared MD window.  ``T_model`` is
    the crossing in the MD direction nearest ``T_md``.  Without one, ``T_bound`` is the window edge
    implied by the model's sign (the low-temperature phase stable throughout -> ``T_last``).
    """

    out = table.copy()
    out["T_model"] = math.nan
    out["T_bound"] = math.nan
    cross = out[out.md_crosses]
    if not len(cross):
        return out
    windows, materials_a, materials_b = [], [], []
    for row in cross.itertuples():
        grid = grids[row.formula_key]
        grid = grid[(grid >= row.T_first - 1e-6) & (grid <= row.T_last + 1e-6)]
        windows.append(grid)
        materials_a.append(np.full(len(grid), row.a, dtype=object))
        materials_b.append(np.full(len(grid), row.b, dtype=object))
    temperature = np.concatenate(windows)
    zeros_p = np.zeros(len(temperature))
    d_all = 1e3 * (
        lookup.lookup(pd.Series(np.concatenate(materials_b)), mode, temperature, zeros_p)
        - lookup.lookup(pd.Series(np.concatenate(materials_a)), mode, temperature, zeros_p)
    )
    bounds = np.cumsum([0] + [len(w) for w in windows])
    t_model, t_bound = [], []
    for k, row in enumerate(cross.itertuples()):
        grid, d = windows[k], d_all[bounds[k] : bounds[k + 1]]
        zeros, direction = sign_changes(grid, d)
        wanted = 1.0 if row.dg_last_meV > row.dg_first_meV else -1.0
        matching = zeros[direction == wanted]
        crossing, bound = math.nan, math.nan
        finite = d[np.isfinite(d)]
        if len(matching):
            crossing = float(matching[np.argmin(np.abs(matching - row.T_md))])
        elif len(finite) and np.all(np.sign(finite) == np.sign(row.dg_first_meV)):
            bound = row.T_last
        elif len(finite) and np.all(np.sign(finite) == np.sign(row.dg_last_meV)):
            bound = row.T_first
        t_model.append(crossing)
        t_bound.append(bound)
    out.loc[cross.index, "T_model"] = t_model
    out.loc[cross.index, "T_bound"] = t_bound
    return out


def _by_pressure_and_category(pairs: pd.DataFrame):
    for pressure, block in (("P=0", pairs[pairs.p_mGPa == 0]), ("P>0", pairs[pairs.p_mGPa > 0])):
        for category in CATEGORIES:
            yield pressure, category, block if category == "all" else block[block.category == category]


def _ground_states(states: pd.DataFrame, pairs: pd.DataFrame, lookup: Predictions, mode: int) -> dict[str, Any]:
    """Ground-state identification among the polymorphs of a formula at each clean zero-pressure state."""

    states = clean_zero_pressure(states, pairs).copy()
    states["pred_g_eV_per_atom"] = lookup.lookup(states.material_id, mode, states.temperature_K, states.pressure_GPa)
    states = states[states.pred_g_eV_per_atom.notna()]
    trained = states.split.eq("train")
    keys = [states.formula_key, states.t_mK, states.p_mGPa]
    all_trained = trained.groupby(keys).transform("all")
    none_trained = (~trained).groupby(keys).transform("all")
    category = np.where(all_trained, "trained", np.where(none_trained, "held-out", "mixed"))
    return {c: ground_state_accuracy(states if c == "all" else states[category == c]) for c in CATEGORIES}


def md_polymorph_section(
    pairs: pd.DataFrame,
    states: pd.DataFrame,
    lookup: Predictions,
    grids: dict[str, np.ndarray],
    mode: int,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """The section's report and its tables: summary, bins (sign accuracy by |dG|) and crossings.  "clean" leaves out
    the states flagged multi_state."""

    pairs = pairs.copy()
    pairs["dg_pred_meV"] = 1e3 * (
        lookup.lookup(pairs.b, mode, pairs.temperature_K, pairs.pressure_GPa)
        - lookup.lookup(pairs.a, mode, pairs.temperature_K, pairs.pressure_GPa)
    )
    missing = int(pairs.dg_pred_meV.isna().sum())
    pairs = pairs[pairs.dg_pred_meV.notna()]
    clean = pairs[~pairs.multi]
    summary_table = pd.DataFrame(
        [
            {"subset": subset, "pressure": pressure, "category": category, **pair_state_metrics(chosen)}
            for subset, rows in (("clean", clean), ("all", pairs))
            for pressure, category, chosen in _by_pressure_and_category(rows)
        ]
    )
    bins = []
    for pressure, category, chosen in _by_pressure_and_category(clean):
        table = sign_accuracy_table(chosen.dg_md_meV, chosen.dg_pred_meV)
        table.insert(0, "category", category)
        table.insert(0, "pressure", pressure)
        bins.append(table)

    crossing = md_crossing_pairs(clean)
    if len(crossing):
        crossing = model_crossings(crossing, grids, lookup, mode)
    metrics = {"all": crossing_metrics(crossing)}
    for category in CATEGORIES[1:]:
        metrics[category] = crossing_metrics(crossing[crossing.category == category]) if len(crossing) else {}
    summary = {
        "mode": mode,
        "pair_states_without_prediction": missing,
        "table": summary_table.to_dict(orient="records"),
        "ground_state": _ground_states(states, pairs, lookup, mode),
        "crossings": metrics,
    }
    tables = {
        "summary": summary_table,
        "bins": pd.concat(bins, ignore_index=True),
        "crossings": crossing[crossing.md_crosses] if len(crossing) else crossing,
    }
    return summary, tables
