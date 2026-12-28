"""Benchmark sections of single transitions: the experimental reference pairs and the Ti/Zr and rare-earth pairs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tips.fit.train.benchmark_metrics import (
    MIN_REFERENCE_DG_MEV,
    crossings,
    directed_transition,
    interpolate,
    md_merging,
    onset_rule_summary,
    onset_transition,
    predicted_merging,
    split_category,
    transition_summary,
)
from tips.fit.train.benchmark_queries import (
    CATEGORIES,
    Predictions,
    concat,
    grid_queries,
    state_queries,
)
from tips.fit.train.benchmark_references import attach_cache, default_table, load_transitions

T_GRID = np.arange(10.0, 4000.0 + 1e-9, 10.0)
P_GRID = np.round(np.arange(0.0, 40.0 + 1e-9, 0.1), 4)
FOCUS_GRID = np.arange(300.0, 2000.0 + 1e-9, 10.0)


def shared_md_states(states: pd.DataFrame, low: str, high: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Temperatures (K) that two materials share in ``states``, the MD G(high) - G(low) there (meV/atom) and whether
    either state is flagged multi_state."""

    a, b = (states[states.material_id == material].set_index("t_mK") for material in (low, high))
    shared = sorted(set(a.index) & set(b.index))
    if not shared:
        return np.array([]), np.array([]), np.array([], bool)
    a, b = a.loc[shared], b.loc[shared]
    d = 1e3 * (b.g_eV_per_atom.to_numpy() - a.g_eV_per_atom.to_numpy())
    return a.temperature_K.to_numpy(), d, a.multi_state.to_numpy() | b.multi_state.to_numpy()


def _signed(values: Any, flags: Any = None) -> list[str]:
    """Values as +1.2, with a star where flagged."""

    flags = [False] * len(values) if flags is None else flags
    return [f"{d:+.1f}{'*' if f else ''}" for d, f in zip(values, flags, strict=True)]


# Experimental transitions --------------------------------------------------------------------------------------------


def search_limit(kind: str, x_exp: float) -> float:
    """Upper end of the transition search: twice the experimental value, at least 500 K or 5 GPa above it.
    A crossing beyond it is reported as ``above_range``."""

    if kind == "temperature":
        return float(min(T_GRID[-1], max(2.0 * x_exp, x_exp + 500.0)))
    return float(min(P_GRID[-1], max(2.0 * x_exp, x_exp + 5.0)))


def reference_table() -> Path | None:
    """The dataset experimental/transitions, or None without it."""

    table = default_table()
    return table if table.exists() else None


def reference_transitions(path: Path, index: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The reference transitions whose phases are both cached, with their split ``category`` and
    ``headline`` flag (not an expected PBE failure, value and mapping confidence at least medium)."""

    table, header = load_transitions(path)
    table = attach_cache(table, index)
    table = table[table.cached_low & table.cached_high].reset_index(drop=True)
    table["category"] = split_category(table.split_low, table.split_high)
    table["headline"] = (
        ~table.pbe_failure_expected
        & table.value_confidence.isin(["high", "medium"])
        & table.mapping_confidence.isin(["high", "medium"])
    )
    return table, header


def transition_modes(modes: dict[str, int]) -> list[int]:
    """The distinct query modes of the experimental section."""

    return list(dict.fromkeys([modes["physical"], modes["md"], modes["harmonic"]]))


def experimental_queries(table: pd.DataFrame, modes: list[int], states: pd.DataFrame, md_mode: int) -> pd.DataFrame:
    frames = []
    zero = states[states.p_mGPa == 0]
    for row in table.itertuples():
        ids = [row.mp_id_low, row.mp_id_high]
        if row.kind != "temperature":
            frames.append(grid_queries(ids, P_GRID, "pressure_GPa", row.T_exp_K, modes))
            continue
        frames.append(grid_queries(ids, T_GRID, "temperature_K", row.P_exp_GPa, modes))
        if row.P_exp_GPa == 0.0:
            frames.append(state_queries(zero[zero.material_id.isin(ids)], md_mode, pressure=0.0))
    return pd.concat(frames, ignore_index=True)


def md_reference(states: pd.DataFrame, low: str, high: str, target: float) -> dict[str, Any]:
    """Zero-pressure MD dG(T) = G_high - G_low at shared temperatures (clean and flagged states)."""

    t, d, flags = shared_md_states(states[(states.p_mGPa == 0) & ~states.above_p_term], low, high)
    if not len(t):
        out = {"md_T": "", "md_dG": "", "T_md": math.nan, "md_status": "no_shared_states"}
        return {**out, "dg_md_at_exp_meV": math.nan}
    result = directed_transition(t, d, target)
    status, t_md = result["status"], result["x_pred"]
    if len(t) < 2:
        status, t_md = "single_state", math.nan
    elif status == "found" and not (min(abs(d[0]), abs(d[-1])) > MIN_REFERENCE_DG_MEV):
        # a crossing needs |dG| > 1 meV/atom at both ends of the window
        status, t_md = "unclear_crossing", math.nan
    return {
        "md_T": " ".join(f"{x:.0f}" for x in t),
        "md_dG": " ".join(_signed(d, flags)),
        "T_md": t_md,
        "md_status": status,
        "dg_md_at_exp_meV": interpolate(t, d, target),
        "md_shared_t": t,
    }


def md_reference_merging(states: pd.DataFrame, low: str, high: str, target: float) -> tuple[bool | None, int]:
    """Whether a pair merges in MD (benchmark_metrics.md_merging) and its number of clean states."""

    t, d, flags = shared_md_states(states[(states.p_mGPa == 0) & ~states.above_p_term], low, high)
    if not len(t):
        return None, 0
    return md_merging(t, d, flags, target), int((~flags).sum())


def _transition_row(row: Any, lookup: Predictions, states: pd.DataFrame, modes: dict[str, int]) -> dict[str, Any]:
    """The predicted transition of one reference pair in every mode and its MD crossing."""

    by_temperature = row.kind == "temperature"
    x = T_GRID if by_temperature else P_GRID
    x_exp = row.T_exp_K if by_temperature else row.P_exp_GPa
    low, high = row.mp_id_low, row.mp_id_high
    limit = search_limit(row.kind, x_exp)
    out: dict[str, Any] = {
        "id": row.id,
        "formula": row.formula,
        "kind": row.kind,
        "x_exp": x_exp,
        "unit": "K" if by_temperature else "GPa",
        "T_exp_K": row.T_exp_K,
        "P_exp_GPa": row.P_exp_GPa,
        "low": f"{row.name_low} ({low})",
        "high": f"{row.name_high} ({high})",
        "split_low": row.split_low,
        "split_high": row.split_high,
        "category": row.category,
        "value_confidence": row.value_confidence,
        "mapping_confidence": row.mapping_confidence,
        "pbe_failure_expected": row.pbe_failure_expected,
        "headline": row.headline,
        "dE_static_meV": row.dE_static_meV,
        "search_max": limit,
    }
    # Onset rule of temperature transitions: a pair whose reference merges (displacive phases, polytypes) is scored
    # where the predicted dG first falls below ONSET_DG_MEV.  Clean MD states decide, else the predicted dG.
    onset_columns: dict[str, Any] = {}
    at_zero_pressure = by_temperature and row.P_exp_GPa == 0.0
    md_merged, md_clean = md_reference_merging(states, low, high, x_exp) if at_zero_pressure else (None, 0)
    window = x <= limit + 1e-9
    for mode in transition_modes(modes):
        t, p = (x, row.P_exp_GPa) if by_temperature else (row.T_exp_K, x)
        d = lookup.difference(low, high, mode, t, p)
        result = directed_transition(x[window], d[window], x_exp)
        out[f"m{mode}_status"] = result["status"]
        out[f"m{mode}_x_pred"] = result["x_pred"]
        out[f"m{mode}_bound"] = result["bound"]
        out[f"m{mode}_n_crossings"] = result["n_crossings"]
        out[f"m{mode}_dg_at_exp_meV"] = interpolate(x, d, x_exp)
        below, above = interpolate(x, d, 0.8 * x_exp), interpolate(x, d, min(1.2 * x_exp, x[-1]))
        out[f"m{mode}_bracket_ok"] = bool(below > 0 and above < 0)
        out[f"m{mode}_dg0_meV"] = float(d[0])
        if by_temperature:
            onset = onset_transition(x[window], d[window], x_exp)
            merged = md_merged if md_merged is not None else predicted_merging(x, d)
            rule = onset if merged else result
            onset_columns[f"m{mode}_merging"] = bool(merged)
            onset_columns[f"m{mode}_onset_status"] = onset["status"]
            onset_columns[f"m{mode}_onset_x"] = onset["x_pred"]
            for name in ("status", "x_pred", "bound"):
                onset_columns[f"m{mode}_onset_rule_{name}"] = rule[name]
    if at_zero_pressure:
        md = md_reference(states, low, high, x_exp)
        shared = md.pop("md_shared_t", None)
        out.update(md)
        if shared is not None:
            predicted = lookup.difference(low, high, modes["md"], shared, 0.0)
            out[f"m{modes['md']}_dG_at_md_T"] = " ".join(_signed(predicted))
    if by_temperature:
        out.update({"md_merging": md_merged, "md_merging_clean_states": md_clean, **onset_columns})
    return out


def onset_rule_rows(frame: pd.DataFrame, mode: int) -> pd.DataFrame:
    """Rows of one mode with the onset-rule result under transition_summary's column names."""

    columns = {f"m{mode}_onset_rule_{name}": name for name in ("status", "x_pred", "bound")}
    columns.update({f"m{mode}_{name}": name for name in ("dg_at_exp_meV", "bracket_ok", "merging")})
    keep = ["x_exp", "kind", "category", "headline", "pbe_failure_expected", *columns]
    return frame[[c for c in keep if c in frame]].rename(columns=columns)


def _mode_summary(frame: pd.DataFrame, mode: int) -> dict[str, Any]:
    """transition_summary (and onset_rule_summary) of one mode by subset, kind and split category."""

    subsets = {
        "headline": frame.headline,
        "all": pd.Series(True, index=frame.index),
        "flagged": frame.pbe_failure_expected,
    }

    def by_category(rows: pd.DataFrame, mask: pd.Series, kind: str, summarize: Any) -> dict[str, Any]:
        rows = rows[mask & rows.kind.eq(kind)]
        return {c: summarize(rows if c == "all" else rows[rows.category.eq(c)]) for c in CATEGORIES}

    fields = ("status", "x_pred", "bound", "dg_at_exp_meV", "bracket_ok")
    renamed = frame.rename(columns={f"m{mode}_{name}": name for name in fields})
    out = {
        f"{name}/{kind}": by_category(renamed, mask, kind, transition_summary)
        for name, mask in subsets.items()
        for kind in ("temperature", "pressure")
    }
    if f"m{mode}_onset_rule_status" in frame:
        rows = onset_rule_rows(frame, mode)
        for name, mask in subsets.items():
            out[f"onset_rule/{name}/temperature"] = by_category(rows, mask, "temperature", onset_rule_summary)
    return out


def experimental_section(
    table: pd.DataFrame, lookup: Predictions, states: pd.DataFrame, modes: dict[str, int]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per reference transition, and their summary by mode, subset, kind and split category."""

    frame = pd.DataFrame([_transition_row(row, lookup, states, modes) for row in table.itertuples()])
    summary: dict[str, Any] = {"modes": {str(mode): _mode_summary(frame, mode) for mode in transition_modes(modes)}}
    md_rows = frame[frame["T_md"].notna()] if "T_md" in frame else frame.iloc[0:0]
    if len(md_rows):
        # MD crossing - experiment is the error of the potential, model - MD crossing that of the model.
        mode = modes["md"]
        found = md_rows[f"m{mode}_status"].eq("found")
        model_error = md_rows[f"m{mode}_x_pred"] - md_rows.T_md
        summary["md_vs_experiment"] = {
            "n": len(md_rows),
            "ids": md_rows.id.tolist(),
            "mae_K": float((md_rows.T_md - md_rows.x_exp).abs().mean()),
            "median_signed_K": float((md_rows.T_md - md_rows.x_exp).median()),
            f"mode{mode}_found_fraction": float(found.mean()),
            f"mode{mode}_vs_md_mae_K": float(model_error[found].abs().mean()) if found.any() else None,
        }
    return frame, summary


# Ti/Zr and rare-earth pairs ------------------------------------------------------------------------------------------


def focus_pairs() -> dict[str, tuple[str, str]]:
    """Materials Project ids of two phases of each element."""

    return {
        "Ti hcp-bcc": ("mp-46", "mp-73"),
        "Zr hcp-bcc": ("mp-131", "mp-41"),
        "Gd": ("mp-155", "mp-570087"),
        "Tb": ("mp-11698", "mp-18"),
        "Dy": ("mp-10658", "mp-88"),
        "Ho": ("mp-144", "mp-973986"),
    }


def focus_queries(
    pairs: dict[str, tuple[str, str]], states: pd.DataFrame, modes: list[int], index: pd.DataFrame
) -> pd.DataFrame:
    frames = []
    cached = set(index.material_id)
    for a, b in pairs.values():
        ids = [m for m in (a, b) if m in cached]
        frames.append(grid_queries(ids, FOCUS_GRID, "temperature_K", 0.0, modes))
        zero = states[(states.p_mGPa == 0) & states.material_id.isin(ids)]
        frames += [state_queries(zero, mode, pressure=0.0) for mode in modes]
    return concat(frames)


def focus_section(
    pairs: dict[str, tuple[str, str]],
    states: pd.DataFrame,
    lookup: Predictions,
    modes: list[int],
    index: pd.DataFrame,
) -> pd.DataFrame:
    """Crossings and dG = G_B - G_A of every pair, from MD and in each mode."""

    split = index.set_index("material_id").split
    zero = states[states.p_mGPa == 0]
    rows = []
    for name, (a, b) in pairs.items():
        if a not in split.index or b not in split.index:
            continue
        md_t, md_diff, flags = shared_md_states(zero, a, b)
        row = {
            "pair": name,
            "A": a,
            "B": b,
            "splits": f"{split[a]}/{split[b]}",
            "MD T (K)": ", ".join(f"{t:.0f}" for t in md_t),
            "MD dG B-A (meV)": ", ".join(_signed(md_diff, flags)),
            "MD crossing (K)": ", ".join(f"{t:.0f}" for t in crossings(md_t, md_diff)) or "-",
        }
        for mode in modes:
            grid = lookup.difference(a, b, mode, FOCUS_GRID, 0.0)
            at_md = lookup.difference(a, b, mode, md_t, 0.0)
            row[f"mode {mode} crossing (K)"] = ", ".join(f"{t:.0f}" for t in crossings(FOCUS_GRID, grid)) or "-"
            row[f"mode {mode} dG at MD T (meV)"] = ", ".join(_signed(at_md))
            row[f"mode {mode} dG 300/1000/1500 K"] = ", ".join(
                f"{np.interp(t, FOCUS_GRID, grid):+.1f}" for t in (300.0, 1000.0, 1500.0)
            )
        rows.append(row)
    return pd.DataFrame(rows)
