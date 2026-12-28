"""Metrics of the benchmark.

``dG = G_B - G_A`` for a pair (A, B).  In a reference transition A is the phase stable below it (``low``) and B the one
stable above it (``high``), so ``dG`` falls through zero at the transition.  Energies are in meV/atom unless a column
name says eV.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

KB_EV = 8.617333262145e-5
EV_TO_J_PER_MOL = 96485.33212
# |dG_MD| bins (meV/atom) of the sign accuracy.  MD standard errors are 0.05-0.3 meV/atom.
DG_BINS = (1.0, 2.0, 5.0, 10.0, 25.0, math.inf)
MIN_REFERENCE_DG_MEV = 1.0
CROSSING_TOLERANCES_K = (100.0, 50.0)
ONSET_DG_MEV = 1.0  # two phases with |dG| below this count as merged
NEAR_GRID_COMPRESSED_WIDTHS = 0.2  # near-grid extends the volume grid on the compressed side by this share of its width


# Crossings -----------------------------------------------------------------------------------------------------------


def sign_changes(x: Sequence[float], d: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolated zeros of ``d(x)`` and their direction (-1: + to -, +1: - to +)."""

    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d = x[ok], d[ok]
    s = carried_signs(d)
    i = np.flatnonzero(s[:-1] * s[1:] < 0)
    zeros = x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])
    return zeros, np.sign(d[i + 1] - d[i])


def carried_signs(d: np.ndarray) -> np.ndarray:
    """Signs of ``d``, where an exact zero takes the previous nonzero sign and leading zeros the first one.  A curve
    that is zero at a grid point then has one sign change there."""

    s = np.sign(np.asarray(d, dtype=np.float64))
    nonzero = np.flatnonzero(s)
    if len(nonzero) == len(s) or not len(nonzero):
        return s
    last = np.maximum.accumulate(np.where(s != 0, np.arange(len(s)), -1))
    return np.where(last >= 0, s[np.maximum(last, 0)], s[nonzero[0]])


def crossings(x: Sequence[float], d: Sequence[float]) -> list[float]:
    """All sign changes of ``d(x)``."""

    return [float(z) for z in sign_changes(x, d)[0]]


def directed_transition(x: Sequence[float], d: Sequence[float], target: float) -> dict[str, object]:
    """The predicted transition of a reference pair from ``dG = G_high - G_low`` on a grid ``x``.

    Status ``found``: the +/- crossing nearest ``target``.  ``below_range``: the high phase is stable on the whole grid.
    ``above_range``: the low phase is.  ``inverted``: only -/+ crossings.  ``bound`` is the signed error at the grid
    edge for the two range cases, a lower bound of its magnitude."""

    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    finite = np.isfinite(d) & np.isfinite(x)
    zeros, direction = sign_changes(x, d)
    down = zeros[direction < 0]
    out: dict[str, object] = {"n_crossings": len(zeros), "x_pred": math.nan, "bound": math.nan}
    signs = carried_signs(d[finite])
    if not finite.any():
        out["status"] = "no_prediction"
    elif len(down):
        out["status"] = "found"
        out["x_pred"] = float(down[np.argmin(np.abs(down - target))])
    elif np.all(signs < 0):
        out["status"] = "below_range"
        out["bound"] = float(x[finite][0] - target)
    elif np.all(signs > 0):
        out["status"] = "above_range"
        out["bound"] = float(x[finite][-1] - target)
    else:
        out["status"] = "inverted"
    return out


def interpolate(x: Sequence[float], y: Sequence[float], at: float) -> float:
    """``y(at)`` by linear interpolation, NaN outside the finite range of ``x``."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or not (x[ok].min() <= at <= x[ok].max()):
        return math.nan
    return float(np.interp(at, x[ok], y[ok]))


# Experimental transitions --------------------------------------------------------------------------------------------


def transition_summary(rows: pd.DataFrame) -> dict[str, float]:
    """Aggregate the transitions of one query mode.  Errors are over the ``found`` rows, ``mae_censored`` adds the
    grid-edge bounds of the others, and ``within_*`` counts every row, with misses as failures."""

    n = len(rows)
    if n == 0:
        return {"n": 0}
    found = rows.status.eq("found")
    error = rows.x_pred - rows.x_exp
    relative = (error.abs() / rows.x_exp).where(found)
    censored = error.where(found, rows.bound)
    return {
        "n": int(n),
        "found_fraction": float(found.mean()),
        "inverted_fraction": float(rows.status.eq("inverted").mean()),
        "mae": float(error[found].abs().mean()) if found.any() else math.nan,
        "median_abs_error": float(error[found].abs().median()) if found.any() else math.nan,
        "median_signed_error": float(error[found].median()) if found.any() else math.nan,
        "mae_censored": float(censored.abs().mean()) if censored.notna().any() else math.nan,
        "within_10pct": float((relative <= 0.10).sum() / n),
        "within_25pct": float((relative <= 0.25).sum() / n),
        "dg_at_exp_mae_meV": float(rows.dg_at_exp_meV.abs().mean()),
        "dg_at_exp_median_meV": float(rows.dg_at_exp_meV.median()),
        "bracket_accuracy": float(rows.bracket_ok.mean()),
    }


def onset_transition(
    x: Sequence[float], d: Sequence[float], target: float, threshold: float = ONSET_DG_MEV
) -> dict[str, object]:
    """Onset of a merging transition: where ``dG = G_high - G_low`` first falls below ``threshold``.

    ``below_range``: it is below at the first grid point.  ``above_range``: it never falls below.  ``bound`` is as in
    :func:`directed_transition`."""

    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(d)
    out: dict[str, object] = {"status": "no_prediction", "x_pred": math.nan, "bound": math.nan}
    if not ok.any():
        return out
    x, d = x[ok], d[ok]
    if d[0] < threshold:
        out.update(status="below_range", bound=float(x[0] - target))
        return out
    zeros, direction = sign_changes(x, d - threshold)
    down = zeros[direction < 0]
    if len(down):
        out.update(status="found", x_pred=float(down[0]))
    else:
        out.update(status="above_range", bound=float(x[-1] - target))
    return out


def md_merging(
    t: Sequence[float],
    d: Sequence[float],
    flagged: Sequence[bool],
    target: float,
    threshold: float = ONSET_DG_MEV,
) -> bool | None:
    """Whether the MD free energies of a pair merge at the transition instead of crossing, None without clean states.

    ``t`` and ``d`` are the temperatures and ``dG = G_high - G_low`` of the shared states, ``flagged`` their multi-state
    flags.  A pair merges when ``|dG| <= threshold`` at every clean state at or above ``target``, or at the hottest
    clean state when none is above.  This happens for polytypes and for displacive pairs whose low-symmetry phase turns
    into the high-symmetry one in MD."""

    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(d) & ~np.asarray(flagged, dtype=bool)
    if not ok.any():
        return None
    t, d = t[ok], d[ok]
    above = t >= target
    chosen = d[above] if above.any() else d[t == t.max()]
    return bool(np.all(np.abs(chosen) <= threshold))


def predicted_merging(
    x: Sequence[float], d: Sequence[float], threshold: float = ONSET_DG_MEV
) -> bool:
    """The merging test on a predicted ``dG(x)``, for pairs without clean MD states: it falls below ``threshold`` and
    never below ``-threshold`` afterwards.  ``x`` is the whole temperature grid, so that a crossing beyond the search
    window counts."""

    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(np.asarray(x, dtype=np.float64)) & np.isfinite(d)]
    entered = np.flatnonzero(d < threshold)
    return bool(len(entered) and np.all(d[entered[0] :] >= -threshold))


def onset_rule_summary(rows: pd.DataFrame) -> dict[str, float]:
    """:func:`transition_summary` of the onset rule, which scores the onset for the rows marked ``merging`` and the sign
    change for the others, with the merging pairs' own figures."""

    out = transition_summary(rows)
    if not out.get("n"):
        return out
    merging = rows[rows.merging.fillna(False).astype(bool)]
    out["merging"] = len(merging)
    if len(merging):
        part = transition_summary(merging)
        out["merging_found_fraction"] = part["found_fraction"]
        out["merging_median_abs_error"] = part["median_abs_error"]
        out["merging_within_25pct"] = part["within_25pct"]
    return out


# Polymorph pairs -----------------------------------------------------------------------------------------------------


def split_category(split_a: pd.Series, split_b: pd.Series) -> pd.Series:
    """'trained' (both phases in the training split), 'held-out' (neither) or 'mixed'."""

    a, b = split_a.eq("train"), split_b.eq("train")
    return pd.Series(
        np.where(a & b, "trained", np.where(~a & ~b, "held-out", "mixed")), index=split_a.index
    )


def polymorph_pair_states(states: pd.DataFrame) -> pd.DataFrame:
    """Pairs of materials with the same formula at the same MD state, one row per pair (``a < b``) and state with
    ``dg_md_meV = 1000 (G_b - G_a)``, ``multi`` (either state flagged) and ``category``.  States above the material's
    termination pressure are left out, since they sampled a denser structure."""

    keep = states
    if "above_p_term" in keep:
        keep = keep[~keep.above_p_term]
    shared = ["material_id", "formula_key", "t_mK", "p_mGPa", "g_eV_per_atom", "multi_state", "split"]
    keep = keep[[*shared[:4], "temperature_K", "pressure_GPa", *shared[4:]]]
    counts = keep.groupby(["formula_key", "t_mK", "p_mGPa"]).material_id.transform("nunique")
    keep = keep[counts >= 2]
    left, right = (
        table.rename(
            columns={"material_id": x, "g_eV_per_atom": f"g_{x}", "multi_state": f"multi_{x}", "split": f"split_{x}"}
        )
        for x, table in (("a", keep), ("b", keep[shared]))
    )
    pairs = left.merge(right, on=["formula_key", "t_mK", "p_mGPa"])
    pairs = pairs[pairs.a < pairs.b].reset_index(drop=True)
    pairs["dg_md_meV"] = 1e3 * (pairs.g_b - pairs.g_a)
    pairs["multi"] = pairs.multi_a | pairs.multi_b
    pairs["category"] = split_category(pairs.split_a, pairs.split_b)
    return pairs


def sign_accuracy_table(
    reference: pd.Series, predicted: pd.Series, bins: Iterable[float] = DG_BINS
) -> pd.DataFrame:
    """Sign agreement and error of ``predicted`` in bins of |reference| with inclusive lower edges."""

    edges = list(bins)
    rows = []
    for low, high in itertools.pairwise(edges):
        sel = (reference.abs() >= low) & (reference.abs() < high)
        err = (predicted - reference)[sel]
        rows.append(
            {
                "bin_meV": f"[{low:g}, {high:g})",
                "n": int(sel.sum()),
                "sign_accuracy": float((np.sign(predicted[sel]) == np.sign(reference[sel])).mean())
                if sel.any()
                else math.nan,
                "mae_meV": float(err.abs().mean()) if sel.any() else math.nan,
            }
        )
    return pd.DataFrame(rows)


def pair_state_metrics(pairs: pd.DataFrame, predicted: str = "dg_pred_meV") -> dict[str, float]:
    """Sign accuracy (|dG_MD| >= 1 meV), close-pair accuracy (1-10 meV) and errors of dG."""

    if not len(pairs):
        return {"pair_states": 0}
    ref, pred = pairs.dg_md_meV, pairs[predicted]
    err = pred - ref
    clear = ref.abs() >= MIN_REFERENCE_DG_MEV
    close = clear & (ref.abs() < 10.0)
    return {
        "pair_states": len(pairs),
        "pairs": int(pairs.groupby(["a", "b"]).ngroups),
        "formulas": int(pairs.formula_key.nunique()),
        "sign_accuracy": float((np.sign(pred[clear]) == np.sign(ref[clear])).mean()),
        "sign_accuracy_close": float((np.sign(pred[close]) == np.sign(ref[close])).mean())
        if close.any()
        else math.nan,
        "close_pair_states": int(close.sum()),
        "dg_mae_meV": float(err.abs().mean()),
        "dg_median_error_meV": float(err.median()),
        "dg_rmse_meV": float(np.sqrt((err**2).mean())),
        "dg_mae_close_meV": float(err[close].abs().mean()) if close.any() else math.nan,
    }


def ground_state_accuracy(
    states: pd.DataFrame, predicted: str = "pred_g_eV_per_atom", margin_meV: float = 1.0
) -> dict[str, float]:
    """How often the polymorph with the lowest predicted G at an MD state is the one of lowest MD energy, over states
    whose two lowest MD energies differ by at least ``margin_meV``."""

    state = ["formula_key", "t_mK", "p_mGPa"]
    sizes = states.groupby(state, sort=False).material_id.transform("size")
    data = states[sizes >= 2]
    if not len(data):
        return {"states": 0}
    ordered = data.sort_values("g_eV_per_atom")
    grouped = ordered.groupby(state, sort=False)
    best = grouped.head(1).set_index(state)
    second = grouped.nth(1).set_index(state)
    margin = 1e3 * (second.g_eV_per_atom - best.g_eV_per_atom.loc[second.index])
    predicted_best = data.loc[data.groupby(state, sort=False)[predicted].idxmin()].set_index(state).material_id
    clear = margin.index[margin >= margin_meV]
    right = predicted_best.loc[clear] == best.material_id.loc[clear]
    return {"states": len(clear), "accuracy": float(right.mean()) if len(clear) else math.nan}


def md_crossing_pairs(
    pairs: pd.DataFrame, min_end_meV: float = MIN_REFERENCE_DG_MEV
) -> pd.DataFrame:
    """Zero-pressure pairs with at least two shared temperatures and their MD crossing.

    A pair crosses (``md_crosses``) when dG at its lowest and highest shared temperatures has opposite signs with both
    |dG| > ``min_end_meV``.  ``T_md`` interpolates the first sign change in that direction.  ``clear_order`` marks pairs
    with the same sign and |dG| > ``min_end_meV`` at both ends.  With a column ``dg_pred_meV``, ``model_crosses`` gives
    the model's signs at both ends."""

    zero = pairs[pairs.p_mGPa == 0].sort_values(["a", "b", "t_mK"])
    has_pred = "dg_pred_meV" in zero
    groups = zero.groupby(["a", "b"], sort=False)
    spec = {
        "formula_key": ("formula_key", "first"),
        "category": ("category", "first"),
        "multi": ("multi", "any"),
        "n_T": ("t_mK", "size"),
        "T_first": ("temperature_K", "first"),
        "T_last": ("temperature_K", "last"),
        "dg_first_meV": ("dg_md_meV", "first"),
        "dg_last_meV": ("dg_md_meV", "last"),
    }
    if has_pred:
        spec.update({"pred_first": ("dg_pred_meV", "first"), "pred_last": ("dg_pred_meV", "last")})
    table = groups.agg(**spec)
    table = table[table.n_T >= 2].reset_index()
    first, last = table.dg_first_meV, table.dg_last_meV
    smaller = np.minimum(first.abs(), last.abs())
    table["md_crosses"] = (first * last < 0) & (smaller > min_end_meV)
    table["clear_order"] = (first * last > 0) & (smaller > min_end_meV)
    table["T_md"] = math.nan
    crossing = table[table.md_crosses].set_index(["a", "b"])
    if len(crossing):
        sub = zero.set_index(["a", "b"]).loc[crossing.index]
        values = []
        for key, group in sub.groupby(level=[0, 1], sort=False):
            zeros, direction = sign_changes(
                group.temperature_K.to_numpy(), group.dg_md_meV.to_numpy()
            )
            wanted = -1.0 if crossing.loc[key, "dg_first_meV"] > 0 else 1.0
            matching = zeros[direction == wanted]
            values.append((key[0], key[1], float(matching[0]) if len(matching) else math.nan))
        t_md = pd.DataFrame(values, columns=["a", "b", "T_md_value"])
        table = table.merge(t_md, on=["a", "b"], how="left")
        table["T_md"] = table.pop("T_md_value")
    if has_pred:
        p0, p1 = table.pop("pred_first"), table.pop("pred_last")
        table["model_crosses"] = p0 * p1 < 0
        table["model_same_direction"] = (np.sign(p0) == np.sign(table.dg_first_meV)) & (
            np.sign(p1) == np.sign(table.dg_last_meV)
        )
    return table


def crossing_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Crossing-temperature errors and crossing confusion counts of the table of :func:`md_crossing_pairs`.

    ``T_model`` is the model crossing nearest ``T_md`` inside the shared window (NaN if none), ``T_bound`` the window
    edge implied by the model's sign without one.  ``*_formula_balanced`` averages per formula first, since a few oxides
    have hundreds of cation orderings."""

    if not len(table):
        return {"pairs": 0}
    cross = table[table.md_crosses]
    clear = table[table.clear_order]
    out: dict[str, float] = {
        "pairs": len(table),
        "md_crossing_pairs": len(cross),
        "md_crossing_formulas": int(cross.formula_key.nunique()),
        "recall": float(cross.model_crosses.mean()) if len(cross) else math.nan,
        "false_crossing_rate": float(clear.model_crosses.mean()) if len(clear) else math.nan,
        "recall_formula_balanced": float(cross.groupby("formula_key").model_crosses.mean().mean())
        if len(cross)
        else math.nan,
    }
    if len(cross) and "T_model" in cross:
        found = cross.T_model.notna()
        error = cross.T_model - cross.T_md
        censored = error.where(found, cross.T_bound - cross.T_md)
        out.update(
            {
                "found_on_grid": float(found.mean()),
                "T_mae_K": float(error[found].abs().mean()) if found.any() else math.nan,
                "T_median_abs_error_K": float(error[found].abs().median())
                if found.any()
                else math.nan,
                "T_median_signed_error_K": float(error[found].median())
                if found.any()
                else math.nan,
                "T_mae_censored_K": float(censored.abs().mean()),
                "T_mae_formula_balanced_K": float(
                    error[found].abs().groupby(cross.formula_key[found]).mean().mean()
                )
                if found.any()
                else math.nan,
            }
        )
        out.update(crossing_accuracy_all(cross))
    return out


def crossing_accuracy_all(
    cross: pd.DataFrame, tolerances: Iterable[float] = CROSSING_TOLERANCES_K
) -> dict[str, float]:
    """Share of all MD-crossing pairs whose model crossing lies within each tolerance of ``T_md``.  A pair without a
    model crossing is a miss."""

    out: dict[str, float] = {}
    if not len(cross):
        return out
    error = (cross.T_model - cross.T_md).abs()
    for tolerance in tolerances:
        hit = (error <= tolerance) & cross.T_model.notna()
        tag = f"within_{tolerance:g}K_all"
        out[tag] = float(hit.mean())
        out[f"{tag}_formula_balanced"] = float(hit.groupby(cross.formula_key).mean().mean())
    return out


# QHA and MD scorecard ------------------------------------------------------------------------------------------------

QHA_FIELDS = (
    "gibbs_residual_eV_per_atom",
    "volume_A3_per_atom",
    "entropy_eV_per_atom_K",
    "heat_capacity_cp_eV_per_atom_K",
    "bulk_modulus_GPa",
    "thermal_expansion_1_per_K",
)
QHA_SHORT = ("G", "V", "S", "Cp", "B", "a")
QHA_SCALE = (1e3, 1.0, EV_TO_J_PER_MOL, EV_TO_J_PER_MOL, 1.0, 1e5)
# tips.thermo clamps dV/dP at -1e-12 A^3/atom/GPa, so a member with dV/dP >= 0 returns B = V / 1e-12.  The mean of up to
# 100 members with one such member stays above 1 % of that value.
COMPLIANCE_CLAMP = 1.0e-12


def compliance_clamped(df: pd.DataFrame) -> pd.Series:
    """States whose predicted B, of a member or a mean, holds the compliance clamp."""

    return df.prediction_bulk_modulus_GPa * COMPLIANCE_CLAMP >= 0.01 * df.prediction_volume_A3_per_atom.abs()


def qha_scorecard(df: pd.DataFrame) -> dict[str, float]:
    """The scorecard's QHA rows from test predictions with the volume range ``vmin``/``vmax`` of each material.

    ``interp`` keeps states inside the volume range and ``<Tm`` those below melting.  The B rows leave out the clamped
    states, which ``B clamped *`` counts."""

    v = df.target_volume_A3_per_atom
    inside = (v >= df.vmin) & (v <= df.vmax)
    below = df.temperature_K < df.melting_point_K
    clamped = compliance_clamped(df)
    out: dict[str, float] = {}
    for field, short, scale in zip(QHA_FIELDS, QHA_SHORT, QHA_SCALE, strict=True):
        ok = df[f"target_valid_{field}"]
        if short == "B":
            ok = ok & ~clamped
        err = (df[f"prediction_{field}"] - df[f"target_{field}"]).abs() * scale
        out[f"{short} all"] = float(err[ok].mean())
        out[f"{short} interp"] = float(err[ok & inside].mean())
        out[f"{short} interp<Tm"] = float(err[ok & inside & below].mean())
    valid_b = df["target_valid_bulk_modulus_GPa"]
    out["B clamped states"] = int((valid_b & clamped).sum())
    out["B clamped states interp<Tm"] = int((valid_b & clamped & inside & below).sum())
    out["B clamped materials interp<Tm"] = int(df.loc[valid_b & clamped & inside & below, "material_id"].nunique())
    g = "gibbs_residual_eV_per_atom"
    gerr = (df[f"prediction_{g}"] - df[f"target_{g}"]).abs() * 1e3
    for p in (0, 20, 40):
        window = df[f"target_valid_{g}"] & inside & (df.pressure_GPa == p)
        out[f"G interp@{p}GPa"] = float(gerr[window].mean())
        out[f"G interp<Tm@{p}GPa"] = float(gerr[window & below].mean())
    cp_t = df.target_heat_capacity_cp_eV_per_atom_K
    cp_p = df.prediction_heat_capacity_cp_eV_per_atom_K
    zero = (df.pressure_GPa == 0) & inside & df.target_valid_heat_capacity_cp_eV_per_atom_K
    for temp in (10, 20, 30):
        sel = zero & (df.temperature_K == temp)
        out[f"Cp ratio {temp}K"] = (
            float(np.median(cp_p[sel] / cp_t[sel].clip(lower=1e-12))) if sel.any() else math.nan
        )
    n_mat = df.material_id.nunique()
    out["% mat Cp<0"] = 100 * df.loc[cp_p < -1e-9, "material_id"].nunique() / n_mat
    out["% mat S<0"] = (
        100 * df.loc[df.prediction_entropy_eV_per_atom_K < -1e-9, "material_id"].nunique() / n_mat
    )
    hot = (df.pressure_GPa == 0) & (df.temperature_K > 2000)
    out["% Cp>3.5k hot"] = 100 * float((cp_p[hot] > 3.5 * KB_EV).mean())
    out["% Cp>3.5k hot target"] = 100 * float(
        (cp_t[hot & df.target_valid_heat_capacity_cp_eV_per_atom_K] > 3.5 * KB_EV).mean()
    )
    vol_ok = (df.pressure_GPa == 0) & inside & df.target_valid_volume_A3_per_atom
    for temp in (1000, 2000):
        sel = vol_ok & (df.temperature_K == temp)
        out[f"V bias {temp}K %"] = (
            100
            * float(
                np.median(
                    df.prediction_volume_A3_per_atom[sel] / df.target_volume_A3_per_atom[sel] - 1
                )
            )
            if sel.any()
            else math.nan
        )
    out["interp state share"] = float(inside[df[f"target_valid_{g}"]].mean())
    out["materials"] = int(n_mat)
    out["window coverage"] = float(df.drop_duplicates("material_id").vmin.notna().mean())
    out.update(qha_near_grid(df))
    return out


def qha_near_grid(
    df: pd.DataFrame,
    widths: float = NEAR_GRID_COMPRESSED_WIDTHS,
    fields: Sequence[str] = ("G", "V", "B"),
) -> dict[str, float]:
    """Errors of G, V and B near the QHA volume grid, where the labels follow UMA's own energy curve.

    With ``u = (V_target - vmin) / (vmax - vmin)``, ``compressed-edge`` is ``-widths <= u < 0`` and ``near-grid``
    ``-widths <= u <= 1``.  Far outside the grid the labels extrapolate the fitted curve and are tens of meV off UMA."""

    v = df.target_volume_A3_per_atom
    width = df.vmax - df.vmin
    inside = (v >= df.vmin) & (v <= df.vmax)
    edge = (v < df.vmin) & (v >= df.vmin - widths * width)
    near = inside | edge
    below = df.temperature_K < df.melting_point_K
    out: dict[str, float] = {}
    for field, short, scale in zip(QHA_FIELDS, QHA_SHORT, QHA_SCALE, strict=True):
        if short not in fields:
            continue
        ok = df[f"target_valid_{field}"]
        if short == "B":
            ok = ok & ~compliance_clamped(df)
        err = (df[f"prediction_{field}"] - df[f"target_{field}"]).abs() * scale
        out[f"{short} near-grid"] = float(err[ok & near].mean())
        out[f"{short} near-grid<Tm"] = float(err[ok & near & below].mean())
        out[f"{short} compressed-edge"] = float(err[ok & edge].mean())
        out[f"{short} compressed-edge<Tm"] = float(err[ok & edge & below].mean())
    valid = df["target_valid_gibbs_residual_eV_per_atom"]
    out["near-grid state share"] = float(near[valid].mean())
    out["compressed-edge state share"] = float(edge[valid].mean())
    return out


def md_scorecard(
    pairs: pd.DataFrame | None, states: pd.DataFrame | None, p_term: pd.Series
) -> dict[str, float]:
    """The scorecard's MD rows without multi-state rows.  'clean' also leaves out pressures above the compression-branch
    termination pressure ``p_term``."""

    out: dict[str, float] = {}
    if pairs is not None and len(pairs):
        pr = pairs[~pairs.multi_state]
        err = (pr.dg_pred - pr.dg_eV_per_atom) * 1e3
        out["MD dG MAE"] = float(err.abs().mean())
        out["MD dG median"] = float(err.median())
        out["MD dG MAE >20GPa"] = float(err[pr.pressure_GPa > 20].abs().mean())
        out["MD V MAE %"] = float((100 * (pr.v_pred / pr.v_A3_per_atom - 1)).abs().mean())
        valid = pr.pressure_GPa <= pr.material_id.map(p_term).fillna(np.inf)
        out["MD dG MAE clean"] = float(err[valid].abs().mean())
    if states is not None and len(states):
        st = states[~states.multi_state]
        err = (st.g_residual_pred - st.g_residual) * 1e3
        zero = st.pressure_GPa == 0
        out["MD G MAE P=0"] = float(err[zero].abs().mean())
        out["MD G median P=0"] = float(err[zero].median())
        out["MD G MAE P>0"] = float(err[~zero].abs().mean())
        out["MD G median P>0"] = float(err[~zero].median())
        valid = st.pressure_GPa <= st.material_id.map(p_term).fillna(np.inf)
        out["MD G MAE P>0 clean"] = float(err[~zero & valid].abs().mean())
    return out


# Pressure bands of the static isotherm in GPa, without the center node at P ~ 0, whose H is 0 by construction.
STATIC_BANDS = ((0.5, 20.0), (20.0, 40.0))


def static_node_metrics(nodes: pd.DataFrame) -> dict[str, float]:
    """Errors of the model's static isotherm against UMA's relaxed compression-branch nodes.

    ``nodes`` holds per node the label and predicted static enthalpy ``H = E + P V - E_center`` (eV/atom) and volume.
    MAE and mean signed error of H (meV/atom) and V (percent) are given for materials with QHA labels (``QHA``), without
    (``MD-only``) and for all, over all nodes and per pressure band."""

    out: dict[str, float] = {}
    if not len(nodes):
        return out
    d_h = 1e3 * (nodes.pred_enthalpy_eV_per_atom - nodes.enthalpy_eV_per_atom)
    d_v = 100.0 * (nodes.pred_volume_A3_per_atom / nodes.volume_A3_per_atom - 1.0)
    has_qha = nodes.has_qha.fillna(False).astype(bool)
    populations = {"QHA": has_qha, "MD-only": ~has_qha, "all": pd.Series(True, index=nodes.index)}
    for name, population in populations.items():
        out[f"{name} materials"] = int(nodes.material_id[population].nunique())
        out[f"{name} nodes"] = int(population.sum())
        bands = {"": population}
        for low, high in STATIC_BANDS:
            band = (nodes.pressure_GPa > low) & (nodes.pressure_GPa <= high)
            bands[f" {low:g}-{high:g}GPa"] = population & band
        for tag, sel in bands.items():
            empty = not sel.any()
            out[f"{name} H MAE meV{tag}"] = math.nan if empty else float(d_h[sel].abs().mean())
            out[f"{name} H bias meV{tag}"] = math.nan if empty else float(d_h[sel].mean())
            out[f"{name} V MAE %{tag}"] = math.nan if empty else float(d_v[sel].abs().mean())
            out[f"{name} V bias %{tag}"] = math.nan if empty else float(d_v[sel].mean())
    return out


def qha_polymorph_pairs(
    df: pd.DataFrame, temperatures: Sequence[float] = (300.0, 1000.0)
) -> pd.DataFrame:
    """Pairs of test materials with the same formula at P = 0, one row per pair and temperature with the target and
    predicted differences ``dt`` and ``dp`` (meV/atom).  ``df`` has one row per material and temperature, restricted to
    valid states inside the volume range and below melting."""

    rows = []
    for (formula, temp), group in df[df.temperature_K.isin(temperatures)].groupby(
        ["formula_key", "temperature_K"]
    ):
        if len(group) < 2:
            continue
        ids, gt, gp = group.material_id.to_numpy(), group.g_t.to_numpy(), group.g_p.to_numpy()
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                rows.append(
                    {
                        "formula_key": formula,
                        "temperature_K": temp,
                        "a": ids[i],
                        "b": ids[j],
                        "dt": gt[j] - gt[i],
                        "dp": gp[j] - gp[i],
                        "err_a": gp[i] - gt[i],
                        "err_b": gp[j] - gt[j],
                    }
                )
    return pd.DataFrame(
        rows, columns=["formula_key", "temperature_K", "a", "b", "dt", "dp", "err_a", "err_b"]
    )


def qha_polymorph_metrics(pairs: pd.DataFrame) -> dict[str, float]:
    """Errors and ordering accuracy of the pairs of :func:`qha_polymorph_pairs` per temperature."""

    out: dict[str, float] = {}
    for temp, group in pairs.groupby("temperature_K"):
        tag = f"{temp:.0f}K"
        err = group.dp - group.dt
        single = pd.concat([group.err_a, group.err_b]).abs()
        out[f"pairs {tag}"] = len(group)
        out[f"dG MAE {tag}"] = float(err.abs().mean())
        out[f"single G MAE {tag}"] = float(single.mean())
        out[f"error corr {tag}"] = (
            float(np.corrcoef(group.err_a, group.err_b)[0, 1]) if len(group) > 2 else math.nan
        )
        for cut in (0.0, 5.0, 20.0):
            sel = group.dt.abs() > cut
            out[f"ordering |dG|>{cut:g} {tag}"] = (
                float((np.sign(group.dp[sel]) == np.sign(group.dt[sel])).mean())
                if sel.any()
                else math.nan
            )
    return out


__all__ = [
    "CROSSING_TOLERANCES_K",
    "DG_BINS",
    "MIN_REFERENCE_DG_MEV",
    "NEAR_GRID_COMPRESSED_WIDTHS",
    "ONSET_DG_MEV",
    "STATIC_BANDS",
    "crossing_accuracy_all",
    "crossing_metrics",
    "crossings",
    "directed_transition",
    "ground_state_accuracy",
    "interpolate",
    "md_crossing_pairs",
    "md_merging",
    "md_scorecard",
    "onset_rule_summary",
    "onset_transition",
    "pair_state_metrics",
    "polymorph_pair_states",
    "predicted_merging",
    "qha_near_grid",
    "qha_polymorph_metrics",
    "qha_polymorph_pairs",
    "qha_scorecard",
    "sign_accuracy_table",
    "sign_changes",
    "split_category",
    "static_node_metrics",
    "transition_summary",
]
