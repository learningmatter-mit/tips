"""Predictions of the experimental mode at the target states and their metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tips.model import QUERY_MODE_EXPERIMENTAL

from .frozen_inputs import FrozenInputs
from .targets import DENSE_T, J_PER_EV

GROUPS = ("metallic", "magnetic", "tips_split", "relax_group", "relax_ok", "n_el")
F298_CLASSES = ("oxide", "halide", "chalcogenide", "pnictide", "intermetallic", "other")


# ----------------------------------------------------------------------------------- predictions
def evaluate_queries(model, inputs: FrozenInputs, q: pd.DataFrame, chunk: int = 48) -> pd.DataFrame:
    """Predictions of the experimental mode at the queries ``q``: G residual (meV/atom), S and Cp (J/(K mol-atom)) and V
    (A^3/atom)."""

    out = {k: np.empty(len(q)) for k in ("G", "S", "Cp", "V")}
    pids = list(dict.fromkeys(q.polymorph_id))
    for start in range(0, len(pids), chunk):
        group = pids[start:start + chunk]
        local = {p: i for i, p in enumerate(group)}
        rows = np.flatnonzero(q.polymorph_id.isin(group).to_numpy())
        sub = q.iloc[rows]
        scalar, coefficients, numbers = inputs.subset(group)
        with torch.no_grad():
            if model.head.experimental.n_outputs:
                coefficients = coefficients._replace(
                    experimental=model.head.experimental_raw(scalar, coefficients, numbers))
            dev = inputs.device
            res = model.head(coefficients, torch.as_tensor(sub["T"].to_numpy(), dtype=torch.float32, device=dev),
                             torch.as_tensor(sub["P"].to_numpy(), dtype=torch.float32, device=dev),
                             torch.as_tensor(sub.polymorph_id.map(local).to_numpy(), dtype=torch.long, device=dev),
                             torch.full((len(sub),), QUERY_MODE_EXPERIMENTAL, dtype=torch.long, device=dev))
        out["G"][rows] = res.gibbs_residual_eV_per_atom.double().cpu().numpy() * 1e3
        out["S"][rows] = res.entropy_eV_per_atom_K.double().cpu().numpy() * J_PER_EV
        out["Cp"][rows] = res.heat_capacity_cp_eV_per_atom_K.double().cpu().numpy() * J_PER_EV
        out["V"][rows] = res.volume_A3_per_atom.double().cpu().numpy()
    return q.assign(**out)


def element_references(model, inputs: FrozenInputs, pids) -> dict:
    """sum_el x_el mu_el (meV/atom) per polymorph, NaN where an element lacks a trained reference."""

    if not model.config.experimental_element_references:
        return {p: np.nan for p in pids}
    _, coefficients, numbers = inputs.subset(list(pids))
    with torch.no_grad():
        values, known = model.element_reference_energy(numbers, coefficients.atom_to_graph)
    values = values.double().cpu().numpy() * 1e3
    return {p: (v if k else np.nan) for p, v, k in zip(pids, values, known.cpu().numpy())}


def first_down_crossing(dg, T):
    """Lowest T where dg goes from + to - (a stable below, b above), linear interpolation; NaN if none."""

    s = np.sign(dg)
    idx = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    if not len(idx):
        return np.nan
    k = idx[0]
    return float(T[k] - dg[k] * (T[k + 1] - T[k]) / (dg[k + 1] - dg[k]))


def _scored_transitions(pred: pd.DataFrame, transitions: pd.DataFrame, have: set) -> pd.DataFrame:
    """Predicted transition temperatures (K) at P = 0 on the grid DENSE_T, with dG at the measured one (meV/atom)."""

    dense = pred[pred.P == 0.0].set_index(["polymorph_id", "T"]).Gabs
    rows = []
    for row in transitions.itertuples():
        if row.polymorph_a not in have or row.polymorph_b not in have:
            continue
        try:
            ga = dense.loc[row.polymorph_a].reindex(DENSE_T).to_numpy()
            gb = dense.loc[row.polymorph_b].reindex(DENSE_T).to_numpy()
        except KeyError:
            continue
        if not (np.isfinite(ga).all() and np.isfinite(gb).all()):
            continue
        dg = gb - ga
        tstar = first_down_crossing(dg, DENSE_T)
        jt = int(np.argmin(np.abs(DENSE_T - row.T_transition)))
        rows.append({"source": row.source, "polymorph_a": row.polymorph_a, "polymorph_b": row.polymorph_b,
                     "T_transition": row.T_transition, "Tstar": tstar, "err_T": tstar - row.T_transition,
                     "dG_Ttr": dg[jt], "lowT_order_ok": bool(dg[0] > 0)})
    return pd.DataFrame(rows)


def scored_rows(pred: pd.DataFrame, t: dict, static: dict, reference: dict) -> dict:
    """Target rows joined to predictions (``pred``: query table with G, S, Cp, V; ``static``: eV/atom and
    ``reference``: composition-weighted element reference in meV/atom, NaN where unknown, per polymorph)."""

    key = ["polymorph_id", "T", "P"]
    pred = pred.assign(H=pred.G + pred["T"] * pred.S / J_PER_EV * 1e3,
                       Gabs=pred.G + pred.polymorph_id.map(static) * 1e3)
    pred["Habs"] = pred.Gabs + pred["T"] * pred.S / J_PER_EV * 1e3
    have = set(pred.polymorph_id)

    def single(name: str) -> pd.DataFrame:
        return t[name][t[name].polymorph_id.isin(have)]

    def both(rows: pd.DataFrame) -> pd.DataFrame:
        return rows[rows.polymorph_a.isin(have) & rows.polymorph_b.isin(have)]

    def join(rows: pd.DataFrame, columns: list[str], **state) -> pd.DataFrame:
        """``rows`` with predicted columns at each row's state (P = 0 unless given)."""

        return rows.assign(**{"P": 0.0, **state}).merge(pred[key + columns], on=key, how="left")

    def difference(rows: pd.DataFrame, column: str, **state) -> np.ndarray:
        """Prediction of polymorph b minus polymorph a."""

        a = join(rows, [column], polymorph_id=rows.polymorph_a, **state)
        b = join(rows, [column], polymorph_id=rows.polymorph_b, **state)
        return b[column].to_numpy() - a[column].to_numpy()

    cal = single("cal")
    c = join(cal, ["S", "Cp", "H", "Gabs"])
    r = join(cal, ["H"], T=cal.H_ref_T)
    c["S_pred"], c["Cp_pred"] = c.S, c.Cp
    c["H_inc_pred_meV"] = c.H.to_numpy() - r.H.to_numpy()
    c["G_SER_pred_meV"] = c.Gabs - c.polymorph_id.map(reference)
    c = c.drop(columns=["S", "Cp", "H", "Gabs", "P"])
    vol = single("vol")
    v = join(vol, ["V"], P=vol.P_GPa).rename(columns={"V": "V_pred"})
    cells = None
    if t["cells"] is not None:
        ce = single("cells")
        if "score" in ce:
            ce = ce[ce.score.astype(bool)]
        cells = join(ce, ["V"]).rename(columns={"V": "V_pred"})
    pairs = both(t["pairs"]).copy()
    pairs["dG_pred_meV"] = difference(pairs, "Gabs", P=pairs.P_GPa)
    f = join(single("form"), ["Habs"])
    f["H_pred_meV"] = f.Habs - f.polymorph_id.map(reference)
    out = {"cal": c, "vol": v, "cells": cells, "pairs": pairs, "form": f,
           "transitions": _scored_transitions(pred, t["transitions"], have)}
    if t.get("entropies") is not None and len(t["entropies"]):
        e = both(t["entropies"])
        out["entropies"] = e.assign(dS_pred=difference(e, "S"))
    if t.get("f298") is not None:
        f2 = join(single("f298"), ["Habs"])
        f2["H_pred_meV"] = f2.Habs - f2.polymorph_id.map(reference)
        out["f298"] = f2.drop(columns=["Habs", "P"])
    if t.get("gibbs") is not None:
        g2 = join(single("gibbs"), ["Gabs"])
        g2["G_pred_meV"] = g2.Gabs - g2.polymorph_id.map(reference)
        out["gibbs"] = g2.drop(columns=["Gabs", "P"])
    return out


# ----------------------------------------------------------------------------------- metrics
def _per_polymorph(pid, err, weight) -> pd.DataFrame:
    """Each polymorph's weighted mean absolute (mae) and signed (mse) error."""

    frame = pd.DataFrame({"pid": np.asarray(pid), "w": np.asarray(weight), "wa": np.asarray(weight * np.abs(err)),
                          "ws": np.asarray(weight * err)})
    g = frame.groupby("pid").sum()
    return pd.DataFrame({"mae": g.wa / g.w, "mse": g.ws / g.w})


def cal_metrics(c: pd.DataFrame) -> dict:
    """Errors of Cp, S, H_inc (every T) and S298, Cp298 averaged over polymorphs, and of G on SER."""

    out = {"polymorphs": int(c.polymorph_id.nunique())}
    if not len(c):
        return out
    for name, obs, pred in (("Cp", "Cp_atom", "Cp_pred"), ("S", "S_atom", "S_pred"),
                            ("H_inc_meV", "H_inc_meV", "H_inc_pred_meV")):
        per = _per_polymorph(c.polymorph_id, c[pred] - c[obs], c.weight)
        out[f"{name}_mae"] = float(per.mae.mean())
        out[f"{name}_bias"] = float(per.mse.mean())
    at = c[np.isclose(c["T"], 298.15)]
    for name, obs, pred in (("S298", "S_atom", "S_pred"), ("Cp298", "Cp_atom", "Cp_pred")):
        if len(at):
            e = (at[pred] - at[obs]).groupby(at.polymorph_id).mean()
            out[f"{name}_mae"] = float(e.abs().mean())
            out[f"{name}_bias"] = float(e.mean())
    g = c[c.G_SER_pred_meV.notna() & c.G_SER_meV.notna()]
    if len(g):
        per = _per_polymorph(g.polymorph_id, g.G_SER_pred_meV - g.G_SER_meV, g.weight)
        out["G_SER_mae_meV"] = float(per.mae.mean())
        out["G_SER_polymorphs"] = len(per)
    return out


def _formation_metrics(ff: pd.DataFrame) -> dict:
    """Formation enthalpy errors: every row, the benchmark tables, and the extended set by magnetism."""

    subsets = {"formation": ff}
    if "source" in ff and (ff.source == "formation").any():
        subsets.update({"formation_benchmark": ff[ff.source == "tables"],
                        "formation_extended": ff[ff.source == "formation"],
                        "formation_extended_nonmagnetic": ff[(ff.source == "formation") & ~ff.magnetic.astype(bool)],
                        "formation_extended_magnetic": ff[(ff.source == "formation") & ff.magnetic.astype(bool)]})
    res = {}
    for name, sub in subsets.items():
        known = sub[sub.H_pred_meV.notna()]
        if not len(sub):
            continue
        res[name] = {"polymorphs": int(sub.polymorph_id.nunique()), "covered": int(known.polymorph_id.nunique())}
        if len(known):
            per = _per_polymorph(known.polymorph_id, known.H_pred_meV - known.H_meV, known.weight)
            res[name].update(H_mae_meV=float(per.mae.mean()), H_median_meV=float(per.mae.median()),
                             H_bias_meV=float(per.mse.mean()))
    return res


def _transition_metrics(tr: pd.DataFrame) -> dict:
    """Transition temperature errors; the evaluation-only transitions (source "repo") apart."""

    res = {}
    repo = tr.source.eq("repo") if "source" in tr else pd.Series(False, index=tr.index)
    for name, sub in (("transitions", tr[~repo]), ("transitions_repo", tr[repo])):
        if not len(sub):
            continue
        e = sub.err_T
        found = e.notna()
        res[name] = {"n": len(sub), "found": int(found.sum()),
                     "recall_100K": float((e.abs() <= 100).mean()),
                     "recall_200K": float((e.abs() <= 200).mean()),
                     "mae_K_found": float(e[found].abs().mean()) if found.any() else None,
                     "lowT_order_ok": float(sub.lowT_order_ok.mean()),
                     "median_abs_dG_Ttr_meV": float(sub.dG_Ttr.abs().median())}
    return res


def all_metrics(rows: dict, pol: pd.DataFrame, pids: set) -> dict:
    """The metrics of scored_rows over the polymorphs ``pids``: calorimetry overall and by group, volumes, pairs,
    formation, single phases and transitions."""

    meta = pol.set_index("polymorph_id")
    c = rows["cal"][rows["cal"].polymorph_id.isin(pids)]
    res = {"all": cal_metrics(c)}
    for group in GROUPS:
        if group not in meta:
            continue
        values = c.polymorph_id.map(meta[group])
        for value in sorted(values.dropna().unique(), key=str):
            res[f"{group}={value}"] = cal_metrics(c[values == value])
    for key, label in (("vol", "volume"), ("cells", "cell_volume")):
        vv = rows.get(key)
        if vv is None:
            continue
        vv = vv[vv.polymorph_id.isin(pids)]
        if len(vv):
            rel = (vv.V_pred / vv.V_A3_atom - 1.0) * 100.0
            per = rel.groupby(vv.polymorph_id)
            res[label] = {"polymorphs": int(vv.polymorph_id.nunique()),
                          "V_mae_pct": float(per.apply(lambda s: s.abs().mean()).mean()),
                          "V_bias_pct": float(per.mean().mean())}
    pp = rows["pairs"][rows["pairs"].polymorph_a.isin(pids)]
    if len(pp):
        e = pp.dG_pred_meV - pp.dG_meV
        group = pp.pair_id + "|" + pp.P_GPa.round(4).astype(str)
        dev = e - e.groupby(group).transform("mean")
        res["pairs"] = {"pairs": int(pp.pair_id.nunique()),
                        "dG_mae_meV": float(e.abs().groupby(pp.pair_id).mean().mean()),
                        "dG_median_meV": float(e.abs().groupby(pp.pair_id).mean().median()),
                        "dG_offsetfree_mae_meV": float(dev.abs().groupby(pp.pair_id).mean().mean())}
    res.update(_formation_metrics(rows["form"][rows["form"].polymorph_id.isin(pids)]))
    res.update(single_phase_metrics(rows, pids))
    tr = rows["transitions"]
    if len(tr):
        tr = tr[tr.polymorph_a.isin(pids)]
    if len(tr):
        res.update(_transition_metrics(tr))
    en = rows.get("entropies")
    if en is not None and len(en):
        en = en[en.polymorph_a.isin(pids) & en.dS_pred.notna()]
        if len(en):
            d = en.dS_pred - en.dS_atom
            ratio = en.dS_pred / en.dS_atom.where(en.dS_atom.abs() > 0.05)
            res["transition_entropy"] = {"n": len(en), "dS_mae": float(d.abs().mean()), "dS_bias": float(d.mean()),
                                         "dS_ratio_median": float(ratio.median())}
    return res


def _weighted(err: pd.Series, weight: pd.Series) -> dict:
    keep = err.notna()
    err, weight = err[keep], weight[keep]
    if not len(err):
        return {"n": 0}
    return {"n": len(err), "mae_meV": float((weight * err.abs()).sum() / weight.sum()),
            "median_meV": float(err.abs().median()), "bias_meV": float((weight * err).sum() / weight.sum())}


def single_phase_metrics(rows: dict, pids: set) -> dict:
    """Errors (meV/atom) of the evaluation-only H(298) rows by compound, clean, magnetic and anion class, and of the
    G(T) rows of clean compounds (row-weighted MAE, and the median over phases of their mean |error|)."""

    res = {}
    f = rows.get("f298")
    if f is not None and len(f):
        f = f[f.polymorph_id.isin(pids)]
        err = f.H_pred_meV - f.H_meV
        base = f.compound.astype(bool) & f.clean.astype(bool)
        subsets = {"f298_compounds_clean": base, "f298_compounds_clean_nonmagnetic": base & ~f.magnetic.astype(bool),
                   "f298_compounds_clean_magnetic": base & f.magnetic.astype(bool),
                   "f298_compounds_all": f.compound.astype(bool), "f298_phases_all": f.compound == f.compound}
        for name in F298_CLASSES:
            subsets[f"f298_compounds_clean_{name}"] = base & (f.anion_class == name)
        for name, mask in subsets.items():
            res[name] = _weighted(err[mask], f.weight[mask])
    g = rows.get("gibbs")
    if g is not None and len(g):
        g = g[g.polymorph_id.isin(pids)]
        if f is not None and len(f):
            clean = set(f.polymorph_id[f.compound.astype(bool) & f.clean.astype(bool)])
            g = g[g.polymorph_id.isin(clean)]
        err = g.G_pred_meV - g.G_meV
        rec = _weighted(err, g.weight)
        phase = (g.assign(e=err.abs()).groupby(["polymorph_id", "source", "entry", "phase"]).e.mean())
        rec["median_phase_meV"] = float(phase.median()) if len(phase) else None
        rec["phases"] = len(phase)
        res["gibbs_compounds_clean"] = rec
    return res


