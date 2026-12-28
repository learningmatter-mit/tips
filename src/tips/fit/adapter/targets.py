"""The target tables of the experimental adapter fit: loading, state queries, fold plans and training chunks.

Units are per atom: Cp and S in J/(K mol-atom), energies in the tables in kJ/mol-atom and in the fit in meV/atom,
volumes in A^3/atom.  SER is the standard element reference.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

J_PER_EV = 96_485.332_123_310_02  # J/mol per eV/particle
MEV_PER_KJ = 1.0e6 / J_PER_EV  # meV/atom per kJ/mol-atom
TERMS_ALL = ("cp", "s", "h", "v", "vcell", "pair", "form", "s298")
CV_FOLDS = (1, 2, 3, 4)
TEST_FOLD = 0
DENSE_T = np.arange(1.0, 4001.0, 1.0)  # transition search grid (K)
# A structure whose UMA static energy (eV/atom) is above this is a broken relaxation.
STATIC_ENERGY_CEILING_EV = 0.0


def drop_energy_artifacts(t: dict, static: dict) -> set:
    """Remove the absolute-energy rows of structures above STATIC_ENERGY_CEILING_EV; returns those structures."""

    broken = {pid for pid, value in static.items() if value > STATIC_ENERGY_CEILING_EV}
    t["form"] = t["form"][~t["form"].polymorph_id.isin(broken)].reset_index(drop=True)
    for key in ("pairs", "transitions"):
        frame = t[key]
        t[key] = frame[~(frame.polymorph_a.isin(broken) | frame.polymorph_b.isin(broken))].reset_index(drop=True)
    t["cal"].loc[t["cal"].polymorph_id.isin(broken), "G_SER_meV"] = np.nan
    return broken


def composition_table(features: dict) -> pd.DataFrame:
    """Atom fractions per polymorph (columns: atomic numbers)."""

    numbers = features["atomic_numbers"].numpy()
    ptr = features["node_ptr"].numpy()
    rows = {}
    for k, pid in enumerate(features["polymorph_id"]):
        c = Counter(numbers[ptr[k]:ptr[k + 1]].tolist())
        total = sum(c.values())
        rows[pid] = {z: n / total for z, n in c.items()}
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0).sort_index(axis=1)


# ----------------------------------------------------------------------------------- loading
def _known(path: str | Path, have: set) -> pd.DataFrame:
    """The rows of a table whose polymorph is in ``have``."""

    frame = pd.read_parquet(path)
    return frame[frame.polymorph_id.isin(have)].reset_index(drop=True)


def _weight_column(frame: pd.DataFrame, column: str, option: str, path: Path) -> pd.Series:
    if column not in frame:
        raise ValueError(f"{option} {column!r} is not a column of {path}")
    return frame[column]


def _polymorph_weights(cal: pd.DataFrame, column: str, option: str, path: Path) -> pd.Series:
    """Each polymorph's first value of a weight column, on every row of the polymorph."""

    _weight_column(cal, column, option, path)
    return cal.polymorph_id.map(cal.groupby("polymorph_id")[column].first()).astype(float)


def _transition_entropies(transitions: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """S_b - S_a at T_tr for the transitions whose source tabulates both phases there."""

    rows = []
    for row in transitions.itertuples():
        at = cal[(cal.source == row.source) & np.isclose(cal["T"], row.T_transition, atol=0.6)]
        sa = at[at.polymorph_id == row.polymorph_a].S_atom
        sb = at[at.polymorph_id == row.polymorph_b].S_atom
        if len(sa) and len(sb):
            rows.append({"source": row.source, "polymorph_a": row.polymorph_a, "polymorph_b": row.polymorph_b,
                         "T": float(row.T_transition), "dS_atom": float(sb.mean() - sa.mean())})
    return pd.DataFrame(rows, columns=["source", "polymorph_a", "polymorph_b", "T", "dS_atom"])


def _formation_rows(cal: pd.DataFrame, formation: str | None, form_weights: str | None, have: set) -> pd.DataFrame:
    """The SER-referenced enthalpies: H at each table's reference temperature (one row per dataset) and the rows of
    ``formation``.  Weights sum to 1 per polymorph; the factors of ``form_weights`` apply after that, so they also
    weight polymorphs against each other, and 0 drops a row."""

    ref = cal[np.isclose(cal["T"], cal.H_ref_T)].copy()
    if "formation_row" in ref:  # False: the formation enthalpy comes from the formation table
        ref = ref[ref.formation_row.fillna(True).astype(bool)]
    ref = ref.drop_duplicates(["polymorph_id", "dataset_id", "T"])
    form = pd.DataFrame({"polymorph_id": ref.polymorph_id, "T": ref["T"], "H_meV": ref.H_atom * MEV_PER_KJ,
                         "weight": 1.0, "dataset": ref.dataset_id, "source": "tables", "magnetic": False})
    if formation:
        extra = pd.read_parquet(formation)
        extra = extra[extra.polymorph_id.isin(have)]
        form = pd.concat([form, pd.DataFrame({
            "polymorph_id": extra.polymorph_id, "T": extra["T"], "H_meV": extra.H_atom * MEV_PER_KJ,
            "weight": extra.get("weight", 1.0), "dataset": "formation",
            "source": "formation",
            "magnetic": extra["magnetic"].astype(bool) if "magnetic" in extra else False})], ignore_index=True)
    form["weight"] = form.weight / form.groupby("polymorph_id").weight.transform("sum")
    if form_weights:
        factors = pd.read_parquet(form_weights)
        if "source" in factors:  # a factor of the rows of one origin ("tables" or "formation")
            keyed = factors.set_index(["polymorph_id", "source"]).factor
            factor = pd.Series([keyed.get((p, s), np.nan) for p, s in zip(form.polymorph_id, form.source)],
                               index=form.index)
        else:
            factor = form.polymorph_id.map(factors.groupby("polymorph_id").factor.first())
        form["factor"] = factor.fillna(1.0).clip(lower=0.0)
        form = form[form.factor > 0].reset_index(drop=True)
    return form


def _metric_groups(pol: pd.DataFrame, relax_flags: str | None) -> None:
    """Add the metric groups relax_group, relax_ok (converged, volume within 15% of the input cell) and n_el."""

    groups, ok = {}, {}
    if relax_flags and Path(relax_flags).is_file():
        sym = pd.read_csv(relax_flags)
        groups = dict(zip(sym.polymorph_id, sym.relax_group))
        if {"converged", "volume_ratio"} <= set(sym.columns):
            passed = sym.converged.astype(str).isin(["True", "true", "1"]) & (sym.volume_ratio - 1.0).abs().le(0.15)
            ok = dict(zip(sym.polymorph_id, passed))
    pol["relax_group"] = pol.polymorph_id.map(groups).astype("string").fillna("unknown")
    pol["relax_ok"] = pol.polymorph_id.map(ok)
    pol["n_el"] = pol.n_elements.clip(upper=4).astype(str).replace({"4": "4+"})


def load_targets(args, have: set) -> dict:
    """The target tables of the structures ``have`` from the paths in ``args`` (the options of the fit or
    heldout.scoring_args; a missing attribute is an option not given).  Keys: pol, cal, vol, pairs, transitions, form,
    cells, entropies, and the evaluation-only f298 and gibbs."""

    option = lambda name: getattr(args, name, None)
    root = Path(args.targets)
    pol = pd.read_parquet(root / "polymorphs.parquet")
    if option("structures"):  # structures without rows in the benchmark tables
        extra = pd.read_parquet(args.structures)
        pol = pd.concat([pol, extra[~extra.polymorph_id.isin(pol.polymorph_id)]], ignore_index=True)
    pol = pol[pol.polymorph_id.isin(have)].reset_index(drop=True)
    pol["magnetic"] = pol["magnetic"].fillna(False).astype(bool) if "magnetic" in pol else False

    path = root / "calorimetric.parquet"
    cal = _known(path, have)
    cal["H_inc_meV"] = cal.H_inc_atom * MEV_PER_KJ
    if option("poly_weight_column"):
        cal["poly_weight"] = _polymorph_weights(cal, args.poly_weight_column, "--poly-weight-column", path)
    if option("s_weight_column"):
        cal["s_weight"] = _polymorph_weights(cal, args.s_weight_column, "--s-weight-column", path).clip(lower=0.0)
    vol = _known(root / "volume.parquet", have)

    path = root / "pairs.parquet"
    table = pd.read_parquet(path)
    table = table[table.polymorph_a.isin(have) & table.polymorph_b.isin(have)]
    pairs = table[table.dG_atom.notna()].copy()
    pairs["dG_meV"] = pairs.dG_atom * MEV_PER_KJ
    pairs["pair_id"] = pairs.source + ":" + pairs.polymorph_a + ">" + pairs.polymorph_b
    pairs = pairs.reset_index(drop=True)
    if option("pair_weight_column"):  # 0 drops a row from the loss and keeps its predictions
        column = _weight_column(pairs, args.pair_weight_column, "--pair-weight-column", path)
        pairs["row_weight"] = column.astype(float).clip(lower=0.0)
    transitions = table[table.kind == "stable_path_transition"]
    transitions = transitions.drop_duplicates(["source", "polymorph_a", "polymorph_b"]).reset_index(drop=True)
    entropies = _transition_entropies(transitions, cal)
    if option("eval_transitions"):  # at P = 0, scored apart
        extra = pd.read_parquet(args.eval_transitions)
        extra = extra[extra.polymorph_a.isin(have) & extra.polymorph_b.isin(have)]
        keep = ["source", "polymorph_a", "polymorph_b", "T_transition"]
        transitions = pd.concat([transitions, extra[keep]], ignore_index=True)

    form = _formation_rows(cal, option("formation"), option("form_weights"), have)
    cal["G_SER_meV"] = (cal.H_atom - cal["T"] * cal.S_atom / 1000.0) * MEV_PER_KJ  # metric only
    cells = _known(args.cell_volumes, have) if option("cell_volumes") else None
    _metric_groups(pol, option("relax_flags"))
    f298 = gibbs = None
    if option("eval_formation"):
        f298 = _known(args.eval_formation, have)
        f298["H_meV"] = f298.H_atom * MEV_PER_KJ
    if option("eval_gibbs"):
        gibbs = _known(args.eval_gibbs, have)
        gibbs["G_meV"] = gibbs.G_atom * MEV_PER_KJ
    return {"pol": pol, "cal": cal, "vol": vol, "pairs": pairs, "transitions": transitions, "form": form,
            "cells": cells, "f298": f298, "gibbs": gibbs, "entropies": entropies}


# ----------------------------------------------------------------------------------- queries
def query_table(t: dict, pids: set, dense: bool) -> pd.DataFrame:
    """Unique (polymorph_id, T, P) queries of every target row of ``pids``, numbered in column q.  ``dense`` adds the
    evaluation-only rows and the transition grid DENSE_T."""

    def states(ids, temperature, pressure=0.0) -> pd.DataFrame:
        return pd.DataFrame({"polymorph_id": ids, "T": temperature, "P": pressure})

    def single(key: str) -> pd.DataFrame:
        return t[key][t[key].polymorph_id.isin(pids)]

    cal, vol, form = single("cal"), single("vol"), single("form")
    pairs = t["pairs"][t["pairs"].polymorph_a.isin(pids) & t["pairs"].polymorph_b.isin(pids)]
    parts = [states(cal.polymorph_id, cal["T"]), states(cal.polymorph_id, cal.H_ref_T),
             states(vol.polymorph_id, vol["T"], vol.P_GPa), states(pairs.polymorph_a, pairs["T"], pairs.P_GPa),
             states(pairs.polymorph_b, pairs["T"], pairs.P_GPa), states(form.polymorph_id, form["T"])]
    if t["cells"] is not None:
        cells = single("cells")
        parts.append(states(cells.polymorph_id, cells["T"]))
    if dense:
        entropies = t.get("entropies")
        if entropies is not None and len(entropies):
            e = entropies[entropies.polymorph_a.isin(pids) & entropies.polymorph_b.isin(pids)]
            parts += [states(e[side], e["T"]) for side in ("polymorph_a", "polymorph_b")]
        for key in ("f298", "gibbs"):
            if t.get(key) is not None:
                rows = single(key)
                parts.append(states(rows.polymorph_id, rows["T"]))
        tr = t["transitions"]
        tp = sorted((set(tr.polymorph_a) | set(tr.polymorph_b)) & pids)
        if tp:
            parts.append(states(np.repeat(tp, len(DENSE_T)), np.tile(DENSE_T, len(tp))))
    q = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    q["q"] = np.arange(len(q))
    return q


def attach(rows: pd.DataFrame, q: pd.DataFrame, pid: str, t: str, p, name: str) -> pd.DataFrame:
    """``rows`` with the query number of its states in column ``name`` (``p``: a column or a pressure in GPa)."""

    key = pd.DataFrame({"polymorph_id": rows[pid].to_numpy(), "T": rows[t].to_numpy(),
                        "P": rows[p].to_numpy() if isinstance(p, str) else p})
    merged = key.merge(q, on=["polymorph_id", "T", "P"], how="left", validate="many_to_one")
    assert merged.q.notna().all(), name
    rows = rows.copy()
    rows[name] = merged.q.to_numpy().astype(np.int64)
    return rows


# ----------------------------------------------------------------------------------- folds and chunks
def plan_folds(label: str) -> tuple[set, set]:
    """(training folds, held-out folds) of a fold plan ("final", "cvK", "all")."""

    if label == "final":
        return set(CV_FOLDS), {TEST_FOLD}
    if label.startswith("cv"):
        k = int(label[2:])
        return set(CV_FOLDS) - {k}, {k}
    if label == "all":
        return set(CV_FOLDS) | {TEST_FOLD}, set()
    raise ValueError(f"unknown fold plan {label!r}")


def system_chunks(pids, pol: pd.DataFrame, counts: dict, n_chunks: int) -> list[list[str]]:
    """``pids`` split into ``n_chunks`` parts by chemical system (pairs stay together), balanced by atoms."""

    system = dict(zip(pol.polymorph_id, pol.chemical_system))
    atoms = Counter()
    for pid in pids:
        atoms[system.get(pid, pid)] += counts[pid]
    loads, part = [0] * n_chunks, {}
    for name, n in sorted(atoms.items(), key=lambda item: (-item[1], item[0])):
        k = int(np.argmin(loads))
        loads[k] += n
        part[name] = k
    chunks = [[] for _ in range(n_chunks)]
    for pid in sorted(pids):
        chunks[part[system.get(pid, pid)]].append(pid)
    return [chunk for chunk in chunks if chunk]


