"""Held-out experimental rows of an adapter ensemble: member tables, per-polymorph quantities and label views.

member_tables scores the saved held-out predictions of cross-validation runs, for each member and the member mean: fold
0 from the final adapters ("final"), folds 1-4 out of fold ("cv").  quantity_rows reduces those tables to the quantities
of the interval calibrators, per atom in meV/atom or J/(K mol-atom):
  S298                    S at 298.15 K
  Cp, H_inc               every calorimetric row, H_inc = H(T) - H(T_ref)
  Gd600, Gd1000, Gd1500   [H(T) - H(298)] - T S(T)
  form                    H298 on SER of the clean compounds"""

from __future__ import annotations

import json
import math
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import scored_rows
from .targets import drop_energy_artifacts, load_targets

KJ_TO_MEV = 1000.0 / 96.485332123310018  # 1 kJ/mol = 10.3643 meV per particle
LEVELS = (0.68, 0.90, 0.95)
GD_TEMPS = (600.0, 1000.0, 1500.0)
UNITS = {"S298": "J/(K mol-atom)", "Cp": "J/(K mol-atom)", "H_inc": "meV/atom", "Gd600": "meV/atom",
         "Gd1000": "meV/atom", "Gd1500": "meV/atom", "form": "meV/atom"}
# The load_targets options of the scoring tables.
TABLE_KEYS = ("targets", "cell_volumes", "formation", "form_weights", "eval_transitions", "relax_flags", "structures",
              "eval_formation", "eval_gibbs")
PRED_COLS = {  # prediction columns of each table
    "cal": ["S_pred", "Cp_pred", "H_inc_pred_meV", "G_SER_pred_meV"],
    "form": ["H_pred_meV"],
    "f298": ["H_pred_meV"],
    "gibbs": ["G_pred_meV"],
    "vol": ["V_pred"],
    "cells": ["V_pred"],
    "pairs": ["dG_pred_meV"],
    "transitions": ["Tstar", "err_T", "dG_Ttr", "lowT_order_ok"],
    "entropies": ["dS_pred"],
}
KEYS = {  # columns that identify a row of each table
    "cal": ["polymorph_id", "dataset_id", "T"],
    "form": ["polymorph_id", "dataset", "T"],
    "f298": ["polymorph_id", "source", "entry", "phase", "T"],
    "gibbs": ["polymorph_id", "source", "entry", "phase", "T"],
    "vol": ["polymorph_id", "source", "entry", "phase", "T", "P_GPa"],
    "cells": ["polymorph_id", "T"],
    "pairs": ["pair_id", "T", "P_GPa"],
    "transitions": ["source", "polymorph_a", "polymorph_b"],
    "entropies": ["source", "polymorph_a", "polymorph_b", "T"],
}


# ----------------------------------------------------------------------------------- files
def jsonable(obj):
    """``obj`` with numpy scalars and paths as JSON types and non-finite numbers as None."""

    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1))
    tmp.replace(path)


def weighted_quantile(values, weights, q: float) -> float:
    """The q-quantile of the midpoint-interpolated weighted CDF, NaN without a valid value."""

    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    keep = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[keep], w[keep]
    if not len(v):
        return math.nan
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return float(np.interp(q, c, v))


# ----------------------------------------------------------------------------------- views
VIEWS = ("raw", "clean")


class Views:
    """A label view: which rows of the exclusion table ``root``/exclusions_eval.parquet are removed.

    "raw" keeps every row and "clean" drops the rows marked for the clean view (drop_in).  Columns: kind, row_key,
    drop_in, action, and for calorimetric rows polymorph_id, dataset_id, source, entry, phase, T_lo, T_hi."""

    def __init__(self, view: str = "raw", root: str | Path | None = None):
        if view not in VIEWS:
            raise ValueError(f"unknown view {view}")
        if view != "raw" and root is None:
            raise ValueError(f"the {view} view needs the folder of exclusions_eval.parquet")
        self.view = view
        self.root = Path(root) if root is not None else None
        self._e = None

    @property
    def raw(self) -> bool:
        return self.view == "raw"

    @property
    def excl(self) -> pd.DataFrame:
        if self._e is None:
            table = pd.read_parquet(self.root / "exclusions_eval.parquet")
            self._e = table[table.drop_in == "clean"]
        return self._e

    def drop(self, kind: str) -> set:
        """row_keys of ``kind`` removed in this view (rows with action score_in_T stay)."""

        if self.raw:
            return set()
        e = self.excl[self.excl.kind == kind]
        return set(e[e.action != "score_in_T"].row_key)

    def cal_keep(self, rows: pd.DataFrame) -> np.ndarray:
        """Which calorimetric rows stay (columns polymorph_id, dataset_id, source, entry, phase, T)."""

        keep = np.ones(len(rows), dtype=bool)
        if self.raw or not len(rows):
            return keep
        e = self.excl[self.excl.kind == "cal"]
        keys = ["polymorph_id", "dataset_id", "source", "entry", "phase"]
        idx = rows.reset_index(drop=True)
        grp = idx.groupby(keys).groups
        T = idx["T"].to_numpy(float)
        for x in e.itertuples():
            ii = grp.get((x.polymorph_id, x.dataset_id, x.source, x.entry, x.phase))
            if ii is None:
                continue
            ii = np.asarray(ii)
            keep[ii[(T[ii] >= x.T_lo - 0.01) & (T[ii] <= x.T_hi + 0.01)]] = False
        return keep


def formation_keys(frame: pd.DataFrame) -> pd.Series:
    """row_key of the exclusion table for formation rows: 'pid|source|entry|T' (T to 2 decimals)."""

    s = lambda c: frame[c].astype(str)
    return s("polymorph_id") + "|" + s("source") + "|" + s("entry") + "|" + frame["T"].round(2).astype(str)


# ----------------------------------------------------------------------------------- member tables
def scoring_args(tables: dict) -> Namespace:
    """The load_targets arguments of the scoring tables (keys TABLE_KEYS, None where missing)."""

    unknown = sorted(set(tables) - set(TABLE_KEYS))
    if unknown:
        raise SystemExit(f"scoring tables: unknown keys {unknown} (known: {list(TABLE_KEYS)})")
    if not tables.get("targets"):
        raise SystemExit("scoring tables: no targets folder")
    return Namespace(**{key: (str(tables[key]) if tables.get(key) else None) for key in TABLE_KEYS})


def load_tables(tables: dict) -> dict:
    """The scoring tables (load_targets) for every polymorph of the targets and structures tables."""

    targs = scoring_args(tables)
    have = set(pd.read_parquet(Path(targs.targets) / "polymorphs.parquet").polymorph_id)
    if targs.structures:
        have |= set(pd.read_parquet(targs.structures).polymorph_id)
    return load_targets(targs, have)


def score(pred: pd.DataFrame, t: dict) -> dict:
    """The rows of the scoring tables ``t`` with the predictions of a saved prediction table."""

    static = dict(zip(pred.polymorph_id, pred.static))
    reference = pred.groupby("polymorph_id").ref.first().to_dict() if "ref" in pred else dict.fromkeys(static, np.nan)
    return scored_rows(pred, t, static, reference)


def combine(mean_rows: dict, member_rows: list[dict]) -> dict:
    """The rows of the member mean with each member's predictions as columns <col>__m<k>.  A member that lacks rows
    (transitions without a full temperature grid) is aligned on KEYS."""

    out = {}
    for table, cols in PRED_COLS.items():
        base = mean_rows.get(table)
        if base is None or not len(base):
            continue
        frame = base.reset_index(drop=True).copy()
        keys = [k for k in KEYS[table] if k in frame]
        for k, rows in enumerate(member_rows):
            m = rows.get(table)
            if m is None:
                continue
            have = [c for c in cols if c in m]
            if len(m) != len(frame) or any((frame[c].astype(str).to_numpy() != m[c].astype(str).to_numpy()).any()
                                           for c in keys):
                m = frame[keys].merge(m[keys + have], on=keys, how="left")
            frame = frame.assign(**{f"{c}__m{k}": m[c].to_numpy() for c in have})
        out[table] = frame
    return out


def mean_prediction(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The member mean of saved prediction tables at each (polymorph, T, P)."""

    key = ["polymorph_id", "T", "P"]
    cols = [c for c in ("G", "S", "Cp", "V", "ref", "static") if c in frames[0]]
    stacked = pd.concat([f[key + cols] for f in frames], ignore_index=True)
    return stacked.groupby(key, as_index=False)[cols].mean()


def prediction_file(run_dir: str | Path, label: str, step: int = 1000) -> Path | None:
    """predictions/<label>_step<step>.parquet of a training run, None when missing."""

    f = Path(run_dir) / "predictions" / f"{label}_step{step:05d}.parquet"
    return f if f.is_file() else None


def member_tables(runs: list[str | Path], out: str | Path, tables: dict, step: int = 1000) -> dict:
    """Write ``<split>_<table>.parquet`` (targets, member-mean prediction <col>, members <col>__m<k>) and meta.json to
    ``out`` from the predictions of ``runs`` (one cv,final run per member) at ``step``; returns the meta.json record."""

    t0 = time.time()
    t = load_tables(tables)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [str(r) for r in runs]
    meta = {"kind": "adapter", "runs": runs, "step": step, "tables": {k: str(v) for k, v in tables.items()}}
    if prediction_file(runs[0], "final", step) is None:
        raise SystemExit(f"no predictions for {runs[0]}")
    splits = {"final": ["final"], "cv": ["cv1", "cv2", "cv3", "cv4"]}
    statics = {}
    for label in (*splits["final"], *splits["cv"]):
        for path in (prediction_file(runs[0], label, 0), prediction_file(runs[0], label, step)):
            if path is not None:
                frame = pd.read_parquet(path, columns=["polymorph_id", "static"])
                statics.update(zip(frame.polymorph_id, frame.static))
    drop_energy_artifacts(t, statics)
    meta["members"] = len(runs)
    for split, labels in splits.items():
        frames = []
        for run in runs:
            files = [prediction_file(run, label, step) for label in labels]
            if None in files:
                print(f"[members] {run}: missing {split} predictions, skipped", flush=True)
                continue
            frames.append(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
        if not frames:
            continue
        combined = combine(score(mean_prediction(frames), t), [score(f, t) for f in frames])
        for table, frame in combined.items():
            frame.to_parquet(out / f"{split}_{table}.parquet", index=False)
        meta[f"{split}_members"] = len(frames)
        print(f"[members] {split}: {len(frames)} members, tables {sorted(combined)} ({time.time() - t0:.0f} s)",
              flush=True)
    write_json(out / "meta.json", meta)
    return meta


# ----------------------------------------------------------------------------------- quantities
def load_table(members: str | Path, split: str, table: str) -> pd.DataFrame | None:
    """``<split>_<table>.parquet`` of a members folder, None when missing."""

    f = Path(members) / f"{split}_{table}.parquet"
    return pd.read_parquet(f) if f.is_file() else None


def member_cols(frame: pd.DataFrame, col: str) -> list[str]:
    """The columns <col>__m<k> in the order of k."""

    cols = [c for c in frame.columns if c.startswith(f"{col}__m")]
    return sorted(cols, key=lambda c: int(c.rsplit("__m", 1)[1]))


def _per_polymorph(frame: pd.DataFrame, target: np.ndarray, mean: np.ndarray, members: np.ndarray,
                   weight: np.ndarray | None = None) -> pd.DataFrame:
    """Weighted means over each polymorph's rows of the target (y), the prediction (mu) and each member (m<k>)."""

    w = np.ones(len(frame)) if weight is None else np.asarray(weight, float)
    values = {"y": target, "mu": mean, **{f"m{k}": members[:, k] for k in range(members.shape[1])}}
    g = pd.DataFrame({"polymorph_id": frame.polymorph_id.to_numpy(), "w": w,
                      **{name: value * w for name, value in values.items()}}).groupby("polymorph_id").sum()
    return pd.DataFrame({name: g[name] / g.w for name in values}, index=g.index)


def quantity_rows(members: str | Path, split: str, view=None) -> dict[str, pd.DataFrame]:
    """The quantities of a members folder as tables with y, mu and m<k>: one row per polymorph, or per calorimetric row
    with its weight w (sum 1 per polymorph) for Cp and H_inc.  ``view`` (Views) selects the rows, None keeps all."""

    out = {}
    filtered = view is not None and not view.raw
    cal = load_table(members, split, "cal")
    if cal is not None and len(cal):
        cal = cal[cal.S_pred.notna()].reset_index(drop=True)
        if filtered and len(cal):
            cal = cal[view.cal_keep(cal)].reset_index(drop=True)
        ms, mc, mh = (member_cols(cal, c) for c in ("S_pred", "Cp_pred", "H_inc_pred_meV"))
        at = cal[np.isclose(cal["T"], 298.15)]
        out["S298"] = _per_polymorph(at, at.S_atom.to_numpy(), at.S_pred.to_numpy(), at[ms].to_numpy())
        w = cal.weight / cal.groupby("polymorph_id").weight.transform("sum")
        for q, ycol, mcol, columns in (("Cp", "Cp_atom", "Cp_pred", mc), ("H_inc", "H_inc_meV", "H_inc_pred_meV", mh)):
            out[q] = pd.DataFrame({"polymorph_id": cal.polymorph_id, "T": cal["T"], "w": w, "y": cal[ycol],
                                   "mu": cal[mcol], **{f"m{k}": cal[c] for k, c in enumerate(columns)}})
        ref = cal[np.isclose(cal.H_ref_T, 298.15)]
        for T in GD_TEMPS:
            r = ref[np.isclose(ref["T"], T)]
            if len(r):
                y, mu, *each = (r[h].to_numpy() - T * r[s].to_numpy() / 1000.0 * KJ_TO_MEV for h, s in
                                (("H_inc_meV", "S_atom"), ("H_inc_pred_meV", "S_pred"), *zip(mh, ms)))
                out[f"Gd{int(T)}"] = _per_polymorph(r, y, mu, np.reshape(each, (-1, len(r))).T)
    f = load_table(members, split, "f298")
    if f is not None and len(f) and f.H_pred_meV.notna().any():
        f = f[f.compound.astype(bool) & f.clean.astype(bool) & f.H_pred_meV.notna()]
        if filtered and len(f):
            f = f[~formation_keys(f).isin(view.drop("formation")).to_numpy()]
        out["form"] = _per_polymorph(f, f.H_meV.to_numpy(), f.H_pred_meV.to_numpy(),
                                     f[member_cols(f, "H_pred_meV")].to_numpy(), weight=f.weight.to_numpy())
    return out


def spread(frame: pd.DataFrame) -> np.ndarray:
    """The standard deviation of the members (ddof 1) per row, NaN with fewer than two."""

    mem = [c for c in frame.columns if c.startswith("m") and c[1:].isdigit()]
    if len(mem) < 2:
        return np.full(len(frame), np.nan)
    return frame[mem].std(axis=1, ddof=1).to_numpy()
