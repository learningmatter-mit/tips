"""Interval calibrators of the experimental level, fitted on held-out errors of cross-validation adapters.

    python -m tips.fit.adapter.calibrate --runs RUN [RUN ...] --tables TABLES.json --members OUT_DIR
        --out calibrators.json [--view clean --exclusions RULES_DIR] [--step 1000]

An interval is the ensemble mean +- a half-width from the member standard deviation sigma.  The factors k_p are the
p-quantiles (p = 0.68, 0.90, 0.95) of the scaled errors on folds 1-4, where every polymorph has weight 1:
  exp_<quantity>_scale  k_p sigma
  exp_<quantity>        k_p sqrt(sigma^2 + s0^2), with the floor s0 that gives the narrowest 95 % intervals
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tips.fit import catalog

from .heldout import (
    LEVELS,
    UNITS,
    VIEWS,
    Views,
    member_tables,
    quantity_rows,
    spread,
    weighted_quantile,
    write_json,
)

CALIBRATED = ("S298", "Cp", "Gd600", "Gd1000", "Gd1500", "form")
FLOOR_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0)  # s0 / median CV |error|


def prepared(frame: pd.DataFrame) -> pd.DataFrame | None:
    """The finite rows of a quantity table as pid, y, mu, sigma, ae = |y - mu| and w (sum 1 per polymorph)."""

    if frame is None or not len(frame):
        return None
    by_row = "w" in frame
    d = pd.DataFrame({"pid": (frame.polymorph_id if by_row else frame.index).to_numpy(), "y": frame.y.to_numpy(),
                      "mu": frame.mu.to_numpy(), "sigma": spread(frame), "w": frame.w.to_numpy() if by_row else 1.0})
    d = d[np.isfinite(d.y) & np.isfinite(d.mu) & np.isfinite(d.sigma)]
    if not len(d):
        return None
    d["w"] = d.w / d.groupby("pid").w.transform("sum")
    d["ae"] = np.abs(d.y - d.mu)
    return d.reset_index(drop=True)


def fit_scale(d: pd.DataFrame, level: float, floor: float = 0.0) -> float:
    """k_p of the half-width k_p sqrt(sigma^2 + floor^2)."""

    eff = np.sqrt(d.sigma.to_numpy() ** 2 + floor ** 2)
    r = d.ae.to_numpy() / np.maximum(eff, 1e-12)
    return weighted_quantile(r, d.w.to_numpy(), level)


def factors(cv: pd.DataFrame) -> dict:
    """The factors k_p of both forms and the floor s0, from the rows of folds 1-4 (prepared)."""

    med = float(np.median(cv.ae))
    w, sigma = cv.w.to_numpy(), cv.sigma.to_numpy()
    s0, narrowest = 0.0, np.inf
    for floor in (g * med for g in FLOOR_GRID):
        half = fit_scale(cv, 0.95, floor) * np.sqrt(sigma ** 2 + floor ** 2)
        width = float(np.sum(w * half) / np.sum(w))
        if width < narrowest - 1e-12:
            s0, narrowest = floor, width
    return {"scale_factors": {f"{lv:g}": fit_scale(cv, lv) for lv in LEVELS}, "floor_s0": s0,
            "floor_factors": {f"{lv:g}": fit_scale(cv, lv, s0) for lv in LEVELS}}


def calibrator_json(results: dict) -> dict:
    """The tips.uncertainty IntervalCalibrator JSON of ``results`` (quantity -> factors).  The floor form is given as
    "isotonic" knots in log spread, constant below the first knot and proportional above the last."""

    out = {}
    for q, r in results.items():
        levels = [float(k) for k in r["scale_factors"]]
        s0 = r["floor_s0"]
        if s0 > 0:
            knots = np.geomspace(s0 / 30.0, s0 * 30.0, 41)
            out[f"exp_{q}"] = {
                "method": "isotonic", "levels": levels,
                "knots_spread": {f"{lv}": knots.tolist() for lv in levels},
                "knots_width": {f"{lv}": (r["floor_factors"][f"{lv:g}"] * np.sqrt(knots ** 2 + s0 ** 2)).tolist()
                                for lv in levels},
                "factor": {f"{lv}": 1.0 for lv in levels}, "unit": UNITS[q], "form": f"k sqrt(sigma^2 + {s0:.4g}^2)"}
        out[f"exp_{q}_scale"] = {"method": "scale", "levels": levels,
                                 "knots_spread": {f"{lv}": [1.0] for lv in levels},
                                 "knots_width": {f"{lv}": [r["scale_factors"][f"{lv:g}"]] for lv in levels},
                                 "factor": {f"{lv}": 1.0 for lv in levels}, "unit": UNITS[q]}
    return out


def calibrators(members: str | Path, view: Views | None = None) -> dict:
    """The calibrators JSON of a members folder, from its folds 1-4 rows in the label view."""

    rows = quantity_rows(members, "cv", view)
    data = {q: prepared(rows.get(q)) for q in CALIBRATED}
    return calibrator_json({q: factors(cv) for q, cv in data.items() if cv is not None})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tips.fit.adapter.calibrate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="one train run per member, with --folds cv,final --save-predictions")
    ap.add_argument("--tables", required=True, help="JSON file of the scoring tables (heldout.TABLE_KEYS -> path)")
    ap.add_argument("--members", required=True, help="output folder of the member tables")
    ap.add_argument("--out", required=True, help="calibrators file (tips.uncertainty.load_calibrators)")
    ap.add_argument("--view", choices=VIEWS, default="clean")
    ap.add_argument("--exclusions", default=None, help="folder of exclusions_eval.parquet, for the clean view")
    ap.add_argument("--step", type=int, default=1000, help="step of the saved predictions")
    args = ap.parse_args(argv)
    member_tables(args.runs, args.members, catalog.recorded(args.tables), args.step)
    out = calibrators(args.members, Views(args.view, root=args.exclusions))
    write_json(Path(args.out), out)
    print(json.dumps({q: {"floor": out.get(f"exp_{q}", {}).get("form"),
                          "k68": out.get(f"exp_{q}_scale", {}).get("knots_width", {}).get("0.68")}
                      for q in CALIBRATED}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
