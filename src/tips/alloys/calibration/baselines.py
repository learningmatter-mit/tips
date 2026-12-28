"""Phase diagram of a solid solution from a model's free-energy tables: the cluster expansion, the miscibility gap, the
critical temperature and order-disorder temperatures.

    python -m tips.alloys.calibration.baselines COMMAND --system au-pt --level experimental --model-dir MODEL_DIR ...

``fit`` reads the tables (layout: tables) in MODEL_DIR/tables; the other commands read its expansion.  Every boundary
is that of the ensemble's mean free energy unless ``--member`` names one member.  Outputs: MODEL_DIR/results.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from tips.alloys.expansion import ce
from tips.alloys.montecarlo.lattice import random_cell
from tips.alloys.montecarlo.phases import coexistence
from tips.alloys.montecarlo.tc_pipeline import crossing, max_variance

from .common import LEVELS, load_system, write_json
from .configs import homogeneity, save
from .lattice_mc import canonical_samples, flat_histogram, od_midpoint, order_disorder
from .surrogate import Expansion, fit_expansion, select_features
from .tables import load_tables, table_paths

COVERAGE_SEED, COVERAGE_REPLICAS = 18, 2


def ce_path(args) -> Path:
    return Path(args.model_dir) / "results" / "ce" / f"{args.system.key}_{args.level}.json"


def load_expansion(args, member: int | None = None) -> Expansion:
    e = Expansion.load(ce_path(args))
    if member is not None:
        e.coef = np.asarray(e.members[member])
    return e


def cmd_fit(args) -> None:
    system = args.system
    t = load_tables(table_paths(args.model_dir, system.key, args.level))
    features = system.features
    if args.select:
        selection = select_features(t)
        features = selection["features"]
        print(json.dumps(selection))
    e = fit_expansion(t["occupations"], t["sources"], t["G"], t["temperatures_K"], features, system=system.key,
                      level=args.level, H=t["H"], members_G=t["G_members"])
    path = ce_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(e.to_dict()))
    print(json.dumps({"system": system.key, "level": args.level, "features": features, "configs": e.n_configs,
                      "cv_meV_median": round(float(np.median(e.cv_meV)), 3),
                      "loso_meV_median": round(float(np.nanmedian(e.loso_meV)), 3)}), flush=True)


# ---- phase boundaries


def run_flat(e: Expansion, T: float, repeat: int, args, seed: int):
    """The FlatHistogram of an expansion at T on an L = ``repeat`` lattice."""

    fs = e.feature_set
    return flat_histogram(repeat, T, e.walker_coef(T), triangle=fs.triangle, env_power=fs.environment,
                          steps=args.steps, processes=args.processes, seed=seed)


def mc_path(kind: str, args) -> Path:
    m = "mean" if args.member is None else f"m{args.member}"
    return Path(args.model_dir) / "results" / "mc" / f"{kind}_{args.system.key}_{args.level}_{m}{args.tag}.json"


def _record(args, **values) -> dict:
    return {"system": args.system.key, "level": args.level, "member": args.member, **values}


def _rows(path: Path) -> list[dict]:
    """The rows of an earlier run, which a run at other temperatures adds to."""

    return json.loads(path.read_text())["rows"] if path.is_file() else []


def cmd_binodals(args) -> None:
    e = load_expansion(args, args.member)
    rows = []
    for T in args.temps:
        t0 = time.time()
        c = coexistence(run_flat(e, T, args.repeat, args, args.seed + int(T)).f)
        rows.append({"T_K": T, "x": [float(v) for v in c.x], "status": c.status, "barrier_kT": float(c.barrier_kT),
                     "L": args.repeat, "seconds": round(time.time() - t0)})
        print(json.dumps(rows[-1]), flush=True)
    path = mc_path("binodals", args)
    kept = [r for r in _rows(path) if r["T_K"] not in args.temps]
    write_json(path, _record(args, rows=sorted(kept + rows, key=lambda r: r["T_K"])))


def cmd_tc(args) -> None:
    e = load_expansion(args, args.member)
    rows = []
    for T in args.temps:
        for L in args.repeats:
            mv = max_variance(run_flat(e, T, L, args, args.seed + int(T) + 100 * L).f)
            rows.append({"T_K": T, "L": L, "U": mv["U"], "x_mean": mv["x_mean"]})
            print(json.dumps(rows[-1]), flush=True)
    path = mc_path("tc", args)
    new = {(r["T_K"], r["L"]) for r in rows}
    rows = [r for r in _rows(path) if (r["T_K"], r["L"]) not in new] + rows
    temps = sorted({r["T_K"] for r in rows})
    curves = {L: [next((r["U"] for r in rows if r["T_K"] == T and r["L"] == L), np.nan) for T in temps]
              for L in args.repeats}
    crossings = crossing(temps, curves) if len(temps) > 1 else []
    write_json(path, _record(args, rows=sorted(rows, key=lambda r: (r["T_K"], r["L"])), crossings=crossings))
    print(json.dumps({"crossings": crossings}))


def cmd_order(args) -> None:
    e = load_expansion(args, args.member)
    rows = []
    with mp.get_context("spawn").Pool(args.processes) as pool:
        for x in args.x:
            t0 = time.time()
            r = order_disorder(e, x, args.temps, repeat=args.repeat, pool=pool, seed=args.seed)
            mid = od_midpoint(r)
            row = {"x": x, "T_od_K": mid["T_od"], "heating_K": mid["heating"], "cooling_K": mid["cooling"],
                   "hysteresis_K": mid["hysteresis"], "eta_level": mid["level"],
                   "T_od_TI_K": r.t_od, "kind_TI": r.kind,
                   "eta_ordered": np.round(r.ordered.eta, 3).tolist(),
                   "eta_disordered": np.round(r.disordered.eta, 3).tolist(),
                   "temperatures_K": np.asarray(r.disordered.temperatures_K).tolist(),
                   "seconds": round(time.time() - t0)}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if not k.startswith("eta")}), flush=True)
    write_json(mc_path("order", args), _record(args, rows=rows))


# ---- the r2 cells


def equilibrated_cell(e: Expansion, n_b: int, T: float, rng) -> np.ndarray:
    """A 108-site cell after 2000 sweeps of canonical Monte Carlo at T from a random start."""

    occ = random_cell(108, n_b, rng)
    canonical_samples(occ, ce.walk_tables(3, e.feature_set), e.walker_coef(T), T, equilibrate=2000, n_samples=1,
                      stride=1, seed=int(rng.integers(2**31)))
    return occ


def cmd_coverage(args) -> None:
    states = args.system.coverage
    if not states:
        raise SystemExit("coverage: the config has no system.coverage (T_K and n)")
    e = load_expansion(args)
    rng = np.random.default_rng(COVERAGE_SEED)
    cells = [(T, n_b, rep) for T in states["T_K"] for n_b in states["n"] for rep in range(COVERAGE_REPLICAS)]
    occ = np.stack([equilibrated_cell(e, n_b, T, rng) for T, n_b, _ in cells])
    sources = [f"coverage:{args.level}:n{n_b}:T{T:.0f}:r{rep}" for T, n_b, rep in cells]
    keep = homogeneity(occ) < 2.5  # random-cell variances of the local composition; above: phase-separating
    save(Path(args.out), occ[keep], [s for s, k in zip(sources, keep) if k], (3, 3, 3))
    print(json.dumps({"out": args.out, "cells": int(keep.sum()), "dropped": int((~keep).sum())}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, about in (("fit", "the cluster expansion"),
                        ("binodals", "the miscibility gap at each temperature"),
                        ("tc", "the critical temperature: the crossing of the composition cumulants of two sizes"),
                        ("order", "order-disorder temperatures at each composition"),
                        ("coverage", "more homogeneous cells, at the states system.coverage of the config")):
        p = sub.add_parser(name, help=about)
        p.add_argument("--system", required=True, type=load_system,
                       help="a config of configs/alloys (au-pt) or a config file")
        p.add_argument("--level", required=True, choices=LEVELS)
        p.add_argument("--model-dir", required=True, help="directory with the model's tables/ and results/")
        if name == "fit":
            p.add_argument("--select", action="store_true", help="choose the triangle and environment terms by "
                           "leave-source-out rms instead of system.features")
        if name == "coverage":
            p.add_argument("--out", required=True)
        if name not in ("binodals", "tc", "order"):
            continue
        p.add_argument("--temps", type=float, nargs="+", required=True)
        p.add_argument("--member", type=int, default=None, help="one member's expansion (default: the ensemble mean's)")
        p.add_argument("--processes", type=int, default=24)
        p.add_argument("--seed", type=int, default=11)
        p.add_argument("--tag", default="", help="suffix of the output file (e.g. the seed of a repeat)")
        if name == "tc":
            p.add_argument("--repeats", type=int, nargs="+", default=[5, 6], help="the lattice sizes whose U(T) cross")
        else:
            p.add_argument("--repeat", type=int, default=6, help="lattice size L (L x L x L conventional cells)")
        if name == "order":
            p.add_argument("--x", type=float, nargs="+", default=[0.25, 0.5, 0.75])
        else:
            p.add_argument("--steps", type=int, default=1_000_000)
    args = parser.parse_args()
    {"fit": cmd_fit, "binodals": cmd_binodals, "tc": cmd_tc, "order": cmd_order,
     "coverage": cmd_coverage}[args.command](args)


if __name__ == "__main__":
    main()
