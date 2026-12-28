"""The solvus of a dilute alloy, solute S in the fcc host H, against a competing phase P = H_a S_b (e.g. Sc in Al
against L1_2 Al3Sc).  The ideal-dilute solubility is

    x / (1 - x) = exp(-dG_sol / kT),
    dG_sol(T) = [G(H_{N-1} S) - (N - 1) G(H_N) / N] - mu_S,   mu_S = [G(P) - a mu_H] / b,   mu_H = G(H_4) / 4,

with G the total Gibbs energies at P = 0 of relaxed cells: the host's cubic cell H_4, its supercell H_N without and
with one solute, and the phase's cell.  dG_sol is a fixed linear combination of the four.  Solute-solute interactions
are left out.

    python -m tips.alloys.calibration.dilute relax --system al-sc --out-dir CELLS/alsc/cells
    python -m tips.alloys.calibration.dilute score --system al-sc --level experimental --model-dir MODEL_DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .common import KB_EV, LEVELS, System, claim, load_system, write_json
from .relax import extract

SIZES = (108, 256, 500)  # atoms of the supercells


def pure_name(system: System, n: int) -> str:
    return f"{system.elements[0]}{n}"


def doped_name(system: System, n: int) -> str:
    return f"{system.elements[0]}{n - 1}{system.elements[1]}"


def supercell(system: System, n: int, a: float):
    """The host's fcc supercell of ``n`` atoms with the lattice parameter ``a``."""

    from ase.build import bulk

    k = round((n / 4) ** (1.0 / 3.0))
    if 4 * k**3 != n:
        raise ValueError(f"{n} is not a cubic fcc supercell")
    return bulk(system.elements[0], "fcc", a=a, cubic=True).repeat(k)


def phase_cell(system: System):
    """The unrelaxed cell of the competing phase."""

    from ase.spacegroup import crystal

    atoms = crystal(**system.phase)
    symbols = set(atoms.get_chemical_symbols())
    if system.elements[1] not in symbols or symbols - set(system.elements):
        raise ValueError(f"system.phase is {atoms.get_chemical_formula()}, not a phase of {system.name}")
    return atoms


def space_group(atoms, symprec: float = 1e-3) -> str:
    import spglib

    return str(spglib.get_spacegroup((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=symprec))


def relax_cells(predictor, named: dict, out: Path, summary: dict, args) -> dict:
    """Relax the cells ``named`` with their space groups fixed; write each to ``out`` and its record to ``summary``."""

    from ase.io import write

    before = {name: space_group(atoms) for name, atoms in named.items()}
    results = predictor.relax(list(named.values()), fmax_eV_per_A=args.fmax, max_steps=args.max_steps)
    relaxed = {}
    for name, r in zip(named, results, strict=True):
        a = relaxed[name] = r.atoms
        summary[name] = {"atoms": len(a), "formula": a.get_chemical_formula(), "converged": bool(r.converged),
                         "steps": int(r.steps), "max_force_eV_per_A": float(r.maximum_force_eV_per_A),
                         "space_group_initial": before[name], "space_group_relaxed": space_group(a),
                         "volume_A3_per_atom": float(a.get_volume() / len(a)),
                         "cell_lengths_A": a.cell.lengths().tolist()}
        write(out / f"{name}.extxyz", a)
        print(json.dumps({name: summary[name]}), flush=True)
    return relaxed


def supercells(system: System, a: float) -> dict:
    """The pure and the doped supercells of every size with the lattice parameter ``a``."""

    out = {}
    for n in SIZES:
        out[pure_name(system, n)] = pure = supercell(system, n, a)
        doped = out[doped_name(system, n)] = pure.copy()
        doped.symbols[0] = system.elements[1]
    return out


def cmd_relax(args) -> None:
    """Relax the small cells, then the supercells at the relaxed host lattice parameter (P = 0, space group fixed),
    and write the cells and the model inputs of every cell (ids "<system>:<name>") to the output directory."""

    import torch

    from tips import api
    from tips.alloys.montecarlo.relaxed import primary_predictor

    system, out = load_system(args.system, dilute=True), Path(args.out_dir)
    if not claim(out):
        print(json.dumps({"out": str(out), "skipped": "finished or claimed by another task"}))
        return
    relaxed_dir = out / "relaxed"
    relaxed_dir.mkdir(exist_ok=True)
    predictor = api.load_pretrained(args.model)
    started = time.time()
    cells: dict[str, dict] = {}
    unit, phase = supercell(system, 4, system.lattice_A[0]), phase_cell(system)
    named = {pure_name(system, 4): unit, phase.get_chemical_formula(): phase}
    relaxed = relax_cells(predictor, named, relaxed_dir, cells, args)
    a = float(np.cbrt(relaxed[pure_name(system, 4)].get_volume()))
    relaxed |= relax_cells(predictor, supercells(system, a), relaxed_dir, cells, args)

    names = sorted(relaxed)
    structures = [relaxed[n] for n in names]
    sources = [str(relaxed_dir / f"{n}.extxyz") for n in names]
    ids = [f"{system.key}:{n}" for n in names]
    info = [{"polymorph_id": i, "source": source, "natoms": len(a)}
            for i, source, a in zip(ids, sources, structures, strict=True)]
    features = extract(primary_predictor(args.model, device="cuda"), structures, ids, info)
    torch.save(features, out / "features.pt")
    np.savez(out / "cells.npz", ids=np.array(ids), sources=np.array(sources),
             volume_A3=np.array([a.get_volume() for a in structures]),
             static_eV_features=features["static_energy_eV"].numpy())
    seconds = round(time.time() - started)
    write_json(out / "summary.json", {"cells": cells, "seconds": seconds})
    (out / "running.lock").rmdir()
    print(json.dumps({"system": system.key, "cells": len(names), "seconds": seconds}))


def combination(system: System, ids, size: int) -> dict[int, float]:
    """{cell index: coefficient} of dG_sol (eV) for the N = ``size`` supercell, ``ids`` the ids of the cells."""

    phase = phase_cell(system)
    host, solute = (phase.get_chemical_symbols().count(element) for element in system.elements)
    want = {doped_name(system, size): 1.0, pure_name(system, size): -(size - 1) / size,
            phase.get_chemical_formula(): -1.0 / solute, pure_name(system, 4): host / (solute * 4)}
    index = {str(i): k for k, i in enumerate(ids)}
    missing = [w for w in want if f"{system.key}:{w}" not in index]
    if missing:
        raise KeyError(f"{system.key} cells missing: {missing}")
    return {index[f"{system.key}:{w}"]: c for w, c in want.items()}


def log10_solubility(dg, temperatures) -> np.ndarray:
    """log10 x of the solute from dG_sol (eV) at each temperature."""

    T = np.asarray(temperatures, dtype=float)
    r = np.exp(-np.asarray(dg) / (KB_EV * T))
    return np.log10(r / (1.0 + r))


def cmd_score(args) -> None:
    """log10 x of each supercell size at the temperatures of the model's table (MODEL_DIR/results/dilute)."""

    system, model_dir = load_system(args.system, dilute=True), Path(args.model_dir)
    t = np.load(model_dir / "tables" / f"{system.key}_{args.level}.npz")
    T = np.asarray(t["temperatures_K"], dtype=float)
    out = {"system": system.key, "level": args.level, "T_K": T.tolist(), "sizes": {}}
    for size in SIZES:
        comb = combination(system, t["ids"], size)
        dg = sum(c * t["G"][k] for k, c in comb.items())
        members = np.stack([log10_solubility(g, T) for g in sum(c * t["G_members"][:, k] for k, c in comb.items())])
        out["sizes"][str(size)] = {
            "dG_sol_meV": np.round(1e3 * dg, 1).tolist(), "log10_x": np.round(log10_solubility(dg, T), 5).tolist(),
            "member_sd_dex": np.round(members.std(axis=0, ddof=1), 3).tolist() if len(members) > 1 else None}
    write_json(model_dir / "results" / "dilute" / f"{system.key}_{args.level}.json", out)
    print(json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("relax", help="build and relax the cells and write their model inputs (GPU)")
    p.add_argument("--system", required=True, help="a config of configs/alloys (al-sc) or a config file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="tip-esen", help="the package model whose foundation relaxes and featurizes")
    p.add_argument("--fmax", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=5000)
    p = sub.add_parser("score", help="the solubility limit from the model's table")
    p.add_argument("--system", required=True)
    p.add_argument("--level", required=True, choices=LEVELS)
    p.add_argument("--model-dir", required=True, help="directory with the model's tables/ and results/")
    args = parser.parse_args()
    {"relax": cmd_relax, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
