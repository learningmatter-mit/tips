"""Batched UMA relaxation of lattice configurations and their cached TIP model inputs (GPU).

    python -m tips.alloys.calibration.relax --cells CELLS.npz --system au-pt --part design --out-dir CELLS/aupt/design

Protocol of montecarlo.relaxed: FIRE on atoms and cell at zero pressure from the ideal lattice at Vegard's lattice
parameter, then the zero-pressure volume polish.

``--out-dir`` gets ``cells.npz`` (occupations, sources, ids, relaxed cells and positions, relaxation records) and
``features.pt``, the model inputs (layout: tips.alloys.features) that tipeval reads for any level and adapter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tips.alloys.features import concat_features, features_dict

from .common import claim, load_system


def build_cells(system, occupations: np.ndarray, repeat) -> list:
    """The unrelaxed cells of ``occupations`` [cells, sites] on the fcc lattice at Vegard's lattice parameter."""

    from tips.alloys.montecarlo.lattice import fcc_cubic_cell

    out = []
    for occ in occupations:
        x = float(np.mean(occ))
        atoms = fcc_cubic_cell(tuple(int(r) for r in repeat), a=system.lattice_guess(x), symbol=system.elements[0])
        atoms.set_chemical_symbols([system.elements[int(s)] for s in occ])
        atoms.pbc = True
        out.append(atoms)
    return out


def relax_batched(foundation, structures: list, *, max_steps: int, max_atoms: int = 12_000,
                  max_structures: int = 256, log=print) -> list:
    """Relax every structure with one batched foundation call per step; ``Relaxed`` results in order."""

    from tips.alloys.montecarlo.lockstep import LockstepRelaxation, _evaluate_in_parts
    from tips.alloys.montecarlo.relaxed import RelaxSettings

    settings = RelaxSettings(max_steps=max_steps, start_max_steps=max_steps)
    pending = list(range(len(structures)))
    active: list[tuple[int, LockstepRelaxation]] = []
    results: list = [None] * len(structures)
    calls, started = 0, time.time()
    while pending or active:
        atoms_in = sum(len(r.atoms) for _, r in active)
        while pending and len(active) < max_structures and (not active or atoms_in + len(structures[pending[0]])
                                                             <= max_atoms):
            k = pending.pop(0)
            active.append((k, LockstepRelaxation(structures[k], settings, max_steps)))
            atoms_in += len(structures[k])
        evaluations = _evaluate_in_parts(foundation.evaluate, [r.atoms for _, r in active])
        calls += 1
        remaining = []
        for (k, relaxation), evaluation in zip(active, evaluations, strict=True):
            if relaxation.advance(evaluation):
                results[k] = relaxation.result()
            else:
                remaining.append((k, relaxation))
        active = remaining
        if calls % 50 == 0:
            done = sum(r is not None for r in results)
            log(json.dumps({"calls": calls, "done": done, "active": len(active), "pending": len(pending),
                            "seconds": round(time.time() - started)}))
    return results


def extract(primary, structures: list, ids: list[str], info: list[dict], chunk: int = 64) -> dict:
    """The model inputs of ``structures`` (tips.alloys.features) from the predictor ``primary``."""

    parts = []
    spec = repr(primary.feature_spec)
    for start in range(0, len(structures), chunk):
        sl = slice(start, start + chunk)
        batch = primary.features(structures[sl])
        parts.append(features_dict(batch, ids[sl], [a.get_volume() for a in structures[sl]], info[sl], spec))
    return concat_features(parts)


def main() -> None:
    import torch

    from tips.alloys.montecarlo.relaxed import primary_predictor

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", required=True, help="the cells of configs or baselines coverage")
    parser.add_argument("--system", required=True, help="a config of configs/alloys (au-pt) or a config file")
    parser.add_argument("--part", required=True, help="the cell set's name, part of every cell's id")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--model", default="tip-esen", help="the package model whose foundation relaxes and featurizes")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    system = load_system(args.system)
    out = Path(args.out_dir)
    if not claim(out):
        print(json.dumps({"out": str(out), "skipped": "finished or claimed by another task"}))
        return
    started = time.time()
    primary = primary_predictor(args.model, device=args.device)
    data = np.load(args.cells)
    occupations, sources, repeat = data["occupations"], [str(s) for s in data["sources"]], data["repeat"]
    cells = build_cells(system, occupations, repeat)
    relaxed = relax_batched(primary.foundation, cells, max_steps=args.max_steps)
    structures = [r.atoms for r in relaxed]
    ids = [f"{system.key}:{args.part}:{k:05d}" for k in range(len(structures))]
    info = [{"polymorph_id": i, "source": s, "n_B": int(o.sum()), "natoms": len(o)}
            for i, s, o in zip(ids, sources, occupations, strict=True)]
    features = extract(primary, structures, ids, info)
    torch.save(features, out / "features.pt")
    np.savez(out / "cells.npz", occupations=occupations.astype(np.int8), sources=np.array(sources), repeat=repeat,
             ids=np.array(ids), static_eV=np.array([r.energy_eV for r in relaxed]),
             static_eV_features=features["static_energy_eV"].numpy(),
             volume_A3=np.array([a.get_volume() for a in structures]),
             cell=np.stack([a.cell.array for a in structures]), positions=np.stack([a.positions for a in structures]),
             relax_steps=np.array([r.steps for r in relaxed]),
             relax_converged=np.array([r.converged for r in relaxed]),
             relax_fmax=np.array([r.fmax for r in relaxed]))
    summary = {"out": str(out), "structures": len(structures), "seconds": round(time.time() - started),
               "converged": sum(bool(r.converged) for r in relaxed), "max_fmax": float(max(r.fmax for r in relaxed)),
               "mean_steps": float(np.mean([r.steps for r in relaxed]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "running.lock").rmdir()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
