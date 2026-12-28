"""Exact TIP free energies of cached cells at level pbe or experimental (GPU).

    python -m tips.alloys.calibration.tipeval tables --cells DIR [DIR ...] --level pbe|experimental --out FILE.npz
        [--model tip-esen] [--members 0,1,...] [--temps ...]

The members come from a package model or from the model.json of a fitted alloy model (members).  The table holds G, H, S
and V of every cell, member and temperature (layout: tables).  A fitted model with a "mixing_reset" shifts G and H of
the cells of its reset pairs at level experimental (mixreset); its table also holds the shift per member and cell
(``mixing_reset_eV_members``) and the reset with each member's record (``mixing_reset``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .common import LEVELS, T_GRID, claim
from .members import Member, MemberInputs, load_features, load_members, model_spec
from .mixreset import table_shift

FIELDS = ("G", "H", "S", "V")


def tables(members: list[Member], features: dict, record: dict, temperatures=T_GRID, device: str = "cuda",
           reset: dict | None = None) -> dict:
    """The table of every cell (layout: tables).  ``reset``: a model's "mixing_reset", applied to the experimental
    members (mixreset)."""

    import torch

    out = {"ids": record["ids"], "sources": record["sources"], "temperatures_K": np.asarray(temperatures, dtype=float),
           "members": np.array([m.label for m in members])}
    if "occupations" in record:
        out["occupations"] = record["occupations"]
    stacks = {f: [] for f in FIELDS}
    shifts, notes = [], []
    started = time.time()
    for member in members:
        inputs = MemberInputs(member, features, device)
        if "n_atoms" not in out:
            out["n_atoms"] = inputs.counts
            out["static_eV"] = inputs.static
        if reset is not None and member.level == "experimental":
            shift, note = table_shift(reset, member, inputs, features, device)
            inputs.shift = shift
            shifts.append(np.zeros(len(inputs.ids)) if shift is None else shift)
            notes.append(note)
        values = inputs.values(temperatures=temperatures, fields=FIELDS)
        for f in FIELDS:
            stacks[f].append(values[f])
        print(json.dumps({"member": member.label, "cells": len(inputs.ids), "seconds": round(time.time() - started),
                          **({"mixing_reset_cells": int(np.count_nonzero(shifts[-1]))} if shifts else {})}), flush=True)
        del inputs
        torch.cuda.empty_cache()
    for f in FIELDS:
        out[f"{f}_members"] = np.stack(stacks[f])
        out[f] = out[f"{f}_members"].mean(axis=0)
    if shifts:
        out["mixing_reset_eV_members"] = np.stack(shifts)
        out["mixing_reset"] = np.array(json.dumps({"spec": reset, "members": notes}, default=str))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tables", help="the free energies of the cells")
    p.add_argument("--cells", nargs="+", required=True, help="cell directories of calibration.relax or dilute")
    p.add_argument("--level", required=True, choices=LEVELS)
    p.add_argument("--model", default="tip-esen", help="a package model or the model.json of a fitted alloy model")
    p.add_argument("--members", default=None, help="comma-separated member indices (default all)")
    p.add_argument("--temps", type=float, nargs="+", default=T_GRID, help="K (default: 200 to 2000 in steps of 50)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    started = time.time()
    lock_dir = Path(args.out + ".d")
    if Path(args.out).is_file() or not claim(lock_dir):
        print(json.dumps({"out": args.out, "skipped": "finished or claimed by another task"}))
        return
    picks = None if args.members is None else {int(v) for v in args.members.split(",")}
    members = load_members(args.level, args.model, args.device, picks)
    features, record = load_features(args.cells)
    out = tables(members, features, record, args.temps, args.device, reset=model_spec(args.model).get("mixing_reset"))
    out["level"] = np.array(args.level)
    out["model"] = np.array(args.model)
    out["cells"] = np.array([str(c) for c in args.cells])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out + ".tmp.npz", **out)
    Path(args.out + ".tmp.npz").rename(args.out)
    (lock_dir / "running.lock").rmdir()
    print(json.dumps({"out": args.out, "members": len(members), "cells": len(out["ids"]),
                      "seconds": round(time.time() - started),
                      **({"mixing_reset_cells": int(np.count_nonzero(out["mixing_reset_eV_members"][0]))}
                         if "mixing_reset_eV_members" in out else {})}))


if __name__ == "__main__":
    main()
