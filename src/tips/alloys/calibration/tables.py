"""A model's free-energy tables (written by tipeval): their files and concatenation.

A table holds G, H (eV per cell), S (eV/K per cell) and V (A^3 per cell) [cells, T] of every cell, ``<field>_members``
[members, cells, T], and the cells' occupations, sources, ids and atom counts.  A solid solution has one table per set
of cells, MODEL_DIR/tables/<system>_r<n>_<level>.npz: r1 the design cells (configs), r2 those that ``baselines
coverage`` samples.  A dilute solution has the one table <system>_<level>.npz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def table_paths(model_dir: Path, system: str, level: str) -> list[Path]:
    """The tables of a solid solution."""

    folder = Path(model_dir) / "tables"
    paths = sorted(folder.glob(f"{system}_r[1-9]_{level}.npz"))
    if not paths:
        raise SystemExit(f"no table {folder / f'{system}_r1_{level}.npz'}")
    return paths


def load_tables(paths) -> dict:
    """The tables ``paths`` concatenated over their cells."""

    parts = [np.load(p) for p in paths]
    out = {name: np.concatenate([t[name] for t in parts]) for name in ("occupations", "sources", "ids", "n_atoms")}
    out["temperatures_K"] = parts[0]["temperatures_K"]
    for key in ("G", "H", "S", "V"):
        out[key] = np.concatenate([t[key] for t in parts])
        out[f"{key}_members"] = np.concatenate([t[f"{key}_members"] for t in parts], axis=1)
    return out
