"""Evaluation tables of an ensemble: the members' predictions and targets per prediction type."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tips.fit.train.benchmark_metrics import COMPLIANCE_CLAMP

KEYS = ["material_id", "temperature_K", "pressure_GPa"]
J_PER_MOL = 96485.33212331002
# name: (evaluation field, factor to report units, unit)
QHA_TYPES: dict[str, tuple[str, float, str]] = {
    "qha_G": ("gibbs_residual_eV_per_atom", 1e3, "meV/atom"),
    "qha_V": ("volume_A3_per_atom", 1.0, "A^3/atom"),
    "qha_S": ("entropy_eV_per_atom_K", J_PER_MOL, "J/mol/K"),
    "qha_Cp": ("heat_capacity_cp_eV_per_atom_K", J_PER_MOL, "J/mol/K"),
    "qha_B": ("bulk_modulus_GPa", 1.0, "GPa"),
    "qha_alpha": ("thermal_expansion_1_per_K", 1e5, "1e-5/K"),
}


@dataclass
class EnsembleTable:
    """Rows, targets and member predictions of one prediction type, in the units of the report."""

    name: str
    unit: str
    rows: pd.DataFrame  # keys, context columns, "target", "in_domain"
    members: np.ndarray  # (rows, members)

    @cached_property
    def mean(self) -> np.ndarray:
        return self.members.mean(axis=1)

    @cached_property
    def spread(self) -> np.ndarray:
        if self.members.shape[1] < 2:
            raise ValueError("an ensemble needs at least two members")
        return self.members.std(axis=1, ddof=1)


def run_config(run: Path) -> dict[str, Any]:
    for name in ("best.json", "last.json"):
        path = Path(run) / name
        if path.exists():
            return json.loads(path.read_text())["config"]
    raise FileNotFoundError(f"no best.json/last.json in {run}")


def _stack(frames: list[pd.DataFrame], keys: list[str], column: str) -> np.ndarray:
    """The members' predictions, aligned on ``keys`` to the rows of the first frame."""

    first = frames[0][keys].reset_index(drop=True)
    stacked = []
    for frame in frames:
        frame = frame.reset_index(drop=True)
        if len(frame) == len(first) and all(np.array_equal(frame[k].to_numpy(), first[k].to_numpy()) for k in keys):
            stacked.append(frame[column].to_numpy(dtype=float))
            continue
        merged = first.merge(frame[keys + [column]], on=keys, how="left", validate="one_to_one")
        if merged[column].isna().any():
            raise ValueError(f"members disagree on the rows of {column}")
        stacked.append(merged[column].to_numpy(dtype=float))
    return np.stack(stacked, axis=1)


def md_paths(run: Path, split: str) -> tuple[Path, Path]:
    ev = Path(run) / "evaluation"
    return ev / f"md_{split}_states.parquet", ev / f"md_{split}.parquet"


def qha_path(run: Path, split: str) -> Path:
    return Path(run) / "evaluation" / split / "predictions.parquet"


def load_md(runs: Sequence[Path], split: str, context: pd.DataFrame) -> dict[str, EnsembleTable]:
    """MD free energies at P = 0 and P > 0 and their pressure differences.  In the domain are states without a
    multi-state flag at or below the material's compression-branch termination pressure."""

    def table(frames: list[pd.DataFrame], prediction: str, target: str) -> tuple[pd.DataFrame, np.ndarray]:
        members = _stack(frames, KEYS, prediction) * 1e3
        rows = frames[0][KEYS + ["multi_state"]].reset_index(drop=True).copy()
        rows["target"] = frames[0][target].to_numpy() * 1e3
        rows["above_p_term"] = (
            (rows.pressure_GPa > 0) & (rows.pressure_GPa > rows.material_id.map(context["p_term_GPa"]).fillna(np.inf))
        ).to_numpy()
        rows["in_domain"] = ~rows.multi_state & ~rows.above_p_term
        return rows, members

    out: dict[str, EnsembleTable] = {}
    states = [pd.read_parquet(md_paths(r, split)[0]) for r in runs]
    pairs = [pd.read_parquet(md_paths(r, split)[1]) for r in runs]
    if len(states[0]):
        rows, g = table(states, "g_residual_pred", "g_residual")
        zero = (rows.pressure_GPa == 0).to_numpy()
        for name, sel in (("md_G_P0", zero), ("md_G_P", ~zero)):
            out[name] = EnsembleTable(name, "meV/atom", rows[sel].reset_index(drop=True), g[sel])
    if len(pairs[0]):
        out["md_dG"] = EnsembleTable("md_dG", "meV/atom", *table(pairs, "dg_pred", "dg_eV_per_atom"))
    return out


def load_qha(
    runs: Sequence[Path],
    split: str,
    context: pd.DataFrame,
    temperatures: Iterable[float] | None,
) -> dict[str, EnsembleTable]:
    """QHA predictions on the fixed grid.  In the domain are states with a valid target inside the sampled volume
    range, for qha_B without those where a member's compliance is clamped."""

    fields = [field for field, _, _ in QHA_TYPES.values()]
    filters = None if temperatures is None else [("temperature_K", "in", [float(t) for t in temperatures])]
    frames = []
    for i, run in enumerate(runs):
        cols = KEYS + [f"prediction_{f}" for f in fields]
        if i == 0:
            cols += ["melting_point_K", "target_volume_A3_per_atom"]
            cols += [f"target_{f}" for f in fields] + [f"target_valid_{f}" for f in fields]
        cols = list(dict.fromkeys(cols))
        frame = pq.read_table(qha_path(run, split), columns=cols, filters=filters).to_pandas()
        frames.append(frame.sort_values(KEYS, kind="stable").reset_index(drop=True))
    first = frames[0]
    vmin = first.material_id.map(context["vmin"]).to_numpy()
    vmax = first.material_id.map(context["vmax"]).to_numpy()
    tv = first["target_volume_A3_per_atom"].to_numpy()
    in_window = (tv >= vmin) & (tv <= vmax)
    out: dict[str, EnsembleTable] = {}
    for name, (f, factor, unit) in QHA_TYPES.items():
        members = _stack(frames, KEYS, f"prediction_{f}") * factor
        rows = first[KEYS + ["melting_point_K"]].copy()
        valid = first[f"target_valid_{f}"].to_numpy(dtype=bool)
        rows["target"] = np.where(valid, first[f"target_{f}"].to_numpy(dtype=float) * factor, np.nan)
        rows["target_valid"] = valid
        rows["in_window"] = in_window
        rows["in_domain"] = valid & in_window & np.isfinite(members).all(axis=1)
        if name == "qha_B":
            clamped = (members * COMPLIANCE_CLAMP >= 0.01).any(axis=1)
            rows["compliance_clamped"] = clamped
            rows["in_domain"] &= ~clamped
        out[name] = EnsembleTable(name, unit, rows, members)
    return out


def volume_window(cache_root: Path) -> pd.DataFrame:
    """The range of sampled volumes of each material.  QHA targets inside it are interpolated."""

    manifest = json.loads((Path(cache_root) / "manifest.json").read_text())
    ids, lo, hi = [], [], []
    for entry in manifest["chunks"]:
        chunk = Path(cache_root) / entry["path"]
        names = np.load(chunk / "material_ids.npy").astype(str)
        vol = np.load(chunk / "qha_volume_A3_per_atom.npy")
        ptr = np.load(chunk / "qha_volume_ptr.npy").astype(np.int64)
        for i, name in enumerate(names):
            v = vol[ptr[i] : ptr[i + 1]]
            ids.append(name)
            lo.append(float(v.min()) if len(v) else np.nan)
            hi.append(float(v.max()) if len(v) else np.nan)
    return pd.DataFrame({"vmin": lo, "vmax": hi}, index=pd.Index(ids, name="material_id"))
