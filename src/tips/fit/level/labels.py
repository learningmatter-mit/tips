"""The harmonic label set of the r2SCAN level, a folder with labels.parquet and arrays/*.npy.

labels.parquet has one row per material: material_id, comp_key, teacher, split, has_qha (the material has QHA labels),
pbe_gruneisen, and the results of four sides, each at its own relaxed cell. ``pbe_*`` is uma-s-1p1, ``pet_*`` and
``uma_*`` are the two r2SCAN teachers, and ``r2_*`` is the material's ``teacher``. The structures of a composition have
the same teacher. arrays/ holds F (with the zero-point energy), S and C_V of each side on the temperature grid T_K. The
fits use the differences r2 - pbe.
"""

from __future__ import annotations

import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from tips.fit import catalog
from tips.model import METALLICITY_NONMETALS

LABELS = catalog.at("tip-0p1/r2scan-labels")
EV_TO_J = 96485.33212331002  # J/mol per eV
UMA, PET = "uma-s-1p2p1-ft-r2scan", "pet-omatpes-l"  # the r2SCAN teachers
VOLUME_CAP = 0.25  # above this |ln(V_r2 / V_PBE)| the relaxation ended in another phase
ENTROPY_CAP = 15.0  # J/(K mol-atom): a larger |dS(298 K)| is a failed label
HARMONIC = {"dS": ("S_eV_K", EV_TO_J), "dCv": ("Cv_eV_K", EV_TO_J), "dF": ("F_eV", 1000.0)}  # array and unit


def log(*parts) -> None:
    print(f"[level-r2scan {time.strftime('%H:%M:%S')}]", *parts, flush=True)


@cache
def composition_fractions(key: str) -> dict[int, float]:
    """{Z: atom fraction} of a comp_key "Z:fraction Z:fraction ..."."""

    return {int(z): float(x) for z, _, x in (t.partition(":") for t in str(key).split())}


def metallic(keys) -> np.ndarray:
    """Which comp_keys hold no nonmetal (METALLICITY_NONMETALS)."""

    nonmetals = set(METALLICITY_NONMETALS)
    return np.array([not set(composition_fractions(k)) & nonmetals for k in keys], dtype=bool)


def interpolate_grid(values: np.ndarray, grid: np.ndarray, temps) -> np.ndarray:
    """values[rows, grid] at ``temps`` [rows, T]: linear, scaled by t / grid[0] below the grid, constant above it."""

    columns = []
    for t in temps:
        k = int(np.searchsorted(grid, t))
        if k <= 0:
            columns.append(values[:, 0] * (t / grid[0]))
        elif k >= len(grid):
            columns.append(values[:, -1])
        else:
            w = (t - grid[k - 1]) / (grid[k] - grid[k - 1])
            columns.append(values[:, k - 1] * (1 - w) + values[:, k] * w)
    return np.stack(columns, axis=1)


def holds(table: pd.DataFrame, flag: str, *sides: str) -> np.ndarray:
    """Rows where every side has the flag "ok" (the relaxation finished), "stable" (no imaginary modes) or
    "teacher_valid" (the side's model applies). A missing value is false, but true for "teacher_valid"."""

    columns = [table[f"{side}_{flag}"] for side in sides]
    return np.all([~c.eq(False) if flag == "teacher_valid" else c.eq(True) for c in columns], axis=0)


def within(values: np.ndarray, cap: float) -> np.ndarray:
    """Finite values of magnitude below ``cap``."""

    return np.abs(np.nan_to_num(values, nan=np.inf)) < cap


class LabelSet:
    """The label set in the folder ``root``. ``table`` holds labels.parquet by material id, in the order of ``ids`` if
    they are given. A material without a row has no labels."""

    def __init__(self, root: str | Path, ids=None):
        self.root = Path(root)
        table = pd.read_parquet(self.root / "labels.parquet").set_index("material_id")
        self.position = np.arange(len(table)) if ids is None else table.index.get_indexer(ids)
        self.table = table if ids is None else table.reindex(ids)
        self.grid = np.load(self.root / "arrays" / "T_K.npy").astype(np.float64)

    def __len__(self) -> int:
        return len(self.table)

    def values(self, side: str, key: str) -> np.ndarray:
        """The array <side>_<key> [materials, T_K], float64."""

        stored = np.load(self.root / "arrays" / f"{side}_{key}.npy", mmap_mode="r")
        out = np.asarray(stored[self.position], np.float64)
        out[self.position < 0] = np.nan
        return out

    def log_volume_ratio(self, side: str, other: str) -> np.ndarray:
        volume, reference = (self.table[f"{s}_volume_A3_per_atom"].to_numpy(float) for s in (side, other))
        return np.log(volume / reference)

    def differences(self, side: str, other: str, temps) -> dict[str, np.ndarray]:
        """side - other per material: dS, dCv (J/(K mol-atom)) and dF (meV/atom) at ``temps``, dZPE (meV/atom) and
        dlnV = ln(V_side / V_other)."""

        out = {name: interpolate_grid((self.values(side, key) - self.values(other, key)) * unit, self.grid, temps)
               for name, (key, unit) in HARMONIC.items()}
        out["dZPE"] = (self.table[f"{side}_zpe_eV"] - self.table[f"{other}_zpe_eV"]).to_numpy(float) * 1000.0
        out["dlnV"] = self.log_volume_ratio(side, other)
        return out

    def composition_offsets(self, temps) -> tuple[dict[str, np.ndarray], dict]:
        """What moves the labels of each composition to the level of pet-omatpes-l: the mean of r2 - pet over the
        composition's polymorphs of the same split that both teachers labeled, per material (``differences``).

        The differences between the polymorphs of a composition do not change. All compositions then share the level of
        one teacher, so the thermal part of a formation energy has no offset between teachers. The offset is 0 for a
        composition labeled by pet-omatpes-l, and NaN (no label) for another one without such a polymorph. Also returns
        the number of pairs."""

        table = self.table
        difference = self.differences("r2", "pet", temps)
        relaxed = holds(table, "ok", "r2", "pet") & holds(table, "teacher_valid", "r2", "pet")
        spectral = relaxed & holds(table, "stable", "r2", "pet") & np.isfinite(difference["dZPE"])
        for name in HARMONIC:
            spectral &= np.isfinite(difference[name]).all(axis=1)
        volume = relaxed & within(difference["dlnV"], VOLUME_CAP)
        pet = table.teacher.eq(PET).to_numpy()
        group = (table.comp_key.astype(str) + "|" + table.split.astype(str)).to_numpy()
        offsets = {}
        for name, values in difference.items():
            pairs = volume if name == "dlnV" else spectral
            frame = pd.DataFrame(np.where(pairs[:, None], values.reshape(len(table), -1), np.nan))
            mean = np.array(frame.groupby(group).transform("mean"), dtype=float)
            mean[pet] = 0.0
            offsets[name] = mean.reshape(values.shape)
        record = {"other_teacher": int((~pet).sum())}
        for part, pairs, name in (("spectral", spectral, "dZPE"), ("volume", volume, "dlnV")):
            record[part] = {"pairs": int((pairs & ~pet).sum()),
                            "without_offset": int((~pet & ~np.isfinite(offsets[name])).sum())}
        return offsets, record

    def targets(self, temps) -> tuple[dict[str, np.ndarray], dict]:
        """The label differences r2 - pbe per material on the composition level of pet-omatpes-l, and the record of
        composition_offsets."""

        offsets, record = self.composition_offsets(temps)
        return {name: values - offsets[name] for name, values in self.differences("r2", "pbe", temps).items()}, record

    def valid(self) -> np.ndarray:
        return holds(self.table, "teacher_valid", "r2", "pbe")

    def spectral_rows(self) -> np.ndarray:
        """The materials that the spectral part is fitted to."""

        entropy = (self.table.r2_S298_J - self.table.pbe_S298_J).to_numpy(float)
        return holds(self.table, "stable", "r2", "pbe") & self.valid() & within(entropy, ENTROPY_CAP)

    def volume_rows(self) -> np.ndarray:
        """The materials that the volume part is fitted to, dynamically stable or not."""

        return holds(self.table, "ok", "r2", "pbe") & self.valid() & within(self.log_volume_ratio("r2", "pbe"),
                                                                            VOLUME_CAP)
