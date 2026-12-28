"""Lattice surrogates of TIP free energies: cluster expansions fitted to homogeneous cells, and the projector whose rows
carry the exact chain rule of the linear fit.

G_T(sigma) ~ X(sigma) . J_T with X the constant, n and the features of expansion.ce.  The coefficients are J_T = P G_T,
P the least-squares projector of the design, so dJ_T / dtheta = P dG_T / dtheta.  The enthalpy expansion K_T = P H_T,
H = G + T S = d(beta G)/d(beta), is what the order-disorder thermodynamic integration needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tips.alloys.expansion import ce

SELECTION_K = (600.0, 1000.0, 1400.0)  # temperatures of ``select_features``
CANDIDATES = {
    "pairs+local": {"triangle": False, "environment": 0},
    "+triangle": {"triangle": True, "environment": 0},
    "+env3": {"triangle": False, "environment": 3},
    "+triangle+env3": {"triangle": True, "environment": 3},
}


def source_group(source: str) -> str:
    """The family of a cell ("random", "sro", "ordered" or "coverage"), the leave-source-out groups."""

    return source.split(":")[0]


@dataclass
class Expansion:
    """A system's expansion on a temperature grid (coefficients [T, 2 + features] in eV: constant, n, features)."""

    system: str
    level: str
    features: dict
    temperatures_K: np.ndarray
    coef: np.ndarray
    coef_h: np.ndarray | None  # of the enthalpy
    cv_meV: np.ndarray  # rms per atom at each T: 5-fold cross-validated, leave-source-out, fitted
    loso_meV: np.ndarray
    fit_meV: np.ndarray
    n_configs: int
    members: list | None = None  # per member: coef

    @property
    def feature_set(self) -> ce.FeatureSet:
        return ce.FeatureSet.from_dict(self.features)

    def at(self, temperature_K: float, enthalpy: bool = False) -> np.ndarray:
        """Coefficients at T (linear interpolation between grid temperatures; constant beyond the grid)."""

        table = self.coef_h if enthalpy else self.coef
        T = np.asarray(self.temperatures_K, dtype=float)
        return np.array([np.interp(float(temperature_K), T, table[:, j]) for j in range(table.shape[1])])

    def walker_coef(self, temperature_K: float, enthalpy: bool = False) -> np.ndarray:
        """The feature coefficients a lattice walker reads (without the constant and the linear term)."""

        return self.at(temperature_K, enthalpy)[2:]

    def to_dict(self) -> dict:
        out = {"system": self.system, "level": self.level, "features": self.features,
               "temperatures_K": np.asarray(self.temperatures_K).tolist(), "coef": np.asarray(self.coef).tolist(),
               "coef_h": None if self.coef_h is None else np.asarray(self.coef_h).tolist(),
               "cv_meV": np.asarray(self.cv_meV).tolist(), "loso_meV": np.asarray(self.loso_meV).tolist(),
               "fit_meV": np.asarray(self.fit_meV).tolist(), "n_configs": int(self.n_configs)}
        if self.members is not None:
            out["members"] = [np.asarray(m).tolist() for m in self.members]
        return out

    @staticmethod
    def from_dict(d: dict) -> Expansion:
        return Expansion(d["system"], d["level"], d["features"], np.asarray(d["temperatures_K"], dtype=float),
                         np.asarray(d["coef"], dtype=float),
                         None if d.get("coef_h") is None else np.asarray(d["coef_h"], dtype=float),
                         np.asarray(d["cv_meV"]), np.asarray(d["loso_meV"]), np.asarray(d["fit_meV"]),
                         int(d["n_configs"]),
                         None if "members" not in d else [np.asarray(m, dtype=float) for m in d["members"]])

    @staticmethod
    def load(path) -> Expansion:
        return Expansion.from_dict(json.loads(Path(path).read_text()))


def design(occupations: np.ndarray, features: dict) -> np.ndarray:
    return ce.design(occupations, ce.FeatureSet.from_dict(features))


def fit_expansion(occupations: np.ndarray, sources, G: np.ndarray, temperatures, features: dict, *, system: str = "",
                  level: str = "", H: np.ndarray | None = None, members_G: np.ndarray | None = None) -> Expansion:
    """The expansion of G [configs, T] (and H)."""

    occ = np.asarray(occupations, dtype=np.int8)
    X = design(occ, features)
    P = ce.projector(X)
    n_sites = occ.shape[1]
    groups = np.array([source_group(str(s)) for s in sources])
    coef, coef_h, cv, loso, fit = [], [], [], [], []
    for j in range(len(temperatures)):
        g = G[:, j]
        coef.append(P @ g)
        if H is not None:
            coef_h.append(P @ H[:, j])
        r = ce.cv_rmse(X, g, n_sites)
        cv.append(r["cv_meV_per_atom"])
        fit.append(r["fit_meV_per_atom"])
        loso.append(ce.cv_rmse(X, g, n_sites, groups=groups)["cv_meV_per_atom"] if len(set(groups)) > 1 else np.nan)
    members = None
    if members_G is not None:
        members = [np.stack([P @ m[:, j] for j in range(len(temperatures))]) for m in members_G]
    return Expansion(system, level, dict(features), np.asarray(temperatures, dtype=float), np.stack(coef),
                     None if H is None else np.stack(coef_h), np.asarray(cv), np.asarray(loso), np.asarray(fit),
                     len(occ), members)


def select_features(t: dict) -> dict:
    """The set of CANDIDATES with the smallest mean leave-source-out rms on the tables ``t`` (tables.load_tables), and
    every candidate's errors."""

    pick = np.flatnonzero(np.isin(t["temperatures_K"], SELECTION_K))
    report = {}
    for name, fs in CANDIDATES.items():
        e = fit_expansion(t["occupations"], t["sources"], t["G"][:, pick], t["temperatures_K"][pick], fs)
        report[name] = {"features": fs, "cv_meV": float(np.mean(e.cv_meV)), "loso_meV": float(np.nanmean(e.loso_meV)),
                        "fit_meV": float(np.mean(e.fit_meV))}
    best = min(report, key=lambda k: report[k]["loso_meV"])
    return {"features": report[best]["features"], "candidates": report}
