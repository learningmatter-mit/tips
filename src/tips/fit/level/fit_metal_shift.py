"""Per-element table of the r2SCAN change of the phonon energies in all-metal compositions, from pet-omatpes-l labels.

    python -m tips.fit.level.fit_metal_shift --out TABLE.json

The target of each material is the part of the change at fixed volume, Delta<ln hw> + gamma ln(V_r2 / V_PBE), where
<ln hw> is the mean log phonon energy, and gamma the Grueneisen parameter of uma-s-1p1 (pbe_gruneisen in the label set;
the median of the training split where it is missing). ``table`` in TABLE.json has the shift of each element. The shift
of a composition is the mean of its elements' shifts, weighted by composition (Huber loss, ridge toward zero, training
split). ``anchors`` has the mean target of the polymorphs of each pure element in the training and validation splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tips.fit.level.labels import LABELS, LabelSet, composition_fractions, holds, metallic

HUBER = 0.03  # log units
RIDGE = 1e-3  # per material


def metal_targets(labels: LabelSet) -> pd.DataFrame:
    """comp_key, split and target of the all-metal materials that are stable for pet-omatpes-l and uma-s-1p1."""

    table = labels.table
    change = (table.pet_log_energy - table.pbe_log_energy).to_numpy(float)
    good = np.isfinite(change)
    for flag in ("ok", "stable", "teacher_valid"):
        good &= holds(table, flag, "pet", "pbe")
    good &= metallic(table.comp_key)
    table = table[good]
    gamma = table.pbe_gruneisen.to_numpy(float)
    median = np.nanmedian(gamma[table.split.eq("train").to_numpy()])
    dlnv = np.nan_to_num(labels.log_volume_ratio("pet", "pbe")[good])
    return pd.DataFrame({"comp_key": table.comp_key, "split": table.split,
                         "target": change[good] + np.where(np.isfinite(gamma), gamma, median) * dlnv})


def fraction_matrix(keys) -> tuple[list[int], np.ndarray]:
    """The elements of the comp_keys and their fractions [keys, elements]."""

    fractions = [composition_fractions(k) for k in keys]
    elements = sorted({z for c in fractions for z in c})
    column = {z: j for j, z in enumerate(elements)}
    matrix = np.zeros((len(fractions), len(elements)))
    for i, c in enumerate(fractions):
        for z, x in c.items():
            matrix[i, column[z]] = x
    return elements, matrix


def fit_table(X: np.ndarray, y: np.ndarray, unit: float, ridge: float, iterations: int = 30) -> np.ndarray:
    """The table c minimizing sum_s Huber((X c - y)_s / unit) + ridge n |c|^2 over the n rows, by iteratively reweighted
    least squares (Huber weights min(1, unit / |residual|))."""

    n = len(y)
    robust = np.ones(n)
    for _ in range(iterations):
        A = X * np.sqrt(robust)[:, None]
        coef = np.linalg.solve(A.T @ A + ridge * n * np.eye(A.shape[1]), A.T @ (y * np.sqrt(robust)))
        robust = np.minimum(1.0, unit / np.maximum(np.abs(X @ coef - y), 1e-12))
    return coef


def element_anchors(metals: pd.DataFrame) -> dict[int, float]:
    """{Z: mean target of the element's polymorphs}."""

    fractions = metals.comp_key.map(composition_fractions)
    single = metals[fractions.map(len).eq(1) & metals.split.isin(("train", "validation"))]
    z = fractions[single.index].map(lambda c: next(iter(c)))
    return {int(k): float(np.mean(values)) for k, values in single.target.groupby(z)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--labels", default=str(LABELS), help="folder of the harmonic label set (labels.py)")
    args = parser.parse_args(argv)
    metals = metal_targets(LabelSet(args.labels))
    elements, X = fraction_matrix(metals.comp_key)
    y = metals.target.to_numpy()
    train = metals.split.eq("train").to_numpy()
    coef = fit_table(X[train], y[train], HUBER, RIDGE)
    error = np.abs(X @ coef - y)
    record = {split: {"materials": int(sel.sum()), "mae": float(error[sel].mean()),
                      "mae_without_shift": float(np.abs(y[sel]).mean())}
              for split in ("train", "validation", "test") if (sel := metals.split.eq(split).to_numpy()).any()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    anchors = element_anchors(metals)
    out.write_text(json.dumps({"table": {str(z): float(c) for z, c in zip(elements, coef, strict=True)},
                               "anchors": {str(z): value for z, value in anchors.items()}, "errors": record}, indent=1))
    print(f"{out}: {len(elements)} elements, {len(anchors)} with labels; errors {json.dumps(record)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
