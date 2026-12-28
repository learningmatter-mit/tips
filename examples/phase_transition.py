"""Pressure at which KCl changes from the rocksalt (B1) to the CsCl structure (B2), as a function of temperature.

    python examples/phase_transition.py [--model tip-esen|tip-painn] [--device cpu|cuda] [--level r2scan]

The measured transition is at about 2 GPa at room temperature (D. Walker et al., Am. Mineral. 87, 805 (2002)).  The
levels r2scan and experimental reproduce it, while pbe gives about 3 GPa.  The transition is located for each ensemble
member, since the errors of a member are correlated between structures.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from ase.build import bulk

from tips import load_pretrained

TEMPERATURES_K = [300.0, 450.0, 600.0, 750.0, 900.0]
PRESSURES_GPA = np.arange(0.0, 6.01, 0.25)


def crossing(pressures: np.ndarray, difference: np.ndarray) -> float:
    """The first pressure where ``difference`` changes sign (linear interpolation), NaN without one."""

    index = np.flatnonzero(difference[:-1] * difference[1:] < 0)
    if index.size == 0:
        return float("nan")
    k = index[0]
    fraction = difference[k] / (difference[k] - difference[k + 1])
    return float(pressures[k] + fraction * (pressures[k + 1] - pressures[k]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="tip-esen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--level", default="r2scan", choices=("pbe", "r2scan", "experimental"))
    args = parser.parse_args()

    model = load_pretrained(args.model, device=args.device)
    structures = [bulk("KCl", "rocksalt", a=6.3), bulk("KCl", "cesiumchloride", a=3.8)]
    relaxed = [result.atoms for result in model.relax(structures)]
    prediction = model.predict(relaxed, temperature_K=TEMPERATURES_K, pressure_GPa=PRESSURES_GPA, level=args.level)

    G = prediction.members["gibbs_free_energy_eV_per_atom"]  # [members, structures, temperatures, pressures]
    difference = G[:, 1] - G[:, 0]  # G(B2) - G(B1)
    print(f"B1-B2 transition of KCl at level {args.level}, member mean +- standard deviation")
    for j, T in enumerate(TEMPERATURES_K):
        values = np.array([crossing(PRESSURES_GPA, row) for row in difference[:, j]])
        print(f"  {T:4.0f} K: {values.mean():.2f} +- {values.std(ddof=1):.2f} GPa")


if __name__ == "__main__":
    main()
