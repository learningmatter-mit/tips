"""Coesite-stishovite boundary of SiO2 before and after calibration with one known equilibrium point.

    python examples/correct_phase_boundary.py [--model tip-esen|tip-painn] [--device cpu|cuda] [--level pbe]

The calibration shifts the free energy of each phase by a constant, so that the boundary passes through the known point
at 1000 K.  The measured boundary is P = 4.7 + 0.0031 T, with P in GPa and T in K (S. Ono et al., Phys. Earth Planet.
Inter. 264, 1 (2017)).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from tips import EquilibriumPoint, calibrate_phase_offsets, load_pretrained

NAMES = ["coesite", "stishovite"]
TEMPERATURES_K = np.arange(1000.0, 2001.0, 250.0)
PRESSURES_GPA = np.arange(0.0, 20.1, 0.25)


def measured(temperature_K):
    return 4.7 + 0.0031 * temperature_K


def boundary(G: np.ndarray) -> np.ndarray:
    """The pressure of equal free energies at each temperature, from G of both phases [phase, T, P]."""

    return np.array([np.interp(0.0, difference, PRESSURES_GPA) for difference in G[0] - G[1]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="tip-esen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--level", default="pbe", choices=("pbe", "r2scan", "experimental"))
    args = parser.parse_args()

    model = load_pretrained(args.model, device=args.device)
    structures = [read(Path(__file__).parent / f"{name}.cif") for name in NAMES]
    relaxed = [result.atoms for result in model.relax(structures)]
    prediction = model.predict(relaxed, temperature_K=TEMPERATURES_K, pressure_GPa=PRESSURES_GPA,
                               statistics="quantum", level=args.level)

    known = EquilibriumPoint(*NAMES, temperature_K=1000.0, pressure_GPa=measured(1000.0))
    calibration = calibrate_phase_offsets(prediction, NAMES, [known])
    before = boundary(prediction.gibbs_free_energy_eV_per_atom)
    after = boundary(calibration.apply(prediction))

    print(f"Coesite-stishovite boundary at level {args.level} [GPa]")
    print(" T [K]  measured  before  after")
    for row in zip(TEMPERATURES_K, measured(TEMPERATURES_K), before, after, strict=True):
        print("{:6.0f}  {:8.1f}  {:6.1f}  {:5.1f}".format(*row))


if __name__ == "__main__":
    main()
