"""Calibrated intervals, the risk flag and the validity flags of a prediction.

    python examples/uncertainty_and_validity.py [--model tip-esen|tip-painn] [--device cpu|cuda]

Far above its melting point NaCl has no free-energy minimum (state flags). Cubic SrTiO3 is dynamically stabilized (risk
flag) and graphite is layered (low-dimensional).
"""

from __future__ import annotations

import argparse

import torch
from ase import Atoms
from ase.build import bulk

from tips import load_pretrained

STRUCTURES = {
    "NaCl": bulk("NaCl", "rocksalt", a=5.64),
    "SrTiO3": Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)],
                    cell=[3.94, 3.94, 3.94], pbc=True),
    "graphite": Atoms("C4", scaled_positions=[(0, 0, 0.25), (1/3, 2/3, 0.25), (0, 0, 0.75), (2/3, 1/3, 0.75)],
                      cell=[2.46, 2.46, 6.70, 90, 90, 120], pbc=True),
}
TEMPERATURES_K = [300.0, 1500.0, 3000.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="tip-esen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_pretrained(args.model, device=args.device)
    relaxed = [result.atoms for result in model.relax(list(STRUCTURES.values()))]
    prediction = model.predict(relaxed, temperature_K=TEMPERATURES_K, properties="all", melting=True)

    entropy = prediction.entropy_J_per_mol_K
    lower, upper = prediction.interval("entropy_J_per_mol_K", 0.68)
    flags = prediction.validity
    for i, name in enumerate(STRUCTURES):
        print(f"{name}: risk flag {prediction.risk_flag[i]} (p_dsp {prediction.p_dsp[i]:.2f}), "
              f"low-dimensional {flags.low_dimensional[i]} ({flags.dimensionality[i]}), "
              f"melting temperature {flags.melting_temperature_K[i, 0]:.0f} K")
        for j, T in enumerate(TEMPERATURES_K):
            print(f"  {T:6.0f} K: S = {entropy[i, j, 0]:.2f} J/(K mol), 68% interval "
                  f"[{lower[i, j, 0]:.2f}, {upper[i, j, 0]:.2f}], above melting {flags.above_melting[i, j, 0]}, "
                  f"any state flag {flags.state[i, j, 0]}")


if __name__ == "__main__":
    main()
