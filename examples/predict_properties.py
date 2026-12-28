"""Free energy, entropy, heat capacity and volume of three crystals at the three levels of theory.

    python examples/predict_properties.py [--model tip-esen|tip-painn] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse

import torch
from ase.build import bulk

from tips import load_pretrained

STRUCTURES = {
    "Si": bulk("Si", "diamond", a=5.47),
    "MgO": bulk("MgO", "rocksalt", a=4.25),
    "Al": bulk("Al", "fcc", a=4.04),
}
TEMPERATURES_K = [300.0, 1000.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="tip-esen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_pretrained(args.model, device=args.device)
    relaxed = [result.atoms for result in model.relax(list(STRUCTURES.values()))]

    # G is printed relative to the UMA static energy. Above level pbe it includes the static energy of the level.
    print("      level         T [K]  G - E_UMA [meV/atom]  S [J/(K mol)]  C_P [J/(K mol)]  V [A^3/atom]")
    for level in ("pbe", "r2scan", "experimental"):
        prediction = model.predict(relaxed, temperature_K=TEMPERATURES_K, pressure_GPa=0.0, properties="all",
                                   level=level)
        G = 1e3 * prediction.gibbs_residual_eV_per_atom  # [structures, temperatures, pressures]
        S = prediction.entropy_J_per_mol_K
        C_P = prediction.heat_capacity_cp_J_per_mol_K
        V = prediction.volume_A3_per_atom
        for i, name in enumerate(STRUCTURES):
            for j, T in enumerate(TEMPERATURES_K):
                print(f"{name:5s} {level:12s} {T:6.0f} {G[i, j, 0]:21.1f} {S[i, j, 0]:14.2f} {C_P[i, j, 0]:16.2f} "
                      f"{V[i, j, 0]:13.3f}")


if __name__ == "__main__":
    main()
