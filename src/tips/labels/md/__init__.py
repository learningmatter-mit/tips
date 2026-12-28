"""Molecular-dynamics free-energy labels: Frenkel-Ladd with microUMA, then a switch to UMA.

The classical anharmonic Gibbs free energy of a crystal at (T, P) is ``G = G(microUMA) + dG``.
:mod:`tips.labels.md.campaign` computes G(microUMA): it relaxes the crystal at fixed symmetry,
equilibrates it in NPT, and switches it reversibly to an Einstein crystal in LAMMPS.
:mod:`tips.labels.md.alchemy_prepare` and :mod:`tips.labels.md.free_energy` compute dG by switching
from microUMA to UMA in NPT. :mod:`tips.labels.md.assemble` writes one record per state.

The command line is ``python -m tips.labels.md``. See docs/labels_md.md.
"""
