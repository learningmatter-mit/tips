"""Quasi-harmonic free-energy labels: from a crystal structure to phonon thermodynamics at a grid of volumes.

For one material the engine relaxes the structure with UMA (``uma-s-1p1``, OMat task) at zero pressure and at fixed
volumes from 0.68 to 1.19 times the relaxed volume, keeps the volumes that stay connected to the relaxed structure,
computes harmonic phonons with Phonopy, and classifies every volume. A local Vinet equation of state then gives G, V,
B, S, C_P and alpha in quantum (qh) and classical (ch) harmonic statistics (:mod:`.eos`).

Entry points: :func:`tips.labels.qha.engine.run_material` and ``python -m tips.labels.qha`` (:mod:`.cli`).
Requires the ``labels`` extra (phonopy, phonors, pymatgen).
"""

from tips.labels.qha.protocol import DEFAULT_PROTOCOL, load_floors, load_protocol

__all__ = ["DEFAULT_PROTOCOL", "load_floors", "load_protocol"]
