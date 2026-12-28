"""Thermodynamics of crystals from a structure: G, S, V, C_P, bulk modulus and thermal expansion at T and P.

    from tips import load_pretrained
    model = load_pretrained(device="cuda")
    relaxed = model.relax(atoms).atoms                 # an ase.Atoms object
    prediction = model.predict(relaxed, temperature_K=[300, 1000], properties="all")
    prediction.gibbs_free_energy_eV_per_atom           # [structures, temperatures, pressures]

See ``help(tips.load_pretrained)``, ``help(tips.EnsemblePredictor.predict)`` and ``help(tips.EnsemblePrediction)``.
"""

from .api import (
    AtomwisePrediction,
    EnsemblePrediction,
    EnsemblePredictor,
    EquilibriumPoint,
    PhaseCalibration,
    RelaxationResult,
    ThermoPrediction,
    ThermoPredictor,
    calibrate_phase_offsets,
    load_ensemble,
    load_model,
    load_pretrained,
)

__version__ = "0.1.0"

__all__ = [
    "AtomwisePrediction",
    "EnsemblePrediction",
    "EnsemblePredictor",
    "EquilibriumPoint",
    "PhaseCalibration",
    "RelaxationResult",
    "ThermoPrediction",
    "ThermoPredictor",
    "calibrate_phase_offsets",
    "load_ensemble",
    "load_model",
    "load_pretrained",
]
