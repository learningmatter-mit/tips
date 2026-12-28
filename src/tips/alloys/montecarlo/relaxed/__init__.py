"""Relaxed-cell free energies for the walk (UMA relaxation, TIP's G) and the run storage.

Every proposed configuration is relaxed with the model's foundation (UMA) from the current relaxed geometry: FIRE on
the atoms and the cell (FrechetCellFilter, zero pressure, no symmetry constraint), then a homothetic scaling to
|P| < 3e-5 eV/A^3 (0.005 GPa), because TIP's G depends on the input volume to first order and FIRE leaves residual
stresses up to fmax N / V.  The free energy of a configuration is G(sigma; T) = E_UMA + N g(T) at P = 0, with g the G
residual per atom of the ensemble mean.  One model call gives every temperature of the grid.

``models`` holds the variants and their evaluation, ``evaluator`` the relaxation and the walker backend, ``walker``
one walker's run and ``store`` the files (the format is in its docstring).
"""

from .evaluator import (
    ConfigEntry,
    Evaluation,
    Finished,
    Relaxed,
    RelaxedBackend,
    RelaxSettings,
    TipsEvaluator,
    evaluate_configuration,
    finish_structures,
    polish_volume,
    weight_energy,
)
from .models import (
    T_GRID_K,
    bundle_members,
    encode_members,
    evaluate_models,
    grid_index,
    level_members,
    normalize_variant,
    primary_predictor,
    response_gibbs,
    variant_name,
    walk_grid,
)
from .store import RunData, RunStore, load_run
from .walker import WalkerJob, run_walker

__all__ = [
    "T_GRID_K",
    "ConfigEntry",
    "Evaluation",
    "Finished",
    "RelaxSettings",
    "Relaxed",
    "RelaxedBackend",
    "RunData",
    "RunStore",
    "TipsEvaluator",
    "WalkerJob",
    "bundle_members",
    "encode_members",
    "evaluate_configuration",
    "evaluate_models",
    "finish_structures",
    "grid_index",
    "level_members",
    "load_run",
    "normalize_variant",
    "polish_volume",
    "primary_predictor",
    "response_gibbs",
    "run_walker",
    "variant_name",
    "walk_grid",
    "weight_energy",
]
