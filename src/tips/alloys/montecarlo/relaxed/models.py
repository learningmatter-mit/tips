"""TIP models of a walk: variants, temperature grids, ensemble members and their Gibbs energies.

A variant is ``(model, query mode, level)``.  Query mode 3 has quantum statistics with the learned anharmonic
correction, mode 0 quantum harmonic statistics.  The level is "pbe" (the base members), "r2scan" (the r2SCAN overlays)
or "experimental" (the level's own adapter members, mode 3 only).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

T_GRID_K = (300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1050.0, 1100.0, 1150.0,
            1200.0, 1250.0, 1300.0, 1350.0, 1400.0, 1500.0, 1600.0)
WEIGHT_VARIANT = 0  # index of the sampling variant among a walk's variants
LEVELS = ("pbe", "r2scan", "experimental")
QUERY_MODE_EXPERIMENTAL = 4  # tips.model.QUERY_MODE_EXPERIMENTAL


def walk_grid(temperature_K: float) -> tuple[float, ...]:
    """T_GRID_K, with the walk temperature added if it is not on it."""

    if any(abs(t - float(temperature_K)) < 1e-6 for t in T_GRID_K):
        return T_GRID_K
    return tuple(sorted((*T_GRID_K, float(temperature_K))))


def grid_index(grid, temperature_K: float) -> int:
    """Index of ``temperature_K`` in a temperature grid."""

    hits = np.flatnonzero(np.isclose(np.asarray(grid, dtype=float), float(temperature_K)))
    if hits.size != 1:
        raise ValueError(f"{temperature_K} K is not on the temperature grid")
    return int(hits[0])


def normalize_variant(variant) -> tuple[str, int, str]:
    """A checked variant ``(model, mode, level)``."""

    trunk, mode, level = str(variant[0]), int(variant[1]), str(variant[2])
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if level == "experimental" and mode != 3:
        raise ValueError("the level 'experimental' has the quantum statistics (query mode 3) only")
    return trunk, mode, level


def variant_name(trunk: str, mode: int, level: str = "pbe") -> str:
    return f"{trunk}/mode{int(mode)}" if level == "pbe" else f"{trunk}@{level}/mode{int(mode)}"


def bundle_members(path: str | Path) -> list[Path]:
    """Member directories of a model bundle: ``<path>/adapters/*`` if present, else ``path``."""

    path = Path(path)
    adapters = path / "adapters"
    if adapters.is_dir():
        return sorted(p for p in adapters.iterdir() if p.is_dir())
    return [path]


def level_members(trunk: str, level: str, device: str = "cuda") -> list:
    """The ThermoModels that predict ``level`` for ``trunk``: a registered name or alias, or a bundle directory
    (level "pbe" only)."""

    from tips import api

    if Path(trunk).is_dir():
        if level != "pbe":
            raise ValueError("a bundle directory is evaluated at its own level ('pbe' here)")
        return [api._load_member(path, device, "auto")[0] for path in bundle_members(trunk)]
    entry = api.PRETRAINED_MODELS[trunk]
    if level == "experimental":
        if entry.experimental is None:
            raise ValueError(f"{trunk} has no experimental level")
        return list(entry.experimental.load(device, "auto")[0])
    if level == "r2scan" and not entry.overlays:
        raise ValueError(f"{trunk} has no r2scan overlays")
    paths = entry.members if level == "pbe" else entry.overlays
    return [api._load_member(path, device, "auto")[0] for path in paths]


def primary_predictor(trunk: str, device: str = "cuda"):
    """An EnsemblePredictor of the base members of ``trunk`` (its foundation, inputs and feature extraction)."""

    from tips import api

    if Path(trunk).is_dir():
        return api.load_ensemble(bundle_members(trunk), device=device, name=Path(trunk).name)
    entry = api.PRETRAINED_MODELS[trunk]
    return api.load_ensemble(list(entry.members), device=device, feature_spec=entry.feature_spec,
                             name=f"{entry.name}-base")


def encode_members(features, models: list) -> list:
    """Each member's ThermoCoefficients of the structures of ``features``, without gradients."""

    import torch

    from tips import api

    with torch.no_grad():
        return [api._encode(model, features, 131_072) for model in models]


def response_gibbs(zero_pressure_coefficients, eos_coefficients, atom_to_graph, temperature_K, pressure_GPa,
                   query_to_graph, **options):
    """The Gibbs energy per atom of every query from tips.thermo.atomwise_thermodynamic_response, without the passes
    for its temperature and pressure derivatives.  The keywords are those of ThermodynamicHead._response_arguments."""

    from tips import thermo

    rows = thermo.expand_atom_rows(zero_pressure_coefficients, eos_coefficients, atom_to_graph, temperature_K,
                                   pressure_GPa, query_to_graph, **options)
    root = rows.relaxation_root() if rows.options.thermal_relaxation == "exact" else None
    return rows.gibbs(rows.temperature, rows.pressure, root)


def evaluate_models(features, models: list, modes, temperatures_K, *, level: str = "pbe") -> np.ndarray:
    """The G residual per atom at P = 0 of every structure of ``features`` (a FeatureBatch), for every model (which
    must carry ``level``) and query mode on the temperature grid: [B, modes, members, T]."""

    import torch

    device = features.embeddings.device
    temperatures = np.asarray(temperatures_K, dtype=np.float32)
    count, n_t = len(features), temperatures.size
    temperature = torch.as_tensor(np.tile(temperatures, count), device=device)
    pressure = torch.zeros_like(temperature)
    query_to_graph = torch.repeat_interleave(torch.arange(count, device=device), n_t)
    residual = np.empty((count, len(modes), len(models), n_t))
    encoded = encode_members(features, models)
    with torch.no_grad():
        for k, (model, base) in enumerate(zip(models, encoded, strict=True)):
            for v, mode in enumerate(modes):
                if level == "experimental":
                    coef, query = base, QUERY_MODE_EXPERIMENTAL
                else:
                    coef, query = model.head.level_coefficients(base, level), int(mode)
                if level == "pbe":
                    zero_pressure, options = model.head._response_arguments(coef, query)
                    gibbs = response_gibbs(zero_pressure, coef.equation_of_state, coef.atom_to_graph, temperature,
                                           pressure, query_to_graph, **options)
                    residual[:, v, k, :] = gibbs.double().cpu().numpy().reshape(count, n_t)
                    continue
                query_mode = None if query == 0 else torch.full((count * n_t,), query, dtype=torch.long, device=device)
                output = model.evaluate(coef, temperature, pressure, query_to_graph, query_mode)
                residual[:, v, k, :] = output.gibbs_residual_eV_per_atom.double().cpu().numpy().reshape(count, n_t)
    return residual
