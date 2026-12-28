"""UMA relaxation and TIP evaluation of configurations, and the walker backend built on them."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from ..sampler import Proposal
from .models import (
    WEIGHT_VARIANT,
    evaluate_models,
    grid_index,
    level_members,
    normalize_variant,
    primary_predictor,
)

# the volume polish after FIRE stops at |P| below the first value
POLISH_PRESSURE_EV_A3, BULK_MODULUS_EV_A3, POLISH_ITERATIONS = 3e-5, 1.0, 8


@dataclass(frozen=True)
class RelaxSettings:
    fmax_eV_per_A: float = 0.05
    max_steps: int = 100
    start_max_steps: int = 300  # the walker's first configuration


@dataclass
class Relaxed:
    atoms: Atoms
    energy_eV: float
    steps: int  # FIRE steps plus the force calls of the polish
    converged: bool
    fmax: float
    seconds: float


@dataclass
class Evaluation:
    static_eV: np.ndarray  # [B] UMA energy per cell
    residual: np.ndarray  # [B, variants, members, T] G residual per atom (eV)
    seconds: float


@dataclass
class ConfigEntry:
    """A relaxed and evaluated configuration."""

    atoms: Atoms
    occupation: np.ndarray
    relaxed: Relaxed
    static_eV: float
    residual: np.ndarray  # [variants, members, T] G residual per atom (eV)
    seconds_eval: float
    kind: int  # 0 start, 1 flip, 2 swap
    parent_id: int
    config_id: int = -1


@dataclass
class Finished:
    """The model evaluation of one relaxed structure."""

    static_eV: float
    residual: np.ndarray  # [variants, members, T]
    seconds_eval: float


def polish_volume(atoms: Atoms) -> int:
    """Scale the cell and positions homothetically until |P| = |tr(stress)| / 3 is below POLISH_PRESSURE_EV_A3 (secant
    on P(V)); returns the number of force calls."""

    def pressure() -> float:
        return float(-np.trace(atoms.get_stress(voigt=False)) / 3.0)

    v0, p0 = atoms.get_volume(), pressure()
    calls = 1
    if abs(p0) < POLISH_PRESSURE_EV_A3:
        return calls
    v1 = v0 * (1.0 + p0 / BULK_MODULUS_EV_A3)
    for _ in range(POLISH_ITERATIONS):
        atoms.set_cell(atoms.cell.array * (v1 / atoms.get_volume()) ** (1.0 / 3.0), scale_atoms=True)
        p1 = pressure()
        calls += 1
        if abs(p1) < POLISH_PRESSURE_EV_A3 or p1 == p0:
            break
        v0, p0, v1 = v1, p1, v1 - p1 * (v1 - v0) / (p1 - p0)
    return calls


class TipsEvaluator:
    """UMA relaxations and model evaluations in one process (one GPU).

    ``models`` maps the ``(model, level)`` of every variant to its members.  The foundation and the model inputs are
    those of the first variant's model."""

    def __init__(self, *, variants, temperatures_K, species, device: str = "cuda") -> None:
        self.species = tuple(species)
        self.variants = tuple(normalize_variant(v) for v in variants)
        self.temperatures = np.asarray(temperatures_K, dtype=np.float32)
        first = self.variants[0][0]
        self.primary = primary_predictor(first, device=device)
        self.calculator = self.primary.foundation.calculator()
        self.models: dict[tuple[str, str], list] = {}
        for trunk, _, level in self.variants:
            key = (trunk, level)
            if key not in self.models:
                base = key == (first, "pbe")
                self.models[key] = list(self.primary.models) if base else level_members(trunk, level, device)
                for model in self.models[key]:
                    self.primary.feature_spec.check(model.config)

    def relax(self, atoms: Atoms, *, fmax: float, max_steps: int) -> Relaxed:
        """FIRE on atoms and cell (FrechetCellFilter, zero pressure, no symmetry constraint), then polish_volume."""

        from ase.filters import FrechetCellFilter
        from ase.optimize import FIRE

        start = time.perf_counter()
        relaxed = atoms.copy()
        relaxed.calc = self.calculator
        optimizer = FIRE(FrechetCellFilter(relaxed), logfile=None)
        converged = bool(optimizer.run(fmax=float(fmax), steps=int(max_steps)))
        steps = int(optimizer.get_number_of_steps()) + polish_volume(relaxed)
        forces = relaxed.get_forces()
        energy = float(relaxed.get_potential_energy())
        relaxed.calc = None
        return Relaxed(relaxed, energy, steps, converged,
                       float(np.linalg.norm(forces, axis=1).max()), time.perf_counter() - start)

    def evaluate(self, structures: list[Atoms]) -> Evaluation:
        """G residuals of relaxed structures for every variant (one batch)."""

        start = time.perf_counter()
        features = self.primary.features(structures)
        count = len(features)
        sizes = {len(models) for models in self.models.values()}
        if len(sizes) != 1:
            raise ValueError("variants with different ensemble sizes")
        residual = np.empty((count, len(self.variants), sizes.pop(), self.temperatures.size))
        for (trunk, level), models in self.models.items():
            picks = [v for v, (t, _, lv) in enumerate(self.variants) if (t, lv) == (trunk, level)]
            modes = [self.variants[v][1] for v in picks]
            residual[:, picks] = evaluate_models(features, models, modes, self.temperatures, level=level)
        static = features.static_energy_eV.double().cpu().numpy()
        return Evaluation(static, residual, time.perf_counter() - start)


def weight_energy(static_eV: float, residual: np.ndarray, n_atoms: int, weight: str, t_index: int) -> float:
    """The sampling free energy (eV per cell) of a configuration at grid index ``t_index``: E_UMA for ``"static"``,
    E_UMA + N <g> of the first variant's ensemble mean for ``"tips"``."""

    if weight == "static":
        return float(static_eV)
    if weight == "tips":
        return float(static_eV + n_atoms * residual[WEIGHT_VARIANT, :, t_index].mean())
    raise ValueError(f"unknown weight {weight!r}")


def finish_structures(evaluator: TipsEvaluator, structures: list[Atoms]) -> list[Finished]:
    """The model evaluation of a batch of relaxed structures."""

    evaluation = evaluator.evaluate(structures)
    count = len(structures)
    return [Finished(float(evaluation.static_eV[i]), evaluation.residual[i], evaluation.seconds / count)
            for i in range(count)]


def evaluate_configuration(evaluator, atoms: Atoms, occupation: np.ndarray, kind: int, parent_id: int,
                           relax: RelaxSettings, *, max_steps: int | None = None) -> ConfigEntry:
    """Relax ``atoms`` and evaluate it with the model."""

    max_steps = int(max_steps or relax.max_steps)
    if hasattr(evaluator, "relax_and_finish"):  # lockstep: batched with the other walkers of the process
        relaxed, done = evaluator.relax_and_finish(atoms, relax, max_steps)
    else:
        relaxed = evaluator.relax(atoms, fmax=relax.fmax_eV_per_A, max_steps=max_steps)
        done = finish_structures(evaluator, [relaxed.atoms])[0]
    return ConfigEntry(relaxed.atoms, np.asarray(occupation, dtype=np.int8).copy(), relaxed, done.static_eV,
                       done.residual, done.seconds_eval, kind, parent_id)


class RelaxedBackend:
    """Walker backend whose configurations are relaxed and evaluated with the model."""

    def __init__(self, evaluator: TipsEvaluator, start: ConfigEntry, *, temperature_K: float,
                 weight: str, relax: RelaxSettings) -> None:
        self.evaluator = evaluator
        self.relax_settings = relax
        self.t_index = grid_index(evaluator.temperatures, float(temperature_K))
        self.weight = weight
        self.n_sites = len(start.atoms)
        self._set_current(start)

    def _set_current(self, entry: ConfigEntry) -> None:
        self.current = entry
        self.occupation = entry.occupation.copy()
        self.current_G = self._weight(entry)

    def _weight(self, entry: ConfigEntry) -> float:
        return weight_energy(entry.static_eV, entry.residual, self.n_sites, self.weight, self.t_index)

    def _trial(self, sites: tuple[int, ...], kind: int) -> Proposal:
        occupation = self.occupation.copy()
        for site in sites:
            occupation[site] = 1 - occupation[site]
        atoms = self.current.atoms.copy()
        atoms.set_chemical_symbols([self.evaluator.species[s] for s in occupation])
        entry = evaluate_configuration(self.evaluator, atoms, occupation, kind, self.current.config_id,
                                       self.relax_settings)
        return Proposal("flip" if kind == 1 else "swap", sites, self._weight(entry) - self.current_G, entry)

    def propose_flip(self, site: int) -> Proposal:
        return self._trial((site,), 1)

    def propose_swap(self, i: int, j: int) -> Proposal:
        return self._trial((i, j), 2)

    def accept(self, proposal: Proposal) -> None:
        self._set_current(proposal.payload)
