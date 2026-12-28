"""One walker of a run: its job, start, checkpoints and main loop."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..estimator import KB_EV_PER_K
from ..lattice import fcc_cubic_cell, neighbor_table
from ..sampler import FlatHistogramWalker, WalkerSettings, ideal_prior
from .evaluator import (
    ConfigEntry,
    RelaxedBackend,
    RelaxSettings,
    TipsEvaluator,
    evaluate_configuration,
    weight_energy,
)
from .models import grid_index
from .store import RunStore, atomic_write

CHECKPOINT_STEPS = 50
REFRESH_INTERVAL = 50  # steps between bias refreshes


@dataclass
class WalkerJob:
    run_dir: str
    walker: int
    chain: str  # "A" (started from pure A, occupation 0) or "B" (from pure B, occupation 1)
    window: tuple[int, int]
    temperature_K: float
    weight: str  # "tips" or "static" (evaluator.weight_energy)
    steps: int
    seed: int
    repeat: tuple[int, int, int]
    relax: RelaxSettings
    swap_fraction: float
    lattice_guess_A: tuple[float, float]
    species: tuple[str, str]  # occupation 0 and 1 (n counts the second)
    variants: tuple  # the first is the "tips" sampling weight
    temperatures_K: tuple


def _pure_references(job: WalkerJob, evaluator) -> dict:
    """The relaxed pure cells of both species: {element: weight energy, static energy, volume, steps, atoms}."""

    t_index = grid_index(job.temperatures_K, job.temperature_K)
    out = {}
    for s, element in enumerate(job.species):
        cell = fcc_cubic_cell(job.repeat, a=job.lattice_guess_A[s], symbol=element)
        entry = evaluate_configuration(evaluator, cell, np.full(len(cell), s, dtype=np.int8), 0, -1, job.relax,
                                       max_steps=job.relax.start_max_steps)
        out[element] = {
            "G_weight_eV": weight_energy(entry.static_eV, entry.residual, len(cell), job.weight, t_index),
            "static_eV": entry.static_eV,
            "volume_A3": float(entry.atoms.get_volume()),
            "relax_steps": entry.relaxed.steps,
            "atoms": entry.atoms,
        }
    return out


def _start_configuration(job: WalkerJob, evaluator, references: dict) -> ConfigEntry:
    """A random configuration at the window's low end in the relaxed pure A cell (chain "A") or at its high end in the
    pure B cell (chain "B")."""

    added = 1 if job.chain == "A" else 0
    atoms = references[job.species[1 - added]]["atoms"].copy()
    n_sites = len(atoms)
    lo, hi = job.window
    occupation = np.full(n_sites, 1 - added, dtype=np.int8)
    changes = lo if added == 1 else n_sites - hi
    occupation[np.random.default_rng(job.seed).choice(n_sites, size=changes, replace=False)] = added
    atoms.set_chemical_symbols([job.species[s] for s in occupation])
    return evaluate_configuration(evaluator, atoms, occupation, 0, -1, job.relax,
                                  max_steps=job.relax.start_max_steps)


def _start_or_resume(job: WalkerJob, evaluator, store: RunStore, state_path: Path) -> tuple:
    """(walker, pure references), from the checkpoint if there is one."""

    settings = WalkerSettings(temperature_K=job.temperature_K, window=tuple(job.window),
                              swap_fraction=job.swap_fraction, refresh_interval=REFRESH_INTERVAL)

    def walker(start: ConfigEntry, prior) -> FlatHistogramWalker:
        backend = RelaxedBackend(evaluator, start, temperature_K=job.temperature_K, weight=job.weight,
                                 relax=job.relax)
        return FlatHistogramWalker(backend, settings, prior=prior, seed=job.seed, recorder=store)

    if state_path.exists():
        with open(state_path, "rb") as handle:
            state = pickle.load(handle)
        store.restore(state["store"])
        resumed = walker(state["current"], state["prior"])
        resumed.load_state_dict(state["walker"])
        return resumed, state["references"]
    references = _pure_references(job, evaluator)
    start = _start_configuration(job, evaluator, references)
    store.add_config(start)
    g_first, g_second = (references[element]["G_weight_eV"] for element in job.species)
    n_sites = len(start.atoms)
    beta = 1.0 / (KB_EV_PER_K * job.temperature_K)
    fresh = walker(start, ideal_prior(n_sites, tuple(job.window), slope=beta * (g_second - g_first) / n_sites))
    store.visit(fresh)
    return fresh, references


def run_walker(job: WalkerJob, evaluator: TipsEvaluator | None = None, log=print) -> dict:
    """Run (or resume) one walker; returns a summary."""

    directory = Path(job.run_dir) / f"w{job.walker:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "job.json").write_text(json.dumps(asdict(job), indent=1))
    evaluator = evaluator or TipsEvaluator(variants=tuple(tuple(v) for v in job.variants),
                                           species=tuple(job.species), temperatures_K=tuple(job.temperatures_K))
    grid = np.asarray(evaluator.temperatures, dtype=float)
    if grid.size != len(job.temperatures_K) or not np.allclose(grid, np.asarray(job.temperatures_K, dtype=float)):
        raise ValueError("the evaluator's temperature grid is not the run's (run.json temperatures_K)")
    store = RunStore(directory, id_base=job.walker * 10_000_000, table=neighbor_table(fcc_cubic_cell(job.repeat)))
    state_path = directory / "state.pkl"
    started = time.time()
    resumed = state_path.exists()
    walker, references = _start_or_resume(job, evaluator, store, state_path)
    stats = walker.stats
    if resumed:
        log(f"resumed at step {stats.steps}")
    written = {element: {k: v for k, v in values.items() if k != "atoms"} for element, values in references.items()}
    (directory / "references.json").write_text(json.dumps(written, indent=1))

    def checkpoint() -> None:
        store.flush()
        state = {"store": store.state(), "current": walker.backend.current, "walker": walker.state_dict(),
                 "prior": walker.prior + 0.0, "references": references}
        atomic_write(state_path, lambda handle: pickle.dump(state, handle))

    last_log = time.time()
    while stats.steps < job.steps:
        walker.step()
        if stats.steps % CHECKPOINT_STEPS == 0 or stats.steps >= job.steps:
            checkpoint()
        if time.time() - last_log > 300:
            log(f"step {stats.steps} n {walker.n} flips {stats.flips_accepted}/{stats.flips_proposed} "
                f"swaps {stats.swaps_accepted}/{stats.swaps_proposed} crossings "
                f"{stats.window_crossings} {(time.time() - started) / max(stats.steps, 1):.2f} s/step")
            last_log = time.time()
    checkpoint()
    summary = {
        "walker": job.walker, "steps": stats.steps, "flips": [stats.flips_accepted, stats.flips_proposed],
        "swaps": [stats.swaps_accepted, stats.swaps_proposed], "crossings": stats.window_crossings,
        "visits": stats.visits.tolist(), "seconds": time.time() - started,
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
