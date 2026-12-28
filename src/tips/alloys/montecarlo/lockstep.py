"""Walkers of one process relaxed in lockstep on one GPU (batched foundation calls).

Every walker runs in its own thread with a ``LockstepProxy`` as its evaluator.  A trial configuration goes to the
``LockstepEngine`` in the main thread and the walker waits.  The engine steps every active relaxation with one
foundation call, replaces finished structures from its queue, and evaluates the model on the finished ones in batches.
Each walker follows the Markov chain it would follow alone, to the float rounding of a batched evaluation.

    engine = LockstepEngine(TipsEvaluator(...))
    summaries = run_lockstep(engine, jobs)        # jobs: relaxed.WalkerJob list
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from .relaxed import Relaxed, RelaxSettings, finish_structures, run_walker
from .relaxed.evaluator import BULK_MODULUS_EV_A3, POLISH_ITERATIONS, POLISH_PRESSURE_EV_A3


class _Stored(Calculator):
    """A calculator that returns the batched evaluation of the current geometry (energy, forces, Voigt stress)."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012

    def store(self, atoms: Atoms, evaluation) -> None:
        energy, forces, stress = evaluation
        self.atoms = atoms.copy()
        self.results = {"energy": energy, "free_energy": energy, "forces": forces, "stress": stress}

    def calculate(self, atoms=None, properties=None, system_changes=None):
        raise RuntimeError("the geometry changed without a batched evaluation")


class LockstepRelaxation:
    """The relaxation of one structure (TipsEvaluator.relax: FIRE on atoms and cell, then polish_volume's secant on
    P(V)), advanced one evaluation at a time."""

    def __init__(self, atoms: Atoms, settings: RelaxSettings, max_steps: int) -> None:
        from ase.filters import FrechetCellFilter
        from ase.optimize import FIRE

        self.atoms = atoms.copy()
        self.calculator = _Stored()
        self.atoms.calc = self.calculator
        self.optimizer = FIRE(FrechetCellFilter(self.atoms), logfile=None)
        self.optimizer.fmax = float(settings.fmax_eV_per_A)
        self.optimizer.max_steps = self.optimizer.nsteps + int(max_steps)
        self.phase = "fire"
        self.converged = False
        self.fire_steps = 0
        self.calls = 0  # force calls of the polish
        self.iterations = 0
        self.v0 = self.p0 = self.v1 = 0.0
        self.started = time.perf_counter()

    def _pressure(self) -> float:
        return float(-np.trace(self.atoms.get_stress(voigt=False)) / 3.0)

    def _scale_to(self, volume: float) -> None:
        self.atoms.set_cell(self.atoms.cell.array * (volume / self.atoms.get_volume()) ** (1.0 / 3.0),
                            scale_atoms=True)

    def advance(self, evaluation) -> bool:
        """Take the evaluation of the current geometry; True when the structure is finished."""

        self.calculator.store(self.atoms, evaluation)
        if self.phase == "fire":
            optimizer = self.optimizer
            self.converged = bool(optimizer.gradient_converged(optimizer.optimizable.get_gradient()))
            if not self.converged and optimizer.nsteps < optimizer.max_steps:
                optimizer.step()
                optimizer.nsteps += 1
                return False
            self.fire_steps = int(optimizer.get_number_of_steps())
            self.v0, self.p0 = self.atoms.get_volume(), self._pressure()
            self.calls = 1
            if abs(self.p0) < POLISH_PRESSURE_EV_A3:
                return True
            self.v1 = self.v0 * (1.0 + self.p0 / BULK_MODULUS_EV_A3)
            self.phase = "polish"
            self._scale_to(self.v1)
            return False
        p1 = self._pressure()
        self.calls += 1
        self.iterations += 1
        if abs(p1) < POLISH_PRESSURE_EV_A3 or p1 == self.p0 or self.iterations >= POLISH_ITERATIONS:
            return True
        self.v0, self.p0, self.v1 = self.v1, p1, self.v1 - p1 * (self.v1 - self.v0) / (p1 - self.p0)
        self._scale_to(self.v1)
        return False

    def result(self) -> Relaxed:
        forces = self.atoms.get_forces()
        energy = float(self.atoms.get_potential_energy())
        relaxed = self.atoms.copy()
        relaxed.calc = None
        return Relaxed(relaxed, energy, self.fire_steps + self.calls, self.converged, float(np.linalg.norm(forces, axis=1).max()),
                       time.perf_counter() - self.started)


@dataclass
class _Request:
    atoms: Atoms
    settings: RelaxSettings
    max_steps: int
    event: threading.Event = field(default_factory=threading.Event)
    relaxation: LockstepRelaxation | None = None
    relaxed: Relaxed | None = None
    result: tuple | None = None
    error: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        """Report an error to the waiting walker."""

        self.error = error
        self.event.set()


def _evaluate_in_parts(evaluate, structures: list[Atoms]) -> list:
    """``evaluate(structures)``, halving the batch on a GPU out-of-memory error."""

    import torch

    try:
        return evaluate(structures)
    except torch.OutOfMemoryError:
        if len(structures) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(structures) // 2
    return _evaluate_in_parts(evaluate, structures[:half]) + _evaluate_in_parts(evaluate, structures[half:])


class LockstepEngine:
    """The batched relaxations and evaluations of every walker thread of the process.

    ``max_atoms`` and ``max_structures`` bound one foundation call.  The model evaluates the finished structures when
    they are at least ``finish_fraction`` of the requests in flight, or when nothing else is active."""

    def __init__(self, evaluator, *, max_atoms: int = 12_000, max_structures: int = 256,
                 finish_fraction: float = 0.25) -> None:
        self.evaluator = evaluator
        self.foundation = evaluator.primary.foundation
        self.max_atoms = int(max_atoms)
        self.max_structures = int(max_structures)
        self.finish_fraction = float(finish_fraction)
        self.requests: queue.SimpleQueue = queue.SimpleQueue()
        self.stats = {"foundation_calls": 0, "structure_evaluations": 0, "finish_calls": 0, "finished": 0,
                      "seconds_foundation": 0.0, "seconds_finish": 0.0, "seconds_fire": 0.0}

    def submit(self, request: _Request):
        self.requests.put(request)
        request.event.wait()
        if request.error is not None:
            raise RuntimeError("lockstep evaluation failed") from request.error
        return request.relaxed, request.result

    def _finish(self, ready: list[_Request]) -> None:
        start = time.perf_counter()
        try:
            done = finish_structures(self.evaluator, [r.relaxed.atoms for r in ready])
            for request, value in zip(ready, done, strict=True):
                request.result = value
        except Exception as error:  # noqa: BLE001 - every request of the batch fails with it
            for request in ready:
                request.error = error
        self.stats["finish_calls"] += 1
        self.stats["finished"] += len(ready)
        self.stats["seconds_finish"] += time.perf_counter() - start
        for request in ready:
            request.event.set()

    def _receive(self, idle: bool) -> list[_Request]:
        """The new requests (waiting 0.2 s for one if ``idle``)."""

        out = []
        try:
            out.append(self.requests.get(timeout=0.2) if idle else self.requests.get_nowait())
            while True:
                out.append(self.requests.get_nowait())
        except queue.Empty:
            return out

    def _admit(self, pending: deque[_Request], active: list[_Request]) -> None:
        """Move pending requests into ``active`` as far as the limits of a foundation call allow."""

        atoms_in = sum(len(r.relaxation.atoms) for r in active)
        while pending and len(active) < self.max_structures and (
                not active or atoms_in + len(pending[0].atoms) <= self.max_atoms):
            request = pending.popleft()
            try:
                request.relaxation = LockstepRelaxation(request.atoms, request.settings, request.max_steps)
            except Exception as error:  # noqa: BLE001 - reported to the waiting walker
                request.fail(error)
                continue
            atoms_in += len(request.atoms)
            active.append(request)

    def _advance(self, active: list[_Request]) -> tuple[list[_Request], list[_Request]]:
        """One foundation call and one step of every active relaxation: (still active, relaxed)."""

        start = time.perf_counter()
        try:
            evaluations = _evaluate_in_parts(self.foundation.evaluate, [r.relaxation.atoms for r in active])
        except Exception as error:  # noqa: BLE001 - reported to the waiting walkers
            for request in active:
                request.fail(error)
            active, evaluations = [], []
        self.stats["foundation_calls"] += 1
        self.stats["structure_evaluations"] += len(evaluations)
        self.stats["seconds_foundation"] += time.perf_counter() - start
        start = time.perf_counter()
        remaining, ready = [], []
        for request, evaluation in zip(active, evaluations, strict=True):
            try:
                if request.relaxation.advance(evaluation):
                    request.relaxed = request.relaxation.result()
                    request.relaxation = None
                    ready.append(request)
                else:
                    remaining.append(request)
            except Exception as error:  # noqa: BLE001 - reported to the waiting walker
                request.fail(error)
        self.stats["seconds_fire"] += time.perf_counter() - start
        return remaining, ready

    def serve(self, alive) -> None:
        """Run until ``alive()`` (any walker thread running) is False and no request is left."""

        pending: deque[_Request] = deque()
        active: list[_Request] = []
        ready: list[_Request] = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="logm result may be inaccurate", category=RuntimeWarning)
            while True:
                idle = not (pending or active or ready)
                pending.extend(self._receive(idle))
                if idle and not pending:
                    if not alive():
                        return
                    continue
                self._admit(pending, active)
                if active:
                    active, relaxed = self._advance(active)
                    ready += relaxed
                in_flight = len(active) + len(ready) + len(pending)
                if ready and (not active or len(ready) >= max(1, self.finish_fraction * in_flight)):
                    self._finish(ready)
                    ready = []


class LockstepProxy:
    """The evaluator a walker thread sees: the shared TipsEvaluator with batched relaxations."""

    def __init__(self, engine: LockstepEngine) -> None:
        self.engine = engine
        self.inner = engine.evaluator

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def relax_and_finish(self, atoms: Atoms, settings: RelaxSettings, max_steps: int):
        return self.engine.submit(_Request(atoms, settings, int(max_steps)))


def run_lockstep(engine: LockstepEngine, jobs: list, log_for=None) -> list[dict]:
    """Run ``jobs`` (relaxed.WalkerJob), one thread each, all relaxed and evaluated by ``engine``; returns their
    summaries (a failed walker: {"walker", "run_dir", "error"}).  ``log_for(job)`` gives a walker's log function."""

    proxy = LockstepProxy(engine)
    results: list = [None] * len(jobs)

    def work(index: int, job) -> None:
        log = log_for(job) if log_for is not None else print
        try:
            log(f"start walker {job.walker} ({job.chain}, window {list(job.window)}) [lockstep]")
            results[index] = run_walker(job, evaluator=proxy, log=log)
            log(f"done {results[index]}")
        except BaseException as error:  # noqa: BLE001 - recorded, the other walkers go on
            log("FAILED " + repr(error) + "\n" + traceback.format_exc())
            results[index] = {"walker": job.walker, "run_dir": job.run_dir, "error": repr(error)}

    threads = [threading.Thread(target=work, args=(k, job), daemon=True, name=f"walker-{job.walker}")
               for k, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    engine.serve(lambda: any(thread.is_alive() for thread in threads))
    for thread in threads:
        thread.join()
    return results
