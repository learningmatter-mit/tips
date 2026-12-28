"""Relaxed-cell walks of a binary fcc alloy (Au-Pt by default) with TIP (or static UMA) weights.

    python -m tips.alloys.montecarlo.run_relaxed plan --out RUN_DIR --temperature 1000 --weight tips --steps 2500
    python -m tips.alloys.montecarlo.run_relaxed walk --run RUN_DIR --walkers 0 1 2 3 4 5 6 7
    python -m tips.alloys.montecarlo.run_relaxed walk --lockstep --run RUN_A RUN_B [--walkers ...]

``plan`` writes ``run.json`` with two chains of window walkers: chain A (walkers 0..W-1) starts at the low end of every
window from the pure first species, chain B (W..2W-1) at the high end from the pure second species.  ``walk`` runs the
listed walkers, one process each on the visible GPU, and resumes from their checkpoints.  ``relaxed.load_run`` reads a
run and ``estimator.estimate`` gives F(n) and the binodal from it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
import traceback
import zlib
from dataclasses import asdict
from pathlib import Path

from .lockstep import LockstepEngine, run_lockstep
from .relaxed import (
    RelaxSettings,
    TipsEvaluator,
    WalkerJob,
    run_walker,
    walk_grid,
)
from .sampler import windows_for


def plan(args) -> None:
    from tips.api import DEFAULT_PRETRAINED

    n_sites = 4 * math.prod(args.repeat)
    windows = windows_for(n_sites, args.width, args.overlap)
    relax = RelaxSettings(fmax_eV_per_A=args.fmax, max_steps=args.max_steps)
    walkers = [{"walker": k, "chain": chain, "window": list(window)}
               for k, (chain, window) in enumerate(itertools.product("AB", windows))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "run_name": out.name, "n_sites": n_sites, "repeat": list(args.repeat), "temperature_K": args.temperature,
        "weight": args.weight, "steps": args.steps, "windows": windows, "walkers": walkers, "relax": asdict(relax),
        "swap_fraction": args.swap_fraction, "variants": [[args.trunk or DEFAULT_PRETRAINED, args.mode, args.level]],
        "temperatures_K": walk_grid(args.temperature), "species": args.species,
        "lattice_guess_A": args.lattice_guess}, indent=1))
    print(json.dumps({"run": args.out, "walkers": len(walkers), "windows": windows}))


def walker_job(run_dir: str, walker: int):
    """The relaxed.WalkerJob of a walker of a planned run."""

    meta = json.loads((Path(run_dir) / "run.json").read_text())
    spec = meta["walkers"][walker]
    seed = zlib.crc32(f"{meta['run_name']}/{walker}".encode()) & 0x7FFFFFFF
    return WalkerJob(
        run_dir=run_dir, walker=walker, chain=spec["chain"],
        window=tuple(spec["window"]), temperature_K=float(meta["temperature_K"]),
        weight=meta["weight"], steps=int(meta["steps"]), seed=seed,
        repeat=tuple(meta["repeat"]), relax=RelaxSettings(**meta["relax"]),
        swap_fraction=float(meta["swap_fraction"]), variants=tuple(tuple(v) for v in meta["variants"]),
        species=tuple(meta["species"]), lattice_guess_A=tuple(meta["lattice_guess_A"]),
        temperatures_K=tuple(float(t) for t in meta["temperatures_K"]),
    )


def _open_log(run_dir: str, walker: int) -> tuple:
    """The walker's log file and a function that appends a time-stamped line to it."""

    path = Path(run_dir) / f"w{walker:03d}" / "log.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a", buffering=1)  # noqa: SIM115

    def log(message: str) -> None:
        handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")

    return handle, log


def _walker_process(run_dir: str, walker: int) -> None:
    import torch

    torch.set_num_threads(2)
    job = walker_job(run_dir, walker)
    handle, log = _open_log(run_dir, walker)
    with handle:
        log(f"start walker {walker} ({job.chain}, window {list(job.window)})")
        try:
            log(f"done {json.dumps(run_walker(job, log=log))}")
        except Exception as error:
            log("FAILED " + repr(error) + "\n" + traceback.format_exc())
            raise


def walk_lockstep(args) -> None:
    import torch

    torch.set_num_threads(int(args.threads))
    jobs = []
    for run in args.run:
        meta = json.loads((Path(run) / "run.json").read_text())
        walkers = args.walkers if args.walkers else range(len(meta["walkers"]))
        jobs += [walker_job(run, int(w)) for w in walkers]
    variants = {tuple(tuple(v) for v in job.variants) for job in jobs}
    species = {tuple(job.species) for job in jobs}
    grids = {tuple(job.temperatures_K) for job in jobs}
    if len(variants) != 1 or len(species) != 1 or len(grids) != 1:
        raise ValueError("lockstep runs must share their variants, species and temperature grid")
    evaluator = TipsEvaluator(variants=variants.pop(), species=species.pop(), temperatures_K=grids.pop())
    engine = LockstepEngine(evaluator, max_atoms=args.max_atoms, max_structures=args.max_structures,
                            finish_fraction=args.finish_fraction)
    logs = {(job.run_dir, job.walker): _open_log(job.run_dir, job.walker) for job in jobs}
    started = time.time()
    results = run_lockstep(engine, jobs, lambda job: logs[job.run_dir, job.walker][1])
    for handle, _ in logs.values():
        handle.close()
    failed = [r for r in results if r is None or "error" in r]
    stats = dict(engine.stats, seconds=time.time() - started, walkers=len(jobs), failed=len(failed))
    for run in args.run:
        path = Path(run) / "lockstep_stats.jsonl"
        with open(path, "a") as handle:
            handle.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": args.run, **stats}) + "\n")
    print(json.dumps({"runs": args.run, **stats}))
    sys.exit(1 if failed else 0)


def walk(args) -> None:
    if len(args.run) != 1 or not args.walkers:
        raise SystemExit("walk without --lockstep takes one --run and its --walkers")
    run = args.run[0]
    processes = []
    context = mp.get_context("spawn")
    for walker in args.walkers:
        process = context.Process(target=_walker_process, args=(run, int(walker)))
        process.start()
        processes.append(process)
        time.sleep(2.0)  # stagger the model loading
    failed = 0
    for process in processes:
        process.join()
        failed += process.exitcode != 0
    print(json.dumps({"run": run, "walkers": args.walkers, "failed": failed}))
    sys.exit(1 if failed else 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--weight", choices=("tips", "static"), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--repeat", type=int, nargs=3, default=(3, 3, 3))
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--overlap", type=int, default=3)
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--trunk", default=None,
                   help="model of the tips weight: a registered name or alias (default tips.api.DEFAULT_PRETRAINED) "
                        "or a bundle directory")
    p.add_argument("--mode", type=int, default=3, help="its query mode")
    p.add_argument("--level", default="pbe", choices=("pbe", "r2scan", "experimental"),
                   help="its level (default pbe: the base members)")
    p.add_argument("--swap-fraction", type=float, default=0.5)
    p.add_argument("--species", nargs=2, default=("Au", "Pt"),
                   help="the elements of occupation 0 and 1 (n counts the second)")
    p.add_argument("--lattice-guess", type=float, nargs=2, default=(4.17, 3.97),
                   help="starting fcc lattice parameters of the two pure cells (A)")
    w = sub.add_parser("walk")
    w.add_argument("--run", nargs="+", required=True)
    w.add_argument("--walkers", type=int, nargs="*", default=None)
    w.add_argument("--lockstep", action="store_true",
                   help="all listed walkers of all listed runs in one process, relaxed in lockstep")
    w.add_argument("--max-atoms", type=int, default=12_000, help="lockstep: atoms per foundation call")
    w.add_argument("--max-structures", type=int, default=256, help="lockstep: structures per foundation call")
    w.add_argument("--finish-fraction", type=float, default=0.25,
                   help="lockstep: evaluate the model when this share of the requests in flight is relaxed")
    w.add_argument("--threads", type=int, default=8, help="lockstep: torch CPU threads")
    args = parser.parse_args()
    if args.command == "plan":
        plan(args)
    elif args.lockstep:
        walk_lockstep(args)
    else:
        walk(args)


if __name__ == "__main__":
    main()
