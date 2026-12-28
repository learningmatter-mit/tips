"""Run the alchemy states of a plan, or one lane (shard) of it, with concurrent workers on one GPU.

Each of ``--lanes`` lanes runs on its own GPU. A worker process runs the states of one material, up
to ``--group-tasks`` tasks, so that it reuses the calculators. Rerun a stopped lane to resume it.

A finished state is packed into ``states/<state>.tar.gz`` without its checkpoints and snapshots, and
its directory, input structure, and spec are deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .assemble import _duration_tag

# Files that only a running state needs.
RUNNING_ONLY = frozenset({"checkpoint.npz", "snapshot.npz", ".running.lock"})
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _task_group(material: str, states: list[dict], peak_gib: float) -> dict:
    """Group of states that one worker runs. Its cost is atoms times timesteps per ps."""

    return {
        "material": material,
        "peak_gib": peak_gib,
        "cost": sum(
            int(state["tasks"]) * float(state["atoms"]) * 1000.0 / float(state["timestep_fs"]) for state in states
        ),
        "roots": [str(state["root"]) for state in states],
        "tasks": [
            f"{state['root']} {state['manifest']} {index}" for state in states for index in range(int(state["tasks"]))
        ],
    }


def groups_for_lane(states: list[dict], *, lane: int, lanes: int, group_tasks: int) -> list[dict]:
    """Task groups of one lane, most expensive first.

    A group holds whole states of one material, with at most ``group_tasks`` tasks unless one state
    has more. Each group goes to the lane with the lowest total cost so far.
    """

    by_material: dict[str, list[dict]] = {}
    for state in states:
        by_material.setdefault(str(state["material"]), []).append(state)
    groups = []
    for material in sorted(by_material):
        items = sorted(by_material[material], key=lambda state: state["root"])
        peak = max(float(state["predicted_peak_gib"]) for state in items)
        chunks: list[list[dict]] = []
        for state in items:
            if chunks and sum(int(other["tasks"]) for other in (*chunks[-1], state)) <= group_tasks:
                chunks[-1].append(state)
            else:
                chunks.append([state])
        groups += [_task_group(material, chunk, peak) for chunk in chunks]
    groups.sort(key=lambda group: (-group["cost"], group["material"], group["tasks"][0]))
    loads = [0.0] * lanes
    mine = []
    for group in groups:
        owner = min(range(lanes), key=lambda index: (loads[index], index))
        loads[owner] += group["cost"]
        if owner == lane:
            mine.append(group)
    return mine


def admissible(running_peaks: list[float], candidate: float, *, budget: float, limit: int) -> bool:
    """Whether a group fits next to the running ones. A group above the memory budget runs alone."""

    if not running_peaks:
        return True
    return len(running_peaks) < limit and sum(running_peaks) + candidate <= budget


def archive_path(root: Path) -> Path:
    return root.with_name(root.name + ".tar.gz")


def finished(root: Path) -> bool:
    """Whether every task of a state completed both switching directions or was rejected."""

    manifest = root / "alchemical-tasks.json"
    if not manifest.is_file():
        return False
    tasks = json.loads(manifest.read_text(encoding="utf-8"))["tasks"]
    directions = ("forward", "reverse")
    for task in tasks:
        legs = (
            root
            / "runs"
            / str(task["system"])
            / f"replica-{int(task['replica']):02d}"
            / "alchemical"
            / _duration_tag(float(task["switching_ps"]))
        )
        complete = all((legs / direction / "result.json").is_file() for direction in directions)
        rejected = any((legs / direction / "site-identity-failure.json").is_file() for direction in directions)
        if not (complete or rejected):
            return False
    return bool(tasks)


def settle(root: Path, inputs: Sequence[Path] = ()) -> bool:
    """Pack a finished state, delete its files, and return whether the state is packed."""

    archive = archive_path(root)
    if not archive.exists():
        if not finished(root):
            return False
        partial = archive.with_name(archive.name + ".partial")
        with tarfile.open(partial, "w:gz") as bundle:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.name not in RUNNING_ONLY:
                    bundle.add(path, arcname=path.relative_to(root).as_posix())
        os.replace(partial, archive)
    shutil.rmtree(root, ignore_errors=True)
    for path in inputs:
        path.unlink(missing_ok=True)
    return True


def _settled(root: str, inputs: Mapping[str, Sequence[Path]]) -> bool:
    try:
        return settle(Path(root), inputs.get(root, ()))
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        print(f"cannot pack {root}: {error}", flush=True)
        return False


def pending_groups(groups: list[dict], inputs: Mapping[str, Sequence[Path]]) -> list[dict]:
    """Groups without their finished states, which are packed."""

    pending = []
    for group in groups:
        roots = [root for root in group["roots"] if not _settled(root, inputs)]
        if roots:
            tasks = [task for task in group["tasks"] if task.split()[0] in roots]
            pending.append({**group, "roots": roots, "tasks": tasks})
    return pending


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan", type=Path, required=True, help="states.json from alchemy-prepare")
    parser.add_argument("--lane", type=int, default=0, help="this lane's index (default 0)")
    parser.add_argument("--lanes", type=int, default=1, help="number of lanes (default 1: everything)")
    parser.add_argument("--memory-gib", type=float, default=130.0, help="GPU memory budget of the lane")
    parser.add_argument("--max-groups", type=int, default=5, help="concurrent workers on the GPU")
    parser.add_argument(
        "--group-tasks", type=int, default=8, help="tasks per worker, unless one state has more (default 8)"
    )
    parser.add_argument("--log-tag", default=None, help="name of the lane's work folder (default: lane-I-of-N)")
    parser.add_argument(
        "--scratch",
        type=Path,
        default=None,
        help="node-local folder for the workers' caches (default: the system temporary folder)",
    )


def _start_worker(task_file: Path, log_tag: str, runtime: Path, threads: str) -> subprocess.Popen:
    """Start a worker on a task file, with its caches below ``runtime``."""

    environment = dict(os.environ)
    # Short paths, because Warp NVRTC rejects long ones.
    caches = {
        "MICROUMA_RUNTIME_ROOT": runtime,
        "TMPDIR": runtime / "t",
        "XDG_CACHE_HOME": runtime / "x",
        "TORCHINDUCTOR_CACHE_DIR": runtime / "i",
        "TRITON_CACHE_DIR": runtime / "r",
        "WARP_CACHE_PATH": runtime / "w",
        "CUDA_CACHE_PATH": runtime / "c",
        "PYTHONPYCACHEPREFIX": runtime / "p",
    }
    for key, value in caches.items():
        value.mkdir(parents=True, exist_ok=True)
        environment[key] = str(value)
    for key in THREAD_VARIABLES:
        environment.setdefault(key, threads)
    command = [sys.executable, "-m", "tips.labels.md.free_energy.workflow", "run-tasks"]
    return subprocess.Popen([*command, "--tasks", str(task_file), "--log-tag", log_tag], env=environment)


def run_lane(args: argparse.Namespace) -> None:
    """Run the groups of a lane, as many at once as ``--memory-gib`` and ``--max-groups`` allow."""

    plan = args.plan.resolve()
    log_tag = args.log_tag or f"lane-{args.lane}-of-{args.lanes}"
    states = json.loads(plan.read_text(encoding="utf-8"))
    inputs = {
        str(state["root"]): [Path(state[key]) for key in ("structure", "spec") if state.get(key)] for state in states
    }
    # Packed states count in the assignment, so that every lane computes the same one.
    groups = groups_for_lane(states, lane=args.lane, lanes=args.lanes, group_tasks=args.group_tasks)
    work = plan.parent / "lanes" / log_tag
    work.mkdir(parents=True, exist_ok=True)
    running: list[tuple[subprocess.Popen, dict[str, Any], int]] = []
    # Later groups in a slot reuse its caches.
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.gettempdir())
    slot_roots = [scratch / f"ma-{os.getpid()}-{args.lane}-{slot}" for slot in range(args.max_groups)]
    threads = str(max(1, len(os.sched_getaffinity(0)) // args.max_groups))

    def stop(signum: int, frame) -> None:
        for process, _, _ in running:
            if process.poll() is None:
                process.send_signal(signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    queue = list(enumerate(groups))
    skipped = 0
    print(f"lane={args.lane} groups={len(groups)} start={time.time():.0f}", flush=True)
    while queue or running:
        for item in list(running):
            process, group, _ = item
            if process.poll() is not None:
                running.remove(item)
                packed = sum(_settled(root, inputs) for root in group["roots"])
                print(
                    f"lane={args.lane} material={group['material']} status={process.returncode} "
                    f"seconds={time.time() - group['started']:.0f} tasks={len(group['tasks'])} "
                    f"packed={packed}",
                    flush=True,
                )
        peaks = [group["peak_gib"] for _, group, _ in running]
        for position, (number, group) in enumerate(queue):
            if not admissible(peaks, group["peak_gib"], budget=args.memory_gib, limit=args.max_groups):
                continue
            del queue[position]
            pending = pending_groups([group], inputs)
            if not pending:
                skipped += 1
                break
            group = pending[0]
            task_file = work / f"lane-{args.lane:03d}-group-{number:03d}.txt"
            task_file.write_text("".join(f"{line}\n" for line in group["tasks"]), encoding="utf-8")
            slot = min(set(range(args.max_groups)) - {entry[2] for entry in running})
            group["started"] = time.time()
            running.append((_start_worker(task_file, log_tag, slot_roots[slot], threads), group, slot))
            break
        else:
            time.sleep(5)
    for runtime in slot_roots:
        shutil.rmtree(runtime, ignore_errors=True)
    print(f"lane={args.lane} already_packed_groups={skipped} end={time.time():.0f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    run_lane(parser.parse_args())


if __name__ == "__main__":
    main()
