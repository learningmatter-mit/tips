"""Free-energy switching between ASE calculators: alchemical, or Frenkel-Ladd for one endpoint.

``init --root ROOT --spec SPEC.json`` writes the settings and the task manifests of a campaign below
ROOT. ``run-task``, ``run-tasks`` or ``run-replica`` run the tasks, and ``aggregate`` writes
``ROOT/analysis/summary.json`` and ``summary.csv``. Every stage resumes from its checkpoint, and a
finished stage is loaded.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .ase_alchemical import run_alchemical
from .ase_frenkel_ladd import prepare_frenkel_ladd, run_frenkel_ladd
from .endpoint import prepare_endpoint
from .reports import aggregate_campaign
from .settings import initialize_campaign
from .tasks import _read_task_entries, _run_task_worker, run_replica, run_task, run_tasks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        subparser = subparsers.add_parser(name, help=text)
        subparser.add_argument("--root", type=Path, required=True, help="campaign directory")
        return subparser

    def replica_command(name: str, text: str, *, endpoint: bool = False) -> argparse.ArgumentParser:
        subparser = command(name, text)
        subparser.add_argument("--system", required=True)
        subparser.add_argument("--replica", type=int, required=True)
        if endpoint:
            subparser.add_argument("--endpoint", required=True)
        return subparser

    initialize = command("init", "create a campaign from a specification")
    initialize.add_argument("--spec", type=Path, required=True, help="JSON specification")
    replica_command("prepare-endpoint", "run the NPT stage of one endpoint", endpoint=True)
    replica_command(
        "prepare-frenkel-ladd",
        "sample one endpoint at fixed volume and set its Einstein springs",
        endpoint=True,
    )
    alchemical = replica_command("alchemical", "run one alchemical round trip")
    alchemical.add_argument("--switching-ps", type=float, required=True)
    fl = replica_command(
        "frenkel-ladd", "run both Frenkel-Ladd legs of one endpoint", endpoint=True
    )
    fl.add_argument("--switching-ps", type=float, required=True)
    replica = replica_command("run-replica", "run every stage of one replica")
    replica.add_argument(
        "--switching-ps", type=float, nargs="+", help="default: every time of the campaign"
    )
    task = command("run-task", "run one task of a manifest")
    task.add_argument("--manifest", type=Path, required=True, help="for example ROOT/tasks.json")
    task.add_argument("--index", type=int, required=True)

    tasks = subparsers.add_parser(
        "run-tasks", help="run listed tasks in order, reusing calculators between them"
    )
    tasks.add_argument(
        "--tasks", type=Path, required=True, help="file of 'ROOT MANIFEST INDEX' lines"
    )
    tasks.add_argument("--log-tag", help="send each task's output to ROOT/logs/run-task-TAG-*")
    tasks.add_argument("--worker-start", type=int, help=argparse.SUPPRESS)
    tasks.add_argument("--report-fd", type=int, help=argparse.SUPPRESS)

    command("aggregate", "summarize the finished replicas")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    ids = {key: getattr(args, key) for key in ("system", "replica", "endpoint") if key in args}
    if args.command == "init":
        result = initialize_campaign(args.root, args.spec)
    elif args.command == "prepare-endpoint":
        result = prepare_endpoint(args.root, **ids)
    elif args.command == "prepare-frenkel-ladd":
        result = prepare_frenkel_ladd(args.root, **ids)
    elif args.command == "alchemical":
        result = run_alchemical(args.root, **ids, switching_ps_value=args.switching_ps)
    elif args.command == "frenkel-ladd":
        result = run_frenkel_ladd(args.root, **ids, switching_ps_value=args.switching_ps)
    elif args.command == "run-replica":
        result = run_replica(args.root, **ids, durations=args.switching_ps)
    elif args.command == "run-task":
        result = run_task(args.root, args.manifest, args.index)
    elif args.command == "run-tasks":
        if args.worker_start is not None:
            entries = _read_task_entries(args.tasks)
            raise SystemExit(
                _run_task_worker(entries, args.worker_start, args.report_fd, args.log_tag)
            )
        outcomes = run_tasks(args.tasks, log_tag=args.log_tag)
        raise SystemExit(int(any(item["status"] == "error" for item in outcomes)))
    else:
        result = aggregate_campaign(args.root)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
