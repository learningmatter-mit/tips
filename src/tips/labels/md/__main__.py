"""Command line of the molecular-dynamics labels: ``python -m tips.labels.md COMMAND ...``.

A command runs one state, task, or shard. The caller starts many of them, for example as a scheduler
array. The commands are in the order of a label campaign in docs/labels_md.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from importlib import import_module

# Commands with their own parser: module and help.
PASSTHROUGH = {
    "campaign": ("campaign", "Frenkel-Ladd campaign: relaxation, NPT, spring calibration, and switching"),
    "fl": ("frenkel_ladd", "one Frenkel-Ladd configuration outside a campaign"),
    "switching": ("free_energy.workflow", "the switching workflow that alchemy-run uses"),
    "mps": ("mps", "run a command under a private CUDA MPS daemon"),
}


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in PASSTHROUGH:
        import_module(f"tips.labels.md.{PASSTHROUGH[argv[0]][0]}").main(argv[1:])
        return

    from . import alchemy_lane, alchemy_prepare, assemble, outliers

    parser = argparse.ArgumentParser(prog="python -m tips.labels.md", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (_, description) in PASSTHROUGH.items():
        commands.add_parser(name, help=f"{description}; see {name} --help", add_help=False)
    prepare = commands.add_parser(
        "alchemy-prepare", help="create one microUMA to UMA switching root per complete state"
    )
    alchemy_prepare.add_arguments(prepare)
    lane = commands.add_parser("alchemy-run", help="run the switching roots or one shard of them")
    alchemy_lane.add_arguments(lane)
    assemble_parser = commands.add_parser("assemble", help="assemble the per-state label records")
    assemble.add_arguments(assemble_parser)
    flag = commands.add_parser("flag-outliers", help="add quality flags to assembled records")
    outliers.add_arguments(flag)
    args = parser.parse_args(argv)
    if args.command == "alchemy-prepare":
        print(json.dumps(alchemy_prepare.run(args)))
    elif args.command == "alchemy-run":
        alchemy_lane.run_lane(args)
    elif args.command == "assemble":
        print(json.dumps(assemble.run(args), indent=2, sort_keys=True))
    else:
        print(json.dumps(outliers.run(args), indent=2))


if __name__ == "__main__":
    main()
