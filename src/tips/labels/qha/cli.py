"""Command line of the quasi-harmonic label engine.

    python -m tips.labels.qha run STRUCTURES... --output DIR [--shard I/N] [--floors FILE] [--protocol FILE]
    python -m tips.labels.qha collect DIR
    python -m tips.labels.qha outputs DIR [--temperatures 300,1000] [--pressures 0,10]
    python -m tips.labels.qha pack DIR OUTPUT.parquet
    python -m tips.labels.qha dataset DIR OUTPUT [--melting-points FILE] [--melting-model FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _shard(value: str) -> tuple[int, int]:
    index, count = (int(part) for part in value.split("/"))
    if count <= 0 or not 0 <= index < count:
        raise argparse.ArgumentTypeError("shard must be I/N with 0 <= I < N")
    return index, count


def _floats(value: str) -> list[float]:
    return [float(part) for part in value.split(",") if part.strip()]


def cmd_run(arguments: argparse.Namespace) -> int:
    from tips.labels.qha import io
    from tips.labels.qha.calculator import MaterialModel
    from tips.labels.qha.engine import run_material
    from tips.labels.qha.protocol import load_floors, load_protocol

    protocol = load_protocol(arguments.protocol)
    if arguments.checkpoint:
        protocol["model"]["checkpoint_path"] = arguments.checkpoint
    floors = load_floors(arguments.floors)
    entries = io.read_structures(arguments.structures)
    if arguments.material:
        wanted = set(arguments.material)
        entries = [entry for entry in entries if entry[0] in wanted]
    index, count = arguments.shard
    mine = entries[index::count]
    root = Path(arguments.output)
    root.mkdir(parents=True, exist_ok=True)
    todo = [entry for entry in mine if not io.done(root, entry[0])]
    print(f"shard {index}/{count}: {len(mine)} materials, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    model = MaterialModel(protocol["model"], arguments.device, batch_atoms=int(protocol["model"]["force_batch_atoms"]),
                          verify_sha256=not arguments.skip_checkpoint_check)
    for material_id, atoms, floor in todo:
        started = time.time()
        floor = floor if floor is not None else floors.get(material_id)
        result = run_material(material_id, atoms, protocol, model, floor=floor)
        io.write_material(root, result)
        record = result["material"]
        print(json.dumps({"material_id": material_id, "status": record["status"], "failure": record.get("failure"),
                          "nodes": len(result["nodes"]), "wall_s": round(time.time() - started, 1)}), flush=True)
    return 0


def cmd_collect(arguments: argparse.Namespace) -> int:
    from tips.labels.qha import io

    print(json.dumps(io.collect(Path(arguments.output))))
    return 0


def cmd_outputs(arguments: argparse.Namespace) -> int:
    from tips.labels.qha import eos
    from tips.labels.qha.protocol import load_protocol

    protocol = load_protocol(arguments.protocol)
    settings = protocol["outputs"]
    summary = eos.write_outputs(Path(arguments.output), arguments.temperatures, arguments.pressures, settings,
                                node_classes=arguments.node_classes or settings["node_classes"])
    print(json.dumps(summary))
    return 0


def cmd_pack(arguments: argparse.Namespace) -> int:
    from tips.labels.qha import io

    print(json.dumps(io.export_pack(Path(arguments.output), Path(arguments.target),
                                    offcenter_blocks=not arguments.center_only)))
    return 0


def cmd_dataset(arguments: argparse.Namespace) -> int:
    from tips.labels.qha import io
    from tips.labels.qha.protocol import load_mapping

    print(json.dumps(io.export_md_dataset(Path(arguments.output), Path(arguments.target),
                                          melting_points=load_mapping(arguments.melting_points, "melting_points"),
                                          melting_model=arguments.melting_model)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tips.labels.qha", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="label the materials of one shard (one GPU), except finished ones")
    run.add_argument("structures", nargs="+", help="Parquet table(s) or ASE-readable file(s) of structures")
    run.add_argument("--output", required=True)
    run.add_argument("--shard", type=_shard, default=(0, 1), help="I/N: materials I, I+N, ... (default 0/1)")
    run.add_argument("--floors", help="Parquet table with material_id and compression_floor, the linear strain down to "
                     "which the material is compressed (default: the strains of the protocol)")
    run.add_argument("--protocol", help="protocol YAML (default: the protocol of the training labels)")
    run.add_argument("--material", action="append", help="label only these material ids")
    run.add_argument("--device", default="cuda")
    run.add_argument("--checkpoint", help="a local copy of the model checkpoint (default: fairchem's registry)")
    run.add_argument("--skip-checkpoint-check", action="store_true", help="do not verify the checkpoint's sha256")
    run.set_defaults(func=cmd_run)
    collect = sub.add_parser("collect", help="merge per-material outputs into nodes/materials tables")
    collect.add_argument("output")
    collect.set_defaults(func=cmd_collect)
    outputs = sub.add_parser("outputs", help="quasi-harmonic G, V, B, S, C_P and alpha on a (T, P) grid")
    outputs.add_argument("output")
    outputs.add_argument("--temperatures", type=_floats, default=[300.0, 600.0, 1000.0, 1500.0, 2000.0])
    outputs.add_argument("--pressures", type=_floats, default=[0.0, 10.0, 20.0, 40.0])
    outputs.add_argument("--node-classes", choices=("relative_asr", "engine"))
    outputs.add_argument("--protocol")
    outputs.set_defaults(func=cmd_outputs)
    pack = sub.add_parser("pack", help="label nodes in the data pack's qha/nodes.parquet layout")
    pack.add_argument("output", help="a collected engine output directory")
    pack.add_argument("target", help="the Parquet file to write")
    pack.add_argument("--center-only", action="store_true", help="leave out materials without a stable center")
    pack.set_defaults(func=cmd_pack)
    dataset = sub.add_parser("dataset", help="the QHA dataset of the molecular-dynamics labels (campaign init)")
    dataset.add_argument("output", help="an engine output directory (materials/<id>/)")
    dataset.add_argument("target", help="the dataset directory to write")
    dataset.add_argument("--melting-points", help="melting temperatures in K (YAML/JSON: material id -> K)")
    dataset.add_argument("--melting-model", help="melting estimate for the others (melting_model.npz, tips.melting)")
    dataset.set_defaults(func=cmd_dataset)
    arguments = parser.parse_args(argv)
    return arguments.func(arguments)


if __name__ == "__main__":
    sys.exit(main())
