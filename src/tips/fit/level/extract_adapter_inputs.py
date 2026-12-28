"""Run the frozen trunk and head of base members once on every structure of the cache and store what the fits of the
r2SCAN level and of the experimental adapter read.

    python -m tips.fit.level.extract_adapter_inputs --members RUN [RUN ...] --out DIR [--task T --ntasks N]

DIR/<name of RUN>/task-TTT.pt holds, per atom, the layer-normalized head input (features), the head's outputs (zero,
eos), the reference volume and the instability logit of its cutoff sphere (local_logit), per structure the instability
logit, and the index (material_id, chunk_path, chunk_row, node_ptr, atomic_numbers). Task T of N takes every N-th chunk.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tips.checkpoint import load_model_bundle
from tips.fit.level.cache_inputs import SOURCES, batches, chunk_inputs
from tips.model import direct_head_inputs, encode_regions, local_pooling


@torch.no_grad()
def member_outputs(model, inputs: dict, structures: int) -> dict[str, torch.Tensor]:
    """What task files hold of one batch (``inputs``: ThermoModel.encode's), on the CPU."""

    config = model.config
    graph, atomic_numbers, reference = inputs["batch"], inputs["atomic_numbers"], inputs["reference_volume_A3"]
    edges = inputs["edge_index"], inputs["edge_vectors"]
    state = model.trunk(**{key: value for key, value in inputs.items() if key != "reference_volume_A3"})
    regions = encode_regions(config, atomic_numbers, *edges)
    coefficients = model.head.coefficients(state, graph, reference, atomic_numbers,
                                           **direct_head_inputs(inputs["embeddings"], config), **regions)
    pooling = regions.get("pooling")
    if pooling is None and config.instability_gate != "none":
        pooling = local_pooling(*edges, config.cutoff_A)
    logit = coefficients.instability_logit
    outputs = {
        "features": F.layer_norm(state.scalar, (state.scalar.shape[1],)).float(),
        "zero": coefficients.zero_pressure.float(),
        "eos": coefficients.equation_of_state.float(),
        "reference": reference,
        "logit": torch.zeros(structures) if logit is None else logit.float(),
        "local_logit": (torch.zeros(state.scalar.shape[0]) if pooling is None
                        else model.head.local_instability_logit(state.scalar, pooling).float()),
    }
    return {key: value.cpu() for key, value in outputs.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", required=True, help="training runs or model folders of base members")
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--ntasks", type=int, default=1)
    parser.add_argument("--atoms-per-batch", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    manifest = json.loads((Path(SOURCES["cache"]) / "manifest.json").read_text())
    chunks = [entry["path"] for entry in manifest["chunks"]][args.task :: args.ntasks]
    if not chunks:
        raise SystemExit(f"--ntasks {args.ntasks}: the cache has {len(manifest['chunks'])} chunks")
    device = torch.device(args.device)
    members = [(Path(run).name, load_model_bundle(run, device=device, backend="torch")[0].eval())
               for run in args.members]
    results = {name: [] for name, _ in members}
    index = {key: [] for key in ("material_id", "chunk_path", "chunk_row", "natoms", "atomic_numbers")}
    t0 = time.time()
    for count, path in enumerate(chunks):
        data = chunk_inputs(path)
        n = len(data["material_ids"])
        index["material_id"] += list(data["material_ids"])
        index["chunk_path"] += [path] * n
        index["chunk_row"].append(np.arange(n))
        index["natoms"].append(np.diff(data["node_ptr"]))
        index["atomic_numbers"].append(data["atomic_numbers"])
        for start, stop, inputs in batches(data, args.atoms_per_batch, device):
            for name, model in members:
                results[name].append(member_outputs(model, inputs, stop - start))
        print(f"{count + 1}/{len(chunks)} {path}: {n} structures, {time.time() - t0:.0f} s", flush=True)
    common = {
        "material_id": index["material_id"],
        "chunk_path": index["chunk_path"],
        "chunk_row": torch.from_numpy(np.concatenate(index["chunk_row"])),
        "node_ptr": torch.from_numpy(np.concatenate([[0], np.cumsum(np.concatenate(index["natoms"]))])),
        "atomic_numbers": torch.from_numpy(np.concatenate(index["atomic_numbers"]).astype(np.int16)),
    }
    for name, parts in results.items():
        payload = {**common, **{key: torch.cat([part[key] for part in parts]) for key in parts[0]}}
        target = Path(args.out) / name / f"task-{args.task:03d}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target.with_suffix(".tmp"))
        target.with_suffix(".tmp").rename(target)
    print(f"done: {len(common['material_id'])} structures, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
