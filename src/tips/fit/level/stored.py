"""What the fits of the level read instead of running the trunk: the adapter inputs of a base member
(extract_adapter_inputs) and the UMA invariants of the same atoms (fit_overlay invariants).

Both are folders with one file per task, and both hold the structures in the same order. The invariants depend only on
the UMA features, so all base members can share them.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from tips.checkpoint import load_model_bundle
from tips.fit.level.cache_inputs import (
    SOURCES,
    CacheGraphs,
    chunk_embeddings,
    structure_atoms,
    structure_graph,
)
from tips.fit.level.labels import log
from tips.model import neighborhood_composition, uma_invariants
from tips.thermo import ThermoCoefficients


class Batch(NamedTuple):
    """Stored head columns of the atoms of the structures ``rows`` (input rows), in order."""

    rows: np.ndarray
    graph: torch.Tensor
    zero: torch.Tensor
    eos: torch.Tensor
    reference: torch.Tensor
    z: torch.Tensor
    x: torch.Tensor  # invariants
    local_logit: torch.Tensor

    def coefficients(self) -> ThermoCoefficients:
        return ThermoCoefficients(self.zero, self.eos, self.graph, self.reference, None)


def task_files(directory: str | Path, suffix: str) -> list[Path]:
    files = sorted(Path(directory).glob(f"task-*{suffix}"))
    if not files:
        raise SystemExit(f"no task-*{suffix} in {directory}")
    return files


class Inputs:
    """The stored inputs of a base member (``directory``) and the invariants for every structure of the cache."""

    def __init__(self, directory: str | Path, invariants: str | Path):
        tasks = [torch.load(path, weights_only=False) for path in task_files(directory, ".pt")]
        self.material_id = np.asarray([str(i) for x in tasks for i in x["material_id"]])
        self.chunk_path = np.asarray([str(c) for x in tasks for c in x["chunk_path"]])
        self.chunk_row = torch.cat([x["chunk_row"] for x in tasks]).numpy()
        self.zero, self.eos, self.reference, self.logit, self.local_logit = (
            torch.cat([x[key] for x in tasks]) for key in ("zero", "eos", "reference", "logit", "local_logit"))
        self.counts = torch.cat([x["node_ptr"].diff() for x in tasks]).long()
        self.ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(self.counts, 0)])
        self.index = pd.Series(np.arange(len(self.material_id)), index=self.material_id)
        self.atomic_numbers = torch.cat([x["atomic_numbers"] for x in tasks]).long()
        self.invariants = [np.load(path, mmap_mode="r") for path in task_files(invariants, ".npy")]
        self.starts = np.concatenate([[0], np.cumsum([len(values) for values in self.invariants])])
        if self.starts[-1] != self.ptr[-1]:
            raise SystemExit(f"{directory} has {int(self.ptr[-1])} atoms, {invariants} has {self.starts[-1]}")
        self._graphs = None

    def graphs(self) -> CacheGraphs:
        """The structures' graphs from the cache, for the per-atom rules."""

        if self._graphs is None:
            self._graphs = CacheGraphs(SOURCES["cache"], self.chunk_path, self.chunk_row)
        return self._graphs

    def atoms(self, rows: np.ndarray) -> torch.Tensor:
        return structure_atoms(self.ptr, rows)

    def invariant_rows(self, atoms: torch.Tensor) -> np.ndarray:
        """The invariants [atoms, 1536] at global atom indices, float32."""

        index = atoms.numpy()
        out = np.empty((len(index), self.invariants[0].shape[1]), dtype=np.float32)
        task = np.searchsorted(self.starts, index, side="right") - 1
        for t in np.unique(task):
            sel = task == t
            out[sel] = self.invariants[t][index[sel] - self.starts[t]]
        return out

    def batch(self, rows: np.ndarray, device) -> Batch:
        atoms = self.atoms(rows)
        columns = (self.zero, self.eos, self.reference, self.atomic_numbers)
        return Batch(rows, structure_graph(self.counts[rows]).to(device), *(v[atoms].to(device) for v in columns),
                     torch.from_numpy(self.invariant_rows(atoms)).to(device), self.local_logit[atoms].to(device))


def stored_coefficients(config, batch: Batch, regions: dict, logit=None) -> ThermoCoefficients:
    """The batch's coefficients with each atom's neighborhood composition and the instability ``logit`` of its cutoff
    sphere and of its structure."""

    return ThermoCoefficients(batch.zero, batch.eos, batch.graph, batch.reference, logit)._replace(
        local_composition=neighborhood_composition(regions["neighborhood"], batch.z, config.max_atomic_number + 1),
        local_instability_logit=batch.local_logit)


def build_invariants(args) -> int:
    """Write the invariants of the structures in --inputs with the configuration of --member, one file per task."""

    model, _ = load_model_bundle(args.member, backend="torch")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = task_files(args.inputs, ".pt")
    for path in files if args.tasks is None else [files[t] for t in args.tasks]:
        x = torch.load(path, weights_only=False)
        parts = [uma_invariants(torch.from_numpy(chunk_embeddings(chunk)), model.config).numpy()
                 for chunk in dict.fromkeys(x["chunk_path"])]
        values = np.concatenate(parts)
        if len(values) != int(x["node_ptr"][-1]):
            raise SystemExit(f"{path}: {int(x['node_ptr'][-1])} atoms, the cache has {len(values)}")
        np.save(out / f"{path.stem}.npy", values)
        log(f"{path.stem}: {len(values)} atoms, {time.time() - t0:.0f} s")
    return 0
