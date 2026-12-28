"""Predictions of a checkpoint for cached materials at any (T, P, query mode).

    predictor = CachePredictor(config, Path("RUN/best"))
    table = predictor.predict(queries)   # columns material_id, temperature_K, pressure_GPa, mode

Each structure is encoded on its own, as tips.evaluation does: the trunk's normalization of vector channels amplifies
rounding noise on centrosymmetric sites, so that encoding structures together shifts a prediction by up to 1 meV/atom.
The head then evaluates many structures and states at once.  Absolute Gibbs energies are the residual plus
``qha_reference_energy_eV_per_atom``, the static energy of the relaxed structure.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from tips.fit.train.benchmark_data import cache_index

OUTPUT_FIELDS = ("gibbs_residual_eV_per_atom", "volume_A3_per_atom", "entropy_eV_per_atom_K")


def checkpoint_base(path: Path) -> Path:
    path = Path(path)
    return path.with_suffix("") if path.suffix in {".json", ".safetensors"} else path


def load_model(config: Any, checkpoint: Path, device: torch.device):
    """The checkpoint's model on ``device``, with the torch backend on a CPU, which triton does not support."""

    from tips.model import ModelConfig, ThermoModel
    from tips.training import load_checkpoint

    base = checkpoint_base(checkpoint)
    metadata = json.loads(base.with_suffix(".json").read_text())
    backend = config.model.backend if device.type == "cuda" else "torch"  # triton needs a GPU
    model_config = replace(ModelConfig(**metadata["config"]["model"]), backend=backend)
    model = ThermoModel(model_config).to(device=device, dtype=torch.float32).eval()
    load_checkpoint(base, model, device=device)
    return model, metadata


def evaluate_item(
    model: torch.nn.Module,
    item: dict[str, Any],
    temperature_K: torch.Tensor,
    pressure_GPa: torch.Tensor,
    mode: int,
    device: torch.device,
) -> Any:
    """The model's output for one item of a CachedQHADataset at a list of states."""

    n_atoms, states = int(item["atomic_numbers"].shape[0]), len(temperature_K)
    extra = {}
    if model.config.volume_anchor == "reference":
        extra["reference_volume_A3"] = item["reference_volume_A3"].to(device, torch.float32)
    if mode != 0:
        extra["query_mode"] = torch.full((states,), mode, dtype=torch.long, device=device)
    with torch.no_grad():
        return model(
            item["node_embeddings"].to(device, torch.float32),
            item["atomic_numbers"].to(device, torch.long),
            item["edge_index"].to(device, torch.long),
            item["edge_vectors_A"].to(device, torch.float32),
            torch.zeros(n_atoms, dtype=torch.long, device=device),
            temperature_K.to(device),
            pressure_GPa.to(device),
            torch.zeros(states, dtype=torch.long, device=device),
            **extra,
        )


class _Items(torch.utils.data.Dataset):
    """The cached inputs of the requested materials, in order.  With ``encoder`` (CPU only) the loader workers encode
    the structures, one thread each."""

    def __init__(
        self,
        config: Any,
        rows: list[dict[str, Any]],
        needs_reference_volume: bool,
        encoder: torch.nn.Module | None = None,
    ):
        from tips.data import CachedQHADataset

        # the training dataset with these rows, which may mix splits
        self.dataset = CachedQHADataset(
            config.cache_root,
            split="test",
            query_grid="raw",
            sidecar_root=config.sidecar_root,
            l2_root=config.l2_root,
            layers_root=config.layers_root,
            as_torch=False,
        )
        self.dataset.rows = rows
        self.needs_reference_volume = needs_reference_volume
        self.encoder = encoder

    def __len__(self) -> int:
        return len(self.dataset.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.dataset[index]
        out = {
            "node_embeddings": torch.tensor(np.asarray(item["node_embeddings"], dtype=np.float32)),
            "atomic_numbers": torch.tensor(np.asarray(item["atomic_numbers"], dtype=np.int64)),
            "edge_index": torch.tensor(np.asarray(item["edge_index"], dtype=np.int64)),
            "edge_vectors_A": torch.tensor(np.asarray(item["edge_vectors_A"], dtype=np.float32)),
        }
        if self.needs_reference_volume:
            out["reference_volume_A3"] = torch.tensor(
                np.asarray(item["reference_volume_A3"], dtype=np.float32)
            )
        if self.encoder is None:
            return out
        return {
            "coefficients": encode_item(self.encoder, out, torch.device("cpu")),
            "n_atoms": len(out["atomic_numbers"]),
        }


def encode_item(model: torch.nn.Module, item: dict[str, torch.Tensor], device: torch.device) -> Any:
    """The coefficients of one structure."""

    n = int(item["atomic_numbers"].shape[0])
    extra = {}
    if "reference_volume_A3" in item:
        extra["reference_volume_A3"] = item["reference_volume_A3"].to(device)
    with torch.no_grad():
        return model.encode(
            item["node_embeddings"].to(device),
            item["atomic_numbers"].to(device),
            item["edge_index"].to(device),
            item["edge_vectors_A"].to(device),
            torch.zeros(n, dtype=torch.long, device=device),
            **extra,
        )


def _single_thread_worker(worker_id: int) -> None:
    torch.set_num_threads(1)


def _batches(atom_counts: np.ndarray, max_atoms: int, max_structures: int) -> list[tuple[int, int]]:
    """Contiguous [start, stop) ranges of at most ``max_atoms`` atoms, or of one larger structure."""

    ranges, start, atoms = [], 0, 0
    for i, count in enumerate(atom_counts):
        if i > start and (atoms + count > max_atoms or i - start >= max_structures):
            ranges.append((start, i))
            start, atoms = i, 0
        atoms += int(count)
    if len(atom_counts):
        ranges.append((start, len(atom_counts)))
    return ranges


def concat_coefficients(parts: list[Any]) -> Any:
    """Join the coefficients of single structures; structure ``i`` becomes graph ``i``."""

    first = parts[0]
    values = {}
    for name in first._fields:
        items = [getattr(part, name) for part in parts]
        if name == "atom_to_graph":
            values[name] = torch.cat([item + i for i, item in enumerate(items)])
        elif items[0] is None:
            values[name] = None
        else:
            values[name] = torch.cat(items)
    return type(first)(**values)


class CachePredictor:
    """Predictions of one checkpoint for cached materials."""

    def __init__(
        self,
        config: Any,
        checkpoint: Path,
        *,
        device: torch.device | None = None,
        index: pd.DataFrame | None = None,
        max_atoms: int | None = None,
        max_atom_queries: int | None = None,
        num_workers: int | None = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.metadata = load_model(config, checkpoint, self.device)
        self.index = (index if index is not None else cache_index(config.cache_root)).set_index(
            "material_id", drop=False
        )
        gpu = self.device.type == "cuda"
        self.max_atoms = max_atoms or (8192 if gpu else 2048)
        # Atoms x queries of one call of the head.  Exact relaxation takes reverse-mode derivatives, which need more
        # memory.
        exact = getattr(self.model.config, "thermal_relaxation", "atom") == "exact"
        self.max_atom_queries = max_atom_queries or ((600_000 if exact else 2_000_000) if gpu else 1_000_000)
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        self.num_workers = num_workers if num_workers is not None else min(8, max(cpus - 2, 0))
        self.needs_reference_volume = self.model.config.volume_anchor == "reference"
        self.seconds = {"load": 0.0, "encode": 0.0, "evaluate": 0.0}

    @property
    def modes(self) -> tuple[int, ...]:
        anharmonic = self.model.config.anharmonic
        spectral = self.model.config.thermal_basis == "spectral"
        return (0, 1, 2, 3) if anharmonic else ((0, 1) if spectral else (0,))

    def reference_energy(self, material_ids: pd.Series) -> np.ndarray:
        return material_ids.map(self.index["qha_reference_energy_eV_per_atom"]).to_numpy(np.float64)

    def predict(self, queries: pd.DataFrame, *, progress: str | None = None) -> pd.DataFrame:
        """``queries`` with the predicted residual G, V, S and absolute G (``pred_g_eV_per_atom``)."""

        required = {"material_id", "temperature_K", "pressure_GPa", "mode"}
        missing = required.difference(queries.columns)
        if missing:
            raise ValueError(f"queries need columns {sorted(missing)}")
        unknown = set(queries["mode"].unique()) - set(self.modes)
        if unknown:
            raise ValueError(f"this model has no query modes {sorted(unknown)} (has {self.modes})")
        absent = sorted(set(queries.material_id) - set(self.index.index))
        if absent:
            raise KeyError(f"{len(absent)} materials are not in the cache, e.g. {absent[:5]}")
        queries = queries.reset_index(drop=True)
        outputs = {field: np.full(len(queries), np.nan) for field in OUTPUT_FIELDS}
        if not len(queries):
            return self._finish(queries, outputs)

        of_material = queries.groupby("material_id", sort=False).indices
        state = (
            torch.tensor(queries.temperature_K.to_numpy(np.float32)),
            torch.tensor(queries.pressure_GPa.to_numpy(np.float32)),
            torch.tensor(queries["mode"].to_numpy(np.int64)),
            outputs,
        )
        # structures wait until their queries fill a call of the head
        pending: list[tuple[Any, int, np.ndarray]] = []
        for encoded in self._encoded(list(of_material), progress):
            pending += [(coefficients, n_atoms, of_material[m]) for m, coefficients, n_atoms in encoded]
            if sum(n_atoms * len(selected) for _, n_atoms, selected in pending) >= self.max_atom_queries:
                self._flush(pending, state)
                pending = []
        if pending:
            self._flush(pending, state)
        return self._finish(queries, outputs)

    def _flush(self, pending: list[tuple[Any, int, np.ndarray]], state) -> None:
        """Evaluate the queries of the pending structures in calls of at most max_atom_queries."""

        temperature, pressure, mode, outputs = state
        tick = time.perf_counter()
        device = self.device
        coefficients = concat_coefficients([entry[0] for entry in pending])
        selected = np.concatenate([entry[2] for entry in pending])
        graph = np.concatenate(
            [np.full(len(entry[2]), i, dtype=np.int64) for i, entry in enumerate(pending)]
        )
        atoms = np.concatenate(
            [np.full(len(entry[2]), entry[1], dtype=np.int64) for entry in pending]
        )
        cumulative = np.cumsum(atoms)
        bounds = [0]
        while bounds[-1] < len(selected):
            limit = (cumulative[bounds[-1] - 1] if bounds[-1] else 0) + self.max_atom_queries
            bounds.append(
                max(bounds[-1] + 1, int(np.searchsorted(cumulative, limit, side="right")))
            )
        index = torch.as_tensor(selected)
        graph_index = torch.as_tensor(graph)
        for a, b in itertools.pairwise(bounds):
            part = index[a:b]
            query_mode = mode[part].to(device)
            out = self.model.evaluate(
                coefficients,
                temperature[part].to(device),
                pressure[part].to(device),
                graph_index[a:b].to(device),
                query_mode if bool((query_mode != 0).any()) else None,
            )
            for field in OUTPUT_FIELDS:
                outputs[field][part.numpy()] = getattr(out, field).detach().double().cpu().numpy()
        self.seconds["evaluate"] += time.perf_counter() - tick

    def _encoded(self, material_ids: list[str], progress: str | None = None):
        """Encode the materials and yield a list of (material id, coefficients, number of atoms) per loader batch."""

        info = self.index.loc[material_ids].sort_values(["chunk_path", "chunk_row"])
        rows = [
            {"material_id": m, "representative_id": m, "cluster_size": 1, "chunk_path": c, "chunk_row": int(r)}
            for m, c, r in zip(info.material_id, info.chunk_path, info.chunk_row, strict=True)
        ]
        ranges = _batches(info.n_atoms.to_numpy(), self.max_atoms, 2048)
        encode_in_workers = self.device.type == "cpu" and self.num_workers > 0
        encoder = self.model if encode_in_workers else None
        dataset = _Items(self.config, rows, self.needs_reference_volume, encoder)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=[list(range(a, b)) for a, b in ranges],
            collate_fn=list,
            num_workers=self.num_workers,
            prefetch_factor=4 if self.num_workers else None,
            worker_init_fn=_single_thread_worker if encode_in_workers else None,
        )
        tick, done = time.perf_counter(), 0
        for (start, stop), items in zip(ranges, loader, strict=True):
            self.seconds["load"] += time.perf_counter() - tick
            encode_tick = time.perf_counter()
            encoded = []
            for offset, item in enumerate(items):
                if "coefficients" in item:
                    coefficients, n_atoms = item["coefficients"], int(item["n_atoms"])
                else:
                    coefficients = encode_item(self.model, item, self.device)
                    n_atoms = int(item["atomic_numbers"].shape[0])
                encoded.append((rows[start + offset]["material_id"], coefficients, n_atoms))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.seconds["encode"] += time.perf_counter() - encode_tick
            yield encoded
            done += stop - start
            if progress and (done == len(rows) or done // 2000 != (done - (stop - start)) // 2000):
                print(f"  {progress}: {done}/{len(rows)} materials", flush=True)
            tick = time.perf_counter()

    def predict_static(self, nodes: pd.DataFrame, *, progress: str | None = None) -> pd.DataFrame:
        """``nodes`` (``material_id``, ``pressure_GPa``) with the static enthalpy above the minimum of the model's
        static isotherm, int_0^P V dP (``pred_enthalpy_eV_per_atom``), and its volume (``pred_volume_A3_per_atom``)."""

        if not hasattr(self.model.head, "static_isotherm"):
            raise NotImplementedError("this model's head has no static isotherm")
        missing = {"material_id", "pressure_GPa"}.difference(nodes.columns)
        if missing:
            raise ValueError(f"nodes need columns {sorted(missing)}")
        absent = sorted(set(nodes.material_id) - set(self.index.index))
        if absent:
            raise KeyError(f"{len(absent)} materials are not in the cache, e.g. {absent[:5]}")
        nodes = nodes.reset_index(drop=True)
        enthalpy = np.full(len(nodes), np.nan)
        volume = np.full(len(nodes), np.nan)
        of_material = nodes.groupby("material_id", sort=False).indices
        pressure = torch.tensor(nodes.pressure_GPa.to_numpy(np.float32))
        pending: list[tuple[Any, np.ndarray]] = []
        pending_load = 0

        def flush() -> None:
            tick = time.perf_counter()
            coefficients = concat_coefficients([entry[0] for entry in pending])
            selected = np.concatenate([entry[1] for entry in pending])
            graph = np.concatenate(
                [np.full(len(entry[1]), i, dtype=np.int64) for i, entry in enumerate(pending)]
            )
            with torch.no_grad():
                out = self.model.head.static_isotherm(
                    coefficients,
                    pressure[torch.as_tensor(selected)].to(self.device),
                    torch.as_tensor(graph).to(self.device),
                )
            enthalpy[selected] = out.enthalpy_eV_per_atom.double().cpu().numpy()
            volume[selected] = out.volume_A3_per_atom.double().cpu().numpy()
            self.seconds["evaluate"] += time.perf_counter() - tick

        structures = itertools.chain.from_iterable(self._encoded(list(of_material), progress))
        for material, coefficients, n_atoms in structures:
            selected = of_material[material]
            pending.append((coefficients, selected))
            pending_load += n_atoms * len(selected)
            if pending_load >= self.max_atom_queries:
                flush()
                pending, pending_load = [], 0
        if pending:
            flush()
        result = nodes.copy()
        result["pred_enthalpy_eV_per_atom"] = enthalpy
        result["pred_volume_A3_per_atom"] = volume
        return result

    def _finish(self, queries: pd.DataFrame, outputs: dict[str, np.ndarray]) -> pd.DataFrame:
        result = queries.copy()
        for field, values in outputs.items():
            result[f"pred_{field}"] = values
        result["reference_energy_eV_per_atom"] = self.reference_energy(result.material_id)
        result["pred_g_eV_per_atom"] = (
            result["pred_gibbs_residual_eV_per_atom"] + result["reference_energy_eV_per_atom"]
        )
        return result


__all__ = [
    "OUTPUT_FIELDS",
    "CachePredictor",
    "checkpoint_base",
    "concat_coefficients",
    "evaluate_item",
    "load_model",
]
