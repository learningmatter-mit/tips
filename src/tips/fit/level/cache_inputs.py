"""Model inputs and graphs of the structures in the training cache, as tips.data.CachedQHADataset builds them, and the
splitting of structures into batches."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from tips.fit import catalog
from tips.fit.level.labels import log
from tips.model import encode_regions

SOURCES = {"cache": catalog.at("tip-0p1/evaluation-cache"), "sidecar": catalog.at("tip-0p1/evaluation-cache-sidecar"),
           "layers": catalog.at("tip-0p1/evaluation-cache-layers"), "l2": catalog.at("tip-0p1/evaluation-cache-l2")}


def chunk_embeddings(path: str, sources: dict = SOURCES, layers_dtype: type = np.float32) -> np.ndarray:
    """The UMA features [atoms, 9, 512] of the cache chunk ``path``: the final l <= 1 channels and the intermediate
    blocks (rounded to ``layers_dtype``), then the l = 2 channels padded with zeros to that width."""

    embeddings = np.asarray(np.load(Path(sources["cache"]) / path / "node_embeddings.npy"), dtype=np.float32)
    layers = np.load(Path(sources["layers"]) / path / "node_embeddings_layers.npy").astype(layers_dtype, copy=False)
    embeddings = np.concatenate((embeddings, layers.astype(np.float32, copy=False)), axis=2)
    l2 = np.asarray(np.load(Path(sources["l2"]) / path / "node_embeddings_l2.npy"))
    width = embeddings.shape[2]
    if l2.shape[2] < width:
        l2 = np.concatenate((l2, np.zeros((*l2.shape[:2], width - l2.shape[2]), dtype=l2.dtype)), axis=2)
    return np.concatenate((embeddings, l2.astype(embeddings.dtype)), axis=1)


def chunk_graphs(path: str, sources: dict = SOURCES, layers_dtype: type = np.float32) -> dict:
    """The embeddings and graphs of a cache chunk's structures; edges index the chunk's atoms."""

    cache = Path(sources["cache"]) / path
    node_ptr = np.load(cache / "node_ptr.npy").astype(np.int64)
    edge_ptr = np.load(cache / "edge_ptr.npy").astype(np.int64)
    offsets = np.repeat(node_ptr[:-1], np.diff(edge_ptr))  # the cache stores structure-local edges
    return {
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
        "embeddings": chunk_embeddings(path, sources, layers_dtype),
        "atomic_numbers": np.load(cache / "atomic_numbers.npy").astype(np.int64),
        "edge_index": np.load(cache / "edge_index.npy").astype(np.int64) + offsets[None, :],
        "edge_vectors_A": np.load(cache / "edge_vectors_A.npy").astype(np.float32),
    }


def chunk_inputs(path: str, sources: dict = SOURCES, layers_dtype: type = np.float32) -> dict:
    """chunk_graphs with the atoms' reference volumes and the material ids."""

    cache = Path(sources["cache"]) / path
    return {
        **chunk_graphs(path, sources, layers_dtype),
        "reference_volume_A3": np.load(Path(sources["sidecar"]) / path / "voronoi_volume_A3.npy").astype(np.float32),
        "material_ids": np.load(cache / "material_ids.npy").astype(str),
    }


def select_structures(data: dict, index: np.ndarray) -> dict:
    """The structures ``index`` (chunk rows) of a chunk's arrays, re-indexed."""

    node_ptr, edge_ptr = data["node_ptr"], data["edge_ptr"]
    counts, edge_counts = np.diff(node_ptr)[index], np.diff(edge_ptr)[index]
    atoms = np.concatenate([np.arange(node_ptr[i], node_ptr[i + 1]) for i in index])
    edges = np.concatenate([np.arange(edge_ptr[i], edge_ptr[i + 1]) for i in index])
    new_node_ptr = np.concatenate([[0], np.cumsum(counts)])
    out = {
        "node_ptr": new_node_ptr,
        "edge_ptr": np.concatenate([[0], np.cumsum(edge_counts)]),
        "edge_index": data["edge_index"][:, edges] + np.repeat(new_node_ptr[:-1] - node_ptr[index], edge_counts),
        "edge_vectors_A": data["edge_vectors_A"][edges],
    }
    for names, rows in ((("embeddings", "atomic_numbers", "reference_volume_A3"), atoms),
                        (("material_ids",), index)):
        out.update({name: data[name][rows] for name in names if name in data})
    return out


def batch_ranges(cost, budget: int):
    """(start, stop) of consecutive structures whose summed ``cost`` stays within ``budget`` (at least one each)."""

    cost = np.asarray(cost)
    start = 0
    while start < len(cost):
        stop, size = start + 1, int(cost[start])
        while stop < len(cost) and size + int(cost[stop]) <= budget:
            size += int(cost[stop])
            stop += 1
        yield start, stop
        start = stop


def batches(data: dict, budget: int = 8192, device: torch.device | str = "cpu"):
    """(start, stop, ThermoModel.encode's inputs) of consecutive structures of a chunk, at most ``budget`` atoms."""

    node_ptr, edge_ptr = data["node_ptr"], data["edge_ptr"]
    for start, stop in batch_ranges(np.diff(node_ptr), budget):
        a0, a1, e0, e1 = node_ptr[start], node_ptr[stop], edge_ptr[start], edge_ptr[stop]
        inputs = {
            "embeddings": torch.from_numpy(data["embeddings"][a0:a1]),
            "atomic_numbers": torch.from_numpy(data["atomic_numbers"][a0:a1]),
            "edge_index": torch.from_numpy(data["edge_index"][:, e0:e1] - a0),
            "edge_vectors": torch.from_numpy(data["edge_vectors_A"][e0:e1]),
            "batch": torch.repeat_interleave(torch.arange(stop - start),
                                             torch.as_tensor(np.diff(node_ptr[start:stop + 1]))),
        }
        if "reference_volume_A3" in data:
            inputs["reference_volume_A3"] = torch.from_numpy(data["reference_volume_A3"][a0:a1])
        yield start, stop, {key: value.to(device) for key, value in inputs.items()}


def structure_atoms(ptr: torch.Tensor, rows) -> torch.Tensor:
    """The atom indices of the structures ``rows`` in order (``ptr``: every structure's first atom, and the end)."""

    ids = torch.as_tensor(rows, dtype=torch.long)
    counts = ptr[ids + 1] - ptr[ids]
    offsets = torch.cumsum(counts, 0) - counts
    return torch.repeat_interleave(ptr[ids] - offsets, counts) + torch.arange(int(counts.sum()))


def structure_graph(counts: torch.Tensor) -> torch.Tensor:
    """Each atom's structure number in a batch of structures with ``counts`` atoms."""

    return torch.repeat_interleave(torch.arange(len(counts)), counts)


class CacheGraphs:
    """The edges of the structures of the stored adapter inputs (extract_adapter_inputs), which hold complete chunks with
    their rows in order: structure-local atom indices (int32) and vectors in A (float32)."""

    def __init__(self, cache: str | Path, chunk_paths, chunk_rows):
        t0 = time.time()
        paths, rows = np.asarray(chunk_paths).astype(str), np.asarray(chunk_rows, dtype=np.int64)
        index, vectors, counts, edge_counts = [], [], [], []
        start = 0
        for path in dict.fromkeys(paths.tolist()):
            chunk = Path(cache) / path
            counts.append(np.diff(np.load(chunk / "node_ptr.npy").astype(np.int64)))
            edge_counts.append(np.diff(np.load(chunk / "edge_ptr.npy").astype(np.int64)))
            stop = start + len(counts[-1])
            if not np.array_equal(rows[start:stop], np.arange(stop - start)) or not (paths[start:stop] == path).all():
                raise ValueError(f"{path}: the stored structures are not the chunk's rows in order")
            index.append(np.load(chunk / "edge_index.npy").astype(np.int32))
            vectors.append(np.load(chunk / "edge_vectors_A.npy").astype(np.float32))
            start = stop
        self.index = np.concatenate(index, axis=1)
        self.vectors = np.concatenate(vectors)
        self.counts = np.concatenate(counts)
        self.edge_counts = np.concatenate(edge_counts)
        self.edge_ptr = np.concatenate([[0], np.cumsum(self.edge_counts)])
        log(f"graphs of {len(self.counts)} structures: {int(self.counts.sum())} atoms, {self.index.shape[1]} edges "
            f"({time.time() - t0:.0f} s)")

    def edges(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """(edge_index [2, E], edge_vectors [E, 3]) of the batch of structures ``rows`` (stored indices)."""

        rows = np.asarray(rows, dtype=np.int64)
        ec, nc = self.edge_counts[rows], self.counts[rows]
        first = np.cumsum(ec) - ec
        take = np.repeat(self.edge_ptr[rows] - first, ec) + np.arange(int(ec.sum()))
        shift = np.repeat(np.cumsum(nc) - nc, ec)
        index = self.index[:, take].astype(np.int64) + shift[None, :]
        return torch.from_numpy(index), torch.from_numpy(self.vectors[take])

    def regions(self, config, rows, atomic_numbers: torch.Tensor, device) -> dict:
        """tips.model.encode_regions of the batch of structures ``rows`` (``atomic_numbers``: of its atoms, on
        ``device``)."""

        index, vectors = self.edges(rows)
        if int(self.counts[np.asarray(rows, dtype=np.int64)].sum()) != atomic_numbers.shape[0]:
            raise ValueError("atomic_numbers do not match the structures' atoms")
        return encode_regions(config, atomic_numbers, index.to(device), vectors.to(device))
