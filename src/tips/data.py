"""The training cache: schema, dataset over memory-mapped chunks, and batch collation."""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

# Used when no cache is named, relative to the working directory.
DEFAULT_CACHE_ROOT = Path("training-cache")
CACHE_FORMAT_VERSION = 3

VALIDATION_TEMPERATURES_K = np.concatenate(
    (
        np.asarray([5.0], dtype=np.float64),
        np.arange(100.0, 4000.0, 100.0, dtype=np.float64),
        np.asarray([3995.0], dtype=np.float64),
    )
)
TEST_TEMPERATURES_K = np.arange(5.0, 4000.0, 5.0, dtype=np.float64)
EVALUATION_PRESSURES_GPA = np.arange(0.0, 40.0 + 0.5, 5.0, dtype=np.float64)

# Optional companions of a cache (each written by a tips.fit.cache module) hold arrays in the same chunk layout.
# Sidecar (build_sidecar):
#   voronoi_volume_A3  [atoms]          Voronoi volumes of the relaxed structure
#   cold_eos           [structures, 3]  static Vinet fit V0 (A^3/atom), B0 (GPa), B'
#   cold_eos_valid     [structures]     whether the fit passes the quality checks
SIDECAR_ARRAYS = ("voronoi_volume_A3", "cold_eos", "cold_eos_valid")
COLD_EOS_FIELDS = ("cold_volume_A3_per_atom", "cold_log_bulk_modulus", "cold_bulk_derivative")
# Static nodes (build_static_nodes), relaxed structures under compression, with pointers [structures + 1]:
#   pressure, volume and enthalpy E + P V - E_center  [nodes]
STATIC_NODE_ARRAYS = (
    "static_node_ptr",
    "static_node_pressure_GPa",
    "static_node_volume_A3_per_atom",
    "static_node_enthalpy_eV_per_atom",
)
STATIC_NODE_FIELDS = STATIC_NODE_ARRAYS[1:]
# Spectral nodes (build_spectral_nodes), harmonic phonon moments at the stable QHA nodes, with pointers:
#   static pressure, volume and the flag of the zero-strain node  [nodes]
#   log_energy <ln(hbar w / eV)>, mean_energy <hbar w>, square_energy <(hbar w)^2>  [nodes]
#   entropy  [nodes, SPECTRAL_TEMPERATURES_K]
SPECTRAL_NODE_ARRAYS = (
    "spectral_node_ptr",
    "spectral_node_pressure_GPa",
    "spectral_node_volume_A3_per_atom",
    "spectral_node_center",
    "spectral_node_log_energy",
    "spectral_node_mean_energy_eV",
    "spectral_node_square_energy_eV2",
    "spectral_node_entropy_eV_per_atom_K",
)
SPECTRAL_NODE_FIELDS = SPECTRAL_NODE_ARRAYS[1:]
SPECTRAL_TEMPERATURES_K = (50.0, 100.0, 200.0, 300.0)
# Minimum harmonic frequency of the relaxed structure (build_instability_labels): table column and item field.
INSTABILITY_FREQUENCY_COLUMN = "center_min_freq_THz"
INSTABILITY_ITEM_FIELD = "instability_min_frequency_THz"
# F_MD - F_classical-QHA (eV/atom) at each query of a provider with md_anharmonic_target_path, NaN without a target.
MD_ANHARMONIC_TARGET_FIELD = "query_md_anharmonic_target_eV_per_atom"

# Roles of the two items of a polymorph pair (tips.training.PolymorphPairSampler), which have queries at shared states
# only: MD states, or QHA states in the QHA pair stream.
POLYMORPH_MD_ANCHOR, POLYMORPH_MD_PARTNER, POLYMORPH_QHA_ANCHOR, POLYMORPH_QHA_PARTNER = range(4)

CACHE_LABEL_FIELDS = (
    "gibbs_residual_eV_per_atom",
    "volume_A3_per_atom",
    "entropy_eV_per_atom_K",
    "heat_capacity_cp_eV_per_atom_K",
    "bulk_modulus_GPa",
    "thermal_expansion_1_per_K",
)


@dataclass(frozen=True, slots=True)
class CachedQHAPrimitives:
    """QHA free-energy surface of one material: energies over volume, F and S over ``[temperature, volume]``."""

    temperatures_K: npt.NDArray[np.float64]
    volume_A3_per_atom: npt.NDArray[np.float64]
    energy_eV_per_atom: npt.NDArray[np.float64]
    free_energy_eV_per_atom: npt.NDArray[np.float64]
    entropy_eV_per_atom_K: npt.NDArray[np.float64]
    reference_energy_eV_per_atom: float


class CachedQueryProvider(Protocol):
    """Queries and labels of a draw: query_temperature_K, query_pressure_GPa, targets, target_valid, optional fields.

    Polymorph-pair draws also pass ``polymorph=(partner material id, role)``.
    """

    def __call__(
        self,
        primitives: CachedQHAPrimitives,
        *,
        material_id: str,
        sample_index: int,
        draw_index: int,
        query_kind: str,
        query_spec: Mapping[str, Any],
    ) -> Mapping[str, npt.NDArray[Any]]: ...


# Open chunks per dataset and loader worker, enough for every chunk of a cache: reopening the ~26 memory maps of a chunk
# takes 20-60 ms on a network filesystem.
MAXIMUM_OPEN_CHUNKS = 1024
_CHUNK_ARRAYS = (
    "node_ptr",
    "atomic_numbers",
    "node_embeddings",
    "positions_A",
    "cells_A",
    "pbc",
    "edge_ptr",
    "edge_index",
    "edge_vectors_A",
    "cell_offsets",
    "static_energy_eV_per_atom",
    "qha_reference_energy_eV_per_atom",
    "foundation_alignment_error_eV_per_atom",
    "melting_point_K",
    "qha_temperature_ptr",
    "qha_volume_ptr",
    "qha_surface_ptr",
    "qha_temperatures_K",
    "qha_volume_A3_per_atom",
    "qha_energy_eV_per_atom",
    "qha_free_energy_eV_per_atom",
    "qha_entropy_eV_per_atom_K",
)
_REQUIRED_QUERY_FIELDS = {"query_temperature_K", "query_pressure_GPa", "targets", "target_valid"}


def _load(path: Path) -> npt.NDArray[Any]:
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _span(pointers: npt.NDArray[Any], row: int) -> slice:
    """The slice of ``row`` in an array with cumulative ``pointers``."""

    start, stop = map(int, pointers[row : row + 2])
    return slice(start, stop)


class CachedQHADataset:
    """The structures of one split of a cache, with queries and labels from ``query_provider``.

    An index is a row, ``(row, draw)`` or a polymorph-pair item ``(row, draw, partner row, role)``. ``query_grid``
    "raw" needs no query specification in the manifest. The optional roots and tables add the companions of the cache
    to the items.
    """

    def __init__(
        self,
        cache_root: str | os.PathLike[str] = DEFAULT_CACHE_ROOT,
        *,
        split: str,
        query_grid: str = "train",
        query_provider: CachedQueryProvider | None = None,
        as_torch: bool = True,
        maximum_open_chunks: int = MAXIMUM_OPEN_CHUNKS,
        sidecar_root: str | os.PathLike[str] | None = None,
        l2_root: str | os.PathLike[str] | None = None,
        layers_root: str | os.PathLike[str] | None = None,
        require_qha: bool = False,
        static_nodes_root: str | os.PathLike[str] | None = None,
        instability_labels: str | os.PathLike[str] | None = None,
        spectral_nodes_root: str | os.PathLike[str] | None = None,
    ):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test.")
        if query_grid not in {"train", "evaluation", "validation", "test", "raw"}:
            raise ValueError("query_grid must be train, evaluation, validation, test, or raw.")
        if query_grid == "train":
            if split != "train":
                raise ValueError("The dynamic training query mode requires split='train'.")
            query_kind = "train"
        elif query_grid == "evaluation":
            if split not in {"validation", "test"}:
                raise ValueError("Evaluation queries require validation or test split.")
            query_kind = split
        else:
            query_kind = query_grid

        self.cache_root = Path(cache_root)
        with (self.cache_root / "manifest.json").open(encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        if int(self.manifest.get("format_version", -1)) != CACHE_FORMAT_VERSION:
            raise ValueError("Unsupported cache manifest format.")
        self.query_grid = query_grid
        self.query_kind = query_kind
        self.query_provider = query_provider
        self.query_spec = dict(self.manifest.get("query_specs", {}).get(query_kind, {}))
        if query_kind != "raw" and not self.query_spec:
            raise ValueError(f"Cache manifest has no query specification for {query_kind!r}.")
        self.as_torch = bool(as_torch)
        self.maximum_open_chunks = max(1, int(maximum_open_chunks))
        self.sidecar_root, _ = self._companion("Sidecar", sidecar_root)
        # l = 2 channels are appended along the component axis, block outputs along the feature axis: items have
        # [atoms, 4 or 9, embedding_dim * (1 + blocks)] features. The l = 2 channels of the last block are zero-padded.
        self.l2_root, _ = self._companion("l = 2 sidecar", l2_root)
        self.layers_root, _ = self._companion("Layer sidecar", layers_root)
        self.static_nodes_root, _ = self._companion("Static-node table", static_nodes_root)
        self.spectral_nodes_root, spectral = self._companion("Spectral-node table", spectral_nodes_root)
        if spectral is not None and tuple(spectral.get("temperatures_K", ())) != SPECTRAL_TEMPERATURES_K:
            raise ValueError("Spectral nodes were built for other entropy temperatures.")
        self.instability_frequency: dict[str, float] | None = None
        if instability_labels is not None:
            self.instability_frequency = _material_values(instability_labels, INSTABILITY_FREQUENCY_COLUMN)
        split_path = self.cache_root / self.manifest["split_manifest"]
        columns = ["material_id", "representative_id", "cluster_size", "split", "chunk_path", "chunk_row"]
        # Only caches with MD-only materials (no QHA arrays) have this flag.
        if "has_qha" in pq.read_schema(split_path).names:
            columns.append("has_qha")
        table = pq.read_table(split_path, columns=columns, filters=[("split", "=", split)])
        self.rows = table.to_pylist()
        if require_qha:
            self.rows = [row for row in self.rows if row.get("has_qha", True)]
        self.rows.sort(key=lambda row: row["material_id"])
        self.representative_ids = tuple(str(row["representative_id"]) for row in self.rows)
        self._chunks: OrderedDict[str, dict[str, npt.NDArray[Any]]] = OrderedDict()

    def _companion(
        self, name: str, root: str | os.PathLike[str] | None
    ) -> tuple[Path, dict[str, Any]] | tuple[None, None]:
        """Root and manifest of an optional companion, which must belong to this cache."""

        if root is None:
            return None, None
        path = Path(root)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("cache_configuration_digest") != self.manifest.get("configuration_digest"):
            raise ValueError(f"{name} was built for a different cache configuration.")
        return path, manifest

    def __len__(self) -> int:
        return len(self.rows)

    def _chunk(self, relative_path: str) -> dict[str, npt.NDArray[Any]]:
        if relative_path in self._chunks:
            self._chunks.move_to_end(relative_path)
            return self._chunks[relative_path]
        arrays = {name: _load(self.cache_root / relative_path / f"{name}.npy") for name in _CHUNK_ARRAYS}
        if self.sidecar_root is not None:
            for name in SIDECAR_ARRAYS:
                arrays[f"sidecar_{name}"] = _load(self.sidecar_root / relative_path / f"{name}.npy")
        if self.layers_root is not None:
            path = self.layers_root / relative_path / "node_embeddings_layers.npy"
            arrays["layer_node_embeddings"] = _load(path)
        if self.l2_root is not None:
            arrays["l2_node_embeddings"] = _load(self.l2_root / relative_path / "node_embeddings_l2.npy")
        for root, names in (
            (self.static_nodes_root, STATIC_NODE_ARRAYS),
            (self.spectral_nodes_root, SPECTRAL_NODE_ARRAYS),
        ):
            if root is not None:
                arrays.update({name: _load(root / relative_path / f"{name}.npy") for name in names})
        self._chunks[relative_path] = arrays
        while len(self._chunks) > self.maximum_open_chunks:
            self._chunks.popitem(last=False)
        return arrays

    @staticmethod
    def _tensor(array: npt.ArrayLike):
        import torch

        return torch.from_numpy(np.array(array, copy=True))

    @staticmethod
    def _primitives(chunk: Mapping[str, npt.NDArray[Any]], chunk_row: int) -> CachedQHAPrimitives:
        temperatures = _span(chunk["qha_temperature_ptr"], chunk_row)
        volumes = _span(chunk["qha_volume_ptr"], chunk_row)
        surface = _span(chunk["qha_surface_ptr"], chunk_row)
        shape = (temperatures.stop - temperatures.start, volumes.stop - volumes.start)
        if surface.stop - surface.start != shape[0] * shape[1]:
            raise ValueError("Cached QHA surface pointers are inconsistent.")
        return CachedQHAPrimitives(
            temperatures_K=chunk["qha_temperatures_K"][temperatures],
            volume_A3_per_atom=chunk["qha_volume_A3_per_atom"][volumes],
            energy_eV_per_atom=chunk["qha_energy_eV_per_atom"][volumes],
            free_energy_eV_per_atom=chunk["qha_free_energy_eV_per_atom"][surface].reshape(shape),
            entropy_eV_per_atom_K=chunk["qha_entropy_eV_per_atom_K"][surface].reshape(shape),
            reference_energy_eV_per_atom=float(chunk["qha_reference_energy_eV_per_atom"][chunk_row]),
        )

    def _embeddings(self, chunk: Mapping[str, npt.NDArray[Any]], nodes: slice) -> npt.NDArray[Any]:
        """Cached features, with the block outputs and the l = 2 channels appended if they are used."""

        features = chunk["node_embeddings"][nodes]
        if self.layers_root is not None:
            layers = np.asarray(chunk["layer_node_embeddings"][nodes], dtype=np.float32)
            features = np.concatenate((np.asarray(features, dtype=np.float32), layers), axis=2)
        if self.l2_root is not None:
            l2 = np.asarray(chunk["l2_node_embeddings"][nodes])
            missing = features.shape[2] - l2.shape[2]
            if missing > 0:
                l2 = np.concatenate((l2, np.zeros((*l2.shape[:2], missing), dtype=l2.dtype)), axis=2)
            features = np.concatenate((features, l2.astype(features.dtype)), axis=1)
        return features

    def _query(
        self, primitives: CachedQHAPrimitives, material_id: str, row: int, draw: int, polymorph: tuple[str, int] | None
    ) -> dict[str, Any]:
        """Queries and labels from the provider, with their shapes checked."""

        assert self.query_provider is not None
        extra: dict[str, Any] = {} if polymorph is None else {"polymorph": polymorph}
        provided = dict(
            self.query_provider(
                primitives,
                material_id=material_id,
                sample_index=row,
                draw_index=draw,
                query_kind=self.query_kind,
                query_spec=self.query_spec,
                **extra,
            )
        )
        missing = sorted(_REQUIRED_QUERY_FIELDS.difference(provided))
        if missing:
            raise ValueError(f"Query provider omitted fields: {missing}")
        count = int(np.shape(provided["query_temperature_K"])[0])
        labels = (count, len(CACHE_LABEL_FIELDS))
        for name, shape in (("query_pressure_GPa", (count,)), ("targets", labels), ("target_valid", labels)):
            if np.shape(provided[name]) != shape:
                raise ValueError(f"Query provider returned {name} with an inconsistent shape.")
        return provided

    def __getitem__(self, index: int | tuple[int, ...]) -> dict[str, Any]:
        partner_index = role = None
        if isinstance(index, tuple) and len(index) == 4:
            row_index, draw_index, partner_index, role = map(int, index)
        elif isinstance(index, tuple):
            row_index, draw_index = map(int, index)
        else:
            row_index = draw_index = int(index)
        row = self.rows[row_index]
        chunk = self._chunk(str(row["chunk_path"]))
        chunk_row = int(row["chunk_row"])
        nodes, edges = _span(chunk["node_ptr"], chunk_row), _span(chunk["edge_ptr"], chunk_row)
        material_id = str(row["material_id"])
        item: dict[str, Any] = {
            "material_id": material_id,
            "representative_id": str(row["representative_id"]),
            "cluster_size": int(row["cluster_size"]),
            "node_embeddings": self._embeddings(chunk, nodes),
            "atomic_numbers": chunk["atomic_numbers"][nodes],
            "positions_A": chunk["positions_A"][nodes],
            "cell_A": chunk["cells_A"][chunk_row],
            "pbc": chunk["pbc"][chunk_row],
            "edge_index": chunk["edge_index"][:, edges],
            "edge_vectors_A": chunk["edge_vectors_A"][edges],
            "cell_offsets": chunk["cell_offsets"][edges],
        }
        for name in (
            "static_energy_eV_per_atom",
            "qha_reference_energy_eV_per_atom",
            "foundation_alignment_error_eV_per_atom",
            "melting_point_K",
        ):
            item[name] = chunk[name][chunk_row]
        if self.sidecar_root is not None:
            item["reference_volume_A3"] = chunk["sidecar_voronoi_volume_A3"][nodes]
            item["cold_eos_targets"] = chunk["sidecar_cold_eos"][chunk_row]
            item["cold_eos_valid"] = chunk["sidecar_cold_eos_valid"][chunk_row]
        if self.static_nodes_root is not None:
            span = _span(chunk["static_node_ptr"], chunk_row) if role is None else slice(0)
            for name in STATIC_NODE_FIELDS:
                item[name] = np.asarray(chunk[name][span], dtype=np.float64)
        if self.spectral_nodes_root is not None:
            stream = role in (POLYMORPH_QHA_ANCHOR, POLYMORPH_QHA_PARTNER)
            span = _span(chunk["spectral_node_ptr"], chunk_row) if stream or role is None else slice(0)
            for name in SPECTRAL_NODE_FIELDS:
                dtype = np.bool_ if name == "spectral_node_center" else np.float64
                item[name] = np.asarray(chunk[name][span], dtype=dtype)
            # Role and key of an item of the QHA pair stream, for the pair differences (-1 for other items).
            item["spectral_pair"] = np.asarray([role, draw_index] if stream else [-1, -1], dtype=np.int64)
        if self.instability_frequency is not None:
            item[INSTABILITY_ITEM_FIELD] = np.float64(self.instability_frequency.get(material_id, math.nan))
        primitives = self._primitives(chunk, chunk_row)
        if self.query_provider is None:
            item["qha_primitives"] = primitives
        else:
            polymorph = None if partner_index is None else (str(self.rows[partner_index]["material_id"]), role)
            item.update(self._query(primitives, material_id, row_index, draw_index, polymorph))
        if self.as_torch:
            for key, value in tuple(item.items()):
                if isinstance(value, (np.ndarray, np.generic)):
                    item[key] = self._tensor(value)
        return item


def _material_values(path: str | os.PathLike[str], column: str) -> dict[str, float]:
    """The value of ``column`` for every material id of a table, NaN for a missing one."""

    table = pq.read_table(path, columns=["material_id", column]).to_pydict()
    return {
        str(material): math.nan if value is None else float(value)
        for material, value in zip(table["material_id"], table[column], strict=True)
    }


def _graph_index(counts: Sequence[int]) -> Any:
    """The sample index of every entry, for ``counts`` entries per sample."""

    import torch

    return torch.repeat_interleave(
        torch.arange(len(counts), dtype=torch.long), torch.as_tensor(counts, dtype=torch.long)
    )


def collate_cached_qha(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Batch of graphs and queries. ``node_to_graph`` and ``query_to_graph`` map atoms and queries to the samples."""

    import torch

    if not samples:
        raise ValueError("Cannot collate an empty sample list.")
    first = samples[0]
    missing = sorted(_REQUIRED_QUERY_FIELDS.difference(first))
    if missing:
        raise ValueError(f"Cached samples need an external query provider before collation; missing={missing}.")

    def cat(name: str, dtype: Any = None) -> Any:
        return torch.cat([sample[name] if dtype is None else sample[name].to(dtype=dtype) for sample in samples])

    def stack(name: str, dtype: Any = None) -> Any:
        return torch.stack([sample[name] if dtype is None else sample[name].to(dtype=dtype) for sample in samples])

    node_counts = [int(sample["atomic_numbers"].shape[0]) for sample in samples]
    query_counts = [int(sample["query_temperature_K"].shape[0]) for sample in samples]
    node_offsets = np.cumsum([0, *node_counts[:-1]], dtype=np.int64)
    query_offsets = np.cumsum([0, *query_counts[:-1]], dtype=np.int64)
    edges = [
        sample["edge_index"].to(dtype=torch.long) + int(offset)
        for sample, offset in zip(samples, node_offsets, strict=True)
    ]
    batch = {
        "material_id": [str(sample["material_id"]) for sample in samples],
        "representative_id": [str(sample["representative_id"]) for sample in samples],
        "cluster_size": torch.as_tensor([int(sample["cluster_size"]) for sample in samples], dtype=torch.long),
        "node_embeddings": cat("node_embeddings"),
        "atomic_numbers": cat("atomic_numbers", torch.long),
        "positions_A": cat("positions_A"),
        "node_to_graph": _graph_index(node_counts),
        "cell_A": stack("cell_A"),
        "pbc": stack("pbc"),
        "edge_index": torch.cat(edges, dim=1),
        "edge_vectors_A": cat("edge_vectors_A"),
        "cell_offsets": cat("cell_offsets"),
        "static_energy_eV_per_atom": stack("static_energy_eV_per_atom"),
        "qha_reference_energy_eV_per_atom": stack("qha_reference_energy_eV_per_atom"),
        "foundation_alignment_error_eV_per_atom": stack("foundation_alignment_error_eV_per_atom"),
        "melting_point_K": stack("melting_point_K"),
        "query_temperature_K": cat("query_temperature_K"),
        "query_pressure_GPa": cat("query_pressure_GPa"),
        "query_to_graph": _graph_index(query_counts),
        "targets": cat("targets"),
        "target_valid": cat("target_valid", torch.bool),
    }
    if "reference_volume_A3" in first:
        batch["reference_volume_A3"] = cat("reference_volume_A3", torch.float32)
        batch["cold_eos_targets"] = stack("cold_eos_targets", torch.float32)
        batch["cold_eos_valid"] = stack("cold_eos_valid", torch.bool)
    if INSTABILITY_ITEM_FIELD in first:
        batch[INSTABILITY_ITEM_FIELD] = stack(INSTABILITY_ITEM_FIELD, torch.float32)
    if "static_node_pressure_GPa" in first:
        for name in STATIC_NODE_FIELDS:
            batch[name] = cat(name, torch.float32)
        counts = [int(sample["static_node_pressure_GPa"].shape[0]) for sample in samples]
        batch["static_node_to_graph"] = _graph_index(counts)
    if "spectral_node_pressure_GPa" in first:
        batch.update(_spectral_node_batch(samples))
    if "md_pair_local_index" in first:
        pairs = [
            sample["md_pair_local_index"].to(dtype=torch.long).reshape(-1, 2) + int(offset)
            for sample, offset in zip(samples, query_offsets, strict=True)
        ]
        batch["md_pair_query_index"] = torch.cat(pairs)
        for name in ("md_dg", "md_v0", "md_v"):
            batch[name] = cat(name, torch.float32)
    if any("polymorph_local_index" in sample for sample in samples):
        batch.update(_polymorph_pair_batch(samples, query_offsets))
    batch["query_mode"] = (
        cat("query_mode", torch.long)
        if "query_mode" in first
        else torch.zeros_like(batch["query_to_graph"])
    )
    # Fields with one value per query that only some samples of a batch may have.
    for name, dtype, fill in (
        ("query_generation_failed", torch.bool, False),
        (MD_ANHARMONIC_TARGET_FIELD, torch.float32, math.nan),
    ):
        if any(name in sample for sample in samples):
            batch[name] = torch.cat(
                [
                    torch.as_tensor(sample[name]).to(dtype=dtype)
                    if name in sample
                    else torch.full((count,), fill, dtype=dtype)
                    for sample, count in zip(samples, query_counts, strict=True)
                ]
            )
    return batch


def _polymorph_pair_batch(
    samples: Sequence[Mapping[str, Any]], query_offsets: npt.NDArray[np.int64]
) -> dict[str, Any]:
    """Match the anchor (role 0) and partner (role 1) queries of a batch by ``polymorph_key``.

    ``polymorph_pair_query_index`` holds the matched query indices ``[anchor, partner]``. ``polymorph_dg`` and ``_ds``
    are labeled differences partner - anchor of the Gibbs residual (eV/atom, without the difference of the static
    references) and the entropy (eV/atom/K), and ``polymorph_valid`` and ``polymorph_ds_valid`` tell whether both sides
    have a label. ``polymorph_qha_stream`` flags the rows of the QHA pair stream.
    """

    import torch

    rows, offsets = [], []
    for sample, offset in zip(samples, query_offsets, strict=True):
        if "polymorph_local_index" in sample:
            rows.append(sample)
            offsets.append(int(offset))
    local = [np.asarray(sample["polymorph_local_index"], dtype=np.int64) for sample in rows]

    def column(name: str, dtype: Any, missing: Any = None) -> npt.NDArray[Any]:
        values = [
            sample[name] if missing is None or name in sample else np.full(index.shape, missing)
            for sample, index in zip(rows, local, strict=True)
        ]
        return np.concatenate([np.asarray(value, dtype=dtype) for value in values])

    role, key = column("polymorph_role", np.int64), column("polymorph_key", np.int64)
    anchors, partners = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    _, first, second = np.intersect1d(key[anchors], key[partners], return_indices=True)
    anchor, partner = anchors[first], partners[second]

    def difference(name: str) -> npt.NDArray[np.float64]:
        values = column(name, np.float64, np.nan)
        return values[partner] - values[anchor]

    def both(name: str) -> Any:
        flags = column(name, np.bool_, False)
        return torch.as_tensor(flags[anchor] & flags[partner], dtype=torch.bool)

    index = np.concatenate([values + offset for values, offset in zip(local, offsets, strict=True)])
    return {
        "polymorph_pair_query_index": torch.as_tensor(
            np.stack((index[anchor], index[partner]), axis=1).reshape(-1, 2), dtype=torch.long
        ),
        "polymorph_dg": torch.as_tensor(difference("polymorph_residual"), dtype=torch.float32),
        "polymorph_valid": both("polymorph_valid"),
        "polymorph_ds": torch.as_tensor(np.nan_to_num(difference("polymorph_entropy")), dtype=torch.float32),
        "polymorph_ds_valid": both("polymorph_entropy_valid"),
        "polymorph_qha_stream": both("polymorph_stream"),
    }


def _spectral_node_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Spectral nodes of a batch (SPECTRAL_NODE_FIELDS and ``spectral_node_to_graph``).

    ``spectral_node_anchor`` flags the nodes of anchor draws. ``spectral_pair_node_index`` holds the center nodes
    ``[anchor, partner]`` of the QHA pairs whose two sides both have one.
    """

    import torch

    counts = [int(sample["spectral_node_pressure_GPa"].shape[0]) for sample in samples]
    out: dict[str, Any] = {}
    for name in SPECTRAL_NODE_FIELDS:
        values = [sample[name] for sample in samples]
        if name == "spectral_node_center":
            out[name] = torch.cat([value.to(dtype=torch.bool) for value in values])
            continue
        if name == "spectral_node_entropy_eV_per_atom_K":
            values = [value.reshape(-1, len(SPECTRAL_TEMPERATURES_K)) for value in values]
        out[name] = torch.cat(values).to(dtype=torch.float32)
    graph = _graph_index(counts)
    pairs = np.stack([np.asarray(sample["spectral_pair"]).reshape(2) for sample in samples])
    out["spectral_node_to_graph"] = graph
    out["spectral_node_anchor"] = torch.as_tensor(pairs[:, 0] < 0, dtype=torch.bool)[graph]
    offsets = np.cumsum([0, *counts[:-1]], dtype=np.int64)
    centers: dict[tuple[int, int], int] = {}
    for (role, key), offset, sample in zip(pairs.tolist(), offsets, samples, strict=True):
        found = np.flatnonzero(np.asarray(sample["spectral_node_center"], dtype=np.bool_).reshape(-1))
        if role >= 0 and found.size:
            centers[(key, role)] = int(offset + found[0])
    rows = [
        (node, centers[(key, POLYMORPH_QHA_PARTNER)])
        for (key, role), node in centers.items()
        if role == POLYMORPH_QHA_ANCHOR and (key, POLYMORPH_QHA_PARTNER) in centers
    ]
    out["spectral_pair_node_index"] = torch.as_tensor(
        np.asarray(rows, dtype=np.int64).reshape(-1, 2), dtype=torch.long
    )
    return out


__all__ = [
    "CACHE_FORMAT_VERSION",
    "CACHE_LABEL_FIELDS",
    "COLD_EOS_FIELDS",
    "DEFAULT_CACHE_ROOT",
    "EVALUATION_PRESSURES_GPA",
    "INSTABILITY_FREQUENCY_COLUMN",
    "INSTABILITY_ITEM_FIELD",
    "MD_ANHARMONIC_TARGET_FIELD",
    "POLYMORPH_MD_ANCHOR",
    "POLYMORPH_MD_PARTNER",
    "POLYMORPH_QHA_ANCHOR",
    "POLYMORPH_QHA_PARTNER",
    "SIDECAR_ARRAYS",
    "SPECTRAL_NODE_ARRAYS",
    "SPECTRAL_NODE_FIELDS",
    "SPECTRAL_TEMPERATURES_K",
    "STATIC_NODE_ARRAYS",
    "STATIC_NODE_FIELDS",
    "TEST_TEMPERATURES_K",
    "VALIDATION_TEMPERATURES_K",
    "CachedQHADataset",
    "CachedQHAPrimitives",
    "CachedQueryProvider",
    "collate_cached_qha",
]
