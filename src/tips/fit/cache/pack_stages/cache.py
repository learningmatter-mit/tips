"""The cache and finalize stages of from_pack: the training cache and its feature sidecars, chunk by chunk."""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from ase import Atoms

from tips.data import (
    CACHE_FORMAT_VERSION,
    CACHE_LABEL_FIELDS,
    SPECTRAL_NODE_ARRAYS,
    STATIC_NODE_ARRAYS,
)
from tips.fit.cache import build_l2_sidecar, build_layer_sidecar, prepare_cache
from tips.fit.cache.build_sidecar import chunk_voronoi_volumes
from tips.fit.cache.chunk_files import _existing_chunk_matches, _write_chunk, extract_features
from tips.fit.cache.files import atomic_save
from tips.fit.cache.qha_source import QHAData

from .folder import (
    CACHE,
    L2,
    LAYERS,
    SIDECAR,
    SPECTRAL_NODES,
    STATIC_NODES,
    Record,
    _materials,
    _matrix,
    _Pack,
    _ranges,
    _strings,
    dataset_path,
    log,
    read_layout,
    write_json,
)

LAYER_BLOCKS = (0, 1, 2)  # of uma-s-1p1
LAYER_DTYPE = "float32"
CACHE_STAGE_FILES = {
    SIDECAR: ("voronoi_volume_A3.npy", "cold_eos.npy", "cold_eos_valid.npy"),
    LAYERS: ("_SUCCESS.json", "node_embeddings_layers.npy"),
    L2: ("_SUCCESS.json", "node_embeddings_l2.npy"),
}


@dataclass(frozen=True)
class _Material:
    material_id: str
    melting_point_K: float | None


class PackStructures:
    """Structures of the pack, held as flat arrays."""

    def __init__(self, pack: _Pack, material_ids: Sequence[str]):
        lo, hi = min(material_ids), max(material_ids)
        table = pack.table("training/structures",
                           columns=["material_id", "atomic_numbers", "positions_A", "cell_A", "pbc"],
                           filter=(ds.field("material_id") >= lo) & (ds.field("material_id") <= hi))
        self.index = {m: i for i, m in enumerate(_strings(table.column("material_id")))}
        numbers = table.column("atomic_numbers").combine_chunks()
        positions = table.column("positions_A").combine_chunks()
        self.numbers = numbers.values.to_numpy(zero_copy_only=False).astype(np.int64)
        self.number_offsets = numbers.offsets.to_numpy()
        self.positions = positions.values.to_numpy(zero_copy_only=False).astype(np.float64)
        self.position_offsets = positions.offsets.to_numpy()
        self.cells = _matrix(table.column("cell_A"), np.float64).reshape(-1, 3, 3)
        self.pbc = _matrix(table.column("pbc"), np.bool_)

    def atoms(self, material_id: str):
        i = self.index[material_id]
        numbers = self.numbers[self.number_offsets[i]:self.number_offsets[i + 1]]
        positions = self.positions[self.position_offsets[i]:self.position_offsets[i + 1]].reshape(-1, 3)
        if positions.shape[0] != numbers.size:
            raise ValueError(f"{material_id}: positions and atomic numbers differ in length")
        atoms = Atoms(numbers=numbers, positions=positions, cell=self.cells[i], pbc=self.pbc[i])
        atoms.info["material_id"] = material_id
        return atoms


def chunk_labels(pack: _Pack, materials, material_ids: Sequence[str]):
    """QHA surfaces (None without QHA labels), reference energies and records of the materials of a chunk."""

    temperatures = pack.temperatures("training/qha/nodes")
    rows = materials.set_index("material_id").loc[list(material_ids)]
    lo, hi = min(material_ids), max(material_ids)
    nodes = pack.table("training/qha/nodes",
                       columns=["material_id", "node", "linear_strain", "volume_A3_per_atom",
                                "static_energy_eV_per_atom", "f_vib_eV_per_atom", "entropy_eV_per_atom_K"],
                       filter=(ds.field("material_id") >= lo) & (ds.field("material_id") <= hi))
    nodes = nodes.sort_by([("material_id", "ascending"), ("node", "ascending")])
    node_ids = _strings(nodes.column("material_id"))
    starts, stops = _ranges(node_ids, material_ids)
    strain = nodes.column("linear_strain").to_numpy()
    volume = nodes.column("volume_A3_per_atom").to_numpy()
    energy = nodes.column("static_energy_eV_per_atom").to_numpy()
    index = nodes.column("node").to_numpy()
    free = _matrix(nodes.column("f_vib_eV_per_atom")) if nodes.num_rows else np.zeros((0, temperatures.size))
    entropy = _matrix(nodes.column("entropy_eV_per_atom_K")) if nodes.num_rows else free
    values, records, references = [], [], []
    for material_id, a, b in zip(material_ids, starts, stops, strict=True):
        row = rows.loc[material_id]
        count = int(b - a)
        if bool(row.has_qha) != (count > 0) or count != int(row.node_count):
            raise ValueError(f"{material_id}: {count} QHA nodes, materials table has_qha {row.has_qha} and "
                             f"node_count {row.node_count}")
        if count:
            if not np.array_equal(index[a:b], np.arange(count)) or not np.all(np.diff(volume[a:b]) > 0.0):
                raise ValueError(f"{material_id}: QHA nodes not numbered by increasing volume")
            values.append(QHAData(
                temperatures_K=np.asarray(temperatures, dtype=np.float64),
                linear_strain=np.asarray(strain[a:b], dtype=np.float64),
                volume_A3_per_atom=np.asarray(volume[a:b], dtype=np.float64),
                energy_eV_per_atom=np.asarray(energy[a:b], dtype=np.float64),
                free_energy_eV_per_atom=np.ascontiguousarray(free[a:b].T, dtype=np.float64),
                entropy_eV_per_atom_K=np.ascontiguousarray(entropy[a:b].T, dtype=np.float64),
                heat_capacity_cv_eV_per_atom_K=np.zeros((0, count)),
            ))
        else:
            values.append(None)
        melting = float(row.melting_estimate_K)
        records.append(_Material(material_id, melting if math.isfinite(melting) else None))
        references.append(float(row.reference_energy_eV_per_atom))
    return values, references, records


def write_cache_chunk(out: Path, record: Record, pack: _Pack, structures: PackStructures, materials,
                      relative: str, material_ids: Sequence[str], extractor, batch_size: int) -> bool:
    """Write a cache chunk. Returns False if it was there."""

    path = dataset_path(out, CACHE) / relative
    if _existing_chunk_matches(path, list(material_ids), record.configuration_digest):
        return False
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atoms = [structures.atoms(m) for m in material_ids]
    qha_values, references, records = chunk_labels(pack, materials, material_ids)
    embeddings, energies = extract_features(extractor, atoms, batch_size)
    _write_chunk(chunk_path=path, records=records, structures=atoms, qha_values=qha_values, embeddings=embeddings,
                 static_energy_eV=energies, cutoff_A=record.cutoff_A,
                 configuration_digest=record.configuration_digest, reference_energies=references)
    return True


def write_sidecar_chunk(out: Path, materials, relative: str, material_ids: Sequence[str]) -> bool:
    """Write the Voronoi volumes and the static Vinet fits of a chunk. Returns False if they were there."""

    root = dataset_path(out, SIDECAR) / relative
    if all((root / name).is_file() for name in CACHE_STAGE_FILES[SIDECAR]):
        return False
    rows = materials.set_index("material_id").loc[list(material_ids)]
    voronoi, _ = chunk_voronoi_volumes(dataset_path(out, CACHE) / relative)
    cold = rows[["cold_volume_A3_per_atom", "cold_bulk_modulus_GPa", "cold_bulk_derivative"]].to_numpy(np.float64)
    atomic_save(root / "cold_eos.npy", cold)
    atomic_save(root / "cold_eos_valid.npy", rows.cold_eos_valid.to_numpy(bool))
    atomic_save(root / "voronoi_volume_A3.npy", voronoi)
    return True


def write_feature_chunk(out: Path, foundation, relative: str, max_atoms: int) -> list[str]:
    """Write the block features and the l = 2 channels of a chunk where they are missing, and return their names."""

    cache_root = dataset_path(out, CACHE)
    written = []
    if not (dataset_path(out, LAYERS) / relative / "_SUCCESS.json").exists():
        build_layer_sidecar.build_chunk(foundation, list(LAYER_BLOCKS), cache_root, dataset_path(out, LAYERS), relative,
                                        max_atoms, LAYER_DTYPE)
        written.append("layers")
    if not (dataset_path(out, L2) / relative / "_SUCCESS.json").exists():
        build_l2_sidecar.build_chunk(foundation, cache_root, dataset_path(out, L2), relative, max_atoms)
        written.append("l2")
    return written


def _cache_stage_missing(out: Path, record: Record, relative: str, material_ids: Sequence[str]) -> list[str]:
    """Datasets of the cache stage that a chunk lacks."""

    missing = [] if _existing_chunk_matches(dataset_path(out, CACHE) / relative, list(material_ids),
                                            record.configuration_digest) else [CACHE]
    return missing + [name for name, files in CACHE_STAGE_FILES.items()
                      if not all((dataset_path(out, name) / relative / f).is_file() for f in files)]


def build_cache(out: Path, *, shard: int = 0, shards: int = 1, device: str = "cuda", batch_size: int = 8,
                max_atoms: int = 4096) -> dict[str, int]:
    """Write the missing chunks of one shard of the cache and of its feature sidecars, and count them."""

    if not 0 <= shard < shards:
        raise SystemExit(f"--shard {shard} must lie in [0, --shards {shards})")
    out = Path(out)
    record = Record.read(out)
    pack = _Pack(record.pack)
    layout = read_layout(out)
    mine = layout[shard::shards]
    counts = {"chunks": len(mine), "cache": 0, "sidecar": 0, "layers": 0, "l2": 0}
    if not mine:
        return counts
    missing = {relative: _cache_stage_missing(out, record, relative, ids) for relative, ids in mine}
    mine = [(relative, ids) for relative, ids in mine if missing[relative]]
    if not mine:
        return counts
    prepare_cache._configure_artifact_paths()
    ids = [m for _, chunk in mine for m in chunk]
    structures = PackStructures(pack, ids)
    _, materials = _materials(pack, ids)
    extractor = prepare_cache.FairchemFeatureExtractor(
        model_name=record.model_name, task_name=record.task_name, device=device)
    for count, (relative, material_ids) in enumerate(mine, start=1):
        began = time.time()
        counts["cache"] += write_cache_chunk(out, record, pack, structures, materials, relative, material_ids,
                                             extractor, batch_size)
        counts["sidecar"] += write_sidecar_chunk(out, materials, relative, material_ids)
        for name in write_feature_chunk(out, extractor.foundation, relative, max_atoms):
            counts[name] += 1
        log(f"cache: shard {shard}/{shards} {relative} ({count}/{len(mine)}, {len(material_ids)} structures) "
            f"{time.time() - began:.0f} s")
    return counts


def missing_chunks(out: Path, layout, record: Record) -> dict[str, list[str]]:
    """Chunks that each dataset lacks."""

    nodes = {STATIC_NODES: tuple(f"{name}.npy" for name in STATIC_NODE_ARRAYS),
             SPECTRAL_NODES: tuple(f"{name}.npy" for name in SPECTRAL_NODE_ARRAYS)}
    missing: dict[str, list[str]] = {}
    for relative, ids in layout:
        absent = _cache_stage_missing(out, record, relative, ids)
        absent += [name for name, files in nodes.items()
                   if not all((dataset_path(out, name) / relative / f).is_file() for f in files)]
        for name in absent:
            missing.setdefault(name, []).append(relative)
    return missing


def finalize(out: Path) -> dict[str, Any]:
    """Write the manifests of the cache and of its sidecars once every chunk is there."""

    out = Path(out)
    record = Record.read(out)
    layout = read_layout(out)
    missing = missing_chunks(out, layout, record)
    if missing:
        summary = {name: f"{len(chunks)} chunks, e.g. {chunks[0]}" for name, chunks in missing.items()}
        raise SystemExit(f"chunks missing (run --stage cache for every shard first): {summary}")
    cache_root = dataset_path(out, CACHE)
    split = pq.read_table(cache_root / "split_manifest.parquet").to_pandas()
    alignment = np.concatenate([np.load(cache_root / relative / "foundation_alignment_error_eV_per_atom.npy")
                                for relative, _ in layout])
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": record.configuration_digest,
        "source": {"pack": str(record.pack), "builder": "tips.fit.cache.from_pack",
                   "split": "the pack's splits and structural clusters (training/structures)",
                   "labels": "the pack's QHA nodes and reference energies (training/qha)"},
        "raw_record_count": len(split),
        "record_count": len(split),
        "excluded_record_count": 0,
        "cluster_count": int(split.representative_id.nunique()),
        "split_counts": {name: int((split.split == name).sum()) for name in ("train", "validation", "test")},
        "md_only_records": int((~split.has_qha).sum()),
        "model_name": record.model_name,
        "task_name": record.task_name,
        "cutoff_A": record.cutoff_A,
        "foundation_alignment": {"is_filter": False,
                                 "maximum_absolute_error_eV_per_atom": float(np.abs(alignment).max())},
        "split_manifest": "split_manifest.parquet",
        "chunks": [{"path": relative, "record_count": len(ids)} for relative, ids in layout],
        "label_fields": list(CACHE_LABEL_FIELDS),
        "query_specs": prepare_cache.query_specs(),
    }
    write_json(cache_root / "manifest.json", manifest)
    write_json(dataset_path(out, SIDECAR) / "manifest.json", {
        "format_version": 1, "cache_root": str(cache_root), "cache_configuration_digest": record.configuration_digest,
        "chunks": [relative for relative, _ in layout],
        "arrays": {
            "voronoi_volume_A3": "per-atom periodic Voronoi volume of the relaxed input (A^3)",
            "cold_eos": "static Vinet [V0 (A^3/atom), B0 (GPa), B'] (the data pack's training/qha/materials)",
            "cold_eos_valid": "the static fit passes its quality gates (the data pack's training/qha/materials)",
        },
    })
    common = ["--cache-root", str(cache_root), "--model-name", record.model_name, "--task-name", record.task_name]
    build_layer_sidecar.main([*common, "--output-root", str(dataset_path(out, LAYERS)), "--dtype", LAYER_DTYPE,
                              "--blocks", *map(str, LAYER_BLOCKS), "--finalize"])
    build_l2_sidecar.main([*common, "--output-root", str(dataset_path(out, L2)), "--finalize"])
    log(f"finalize: {len(split)} materials in {len(layout)} chunks")
    return {"materials": len(split), "chunks": len(layout)}
