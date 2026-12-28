"""Synthetic QHA archives, caches and training configs for the tests of tips.data and tips.fit.cache."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tips.data import CACHE_FORMAT_VERSION, CachedQHAPrimitives
from tips.fit.cache.qha_source import (
    KB_EV_PER_K,
    CachedResponseProvider,
    QHAData,
    VinetParameters,
    vinet_energy,
)
from tips.model import ModelConfig
from tips.training import ExperimentConfig, LoaderConfig, OptimizerConfig, TrainingConfig

CHUNK = "rank-00000/chunk-000000"
LOADER = LoaderConfig(max_atoms=64, max_structures=2, num_workers=0, pin_memory=False)


def npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def qha_arrays(
    volume: np.ndarray | None = None, energy: np.ndarray | None = None, strain: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Archive arrays on a Vinet curve (V0 10 A^3, B0 1 eV/A^3, B' 4) with volume-independent thermal terms.

    F(T) = -2e-8 T^2 and S(T) = 4e-8 T, and the zero-point energy rises linearly with volume.
    """

    temperatures = np.arange(0.0, 4000.0 + 2.5, 5.0)
    volume = np.linspace(9.0, 11.0, 7) if volume is None else volume
    shape = (temperatures.size, volume.size)
    zero_point = 0.01 + 0.001 * (volume - 10.0)
    entropy = np.broadcast_to(4.0e-8 * temperatures[:, None], shape).copy()
    return {
        "temperatures_K": temperatures,
        "linear_strain": np.linspace(-0.03, 0.03, volume.size) if strain is None else strain,
        "volume_A3_per_atom": volume,
        "energy_ev_per_atom": (
            vinet_energy(volume, VinetParameters(-3.0, 10.0, 1.0, 4.0)) if energy is None else energy
        ),
        "free_energy_ev_per_atom": zero_point[None, :]
        + np.broadcast_to(-2.0e-8 * temperatures[:, None] ** 2, shape),
        "entropy_ev_per_atom_K": entropy,
        "heat_capacity_cv_ev_per_atom_K": entropy.copy(),
    }


def primitives_of(arrays: dict[str, np.ndarray]) -> CachedQHAPrimitives:
    qha = QHAData.from_arrays(arrays)
    return CachedQHAPrimitives(
        temperatures_K=qha.temperatures_K,
        volume_A3_per_atom=qha.volume_A3_per_atom,
        energy_eV_per_atom=qha.energy_eV_per_atom,
        free_energy_eV_per_atom=qha.free_energy_eV_per_atom,
        entropy_eV_per_atom_K=qha.entropy_eV_per_atom_K,
        reference_energy_eV_per_atom=float(qha.energy_eV_per_atom[qha.center_index]),
    )


def cached_primitives() -> CachedQHAPrimitives:
    return primitives_of(qha_arrays())


def primitives_without_qha(reference: float) -> CachedQHAPrimitives:
    empty, surface = np.zeros(0), np.zeros((0, 0))
    return CachedQHAPrimitives(empty, empty, empty, surface, surface, reference)


def draw(**changes: object) -> dict[str, object]:
    """Arguments of a provider call for a training draw."""

    arguments = {
        "material_id": "id-a",
        "sample_index": 3,
        "draw_index": 11,
        "query_kind": "train",
        "query_spec": {"pressure_range_GPa": [0.0, 40.0]},
    }
    return arguments | changes


def write_archive(root: Path) -> None:
    """A QHA archive: id-a has QHA labels, id-b only structures."""

    root.mkdir(parents=True, exist_ok=True)
    qha = npz_bytes(**qha_arrays())
    structures = npz_bytes(
        labels=np.asarray(["center_second", "forward_strain_p0100_second"]),
        numbers=np.asarray([14, 14], dtype=np.int64),
        positions=np.asarray([[[0.0] * 3, [1.0] * 3], [[0.0] * 3, [1.01] * 3]]),
        cells=np.asarray([np.eye(3) * 3.0, np.eye(3) * 3.03]),
        pbc=np.asarray([True, True, True]),
    )
    (root / "qha.bin").write_bytes(qha)
    (root / "structures.bin").write_bytes(structures)
    rows = {
        "row_index": [0, 1],
        "mpid": ["id-a", "id-b"],
        "composition": ["Si2", "C2"],
        "e_above_hull": [0.0, 0.1],
        "melting_point_value": [1687.0, 3900.0],
        "melting_point_error": [10.0, 20.0],
        "qha_available": [True, False],
        "qha_strain_count": pa.array([7, None], type=pa.int16()),
        "structure_count": pa.array([2, 2], type=pa.int16()),
        "supercell_natoms": [64, 64],
        "matrix_determinant": [32, 32],
        "structures_offset": [0, 0],
        "structures_length": [len(structures), len(structures)],
        "qha_offset": pa.array([0, None], type=pa.int64()),
        "qha_length": pa.array([len(qha), None], type=pa.int64()),
        "result_json": ["{}", "{}"],
    }
    pq.write_table(pa.table(rows), root / "records.parquet")


def write_cache(root: Path, splits: tuple[str, ...] = ("train", "train")) -> None:
    """A cache of one chunk with one material per split entry (id-a, id-b, ...) of 2 and 3 atoms in turn."""

    chunk = root / CHUNK
    chunk.mkdir(parents=True)
    count = len(splits)
    numbers = [[1, 8] if i % 2 == 0 else [6, 1, 1] for i in range(count)]
    edges = [[[0, 1], [1, 0]] if i % 2 == 0 else [[0, 1, 2], [1, 2, 0]] for i in range(count)]
    atoms = sum(map(len, numbers))
    node_ptr = np.cumsum([0, *map(len, numbers)])
    qha = QHAData.from_arrays(qha_arrays())
    temperatures, volumes = qha.temperatures_K.size, qha.volume_A3_per_atom.size
    arrays = {
        "node_ptr": node_ptr,
        "atomic_numbers": np.concatenate(numbers),
        "node_embeddings": np.zeros((atoms, 4, 128), dtype=np.float32),
        "positions_A": np.zeros((atoms, 3), dtype=np.float32),
        "cells_A": np.stack([np.eye(3)] * count).astype(np.float32),
        "pbc": np.ones((count, 3), dtype=np.bool_),
        "edge_ptr": node_ptr,
        "edge_index": np.concatenate([np.asarray(e) for e in edges], axis=1),
        "edge_vectors_A": np.zeros((atoms, 3), dtype=np.float32),
        "cell_offsets": np.zeros((atoms, 3), dtype=np.int32),
        "static_energy_eV_per_atom": np.linspace(-1.0, -2.0, count, dtype=np.float32),
        "qha_reference_energy_eV_per_atom": np.full(count, -3.0, dtype=np.float32),
        "foundation_alignment_error_eV_per_atom": np.linspace(2.0, 1.0, count, dtype=np.float32),
        "melting_point_K": np.linspace(1000.0, 2000.0, count, dtype=np.float32),
        "qha_temperature_ptr": temperatures * np.arange(count + 1),
        "qha_volume_ptr": volumes * np.arange(count + 1),
        "qha_surface_ptr": temperatures * volumes * np.arange(count + 1),
        "qha_temperatures_K": np.tile(qha.temperatures_K, count),
        "qha_volume_A3_per_atom": np.tile(qha.volume_A3_per_atom, count),
        "qha_energy_eV_per_atom": np.tile(qha.energy_eV_per_atom, count),
        "qha_free_energy_eV_per_atom": np.tile(qha.free_energy_eV_per_atom.reshape(-1), count),
        "qha_entropy_eV_per_atom_K": np.tile(qha.entropy_eV_per_atom_K.reshape(-1), count),
    }
    for name, value in arrays.items():
        np.save(chunk / f"{name}.npy", value)
    fixed = {"layout": "fixed_cartesian", "temperature_K": [1000.0], "pressure_GPa": [0.0]}
    write_split(root, [{"split": split} for split in splits])
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": "config-a",
        "split_manifest": "split_manifest.parquet",
        "chunks": [{"path": CHUNK, "record_count": count}],
        "query_specs": {
            "train": {
                "layout": "dynamic_paired",
                "temperature_source": "native_qha_interior",
                "pressure_range_GPa": [0.0, 40.0],
            },
            "validation": fixed,
            "test": fixed,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def write_split(root: Path, rows: list[dict[str, object]]) -> None:
    """The split manifest of a one-chunk cache. ``rows`` overrides the defaults of id-a, id-b, ..."""

    names = [f"id-{chr(ord('a') + i)}" for i in range(len(rows))]
    table = [
        {
            "material_id": name,
            "representative_id": name,
            "cluster_size": 1,
            "split": "train",
            "chunk_path": CHUNK,
            "chunk_row": i,
            **row,
        }
        for i, (name, row) in enumerate(zip(names, rows, strict=True))
    ]
    pq.write_table(pa.Table.from_pylist(table), root / "split_manifest.parquet")


def write_chunk_sidecar(root: Path, arrays: dict[str, np.ndarray], digest: str = "config-a") -> Path:
    """Arrays next to the chunk of :func:`write_cache`, with a manifest that names the cache."""

    chunk = root / CHUNK
    chunk.mkdir(parents=True)
    for name, value in arrays.items():
        np.save(chunk / f"{name}.npy", value)
    (root / "manifest.json").write_text(json.dumps({"cache_configuration_digest": digest}))
    return root


def write_static_nodes(root: Path) -> Path:
    """Static nodes for two materials: three of id-a and two of id-b."""

    return write_chunk_sidecar(
        root,
        {
            "static_node_ptr": np.asarray([0, 3, 5]),
            "static_node_pressure_GPa": np.asarray([0.0, 10.0, 30.0, 0.0, 20.0]),
            "static_node_volume_A3_per_atom": np.asarray([10.0, 9.4, 8.6, 10.0, 9.0]),
            "static_node_enthalpy_eV_per_atom": np.asarray([0.0, 0.6, 1.7, 0.0, 1.2]),
        },
    )


def md_gibbs(reference: float, temperature: float, theta: float, work: float = 0.0) -> float:
    """Gibbs energy (eV/atom) of a classical harmonic solid with the log-mean phonon temperature theta (K)."""

    return reference + 3.0 * KB_EV_PER_K * temperature * float(np.log(theta / temperature)) + work


def write_polymorph_pairs(path: Path, reference: float) -> dict[str, dict[float, float]]:
    """MD pairs of id-a and id-b at five states. Returns the Gibbs energies by temperature."""

    temperatures = [300.0, 600.0, 900.0, 1200.0, 1500.0]
    gibbs = {
        "id-a": {t: md_gibbs(reference, t, 150.0) for t in temperatures},
        "id-b": {t: md_gibbs(reference, t, 140.0) + 0.002 for t in temperatures},
    }
    pd.DataFrame(
        {
            "a": "id-a",
            "b": "id-b",
            "temperature_K": temperatures,
            "pressure_GPa": [0.0, 0.0, 5.0, 0.0, 0.0],
            "g_a_eV_per_atom": list(gibbs["id-a"].values()),
            "g_b_eV_per_atom": list(gibbs["id-b"].values()),
        }
    ).to_parquet(path)
    return gibbs


def training_provider(root: Path, **settings: object) -> CachedResponseProvider:
    return CachedResponseProvider(
        train_queries_per_material=2,
        base_seed=3,
        fixed_cache_root=root / "fixed-targets",
        lazy_fixed_splits=("validation",),
        **settings,
    )


def tiny_model(**settings: object) -> ModelConfig:
    return ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1, backend="torch", **settings)


def training_config(
    cache: Path, *, model: ModelConfig, max_steps: int, learning_rate: float = 1.0e-2,
    data: dict[str, object] | None = None, **training: object,
) -> ExperimentConfig:
    options = {"validation_interval": max_steps, "log_interval": 1} | training
    return ExperimentConfig(
        cache_root=cache,
        model=model,
        loader=LOADER,
        optimizer=OptimizerConfig(learning_rate=learning_rate),
        training=TrainingConfig(max_steps=max_steps, warmup_steps=0, **options),
        **(data or {}),
    )


def log_records(run: Path, event: str) -> list[dict]:
    lines = (run / "train.jsonl").read_text().splitlines()
    return [record for record in map(json.loads, lines) if record.get("event") == event]
