"""Build a training cache from a QHA archive: the feature and label chunks of each rank, then the split manifest.

    python -m tips.fit.cache.prepare_cache extract --output-root CACHE --dataset-root ARCHIVE [--rank R] [--device cuda]
    python -m tips.fit.cache.prepare_cache finalize --output-root CACHE
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
from ase import Atoms

from tips.clustering import build_structural_split
from tips.data import (
    CACHE_FORMAT_VERSION,
    CACHE_LABEL_FIELDS,
    DEFAULT_CACHE_ROOT,
    EVALUATION_PRESSURES_GPA,
    TEST_TEMPERATURES_K,
    VALIDATION_TEMPERATURES_K,
)
from tips.fit.cache.chunk_files import _existing_chunk_matches, _write_chunk, extract_features
from tips.fit.cache.files import (
    check_rank,
    rank_from_environment,
    read_ids,
    sha256_lines,
    world_size_from_environment,
    write_json,
    write_table,
)
from tips.fit.cache.qha_source import (
    DEFAULT_DATASET_ROOT,
    EOS_MAX_REFERENCE_VOLUME_RATIO,
    EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
    EOS_MIN_BULK_MODULUS_GPA,
    TRAIN_PRESSURE_RANGE_GPA,
    QHADataset,
)

FORMAT_VERSION = CACHE_FORMAT_VERSION


class FeatureExtractor(Protocol):
    def extract(self, atoms: Sequence[Atoms]) -> dict[str, Any]: ...


def _configure_artifact_paths() -> None:
    """Put the caches that the environment does not set in a temporary folder."""

    temporary_base = Path(os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR", "/tmp"))
    temporary_root = temporary_base / f"cache-rank-{rank_from_environment():05d}"
    temporary_root.mkdir(parents=True, exist_ok=True)
    cache_destinations = {
        "XDG_CACHE_HOME": temporary_root / "xdg",
        "TORCHINDUCTOR_CACHE_DIR": temporary_root / "torchinductor",
        "TRITON_CACHE_DIR": temporary_root / "triton",
    }
    for variable, destination in cache_destinations.items():
        if not os.environ.get(variable):
            destination.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(destination)
    os.environ["TMPDIR"] = str(temporary_root)


def _validate_output_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _configuration_digest(arguments: argparse.Namespace) -> str:
    configuration = {
        "format_version": FORMAT_VERSION,
        "dataset_root": str(arguments.dataset_root.expanduser().resolve()),
        "world_size": int(arguments.world_size),
        "max_records": arguments.max_records,
        "model_name": str(arguments.model_name),
        "task_name": str(arguments.task_name),
        "cutoff_A": float(arguments.cutoff),
        "extractor": arguments.extractor,
        "train_temperature_source": "native_qha_interior",
        "train_pressure_distribution": "continuous_uniform",
        "train_pressure_range_GPa": list(TRAIN_PRESSURE_RANGE_GPA),
        "validation_temperature_K": VALIDATION_TEMPERATURES_K.tolist(),
        "test_temperature_K": TEST_TEMPERATURES_K.tolist(),
        "evaluation_pressure_GPa": EVALUATION_PRESSURES_GPA.tolist(),
        "pressure_fit": "direct_vinet_of_e_plus_f_plus_pv",
        "entropy_source": "archive_interpolated_at_equilibrium_volume",
        "derivative_stencil": "adjacent_native_temperature_points",
        "zero_point_energy": "removed_per_volume",
        "residual_reference": "archive_center_static_energy",
        "maximum_eos_residual_norm_eV_per_atom": EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
        "minimum_bulk_modulus_GPa": EOS_MIN_BULK_MODULUS_GPA,
        "maximum_reference_volume_ratio": EOS_MAX_REFERENCE_VOLUME_RATIO,
    }
    md_only = getattr(arguments, "md_only_materials", None)
    if md_only is not None:
        configuration["md_only_materials_sha256"] = sha256_lines(read_ids(md_only))
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class FairchemFeatureExtractor:
    """Node embeddings and static energies of the frozen foundation model."""

    def __init__(self, *, model_name: str, task_name: str, device: str):
        from tips.foundation import FrozenFoundation

        self.foundation = FrozenFoundation(
            model_name=model_name,
            task_name=task_name,
            device=device,
        )

    def extract(self, atoms: Sequence[Atoms]) -> dict[str, Any]:
        batch = self.foundation.encode(atoms)
        counts = batch.atom_counts.detach().cpu().numpy()
        pointers = np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(counts)))
        embedding_array = batch.embeddings.detach().cpu().numpy()
        return {
            "node_embeddings": [embedding_array[start:stop] for start, stop in pairwise(pointers)],
            "static_energy_eV": batch.static_energy_eV.detach().cpu().numpy(),
        }


def _load_extractor(arguments: argparse.Namespace) -> FeatureExtractor:
    if arguments.extractor is None:
        return FairchemFeatureExtractor(
            model_name=arguments.model_name,
            task_name=arguments.task_name,
            device=arguments.device,
        )
    if ":" not in arguments.extractor:
        raise ValueError("--extractor must use MODULE:FACTORY syntax.")
    module_name, factory_name = arguments.extractor.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    extractor = factory(
        model_name=arguments.model_name,
        task_name=arguments.task_name,
        device=arguments.device,
    )
    if not hasattr(extractor, "extract"):
        raise TypeError("Extractor factory must return an object with extract(atoms).")
    return extractor


def extract_rank(arguments: argparse.Namespace) -> None:
    check_rank(arguments.rank, arguments.world_size)
    print(
        f"event=extract_start rank={arguments.rank} host={os.uname().nodename} "
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
        flush=True,
    )
    output_root = _validate_output_root(arguments.output_root)
    rank_path = output_root / f"rank-{arguments.rank:05d}"
    rank_path.mkdir(parents=True, exist_ok=True)
    configuration_digest = _configuration_digest(arguments)

    dataset = QHADataset(arguments.dataset_root)
    records = dataset.records
    if arguments.max_records is not None:
        records = records[: arguments.max_records]
    if arguments.md_only_materials is not None:
        added = dataset.structure_only_records(read_ids(arguments.md_only_materials))
        records = tuple(sorted((*records, *added), key=lambda record: record.material_id))
    assigned_records = list(records[arguments.rank :: arguments.world_size])
    extractor: FeatureExtractor | None = None
    chunk_entries: list[dict[str, Any]] = []
    try:
        for chunk_index, start in enumerate(range(0, len(assigned_records), arguments.chunk_size)):
            records = assigned_records[start : start + arguments.chunk_size]
            chunk_path = rank_path / f"chunk-{chunk_index:06d}"
            material_ids = [record.material_id for record in records]
            if chunk_path.exists() and not arguments.overwrite:
                if not _existing_chunk_matches(chunk_path, material_ids, configuration_digest):
                    raise RuntimeError(
                        f"Incomplete or incompatible cache chunk exists: {chunk_path}"
                    )
            else:
                if chunk_path.exists():
                    shutil.rmtree(chunk_path)
                structures = [dataset.read_center_structure(record) for record in records]
                qha_values = [
                    dataset.read_qha(record) if record.has_qha else None for record in records
                ]
                if extractor is None:
                    extractor = _load_extractor(arguments)
                embeddings, energies = extract_features(extractor, structures, arguments.batch_size)
                _write_chunk(
                    chunk_path=chunk_path,
                    records=records,
                    structures=structures,
                    qha_values=qha_values,
                    embeddings=embeddings,
                    static_energy_eV=energies,
                    cutoff_A=arguments.cutoff,
                    configuration_digest=configuration_digest,
                )
            chunk_entries.append(
                {
                    "path": str(chunk_path.relative_to(output_root)),
                    "record_count": len(records),
                }
            )
            print(
                f"rank={arguments.rank} chunk={chunk_index} records={len(records)} complete",
                flush=True,
            )
    finally:
        dataset.close()

    write_json(
        rank_path / "manifest.json",
        {
            "format_version": FORMAT_VERSION,
            "configuration_digest": configuration_digest,
            "rank": arguments.rank,
            "world_size": arguments.world_size,
            "record_count": len(assigned_records),
            "chunks": chunk_entries,
        },
    )


def _read_rank_manifests(output_root: Path, world_size: int) -> tuple[list[dict[str, Any]], str]:
    manifests: list[dict[str, Any]] = []
    for rank in range(world_size):
        path = output_root / f"rank-{rank:05d}" / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Rank {rank} has not completed: {path}")
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if int(manifest["rank"]) != rank or int(manifest["world_size"]) != world_size:
            raise ValueError(f"Rank manifest is inconsistent: {path}")
        manifests.append(manifest)
    digests = {manifest["configuration_digest"] for manifest in manifests}
    if len(digests) != 1:
        raise ValueError("Rank manifests were produced with different configurations.")
    return manifests, str(next(iter(digests)))


def query_specs() -> dict[str, dict[str, Any]]:
    """The training query distribution and the fixed validation and test grids of a cache manifest."""

    return {
        "train": {
            "layout": "dynamic_paired",
            "temperature_source": "native_qha_interior",
            "pressure_distribution": "continuous_uniform",
            "pressure_range_GPa": list(TRAIN_PRESSURE_RANGE_GPA),
        },
        "validation": {
            "layout": "fixed_cartesian",
            "temperature_K": VALIDATION_TEMPERATURES_K.tolist(),
            "pressure_GPa": EVALUATION_PRESSURES_GPA.tolist(),
        },
        "test": {
            "layout": "fixed_cartesian",
            "temperature_K": TEST_TEMPERATURES_K.tolist(),
            "pressure_GPa": EVALUATION_PRESSURES_GPA.tolist(),
        },
    }


def _count_summary(values: np.ndarray) -> dict[str, float | int]:
    return {
        "minimum": int(values.min()),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": int(values.max()),
    }


def finalize_cache(arguments: argparse.Namespace) -> None:
    """Cluster the structures of all ranks, and write the split manifest and the manifest of the cache."""

    output_root = _validate_output_root(arguments.output_root)
    rank_manifests, configuration_digest = _read_rank_manifests(output_root, arguments.world_size)
    locations: dict[str, tuple[str, int, bool]] = {}
    chunk_entries: list[dict[str, Any]] = []
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in ("embeddings", "alignment", "nodes", "edges", "degrees")
    }
    for relative_path in [str(entry["path"]) for manifest in rank_manifests for entry in manifest["chunks"]]:
        chunk_path = output_root / relative_path

        def load(name: str, chunk_path: Path = chunk_path) -> np.ndarray:
            return np.load(chunk_path / f"{name}.npy", allow_pickle=False)

        ids = load("material_ids")
        chunk = {
            "embeddings": load("invariant_embedding"),
            "alignment": load("foundation_alignment_error_eV_per_atom"),
            "nodes": np.diff(load("node_ptr")),
            "edges": np.diff(load("edge_ptr")),
            "degrees": load("maximum_neighbor_degree"),
        }
        for name, values in chunk.items():
            if values.shape != ((ids.size, 128) if name == "embeddings" else (ids.size,)):
                raise ValueError(f"Invalid shape of the {name} in {chunk_path}.")
            parts[name].append(values)
        if not np.all(np.isfinite(chunk["alignment"])):
            raise ValueError(f"Invalid foundation alignment data in {chunk_path}.")
        has_qha = (
            np.diff(load("qha_temperature_ptr")) > 0
            if (chunk_path / "qha_temperature_ptr.npy").is_file()
            else np.ones(ids.size, dtype=bool)
        )
        for chunk_row, material_id in enumerate(map(str, ids)):
            if material_id in locations:
                raise ValueError(f"Duplicate cached material: {material_id}")
            locations[material_id] = (relative_path, chunk_row, bool(has_qha[chunk_row]))
        chunk_entries.append({"path": relative_path, "record_count": int(ids.size)})

    if len(locations) < 3:
        raise ValueError("Fewer than three cache records are available for splitting.")

    split = build_structural_split(
        list(locations), np.concatenate(parts["embeddings"], axis=0), threshold=arguments.cluster_threshold
    )
    rows = split.rows()
    for row in rows:
        row["chunk_path"], row["chunk_row"], row["has_qha"] = locations[row["material_id"]]
    forced = set()
    if getattr(arguments, "test_materials", None) is not None:
        wanted = set(read_ids(arguments.test_materials))
        forced = {row["representative_id"] for row in rows if row["material_id"] in wanted}
        for row in rows:
            if row["representative_id"] in forced:
                row["split"] = "test"
    split_path = output_root / "split_manifest.parquet"
    write_table(split_path, pa.Table.from_pylist(rows))

    counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "validation", "test")}
    cluster_sizes = dict(zip(split.representative_ids, map(int, split.cluster_sizes), strict=True))
    signed = np.concatenate(parts["alignment"]).astype(np.float64)
    absolute = np.abs(signed)
    manifest = {
        "format_version": FORMAT_VERSION,
        "configuration_digest": configuration_digest,
        "raw_record_count": len(locations),
        "record_count": len(rows),
        "excluded_record_count": 0,
        "cluster_count": len(cluster_sizes),
        "split_counts": counts,
        "forced_test_clusters": len(forced),
        "md_only_records": sum(not has_qha for _, _, has_qha in locations.values()),
        "cluster_threshold": float(arguments.cluster_threshold),
        "cluster_size_summary": _count_summary(np.asarray(list(cluster_sizes.values()), dtype=np.int64)),
        "foundation_alignment": {
            "is_filter": False,
            "mean_signed_error_eV_per_atom": float(signed.mean()),
            "mean_absolute_error_eV_per_atom": float(absolute.mean()),
            "p95_absolute_error_eV_per_atom": float(np.quantile(absolute, 0.95)),
            "maximum_absolute_error_eV_per_atom": float(absolute.max()),
        },
        "graph_diagnostics": {
            "neighbor_truncation": False,
            "atom_count": _count_summary(np.concatenate(parts["nodes"])),
            "edge_count": _count_summary(np.concatenate(parts["edges"])),
            "maximum_neighbor_degree": _count_summary(np.concatenate(parts["degrees"])),
        },
        "target_construction": {
            "pressure_fit": "direct_vinet_of_electronic_plus_thermal_plus_pv",
            "zero_point_energy": "removed_per_volume",
            "gibbs_residual_reference": "archive_center_static_energy",
            "reference_volume": "electronic_zero_pressure_vinet_minimum",
            "entropy": "archive_surface_linear_volume_interpolation_or_extrapolation",
            "heat_capacity": "temperature_times_native_entropy_derivative",
            "thermal_expansion": "native_equilibrium_volume_derivative_over_volume",
            "derivative_endpoints": "masked",
            "maximum_eos_residual_norm_eV_per_atom": EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
            "minimum_bulk_modulus_GPa": EOS_MIN_BULK_MODULUS_GPA,
            "maximum_reference_volume_ratio": EOS_MAX_REFERENCE_VOLUME_RATIO,
            "bulk_derivative_gate": False,
            "response_value_gate": False,
        },
        "split_manifest": split_path.name,
        "chunks": sorted(chunk_entries, key=lambda entry: entry["path"]),
        "label_fields": list(CACHE_LABEL_FIELDS),
        "query_specs": query_specs(),
    }
    write_json(output_root / "manifest.json", manifest)
    print(
        f"finalized records={len(rows)} clusters={manifest['cluster_count']} splits={counts}",
        flush=True,
    )


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--world-size", type=int, default=world_size_from_environment())


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract", help="write the chunks of this rank, skipping complete ones")
    _common_arguments(extract)
    extract.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    extract.add_argument("--rank", type=int, default=rank_from_environment())
    extract.add_argument("--chunk-size", type=int, default=64)
    extract.add_argument("--batch-size", type=int, default=8)
    extract.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="only the first records by id, for tests",
    )
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--model-name", default="uma-s-1p1")
    extract.add_argument("--task-name", default="omat")
    extract.add_argument("--cutoff", type=float, default=6.0)
    extract.add_argument(
        "--extractor",
        default=None,
        help="MODULE:FACTORY of an object with extract(atoms) that replaces the UMA features",
    )
    extract.add_argument("--overwrite", action="store_true")
    extract.add_argument(
        "--md-only-materials",
        type=Path,
        help="file of material ids to cache without QHA labels",
    )

    finalize = subparsers.add_parser(
        "finalize", help="write the split and the manifest after all ranks"
    )
    _common_arguments(finalize)
    finalize.add_argument("--cluster-threshold", type=float, default=0.15)
    finalize.add_argument(
        "--test-materials",
        type=Path,
        help="file of material ids whose structural clusters are forced into the test split",
    )
    return parser.parse_args()


def main() -> None:
    _configure_artifact_paths()
    arguments = parse_arguments()
    if arguments.command == "extract":
        if arguments.chunk_size <= 0 or arguments.batch_size <= 0:
            raise ValueError("chunk-size and batch-size must be positive.")
        if arguments.max_records is not None and arguments.max_records <= 0:
            raise ValueError("max-records must be positive when provided.")
        extract_rank(arguments)
    else:
        finalize_cache(arguments)


if __name__ == "__main__":
    main()
