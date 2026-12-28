"""The files that the from_pack stages share: the tables of the data pack, and the output folder with its catalog."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tips.fit.cache import files
from tips.fit.cache.files import sha256_file, sha256_lines, write_text

NAMESPACE = "tip-0p1"
# Datasets below DIR/NAMESPACE.
CACHE = "training-cache"
SIDECAR = "training-cache-sidecar"
LAYERS = "training-cache-layers"
L2 = "training-cache-l2"
STATIC_NODES = "training-cache-static-nodes"
SPECTRAL_NODES = "training-cache-spectral-nodes"
MD_TABLES = "md-tables"
ANHARMONIC_TARGETS = "md-anharmonic-targets"
QUERIES = "training-queries"
INSTABILITY_LABELS = "instability_labels.parquet"
WEIGHT_MATERIALS = "md_weight_materials.txt"
P_TERM = "compression_branch_p_term.parquet"
REENTRANT = "reentrant_materials.txt"
NPT_CATEGORIES = "npt_categories.parquet"
RISK_TABLES = "risk-tables"
RISK_MODEL = "risk_model.npz"
MELTING_MODEL = "melting_model.npz"
CATALOG = "catalog.yaml"
RECORD = "from_pack.json"
# Datasets of the r2SCAN fit below DIR/NAMESPACE.
R2SCAN_LABELS = "r2scan-labels"
STATIC_TARGETS = "static-targets"
EOS_LABELS = "r2scan_eos_labels.parquet"
EXCLUDE_IDS = "static_exclude_ids.txt"
# File name of each MD table and the part of the pack it comes from.
MD_TABLE_PARTS = {
    "md_states.parquet": "training/md/states",
    "md_pairs.parquet": "training/md/pressure_pairs",
    "polymorph_pairs.parquet": "training/md/polymorph_pairs",
    "qha_pairs.parquet": "training/qha/polymorph_pairs",
}
# Parts whose digests enter the configuration digest of the cache.
SOURCE_PARTS = (
    "training/structures",
    "training/qha/materials",
    "training/qha/nodes",
    "training/qha/static_nodes",
    "training/qha/spectral_nodes",
)
CHUNK_SIZE = 256
FORMAT_VERSION = 1
# Paths of the tables below the root of the pack (docs/data_card.md).
_PARTS = {
    "training/structures": "data/training/structures.parquet",
    "training/qha/materials": "data/training/qha/materials.parquet",
    "training/qha/nodes": "data/training/qha/nodes.parquet",
    "training/qha/static_nodes": "data/training/qha/static_nodes.parquet",
    "training/qha/spectral_nodes": "data/training/qha/spectral_nodes.parquet",
    "training/qha/polymorph_pairs": "data/training/qha/polymorph_pairs.parquet",
    "training/md/states": "data/training/md/states.parquet",
    "training/md/pressure_pairs": "data/training/md/pressure_pairs.parquet",
    "training/md/polymorph_pairs": "data/training/md/polymorph_pairs.parquet",
    "training/md/anharmonic_targets": "data/training/md/anharmonic_targets.parquet",
    "training/md/retention": "data/training/md/retention.parquet",
    "r2scan/materials": "data/r2scan/materials.parquet",
    "r2scan/harmonic": "data/r2scan/harmonic.parquet",
    "r2scan/eos": "data/r2scan/eos.parquet",
    "r2scan/static_targets": "data/r2scan/static_targets.parquet",
    "r2scan/static_baseline": "data/r2scan/static_baseline.parquet",
    "experimental/electronic": "data/experimental/electronic.parquet",
    "experimental/magnetic_sites": "data/experimental/magnetic_sites.parquet",
    "experimental/element_gamma": "data/experimental/element_gamma.parquet",
    "experimental/exclusions": "data/experimental/exclusions.parquet",
}
_MANIFEST = "manifest.json"
_SCHEMA_VERSION = 1


class _Pack:
    """Tables of the data pack by the names in ``_PARTS``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        path = self.root / _MANIFEST
        self.manifest = json.loads(path.read_text()) if path.is_file() else None
        if self.manifest is not None and int(self.manifest.get("schema_version", -1)) != _SCHEMA_VERSION:
            raise SystemExit(f"{path} has schema_version {self.manifest.get('schema_version')}, not {_SCHEMA_VERSION}.")

    def path(self, part: str) -> Path:
        return self.root / _PARTS[part]

    def has(self, part: str) -> bool:
        return self.path(part).exists()

    def files(self, part: str) -> list[Path]:
        return [self.path(part)] if self.path(part).is_file() else []

    def table(self, part: str, columns: Sequence[str] | None = None, filter: Any = None) -> pa.Table:
        path = self.path(part)
        if not path.is_file():
            raise FileNotFoundError(path)
        table = ds.dataset([str(path)], format="parquet").to_table(
            columns=None if columns is None else list(columns), filter=filter)
        return table.replace_schema_metadata(pq.read_schema(path).metadata)

    def frame(self, part: str, columns: Sequence[str] | None = None, filter: Any = None):
        return self.table(part, columns, filter).to_pandas()

    def temperatures(self, part: str) -> np.ndarray:
        meta = pq.read_schema(self.path(part)).metadata or {}
        if b"temperatures_K" not in meta:
            raise KeyError(f"{part} has no temperature grid")
        return np.asarray([float(t) for t in meta[b"temperatures_K"].decode().split(",")])


def _matrix(column: pa.ChunkedArray | pa.Array, dtype: Any = None) -> np.ndarray:
    """A fixed-size list column as a ``[rows, width]`` array (null rows NaN)."""

    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    kind = column.type
    if not pa.types.is_fixed_size_list(kind):
        raise TypeError(f"expected a fixed-size list column, got {kind}")
    width = kind.list_size
    if column.null_count:
        column = column.fill_null(pa.scalar([np.nan] * width, type=kind))
    flat = column.flatten().to_numpy(zero_copy_only=False)
    out = flat.reshape(len(column), width)
    return out if dtype is None else out.astype(dtype, copy=False)


def write_json(path: Path, value: Any) -> None:
    files.write_json(path, value, indent=1, default=str)


def write_table(path: Path, table: pa.Table) -> None:
    files.write_table(path, table.replace_schema_metadata(None))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def dataset_path(out: Path, name: str) -> Path:
    return Path(out) / NAMESPACE / name


def catalog_entries() -> dict[str, str]:
    """Dataset names of the base config and their paths relative to the catalog."""

    own = {
        CACHE: CACHE, SIDECAR: SIDECAR, LAYERS: LAYERS, L2: L2, STATIC_NODES: STATIC_NODES,
        SPECTRAL_NODES: SPECTRAL_NODES, MD_TABLES: MD_TABLES, "md-anharmonic-targets": ANHARMONIC_TARGETS,
        "md-weight-materials": WEIGHT_MATERIALS, "instability-labels": INSTABILITY_LABELS,
        "training-queries": f"{QUERIES}/s{{seed}}", "compression-branch-p-term": P_TERM,
        "risk-model": RISK_MODEL, "melting-model": MELTING_MODEL,
        # The calibration (tips.fit.train.uq_risk) builds its risk table from these.
        "reentrant-materials": REENTRANT, "npt-categories": NPT_CATEGORIES, "risk-tables": RISK_TABLES,
    }
    # The evaluation reads the other splits of the same datasets.
    evaluation = {
        "evaluation-cache": CACHE, "evaluation-cache-sidecar": SIDECAR, "evaluation-cache-layers": LAYERS,
        "evaluation-cache-l2": L2, "evaluation-cache-static-nodes": STATIC_NODES,
        "evaluation-md-tables": MD_TABLES,
    }
    return {f"{NAMESPACE}/{name}": f"{NAMESPACE}/{path}" for name, path in {**own, **evaluation}.items()}


def r2scan_catalog_entries() -> dict[str, str]:
    """Dataset names of the r2SCAN config."""

    t = NAMESPACE
    return {
        f"{t}/r2scan-labels": f"{t}/{R2SCAN_LABELS}",
        f"{t}/static-targets": f"{t}/{STATIC_TARGETS}",
        f"{t}/r2scan-eos-labels": f"{t}/{EOS_LABELS}",
        f"{t}/static-exclude-ids": f"{t}/{EXCLUDE_IDS}",
    }


def has_r2scan(out: Path) -> bool:
    # The r2scan stage writes this manifest last.
    return (dataset_path(out, R2SCAN_LABELS) / "manifest.json").is_file()


def write_catalog(out: Path) -> Path:
    lines = ["# Datasets of configs/base/tip-0p1.yaml, made by tips.fit.cache.from_pack. Paths are relative to this",
             "# file, and {seed} is the seed of the member. Use it with TIPS_CATALOG=<this file>."]
    entries = catalog_entries()
    if has_r2scan(out):
        lines += ["# r2SCAN training, and the experimental tables of the pack."]
        entries.update(r2scan_catalog_entries())
        pack = _Pack(Record.read(out).pack)
        for name, table in (("electronic", "electronic"), ("magnetic-sites", "magnetic_sites"),
                            ("element-gamma-table", "element_gamma"), ("distill-exclusions", "exclusions")):
            source = pack.path(f"experimental/{table}")
            if source.is_file():
                entries[f"{NAMESPACE}/{name}"] = os.path.relpath(source, out)
    lines += [f"{name}: {path}" for name, path in entries.items()]
    path = Path(out) / CATALOG
    write_text(path, "\n".join(lines) + "\n")
    return path


def _strings(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=object).astype(str)


def _array(column: pa.ChunkedArray, dtype: Any) -> np.ndarray:
    """A column as an array, with a list column as ``[rows, width]`` and NaN in null rows."""

    if pa.types.is_fixed_size_list(column.type):
        return _matrix(column, dtype)
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        rows = column.to_pylist()
        width = max((len(row) for row in rows if row is not None), default=0)
        return np.asarray([[math.nan] * width if row is None else row for row in rows], dtype=dtype).reshape(-1, width)
    return np.asarray(column.to_numpy(), dtype=dtype)


def _ranges(sorted_ids: np.ndarray, wanted: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """First row and end of each wanted id in a sorted column. An absent id has an empty range."""

    wanted = np.asarray(list(wanted), dtype=str)
    common = np.promote_types(sorted_ids.dtype, wanted.dtype)  # the longer string type
    sorted_ids, wanted = sorted_ids.astype(common), wanted.astype(common)
    return np.searchsorted(sorted_ids, wanted, "left"), np.searchsorted(sorted_ids, wanted, "right")


@dataclass(frozen=True)
class Record:
    """Settings of the labels stage that the later stages read from ``DIR/from_pack.json``."""

    pack: Path
    configuration_digest: str
    chunk_size: int
    materials: int
    subset: bool
    model_name: str
    task_name: str
    cutoff_A: float

    @classmethod
    def read(cls, out: Path) -> Record:
        path = Path(out) / RECORD
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run --stage labels first")
        value = json.loads(path.read_text())
        return cls(**{**{field.name: value[field.name] for field in fields(cls)}, "pack": Path(value["pack"])})


def chunk_layout(material_ids: Sequence[str], chunk_size: int = CHUNK_SIZE) -> list[tuple[str, list[str]]]:
    """Path and material ids of each chunk. The ids are sorted."""

    ids = sorted(material_ids)
    return [(f"chunks/chunk-{index:06d}", ids[start:start + chunk_size])
            for index, start in enumerate(range(0, len(ids), chunk_size))]


def read_layout(out: Path) -> list[tuple[str, list[str]]]:
    """The chunk layout that the labels stage wrote to the split manifest of the cache."""

    split = pq.read_table(dataset_path(out, CACHE) / "split_manifest.parquet",
                          columns=["material_id", "chunk_path", "chunk_row"]).to_pandas()
    chunks = split.sort_values(["chunk_path", "chunk_row"]).groupby("chunk_path", sort=True)
    return [(str(path), chunk.material_id.astype(str).tolist()) for path, chunk in chunks]


def configuration_digest(pack: _Pack, material_ids: Sequence[str], settings: dict[str, Any]) -> str:
    """Digest of the pack files that the cache comes from, the materials and the settings."""

    sources = {}
    entries = {entry["path"]: entry for entry in (pack.manifest or {}).get("files", [])}
    for part in SOURCE_PARTS:
        for path in pack.files(part):
            relative = path.relative_to(pack.root).as_posix()
            sources[relative] = entries[relative]["sha256"] if relative in entries else sha256_file(path)
    value = {
        "format_version": FORMAT_VERSION,
        "source": "tips data pack",
        "pack_files": sources,
        "materials_sha256": sha256_lines(sorted(material_ids)),
        **settings,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _materials(pack: _Pack, wanted: Sequence[str] | None):
    """The structures table without the structures, and the materials table, of the ``wanted`` materials by id."""

    columns = ["material_id", "split", "cluster_id", "cluster_size", "distance_to_representative", "has_qha"]
    structures = pack.frame("training/structures", columns=columns)
    materials = pack.frame("training/qha/materials")
    if not structures.material_id.equals(materials.material_id):
        raise SystemExit("training/structures and training/qha/materials list different materials")
    if wanted is not None:
        missing = sorted(set(wanted) - set(structures.material_id))
        if missing:
            raise SystemExit(f"{len(missing)} materials are not training structures of the pack, e.g. {missing[:5]}")
        keep = structures.material_id.isin(set(wanted)).to_numpy()
        structures, materials = structures[keep], materials[keep]
    order = np.argsort(structures.material_id.to_numpy().astype(str), kind="stable")
    return structures.iloc[order].reset_index(drop=True), materials.iloc[order].reset_index(drop=True)


