"""The labels stage of from_pack: splits, node sidecars, MD tables and material lists from the tables of the pack."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tips.data import INSTABILITY_FREQUENCY_COLUMN, SPECTRAL_TEMPERATURES_K
from tips.fit.cache.build_md_anharmonic_targets import (
    MANIFEST_FILENAME,
    TARGET_COLUMN,
    TARGET_FILENAME,
    TARGET_RULE,
)
from tips.fit.cache.files import atomic_save, sha256_file, write_text
from tips.package import MODEL_DIR, install, missing_package_message

from .folder import (
    _MANIFEST,
    ANHARMONIC_TARGETS,
    CACHE,
    CATALOG,
    CHUNK_SIZE,
    INSTABILITY_LABELS,
    MD_TABLE_PARTS,
    MD_TABLES,
    MELTING_MODEL,
    NAMESPACE,
    NPT_CATEGORIES,
    P_TERM,
    RECORD,
    REENTRANT,
    RISK_MODEL,
    SPECTRAL_NODES,
    STATIC_NODES,
    WEIGHT_MATERIALS,
    _array,
    _materials,
    _Pack,
    _ranges,
    _strings,
    chunk_layout,
    configuration_digest,
    dataset_path,
    log,
    write_catalog,
    write_json,
    write_table,
)

# Retention category (training/md/retention) of the dynamically stabilized structures.
REENTRANT_CATEGORY = "re-entrant (lost cold, kept hot)"


def write_split_manifest(out: Path, structures, layout: list[tuple[str, list[str]]]) -> dict[str, int]:
    """Write the split manifest of the cache and return the number of materials per split."""

    where = {mid: (path, row) for path, ids in layout for row, mid in enumerate(ids)}
    ids = structures.material_id.astype(str).tolist()
    table = pa.table({
        "material_id": pa.array(ids, pa.string()),
        "representative_id": pa.array(structures.cluster_id.astype(str).tolist(), pa.string()),
        "cluster_size": pa.array(structures.cluster_size.to_numpy(np.int64), pa.int64()),
        "distance_to_representative": pa.array(structures.distance_to_representative.to_numpy(np.float64)),
        "split": pa.array(structures.split.astype(str).tolist(), pa.string()),
        "chunk_path": pa.array([where[m][0] for m in ids], pa.string()),
        "chunk_row": pa.array([where[m][1] for m in ids], pa.int64()),
        "has_qha": pa.array(structures.has_qha.to_numpy(bool), pa.bool_()),
    })
    write_table(dataset_path(out, CACHE) / "split_manifest.parquet", table)
    return structures.split.value_counts().to_dict()


def _node_sidecar(pack: _Pack, part: str, columns: dict[str, tuple[str, Any]], pointer: str,
                  out_root: Path, layout: list[tuple[str, list[str]]]) -> int:
    """Write the columns ``{array name: (pack column, dtype)}`` of a node table per chunk, and the number of nodes.

    The table is sorted by material, and ``pointer`` names the array with the first node of each material.
    """

    table = pack.table(part, columns=["material_id", *(source for source, _ in columns.values())])
    ids = _strings(table.column("material_id"))
    arrays = {name: _array(table.column(source), dtype) for name, (source, dtype) in columns.items()}
    written = 0
    for relative, chunk_ids in layout:
        starts, stops = _ranges(ids, chunk_ids)
        rows = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])
        counts = stops - starts
        atomic_save(out_root / relative / f"{pointer}.npy", np.concatenate(([0], np.cumsum(counts))).astype(np.int64))
        for name, values in arrays.items():
            atomic_save(out_root / relative / f"{name}.npy", values[rows])
        written += int(counts.sum())
    return written


def write_static_nodes(out: Path, pack: _Pack, layout, digest: str) -> int:
    root = dataset_path(out, STATIC_NODES)
    count = _node_sidecar(pack, "training/qha/static_nodes", {
        "static_node_pressure_GPa": ("pressure_GPa", np.float64),
        "static_node_volume_A3_per_atom": ("volume_A3_per_atom", np.float64),
        "static_node_enthalpy_eV_per_atom": ("enthalpy_eV_per_atom", np.float64),
    }, "static_node_ptr", root, layout)
    write_json(root / "manifest.json", {
        "format_version": 1, "cache_configuration_digest": digest, "chunks": [path for path, _ in layout],
        "source": "the data pack's training/qha/static_nodes", "totals": {"nodes": count},
        "arrays": {
            "static_node_ptr": "per-structure offsets into the node arrays [structures + 1]",
            "static_node_pressure_GPa": "static (stress) pressure of the relaxed node",
            "static_node_volume_A3_per_atom": "volume per atom of the relaxed node",
            "static_node_enthalpy_eV_per_atom": "E + P V - E_center of the relaxed node",
        },
    })
    return count


def write_spectral_nodes(out: Path, pack: _Pack, layout, digest: str) -> int:
    temperatures = pack.temperatures("training/qha/spectral_nodes")
    if tuple(float(t) for t in temperatures) != tuple(SPECTRAL_TEMPERATURES_K):
        raise SystemExit(f"spectral nodes on {temperatures} K, the training reads {SPECTRAL_TEMPERATURES_K} K")
    root = dataset_path(out, SPECTRAL_NODES)
    count = _node_sidecar(pack, "training/qha/spectral_nodes", {
        "spectral_node_pressure_GPa": ("pressure_GPa", np.float64),
        "spectral_node_volume_A3_per_atom": ("volume_A3_per_atom", np.float64),
        "spectral_node_center": ("center", np.bool_),
        "spectral_node_log_energy": ("log_phonon_energy", np.float64),
        "spectral_node_mean_energy_eV": ("mean_phonon_energy_eV", np.float64),
        "spectral_node_square_energy_eV2": ("mean_square_phonon_energy_eV2", np.float64),
        "spectral_node_entropy_eV_per_atom_K": ("entropy_eV_per_atom_K", np.float64),
    }, "spectral_node_ptr", root, layout)
    write_json(root / "manifest.json", {
        "format_version": 1, "cache_configuration_digest": digest, "chunks": [path for path, _ in layout],
        "source": "the data pack's training/qha/spectral_nodes", "temperatures_K": list(SPECTRAL_TEMPERATURES_K),
        "totals": {"nodes": count},
    })
    return count


def write_md_tables(out: Path, pack: _Pack, wanted: set[str] | None) -> np.ndarray | None:
    """Write the MD and pair tables, and return the rows of the state table that were kept (None: all).

    With ``wanted``, only rows of these materials are kept. A pair needs both.
    """

    root = dataset_path(out, MD_TABLES)
    kept_states = None
    for name, part in MD_TABLE_PARTS.items():
        table = pack.table(part)
        if wanted is not None:
            sides = ("material_id",) if "material_id" in table.column_names else ("a", "b")
            keep = np.all([np.isin(_strings(table.column(side)), list(wanted)) for side in sides], axis=0)
            table = table.filter(pa.array(keep))
            if name == "md_states.parquet":
                kept_states = np.flatnonzero(keep)
        write_table(root / name, table)
    return kept_states


def write_anharmonic_targets(out: Path, pack: _Pack, kept_states: np.ndarray | None, digest: str) -> dict:
    """Write the anharmonic targets of the state table with the manifest that the provider checks."""

    table = pack.table("training/md/anharmonic_targets")
    if kept_states is not None:
        table = table.take(pa.array(kept_states))
        table = table.set_column(table.column_names.index("row"), "row", pa.array(np.arange(table.num_rows)))
    states = dataset_path(out, MD_TABLES) / "md_states.parquet"
    rows = int(pq.ParquetFile(states).metadata.num_rows)
    order = table.column("row").to_numpy()
    if table.num_rows != rows or not np.array_equal(order, np.arange(rows)):
        raise SystemExit("the anharmonic targets do not list the rows of the MD state table in order")
    root = dataset_path(out, ANHARMONIC_TARGETS)
    write_table(root / TARGET_FILENAME, table)
    targets = table.column(TARGET_COLUMN).to_numpy(zero_copy_only=False)
    manifest = {
        "target_rule": TARGET_RULE,
        "target_column": TARGET_COLUMN,
        "source": "the data pack's training/md/anharmonic_targets",
        "md_states_path": str(states),
        "md_states_sha256": sha256_file(states),
        "md_states_rows": rows,
        "cache_configuration_digest": digest,
        "counts": {"rows": rows, "targets": int(np.isfinite(targets).sum())},
    }
    write_json(root / MANIFEST_FILENAME, manifest)
    return manifest["counts"]


def write_material_tables(out: Path, structures, materials) -> dict[str, int]:
    """Write the instability labels, the materials with a higher weight and the ends of the compression branches."""

    root = Path(out) / NAMESPACE
    ids = materials.material_id.astype(str).tolist()
    write_table(root / INSTABILITY_LABELS, pa.table({
        "material_id": pa.array(ids, pa.string()),
        "split": pa.array(structures.split.astype(str).tolist(), pa.string()),
        "has_qha": pa.array(materials.has_qha.to_numpy(bool)),
        INSTABILITY_FREQUENCY_COLUMN: pa.array(materials.lowest_frequency_THz.to_numpy(np.float64)),
    }))
    weighted = [m for m, flag in zip(ids, materials.md_upweighted.to_numpy(bool), strict=True) if flag]
    write_text(root / WEIGHT_MATERIALS, "".join(f"{m}\n" for m in weighted))
    termination = materials[materials.compression_termination_GPa.notna()]
    write_table(root / P_TERM, pa.table({
        "material_id": pa.array(termination.material_id.astype(str).tolist(), pa.string()),
        "p_term_GPa": pa.array(termination.compression_termination_GPa.to_numpy(np.float64)),
    }))
    return {"instability_labels": len(ids), "md_weight_materials": len(weighted),
            "compression_terminations": len(termination)}


def write_risk_inputs(out: Path, pack: _Pack, ids: Sequence[str]) -> dict[str, int]:
    """Write the training labels of the risk classifier (tips.fit.train.uq_risk).

    These are the retention category of each material with an NPT temperature ladder, and the list of the dynamically
    stabilized ones.
    """

    retention = pack.frame("training/md/retention")
    retention = retention[retention.material_id.isin(set(ids))].sort_values("material_id")
    root = Path(out) / NAMESPACE
    frame = pd.DataFrame({"retention": retention.retention.astype(str).to_numpy()},
                         index=pd.Index(retention.material_id.astype(str).to_numpy(), name="material_id"))
    path = root / NPT_CATEGORIES
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary)  # with its index, from which the reader takes the ids
    os.replace(temporary, path)
    reentrant = retention.material_id[retention.retention.to_numpy() == REENTRANT_CATEGORY].astype(str).tolist()
    write_text(root / REENTRANT, "".join(f"{m}\n" for m in reentrant))
    return {"npt_categories": len(frame), "reentrant_materials": len(reentrant)}


def copy_package_models(out: Path) -> list[str]:
    """Copy the risk classifier and the melting estimate of the installed model. All trunks share them."""

    sources = {RISK_MODEL: sorted(MODEL_DIR.glob(f"*/{RISK_MODEL}")), MELTING_MODEL: [MODEL_DIR / MELTING_MODEL]}
    copied = []
    for name, paths in sources.items():
        paths = [p for p in paths if p.is_file()]
        if not paths:
            continue
        if len({sha256_file(p) for p in paths}) != 1:
            raise SystemExit(f"the package's {name} files differ between trunks: {paths}")
        destination = Path(out) / NAMESPACE / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths[0], destination)
        copied.append(name)
    return copied


def build_labels(pack_root: Path, out: Path, *, materials_file: Path | None = None,
                 chunk_size: int = CHUNK_SIZE, model_name: str = "uma-s-1p1", task_name: str = "omat",
                 cutoff_A: float = 6.0) -> dict:
    """Write everything that the pack stores in a usable form, the catalog and the settings of the build."""

    if not MODEL_DIR.is_dir() and not install():
        raise SystemExit(missing_package_message(MODEL_DIR))
    pack = _Pack(pack_root)
    out = Path(out)
    wanted = None
    if materials_file is not None:
        wanted = sorted(set(Path(materials_file).read_text().split()))
    structures, materials = _materials(pack, wanted)
    ids = structures.material_id.astype(str).tolist()
    layout = chunk_layout(ids, chunk_size)
    settings = {"chunk_size": int(chunk_size), "model_name": model_name, "task_name": task_name,
                "cutoff_A": float(cutoff_A)}
    digest = configuration_digest(pack, ids, settings)
    previous = out / RECORD
    if previous.is_file() and json.loads(previous.read_text())["configuration_digest"] != digest:
        raise SystemExit(f"{out} holds a build of other materials or settings: use another --out")
    counts: dict[str, Any] = {"materials": len(ids), "chunks": len(layout)}
    log(f"labels: {len(ids)} materials in {len(layout)} chunks")
    counts["splits"] = write_split_manifest(out, structures, layout)
    counts["static_nodes"] = write_static_nodes(out, pack, layout, digest)
    counts["spectral_nodes"] = write_spectral_nodes(out, pack, layout, digest)
    log("labels: static and spectral nodes")
    kept = write_md_tables(out, pack, None if wanted is None else set(wanted))
    counts["anharmonic_targets"] = write_anharmonic_targets(out, pack, kept, digest)
    log("labels: MD tables and anharmonic targets")
    counts.update(write_material_tables(out, structures, materials))
    counts.update(write_risk_inputs(out, pack, ids))
    counts["package_models"] = copy_package_models(out)
    write_catalog(out)
    write_json(out / RECORD, {
        "pack": str(pack.root.resolve()), "configuration_digest": digest, "materials": len(ids),
        "subset": wanted is not None, **settings,
        "pack_manifest_sha256": sha256_file(pack.root / _MANIFEST) if (pack.root / _MANIFEST).is_file() else None,
        "counts": counts,
    })
    log(f"labels: done ({out / CATALOG})")
    return counts
