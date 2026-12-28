"""Input structures and output tables of the quasi-harmonic labels.

Input: a Parquet table with ``material_id``, ``numbers``, ``positions`` (Cartesian, A) and ``cell`` (3 x 3 rows, A),
flat or nested, and optionally ``compression_floor``. Or ASE-readable files with one material per frame, named by
``atoms.info["material_id"]`` or the file name.

Output per material: ``materials/<id>/nodes.parquet`` with one row per relaxed strain node, and
``materials/<id>/material.json``. :func:`collect` merges them. The temperatures of the thermal arrays (0-4000 K in
steps of 5 K) are in the Parquet metadata.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from tips.labels.qha import judge
from tips.labels.qha.phonons import QC_NAMES, temperature_grid

TEMPERATURE_METADATA = {b"temperatures_K": ",".join(f"{value:g}" for value in temperature_grid()).encode()}


def read_structures(paths: list[str]) -> list[tuple[str, Atoms, float | None]]:
    """``(material_id, atoms, compression_floor)`` of every input structure, in input order."""

    entries: list[tuple[str, Atoms, float | None]] = []
    for path in paths:
        if str(path).endswith(".parquet"):
            import pyarrow.parquet as pq

            table = pq.read_table(path).to_pylist()
            for row in table:
                numbers = np.asarray(row["numbers"], dtype=int)
                positions = np.asarray(row["positions"], dtype=np.float64).reshape(len(numbers), 3)
                cell = np.asarray(row["cell"], dtype=np.float64).reshape(3, 3)
                floor = row.get("compression_floor")
                floor = None if floor is None or (isinstance(floor, float) and math.isnan(floor)) else float(floor)
                atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
                entries.append((str(row["material_id"]), atoms, floor))
            continue
        from ase.io import read

        frames = read(path, index=":")
        for index, atoms in enumerate(frames):
            default = Path(path).stem if len(frames) == 1 else f"{Path(path).stem}-{index}"
            identifier = atoms.info.get("material_id") or default
            atoms.pbc = True
            entries.append((str(identifier), atoms, None))
    identifiers = [entry[0] for entry in entries]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate material ids in the input structures")
    return entries


def _flatten_node(row: dict[str, Any]) -> dict[str, Any]:
    qc = row.get("qc") or {}
    return {**row, **{f"qc_{name}": float(qc.get(name, math.nan)) for name in QC_NAMES}}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")


def _schema():
    import pyarrow as pa

    def floats():
        return pa.list_(pa.float64())

    return pa.schema(
        [
            ("material_id", pa.string()),
            ("node_index", pa.int32()),
            ("linear_strain", pa.float64()),
            ("volume_A3_per_atom", pa.float64()),
            ("static_energy_eV_per_atom", pa.float64()),
            ("static_pressure_GPa", pa.float64()),
            ("relaxation_valid", pa.bool_()),
            ("relaxation_converged", pa.bool_()),
            ("relaxation_chunks", pa.int32()),
            ("phase_relation", pa.string()),
            ("phase_preserved", pa.bool_()),
            ("in_center_connected_branch", pa.bool_()),
            ("phonon_status", pa.string()),
            ("node_class", pa.int8()),
            ("node_class_relative_asr", pa.int8()),
            ("phonon_failure", pa.string()),
            ("minimum_frequency_THz", pa.float64()),
            ("decision_basis", pa.string()),
            ("strict_asr_passes", pa.bool_()),
            ("asr_projection", pa.bool_()),
            ("failed_checks", pa.string()),
            ("within_frequency_tolerance", pa.bool_()),
            ("zero_point_energy_eV_per_atom", pa.float64()),
            ("integrated_mode_count_per_atom", pa.float64()),
            ("log_mode_energy_sum_per_atom", pa.float64()),
            ("mean_square_mode_energy_eV2", pa.float64()),
            ("omitted_weight_fraction", pa.float64()),
            ("negative_mode_count", pa.int32()),
            ("mesh", pa.list_(pa.int32())),
            ("mesh_symmetry", pa.string()),
            ("n_ir_qpoints", pa.int32()),
            *[(f"qc_{name}", pa.float64()) for name in QC_NAMES],
            ("f_vib_eV_per_atom", floats()),
            ("entropy_eV_per_atom_K", floats()),
            ("heat_capacity_cv_eV_per_atom_K", floats()),
            ("cell", floats()),
            ("positions", floats()),
        ],
        metadata=TEMPERATURE_METADATA,
    )


def node_table(rows: list[dict[str, Any]]):
    import pyarrow as pa

    schema = _schema()
    flat = []
    for row in rows:
        item = _flatten_node(row)
        flat.append({field.name: item.get(field.name) for field in schema})
    return pa.Table.from_pylist(flat, schema=schema)


def write_material(root: Path, result: dict[str, Any]) -> Path:
    """Write the node table and then the record of one material, each with an atomic rename."""

    import pyarrow.parquet as pq

    material = result["material"]
    directory = Path(root) / "materials" / material["material_id"]
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".nodes.parquet.tmp-{os.getpid()}"
    pq.write_table(node_table(result["nodes"]), temporary)
    os.replace(temporary, directory / "nodes.parquet")
    temporary = directory / f".material.json.tmp-{os.getpid()}"
    temporary.write_text(json.dumps(material, indent=1, sort_keys=True, default=_json_default) + "\n")
    os.replace(temporary, directory / "material.json")
    return directory


def done(root: Path, material_id: str) -> bool:
    directory = Path(root) / "materials" / material_id
    return (directory / "material.json").is_file() and (directory / "nodes.parquet").is_file()


def iter_material_dirs(root: Path) -> Iterator[Path]:
    base = Path(root) / "materials"
    if base.is_dir():
        for directory in sorted(base.iterdir()):
            if (directory / "material.json").is_file():
                yield directory


def material_row(record: dict[str, Any], branch_flags: list) -> dict[str, Any]:
    supercell = record.get("supercell") or {}
    fit = record.get("fit_domain") or {}
    relative = record.get("fit_domain_relative_asr") or {}
    gate = record.get("center_gate") or {}
    return {
        "material_id": record["material_id"],
        "status": record.get("status"),
        "failure": record.get("failure"),
        "natoms": record.get("natoms"),
        "symprec_A": record.get("symprec_A"),
        "spacegroup": record.get("spacegroup"),
        "pinned_operation_count": record.get("pinned_operation_count"),
        "structural_outcome": record.get("structural_outcome"),
        "edges_checked": record.get("edges_checked"),
        "center_gated": gate.get("gated"),
        "center_minimum_frequency_THz": gate.get("center_minimum_frequency_THz"),
        "supercell_matrix": [int(value) for row in supercell.get("phonopy_matrix", []) for value in row] or None,
        "supercell_natoms": supercell.get("supercell_natoms"),
        "relaxed_node_count": len(branch_flags),
        "branch_node_count": int(sum(bool(value) for value in branch_flags)),
        "static_only_node_count": len(record.get("static_only_linear_strain") or []),
        "analysis_complete": record.get("analysis_complete"),
        "fit_eligible": fit.get("fit_eligible"),
        "fit_outcome": fit.get("outcome"),
        "fit_node_count": fit.get("selected_node_count"),
        "fit_eligible_relative_asr": relative.get("fit_eligible"),
        "fit_outcome_relative_asr": relative.get("outcome"),
        "fit_node_count_relative_asr": relative.get("selected_node_count"),
        "wall_s": record.get("wall_s"),
    }


def collect(root: Path) -> dict[str, int]:
    """Merge the per-material outputs into ``nodes.parquet``, ``materials.parquet`` and ``materials.jsonl``."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = []
    rows = []
    with open(Path(root) / ".materials.jsonl.tmp", "w") as records:
        for directory in iter_material_dirs(root):
            record = json.loads((directory / "material.json").read_text())
            nodes = pq.read_table(directory / "nodes.parquet")
            tables.append(nodes)
            rows.append(material_row(record, nodes.column("in_center_connected_branch").to_pylist()))
            records.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(Path(root) / ".materials.jsonl.tmp", Path(root) / "materials.jsonl")
    schema = _schema()
    merged = pa.concat_tables(tables) if tables else schema.empty_table()
    pq.write_table(merged, Path(root) / "nodes.parquet")
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({}), Path(root) / "materials.parquet")
    return {"materials": len(rows), "nodes": merged.num_rows}


def nodes_by_material(root: Path) -> dict[str, list[dict[str, Any]]]:
    """The rows of ``root/nodes.parquet`` grouped by material, in the order of the material ids."""

    import pyarrow.parquet as pq

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in pq.read_table(Path(root) / "nodes.parquet").to_pylist():
        groups.setdefault(row["material_id"], []).append(row)
    return dict(sorted(groups.items()))


def _stable_runs(strains: list[float], stable: list[bool]) -> list[tuple[int, int]]:
    """First and last index of the runs of stable nodes in steps of 0.01."""

    runs: list[tuple[int, int]] = []
    for index, value in enumerate(stable):
        if not value:
            continue
        if runs and runs[-1][1] == index - 1 and abs(strains[index] - strains[index - 1] - 0.01) < 1e-6:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def _label_block(nodes: list[dict[str, Any]], *, offcenter_blocks: bool, minimum_nodes: int) -> list[dict[str, Any]]:
    """The label nodes of one material: its stable nodes through zero strain, or a block under compression."""

    analyzed = sorted((row for row in nodes if row["node_class_relative_asr"] is not None),
                      key=lambda row: row["linear_strain"])
    strains = [round(row["linear_strain"], 6) for row in analyzed]
    stable = [row["node_class_relative_asr"] == judge.STABLE for row in analyzed]
    if 0.0 not in strains:
        return []
    center = strains.index(0.0)
    if stable[center]:
        low = high = center
        while low > 0 and stable[low - 1]:
            low -= 1
        while high + 1 < len(strains) and stable[high + 1]:
            high += 1
        return analyzed[low : high + 1] if high - low + 1 >= minimum_nodes else []
    runs = [(first, last) for first, last in _stable_runs(strains, stable)
            if last - first + 1 >= minimum_nodes and strains[last] < 0]
    if not offcenter_blocks or not runs:
        return []
    # the longest run, and of equal runs the one nearest to zero strain
    low, high = max(runs, key=lambda run: (run[1] - run[0], strains[run[1]]))
    return analyzed[low : high + 1]


def export_pack(root: Path, output: Path, *, offcenter_blocks: bool = True, minimum_nodes: int = 4) -> dict[str, int]:
    """Write the label nodes of ``root/nodes.parquet`` in the layout of ``qha/nodes.parquet`` in the data pack.

    The label nodes are the fit domain of the relative-ASR rule. A material with an unstable center gives its longest
    block of stable nodes under compression if ``offcenter_blocks`` is set. ``node`` counts from the smallest volume.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    copied = ("linear_strain", "volume_A3_per_atom", "static_energy_eV_per_atom", "static_pressure_GPa",
              "minimum_frequency_THz")
    thermal = ("f_vib_eV_per_atom", "entropy_eV_per_atom_K")
    rows = []
    for material_id, nodes in nodes_by_material(root).items():
        block = _label_block(nodes, offcenter_blocks=offcenter_blocks, minimum_nodes=minimum_nodes)
        rows += [
            {"material_id": material_id, "node": position, **{name: row[name] for name in copied},
             **{name: np.asarray(row[name], dtype=np.float32) for name in thermal}}
            for position, row in enumerate(block)
        ]
    schema = pa.schema(
        [
            ("material_id", pa.string()),
            ("node", pa.int16()),
            ("linear_strain", pa.float64()),
            ("volume_A3_per_atom", pa.float64()),
            ("static_energy_eV_per_atom", pa.float64()),
            ("static_pressure_GPa", pa.float64()),
            ("minimum_frequency_THz", pa.float64()),
            ("f_vib_eV_per_atom", pa.list_(pa.float32(), 801)),
            ("entropy_eV_per_atom_K", pa.list_(pa.float32(), 801)),
        ],
        metadata=TEMPERATURE_METADATA,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output)
    return {"materials": len({row["material_id"] for row in rows}), "nodes": len(rows)}


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _structure_payload(material_id: str, numbers: np.ndarray, nodes: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """The relaxed nodes, the center first and then by strain."""

    from tips.labels.md.campaign_sampling import _strain_label

    relaxed = sorted((row for row in nodes if row["cell"] is not None and row["positions"] is not None),
                     key=lambda row: (abs(row["linear_strain"]) >= 5e-8, row["linear_strain"]))
    labels = [_strain_label(float(row["linear_strain"])) for row in relaxed]
    if not labels or labels[0] != "center_second" or len(set(labels)) != len(labels):
        raise ValueError(f"{material_id}: the relaxed nodes have no unique zero-strain node")
    return {
        "labels": np.asarray(labels),
        "numbers": numbers,
        "positions": np.stack([np.reshape(row["positions"], (len(numbers), 3)) for row in relaxed]),
        "cells": np.stack([np.reshape(row["cell"], (3, 3)) for row in relaxed]),
        "pbc": np.ones(3, dtype=bool),
    }


def _node_arrays(nodes: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """The relaxed nodes (``relaxed_*``) and the nodes with phonons (``all_*``) by strain, for the static and spectral
    nodes of the training cache (tips.fit.cache)."""

    nodes = sorted(nodes, key=lambda row: row["linear_strain"])
    relaxed = [row for row in nodes if row["cell"] is not None]
    analyzed = [row for row in nodes if row["f_vib_eV_per_atom"] is not None]
    shared = {"linear_strain": "linear_strain", "volume_A3_per_atom": "volume_A3_per_atom",
              "static_pressure_GPa": "static_pressure_GPa"}
    flags = {"in_center_connected_branch": "in_center_connected_branch", "phase_preserved": "phase_preserved",
             "optimizer_converged": "relaxation_converged"}
    moments = {"zero_point_energy_ev_per_atom": "zero_point_energy_eV_per_atom",
               "integrated_mode_count_per_atom": "integrated_mode_count_per_atom",
               "log_mode_energy_sum_per_atom": "log_mode_energy_sum_per_atom",
               "mean_square_mode_energy_ev2": "mean_square_mode_energy_eV2"}

    def arrays(prefix: str, rows: list[dict[str, Any]], names: dict[str, str], dtype: type) -> dict[str, np.ndarray]:
        return {f"{prefix}_{name}": np.asarray([row[column] for row in rows], dtype=dtype)
                for name, column in names.items()}

    entropy = np.asarray([row["entropy_eV_per_atom_K"] for row in analyzed], dtype=np.float64)
    return {
        **arrays("relaxed", relaxed, {**shared, "energy_ev_per_atom": "static_energy_eV_per_atom"}, np.float64),
        **arrays("relaxed", relaxed, flags, bool),
        **arrays("all", analyzed, {**shared, **moments}, np.float64),
        **arrays("all", analyzed, {"node_class": "node_class_relative_asr"}, np.int8),
        "all_entropy_ev_per_atom_K": entropy.T,
    }


def _center_decision(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """The soft modes of the zero-strain node."""

    center = min(nodes, key=lambda row: abs(row["linear_strain"]))
    return {
        "minimum_frequency_thz": center["minimum_frequency_THz"],
        "soft_mode_thermodynamics": {
            "negative_mode_count_after_gamma_removal": center["negative_mode_count"],
            "omitted_weight_fraction_after_gamma_removal": center["omitted_weight_fraction"],
        },
    }


def _qha_payload(material_id: str, fit: dict[str, Any], nodes: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """The nodes of the fit domain, with the thermal quantities as ``[temperature, node]`` arrays."""

    selected = {round(float(value), 12) for value in fit["selected_linear_strain"]}
    domain = sorted((row for row in nodes if round(row["linear_strain"], 12) in selected),
                    key=lambda row: row["linear_strain"])
    if len(domain) != len(selected) or any(row["node_class_relative_asr"] != judge.STABLE for row in domain):
        raise ValueError(f"{material_id}: fit-domain nodes missing or not stable")

    def column(name: str) -> np.ndarray:
        return np.stack([np.asarray(row[name], dtype=np.float64) for row in domain], axis=-1)

    return {
        "temperatures_K": temperature_grid(),
        "linear_strain": column("linear_strain"),
        "volume_A3_per_atom": column("volume_A3_per_atom"),
        "energy_ev_per_atom": column("static_energy_eV_per_atom"),
        "free_energy_ev_per_atom": column("f_vib_eV_per_atom"),
        "entropy_ev_per_atom_K": column("entropy_eV_per_atom_K"),
        "heat_capacity_cv_ev_per_atom_K": column("heat_capacity_cv_eV_per_atom_K"),
        **_node_arrays(nodes),
    }


def _add_melting_estimates(rows: list[dict[str, Any]], model: str | os.PathLike[str]) -> None:
    from tips.melting import load_melting_model, melting_temperature_for_formulas

    missing = [row for row in rows if not math.isfinite(row["melting_point_value"])]
    if missing:
        values = melting_temperature_for_formulas([row["composition"] for row in missing],
                                                  model=load_melting_model(model))
        for row, value in zip(missing, values, strict=True):
            row["melting_point_value"] = float(value)


def export_md_dataset(root: Path, output: Path, *, melting_points: dict[str, float] | None = None,
                      melting_model: str | os.PathLike[str] | None = None) -> dict[str, int]:
    """Write the QHA dataset that ``python -m tips.labels.md campaign init --dataset`` and tips.fit.cache read.

    ``structures.bin`` holds one ``numpy.savez`` archive per complete material with its relaxed structures.
    ``qha.bin`` holds one per material with an eligible fit domain: the label nodes (the fit domain of the
    relative-ASR rule) and the arrays of :func:`_node_arrays`. ``records.parquet`` has one row per material with the
    offsets of its archives. ``qha_available`` is false without an eligible fit domain.

    ``melting_points`` [K] by material id go to ``melting_point_value``. Without one, ``melting_model`` gives an
    estimate from the composition. ``campaign init`` needs the value to draw temperatures.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq
    from pymatgen.core import Composition

    from tips.labels.md.campaign_store import QHA_DATASET_LAYOUT

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    melting_points = melting_points or {}
    rows: list[dict[str, Any]] = []
    skipped = 0
    with open(output / ".structures.bin.tmp", "wb") as structures, open(output / ".qha.bin.tmp", "wb") as qha:
        for directory in iter_material_dirs(root):
            record = json.loads((directory / "material.json").read_text())
            if record.get("status") != "complete" or not record.get("supercell"):
                skipped += 1
                continue
            material_id = str(record["material_id"])
            numbers = np.asarray(record["numbers"], dtype=np.int64)
            nodes = pq.read_table(directory / "nodes.parquet").to_pylist()
            arrays = _structure_payload(material_id, numbers, nodes)
            structures_offset = structures.tell()
            structures_length = structures.write(_npz_bytes(arrays))
            fit = record.get("fit_domain_relative_asr") or {}
            available = bool(fit.get("fit_eligible"))
            qha_offset = qha_length = None
            if available:
                qha_offset = qha.tell()
                qha_length = qha.write(_npz_bytes(_qha_payload(material_id, fit, nodes)))
            supercell = record["supercell"]
            rows.append({
                "row_index": len(rows),
                "mpid": material_id,
                "composition": Composition(Counter(chemical_symbols[number] for number in numbers)).formula,
                "e_above_hull": None,
                "melting_point_error": None,
                "melting_point_value": melting_points.get(material_id, math.nan),
                "qha_available": available,
                "qha_unavailable_reason": None if available else fit.get("outcome"),
                "qha_strain_count": len(fit["selected_linear_strain"]) if available else 0,
                "structure_count": len(arrays["labels"]),
                "supercell_natoms": int(supercell["supercell_natoms"]),
                "matrix_determinant": int(supercell["matrix_determinant"]),
                "structures_offset": structures_offset,
                "structures_length": structures_length,
                "qha_offset": qha_offset,
                "qha_length": qha_length,
                "result_json": json.dumps({"material_id": material_id, "fit_domain": fit, "supercell": supercell,
                                           "nodes": [{"node_id": "center", "decision": _center_decision(nodes)}],
                                           "structural_outcome": record.get("structural_outcome")}, sort_keys=True),
            })
    if melting_model is not None:
        _add_melting_estimates(rows, melting_model)
    schema = pa.schema([
        ("row_index", pa.int64()), ("mpid", pa.string()), ("composition", pa.string()),
        ("e_above_hull", pa.float64()), ("melting_point_value", pa.float64()), ("melting_point_error", pa.float64()),
        ("qha_available", pa.bool_()), ("qha_unavailable_reason", pa.string()),
        ("qha_strain_count", pa.int16()), ("structure_count", pa.int16()), ("supercell_natoms", pa.int32()),
        ("matrix_determinant", pa.int32()), ("structures_offset", pa.int64()), ("structures_length", pa.int64()),
        ("qha_offset", pa.int64()), ("qha_length", pa.int64()), ("result_json", pa.large_string()),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output / ".records.parquet.tmp")
    for name in ("structures.bin", "qha.bin", "records.parquet"):
        os.replace(output / f".{name}.tmp", output / name)
    manifest = {
        "format": f"tips-{QHA_DATASET_LAYOUT}",
        "record_count": len(rows),
        "records": "records.parquet",
        "payloads": {"structures": "structures.bin", "qha": "qha.bin"},
        "payload_format": "concatenated numpy.savez archives indexed by offset and length",
        "qha_nodes": "fit domain of the relative-ASR rule (fit_domain_relative_asr)",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {"materials": len(rows), "with_qha": sum(row["qha_available"] for row in rows), "skipped": skipped,
            "without_melting_point": sum(not math.isfinite(row["melting_point_value"]) for row in rows)}
