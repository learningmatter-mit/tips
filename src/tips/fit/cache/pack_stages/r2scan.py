"""The r2scan stage of from_pack: the inputs of the r2SCAN fit in the layouts that tips.fit.level reads."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tips.fit.cache.files import atomic_save, write_text

from .folder import (
    CACHE,
    CATALOG,
    EOS_LABELS,
    EXCLUDE_IDS,
    R2SCAN_LABELS,
    STATIC_TARGETS,
    Record,
    _matrix,
    _Pack,
    _strings,
    dataset_path,
    log,
    write_catalog,
    write_json,
    write_table,
)

R2SCAN_PARTS = ("r2scan/materials", "r2scan/harmonic", "r2scan/eos", "r2scan/static_targets", "r2scan/static_baseline")
# The harmonic label set (tips.fit.level.labels) has one row per material with the columns of each side: pbe_* of
# uma-s-1p1, pet_* and uma_* of the two r2SCAN teachers, and r2_* of the material's teacher. A side without a result is
# not ok, not stable and NaN.
LABEL_SIDES = {"pbe": "uma-s-1p1", "pet": "pet-omatpes-l", "uma": "uma-s-1p2p1-ft-r2scan"}
# Column suffix in the label set and column of r2scan/harmonic.
HARMONIC_COLUMNS = {
    "ok": "ok", "stable": "stable", "teacher_valid": "teacher_valid", "volume_A3_per_atom": "volume_A3_per_atom",
    "zpe_eV": "zero_point_energy_eV_per_atom", "log_energy": "log_phonon_energy", "S298_J": "entropy_298_J_per_K_mol",
}
FLAG_COLUMNS = ("ok", "stable")
HARMONIC_ARRAYS = {
    "F_eV": "f_vib_eV_per_atom", "S_eV_K": "entropy_eV_per_atom_K", "Cv_eV_K": "heat_capacity_cv_eV_per_atom_K",
}
# Columns of the static targets and of the EOS labels, and the columns of the pack that they come from.
TARGET_COLUMNS = {
    "y_eV_per_atom": "target_eV_per_atom", "baseline_elements_eV_per_atom": "baseline_elements_eV_per_atom",
    "dE_target_eV_per_atom": "target_delta_eV_per_atom", "p_target_GPa": "target_pressure_GPa", "valid": "valid",
}
EOS_COLUMNS = {
    "material_id": "material_id", "teacher": "teacher", "eos_ok": "eos_ok", "rms_E_meV_r2": "r2scan_fit_rms_meV",
    "rms_E_meV_pbe": "pbe_fit_rms_meV", "dlnB0": "dln_bulk_modulus", "gamma_log_r2": "r2scan_gruneisen_log",
    "gamma_log_pbe": "pbe_gruneisen_log",
}


def _folder_materials(out: Path) -> Sequence[str]:
    """The sorted material ids of the folder."""

    split = pq.read_table(dataset_path(out, CACHE) / "split_manifest.parquet", columns=["material_id"])
    return pd.Index(sorted(_strings(split.column("material_id"))))


def _side(harmonic: pa.Table, index, model: str) -> dict[str, np.ndarray]:
    """The results of ``model`` in the rows of ``index``. teacher_valid is 1, 0 or NaN (no result)."""

    rows = harmonic.filter(pc.equal(harmonic.column("model"), model))
    position = index.get_indexer(_strings(rows.column("material_id")))
    keep = position >= 0
    out = {}
    for suffix, column in HARMONIC_COLUMNS.items():
        array = np.full(len(index), np.nan)
        values = rows.column(column).cast(pa.float64()).fill_null(np.nan)
        array[position[keep]] = np.asarray(values.to_numpy(zero_copy_only=False))[keep]
        out[suffix] = array == 1.0 if suffix in FLAG_COLUMNS else array
    return out


def r2scan_label_set(pack: _Pack, ids: Sequence[str]) -> tuple[pa.Table, np.ndarray]:
    """The table of the harmonic label set in the row order of r2scan/materials, and the teacher's side of each row."""

    materials = pack.frame("r2scan/materials")
    materials = materials[materials.material_id.isin(set(ids))].reset_index(drop=True)
    index = pd.Index(materials.material_id.astype(str))
    split = pack.frame("training/structures", columns=["material_id", "split"]).set_index("material_id").split
    split = split.reindex(index)
    if split.isna().any():
        raise SystemExit("r2scan/materials lists materials that are not training structures")
    harmonic = pack.table("r2scan/harmonic", columns=["material_id", "model", *HARMONIC_COLUMNS.values()])
    sides = {name: _side(harmonic, index, model) for name, model in LABEL_SIDES.items()}
    teacher = materials.routed_teacher.astype(str)
    side = teacher.map({LABEL_SIDES[name]: name for name in ("pet", "uma")})
    if side.isna().any():
        raise SystemExit(f"r2scan/materials: unknown teachers {sorted(set(teacher[side.isna()]))}")
    sides["r2"] = {c: np.where(side == "pet", sides["pet"][c], sides["uma"][c]) for c in HARMONIC_COLUMNS}
    columns: dict[str, Any] = {
        "material_id": index.to_numpy(), "comp_key": materials.composition_key.to_numpy(),
        "teacher": teacher.to_numpy(), "split": split.astype(str).to_numpy(),
        "has_qha": materials.qha_main_run.to_numpy(bool), "pbe_gruneisen": materials.pbe_gruneisen.to_numpy(float),
        **{f"{name}_{c}": values for name, columns in sides.items() for c, values in columns.items()},
    }
    return pa.table({name: pa.array(values) for name, values in columns.items()}), side.to_numpy()


def label_arrays(pack: _Pack, ids: Sequence[str], side: np.ndarray):
    """Yield the name ``<side>_<quantity>`` and values [materials, temperatures] of each array of the label set."""

    index = pd.Index(list(ids))
    for key, column in HARMONIC_ARRAYS.items():
        values = pack.table("r2scan/harmonic", columns=["material_id", "model", column])
        models = _strings(values.column("model"))
        position = index.get_indexer(_strings(values.column("material_id")))
        stored = _matrix(values.column(column), np.float32)
        del values
        sides = {}
        for name, model in LABEL_SIDES.items():
            rows = (models == model) & (position >= 0)
            array = np.full((len(index), stored.shape[1]), np.nan, np.float32)
            array[position[rows]] = stored[rows]
            sides[name] = array
            yield f"{name}_{key}", array
        yield f"r2_{key}", np.where((side == "pet")[:, None], sides["pet"], sides["uma"])


def write_r2scan_labels(out: Path, pack: _Pack, ids: Sequence[str]) -> dict:
    """Write the table and the arrays of the harmonic label set. The manifest is written after the other tables."""

    root = dataset_path(out, R2SCAN_LABELS)
    table, side = r2scan_label_set(pack, ids)
    write_table(root / "labels.parquet", table)
    temperatures = pack.temperatures("r2scan/harmonic")
    atomic_save(root / "arrays" / "T_K.npy", np.asarray(temperatures, np.float64))
    for name, values in label_arrays(pack, _strings(table.column("material_id")), side):
        if values.shape[1] != temperatures.size:
            raise SystemExit(f"r2scan/harmonic: {values.shape[1]} values per row, {temperatures.size} temperatures")
        atomic_save(root / "arrays" / f"{name}.npy", values)
    return {"materials": table.num_rows,
            **{f"{name}_rows": int(np.asarray(table.column(f"{name}_ok")).sum()) for name in LABEL_SIDES}}


def write_label_manifest(out: Path, counts: dict) -> None:
    write_json(dataset_path(out, R2SCAN_LABELS) / "manifest.json", {
        "complete": True, "source": "the data pack's r2scan/materials and r2scan/harmonic (tips.fit.cache.from_pack)",
        "sides": {**LABEL_SIDES, "r2": "the material's teacher"},
        "arrays": {f"<side>_{key}": f"r2scan/harmonic {column} [materials, T_K]"
                   for key, column in HARMONIC_ARRAYS.items()},
        "counts": counts,
    })


def write_static_targets(out: Path, pack: _Pack, ids: Sequence[str]) -> dict:
    """Write the static targets, the element baseline and the excluded ids."""

    targets = pack.frame("r2scan/static_targets")
    targets = targets[targets.material_id.isin(set(ids))].reset_index(drop=True)
    split = pq.read_table(dataset_path(out, CACHE) / "split_manifest.parquet", columns=["material_id", "split"])
    split = split.to_pandas().set_index("material_id").split.reindex(targets.material_id)
    frame = pd.DataFrame({"material_id": targets.material_id.astype(str), "split": split.astype(str).to_numpy(),
                          **{column: targets[source] for column, source in TARGET_COLUMNS.items()}})
    root = dataset_path(out, STATIC_TARGETS)
    write_table(root / "targets.parquet", pa.Table.from_pandas(frame, preserve_index=False))
    baseline = pack.frame("r2scan/static_baseline")
    write_json(root / "baseline.json", {
        "element_baseline_eV": {str(int(z)): float(v) for z, v in zip(baseline.atomic_number,
                                                                     baseline.baseline_eV_per_atom)},
        "hubbard_eV": {str(int(z)): float(v) for z, v in zip(baseline.atomic_number, baseline.hubbard_eV_per_atom)
                       if np.isfinite(v)},
    })
    excluded = sorted(targets.material_id[targets.fit_excluded.to_numpy(bool)].astype(str))
    write_text(dataset_path(out, EXCLUDE_IDS), "".join(f"{m}\n" for m in excluded))
    return {"targets": len(frame), "valid": int(frame.valid.sum()), "baseline_elements": len(baseline),
            "excluded": len(excluded)}


def write_eos_labels(out: Path, pack: _Pack, ids: Sequence[str]) -> int:
    eos = pack.frame("r2scan/eos", columns=list(EOS_COLUMNS.values()))
    eos = eos[eos.material_id.isin(set(ids))].rename(columns={v: k for k, v in EOS_COLUMNS.items()})
    write_table(dataset_path(out, EOS_LABELS), pa.Table.from_pandas(eos, preserve_index=False))
    return len(eos)


def build_r2scan(out: Path) -> dict[str, Any]:
    """Write the datasets of the r2SCAN fit and add them to the catalog."""

    out = Path(out)
    record = Record.read(out)
    pack = _Pack(record.pack)
    missing = [part for part in R2SCAN_PARTS if not pack.has(part)]
    if missing:
        raise SystemExit(f"the pack {pack.root} lacks the r2SCAN fit's inputs {missing}")
    ids = _folder_materials(out)
    counts: dict[str, Any] = {}
    log(f"r2scan: {len(ids)} materials")
    counts["labels"] = write_r2scan_labels(out, pack, ids)
    log("r2scan: harmonic label set")
    counts["static_targets"] = write_static_targets(out, pack, ids)
    counts["eos_labels"] = write_eos_labels(out, pack, ids)
    write_label_manifest(out, counts["labels"])
    write_catalog(out)
    log(f"r2scan: done ({out / CATALOG})")
    return counts
