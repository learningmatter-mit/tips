"""The QHA archive: records.parquet and the NPZ payloads concatenated in qha.bin and structures.bin."""

from __future__ import annotations

import io
import math
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
from ase import Atoms

from tips.data import CachedQHAPrimitives
from tips.fit import catalog

from .settings import KB_EV_PER_K

DEFAULT_DATASET_ROOT = catalog.at("qha/archive")

SAFE_RECORD_COLUMNS = (
    "row_index",
    "mpid",
    "composition",
    "e_above_hull",
    "melting_point_value",
    "melting_point_error",
    "qha_available",
    "qha_strain_count",
    "structure_count",
    "supercell_natoms",
    "matrix_determinant",
    "structures_offset",
    "structures_length",
    "qha_offset",
    "qha_length",
)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


@dataclass(frozen=True, slots=True)
class QHARecord:
    """Metadata that locate one material in the binary archives."""

    row_index: int
    material_id: str
    composition: str
    e_above_hull_eV_per_atom: float | None
    melting_point_K: float | None
    melting_point_error_K: float | None
    qha_strain_count: int
    structure_count: int
    supercell_natoms: int
    matrix_determinant: int
    structures_offset: int
    structures_length: int
    qha_offset: int | None
    qha_length: int | None

    @property
    def has_qha(self) -> bool:
        return self.qha_offset is not None

    @classmethod
    def structure_only(cls, row: Mapping[str, Any]) -> QHARecord:
        """A record without QHA results, such as a material with MD labels only."""

        if row["structures_offset"] is None or row["structures_length"] is None:
            raise ValueError("Record is missing its structure byte range.")
        return cls(
            row_index=int(row["row_index"]),
            material_id=str(row["mpid"]),
            composition=str(row["composition"]),
            e_above_hull_eV_per_atom=_optional_float(row["e_above_hull"]),
            melting_point_K=_optional_float(row["melting_point_value"]),
            melting_point_error_K=_optional_float(row["melting_point_error"]),
            qha_strain_count=0,
            structure_count=int(row["structure_count"]),
            supercell_natoms=int(row["supercell_natoms"]),
            matrix_determinant=int(row["matrix_determinant"]),
            structures_offset=int(row["structures_offset"]),
            structures_length=int(row["structures_length"]),
            qha_offset=None,
            qha_length=None,
        )

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> QHARecord:
        if not bool(row["qha_available"]):
            raise ValueError("QHARecord requires qha_available=true.")
        if row["qha_offset"] is None or row["qha_length"] is None:
            raise ValueError("Available record is missing its QHA byte range.")
        return cls(
            row_index=int(row["row_index"]),
            material_id=str(row["mpid"]),
            composition=str(row["composition"]),
            e_above_hull_eV_per_atom=_optional_float(row["e_above_hull"]),
            melting_point_K=_optional_float(row["melting_point_value"]),
            melting_point_error_K=_optional_float(row["melting_point_error"]),
            qha_strain_count=int(row["qha_strain_count"]),
            structure_count=int(row["structure_count"]),
            supercell_natoms=int(row["supercell_natoms"]),
            matrix_determinant=int(row["matrix_determinant"]),
            structures_offset=int(row["structures_offset"]),
            structures_length=int(row["structures_length"]),
            qha_offset=int(row["qha_offset"]),
            qha_length=int(row["qha_length"]),
        )


@dataclass(frozen=True, slots=True)
class QHAData:
    """Harmonic data of one material on a temperature-volume grid."""

    temperatures_K: npt.NDArray[np.float64]
    linear_strain: npt.NDArray[np.float64]
    volume_A3_per_atom: npt.NDArray[np.float64]
    energy_eV_per_atom: npt.NDArray[np.float64]
    free_energy_eV_per_atom: npt.NDArray[np.float64]
    entropy_eV_per_atom_K: npt.NDArray[np.float64]
    heat_capacity_cv_eV_per_atom_K: npt.NDArray[np.float64]

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, npt.NDArray[Any]]) -> QHAData:
        required = {
            "temperatures_K",
            "linear_strain",
            "volume_A3_per_atom",
            "energy_ev_per_atom",
            "free_energy_ev_per_atom",
            "entropy_ev_per_atom_K",
            "heat_capacity_cv_ev_per_atom_K",
        }
        missing = sorted(required.difference(arrays))
        if missing:
            raise ValueError(f"QHA payload is missing arrays: {missing}")

        temperatures = np.asarray(arrays["temperatures_K"], dtype=np.float64)
        strain = np.asarray(arrays["linear_strain"], dtype=np.float64)
        volume = np.asarray(arrays["volume_A3_per_atom"], dtype=np.float64)
        energy = np.asarray(arrays["energy_ev_per_atom"], dtype=np.float64)
        free_energy = np.asarray(arrays["free_energy_ev_per_atom"], dtype=np.float64)
        entropy = np.asarray(arrays["entropy_ev_per_atom_K"], dtype=np.float64)
        heat_capacity = np.asarray(arrays["heat_capacity_cv_ev_per_atom_K"], dtype=np.float64)

        if temperatures.ndim != 1 or temperatures.size < 3:
            raise ValueError("temperatures_K must be a one-dimensional grid.")
        if not np.all(np.diff(temperatures) > 0.0):
            raise ValueError("temperatures_K must be strictly increasing.")
        n_volume = volume.size
        if strain.shape != (n_volume,) or energy.shape != (n_volume,):
            raise ValueError("Strain, volume, and energy arrays must have matching lengths.")
        expected_surface_shape = (temperatures.size, n_volume)
        for name, array in {
            "free_energy": free_energy,
            "entropy": entropy,
            "heat_capacity": heat_capacity,
        }.items():
            if array.shape != expected_surface_shape:
                raise ValueError(
                    f"{name} has shape {array.shape}; expected {expected_surface_shape}."
                )
        for name, array in {
            "temperatures": temperatures,
            "strain": strain,
            "volume": volume,
            "energy": energy,
            "free_energy": free_energy,
            "entropy": entropy,
            "heat_capacity": heat_capacity,
        }.items():
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains non-finite values.")
        if np.any(volume <= 0.0):
            raise ValueError("Volumes must be positive.")
        center_indices = np.flatnonzero(np.isclose(strain, 0.0, rtol=0.0, atol=1.0e-12))
        if center_indices.size != 1:
            raise ValueError("linear_strain must contain exactly one zero-strain node.")

        order = np.argsort(volume, kind="stable")
        if np.any(np.diff(volume[order]) <= 0.0):
            raise ValueError("Volumes must be distinct.")
        return cls(
            temperatures_K=np.ascontiguousarray(temperatures),
            linear_strain=np.ascontiguousarray(strain[order]),
            volume_A3_per_atom=np.ascontiguousarray(volume[order]),
            energy_eV_per_atom=np.ascontiguousarray(energy[order]),
            free_energy_eV_per_atom=np.ascontiguousarray(free_energy[:, order]),
            entropy_eV_per_atom_K=np.ascontiguousarray(entropy[:, order]),
            heat_capacity_cv_eV_per_atom_K=np.ascontiguousarray(heat_capacity[:, order]),
        )

    @property
    def center_index(self) -> int:
        return int(np.flatnonzero(np.isclose(self.linear_strain, 0.0, rtol=0.0, atol=1.0e-12))[0])

    def nodes(self, selection: slice) -> QHAData:
        """The data on a contiguous range of volume nodes."""

        return replace(
            self,
            linear_strain=self.linear_strain[selection],
            volume_A3_per_atom=self.volume_A3_per_atom[selection],
            energy_eV_per_atom=self.energy_eV_per_atom[selection],
            free_energy_eV_per_atom=self.free_energy_eV_per_atom[:, selection],
            entropy_eV_per_atom_K=self.entropy_eV_per_atom_K[:, selection],
            heat_capacity_cv_eV_per_atom_K=self.heat_capacity_cv_eV_per_atom_K[:, selection],
        )

    def thermal_helmholtz_eV_per_atom(self) -> npt.NDArray[np.float64]:
        """Electronic plus vibrational energy."""

        return self.energy_eV_per_atom[None, :] + self.free_energy_eV_per_atom

    def classical_harmonic(self) -> QHAData:
        """Classical-harmonic surfaces ``F = 3 kB T ln(theta_log(V)/T)`` and ``S = 3 kB (1 + ln(T/theta_log))``.

        The ``T = 0`` row is zero and never queried.
        """

        temperatures = self.temperatures_K
        log_theta = _node_log_mean_phonon_temperature(self)
        positive = temperatures > 0.0
        log_t = np.log(np.where(positive, temperatures, 1.0))[:, None]
        free = np.where(
            positive[:, None],
            3.0 * KB_EV_PER_K * temperatures[:, None] * (log_theta[None, :] - log_t),
            0.0,
        )
        entropy = np.where(
            positive[:, None], 3.0 * KB_EV_PER_K * (1.0 + log_t - log_theta[None, :]), 0.0
        )
        return replace(self, free_energy_eV_per_atom=free, entropy_eV_per_atom_K=entropy)

    @classmethod
    def from_cached_primitives(cls, primitives: CachedQHAPrimitives) -> QHAData:
        """The harmonic data stored in a training cache."""

        volumes = np.asarray(primitives.volume_A3_per_atom, dtype=np.float64)
        temperature_count = np.asarray(primitives.temperatures_K).size
        volume_count = volumes.size
        zeros = np.zeros((temperature_count, volume_count), dtype=np.float64)
        linear_strain = np.arange(volume_count, dtype=np.float64)
        center = int(
            np.argmin(
                np.abs(primitives.energy_eV_per_atom - primitives.reference_energy_eV_per_atom)
            )
        )
        linear_strain -= float(center)
        return cls(
            temperatures_K=np.asarray(primitives.temperatures_K, dtype=np.float64),
            linear_strain=linear_strain,
            volume_A3_per_atom=volumes,
            energy_eV_per_atom=np.asarray(primitives.energy_eV_per_atom, dtype=np.float64),
            free_energy_eV_per_atom=np.asarray(
                primitives.free_energy_eV_per_atom, dtype=np.float64
            ),
            entropy_eV_per_atom_K=np.asarray(primitives.entropy_eV_per_atom_K, dtype=np.float64),
            heat_capacity_cv_eV_per_atom_K=zeros,
        )


def _node_log_mean_phonon_temperature(qha: QHAData) -> npt.NDArray[np.float64]:
    """``ln theta_log(V)`` of each node from its entropy at 3000 K and at the top grid temperature, with the leading
    ``1/T^2`` quantum correction removed."""

    temperatures = qha.temperatures_K
    high = float(temperatures[-1])
    low = min(3000.0, 0.75 * high)
    s_low = np.asarray(
        [
            np.interp(low, temperatures, qha.entropy_eV_per_atom_K[:, j])
            for j in range(qha.volume_A3_per_atom.size)
        ]
    )
    s_high = qha.entropy_eV_per_atom_K[-1]
    correction = (s_low - s_high - 3.0 * KB_EV_PER_K * np.log(low / high)) / (
        1.0 / high**2 - 1.0 / low**2
    )
    return 1.0 + np.log(high) - (s_high + correction / high**2) / (3.0 * KB_EV_PER_K)


def read_record_table(
    root: str | os.PathLike[str] = DEFAULT_DATASET_ROOT,
    *,
    columns: Sequence[str] = SAFE_RECORD_COLUMNS,
    qha_only: bool = True,
):
    """Read the metadata columns, by default of the records with QHA results."""

    requested = tuple(columns)
    unknown = sorted(set(requested).difference(SAFE_RECORD_COLUMNS))
    if unknown:
        raise ValueError(f"Unsafe or unknown record columns requested: {unknown}")
    return pq.read_table(
        Path(root) / "records.parquet",
        columns=list(requested),
        filters=[("qha_available", "=", True)] if qha_only else None,
    )


def pread_exact(
    file_descriptor: int,
    *,
    offset: int,
    length: int,
    maximum_length: int = 64 * 1024 * 1024,
) -> bytes:
    """Read exactly ``length`` bytes at ``offset`` without moving the file position."""

    if offset < 0 or length <= 0:
        raise ValueError(f"Invalid byte range offset={offset}, length={length}.")
    if length > maximum_length:
        raise ValueError(f"Payload length {length} exceeds limit {maximum_length}.")
    file_size = os.fstat(file_descriptor).st_size
    if offset > file_size or length > file_size - offset:
        raise ValueError(
            f"Byte range [{offset}, {offset + length}) exceeds archive size {file_size}."
        )

    chunks: list[bytes] = []
    remaining = length
    cursor = offset
    while remaining:
        chunk = os.pread(file_descriptor, remaining, cursor)
        if not chunk:
            raise EOFError(f"Short read at byte {cursor}; expected {remaining} more bytes.")
        chunks.append(chunk)
        cursor += len(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class BinaryNPZArchive:
    """Lazy reader of concatenated NPZ payloads. It reopens the file in each process."""

    def __init__(self, path: str | os.PathLike[str], maximum_length: int = 64 << 20):
        self.path = Path(path)
        self.maximum_length = int(maximum_length)
        self._fd: int | None = None

    def _file_descriptor(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def read(self, offset: int, length: int) -> dict[str, npt.NDArray[Any]]:
        payload = pread_exact(
            self._file_descriptor(),
            offset=int(offset),
            length=int(length),
            maximum_length=self.maximum_length,
        )
        if not payload.startswith(b"PK\x03\x04"):
            raise ValueError(f"Payload at offset {offset} is not an NPZ archive.")
        try:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                return {name: np.array(archive[name], copy=True) for name in archive.files}
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid NPZ payload at offset {offset}.") from error

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fd"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except OSError:
            pass


def decode_center_structure(
    arrays: Mapping[str, npt.NDArray[Any]],
    *,
    material_id: str | None = None,
) -> Atoms:
    """The archive's relaxed center structure."""

    required = {"labels", "numbers", "positions", "cells", "pbc"}
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Structure payload is missing arrays: {missing}")
    labels = np.asarray(arrays["labels"]).astype(str)
    positions = np.asarray(arrays["positions"], dtype=np.float64)
    cells = np.asarray(arrays["cells"], dtype=np.float64)
    numbers = np.asarray(arrays["numbers"], dtype=np.int64)
    pbc = np.asarray(arrays["pbc"], dtype=np.bool_)
    if labels.ndim != 1 or positions.ndim != 3 or cells.shape != (labels.size, 3, 3):
        raise ValueError("Malformed structure archive shapes.")
    if positions.shape[:2] != (labels.size, numbers.size) or positions.shape[2] != 3:
        raise ValueError("Positions do not match labels and atomic numbers.")

    matches = np.flatnonzero(labels == "center_second")
    if matches.size == 0:
        matches = np.flatnonzero(labels == "center")
    if matches.size != 1:
        raise ValueError(f"Expected exactly one center structure, found {matches.size}.")
    index = int(matches[0])
    if pbc.shape == (3,):
        center_pbc = pbc
    elif pbc.shape == (labels.size, 3):
        center_pbc = pbc[index]
    else:
        raise ValueError(f"Unexpected pbc shape {pbc.shape}.")

    atoms = Atoms(
        numbers=numbers,
        positions=positions[index],
        cell=cells[index],
        pbc=center_pbc,
    )
    atoms.info["archive_label"] = str(labels[index])
    if material_id is not None:
        atoms.info["material_id"] = material_id
    return atoms


class QHADataset:
    """The archive's records and payloads."""

    def __init__(self, root: str | os.PathLike[str] = DEFAULT_DATASET_ROOT):
        self.root = Path(root)
        self._qha_archive = BinaryNPZArchive(self.root / "qha.bin")
        self._structure_archive = BinaryNPZArchive(self.root / "structures.bin")
        self._records: tuple[QHARecord, ...] | None = None

    @property
    def records(self) -> tuple[QHARecord, ...]:
        if self._records is None:
            rows = read_record_table(self.root).to_pylist()
            records = [QHARecord.from_mapping(row) for row in rows]
            records.sort(key=lambda record: record.material_id)
            material_ids = [record.material_id for record in records]
            if len(material_ids) != len(set(material_ids)):
                raise ValueError("Dataset contains duplicate material identifiers.")
            self._records = tuple(records)
        return self._records

    def read_qha(self, record: QHARecord) -> QHAData:
        arrays = self._qha_archive.read(record.qha_offset, record.qha_length)
        result = QHAData.from_arrays(arrays)
        if result.linear_strain.size != record.qha_strain_count:
            raise ValueError(
                f"QHA strain count mismatch for {record.material_id}: "
                f"{result.linear_strain.size} != {record.qha_strain_count}."
            )
        return result

    def structure_only_records(self, material_ids: Collection[str]) -> tuple[QHARecord, ...]:
        """Records of the given materials that have a structure but no QHA results."""

        wanted = set(material_ids)
        rows = read_record_table(self.root, qha_only=False).to_pylist()
        records = [
            QHARecord.structure_only(row)
            for row in rows
            if str(row["mpid"]) in wanted
            and not bool(row["qha_available"])
            and row["structures_offset"] is not None
        ]
        return tuple(sorted(records, key=lambda record: record.material_id))

    def read_center_structure(self, record: QHARecord) -> Atoms:
        arrays = self._structure_archive.read(record.structures_offset, record.structures_length)
        return decode_center_structure(arrays, material_id=record.material_id)

    def close(self) -> None:
        self._qha_archive.close()
        self._structure_archive.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
