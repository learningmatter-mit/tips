"""Files of a campaign: indexed task manifests, the source QHA dataset, and the material bundles."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_settings import CAMPAIGN_FORMAT, DatasetCampaignError, _positive_int
from .fl_records import _atomic_json, _atomic_path
from .retention import (
    RetentionError,
    check_material,
    material_bundle_path,
    put_material_record,
    read_material_bundle,
    read_material_bundle_metadata,
    temperature_key,
)

# The layout of the source QHA dataset (the end of its manifest's ``format``).
QHA_DATASET_LAYOUT = "qha-parquet-binary-dataset-v1"


def _json_line(record: Mapping[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def _manifest_paths(root: Path, stage: str) -> tuple[Path, Path]:
    if stage not in {"npt", "fl"}:
        raise DatasetCampaignError("stage must be 'npt' or 'fl'")
    directory = root / "manifests"
    return directory / f"{stage}-tasks.jsonl", directory / f"{stage}-tasks.offsets.npy"


def _write_indexed_jsonl(root: Path, stage: str, records: Iterable[Mapping[str, Any]]) -> int:
    """Write a task manifest and the byte offset of each task, and return the number of tasks."""

    data_path, offsets_path = _manifest_paths(root, stage)
    offsets: list[int] = []
    with _atomic_path(data_path) as data_tmp, _atomic_path(offsets_path) as offsets_tmp:
        with data_tmp.open("wb") as handle:
            for record in records:
                offsets.append(handle.tell())
                handle.write(_json_line(record))
        with offsets_tmp.open("wb") as handle:
            np.save(handle, np.asarray(offsets, dtype=np.uint64), allow_pickle=False)
    return len(offsets)


def _read_indexed_records(root: Path, stage: str, start: int, count: int) -> list[dict[str, Any]]:
    """Read up to ``count`` tasks from index ``start``."""

    data_path, offsets_path = _manifest_paths(root, stage)
    offsets = np.load(offsets_path, mmap_mode="r", allow_pickle=False)
    if not 0 <= start < len(offsets):
        raise DatasetCampaignError(f"task index {start} is outside the {stage} manifest of length {len(offsets)}")
    count = min(len(offsets) - start, _positive_int(count, "batch_size"))
    with data_path.open("rb") as handle:
        handle.seek(int(offsets[start]))
        return [json.loads(handle.readline()) for _ in range(count)]


def _iter_indexed_records(root: Path, stage: str) -> Iterable[dict[str, Any]]:
    with _manifest_paths(root, stage)[0].open("rb") as handle:
        for line in handle:
            yield json.loads(line)


def manifest_count(root: str | os.PathLike[str], stage: str) -> int:
    """Number of material tasks of a stage. FL tasks count once the NPT gate is complete."""

    campaign_root = Path(root).expanduser().resolve()
    if stage == "fl":
        summary_path = campaign_root / "npt-summary.json"
        if not summary_path.is_file():
            raise DatasetCampaignError("collect-npt must complete before FL tasks are used")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        failed = int(summary.get("failed_states", 0)) and not summary.get("allow_failed", False)
        if int(summary.get("pending_states", -1)) != 0 or failed:
            raise DatasetCampaignError("NPT gate is incomplete; FL tasks are not runnable")
    _, offsets_path = _manifest_paths(campaign_root, stage)
    return len(np.load(offsets_path, mmap_mode="r", allow_pickle=False))


def _read_archive(root: Path, name: str, offset: int, length: int) -> dict[str, np.ndarray]:
    """Read one ``numpy.savez`` payload of the dataset archive ``name.bin``."""

    path = root / f"{name}.bin"
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(length)
    if len(payload) != length:
        raise DatasetCampaignError(f"short {name} payload at offset {offset}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
        return {key: np.asarray(stored[key]) for key in stored.files}


def _iter_dataset_rows(dataset_root: Path) -> Iterable[dict[str, Any]]:
    try:
        from pyarrow import parquet
    except ImportError as error:
        raise DatasetCampaignError("campaign initialization requires pyarrow") from error
    columns = (
        "row_index",
        "mpid",
        "composition",
        "melting_point_value",
        "qha_available",
        "supercell_natoms",
        "matrix_determinant",
        "structures_offset",
        "structures_length",
        "qha_offset",
        "qha_length",
        "result_json",
    )
    source = parquet.ParquetFile(dataset_root / "records.parquet")
    for batch in source.iter_batches(batch_size=1024, columns=columns):
        yield from batch.to_pylist()


def _load_campaign(root: str | os.PathLike[str]) -> tuple[Path, dict[str, Any]]:
    path = Path(root).expanduser().resolve()
    manifest_path = path / "campaign.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetCampaignError(f"cannot load campaign: {manifest_path}") from error
    if manifest.get("format") != CAMPAIGN_FORMAT:
        raise DatasetCampaignError(f"unsupported campaign format: {manifest.get('format')}")
    return path, manifest


def _load_base_cell(structures: Mapping[str, np.ndarray], label: str) -> Any:
    """Structure of a material's archive with a strain label such as ``center_second``."""

    from ase import Atoms

    labels = np.asarray(structures["labels"], dtype=str)
    matches = np.flatnonzero(labels == label)
    if len(matches) != 1:
        raise DatasetCampaignError(f"structure archive has no unique {label!r} entry")
    index = int(matches[0])
    return Atoms(
        numbers=np.asarray(structures["numbers"], dtype=np.int64),
        positions=np.asarray(structures["positions"][index], dtype=np.float64),
        cell=np.asarray(structures["cells"][index], dtype=np.float64),
        pbc=np.asarray(structures["pbc"], dtype=bool),
    )


def _atoms_to_extxyz_bytes(atoms: Any) -> bytes:
    from ase.io import write

    stream = io.StringIO()
    clean = atoms.copy()
    clean.calc = None
    clean.set_constraint([])
    write(stream, clean, format="extxyz")
    return stream.getvalue().encode("utf-8")


def _atoms_from_extxyz_bytes(value: bytes) -> Any:
    from ase.io import read

    return read(io.StringIO(value.decode("utf-8")), format="extxyz")


def _write_bytes_once(path: Path, value: bytes) -> None:
    if path.exists():
        if path.read_bytes() != value:
            raise DatasetCampaignError(f"refusing to replace incompatible file: {path}")
        return
    with _atomic_path(path) as temporary, temporary.open("xb") as handle:
        handle.write(value)


def _write_json_once(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise DatasetCampaignError(f"refusing to replace incompatible file: {path}")
        return
    _atomic_json(path, value)


def _material_identity(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "mpid": str(task["mpid"]),
        "composition": str(task["composition"]),
        "source_row_index": int(task["source_row_index"]),
    }


def _bundle_path(root: Path, task: Mapping[str, Any]) -> Path:
    return material_bundle_path(root, str(task["mpid"]))


def _bundle_metadata(root: Path, task: Mapping[str, Any]) -> dict[str, Any] | None:
    """Metadata of a material's bundle, or None before its first record."""

    path = _bundle_path(root, task)
    if not path.is_file():
        return None
    try:
        metadata = read_material_bundle_metadata(path)
        check_material(metadata, _material_identity(task), path)
    except RetentionError as error:
        raise DatasetCampaignError(str(error)) from error
    return metadata


def _bundle_payloads(root: Path, task: Mapping[str, Any]) -> dict[str, np.ndarray]:
    try:
        return read_material_bundle(_bundle_path(root, task))[1]
    except RetentionError as error:
        raise DatasetCampaignError(str(error)) from error


def _condition_state(metadata: Mapping[str, Any] | None, condition: Mapping[str, Any]) -> dict[str, Any] | None:
    """Retained record of one temperature state, or None."""

    if metadata is None:
        return None
    return metadata["states"].get(temperature_key(float(condition["temperature_K"])))


def _put_material_record(
    root: Path,
    task: Mapping[str, Any],
    name: str,
    record: Mapping[str, Any],
    payloads: Mapping[str, bytes] | None = None,
) -> None:
    try:
        put_material_record(
            _bundle_path(root, task), material=_material_identity(task), name=name, record=record, payloads=payloads
        )
    except RetentionError as error:
        raise DatasetCampaignError(str(error)) from error
