"""Material bundles: one ``.npz`` file per material with its records and compact payloads.

The array ``metadata_json`` holds the material identity, material-level records, and one record per
temperature under ``states``. Records name their payload arrays under ``payloads``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_FORMAT = "microuma-fl-material-bundle-v1"
_MATERIAL_ID = re.compile(r"[A-Za-z0-9._-]+")


class RetentionError(RuntimeError):
    """A missing or inconsistent material bundle."""


def temperature_key(temperature_K: float) -> str:
    """Key of a temperature state, in millikelvin."""

    value = float(temperature_K)
    if not math.isfinite(value) or value <= 0.0:
        raise RetentionError("temperature must be positive and finite")
    return f"T{round(value * 1000.0):09d}mK"


def material_bucket(mpid: str) -> str:
    """Directory of a material, one of 1000 by the number at the end of its identifier."""

    try:
        bucket = int(mpid.rsplit("-", 1)[-1]) % 1000
    except ValueError:
        bucket = sum(mpid.encode("utf-8")) % 1000
    return f"{bucket:03d}"


def material_bundle_path(root: str | os.PathLike[str], mpid: str) -> Path:
    identifier = str(mpid)
    if _MATERIAL_ID.fullmatch(identifier) is None:
        raise RetentionError(f"invalid material identifier: {identifier!r}")
    return Path(root) / "bundles" / material_bucket(identifier) / f"{identifier}.npz"


def _payload_array(value: bytes | np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        return np.frombuffer(value, dtype=np.uint8)
    if value.dtype == object:
        raise RetentionError("bundle payload arrays must not have object dtype")
    return value


def _read(path: str | os.PathLike[str], *, payloads: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata_json"].item()))
            names = [name for name in stored.files if name != "metadata_json"] if payloads else []
            arrays = {name: stored[name] for name in names}
    except (OSError, ValueError, KeyError) as error:
        raise RetentionError(f"cannot read material bundle: {source}") from error
    if metadata.get("format") != BUNDLE_FORMAT:
        raise RetentionError(f"unsupported material bundle: {source}")
    return metadata, arrays


def read_material_bundle_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read bundle metadata without decompressing the payloads."""

    return _read(path, payloads=False)[0]


def read_material_bundle(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read the metadata and the payload arrays of a bundle."""

    return _read(path, payloads=True)


def write_material_bundle(
    path: str | os.PathLike[str],
    metadata: Mapping[str, Any],
    payloads: Mapping[str, bytes | np.ndarray],
) -> Path:
    """Write a bundle atomically."""

    target = Path(path)
    encoded = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), allow_nan=False)
    arrays = {name: _payload_array(payload) for name, payload in payloads.items()}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, metadata_json=np.asarray(encoded), **arrays)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def check_material(metadata: Mapping[str, Any], material: Mapping[str, Any], path: Path) -> None:
    """Raise if a bundle belongs to another material."""

    for key in ("mpid", "composition", "source_row_index"):
        if metadata.get(key) != material.get(key):
            raise RetentionError(f"material bundle disagrees on {key}: {path}")


def _open_bundle(path: Path, material: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read the bundle of a material, or start an empty one."""

    if path.is_file():
        metadata, payloads = read_material_bundle(path)
        check_material(metadata, material, path)
        return metadata, payloads
    metadata = {
        "format": BUNDLE_FORMAT,
        "mpid": str(material["mpid"]),
        "composition": str(material["composition"]),
        "source_row_index": int(material["source_row_index"]),
        "states": {},
    }
    return metadata, {}


def _merge_payloads(
    existing: Mapping[str, Any],
    stored: dict[str, np.ndarray],
    payloads: Mapping[str, bytes | np.ndarray] | None,
    prefix: str,
) -> dict[str, str]:
    """Add payloads to the stored arrays and return the names that a record lists."""

    names = dict(existing.get("payloads", {}))
    for name, payload in (payloads or {}).items():
        names[name] = f"{prefix}__{name}"
        stored[names[name]] = _payload_array(payload)
    return names


def put_state(
    path: str | os.PathLike[str],
    *,
    material: Mapping[str, Any],
    temperature_K: float,
    record: Mapping[str, Any],
    payloads: Mapping[str, bytes | np.ndarray] | None = None,
) -> Path:
    """Merge a record into one temperature state of a bundle."""

    target = Path(path)
    metadata, stored = _open_bundle(target, material)
    key = temperature_key(temperature_K)
    existing = metadata["states"].get(key, {})
    metadata["states"][key] = {
        **existing,
        **record,
        "temperature_K": float(temperature_K),
        "payloads": _merge_payloads(existing, stored, payloads, key),
    }
    return write_material_bundle(target, metadata, stored)


def drop_state_records(path: str | os.PathLike[str], temperature_keys: Sequence[str], name: str) -> Path:
    """Remove one record, such as ``fl``, from several temperature states."""

    target = Path(path)
    metadata, payloads = read_material_bundle(target)
    for key in temperature_keys:
        if key not in metadata["states"]:
            raise RetentionError(f"material bundle has no state {key}: {target}")
        metadata["states"][key].pop(name, None)
    return write_material_bundle(target, metadata, payloads)


def put_material_record(
    path: str | os.PathLike[str],
    *,
    material: Mapping[str, Any],
    name: str,
    record: Mapping[str, Any],
    payloads: Mapping[str, bytes | np.ndarray] | None = None,
) -> Path:
    """Replace one material-level record and keep the payloads it already lists."""

    target = Path(path)
    if not name or name in {"format", "mpid", "composition", "source_row_index", "states"}:
        raise RetentionError(f"invalid material record name: {name!r}")
    metadata, stored = _open_bundle(target, material)
    names = _merge_payloads(metadata.get(name, {}), stored, payloads, f"material__{name}")
    metadata[name] = {**record, "payloads": names}
    return write_material_bundle(target, metadata, stored)


def payload_bytes(payloads: Mapping[str, np.ndarray], name: str) -> bytes:
    """Return one byte payload of a loaded bundle."""

    if name not in payloads:
        raise RetentionError(f"bundle payload is missing: {name}")
    value = payloads[name]
    if value.dtype != np.uint8 or value.ndim != 1:
        raise RetentionError(f"bundle payload is not a byte vector: {name}")
    return value.tobytes()


__all__ = [
    "BUNDLE_FORMAT",
    "RetentionError",
    "check_material",
    "drop_state_records",
    "material_bucket",
    "material_bundle_path",
    "payload_bytes",
    "put_material_record",
    "put_state",
    "read_material_bundle",
    "read_material_bundle_metadata",
    "temperature_key",
    "write_material_bundle",
]
