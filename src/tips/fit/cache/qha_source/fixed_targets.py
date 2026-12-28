"""Cache of the validation and test labels, one file per material and query grid, addressed by content digests."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import CACHE_FORMAT_VERSION, CACHE_LABEL_FIELDS, CachedQHAPrimitives

from .response import ResponseQueries
from .settings import (
    EOS_MAX_REFERENCE_VOLUME_RATIO,
    EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
    EOS_MIN_BULK_MODULUS_GPA,
    EV_A3_PER_GPA,
    central_fit_specification,
    label_qc_specification,
)

FIXED_TARGET_CACHE_VERSION = 1
FIXED_TARGET_ALGORITHM_VERSION = "direct-vinet-native-response-v1"
_FIXED_TARGET_MEMBERS = frozenset(
    {
        "format_version",
        "algorithm_digest",
        "query_digest",
        "primitive_digest",
        "material_id",
        "query_kind",
        "label_fields",
        "query_temperature_K",
        "query_pressure_GPa",
        "targets",
        "target_valid",
    }
)


def _canonical_query_spec(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical_query_spec(item) for key, item in sorted(value.items())}
    if isinstance(value, np.ndarray):
        return _canonical_query_spec(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_canonical_query_spec(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Unsupported query-spec value: {type(value).__name__}.")


def fixed_target_algorithm_digest() -> str:
    """Digest of the label rules."""

    specification = {
        "algorithm_version": FIXED_TARGET_ALGORITHM_VERSION,
        "cache_format_version": CACHE_FORMAT_VERSION,
        "fixed_target_cache_version": FIXED_TARGET_CACHE_VERSION,
        "label_fields": list(CACHE_LABEL_FIELDS),
        "pressure_fit": "direct_vinet_of_electronic_plus_thermal_plus_pv",
        "fit_solver": "scipy_optimize_leastsq",
        "zero_point_energy": "included",
        "gibbs_residual_reference": "archive_center_static_energy",
        "reference_volume": "electronic_zero_pressure_vinet_minimum",
        "entropy": "archive_surface_linear_volume_interpolation_or_extrapolation",
        "derivatives": "adjacent_native_temperature_stencil",
        "derivative_endpoints": "masked",
        "maximum_eos_residual_norm_eV_per_atom": EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
        "minimum_bulk_modulus_GPa": EOS_MIN_BULK_MODULUS_GPA,
        "maximum_reference_volume_ratio": EOS_MAX_REFERENCE_VOLUME_RATIO,
        "eV_A3_per_GPa": EV_A3_PER_GPA,
        "reference_fit": "central",
        "central_fit": central_fit_specification(),
        "label_qc": label_qc_specification(),
    }
    encoded = json.dumps(specification, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fixed_target_digest(query_kind: str, query_spec: Mapping[str, Any]) -> str:
    """Digest of one fixed query grid and the label rules, the namespace of its cache."""

    if query_kind not in {"validation", "test"}:
        raise ValueError("Fixed targets are only defined for validation and test queries.")
    specification = {
        "algorithm_digest": fixed_target_algorithm_digest(),
        "query_kind": query_kind,
        "query_spec": _canonical_query_spec(query_spec),
    }
    encoded = json.dumps(
        specification,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def fixed_target_cache_path(
    fixed_cache_root: str | os.PathLike[str],
    *,
    material_id: str,
    query_kind: str,
    query_spec: Mapping[str, Any],
) -> Path:
    """Cache path of one material on one fixed grid."""

    query_digest = fixed_target_digest(query_kind, query_spec)
    material_digest = hashlib.sha256(material_id.encode()).hexdigest()
    return (
        Path(fixed_cache_root)
        / query_kind
        / query_digest
        / material_digest[:2]
        / f"{material_digest}.npz"
    )


def _primitive_digest(primitives: CachedQHAPrimitives) -> str:
    digest = hashlib.sha256()
    fields = (
        "temperatures_K",
        "volume_A3_per_atom",
        "energy_eV_per_atom",
        "free_energy_eV_per_atom",
        "entropy_eV_per_atom_K",
    )
    for name in fields:
        array = np.ascontiguousarray(getattr(primitives, name), dtype="<f8")
        digest.update(name.encode())
        digest.update(np.asarray(array.ndim, dtype="<i8").tobytes())
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    reference = np.asarray(primitives.reference_energy_eV_per_atom, dtype="<f8")
    digest.update(b"reference_energy_eV_per_atom")
    digest.update(reference.tobytes())
    return digest.hexdigest()


def _fixed_query_coordinates(
    query_spec: Mapping[str, Any],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if query_spec.get("layout") != "fixed_cartesian":
        raise ValueError("Fixed target query spec must use layout='fixed_cartesian'.")
    temperatures = np.asarray(query_spec["temperature_K"], dtype=np.float64)
    pressures = np.asarray(query_spec["pressure_GPa"], dtype=np.float64)
    if temperatures.ndim != 1 or temperatures.size == 0:
        raise ValueError("Fixed target temperatures must be a nonempty one-dimensional grid.")
    if pressures.ndim != 1 or pressures.size == 0:
        raise ValueError("Fixed target pressures must be a nonempty one-dimensional grid.")
    if not np.all(np.isfinite(temperatures)) or not np.all(np.diff(temperatures) > 0.0):
        raise ValueError("Fixed target temperatures must be finite and strictly increasing.")
    if not np.all(np.isfinite(pressures)) or not np.all(np.diff(pressures) > 0.0):
        raise ValueError("Fixed target pressures must be finite and strictly increasing.")
    mesh_temperature, mesh_pressure = np.meshgrid(temperatures, pressures, indexing="ij")
    return mesh_temperature.reshape(-1), mesh_pressure.reshape(-1)


def _fixed_cache_arrays(
    response: ResponseQueries,
    *,
    material_id: str,
    query_kind: str,
    query_digest: str,
    primitive_digest: str,
) -> dict[str, npt.NDArray[Any]]:
    return {
        "format_version": np.asarray(FIXED_TARGET_CACHE_VERSION, dtype=np.int64),
        "algorithm_digest": np.asarray(fixed_target_algorithm_digest()),
        "query_digest": np.asarray(query_digest),
        "primitive_digest": np.asarray(primitive_digest),
        "material_id": np.asarray(material_id),
        "query_kind": np.asarray(query_kind),
        "label_fields": np.asarray(CACHE_LABEL_FIELDS),
        "query_temperature_K": response.temperature_K.astype(np.float32, copy=False),
        "query_pressure_GPa": response.pressure_GPa.astype(np.float32, copy=False),
        "targets": response.stacked(),
        "target_valid": response.valid.astype(np.bool_, copy=False),
    }


def _validate_fixed_cache_arrays(
    arrays: Mapping[str, npt.NDArray[Any]],
    *,
    material_id: str,
    query_kind: str,
    query_spec: Mapping[str, Any],
    primitive_digest: str,
) -> dict[str, npt.NDArray[Any]]:
    members = set(arrays)
    if members != _FIXED_TARGET_MEMBERS:
        raise ValueError(
            "Fixed-target cache members differ from the required schema: "
            f"missing={sorted(_FIXED_TARGET_MEMBERS - members)}, "
            f"extra={sorted(members - _FIXED_TARGET_MEMBERS)}."
        )
    query_digest = fixed_target_digest(query_kind, query_spec)
    expected_scalars = {
        "format_version": np.asarray(FIXED_TARGET_CACHE_VERSION, dtype=np.int64),
        "algorithm_digest": np.asarray(fixed_target_algorithm_digest()),
        "query_digest": np.asarray(query_digest),
        "primitive_digest": np.asarray(primitive_digest),
        "material_id": np.asarray(material_id),
        "query_kind": np.asarray(query_kind),
    }
    for name, expected in expected_scalars.items():
        actual = np.asarray(arrays[name])
        if actual.dtype != expected.dtype or actual.shape != () or not np.array_equal(
            actual, expected
        ):
            raise ValueError(f"Fixed-target cache metadata mismatch for {name}.")
    expected_fields = np.asarray(CACHE_LABEL_FIELDS)
    actual_fields = np.asarray(arrays["label_fields"])
    if actual_fields.dtype != expected_fields.dtype or not np.array_equal(
        actual_fields, expected_fields
    ):
        raise ValueError("Fixed-target cache label fields do not match the package schema.")

    temperatures, pressures = _fixed_query_coordinates(query_spec)
    expected_temperatures = temperatures.astype(np.float32)
    expected_pressures = pressures.astype(np.float32)
    actual_temperatures = np.asarray(arrays["query_temperature_K"])
    actual_pressures = np.asarray(arrays["query_pressure_GPa"])
    if actual_temperatures.dtype != np.dtype(np.float32) or not np.array_equal(
        actual_temperatures, expected_temperatures
    ):
        raise ValueError("Fixed-target cache temperature coordinates do not match the query spec.")
    if actual_pressures.dtype != np.dtype(np.float32) or not np.array_equal(
        actual_pressures, expected_pressures
    ):
        raise ValueError("Fixed-target cache pressure coordinates do not match the query spec.")
    query_count = expected_temperatures.size
    targets = np.asarray(arrays["targets"])
    valid = np.asarray(arrays["target_valid"])
    expected_shape = (query_count, len(CACHE_LABEL_FIELDS))
    if targets.dtype != np.dtype(np.float32) or targets.shape != expected_shape:
        raise ValueError("Fixed-target cache target shape or dtype is invalid.")
    if valid.dtype != np.dtype(np.bool_) or valid.shape != expected_shape:
        raise ValueError("Fixed-target cache validity shape or dtype is invalid.")
    if not np.all(np.isfinite(targets[valid])):
        raise ValueError("Fixed-target cache contains non-finite valid labels.")
    if not np.all(np.isnan(targets[~valid])):
        raise ValueError("Fixed-target cache contains populated labels marked invalid.")
    return {
        "query_temperature_K": np.array(actual_temperatures, copy=True),
        "query_pressure_GPa": np.array(actual_pressures, copy=True),
        "targets": np.array(targets, copy=True),
        "target_valid": np.array(valid, copy=True),
    }


def _read_fixed_target_cache(
    path: Path,
    *,
    material_id: str,
    query_kind: str,
    query_spec: Mapping[str, Any],
    primitive_digest: str,
) -> dict[str, npt.NDArray[Any]]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
    except (OSError, ValueError, EOFError) as error:
        raise ValueError(f"Cannot read fixed-target cache file {path}.") from error
    return _validate_fixed_cache_arrays(
        arrays,
        material_id=material_id,
        query_kind=query_kind,
        query_spec=query_spec,
        primitive_digest=primitive_digest,
    )


def _write_fixed_target_cache(
    path: Path,
    arrays: Mapping[str, npt.NDArray[Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
