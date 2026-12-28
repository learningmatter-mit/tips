"""Stage manifests, atomic writes, and artifact digests that make a Frenkel-Ladd run resumable."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .fl_config import _CONFIG_FORMAT, FrenkelLaddError

_STAGE_FORMAT = "microuma-frenkel-ladd-stage-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temporary path that replaces ``path`` when the block succeeds."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    yield temporary
    temporary.replace(path)


def _atomic_text(path: Path, value: str) -> None:
    with _atomic_path(path) as temporary, temporary.open("x", encoding="utf-8") as handle:
        handle.write(value)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_once(path: Path, value: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise FrenkelLaddError(f"refusing to replace incompatible generated file: {path}")
        return
    _atomic_text(path, value)


@functools.lru_cache(maxsize=128)
def _cached_artifact_sha256(path: str, size_bytes: int, mtime_ns: int) -> str:
    """Hash a file once per process. Its size and mtime are part of the cache key."""

    del size_bytes, mtime_ns
    return _sha256(Path(path))


def _artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise FrenkelLaddError(f"runtime input is not a regular file: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": _cached_artifact_sha256(str(resolved), stat.st_size, stat.st_mtime_ns),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _same_artifact(left: Any, right: Any) -> bool:
    """Compare the contents of two artifact records and ignore their paths."""

    if left is None or right is None:
        return left is right
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return left == right
    return all(left.get(key) == right.get(key) for key in ("sha256", "size_bytes"))


def _stage_manifest(stage_directory: Path) -> Path:
    return stage_directory / "stage.json"


def _normalize_config_defaults(value: Mapping[str, Any]) -> dict[str, Any]:
    """Add ``replicas_per_gpu`` to recorded configurations that lack it."""

    normalized = dict(value)
    if normalized.get("format") == _CONFIG_FORMAT:
        normalized.setdefault("replicas_per_gpu", 1)
    return normalized


def _normalize_stage_inputs(value: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(value)
    embedded = normalized.get("config")
    if isinstance(embedded, Mapping):
        normalized["config"] = _normalize_config_defaults(embedded)
    return normalized


def _prepare_stage(stage_directory: Path, name: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Write a stage manifest, or return the existing one after checking that its inputs match."""

    stage_directory.mkdir(parents=True, exist_ok=True)
    path = _stage_manifest(stage_directory)
    normalized_inputs = _normalize_stage_inputs(inputs)
    digest = _json_digest(normalized_inputs)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        recorded_inputs = record.get("inputs")
        normalized_recorded = (
            _normalize_stage_inputs(recorded_inputs) if isinstance(recorded_inputs, Mapping) else recorded_inputs
        )
        if (
            record.get("format") != _STAGE_FORMAT
            or not isinstance(normalized_recorded, Mapping)
            or _json_digest(normalized_recorded) != digest
        ):
            raise FrenkelLaddError(f"stage {name} exists with incompatible inputs: {stage_directory}")
        if record.get("input_digest") != digest or recorded_inputs != normalized_recorded:
            record["input_digest"] = digest
            record["inputs"] = normalized_recorded
            _atomic_json(path, record)
        return record
    record = {
        "format": _STAGE_FORMAT,
        "name": name,
        "input_digest": digest,
        "inputs": normalized_inputs,
        "status": "prepared",
        "updated_unix_s": time.time(),
    }
    _atomic_json(path, record)
    return record


def _update_stage(stage_directory: Path, **updates: Any) -> dict[str, Any]:
    path = _stage_manifest(stage_directory)
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(updates)
    record["updated_unix_s"] = time.time()
    _atomic_json(path, record)
    return record


def _completed_stage_result(stage_directory: Path, stage: Mapping[str, Any]) -> dict[str, Any] | None:
    """Result of a completed stage, checked against its manifest, or None when it must run."""

    if stage.get("status") != "complete":
        return None
    path = stage_directory / "result.json"
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FrenkelLaddError(f"completed stage has no valid result file: {stage_directory}") from error
    if not isinstance(result, dict) or stage.get("result") != result:
        raise FrenkelLaddError(f"completed stage result disagrees with its manifest: {stage_directory}")
    return result


def _run_snapshot_matches(path: Path, snapshot: Mapping[str, Any]) -> None:
    """Record the run configuration, or raise if the directory holds a different one."""

    normalized_snapshot = _normalize_config_defaults(snapshot)
    if not path.exists():
        _atomic_json(path, normalized_snapshot)
        return
    observed = json.loads(path.read_text(encoding="utf-8"))
    normalized_observed = _normalize_config_defaults(observed) if isinstance(observed, Mapping) else observed
    if normalized_observed != normalized_snapshot:
        raise FrenkelLaddError(f"output directory contains a different configuration: {path.parent}")
    if observed != normalized_observed:
        _atomic_json(path, normalized_observed)
