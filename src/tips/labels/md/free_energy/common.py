"""Errors, value checks, file digests, atomic files, stage locks and result records of the free-energy workflow."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "microuma-free-energy-workflow-v1"
SPEC_FORMAT = "microuma-free-energy-spec-v1"
RESULT_FORMAT = "microuma-free-energy-result-v1"

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class CampaignError(RuntimeError):
    """An invalid or incomplete campaign stage."""


class GuardViolation(CampaignError):
    """A volume per atom outside the configured guard."""

    def __init__(self, message: str, *, details: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.details = dict(details)


# ---- value checks ----


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_int(value: Any, name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if isinstance(value, bool) or result <= 0 or result != value:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise CampaignError(
            f"{label} must contain only letters, digits, '.', '_' and '-' and start alphanumeric"
        )
    return value


def _required_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CampaignError(f"{label} must be a JSON object")
    return value


def _reject_unknown_keys(value: Mapping[str, Any], allowed: Iterable[str], label: str) -> None:
    unexpected = set(value) - set(allowed)
    if unexpected:
        names = ", ".join(sorted(str(key) for key in unexpected))
        raise CampaignError(f"{label} contains unsupported fields: {names}")


def _duration_tag(duration_ps: float) -> str:
    """Path component of a switching time that maps back to the same float (``0.5`` -> ``0p5ps``)."""

    text = repr(_positive(duration_ps, "switching_ps")).removesuffix(".0")
    return text.replace(".", "p").replace("e+", "ep").replace("e-", "em") + "ps"


# ---- digests and provenance ----

# Digests by device, inode, size, and modification and change times.
_SHA256_BY_FILE: dict[tuple[int, int, int, int, int], str] = {}


def sha256_file(path: str | os.PathLike[str]) -> str:
    """SHA-256 digest of a file, read once per process while the file is unchanged."""

    with Path(path).open("rb") as handle:
        status = os.fstat(handle.fileno())
        key = (
            status.st_dev,
            status.st_ino,
            status.st_size,
            status.st_mtime_ns,
            status.st_ctime_ns,
        )
        cached = _SHA256_BY_FILE.get(key)
        if cached is None:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
            cached = _SHA256_BY_FILE[key] = digest.hexdigest()
    return cached


def json_fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_record() -> dict[str, Any]:
    """Digest and total size of the source files of this package.

    The stages share code across these files, so every provenance record hashes all of them.
    """

    files = sorted(Path(__file__).resolve(strict=True).parent.glob("*.py"))
    return {
        "sha256": json_fingerprint({path.name: sha256_file(path) for path in files}),
        "size_bytes": sum(path.stat().st_size for path in files),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("ase", "fairchem-core", "numpy", "torch", "tips"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _implementation_identity() -> dict[str, Any]:
    """Source digest and package versions stored in ``config.json``; not compared on resume."""

    identity = {
        "format": "microuma-free-energy-implementation-v1",
        "script_sha256": source_record()["sha256"],
        "python_version": platform.python_version(),
        "packages": _package_versions(),
    }
    return {**identity, "fingerprint": json_fingerprint(identity)}


def _artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _external_artifact(
    value: str | os.PathLike[str] | Mapping[str, Any], *, base: Path, label: str
) -> dict[str, Any]:
    """Record of an input file given as a path or as ``{"path": ..., "expected_sha256": ...}``."""

    expected = None
    if isinstance(value, Mapping):
        _reject_unknown_keys(value, ("path", "expected_sha256"), label)
        expected = value.get("expected_sha256")
        value = value.get("path")
    if not isinstance(value, (str, os.PathLike)):
        raise CampaignError(f"{label} must provide a file path")
    record = _artifact_record(base / Path(value).expanduser())
    if expected is not None:
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise CampaignError(f"{label} expected_sha256 must be a 64-character hex digest")
        expected = expected.lower()
        if record["sha256"] != expected:
            raise CampaignError(
                f"{label} digest mismatch: expected {expected}, got {record['sha256']}"
            )
        record["expected_sha256"] = expected
    return record


def _artifact_path(record: Mapping[str, Any], label: str) -> Path:
    """Path of a recorded input file, whose digest must not have changed since initialization."""

    path = Path(str(record.get("path", ""))).expanduser().resolve(strict=True)
    observed = sha256_file(path)
    if observed != record.get("sha256"):
        raise CampaignError(
            f"{label} changed after campaign initialization: "
            f"expected {record.get('sha256')}, got {observed}"
        )
    if record.get("expected_sha256") not in {None, observed}:
        raise CampaignError(f"{label} does not match expected_sha256")
    return path


# ---- files ----


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _temporary_sibling(path: Path, suffix: str) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.{suffix}")


def _atomic_write(path: str | os.PathLike[str], write: Callable[[Any], None]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(destination, "tmp")
    try:
        with temporary.open("xb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_parent(destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(path, lambda handle: handle.write(text.encode("utf-8")))


def atomic_write_npz(path: str | os.PathLike[str], **arrays: Any) -> None:
    _atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))


def _npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key].copy() for key in payload.files}


def _json_array(value: Any) -> np.ndarray:
    return np.asarray(json.dumps(value, sort_keys=True, separators=(",", ":")))


def validate_external_output_root(path: str | os.PathLike[str]) -> Path:
    """Resolve a campaign output root and reject a filesystem root or a top-level directory."""

    root = Path(path).expanduser().resolve()
    if len(root.parts) < 3:
        raise ValueError(f"output root is too broad: {root}")
    return root


@contextmanager
def stage_claim(directory: Path, *, wait: bool = False):
    """Hold the advisory lock of one stage directory."""

    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".running.lock"
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o640)
    with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            owner = handle.read().strip()
            raise CampaignError(
                f"stage is already claimed: {path}; owner={owner or 'unknown'}"
            ) from error
        record = {
            "token": uuid.uuid4().hex,
            "host": platform.node(),
            "pid": os.getpid(),
            "created_unix_s": time.time(),
        }
        handle.seek(0)
        handle.truncate()
        json.dump(record, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        try:
            yield record
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ---- stage results ----


def _run_stage(
    directory: Path,
    finished: Callable[[], dict[str, Any] | None],
    run: Callable[[], dict[str, Any]],
    *,
    wait: bool = False,
) -> dict[str, Any]:
    """Return the result that *finished* loads, or run the stage while holding its lock."""

    result = finished()
    if result is None:
        with stage_claim(directory, wait=wait):
            # Another process may have finished the stage before this one got the lock.
            result = finished()
            if result is None:
                result = run()
    return result


def _read_result(path: Path) -> dict[str, Any] | None:
    """Content of a ``result.json``, or ``None`` when the stage has not finished."""

    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CampaignError(f"cannot read result {path}: {error}") from error


def _stage_result_if_complete(directory: Path, fingerprint: str) -> dict[str, Any] | None:
    """Result of a finished stage, checked against its inputs and snapshot digests."""

    result_path = directory / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("format") != RESULT_FORMAT:
        raise CampaignError(f"invalid result format: {result_path}")
    if result.get("status") != "complete":
        raise CampaignError(f"invalid completed stage marker: {result_path}")
    if result.get("input_fingerprint") != fingerprint:
        raise CampaignError(f"completed stage inputs changed: {directory}")
    _verify_result_linked_snapshots(result, result_path=result_path)
    return result


def _verify_result_linked_snapshots(result: Mapping[str, Any], *, result_path: Path) -> None:
    for path_key in ("snapshot", "physical_snapshot", "einstein_snapshot"):
        digest_key = f"{path_key}_sha256"
        if (path_key in result) != (digest_key in result):
            raise CampaignError(
                f"result must contain both {path_key} and {digest_key}: {result_path}"
            )
        if path_key not in result:
            continue
        snapshot = Path(str(result[path_key])).expanduser().resolve()
        if not snapshot.is_file():
            raise CampaignError(f"result-linked snapshot is missing: {snapshot}")
        observed, expected = sha256_file(snapshot), str(result[digest_key])
        if observed != expected:
            raise CampaignError(
                f"result-linked snapshot digest mismatch for {snapshot}: "
                f"expected {expected}, got {observed}"
            )


def _validate_result_metadata(
    result: Mapping[str, Any], expected: Mapping[str, Any], result_path: Path
) -> None:
    """Compare the fields of *expected* with a completed result; floats agree within 1e-12."""

    if result.get("format") != RESULT_FORMAT or result.get("status") != "complete":
        raise CampaignError(f"invalid result format/status: {result_path}")
    if not isinstance(result.get("input_fingerprint"), str):
        raise CampaignError(f"result has no input fingerprint: {result_path}")
    for key, expected_value in expected.items():
        if key not in result:
            raise CampaignError(f"result is missing metadata {key!r}: {result_path}")
        observed = result[key]
        if isinstance(expected_value, float):
            matches = isinstance(observed, (int, float)) and math.isclose(
                float(observed), expected_value, rel_tol=0.0, abs_tol=1.0e-12
            )
        else:
            matches = observed == expected_value
        if not matches:
            raise CampaignError(
                f"result metadata mismatch for {key!r} at {result_path}: "
                f"expected {expected_value!r}, got {observed!r}"
            )
