"""Locate and verify the microUMA model files and the optional native core.

The model files are in the ``directory`` argument or in ``TIPS_MICROUMA_DIR``. A model has ``<name>.weights-v2.bin``
for the native core and the LAMMPS plugin, and ``<name>.safetensors`` with ``<name>.json`` for PyTorch. Every lookup
checks the size and the sha256 listed in ``models.json``. ``MICROUMA_CORE_LIBRARY`` names the native core
``libmicrouma_md_native.so`` (docs/native_build.md).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any

DIRECTORY_VARIABLE = "TIPS_MICROUMA_DIR"
LIBRARY_VARIABLE = "MICROUMA_CORE_LIBRARY"
ARTIFACTS = ("weights", "torch_state", "torch_config")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@functools.lru_cache(maxsize=32)
def _cached_sha256(path: str, size_bytes: int, mtime_ns: int) -> str:
    """Hash an unchanged model file once per process."""

    del size_bytes, mtime_ns
    return _sha256(Path(path))


def model_manifest() -> dict[str, Any]:
    """The registry of microUMA models (``models.json``)."""

    resource = files("tips.microuma").joinpath("models.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def model_directory(directory: str | os.PathLike[str] | None = None) -> Path:
    """The directory that holds the model files."""

    value = directory if directory is not None else os.environ.get(DIRECTORY_VARIABLE)
    if not value:
        raise FileNotFoundError(
            f"set {DIRECTORY_VARIABLE} to the directory with the microUMA model files "
            "(<name>.weights-v2.bin, <name>.safetensors, <name>.json)"
        )
    return Path(value).expanduser().resolve()


def pretrained_model_path(
    name: str = "omat-uma50",
    *,
    artifact: str = "weights",
    directory: str | os.PathLike[str] | None = None,
) -> Path:
    """The path of one model file, after its sha256 matches ``models.json``.

    ``artifact`` is ``"weights"`` (native weights), ``"torch_state"`` (PyTorch tensors) or ``"torch_config"``
    (PyTorch architecture).
    """

    manifest = model_manifest()
    try:
        record = manifest["models"][name]
    except KeyError as error:
        available = ", ".join(sorted(manifest["models"]))
        raise KeyError(f"unknown microUMA model {name!r}; choose one of: {available}") from error
    if artifact not in ARTIFACTS:
        raise ValueError(f"artifact must be one of {ARTIFACTS}")
    entry = record["files"][artifact]
    path = model_directory(directory) / entry["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"microUMA model file {path} does not exist")
    stat = path.stat()
    if stat.st_size != int(entry["size_bytes"]):
        raise RuntimeError(f"{path} has {stat.st_size} bytes; expected {entry['size_bytes']}")
    observed = _cached_sha256(str(path), stat.st_size, stat.st_mtime_ns)
    if observed != entry["sha256"]:
        raise RuntimeError(f"{name} {artifact} checksum mismatch: expected {entry['sha256']}, got {observed}")
    return path


def native_library_path() -> Path:
    """The native core named by ``MICROUMA_CORE_LIBRARY``."""

    value = os.environ.get(LIBRARY_VARIABLE)
    if not value:
        raise FileNotFoundError(
            "the native microUMA core is not configured; build csrc/ (docs/native_build.md) and set "
            f"{LIBRARY_VARIABLE} to libmicrouma_md_native.so"
        )
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{LIBRARY_VARIABLE}={path} does not name a file")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="model name (default: the registry's default)")
    parser.add_argument("--artifact", choices=ARTIFACTS, default="weights")
    parser.add_argument("--library", action="store_true", help="print the native core's path")
    args = parser.parse_args()
    if args.library:
        path = native_library_path()
    else:
        path = pretrained_model_path(args.model or model_manifest()["default"], artifact=args.artifact)
    print(json.dumps({"path": str(path), "sha256": _sha256(path)}, sort_keys=True))


__all__ = [
    "DIRECTORY_VARIABLE",
    "model_directory",
    "model_manifest",
    "native_library_path",
    "pretrained_model_path",
]


if __name__ == "__main__":
    main()
