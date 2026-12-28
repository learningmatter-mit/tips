"""The model package directory and its manifest.

The package is one directory (``tip-0p1`` for TIP 0.1) with the files of both models, listed with sha256 and size in
its ``manifest.json`` (docs/model_card.md). ``TIPS_MODEL_DIR`` names the directory. The default is
``~/.cache/tips/models/tip-0p1``, or below ``$XDG_CACHE_HOME`` when that is set. The variable is read when :mod:`tips`
is imported, so set it before the import. Without the variable, :func:`install` downloads a missing package.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

MODEL_NAME = "tip-0p1"
MODEL_DIR_VARIABLE = "TIPS_MODEL_DIR"
MANIFEST_FILENAME = "manifest.json"
HUB_REPOSITORY = "recisic/tips"
HUB_REVISION = "v0.1"


def default_model_dir() -> Path:
    """``tips/models/tip-0p1`` in ``$XDG_CACHE_HOME`` (default ``~/.cache``)."""

    cache = os.environ.get("XDG_CACHE_HOME", "").strip() or "~/.cache"
    return Path(cache).expanduser() / "tips" / "models" / MODEL_NAME


def model_dir() -> Path:
    """``TIPS_MODEL_DIR`` when set, else :func:`default_model_dir`."""

    value = os.environ.get(MODEL_DIR_VARIABLE, "").strip()
    return Path(value).expanduser() if value else default_model_dir()


# The package directory at import time.
MODEL_DIR = model_dir()


def missing_package_message(directory: str | os.PathLike[str]) -> str:
    """The error message for a missing package."""

    return (
        f"the TIP model package was not found at {directory}. Download the folder {MODEL_NAME} (about 1 GB) from "
        f"https://huggingface.co/{HUB_REPOSITORY} to {default_model_dir()}, or set {MODEL_DIR_VARIABLE} to its path "
        f"before importing tips."
    )


def read_manifest(directory: str | os.PathLike[str]) -> dict[str, Any]:
    """The contents of the package's manifest.json, empty without one."""

    path = Path(directory) / MANIFEST_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def manifest_files(manifest: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """``(relative path, record)`` of every file in the manifest.

    ``manifest["files"]`` maps paths to records or lists records with a ``file`` (or ``path``) entry. A record has
    ``sha256`` and optionally ``size`` in bytes."""

    files = manifest.get("files") or {}
    if isinstance(files, Mapping):
        for name, record in files.items():
            yield str(name), record if isinstance(record, Mapping) else {}
    else:
        for record in files:
            name = record.get("file", record.get("path"))
            if name is None:
                raise ValueError(f"manifest record without a file name: {record}")
            yield str(name), record


def verify(directory: str | os.PathLike[str] | None = None, *, checksums: bool = True) -> list[str]:
    """Check the files of a package against its manifest and return the problems, an empty list when it is intact.

    ``directory`` defaults to :data:`MODEL_DIR`. ``checksums=False`` compares presence and size only."""

    root = Path(MODEL_DIR if directory is None else directory)
    manifest = read_manifest(root)
    if not manifest:
        return [f"{root}: no {MANIFEST_FILENAME}"]
    problems = []
    for name, record in manifest_files(manifest):
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        size = record.get("size")
        if size is not None and path.stat().st_size != int(size):
            problems.append(f"{name}: {path.stat().st_size} bytes, the manifest lists {size}")
            continue
        expected = record.get("sha256")
        if checksums and expected:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                problems.append(f"{name}: sha256 differs from the manifest")
    return problems


def install() -> bool:
    """Download the package to :data:`MODEL_DIR` if files are missing. Returns whether it was downloaded.

    A package named by ``TIPS_MODEL_DIR`` is left as it is."""

    if os.environ.get(MODEL_DIR_VARIABLE, "").strip() or not verify(MODEL_DIR, checksums=False):
        return False
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(
            HUB_REPOSITORY, revision=HUB_REVISION, allow_patterns=f"{MODEL_NAME}/*", local_dir=MODEL_DIR.parent
        )
    except OSError as error:
        raise FileNotFoundError(missing_package_message(MODEL_DIR)) from error
    return True


__all__ = [
    "MANIFEST_FILENAME",
    "MODEL_DIR",
    "MODEL_DIR_VARIABLE",
    "MODEL_NAME",
    "default_model_dir",
    "install",
    "manifest_files",
    "missing_package_message",
    "model_dir",
    "read_manifest",
    "verify",
]
