"""Paths of the datasets that code and configurations name (``"qha-training-cache"``).

:func:`resolve` looks a name up in

1. the catalog, a YAML file of ``name: path`` lines named by ``TIPS_CATALOG``. A path may use ``~`` and
   ``$VARIABLES``, and a relative path starts at the catalog's folder;
2. ``TIPS_DATA_ROOT/<name>``, the layout of the data pack.

A name with slashes that the catalog does not list uses its longest listed prefix with the rest appended.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

CATALOG_VARIABLE = "TIPS_CATALOG"
DATA_ROOT_VARIABLE = "TIPS_DATA_ROOT"

_LOADED: dict[tuple[str, int], dict[str, str]] = {}


class CatalogError(LookupError):
    """A dataset name that does not resolve, or an unreadable catalog."""


def _entries(path: Path) -> dict[str, str]:
    """The entries of a catalog file, read again when the file changes."""

    key = (str(path), path.stat().st_mtime_ns)
    if key not in _LOADED:
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise CatalogError(f"the catalog {path} is not valid YAML: {error}") from error
        content = {} if content is None else content
        if not isinstance(content, dict) or not all(
            isinstance(name, str) and isinstance(value, str) for name, value in content.items()
        ):
            raise CatalogError(f"the catalog {path} must be a flat mapping of dataset names to paths")
        _LOADED[key] = dict(content)
    return _LOADED[key]


def catalog_path() -> Path | None:
    """The catalog file named by TIPS_CATALOG, None when the variable is unset."""

    value = os.environ.get(CATALOG_VARIABLE, "").strip()
    return Path(value).expanduser() if value else None


def entries() -> dict[str, Path]:
    """The path of every dataset in the catalog, empty without a catalog."""

    path = catalog_path()
    if path is None:
        return {}
    return {name: _expand(value, path.parent) for name, value in _entries(path).items()}


def _expand(value: str, base: Path) -> Path:
    expanded = Path(os.path.expandvars(value)).expanduser()
    return expanded if expanded.is_absolute() else base / expanded


def resolve(name: str | os.PathLike[str]) -> Path:
    """The path of the dataset ``name``, which need not exist. Raises :class:`CatalogError` for an unknown name."""

    name = os.fspath(name).strip().strip("/")
    if not name:
        raise CatalogError("empty dataset name")
    path = catalog_path()
    if path is not None:
        if not path.is_file():
            raise CatalogError(f"{CATALOG_VARIABLE}={path} does not name a file")
        listed = _entries(path)
        parts = name.split("/")
        for cut in range(len(parts), 0, -1):  # the longest listed prefix
            prefix = "/".join(parts[:cut])
            if prefix in listed:
                return _expand(listed[prefix], path.parent).joinpath(*parts[cut:])
    root = os.environ.get(DATA_ROOT_VARIABLE, "").strip()
    if root:
        return Path(root).expanduser() / name
    where = f"the catalog {path} does not list it and " if path is not None else f"{CATALOG_VARIABLE} is unset and "
    raise CatalogError(
        f"dataset {name!r}: {where}{DATA_ROOT_VARIABLE} is unset; point {DATA_ROOT_VARIABLE} at the unpacked data "
        f"pack or {CATALOG_VARIABLE} at a YAML file of 'name: path' lines"
    )


__all__ = ["CATALOG_VARIABLE", "DATA_ROOT_VARIABLE", "CatalogError", "catalog_path", "entries", "resolve"]
