"""Dataset names in the fits.

Every input of a fit has a name that :mod:`tips.catalog` resolves to a path: a line ``name: path`` of the YAML file
``TIPS_CATALOG``, else ``TIPS_DATA_ROOT/<name>``.  In configs, recipes and the records of a run ``data:NAME`` stands for
that path and ``data:NAME/sub/path`` for a path inside it.  A path may hold placeholders that a fit fills per member
(``{seed}``, ``{trunk}``).

    >>> resolve("tip-0p1/training-cache")                                  # doctest: +SKIP
    >>> resolve_value("data:tip-0p1/md-tables/md_pairs.parquet")           # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tips.catalog import resolve as _resolve

PREFIX = "data:"


def resolve(name: str) -> Path:
    """The path of a dataset name, with or without ``data:``.  Raises ``LookupError`` for an unknown name."""

    return _resolve(name.removeprefix(PREFIX))


def resolve_value(value: Any) -> Any:
    """The path (a string) of a value ``data:NAME[/sub]``.  Any other value is returned unchanged."""

    if not isinstance(value, str) or not value.startswith(PREFIX):
        return value
    return str(resolve(value))


def resolve_tree(value: Any) -> Any:
    """Resolve every ``data:`` string in nested mappings, lists and tuples."""

    if isinstance(value, str):
        return resolve_value(value)
    if isinstance(value, Mapping):
        return {k: resolve_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(resolve_tree(v) for v in value)
    return value


def recorded(path: str | os.PathLike[str]) -> Any:
    """Read a JSON record of a run or build with its ``data:`` values resolved."""

    return resolve_tree(json.loads(Path(path).read_text()))


def experiment_config(source: str | os.PathLike[str] | Mapping[str, Any]):
    """The ExperimentConfig of a config file or of the config recorded in a checkpoint, dataset names resolved."""

    from tips.training import ExperimentConfig, resolve_config

    mapping = source if isinstance(source, Mapping) else resolve_config(source).mapping
    return ExperimentConfig.from_mapping(resolve_tree(mapping))


def fill(text: str, **values: Any) -> str:
    """Fill the placeholders ``{key}`` named by ``values`` and keep any others."""

    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def path(name: str, **values: Any) -> Path:
    """The path of a dataset name with its placeholders filled."""

    return Path(fill(str(resolve(name)), **values))


def text(name: str) -> str:
    """The path of a dataset name as a string, for the caller to fill the placeholders."""

    return str(resolve(name))


def optional(name: str) -> Path | None:
    """The path of a dataset name, or None for an unknown name."""

    try:
        return resolve(name)
    except (LookupError, OSError):
        return None


def at(name: str) -> Path:
    """The path of a dataset name, or ``Path("data:NAME")`` for an unknown name.  Module constants use it so that a
    missing dataset fails when it is opened and not at import."""

    found = optional(name)
    return found if found is not None else Path(PREFIX + name)


def env_or(variable: str, name: str) -> Path:
    """The path in an environment variable, else of the dataset ``name``."""

    value = os.environ.get(variable)
    return Path(value) if value else at(name)
