"""Experiment YAML files with includes, and atomic file writes."""

from __future__ import annotations

import contextlib
import copy
import os
import tempfile
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Top-level key of an experiment YAML that names the files it is merged over (docs/training.md).
CONFIG_INCLUDE_KEY = "include"
# The resolved config that a training run records in its run directory.
RESOLVED_CONFIG_FILENAME = "experiment.yaml"


@dataclass(frozen=True, slots=True)
class ResolvedConfig:
    """An experiment YAML merged with its include fragments."""

    # For ExperimentConfig.from_mapping, without the include key.
    mapping: dict[str, Any]
    # Every file read, in merge order: a file follows those it includes, and the top-level file is last.
    sources: tuple[Path, ...]


def merge_config_mappings(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge nested mappings key by key. Any other value of ``override`` replaces that of ``base``."""

    merged = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        if isinstance(merged.get(key), Mapping) and isinstance(value, Mapping):
            merged[key] = merge_config_mappings(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_config_file(path: Path, chain: tuple[Path, ...]) -> tuple[dict[str, Any], list[Path]]:
    """Merged mapping and sources of ``path``, the last file of the include ``chain``."""

    with path.open(encoding="utf-8") as handle:
        own = yaml.safe_load(handle)
    if not isinstance(own, Mapping):
        raise TypeError(f"Experiment YAML must contain a mapping at its root: {path}")
    own = dict(own)
    entries = own.pop(CONFIG_INCLUDE_KEY, None)
    if entries is None:
        entries = []
    elif isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        raise TypeError(f"{path}: {CONFIG_INCLUDE_KEY} must be a path or a list of paths.")
    merged: dict[str, Any] = {}
    sources: list[Path] = []
    for entry in entries:
        included = (path.parent / entry).resolve()
        if included in chain:
            cycle = " -> ".join(str(item) for item in (*chain, included))
            raise ValueError(f"Experiment YAML include cycle: {cycle}")
        if not included.is_file():
            raise FileNotFoundError(f"{path}: included config {entry!r} is not a file: {included}")
        fragment, fragment_sources = _resolve_config_file(included, (*chain, included))
        merged = merge_config_mappings(merged, fragment)
        sources.extend(fragment_sources)
    sources.append(path)
    return merge_config_mappings(merged, own), sources


def resolve_config(path: str | os.PathLike[str]) -> ResolvedConfig:
    """Load an experiment YAML and merge the files it includes.

    ``include:`` takes one path or a list, relative to the resolved directory of the including file. The files are
    merged in order, later ones over earlier ones, and the including file over all of them. Includes may nest.
    """

    source = Path(path).resolve()
    mapping, sources = _resolve_config_file(source, (source,))
    return ResolvedConfig(mapping, tuple(sources))


def resolved_config_yaml(resolved: ResolvedConfig) -> str:
    """The merged config as YAML, headed by its sources."""

    header = ["# Resolved experiment config (includes merged) from, in merge order:"]
    header.extend(f"#   {source}" for source in resolved.sources)
    body = yaml.safe_dump(resolved.mapping, sort_keys=False, default_flow_style=False, width=1_000_000)
    return "\n".join(header) + "\n" + body


def save_resolved_config(resolved: ResolvedConfig, run_dir: str | os.PathLike[str]) -> Path:
    """Record the merged config in ``run_dir`` and warn if it differs from the record of an earlier start."""

    destination = Path(run_dir) / RESOLVED_CONFIG_FILENAME
    if destination.is_file():
        with destination.open(encoding="utf-8") as handle:
            previous = yaml.safe_load(handle)
        if previous != resolved.mapping:
            warnings.warn(
                "The resolved experiment config differs from the one recorded at the previous "
                f"start in {destination}; recording the new one.",
                stacklevel=2,
            )
    atomic_text(destination, resolved_config_yaml(resolved))
    return destination


@contextlib.contextmanager
def atomic_path(path: Path) -> Iterator[str]:
    """A temporary file beside ``path`` that replaces it if the block succeeds."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    try:
        yield temporary_name
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def atomic_text(path: Path, text: str) -> None:
    with atomic_path(path) as temporary_name, open(temporary_name, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
