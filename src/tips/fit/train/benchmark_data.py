"""Tables of the benchmark from a run's cache and MD states.

Formula keys list the elements alphabetically with reduced counts, e.g. ``BaO3Ti`` for BaTiO3.
"""

from __future__ import annotations

import json
import re
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ase.data import chemical_symbols

from tips.fit import catalog

P_TERM_PATH = catalog.at("tip-0p1/compression-branch-p-term")
STATIC_NODE_FILES = (
    "static_node_ptr",
    "static_node_pressure_GPa",
    "static_node_volume_A3_per_atom",
    "static_node_enthalpy_eV_per_atom",
)

_SYMBOLS = chemical_symbols[:101]  # by atomic number, up to Fm
_NUMBER = {symbol: number for number, symbol in enumerate(_SYMBOLS) if number}
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_key(counts: dict[str, int]) -> str:
    """Reduced formula with alphabetical elements, e.g. ``{"Zr": 2, "O": 4}`` -> ``"O2Zr"``."""

    if not counts or any(int(c) <= 0 for c in counts.values()):
        raise ValueError(f"formula needs positive element counts: {counts}")
    divisor = reduce(gcd, (int(c) for c in counts.values()))
    reduced = {element: int(counts[element]) // divisor for element in sorted(counts)}
    return "".join(element + (str(n) if n > 1 else "") for element, n in reduced.items())


def parse_formula(text: str) -> dict[str, int]:
    """Element counts of a formula without parentheses, such as ``"BaTiO3"``."""

    compact = str(text).replace(" ", "")
    tokens = _TOKEN.findall(compact)
    if not tokens or "".join(e + n for e, n in tokens) != compact:
        raise ValueError(f"cannot parse formula {text!r}")
    counts: dict[str, int] = {}
    for element, number in tokens:
        if element not in _NUMBER:
            raise ValueError(f"unknown element {element!r} in {text!r}")
        counts[element] = counts.get(element, 0) + int(number or 1)
    return counts


def formula_key_from_numbers(numbers: np.ndarray) -> str:
    z, counts = np.unique(np.asarray(numbers, dtype=np.int64), return_counts=True)
    return formula_key({_SYMBOLS[int(a)]: int(c) for a, c in zip(z, counts, strict=True)})


def read_manifest(cache_root: Path) -> dict[str, Any]:
    return json.loads((Path(cache_root) / "manifest.json").read_text())


def split_table(cache_root: Path) -> pd.DataFrame:
    """The split manifest of a cache view.  ``has_qha`` is True where the column is missing."""

    cache_root = Path(cache_root)
    path = cache_root / read_manifest(cache_root)["split_manifest"]
    names = pq.read_schema(path).names
    wanted = ("material_id", "representative_id", "cluster_size", "split", "chunk_path", "chunk_row", "has_qha")
    columns = [c for c in wanted if c in names]
    table = pq.read_table(path, columns=columns).to_pandas()
    if "has_qha" not in table:
        table["has_qha"] = True
    return table


def cache_index(cache_root: Path) -> pd.DataFrame:
    """One row per material of a cache view: formula, cell size, split, QHA flag, static and reference energies, melting
    point, place in the cache and the range of sampled volumes ``vmin``/``vmax`` (NaN without QHA)."""

    cache_root = Path(cache_root)
    manifest = read_manifest(cache_root)
    frames = []
    for chunk in manifest["chunks"]:
        directory = cache_root / chunk["path"]

        def load(name: str, directory: Path = directory) -> np.ndarray:
            return np.load(directory / f"{name}.npy", allow_pickle=False)

        ids = load("material_ids")
        node_ptr = load("node_ptr")
        numbers = load("atomic_numbers")
        cells = load("cells_A")
        volume_ptr = load("qha_volume_ptr")
        volumes = load("qha_volume_A3_per_atom")
        n_atoms = np.diff(node_ptr)
        vmin = np.full(len(ids), np.nan)
        vmax = np.full(len(ids), np.nan)
        for i in range(len(ids)):
            if volume_ptr[i + 1] > volume_ptr[i]:
                grid = volumes[volume_ptr[i] : volume_ptr[i + 1]]
                vmin[i], vmax[i] = float(grid.min()), float(grid.max())
        frames.append(
            pd.DataFrame(
                {
                    "material_id": ids.astype(str),
                    "formula_key": [
                        formula_key_from_numbers(numbers[node_ptr[i] : node_ptr[i + 1]])
                        for i in range(len(ids))
                    ],
                    "n_atoms": n_atoms.astype(np.int64),
                    "cell_volume_A3_per_atom": np.abs(np.linalg.det(cells)) / n_atoms,
                    **{
                        name: load(name).astype(np.float64)
                        for name in (
                            "static_energy_eV_per_atom", "qha_reference_energy_eV_per_atom", "melting_point_K")
                    },
                    "vmin": vmin,
                    "vmax": vmax,
                    "chunk_path": chunk["path"],
                    "chunk_row": np.arange(len(ids), dtype=np.int64),
                }
            )
        )
    index = pd.concat(frames, ignore_index=True)
    splits = split_table(cache_root).drop(columns=["chunk_path", "chunk_row"], errors="ignore")
    index = index.merge(splits, on="material_id", how="left", validate="one_to_one")
    index["split"] = index["split"].fillna("excluded")
    index["has_qha"] = index["has_qha"].fillna(False).astype(bool)
    return index.sort_values("material_id").reset_index(drop=True)


def md_states_path(config: Any) -> Path:
    """The MD state table a run was trained on (provider.md_states_path)."""

    configured = (getattr(config, "provider", None) or {}).get("md_states_path")
    if configured:
        return Path(configured)
    raise FileNotFoundError(f"the config of cache {Path(config.cache_root).name!r} names no MD state table "
                            "(provider.md_states_path)")


def load_p_term(path: Path | None = P_TERM_PATH) -> pd.Series:
    """Compression-branch termination pressure (GPa) of the materials that have one."""

    if path is None or not Path(path).exists():
        return pd.Series(dtype=np.float64, name="p_term_GPa")
    table = pd.read_parquet(path, columns=["material_id", "p_term_GPa"])
    return table.set_index("material_id")["p_term_GPa"].astype(np.float64)


def load_md_states(
    path: Path, index: pd.DataFrame, p_term: pd.Series | None = None
) -> pd.DataFrame:
    """The MD states with ``formula_key``, the cache view's ``split``, ``p_term_GPa`` (inf if none), ``above_p_term``
    and the integer keys ``t_mK`` and ``p_mGPa`` for exact matching.  States above the termination pressure mostly
    sampled a denser structure."""

    states = pd.read_parquet(path)
    keep = [c for c in states.columns if c != "split"]
    states = states[keep].merge(
        index[["material_id", "formula_key", "split", "has_qha"]], on="material_id", how="inner"
    )
    p_term = load_p_term() if p_term is None else p_term
    states["p_term_GPa"] = states.material_id.map(p_term).astype(np.float64).fillna(np.inf)
    states["above_p_term"] = states.pressure_GPa > states.p_term_GPa
    states["t_mK"] = np.rint(states.temperature_K * 1000.0).astype(np.int64)
    states["p_mGPa"] = np.rint(states.pressure_GPa * 1000.0).astype(np.int64)
    return states.reset_index(drop=True)


def static_nodes_root(cache_root: Path, configured: Path | str | None) -> Path | None:
    """``configured`` if it exists and was built for the view's cache configuration, else None."""

    if configured is None or not (Path(configured) / "manifest.json").exists():
        return None
    digest = read_manifest(cache_root).get("configuration_digest")
    manifest = json.loads((Path(configured) / "manifest.json").read_text())
    return Path(configured) if manifest.get("cache_configuration_digest") == digest else None


def load_static_nodes(root: Path, materials: pd.DataFrame) -> pd.DataFrame:
    """One row per relaxed UMA static node of ``materials`` (rows of :func:`cache_index`, whose other columns are kept).
    ``node`` counts up with pressure from the center (0), and ``enthalpy_eV_per_atom`` is E + P V - E_center."""

    root = Path(root)
    extra = [c for c in materials.columns if c not in ("material_id", "chunk_path", "chunk_row")]
    frames = []
    for chunk, group in materials.groupby("chunk_path", sort=True):
        arrays = {
            name: np.load(root / str(chunk) / f"{name}.npy", allow_pickle=False)
            for name in STATIC_NODE_FILES
        }
        rows = group.chunk_row.to_numpy(np.int64)
        start = arrays["static_node_ptr"][rows]
        counts = arrays["static_node_ptr"][rows + 1] - start
        total = int(counts.sum())
        if not total:
            continue
        node = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        take = np.repeat(start, counts) + node
        frame = pd.DataFrame(
            {
                "material_id": np.repeat(group.material_id.to_numpy(), counts),
                "node": node.astype(np.int64),
                **{
                    name: arrays[f"static_node_{name}"][take].astype(np.float64)
                    for name in ("pressure_GPa", "volume_A3_per_atom", "enthalpy_eV_per_atom")
                },
            }
        )
        for column in extra:
            frame[column] = np.repeat(group[column].to_numpy(), counts)
        frames.append(frame)
    columns = ["material_id", "node", "pressure_GPa", "volume_A3_per_atom", "enthalpy_eV_per_atom"]
    if not frames:
        return pd.DataFrame({c: [] for c in columns + extra})
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "P_TERM_PATH",
    "STATIC_NODE_FILES",
    "cache_index",
    "formula_key",
    "formula_key_from_numbers",
    "load_md_states",
    "load_p_term",
    "load_static_nodes",
    "md_states_path",
    "parse_formula",
    "read_manifest",
    "split_table",
    "static_nodes_root",
]
