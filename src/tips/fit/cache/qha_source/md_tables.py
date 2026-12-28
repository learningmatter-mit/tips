"""Readers of the MD state, pressure pair, polymorph pair and anharmonic target tables."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from tips.fit.cache.files import sha256_file

MD_PAIR_FIELDS = (
    "temperature_K",
    "pressure_GPa",
    "dg_eV_per_atom",
    "v0_A3_per_atom",
    "v_A3_per_atom",
)
MD_STATE_FIELDS = ("temperature_K", "pressure_GPa", "g_eV_per_atom")
MD_STATE_VOLUME_FIELD = "v_A3_per_atom"
POLYMORPH_PAIR_FIELDS = ("temperature_K", "pressure_GPa", "g_a_eV_per_atom", "g_b_eV_per_atom")
# Key of a polymorph query: draw position of the anchor x stride + slot, shared by both sides of a pair. MD states use
# the slots below QHA_POLYMORPH_SLOT_OFFSET, QHA states the slots from it.
POLYMORPH_KEY_STRIDE = 64
QHA_POLYMORPH_SLOT_OFFSET = 32


def _training_rows(path: str | os.PathLike[str], columns: list[str]) -> pd.DataFrame:
    table = pd.read_parquet(path, columns=["material_id", "split", *columns])
    return table[table.split == "train"]


def _by_material(table: pd.DataFrame, columns: str | list[str]) -> dict[str, npt.NDArray[np.float64]]:
    return {
        str(material): group[columns].to_numpy(dtype=np.float64)
        for material, group in table.groupby("material_id", sort=False)
    }


def _load_md_pairs(path: str | os.PathLike[str]) -> dict[str, npt.NDArray[np.float64]]:
    """Training pressure pairs (``tips.fit.cache.build_md_pairs``) by material."""

    fields = list(MD_PAIR_FIELDS)
    return _by_material(_training_rows(path, fields), fields)


def _load_md_states(path: str | os.PathLike[str]) -> dict[str, npt.NDArray[np.float64]]:
    """Training MD states ``[T, P, g, v]`` (``tips.fit.cache.build_md_pairs --states``) by material.

    ``v`` is the NPT volume, NaN if the table has none.
    """

    fields = [*MD_STATE_FIELDS, MD_STATE_VOLUME_FIELD]
    present = [name for name in fields if name in pq.read_schema(path).names]
    return _by_material(_training_rows(path, present).reindex(columns=["material_id", *fields]), fields)


def _load_md_row_weights(path: str | os.PathLike[str], column: str) -> dict[str, npt.NDArray[np.float64]]:
    """Row weights in [0, 1] from ``column``, aligned with :func:`_load_md_states` or :func:`_load_md_pairs`."""

    table = _training_rows(path, [column])
    weights = table[column].to_numpy(dtype=np.float64)
    if not np.all((weights >= 0.0) & (weights <= 1.0)):
        raise ValueError(f"MD row weights ({column}) must lie in [0, 1].")
    return _by_material(table, column)


def _rows_by_pair(
    path: str | os.PathLike[str], columns: str | list[str]
) -> dict[tuple[str, str], npt.NDArray[np.float64]]:
    """The rows of each pair ``(a, b)`` of a polymorph pair table, in table order."""

    names = [columns] if isinstance(columns, str) else columns
    table = pd.read_parquet(path, columns=["a", "b", *names]).sort_values(["a", "b"], kind="stable")
    a = table.a.to_numpy().astype(str)
    b = table.b.to_numpy().astype(str)
    if np.any(a >= b):
        raise ValueError("Polymorph pairs must list each pair once with a < b.")
    values = table[columns].to_numpy(dtype=np.float64)
    change = np.flatnonzero((a[1:] != a[:-1]) | (b[1:] != b[:-1])) + 1
    starts = np.concatenate(([0], change)).astype(np.int64)
    stops = np.concatenate((change, [len(a)])).astype(np.int64)
    return {
        (a[start], b[start]): values[start:stop]
        for start, stop in zip(starts, stops, strict=True)
        if stop > start
    }


def _load_polymorph_pairs(path: str | os.PathLike[str]) -> dict[tuple[str, str], npt.NDArray[np.float64]]:
    """Shared MD states ``[T, P, g_a, g_b]`` of same-formula training pairs ``(a, b)``, ``a < b``
    (``tips.fit.cache.build_polymorph_pairs``)."""

    return _rows_by_pair(path, list(POLYMORPH_PAIR_FIELDS))


def _load_polymorph_pair_weights(
    path: str | os.PathLike[str], column: str
) -> dict[tuple[str, str], npt.NDArray[np.float64]]:
    """State weights in [0, 1] aligned with :func:`_load_polymorph_pairs`."""

    weights = _rows_by_pair(path, column)
    if not all(np.all((values >= 0.0) & (values <= 1.0)) for values in weights.values()):
        raise ValueError(f"Polymorph state weights ({column}) must lie in [0, 1].")
    return weights


# Near-degeneracy of a pair in meV/atom: the smallest |G_b - G_a| of the quantum QHA labels at P = 0 over the shared
# temperatures, 0 if the difference changes sign there, inf without labels.
QHA_PAIR_DEGENERACY_COLUMN = "near_degeneracy_meV"


def _load_qha_pair_table(path: str | os.PathLike[str]) -> dict[tuple[str, str], float]:
    """Near-degeneracy in meV/atom of the same-formula training pairs ``(a, b)``, ``a < b``, with QHA results
    (``tips.fit.cache.build_polymorph_pairs --qha``). It is infinite without a QHA_PAIR_DEGENERACY_COLUMN."""

    has_degeneracy = QHA_PAIR_DEGENERACY_COLUMN in pq.read_schema(path).names
    columns = ["a", "b", *([QHA_PAIR_DEGENERACY_COLUMN] if has_degeneracy else [])]
    table = pd.read_parquet(path, columns=columns)
    a = table.a.astype(str).to_numpy()
    b = table.b.astype(str).to_numpy()
    if np.any(a >= b):
        raise ValueError("QHA pairs must list each pair once with a < b.")
    degeneracy = (
        table[QHA_PAIR_DEGENERACY_COLUMN].to_numpy(dtype=np.float64)
        if has_degeneracy
        else np.full(len(table), np.inf)
    )
    degeneracy = np.where(np.isnan(degeneracy), np.inf, degeneracy)
    if np.any(degeneracy < 0.0):
        raise ValueError("QHA pair near-degeneracies cannot be negative.")
    pairs = dict(zip(zip(a, b, strict=True), degeneracy.tolist(), strict=True))
    if len(pairs) != len(table):
        raise ValueError("QHA pairs must be unique.")
    return pairs


MD_ANHARMONIC_TARGET_FILENAME = "md_anharmonic_targets.parquet"
MD_ANHARMONIC_TARGET_COLUMN = "target_eV_per_atom"


def _load_md_anharmonic_targets(
    root: str | os.PathLike[str], md_states_path: str | os.PathLike[str]
) -> dict[str, npt.NDArray[np.float64]]:
    """Anharmonic targets (eV/atom, NaN where there is none) aligned with :func:`_load_md_states`.

    The dataset ``root`` (``tips.fit.cache.build_md_anharmonic_targets``) must have been built from this MD state
    table: the table digest and row count of its manifest and the material and state of every row are checked.
    """

    with (Path(root) / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("md_states_sha256") != sha256_file(md_states_path):
        raise ValueError(
            f"Anharmonic targets {root} were built for another MD state table than {md_states_path}."
        )
    keys = ["material_id", "temperature_K", "pressure_GPa"]
    targets = pd.read_parquet(
        Path(root) / MD_ANHARMONIC_TARGET_FILENAME, columns=["row", *keys, MD_ANHARMONIC_TARGET_COLUMN]
    )
    states = pd.read_parquet(md_states_path, columns=["split", *keys])
    if (
        len(targets) != len(states)
        or int(manifest.get("md_states_rows", -1)) != len(states)
        or not np.array_equal(targets.row.to_numpy(), np.arange(len(states)))
        or not np.array_equal(targets.material_id.to_numpy().astype(str), states.material_id.to_numpy().astype(str))
        or not np.array_equal(targets.temperature_K.to_numpy(), states.temperature_K.to_numpy())
        or not np.array_equal(targets.pressure_GPa.to_numpy(), states.pressure_GPa.to_numpy())
    ):
        raise ValueError(f"Anharmonic targets {root} do not list the rows of {md_states_path} in order.")
    states = states.assign(target=targets[MD_ANHARMONIC_TARGET_COLUMN].to_numpy(dtype=np.float64))
    return _by_material(states[states.split == "train"], "target")
