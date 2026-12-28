"""Anharmonic targets G_MD - G_cQHA (eV/atom) of an MD state table (TrainingConfig.md_anharmonic_target_weight).

G_cQHA is the classical-harmonic Gibbs energy of the material's QHA archive at the exact MD temperature and pressure,
with the label nodes, fit rules, reference energy and volume window of the training labels. The model's difference
between a classical MD and a classical-harmonic query is trained against the target.

A state has a target if its fit is valid and inside the window, it does not visit several basins, and it lies within
the compression branch, 4000 K and 40 GPa. The output lists every row of the state table in order. The manifest has
the digests of the state table and the cache, and the provider refuses targets of other tables.

    python -m tips.fit.cache.build_md_anharmonic_targets build --config CONFIG --output DIR
        [--shard I --shards N] [--workers W]
    python -m tips.fit.cache.build_md_anharmonic_targets merge --config CONFIG --output DIR [--shards N]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from tips.fit.cache.files import sha256_file
from tips.fit.cache.qha_source import (
    KB_EV_PER_K,
    LABEL_SETTINGS,
    QHAData,
    _node_log_mean_phonon_temperature,
    derive_response_queries,
    label_nodes,
    outside_volume_window,
)

TARGET_FILENAME = "md_anharmonic_targets.parquet"
MANIFEST_FILENAME = "manifest.json"
TARGET_COLUMN = "target_eV_per_atom"
# Change it with the definition of the target.
TARGET_RULE = "md_minus_classical_harmonic_qha_provider_label_nodes_fit_window_exact_temperature_clean_states_v1"
MAX_TEMPERATURE_K = 4000.0
MAX_PRESSURE_GPA = 40.0
SHARD_COLUMNS = (
    "row",
    "has_qha",
    "fit_valid",
    "inside_grid",
    "g_cqha_eV_per_atom",
    "v_cqha_A3_per_atom",
)


def classical_surfaces(
    qha: Any, log_theta: npt.NDArray[np.float64], temperatures_K: npt.ArrayLike
) -> Any:
    """``qha`` with the surfaces of ``QHAData.classical_harmonic`` at other temperatures (sorted, distinct, > 0)."""

    temperatures = np.asarray(temperatures_K, dtype=np.float64)
    log_t = np.log(temperatures)[:, None]
    free = 3.0 * KB_EV_PER_K * temperatures[:, None] * (log_theta[None, :] - log_t)
    entropy = 3.0 * KB_EV_PER_K * (1.0 + log_t - log_theta[None, :])
    return replace(
        qha,
        temperatures_K=temperatures,
        free_energy_eV_per_atom=free,
        entropy_eV_per_atom_K=entropy,
        heat_capacity_cv_eV_per_atom_K=np.zeros_like(free),
    )


def classical_state_labels(
    primitives: Any, temperature_K: npt.ArrayLike, pressure_GPa: npt.ArrayLike
) -> dict[str, npt.NDArray[Any]]:
    """The classical-harmonic Gibbs energies and volumes at the states ``(T, P)``, as the training labels have them.

    ``fit_valid`` states passed the fit rules, and ``inside_grid`` ones also lie on the volume grid. States beyond
    4000 K or 40 GPa have no fit.
    """

    temperature = np.asarray(temperature_K, dtype=np.float64)
    pressure = np.asarray(pressure_GPa, dtype=np.float64)
    count = temperature.size
    out = {
        "g_cqha_eV_per_atom": np.full(count, np.nan),
        "v_cqha_A3_per_atom": np.full(count, np.nan),
        "fit_valid": np.zeros(count, dtype=np.bool_),
        "inside_grid": np.zeros(count, dtype=np.bool_),
    }
    usable = (
        np.isfinite(temperature)
        & np.isfinite(pressure)
        & (temperature > 0.0)
        & (temperature <= MAX_TEMPERATURE_K)
        & (pressure >= 0.0)
        & (pressure <= MAX_PRESSURE_GPA)
    )
    if not usable.any():
        return out
    try:
        qha = label_nodes(QHAData.from_cached_primitives(primitives))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_theta = _node_log_mean_phonon_temperature(qha)
    except (ValueError, FloatingPointError, OverflowError, IndexError):
        return out
    if qha.volume_A3_per_atom.size < 4 or not np.all(np.isfinite(log_theta)):
        return out
    classical = classical_surfaces(qha, log_theta, np.unique(temperature[usable]))
    reference = float(primitives.reference_energy_eV_per_atom)
    # The empty window skips the entropy and the derivatives, which the targets do not need.
    response = derive_response_queries(
        classical,
        temperature[usable],
        pressure[usable],
        reference_energy_eV_per_atom=reference,
        masked_outside=(math.inf, -math.inf),
    )
    valid = np.asarray(response.valid[:, 0], dtype=np.bool_)
    gibbs = np.where(
        valid, np.asarray(response.gibbs_residual_eV_per_atom, dtype=np.float64) + reference, np.nan
    )
    volume = np.where(valid, np.asarray(response.volume_A3_per_atom, dtype=np.float64), np.nan)
    inside = valid & ~outside_volume_window(qha, volume)
    out["g_cqha_eV_per_atom"][usable] = gibbs
    out["v_cqha_A3_per_atom"][usable] = volume
    out["fit_valid"][usable] = valid
    out["inside_grid"][usable] = inside
    return out


def _cache_rows(cache_root: Path) -> pd.DataFrame:
    from tips.fit.train.benchmark_data import split_table

    table = split_table(cache_root)
    return table[["material_id", "chunk_path", "chunk_row", "has_qha"]].drop_duplicates(
        "material_id"
    )


class _ChunkReader:
    """QHA primitives of cache rows. It holds the arrays of one chunk."""

    NAMES = (
        "qha_temperature_ptr",
        "qha_volume_ptr",
        "qha_surface_ptr",
        "qha_temperatures_K",
        "qha_volume_A3_per_atom",
        "qha_energy_eV_per_atom",
        "qha_free_energy_eV_per_atom",
        "qha_entropy_eV_per_atom_K",
        "qha_reference_energy_eV_per_atom",
    )

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = Path(cache_root)
        self.path: str | None = None
        self.arrays: dict[str, np.ndarray] = {}

    def primitives(self, chunk_path: str, chunk_row: int) -> Any:
        from tips.data import CachedQHADataset

        if chunk_path != self.path:
            self.arrays = {
                name: np.load(
                    self.cache_root / chunk_path / f"{name}.npy", mmap_mode="r", allow_pickle=False
                )
                for name in self.NAMES
            }
            self.path = chunk_path
        return CachedQHADataset._primitives(self.arrays, int(chunk_row))


def _material_labels(task: tuple[Any, ...]) -> list[dict[str, npt.NDArray[Any]]]:
    """Labels of the materials ``(rows, chunk path, chunk row, T, P)`` of a task."""

    cache_root, materials = task
    reader = _ChunkReader(cache_root)
    out = []
    for rows, chunk_path, chunk_row, temperature, pressure in materials:
        primitives = reader.primitives(chunk_path, chunk_row)
        if np.asarray(primitives.temperatures_K).size == 0:
            continue
        labels = classical_state_labels(primitives, temperature, pressure)
        out.append({"row": rows, **labels})
    return out


def _md_table(config: Any) -> tuple[Path, pd.DataFrame]:
    path = Path(config.provider["md_states_path"])
    table = pd.read_parquet(path)
    table.insert(0, "row", np.arange(len(table), dtype=np.int64))
    return path, table


def build(arguments: argparse.Namespace) -> None:
    from tips.fit import catalog

    start = time.time()
    config = catalog.experiment_config(arguments.config)
    _, table = _md_table(config)
    cache = _cache_rows(config.cache_root)
    table = table.merge(cache, on="material_id", how="left")
    table["has_qha"] = table.has_qha.fillna(False).astype(bool)
    materials = sorted(table.material_id[table.has_qha].unique())[
        arguments.shard :: arguments.shards
    ]
    selected = table[table.material_id.isin(set(materials))]
    by_chunk: dict[str, list[tuple[Any, ...]]] = {}
    for material, group in selected.groupby("material_id", sort=True):
        first = group.iloc[0]
        by_chunk.setdefault(str(first.chunk_path), []).append(
            (
                group.row.to_numpy(np.int64),
                str(first.chunk_path),
                int(first.chunk_row),
                group.temperature_K.to_numpy(np.float64),
                group.pressure_GPa.to_numpy(np.float64),
            )
        )
    tasks = []
    for chunk_path, items in sorted(by_chunk.items()):
        for begin in range(0, len(items), 64):
            tasks.append((str(config.cache_root), items[begin : begin + 64]))
    results: list[dict[str, npt.NDArray[Any]]] = []
    pool = multiprocessing.get_context("fork").Pool(arguments.workers) if arguments.workers > 1 else None
    parts = map(_material_labels, tasks) if pool is None else pool.imap_unordered(_material_labels, tasks)
    for done, part in enumerate(parts, 1):
        results.extend(part)
        if done % 50 == 0:
            print(
                f"shard {arguments.shard}: {done}/{len(tasks)} tasks, {time.time() - start:.0f} s", flush=True
            )
    if pool is not None:
        pool.close()
        pool.join()
    rows_out = selected[["row"]].copy()
    frame = (
        pd.DataFrame({key: np.concatenate([r[key] for r in results]) for key in results[0]})
        if results
        else pd.DataFrame({"row": np.zeros(0, np.int64)})
    )
    frame = rows_out.merge(frame, on="row", how="left")
    frame["has_qha"] = True
    for name in ("fit_valid", "inside_grid"):
        frame[name] = frame[name].fillna(False).astype(bool)
    output = Path(arguments.output) / "shards"
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"shard-{arguments.shard:03d}-of-{arguments.shards:03d}.parquet"
    frame[list(SHARD_COLUMNS)].to_parquet(target, index=False)
    print(
        f"shard {arguments.shard}/{arguments.shards}: {len(materials)} materials, {len(frame)} states, "
        f"{int(frame.fit_valid.sum())} fits valid, {int(frame.inside_grid.sum())} inside -> {target} "
        f"({time.time() - start:.0f} s)",
        flush=True,
    )


def _git_commit() -> str:
    """Commit of the checkout, or the one at the end of the folder name of a code snapshot (<tag>-<commit>)."""

    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        match = re.search(r"-([0-9a-f]{7,40})$", Path(__file__).resolve().parents[1].name)
        return match.group(1) if match else "unknown"


def merge(arguments: argparse.Namespace) -> None:
    from tips.fit import catalog
    from tips.fit.train.benchmark_data import P_TERM_PATH, load_p_term

    config = catalog.experiment_config(arguments.config)
    md_path, table = _md_table(config)
    cache = _cache_rows(config.cache_root)
    table = table.merge(cache[["material_id", "has_qha"]], on="material_id", how="left")
    table["has_qha"] = table.has_qha.fillna(False).astype(bool)
    shards = sorted(
        (Path(arguments.output) / "shards").glob(f"shard-*-of-{arguments.shards:03d}.parquet")
    )
    if len(shards) != arguments.shards:
        raise SystemExit(f"{len(shards)} of {arguments.shards} shards present")
    labels = pd.concat([pd.read_parquet(path) for path in shards], ignore_index=True)
    if labels.row.duplicated().any():
        raise SystemExit("duplicate rows across shards")
    expected = set(table.row[table.has_qha])
    if set(labels.row) != expected:
        raise SystemExit(f"shards cover {len(labels)} rows, expected {len(expected)} archive rows")
    table = table.merge(labels.drop(columns="has_qha"), on="row", how="left")
    table = table.sort_values("row").reset_index(drop=True)
    for name in ("fit_valid", "inside_grid"):
        table[name] = table[name].fillna(False).astype(bool)
    p_term = load_p_term()
    table["p_term_GPa"] = table.material_id.map(p_term).astype(np.float64).fillna(np.inf)
    table["above_p_term"] = table.pressure_GPa > table.p_term_GPa
    table["t_mK"] = np.rint(table.temperature_K * 1000.0).astype(np.int64)
    table["p_mGPa"] = np.rint(table.pressure_GPa * 1000.0).astype(np.int64)
    table["f_anh_eV_per_atom"] = table.g_eV_per_atom - table.g_cqha_eV_per_atom
    in_range = (table.temperature_K <= MAX_TEMPERATURE_K) & (table.pressure_GPa <= MAX_PRESSURE_GPA)
    table["clean"] = (
        table.has_qha & ~table.multi_state.astype(bool) & ~table.above_p_term & in_range
    )
    keep = table.clean & table.fit_valid & table.inside_grid & np.isfinite(table.f_anh_eV_per_atom)
    table[TARGET_COLUMN] = np.where(keep, table.f_anh_eV_per_atom, np.nan)
    columns = [
        "row",
        "material_id",
        "split",
        "temperature_K",
        "pressure_GPa",
        "t_mK",
        "p_mGPa",
        "g_eV_per_atom",
        "g_se_eV_per_atom",
        "multi_state",
        "distorted",
        "unstable_input",
        "weight",
        "has_qha",
        "p_term_GPa",
        "above_p_term",
        "clean",
        "fit_valid",
        "inside_grid",
        "g_cqha_eV_per_atom",
        "v_cqha_A3_per_atom",
        "f_anh_eV_per_atom",
        TARGET_COLUMN,
    ]
    columns = [name for name in columns if name in table.columns]
    output = Path(arguments.output)
    table[columns].to_parquet(output / TARGET_FILENAME, index=False)
    has_target = np.isfinite(table[TARGET_COLUMN])
    zero = table.pressure_GPa == 0.0

    def counts(mask: pd.Series) -> dict[str, Any]:
        sub = table[mask]
        return {
            "states": int(mask.sum()),
            "materials": int(sub.material_id.nunique()),
            "by_split": {str(k): int(v) for k, v in sub.split.value_counts().items()},
            "materials_by_split": {
                str(k): int(v) for k, v in sub.groupby("split").material_id.nunique().items()
            },
        }

    with (Path(config.cache_root) / "manifest.json").open(encoding="utf-8") as handle:
        cache_digest = json.load(handle).get("configuration_digest")
    quantiles = (
        table.loc[has_target & zero, TARGET_COLUMN].quantile([0.01, 0.1, 0.5, 0.9, 0.99]) * 1e3
    )
    manifest = {
        "target_rule": TARGET_RULE,
        "target_column": TARGET_COLUMN,
        "md_states_path": str(md_path),
        "md_states_sha256": sha256_file(md_path),
        "md_states_rows": len(table),
        "cache_root": str(config.cache_root),
        "cache_configuration_digest": cache_digest,
        "label_settings": LABEL_SETTINGS,
        "p_term_path": str(P_TERM_PATH),
        "p_term_sha256": sha256_file(P_TERM_PATH) if Path(P_TERM_PATH).exists() else None,
        "config": str(Path(arguments.config).resolve()),
        "code_commit": _git_commit(),
        "code_root": str(Path(__file__).resolve().parents[1]),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "counts": {
            "rows": len(table),
            "archive_states": counts(table.has_qha),
            "clean_states": counts(table.clean),
            "fit_valid_clean": counts(table.clean & table.fit_valid),
            "targets": counts(has_target),
            "targets_zero_pressure": counts(has_target & zero),
            "targets_positive_pressure": counts(has_target & ~zero),
            "clean_outside_window": int((table.clean & table.fit_valid & ~table.inside_grid).sum()),
            "clean_fit_invalid": int((table.clean & ~table.fit_valid).sum()),
            "distorted_targets": int((has_target & table.distorted.astype(bool)).sum())
            if "distorted" in table
            else None,
        },
        "zero_pressure_target_quantiles_meV": {f"{q:g}": float(v) for q, v in quantiles.items()},
    }
    (output / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    print("P=0 target quantiles (meV/atom):", manifest["zero_pressure_target_quantiles_meV"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("build", "merge"))
    parser.add_argument("--config", required=True, help="training experiment config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1, help="the same number for build and merge")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    if not 0 <= arguments.shard < arguments.shards:
        raise SystemExit("--shard must lie in [0, --shards)")
    if arguments.action == "build":
        build(arguments)
    else:
        merge(arguments)


if __name__ == "__main__":
    main()
