"""Benchmark sections of the held-out labels: QHA test states, MD test states and the static isotherm."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tips.fit.train.benchmark_data import load_static_nodes, static_nodes_root
from tips.fit.train.benchmark_metrics import (
    md_scorecard,
    qha_polymorph_metrics,
    qha_polymorph_pairs,
    qha_scorecard,
    static_node_metrics,
)
from tips.fit.train.benchmark_queries import Predictions, log, predict_static_cached, state_queries

QHA_COLUMNS = [
    "material_id",
    "temperature_K",
    "pressure_GPa",
    "melting_point_K",
    "qha_reference_energy_eV_per_atom",
]
QHA_SECTION_FIELDS = (
    "gibbs_residual_eV_per_atom",
    "volume_A3_per_atom",
    "entropy_eV_per_atom_K",
    "heat_capacity_cp_eV_per_atom_K",
    "bulk_modulus_GPa",
    "thermal_expansion_1_per_K",
)


# QHA test states -----------------------------------------------------------------------------------------------------


def qha_predictions(run_dir: Path, output: Path) -> Path | None:
    """RUN/evaluation/test/predictions.parquet, else that of the benchmark's own evaluation, or None."""

    for directory in (run_dir / "evaluation" / "test", output / "qha-test"):
        if (directory / "predictions.parquet").exists():
            return directory / "predictions.parquet"
    return None


def run_qha_evaluation(config_path: Path, checkpoint: Path, output: Path) -> bool:
    """The standard test evaluation (tips.fit.train.evaluate_pretrained) into OUTPUT/qha-test."""

    command = [sys.executable, "-m", "tips.fit.train.evaluate_pretrained", "--config", str(config_path)]
    command += ["--checkpoint", str(checkpoint), "--output-dir", str(output / "qha-test")]
    command += ["--split", "test"]
    log("RUN/evaluation/test is missing; running the test evaluation (one process)")
    return subprocess.run(command, check=False).returncode == 0


def qha_section_columns() -> list[str]:
    """The columns of RUN/evaluation/test/predictions.parquet that the QHA section reads."""

    columns = list(QHA_COLUMNS)
    for field in QHA_SECTION_FIELDS:
        columns += [f"target_valid_{field}", f"target_{field}", f"prediction_{field}"]
    return columns


def qha_section(run_dir: Path, index: pd.DataFrame, output: Path) -> dict[str, Any]:
    path = qha_predictions(run_dir, output)
    if path is None:
        return {"status": f"missing {run_dir / 'evaluation' / 'test' / 'predictions.parquet'}"}
    df = pq.read_table(path, columns=qha_section_columns()).to_pandas()
    return {"status": "ok", "predictions": str(path), **qha_frame_section(df, index)}


def qha_frame_section(df: pd.DataFrame, index: pd.DataFrame) -> dict[str, Any]:
    """Scorecard and same-formula pairs of QHA test predictions ``df`` (qha_section_columns), with
    the volume window of the cache view ``index``."""

    df = df.merge(index[["material_id", "vmin", "vmax"]], on="material_id", how="left")
    out: dict[str, Any] = {"scorecard": qha_scorecard(df)}
    # same-formula pairs at P = 0: absolute G = residual + reference energy of the material
    g, reference = "gibbs_residual_eV_per_atom", "qha_reference_energy_eV_per_atom"
    sel = (
        (df.pressure_GPa == 0.0)
        & df.temperature_K.isin([300.0, 1000.0])
        & df[f"target_valid_{g}"]
        & (df.target_volume_A3_per_atom >= df.vmin)
        & (df.target_volume_A3_per_atom <= df.vmax)
        & (df.temperature_K < df.melting_point_K)
    )
    block = df.loc[sel, ["material_id", "temperature_K", reference, f"target_{g}", f"prediction_{g}"]].copy()
    block["g_t"] = 1e3 * (block[f"target_{g}"] + block[reference])
    block["g_p"] = 1e3 * (block[f"prediction_{g}"] + block[reference])
    block["formula_key"] = block.material_id.map(index.set_index("material_id").formula_key)
    out["polymorphs"] = qha_polymorph_metrics(qha_polymorph_pairs(block))
    return out


# MD test states ------------------------------------------------------------------------------------------------------


def md_test_files(run_dir: Path) -> tuple[Path, Path]:
    """The pair and state tables of tips.fit.train.evaluate_md in a run directory."""

    return run_dir / "evaluation" / "md_test.parquet", run_dir / "evaluation" / "md_test_states.parquet"


def md_test_queries(config: Any, states_table: Path, mode: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Queries of tips.fit.train.evaluate_md for the test split (pairs at (T, 0) and (T, P); states)."""

    if not config.provider.get("md_pairs_path"):
        raise FileNotFoundError("the config names no MD pressure pairs (provider.md_pairs_path)")
    pairs, states = pd.read_parquet(Path(config.provider["md_pairs_path"])), pd.read_parquet(states_table)
    pairs, states = (table[table.split == "test"].reset_index(drop=True) for table in (pairs, states))
    frames = [state_queries(pairs, mode, pressure=0.0), state_queries(pairs, mode), state_queries(states, mode)]
    return pd.concat(frames, ignore_index=True), pairs, states


def md_test_section(
    run_dir: Path,
    output: Path,
    computed: tuple[pd.DataFrame, pd.DataFrame] | None,
    lookup: Predictions | None,
    mode: int,
    p_term: pd.Series,
    reference: pd.Series,
) -> dict[str, Any]:
    """The MD scorecard of the run's evaluation tables, or of the ``computed`` tables of md_test_queries."""

    files = md_test_files(run_dir)
    if all(path.exists() for path in files):
        pairs, states = (pd.read_parquet(path) for path in files)
        source = str(run_dir / "evaluation")
    elif computed is not None and lookup is not None:
        pairs, states = computed[0].copy(), computed[1].copy()

        def predicted(table: pd.DataFrame, pressure: Any, field: str = "pred_g_eV_per_atom") -> np.ndarray:
            return lookup.lookup(table.material_id, mode, table.temperature_K, pressure, field)

        zero, volume = np.zeros(len(pairs)), "pred_volume_A3_per_atom"
        pairs["dg_pred"] = predicted(pairs, pairs.pressure_GPa) - predicted(pairs, zero)
        pairs["v0_pred"] = predicted(pairs, zero, volume)
        pairs["v_pred"] = predicted(pairs, pairs.pressure_GPa, volume)
        ref = states.material_id.map(reference).to_numpy(np.float64)
        states["g_residual"] = states.g_eV_per_atom - ref
        states["g_residual_pred"] = predicted(states, states.pressure_GPa) - ref
        states["v_state_pred"] = predicted(states, states.pressure_GPa, volume)
        pairs.to_parquet(output / "md_test.parquet")
        states.to_parquet(output / "md_test_states.parquet")
        source = f"computed by the benchmark (mode {mode})"
    else:
        return {"status": "missing"}
    return {"status": "ok", "source": source, "scorecard": md_scorecard(pairs, states, p_term)}


# Static isotherm -----------------------------------------------------------------------------------------------------


def static_test_nodes(index: pd.DataFrame, root: Path) -> pd.DataFrame:
    """UMA relaxed static nodes (tips.fit.cache.build_static_nodes) of every test material of the cache
    view, QHA and MD-only alike, with ``has_qha``."""

    test = index[index.split == "test"][["material_id", "chunk_path", "chunk_row", "has_qha"]]
    return load_static_nodes(root, test)


def static_section(predicted: pd.DataFrame, root: Path) -> dict[str, Any]:
    """benchmark_metrics.static_node_metrics of the test nodes with predictions."""

    return {
        "status": "ok",
        "nodes_root": str(root),
        "nodes_without_prediction": int(predicted.pred_enthalpy_eV_per_atom.isna().sum()),
        "metrics": static_node_metrics(predicted.dropna(subset=["pred_enthalpy_eV_per_atom"])),
    }


def run_static_section(
    config: Any,
    checkpoint: Path,
    index: pd.DataFrame,
    output: Path,
    device: Any,
    force: bool = False,
    workers: int | None = None,
    max_atom_queries: int | None = None,
) -> dict[str, Any]:
    """The static section on ``device``: node table, cached predictions, metrics (or a status)."""

    from tips.fit.train.benchmark_predict import CachePredictor

    root = static_nodes_root(Path(config.cache_root), config.static_nodes_root)
    if root is None:
        return {"status": f"no static-node table built for cache {config.cache_root}"}
    nodes = static_test_nodes(index, root)
    if not len(nodes):
        return {"status": f"no static nodes of test materials in {root}"}

    def predictor() -> CachePredictor:
        return CachePredictor(config, checkpoint, device=device, index=index, max_atom_queries=max_atom_queries,
                              num_workers=workers)

    try:
        predicted = predict_static_cached(predictor, nodes, output, checkpoint, force, device.type)
    except NotImplementedError as error:
        return {"status": f"unsupported: {error}"}
    return static_section(predicted, root)
