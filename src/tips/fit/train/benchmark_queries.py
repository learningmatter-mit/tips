"""Query tables, cached predictions and small helpers of the benchmark (tips.fit.train.benchmark)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CATEGORIES = ("all", "trained", "held-out", "mixed")
STATE_KEY = ["material_id", "mode", "t_mK", "p_mGPa"]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def query_modes(model_config: Any) -> dict[str, int]:
    """The query modes of a model: 0 quantum harmonic, 1 classical harmonic, 2 classical and 3 quantum anharmonic."""

    anharmonic = bool(model_config.get("anharmonic", False))
    spectral = model_config.get("thermal_basis") == "spectral"
    return {
        "physical": 3 if anharmonic else 0,
        "md": 2 if anharmonic else (1 if spectral else 0),
        "harmonic": 0,
    }


def code_version() -> str:
    """Short commit of the checkout, with +dirty for local changes, or "unknown"."""

    root = Path(__file__).resolve().parents[4]  # the checkout

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *command], capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()

    try:
        head = git("rev-parse", "--short", "HEAD")
        return head + ("+dirty" if git("status", "--porcelain", "--", "src") else "")
    except Exception:  # noqa: BLE001 - provenance only
        return "unknown"


def jsonable(value: Any) -> Any:
    """``value`` with plain Python numbers, None for non-finite ones and strings for paths."""

    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


# Queries -------------------------------------------------------------------------------------------------------------


def concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def state_queries(
    states: pd.DataFrame, mode: int, *, material: str = "material_id", pressure: float | None = None
) -> pd.DataFrame:
    """Queries at the states of a table (``pressure`` replaces its pressures, ``material`` names the id column)."""

    return pd.DataFrame(
        {
            "material_id": states[material],
            "temperature_K": states.temperature_K,
            "pressure_GPa": states.pressure_GPa if pressure is None else pressure,
            "mode": mode,
        }
    )


def grid_queries(material_ids: list[str], x: np.ndarray, axis: str, fixed: float, modes: list[int]) -> pd.DataFrame:
    """Queries of every material and mode on the grid ``x`` of ``axis``, the other variable held at ``fixed``."""

    frames = []
    for material in material_ids:
        for mode in modes:
            frame = pd.DataFrame({"material_id": material, "mode": mode, axis: x})
            frame["pressure_GPa" if axis == "temperature_K" else "temperature_K"] = fixed
            frames.append(frame)
    return concat(frames)


def _thousandths(values: Any) -> np.ndarray:
    return np.rint(np.asarray(values, dtype=np.float64) * 1000.0).astype(np.int64)


def keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with integer state keys (mK, MPa), so that predictions merge exactly onto queries."""

    out = frame.copy()
    out["t_mK"] = _thousandths(out.temperature_K)
    out["p_mGPa"] = _thousandths(out.pressure_GPa)
    return out


class Predictions:
    """Lookup of predicted absolute G (eV/atom) and volume by (material, T, P, mode)."""

    def __init__(self, table: pd.DataFrame):
        self.table = keyed(table).set_index(STATE_KEY).sort_index()

    def lookup(
        self,
        material: pd.Series,
        mode: pd.Series | int,
        temperature: pd.Series,
        pressure: pd.Series,
        field: str = "pred_g_eV_per_atom",
    ) -> np.ndarray:
        key = pd.MultiIndex.from_arrays(
            [
                np.asarray(material),
                np.broadcast_to(np.asarray(mode), len(material)),
                _thousandths(temperature),
                _thousandths(pressure),
            ],
            names=STATE_KEY,
        )
        return self.table[field].reindex(key).to_numpy(np.float64)

    def difference(self, low: str, high: str, mode: int, temperature: Any, pressure: Any) -> np.ndarray:
        """G(high) - G(low) in meV/atom of two materials at the same states (scalars are broadcast)."""

        t, p = np.broadcast_arrays(temperature, pressure)
        g_low, g_high = (self.lookup(np.full(len(t), m, dtype=object), mode, t, p) for m in (low, high))
        return 1e3 * (g_high - g_low)


# Cached predictions --------------------------------------------------------------------------------------------------


def _key(checkpoint: Path, what: str, queries: pd.DataFrame, device: str) -> dict[str, Any]:
    stat = checkpoint.with_suffix(".safetensors").stat()
    digest = hashlib.sha256(pd.util.hash_pandas_object(queries, index=False).values.tobytes()).hexdigest()
    return {
        "checkpoint": str(checkpoint),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        what: digest,
        "device_type": device,
    }


def _cached(
    output: Path, name: str, key: dict[str, Any], force: bool, reuse: str, compute: Callable[[], tuple]
) -> pd.DataFrame:
    """OUTPUT/<name>.parquet when <name>.json holds ``key``, else the table of ``compute()`` = (table, predictor)."""

    cache, meta = output / f"{name}.parquet", output / f"{name}.json"
    if not force and cache.exists() and meta.exists():
        stored = json.loads(meta.read_text())
        if all(stored.get(k) == v for k, v in key.items()):
            log(reuse)
            return pd.read_parquet(cache)
    result, predictor = compute()
    result.to_parquet(cache)
    meta.write_text(json.dumps({**key, "device": str(predictor.device), "seconds": predictor.seconds}, indent=1))
    return result


def _seconds(predictor: Any) -> str:
    return json.dumps({k: round(v, 1) for k, v in predictor.seconds.items()})


def predict_cached(
    predictor_factory,
    queries: pd.DataFrame,
    output: Path,
    checkpoint: Path,
    force: bool,
    name: str = "predictions",
    device: str = "",
) -> pd.DataFrame:
    """Predictions for ``queries``, reusing OUTPUT/<name>.parquet when its key matches."""

    queries = keyed(queries).drop_duplicates(STATE_KEY).reset_index(drop=True)
    queries = queries[["material_id", "temperature_K", "pressure_GPa", "mode"]]

    def compute() -> tuple[pd.DataFrame, Any]:
        predictor = predictor_factory()
        materials = queries.material_id.nunique()
        log(f"predicting {len(queries)} queries for {materials} materials on {predictor.device}")
        result = predictor.predict(queries, progress="predict")
        log(f"prediction seconds: {_seconds(predictor)}")
        return result, predictor

    key = _key(checkpoint, "queries", queries, device)
    return _cached(output, name, key, force, f"reusing cached predictions ({len(queries)} queries)", compute)


def predict_static_cached(
    predictor_factory, nodes: pd.DataFrame, output: Path, checkpoint: Path, force: bool, device: str = ""
) -> pd.DataFrame:
    """``nodes`` with the model's static isotherm, reusing OUTPUT/static_nodes.parquet when its key matches."""

    nodes = nodes.reset_index(drop=True)

    def compute() -> tuple[pd.DataFrame, Any]:
        predictor = predictor_factory()
        materials = nodes.material_id.nunique()
        log(f"static isotherm at {len(nodes)} nodes of {materials} materials on {predictor.device}")
        result = predictor.predict_static(nodes, progress="static")
        log(f"static seconds: {_seconds(predictor)}")
        return result, predictor

    key = _key(checkpoint, "nodes", nodes[["material_id", "pressure_GPa"]], device)
    reuse = f"reusing cached static-isotherm predictions ({len(nodes)} nodes)"
    return _cached(output, "static_nodes", key, force, reuse, compute)
