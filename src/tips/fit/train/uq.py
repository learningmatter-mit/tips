"""Calibrated uncertainty intervals and risk flags of an ensemble of base members.

    python -m tips.fit.train.uq --runs RUN1 RUN2 ... --output DIR

The ensemble mean is the prediction and the members' standard deviation the raw uncertainty.  For each prediction type
a calibrator maps the spread to the half-widths of central 68 % and 95 % intervals, with factors per pressure and
temperature bin and per level of p_dsp, the probability that a structure is dynamically stabilized
(tips.fit.train.uq_risk).  It is fitted on the validation split.

DIR gets the intervals of the test split (md_state_intervals, md_pair_intervals, qha_intervals and materials.parquet),
the metrics (uq_report.json) and the calibrators (calibrators.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tips.fit import catalog
from tips.fit.train.benchmark_data import load_p_term
from tips.fit.train.benchmark_queries import jsonable
from tips.fit.train.uq_calibrator import (  # noqa: F401
    GAUSS_Z,
    LEVELS,
    SpreadCalibrator,
    _conformal_quantile,
    apply_calibrator,
    fit_spread_calibrator,
)
from tips.fit.train.uq_metrics import evaluate_type, headline, interval_frame
from tips.fit.train.uq_tables import (
    QHA_TYPES,
    EnsembleTable,
    load_md,
    load_qha,
    md_paths,
    qha_path,
    run_config,
    volume_window,
)

# Ids of the dynamically stabilized materials, for the report.
REENTRANT = catalog.at("tip-0p1/reentrant-materials")
# The test temperatures of qha_intervals.parquet, a part of the test grid's 5 K steps.
DEFAULT_QHA_TEST_TEMPERATURES = (5.0, 10.0, 20.0, 30.0, 50.0, 75.0, *np.arange(100.0, 4000.0, 100.0))
# State bins per prediction type: pressure edges in GPa and temperature edges in K, each in the lower bin.
DEFAULT_STATE_BINS: dict[str, dict[str, tuple[float, ...]]] = {
    "md_G_P0": {"pressure": (), "temperature": (300.0, 600.0, 1000.0, 1500.0)},
    "md_G_P": {"pressure": (10.0, 20.0, 30.0), "temperature": (300.0, 1000.0)},
    "md_dG": {"pressure": (10.0, 20.0, 30.0), "temperature": ()},
    **{
        name: {"pressure": (0.0, 10.0, 20.0, 30.0), "temperature": (100.0, 300.0, 1000.0, 2000.0)} for name in QHA_TYPES
    },
}


@dataclass
class Settings:
    risk_edges: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.4)  # p_dsp edges of the risk levels
    flag_threshold: float = 0.1  # risk_flag: p_dsp >= this
    min_rows: int = 50
    bootstrap: int = 1000
    seed: int = 0


# Calibration ---------------------------------------------------------------------------------------------------------


def material_context(cache_root: Path) -> pd.DataFrame:
    """p_dsp, split, dynamic-stabilization label, termination pressure and volume range per material."""

    from tips.fit.train.uq_risk import load_or_build, split_table

    split = split_table(Path(cache_root))
    context = pd.DataFrame(index=split.index)
    context["split"] = split["split"]
    context["has_qha"] = split["has_qha"].astype(bool)
    risk = load_or_build(Path(cache_root)).set_index("material_id")
    context["p_dsp"] = risk["p_dsp"].reindex(context.index)
    context["risk_score"] = risk["risk_score"].reindex(context.index)
    context["p_term_GPa"] = load_p_term()
    labels = REENTRANT.read_text().split() if REENTRANT.exists() else []
    context["reentrant"] = context.index.isin(labels)
    return context.join(volume_window(Path(cache_root)))


def _annotate(table: EnsembleTable, context: pd.DataFrame, threshold: float) -> None:
    """Add the risk columns and has_qha to the rows."""

    rows = table.rows
    mats = rows.material_id
    rows["p_dsp"] = mats.map(context["p_dsp"]).to_numpy(dtype=float)
    rows["risk_flag"] = np.nan_to_num(rows["p_dsp"].to_numpy(), nan=0.0) >= threshold
    rows["reentrant"] = mats.map(context["reentrant"]).fillna(False).to_numpy(dtype=bool)
    rows["has_qha"] = mats.map(context["has_qha"]).fillna(True).to_numpy(dtype=bool)


def _state_columns(table: EnsembleTable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = table.rows
    return (
        rows["pressure_GPa"].to_numpy(dtype=float),
        rows["temperature_K"].to_numpy(dtype=float),
        rows["p_dsp"].to_numpy(dtype=float),
    )


def fit_calibrator(table: EnsembleTable, settings: Settings) -> SpreadCalibrator:
    """The calibrator of a prediction type fitted on the rows in the domain."""

    selection = table.rows["in_domain"].to_numpy(dtype=bool)
    error = np.abs(table.rows["target"].to_numpy() - table.mean)[selection]
    pressure, temperature, p_dsp = (x[selection] for x in _state_columns(table))
    bins = DEFAULT_STATE_BINS[table.name]
    return fit_spread_calibrator(
        table.spread[selection],
        error,
        pressure=pressure,
        temperature=temperature,
        p_dsp=p_dsp,
        pressure_edges=bins["pressure"],
        temperature_edges=bins["temperature"],
        risk_edges=settings.risk_edges,
        min_rows=settings.min_rows,
    )


def _widths(cal: SpreadCalibrator, table: EnsembleTable):
    """Half-widths of the rows without and with the risk factors."""

    pressure, temperature, p_dsp = _state_columns(table)
    spread = table.spread
    base = {lv: cal.width(spread, lv, pressure, temperature) for lv in LEVELS}
    risk = {lv: cal.width(spread, lv, pressure, temperature, p_dsp) for lv in LEVELS}
    return base, risk


# Pipeline ------------------------------------------------------------------------------------------------------------


def _missing_evaluations(runs: Sequence[Path], kind: str, split: str) -> list[str]:
    """The runs without the evaluation tables of ``kind`` (qha, md) on a split."""

    def paths(run: Path) -> tuple[Path, ...]:
        return (qha_path(run, split),) if kind == "qha" else md_paths(run, split)

    return [str(r) for r in runs if not all(p.exists() for p in paths(r))]


def _risk_report(context: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """How many test materials the risk flag marks and how well it finds the dynamically stabilized ones."""

    test = context.loc[context["split"] == "test"]
    flagged = test["p_dsp"] >= threshold
    report: dict[str, Any] = {
        "definition": f"p_dsp >= {threshold} (isotonic-calibrated probability of a "
        "dynamically stabilized phase from frozen UMA embeddings; tips.fit.train.uq_risk)",
        "test_materials_flagged": int(flagged.sum()),
        "test_materials": len(test),
    }
    if test["reentrant"].any():
        from sklearn.metrics import average_precision_score, roc_auc_score

        known = test.loc[test["p_dsp"].notna()]
        report["test_auc_reentrant"] = float(roc_auc_score(known["reentrant"], known["risk_score"]))
        report["test_average_precision"] = float(average_precision_score(known["reentrant"], known["risk_score"]))
        report["test_recall"] = float(flagged[test["reentrant"]].mean())
        report["test_precision"] = float(test.loc[flagged, "reentrant"].mean())
    return report


def run_uq(runs: Sequence[Path], output: Path, settings: Settings, log=print) -> dict[str, Any]:
    """Calibrate and score the intervals of an ensemble, write the files of ``output`` and return the report."""

    runs = [Path(r) for r in runs]
    if len(runs) < 2:
        raise ValueError("an ensemble needs at least two runs")
    caches = {str(catalog.resolve_value(run_config(r)["cache_root"])) for r in runs}
    if len(caches) != 1:
        raise ValueError(f"runs use different caches: {sorted(caches)}")
    cache_root = Path(caches.pop())
    kinds = []
    for kind in ("qha", "md"):
        missing = [run for split in ("validation", "test") for run in _missing_evaluations(runs, kind, split)]
        if missing:
            log(f"skipping {kind.upper()}: no validation or test evaluation in {sorted(set(missing))}")
        else:
            kinds.append(kind)
    if not kinds:
        raise FileNotFoundError("no evaluations to calibrate")
    started = time.time()
    context = material_context(cache_root)
    log(f"context: {len(context)} materials ({time.time() - started:.0f} s)")

    test_tables: dict[str, EnsembleTable] = {}
    cal_tables: dict[str, EnsembleTable] = {}
    if "md" in kinds:
        test_tables.update(load_md(runs, "test", context))
        cal_tables.update(load_md(runs, "validation", context))
    if "qha" in kinds:
        test_tables.update(load_qha(runs, "test", context, DEFAULT_QHA_TEST_TEMPERATURES))
        cal_tables.update(load_qha(runs, "validation", context, None))
    log(f"loaded {len(test_tables)} prediction types ({time.time() - started:.0f} s)")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "runs": [str(r) for r in runs],
        "cache_root": str(cache_root),
        "levels": list(LEVELS),
        "settings": settings.__dict__,
        "raw_interval": "mean +- z * std (Gaussian z: 0.994 for 68 %, 1.960 for 95 %)",
        "domains": {
            "qha": "valid target inside the archive sampled-volume window",
            "md": "no multi-state flag; P <= compression-branch termination pressure",
        },
        "types": {},
        "risk_flag": _risk_report(context, settings.flag_threshold),
    }
    calibrators: dict[str, Any] = {}
    frames: dict[str, list[pd.DataFrame]] = {"qha": [], "md_state": [], "md_pair": []}
    for name, table in test_tables.items():
        if name not in cal_tables:
            log(f"{name}: no validation rows; skipped")
            continue
        for t in (table, cal_tables[name]):
            _annotate(t, context, settings.flag_threshold)
        if table.rows["in_domain"].sum() < 20:
            log(f"{name}: too few rows in domain; skipped")
            continue
        cal = fit_calibrator(cal_tables[name], settings)
        base, risk = _widths(cal, table)
        calibrators[name] = cal.to_json()
        entry = evaluate_type(table, base, risk, settings)
        entry["calibration_rows"] = cal.calibration_rows
        entry["calibrator"] = {
            key: value for key, value in cal.to_json().items() if key not in ("knots_spread", "knots_width", "levels")
        }
        report["types"][name] = entry
        frame = interval_frame(table, base, risk)
        frame.insert(0, "type", name)
        frames["qha" if name.startswith("qha") else "md_pair" if name == "md_dG" else "md_state"].append(frame)
        log(f"{name}: {headline(entry)}")

    if frames["qha"]:
        _write_qha(frames["qha"], output / "qha_intervals.parquet")
    material_table(context, settings).to_parquet(output / "materials.parquet")
    for kind in ("md_state", "md_pair"):
        if frames[kind]:
            pd.concat(frames[kind], ignore_index=True).to_parquet(output / f"{kind}_intervals.parquet")
    report["units"] = {name: t.unit for name, t in test_tables.items()}
    report["seconds"] = round(time.time() - started, 1)
    for name, value in (("uq_report", report), ("calibrators", calibrators)):
        (output / f"{name}.json").write_text(json.dumps(jsonable(value), indent=2) + "\n")
    return report


def _write_qha(frames: list[pd.DataFrame], path: Path) -> None:
    """Write one row per state with the columns <type>_{target,in_domain,mean,std,lo68,...} of every type."""

    shared = [
        "material_id",
        "temperature_K",
        "pressure_GPa",
        "melting_point_K",
        "in_window",
        "p_dsp",
        "risk_flag",
        "reentrant",
    ]
    per_type = ["target", "in_domain", "mean", "std", "lo68", "hi68", "lo95", "hi95"]
    parts = [frames[0][shared].reset_index(drop=True)]
    for frame in frames:
        name = frame["type"].iloc[0]
        part = frame[per_type].reset_index(drop=True).add_prefix(f"{name}_")
        parts.append(part)
    wide = pd.concat(parts, axis=1)
    floats = wide.select_dtypes("float64").columns
    wide[floats] = wide[floats].astype(np.float32)
    wide.to_parquet(path)


def material_table(context: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """p_dsp, risk score, risk flag, risk level and label of the test materials."""

    test = context.loc[context["split"] == "test", ["p_dsp", "risk_score", "reentrant", "p_term_GPa"]].copy()
    test["risk_flag"] = test["p_dsp"].fillna(0.0) >= settings.flag_threshold
    edges = np.asarray(settings.risk_edges, dtype=float)
    test["risk_level"] = np.searchsorted(edges, test["p_dsp"].fillna(0.0).to_numpy(), side="right")
    return test.rename(columns={"reentrant": "reentrant_label"}).reset_index()


# Command line --------------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--runs", nargs="+", type=Path, required=True, help="the members' run folders, trained on the same cache")
    add("--output", type=Path, required=True)
    add("--bootstrap", type=int, default=1000, help="bootstrap draws over materials for the coverage's 90 %% interval")
    add("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = run_uq(
        args.runs,
        args.output,
        Settings(bootstrap=args.bootstrap, seed=args.seed),
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    print(json.dumps({"output": str(args.output), "types": sorted(report["types"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
