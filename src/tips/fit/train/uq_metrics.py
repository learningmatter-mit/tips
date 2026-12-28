"""Coverage, width and accuracy of prediction intervals."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from tips.fit.train.uq_calibrator import GAUSS_Z, LEVELS, TINY
from tips.fit.train.uq_tables import EnsembleTable


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def interval_metrics(
    error: np.ndarray,
    spread: np.ndarray,
    half_widths: Mapping[float, np.ndarray] | None,
    materials: np.ndarray,
    member_abs_error: np.ndarray | None = None,
    bootstrap: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Accuracy of a slice and the coverage and width of its raw and calibrated intervals."""

    error = np.asarray(error, dtype=float)
    spread = np.asarray(spread, dtype=float)
    abs_error = np.abs(error)
    out: dict[str, Any] = {"rows": len(error), "materials": int(pd.unique(materials).size)}
    if len(error) == 0:
        return out
    ratio = abs_error / np.maximum(spread, TINY)
    out.update(
        {
            "mae": float(abs_error.mean()),
            "median_abs_error": float(np.median(abs_error)),
            "median_spread": float(np.median(spread)),
            "spearman_spread": _spearman(spread, abs_error),
            "median_ratio": float(np.median(ratio)),
            "beyond_3_spreads": float(np.mean(ratio > 3.0)),
        }
    )
    if member_abs_error is not None:
        out["member_mae"] = float(np.mean(member_abs_error))
    for level in LEVELS:
        tag = f"{round(100 * level)}"
        raw = GAUSS_Z[level] * spread
        out[f"raw_coverage_{tag}"] = float(np.mean(abs_error <= raw))
        out[f"raw_mean_half_width_{tag}"] = float(raw.mean())
        if half_widths is None:
            continue
        width = np.asarray(half_widths[level], dtype=float)
        inside = abs_error <= width
        out[f"coverage_{tag}"] = float(inside.mean())
        out[f"mean_half_width_{tag}"] = float(width.mean())
        out[f"median_half_width_{tag}"] = float(np.median(width))
        alpha = 1.0 - level
        score = 2 * width + (2 / alpha) * np.maximum(abs_error - width, 0.0)
        out[f"interval_score_{tag}"] = float(score.mean())
        if bootstrap and out["materials"] > 1:
            codes, uniques = pd.factorize(pd.Series(materials))
            hits = np.bincount(codes, weights=inside.astype(float), minlength=len(uniques))
            rows = np.bincount(codes, minlength=len(uniques)).astype(float)
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, len(uniques), size=(bootstrap, len(uniques)))
            cover = hits[draws].sum(1) / rows[draws].sum(1)
            out[f"coverage_{tag}_ci90"] = [float(np.quantile(cover, 0.05)), float(np.quantile(cover, 0.95))]
    if half_widths is not None:
        out["spearman_width"] = _spearman(np.asarray(half_widths[LEVELS[0]]), abs_error)
    return out


def coverage_by_spread_decile(
    error: np.ndarray, spread: np.ndarray, half_widths: Mapping[float, np.ndarray]
) -> dict[str, list[float]]:
    """Coverage of the calibrated intervals in each decile of the spread."""

    abs_error = np.abs(error)
    if len(abs_error) < 50:
        return {}
    edges = np.quantile(spread, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, spread, side="right") - 1, 0, 9)
    out: dict[str, list[float]] = {
        "median_spread": [float(np.median(spread[bins == b])) if (bins == b).any() else float("nan") for b in range(10)]
    }
    for level in LEVELS:
        tag = f"{round(100 * level)}"
        inside = abs_error <= half_widths[level]
        out[f"coverage_{tag}"] = [
            float(inside[bins == b].mean()) if (bins == b).any() else float("nan") for b in range(10)
        ]
    return out


def slice_masks(rows: pd.DataFrame, name: str) -> dict[str, np.ndarray]:
    """The slices of a prediction type that the report scores."""

    domain = rows["in_domain"].to_numpy(dtype=bool)
    reent = rows["reentrant"].to_numpy(dtype=bool)
    flag = rows["risk_flag"].to_numpy(dtype=bool)
    masks = {
        "all": domain,
        "ordinary": domain & ~reent,
        "reentrant": domain & reent,
        "flagged": domain & flag,
        "unflagged": domain & ~flag,
        "reentrant_flagged": domain & reent & flag,
        "reentrant_unflagged": domain & reent & ~flag,
    }
    if name.startswith("qha"):
        below = (rows["temperature_K"] < rows["melting_point_K"]).to_numpy()
        masks["below_melting"] = domain & below
        out_window = rows["target_valid"].to_numpy(dtype=bool) & ~rows["in_window"].to_numpy(dtype=bool)
        masks["out_of_window (not calibrated)"] = out_window
        for p in (0.0, 20.0, 40.0):
            masks[f"P={p:g}GPa"] = domain & (rows["pressure_GPa"].to_numpy() == p)
    if name.startswith("md"):
        has_qha = rows["has_qha"].to_numpy(dtype=bool)
        masks["qha_available"] = domain & has_qha
        masks["md_only"] = domain & ~has_qha
    if name in ("md_G_P", "md_dG"):
        p = rows["pressure_GPa"].to_numpy()
        masks["P<=10GPa"] = domain & (p <= 10)
        masks["P>20GPa"] = domain & (p > 20)
        masks["above_p_term (not calibrated)"] = ~rows["multi_state"].to_numpy(dtype=bool) & rows[
            "above_p_term"
        ].to_numpy(dtype=bool)
    return masks


def evaluate_type(
    table: EnsembleTable, base: Mapping[float, np.ndarray], risk: Mapping[float, np.ndarray], settings
) -> dict[str, Any]:
    """The report of a prediction type: the metrics of each slice without and with the risk factors."""

    rows = table.rows
    error = rows["target"].to_numpy() - table.mean
    spread = table.spread
    member_abs = np.abs(table.members - rows["target"].to_numpy()[:, None])
    mats = rows["material_id"].to_numpy()
    report: dict[str, Any] = {"unit": table.unit, "members": int(table.members.shape[1]), "slices": {}}
    if "compliance_clamped" in rows:
        clamped = rows["compliance_clamped"].to_numpy(dtype=bool)
        kept = rows["target_valid"].to_numpy(dtype=bool) & rows["in_window"].to_numpy(dtype=bool) & clamped
        report["compliance_clamped_states"] = int(kept.sum())
        report["compliance_clamped_materials"] = int(rows.loc[kept, "material_id"].nunique())
    for slice_name, sel in slice_masks(rows, table.name).items():
        if not sel.any():
            continue
        entry = {
            "calibrated": interval_metrics(
                error[sel],
                spread[sel],
                {lv: base[lv][sel] for lv in LEVELS},
                mats[sel],
                member_abs[sel].mean(axis=1),
                settings.bootstrap,
                settings.seed,
            ),
            "calibrated_risk": interval_metrics(
                error[sel],
                spread[sel],
                {lv: risk[lv][sel] for lv in LEVELS},
                mats[sel],
                None,
                settings.bootstrap,
                settings.seed,
            ),
        }
        report["slices"][slice_name] = entry
    domain = rows["in_domain"].to_numpy(dtype=bool)
    if domain.sum() >= 50:
        report["coverage_by_spread_decile"] = coverage_by_spread_decile(
            error[domain], spread[domain], {lv: base[lv][domain] for lv in LEVELS}
        )
    return report


def interval_frame(table: EnsembleTable, base, risk) -> pd.DataFrame:
    """The rows of a prediction type with their mean, spread, intervals and error."""

    rows = table.rows.drop(columns="has_qha").copy()
    rows["mean"] = table.mean
    rows["std"] = table.spread
    for level in LEVELS:
        tag = f"{round(100 * level)}"
        rows[f"lo{tag}"] = rows["mean"] - risk[level]
        rows[f"hi{tag}"] = rows["mean"] + risk[level]
        rows[f"half_width{tag}_no_risk"] = base[level]
    rows["error"] = rows["target"] - rows["mean"]
    return rows


def headline(entry: Mapping[str, Any]) -> str:
    """One log line for a prediction type."""

    s = entry["slices"].get("all", {}).get("calibrated", {})
    r = entry["slices"].get("reentrant", {})
    text = (
        f"rows {s.get('rows')}, MAE {s.get('mae', float('nan')):.3g}, Spearman "
        f"{s.get('spearman_spread', float('nan')):.2f}, cov68 raw/cal {s.get('raw_coverage_68', float('nan')):.2f}/"
        f"{s.get('coverage_68', float('nan')):.2f}, cov95 raw/cal {s.get('raw_coverage_95', float('nan')):.2f}/"
        f"{s.get('coverage_95', float('nan')):.2f}"
    )
    if entry.get("compliance_clamped_states"):
        text += (
            f"; {entry['compliance_clamped_states']} states ({entry['compliance_clamped_materials']} materials) "
            "left out, a member's B at the compliance clamp"
        )
    if r:
        rc = r.get("calibrated", {})
        rr = r.get("calibrated_risk", {})
        text += (
            f"; re-entrant cov95 raw/cal/risk {rc.get('raw_coverage_95', float('nan')):.2f}/"
            f"{rc.get('coverage_95', float('nan')):.2f}/{rr.get('coverage_95', float('nan')):.2f}"
        )
    return text
