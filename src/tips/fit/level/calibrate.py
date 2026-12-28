"""Fit the interval calibrators of the level r2scan at P = 0 on the validation split and check them on the test split.

    python -m tips.fit.level.calibrate --overlays DIR ... --inputs DIR ... --invariants DIR --static-targets DIR \\
        --eos-labels FILE.parquet --out DIR

The calibrators map the spread of the five members to a half-width (tips.fit.train.uq). The reference is the PBE QHA
label plus the change by the r2SCAN teachers: the harmonic differences and the static energy for G, the harmonic
differences for S and Cp, the volume ratio for V, the static B0 ratio for B, and gamma C_V / (B V) for alpha. The
calibrators of G, S and V also have the uncertainty from the choice of the teacher (teacher_tables). Writes
calibrators.json and uq_report.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from tips.checkpoint import load_model_bundle
from tips.fit.level.cache_inputs import SOURCES, batches, chunk_inputs, select_structures
from tips.fit.level.fit_eos import eos_ratios
from tips.fit.level.fitting import chunked, pick_device, structure_sum
from tips.fit.level.labels import (
    EV_TO_J,
    LABELS,
    LabelSet,
    composition_fractions,
    holds,
    interpolate_grid,
    log,
)
from tips.fit.level.overlay import level_coefficients, overlay_payload
from tips.fit.level.stored import Inputs
from tips.fit.train import uq
from tips.fit.train.uq_risk import load_or_build
from tips.uncertainty import TEACHER_GROUPS, IntervalCalibrator, teacher_group

TEMPERATURES = tuple(float(t) for t in (5, 10, 20, 30, 50, 75, *range(100, 4000, 100)))
TEMPERATURE_EDGES = (100.0, 300.0, 1000.0, 2000.0)  # of the calibrators' factors
# Quantity: field of the evaluation files, unit.
FIELDS = {"G": ("gibbs_residual_eV_per_atom", 1000.0), "S": ("entropy_eV_per_atom_K", EV_TO_J),
          "Cp": ("heat_capacity_cp_eV_per_atom_K", EV_TO_J), "V": ("volume_A3_per_atom", 1.0),
          "B": ("bulk_modulus_GPa", 1.0), "alpha": ("thermal_expansion_1_per_K", 1.0e5)}
TEACHER_TEMPERATURES = (300.0, 1000.0, 1500.0)  # nodes of the teacher table of G
TEACHER_MIN_PAIRS = 30  # a group with fewer pairs takes the pooled value


class QuantityRows(NamedTuple):
    """Calibration rows (material, temperature) of a quantity."""

    material: np.ndarray
    temperature: np.ndarray
    p_dsp: np.ndarray
    mean: np.ndarray  # over the members
    spread: np.ndarray
    reference: np.ndarray

    @property
    def error(self) -> np.ndarray:
        return np.abs(self.mean - self.reference)


# ------------------------------------------------------------------------------------------- the choice of the teacher
def composition_groups(keys) -> np.ndarray:
    """tips.uncertainty.teacher_group of each comp_key."""

    return np.array([teacher_group(list(composition_fractions(k))) for k in keys], dtype=object)


def robust_variance(x: np.ndarray) -> float:
    """(1.4826 MAD)^2 of the finite values about their median."""

    x = x[np.isfinite(x)]
    return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)


def teacher_tables(labels: LabelSet) -> dict[str, dict]:
    """The teacher tables of the calibrators of G, S and V (IntervalCalibrator.teacher). The reference takes the labels
    of one teacher as the truth. If the errors of the two teachers are independent and have equal variance, the variance
    of one is var(pet - uma) / 2, which is estimated here for each group of materials that both teachers labeled."""

    pairs = np.all([holds(labels.table, flag, "pet", "uma") for flag in ("ok", "stable", "teacher_valid")], axis=0)
    if pairs.sum() < TEACHER_MIN_PAIRS:
        raise SystemExit(f"{labels.root}: {pairs.sum()} materials with both teachers (at least {TEACHER_MIN_PAIRS})")

    def difference(key: str, unit: float, temps) -> np.ndarray:
        pet, uma = (interpolate_grid(labels.values(side, key)[pairs], labels.grid, temps) for side in ("pet", "uma"))
        return unit * (pet - uma)

    changes = {
        "G": ("absolute", "meV/atom", TEACHER_TEMPERATURES, difference("F_eV", 1000.0, TEACHER_TEMPERATURES)),
        "S": ("absolute", "J/(K mol-atom)", (), difference("S_eV_K", EV_TO_J, (298.15,))),
        "V": ("relative", "fraction of V (sigma of ln V)", (), labels.log_volume_ratio("pet", "uma")[pairs][:, None])}
    groups = composition_groups(labels.table.comp_key[pairs])
    members = {"all": np.ones(len(groups), dtype=bool), **{g: groups == g for g in TEACHER_GROUPS}}
    counts = {g: int(m.sum()) for g, m in members.items()}
    fallback = [g for g, n in counts.items() if n < TEACHER_MIN_PAIRS]
    return {q: {"kind": kind, "unit": unit, "temperature_K": list(nodes),
                "sigma": {g: [float(np.sqrt(robust_variance(column[members["all" if g in fallback else g]]) / 2.0))
                              for column in values.T] for g in members},
                "pairs": counts, "fallback": fallback, "source": str(labels.root), "grouping": "inference",
                "rule": "h' = sqrt(h^2 + (z sigma_T)^2), z the level's Gaussian quantile; sigma_T^2 = var(pet - uma) / "
                        "2 of the structure's group (tips.uncertainty.teacher_group), a robust variance over the "
                        f"materials both teachers labeled; a group with fewer than {TEACHER_MIN_PAIRS} pairs takes the "
                        "pooled value ('all')"} for q, (kind, unit, nodes, values) in changes.items()}


# ------------------------------------------------------------------------------------------------ predictions and rows
@torch.no_grad()
def static_energies(overlays: list[str], materials: pd.Index, device) -> pd.DataFrame:
    """The static energy (meV/atom) of each overlay on ``materials``."""

    models = [load_model_bundle(path, device=device, backend="torch")[0].eval() for path in overlays]
    records = []
    for entry in json.loads((Path(SOURCES["cache"]) / "manifest.json").read_text())["chunks"]:
        data = chunk_inputs(entry["path"], layers_dtype=np.float16)  # the precision of the released calibrators
        wanted = np.flatnonzero(np.isin(data["material_ids"], materials))
        if not len(wanted):
            continue
        data = select_structures(data, wanted)
        for start, stop, inputs in batches(data, device=device):
            graph = inputs["batch"]
            counts = torch.bincount(graph, minlength=stop - start).double()
            columns = []
            for model in models:
                torch.manual_seed(0)  # the eSEN trunk draws random edge frames
                raw = model.encode(**inputs).r2scan[:, model.head.r2scan.columns["static"].start].double()
                columns.append(1000.0 * (structure_sum(raw, graph, stop - start) / counts).cpu().numpy())
            records.append(pd.DataFrame(np.stack(columns, axis=1), index=data["material_ids"][start:stop]))
    return pd.concat(records)


@torch.no_grad()
def level_predictions(overlay: str, inputs: Inputs, materials: pd.Index, device) -> pd.DataFrame:
    """The quantities of the level at P = 0 without the static energy, by material and temperature."""

    model, _ = load_model_bundle(overlay, device=device, backend="torch")
    rows = inputs.index[materials].to_numpy()
    parts = []
    for idx in chunked(len(rows), 1024):
        level = level_coefficients(model, inputs, rows[idx], device)
        t = torch.tensor(TEMPERATURES, dtype=torch.float32, device=device).repeat(len(idx))
        graph = torch.arange(len(idx), device=device).repeat_interleave(len(TEMPERATURES))
        out = model.evaluate(level, t, torch.zeros_like(t), graph, None)
        index = pd.MultiIndex.from_product([materials[idx], TEMPERATURES])
        parts.append(pd.DataFrame({q: getattr(out, name).double().cpu().numpy() * unit
                                   for q, (name, unit) in FIELDS.items()}, index=index))
    return pd.concat(parts)


def qha_labels(run: str, split: str, materials: pd.Index) -> pd.DataFrame:
    """The PBE QHA labels at P = 0 (target_*, target_valid_*) from the evaluation of a base member."""

    path = Path(run) / "evaluation" / split / "predictions.parquet"
    columns = [f"{kind}_{name}" for name, _ in FIELDS.values() for kind in ("target", "target_valid")]
    table = ds.dataset(str(path)).to_table(
        columns=["material_id", "temperature_K", *columns],
        filter=(ds.field("pressure_GPa") == 0.0) & ds.field("temperature_K").isin(list(TEMPERATURES))).to_pandas()
    table = table[table.material_id.isin(materials)]
    return table.set_index(["material_id", table.temperature_K.astype(float)])


class Reference:
    """The changes from PBE to r2SCAN by the teachers, which the QHA labels take."""

    def __init__(self, labels: LabelSet, static_targets: str | Path, eos_labels: str | Path):
        self.index = labels.table.index
        self.harmonic, offsets = labels.targets(TEMPERATURES)
        log(f"composition level of pet-omatpes-l: {json.dumps(offsets)}")
        static = pd.read_parquet(Path(static_targets) / "targets.parquet",
                                 columns=["material_id", "y_eV_per_atom", "valid"]).set_index("material_id")
        self.static = static.y_eV_per_atom.where(static.valid.astype(bool)) * 1000.0
        self.eos = eos_ratios(eos_labels)

    def __call__(self, q: str, labels: pd.DataFrame) -> np.ndarray:
        """The reference of ``q`` for the rows of qha_labels."""

        name, unit = FIELDS[q]
        ids, temperature = labels.index.get_level_values(0), labels.index.get_level_values(1).to_numpy(float)
        i, k = self.index.get_indexer(ids), np.searchsorted(np.asarray(TEMPERATURES), temperature)
        pbe, volume = labels[f"target_{name}"].to_numpy(float) * unit, self.harmonic["dlnV"][i]
        if q == "G":
            return pbe + self.harmonic["dF"][i, k] + self.static.reindex(ids).to_numpy()
        if q in ("S", "Cp"):
            return pbe + self.harmonic["dS" if q == "S" else "dCv"][i, k]
        if q == "V":
            return pbe * np.exp(volume)
        ratio = self.eos.reindex(ids)
        if q == "B":
            return pbe * np.exp(ratio.dlnB0.to_numpy(float))
        cp = labels["target_heat_capacity_cp_eV_per_atom_K"].to_numpy(float) * EV_TO_J
        heat_capacity = 1.0 + self.harmonic["dCv"][i, k] / np.where(cp > 1e-6, cp, np.nan)
        return pbe * np.exp(ratio.dlngamma.to_numpy(float) - ratio.dlnB0.to_numpy(float) - volume) * heat_capacity


def calibration_rows(args, labels: LabelSet, reference: Reference, risk: pd.Series, split: str,
                     device) -> dict[str, QuantityRows]:
    """The rows of each quantity: the structures of the split that are stable in both functionals and have QHA labels."""

    table = labels.table
    materials = table.index[holds(table, "stable", "r2", "pbe") & table.split.eq(split) & table.has_qha]
    log(f"{split}: {len(materials)} structures")
    base = qha_labels(overlay_payload(args.overlays[0])["base_bundle"], split, materials)
    members = [level_predictions(overlay, Inputs(inputs, args.invariants), materials, device)
               for overlay, inputs in zip(args.overlays, args.inputs, strict=True)]
    ids, temperature = base.index.get_level_values(0).to_numpy(), base.index.get_level_values(1).to_numpy(float)
    static = static_energies(args.overlays, materials, device).reindex(ids).to_numpy().T
    out = {}
    for q, (name, _) in FIELDS.items():
        values = np.stack([m[q].reindex(base.index).to_numpy() for m in members])
        if q == "G":
            values = values + static
        truth = reference(q, base)
        ok = base[f"target_valid_{name}"].to_numpy(bool) & np.isfinite(truth) & np.isfinite(values).all(axis=0)
        out[q] = QuantityRows(*(column[ok] for column in (
            ids, temperature, risk.reindex(ids).to_numpy(float), values.mean(0), values.std(0, ddof=1), truth)))
    return out


def coverage(payload: dict, rows: QuantityRows, groups: np.ndarray) -> dict:
    """The error, coverage and mean half-width of a calibrator on ``rows``."""

    calibrator = IntervalCalibrator.from_json(payload)
    record = {"rows": len(rows.material), "mae": float(np.mean(rows.error))}
    for level in calibrator.levels:
        width = calibrator.half_width(rows.spread, level, pressure=np.zeros(len(rows.material)),
                                      temperature=rows.temperature, p_dsp=rows.p_dsp, group=groups, value=rows.mean)
        record[f"coverage_{level:g}"] = float(np.mean(rows.error <= width))
        record[f"mean_half_width_{level:g}"] = float(np.mean(width))
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overlays", nargs="+", required=True, help="overlays of the base members (fit_eos)")
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="adapter inputs of these base members (extract_adapter_inputs), in the same order")
    parser.add_argument("--invariants", required=True, help="output folder of fit_overlay invariants")
    parser.add_argument("--labels", default=str(LABELS), help="folder of the harmonic label set (labels.py)")
    parser.add_argument("--static-targets", required=True, help="folder with the targets.parquet of the static energy")
    parser.add_argument("--eos-labels", required=True, help="parquet table of the teachers' equations of state")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    device = pick_device()
    labels = LabelSet(args.labels)
    risk = load_or_build(SOURCES["cache"]).set_index("material_id")["p_dsp"]
    reference = Reference(labels, args.static_targets, args.eos_labels)
    tables = {split: calibration_rows(args, labels, reference, risk, split, device) for split in ("validation", "test")}
    teachers = teacher_tables(labels)
    settings = uq.Settings()
    calibrators, report = {}, {}
    for q, rows in tables["validation"].items():
        calibrator = uq.fit_spread_calibrator(
            rows.spread, rows.error, pressure=np.zeros(len(rows.material)),
            temperature=rows.temperature, p_dsp=rows.p_dsp, pressure_edges=(), temperature_edges=TEMPERATURE_EDGES,
            risk_edges=settings.risk_edges, min_rows=settings.min_rows)
        payload = calibrator.to_json()
        if q in teachers:
            payload["teacher"] = teachers[q]
        calibrators[f"r2scan_{q}"] = payload
        report[f"r2scan_{q}"] = {split: coverage(payload, table[q], composition_groups(
            labels.table.comp_key[table[q].material])) for split, table in tables.items()}
        log(f"r2scan_{q}: {json.dumps(report[f'r2scan_{q}'])}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibrators.json").write_text(json.dumps(calibrators, indent=1, sort_keys=True))
    (out / "uq_report.json").write_text(json.dumps({"overlays": args.overlays, "types": report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
