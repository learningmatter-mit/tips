"""The correction of the bulk modulus B0 of the volume part, fitted to the teachers' equations of state.

    python -m tips.fit.level.fit_eos --base OVERLAY --inputs DIR --invariants DIR --eos-labels FILE.parquet --out DIR

The volume part compresses the base's static isotherm to the r2SCAN cell, which changes its bulk modulus by the factor
B_s(p) / B_s(0). The static curves of the teachers have the ratio B0_r2 / B0_pbe. The correction d scales B0 and the
pressure shift, B0 e^d and p e^d. V_s depends only on p / B0, so the cell stays and B becomes e^d B_s(p). The target of
each structure is d = ln(B0_r2 / B0_pbe) - ln(B_s(p) / B_s(0)). The output is OVERLAY with this correction, and fit.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import huber_loss

from tips.checkpoint import load_model_bundle, save_overlay
from tips.fit.level.fitting import (
    Rows,
    add_input_options,
    add_training_options,
    chunked,
    pick_device,
    standardized,
    structure_sum,
    train_network,
)
from tips.fit.level.labels import LabelSet, log
from tips.fit.level.overlay import (
    FIT_SETTINGS,
    extend,
    level_coefficients,
    overlay_payload,
    static_parameters,
)
from tips.fit.level.stored import Inputs
from tips.model import R2SCAN_EOS_LOG_BULK_BOUND, ThermoModel, sphere_means
from tips.thermo import ThermoCoefficients, murnaghan_volume_and_integral

TARGET_CAP = 0.4  # structures with a larger |target| are left out
TARGET_UNIT = 0.02  # of the Huber loss
RMS_CAP_MEV = 2.0  # largest residual of the energy fits, meV/atom


def eos_ratios(path: str | Path) -> pd.DataFrame:
    """ln(B0_r2 / B0_pbe) (dlnB0) and the ln ratio of the Grueneisen parameters (dlngamma) by material id. dlnB0 is NaN
    without two good fits."""

    table = pd.read_parquet(path).set_index("material_id")
    good = table.eos_ok.eq(True) & (table.rms_E_meV_r2 < RMS_CAP_MEV) & (table.rms_E_meV_pbe < RMS_CAP_MEV)
    return pd.DataFrame({"dlnB0": table.dlnB0.where(good), "dlngamma": np.log(table.gamma_log_r2 / table.gamma_log_pbe)})


def static_atoms(model: ThermoModel, level: ThermoCoefficients) -> tuple[torch.Tensor, ...]:
    """Per atom (V0, B0, V, B) of a level's static isotherm at P = 0 and at its pressure shift (float64)."""

    parameters = static_parameters(model, level._replace(equation_of_state=level.equation_of_state.double()))
    v0, b0, b1 = (v.double() for v in parameters)
    _, volume, bulk = murnaghan_volume_and_integral(v0, b0, b1, model.head.level_atom_pressure(level).double())
    return v0, b0, volume.double(), bulk.double()


def compression(model: ThermoModel, inputs: Inputs, rows: np.ndarray, device) -> np.ndarray:
    """ln(B_s(p) / B_s(0)) per structure, with the Reuss bulk modulus B_s = sum V / sum (V / B)."""

    parts = []
    for idx in chunked(len(rows), 1024):
        level = level_coefficients(model, inputs, rows[idx], device)
        v0, b0, volume, bulk = static_atoms(model, level)
        zero, cell = (structure_sum(v, level.atom_to_graph, len(idx)) / structure_sum(v / b, level.atom_to_graph,
                                                                                      len(idx))
                      for v, b in ((v0, b0), (volume, bulk)))
        parts.append(torch.log(cell / zero))
    return torch.cat(parts).cpu().numpy()


class CorrectionRows(Rows):
    """Rows with the weights w = V / B of the atoms at the level's cell. A correction d_i of each atom changes ln B of
    the structure by -ln(sum w_i exp(-d_i) / sum w_i)."""

    def __init__(self, inputs: Inputs, rows: np.ndarray, device, base: ThermoModel, **values):
        super().__init__(inputs, rows, device, **values)
        self.inputs = inputs
        parts = []
        for idx in chunked(len(rows), 1024):
            _, _, volume, bulk = static_atoms(base, level_coefficients(base, inputs, rows[idx], device))
            parts.append(volume / bulk)
        self.weight = torch.cat(parts)

    def bulk_change(self, model: ThermoModel, idx: np.ndarray) -> torch.Tensor:
        """The change of ln B per structure from the network's outputs, averaged over the cutoff spheres."""

        atoms, batch = self.batch(idx)
        overlay = model.head.r2scan
        raw = overlay.eos_network(standardized(overlay, batch.x))[:, 0]
        change = R2SCAN_EOS_LOG_BULK_BOUND * torch.tanh(raw / R2SCAN_EOS_LOG_BULK_BOUND)
        pooling = self.inputs.graphs().regions(model.config, batch.rows, batch.z, self.device)["pooling"]
        change = sphere_means(change.unsqueeze(1), pooling, FIT_SETTINGS["r2scan_local_passes"], "balanced").squeeze(1)
        weight = self.weight[atoms]
        scaled = structure_sum(weight * torch.exp(-change.double()), batch.graph, len(idx))
        return -torch.log(scaled / structure_sum(weight, batch.graph, len(idx)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="overlay with the volume part (assemble_level)")
    parser.add_argument("--eos-labels", required=True, help="parquet table of the teachers' equations of state")
    parser.add_argument("--out", required=True)
    add_input_options(parser)
    add_training_options(parser, steps=4000)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    base, _ = load_model_bundle(args.base, device="cpu", backend="torch")
    model = extend(base, "head.r2scan.eos_network.", r2scan_eos_shift=True, r2scan_eos_volume="kept").to(device).eval()
    base = base.to(device).eval()
    network = model.head.r2scan.eos_network
    inputs = Inputs(args.inputs, args.invariants)
    split = LabelSet(args.labels).table.split
    ratio = eos_ratios(args.eos_labels).dlnB0
    ratio = ratio[np.isfinite(ratio)]
    ratio = ratio[ratio.index.isin(split.index) & ratio.index.isin(inputs.index.index)]
    if args.limit:
        ratio = ratio[:args.limit]
    rows = inputs.index[ratio.index].to_numpy()
    log(f"compression by the volume part of {len(rows)} structures")
    values = ratio.to_numpy(float) - compression(base, inputs, rows, device)
    fitted = np.isfinite(values) & (np.abs(values) < TARGET_CAP)
    target = np.zeros(len(inputs.material_id))
    target[rows] = np.nan_to_num(values)
    split = split[ratio.index].to_numpy()
    train, valid, test = (CorrectionRows(inputs, rows[fitted & (split == name)], device, base, target=target)
                          for name in ("train", "validation", "test"))

    def loss_of(data, idx) -> torch.Tensor:
        return huber_loss(data.bulk_change(model, idx) / TARGET_UNIT, data.value("target", idx) / TARGET_UNIT)

    def check(data: CorrectionRows) -> tuple[float, dict]:
        with torch.no_grad():
            pred = torch.cat([data.bulk_change(model, idx) for idx in chunked(len(data))])
        truth = data.values["target"]
        return float(huber_loss(pred / TARGET_UNIT, truth / TARGET_UNIT)), {"mae": float((pred - truth).abs().mean())}

    log(f"B0 correction: train {len(train)}, validation {len(valid)}, test {len(test)}")
    best, best_step, history = train_network("eos", network, lambda idx: loss_of(train, idx), lambda: check(valid),
                                             args, rng, len(train), args.steps)
    with torch.no_grad():  # the network's second output, a change of B', is not fitted
        network[-1].weight[1].zero_()
        network[-1].bias[1].zero_()
    payload = overlay_payload(args.base)
    record = {"base": str(args.base), "eos_labels": str(args.eos_labels), "seed": args.seed, "steps": args.steps,
              "best_step": best_step, "best_validation": best,
              "structures": {"train": len(train), "validation": len(valid), "test": len(test)},
              "validation": check(valid)[1], "test": check(test)[1]}
    out = save_overlay(args.out, model.cpu().eval(), "r2scan", base_bundle=payload["base_bundle"],
                       metadata={**payload["metadata"], "bulk_modulus": record})
    (out / "fit.json").write_text(json.dumps({**record, "history": history}, indent=1))
    log(f"done: {json.dumps(record)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
