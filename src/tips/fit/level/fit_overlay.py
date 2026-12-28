"""The spectral and volume parts of the r2SCAN overlay of a frozen base member, fitted to the teachers' harmonic labels.

    python -m tips.fit.level.fit_overlay invariants --member RUN --inputs DIR --out DIR
    python -m tips.fit.level.fit_overlay fit --member RUN --inputs DIR --invariants DIR --out DIR

``invariants`` computes the UMA invariants that the overlay's networks read, which all base members can share. ``fit``
writes the overlay and fit.json. It fits first the volume part, whose pressure p takes the base's static isotherm to the
r2SCAN cell, ln(V_s(p) / V_s(0)) = ln(V_r2 / V_PBE). The spectral part scales the spectrum by exp(d). It is fitted to
the entropy and zero-point energy at the pressure p* that reaches the labeled volume, against the base at P = 0. Then d
is the change at fixed volume, and the Grueneisen parameters give the part of the cell.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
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
from tips.fit.level.labels import EV_TO_J, VOLUME_CAP, LabelSet, log, within
from tips.fit.level.overlay import FIT_SETTINGS, extend, overlay_coefficients, static_parameters
from tips.fit.level.stored import Inputs, build_invariants
from tips.model import ThermoModel, scaled_spectrum_columns, spectral_log_scale
from tips.thermo import ThermoCoefficients, murnaghan_volume_and_integral

T_FIT = (10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 800.0, 1200.0, 2000.0, 4000.0)


# --------------------------------------------------------------------------------- the base's isotherm and spectrum
def log_volume(isotherm, graph: torch.Tensor, n: int, atom_pressure: torch.Tensor) -> torch.Tensor:
    """ln(V_s / V_s(0)) per structure, each atom of the ``isotherm`` (V0, B0, B') at its own pressure."""

    v0, b0, b1 = isotherm
    volume = murnaghan_volume_and_integral(v0, b0, b1, atom_pressure)[1]
    return torch.log(structure_sum(volume, graph, n) / structure_sum(v0.to(volume.dtype), graph, n))


def cell_pressure(isotherm, graph: torch.Tensor, n: int, target: torch.Tensor, iterations: int = 80):
    """The pressure per structure where ln(V_s / V_s(0)) = ``target`` (bisection, float64), and whether it lies inside
    the bracket [-0.45 min B0 / B', 60 GPa]."""

    isotherm = tuple(v.double() for v in isotherm)
    softest = isotherm[1] / isotherm[2]
    low = -0.45 * softest.new_full((n,), math.inf).scatter_reduce(0, graph, softest, reduce="amin")
    high = torch.full_like(low, 60.0)

    def reached(pressure):
        return log_volume(isotherm, graph, n, pressure.index_select(0, graph))

    inside = (reached(high) <= target) & (reached(low) >= target)
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        larger = reached(middle) > target  # more pressure needed
        low, high = torch.where(larger, middle, low), torch.where(larger, high, middle)
    return 0.5 * (low + high), inside


def spectrum(model: ThermoModel, coefficients: ThermoCoefficients, pressure: torch.Tensor):
    """(S [structures, T_FIT] in J/(K mol-atom), zero-point energy in meV/atom) of the harmonic spectrum at the static
    volume of each structure's ``pressure``."""

    structures = torch.arange(len(pressure), device=pressure.device)
    moments = model.head.spectral_moments(coefficients, pressure, structures, T_FIT)
    return moments.entropy_eV_per_atom_K * EV_TO_J, 1.5 * moments.mean_energy_eV * 1000.0


# --------------------------------------------------------------------------------------------------------- the parts
def fit_volume(model: ThermoModel, inputs: Inputs, sets: dict[str, Rows], args, rng) -> tuple[dict, list]:
    """Fit the pressure network to the ``dlnV`` of the training set."""

    train, valid = sets["train"], sets["validation"]
    for data in sets.values():
        data.isotherm = static_parameters(model, data.stored.coefficients())
    log(f"volume part: train {len(train)}, validation {len(valid)}")

    def predict(data, idx):  # ln(V_s(p) / V_s(0))
        atoms, batch = data.batch(idx)
        level = model.head.level_coefficients(overlay_coefficients(model, inputs, batch), "r2scan")
        pressure = model.head.level_atom_pressure(level)
        return log_volume([v[atoms] for v in data.isotherm], batch.graph, len(idx), pressure).double()

    def step(idx):
        return huber_loss(100.0 * predict(train, idx), 100.0 * train.value("dlnV", idx), delta=1.0)

    def validate():
        with torch.no_grad():
            error = torch.cat([100.0 * (predict(valid, idx) - valid.value("dlnV", idx)).cpu()
                               for idx in chunked(len(valid))])
        return (float(huber_loss(error, torch.zeros_like(error), delta=1.0)),
                {"validation_mae_lnV_percent": float(error.abs().mean())})

    best, best_step, history = train_network("volume", model.head.r2scan.pressure_network, step, validate, args, rng,
                                             len(train), args.volume_steps)
    return {"train": len(train), "validation": len(valid), "steps": args.volume_steps, "best_step": best_step,
            "best_validation": best}, history


def set_pressures(model: ThermoModel, data: Rows) -> None:
    """The pressure p* of each structure (``data.pressure``) and whether it lies ``inside`` the bracket."""

    parts = []
    with torch.no_grad():
        for idx in chunked(len(data)):
            _, batch = data.batch(idx)
            parts.append(cell_pressure(static_parameters(model, batch.coefficients()), batch.graph, len(idx),
                                       data.value("dlnV", idx)))
    data.pressure, data.inside = (torch.cat(values) for values in zip(*parts, strict=True))


def fit_spectrum(model: ThermoModel, sets: dict[str, Rows], args, rng) -> tuple[dict, list]:
    """Fit the spectral network to ``dS`` (Huber, 1 J/(K mol-atom)) and ``dZPE`` (Huber, 1 meV/atom, weight 0.5)."""

    train, valid, overlay = sets["train"], sets["validation"], model.head.r2scan
    for data in sets.values():
        with torch.no_grad():
            parts = [spectrum(model, data.batch(idx)[1].coefficients(), torch.zeros(len(idx), device=data.device))
                     for idx in chunked(len(data))]
        data.base = [torch.cat(values) for values in zip(*parts, strict=True)]
    log(f"spectral part: train {len(train)}, validation {len(valid)}")

    def loss_of(data, idx):
        """The loss of the members ``idx`` and their predicted dS(T)."""

        _, batch = data.batch(idx)
        ids = torch.as_tensor(idx, device=data.device)
        log_scale = spectral_log_scale(overlay.network(standardized(overlay, batch.x))[:, 0])
        scaled = batch._replace(zero=scaled_spectrum_columns(batch.zero, log_scale)).coefficients()
        entropy, zero_point = spectrum(model, scaled, data.pressure[ids].float())
        ds = entropy - data.base[0][ids]
        return (huber_loss(ds, data.values["dS"][ids], delta=1.0)
                + 0.5 * huber_loss(zero_point - data.base[1][ids], data.values["dZPE"][ids], delta=1.0)), ds

    def validate():
        k300 = T_FIT.index(300.0)
        total, errors = 0.0, []
        with torch.no_grad():
            for idx in chunked(len(valid)):
                loss, ds = loss_of(valid, idx)
                total += float(loss) * len(idx)
                errors.append((ds[:, k300] - valid.value("dS", idx)[:, k300]).abs().cpu())
        return total / len(valid), {"validation_mae_dS300": float(torch.cat(errors).mean())}

    best, best_step, history = train_network("spectrum", overlay.network, lambda idx: loss_of(train, idx)[0], validate,
                                             args, rng, len(train), args.steps)
    return {"train": len(train), "validation": len(valid), "steps": args.steps, "best_step": best_step,
            "best_validation": best}, history


def set_standardization(overlay, inputs: Inputs, train: np.ndarray, rng: np.random.Generator) -> None:
    """The invariants' mean and standard deviation (at least 1e-3) over the atoms of at most 20,000 train structures."""

    sample = np.sort(rng.choice(train, size=min(20000, len(train)), replace=False))
    total = square = 0.0
    atoms = 0
    for lo in range(0, len(sample), 2000):
        x = torch.from_numpy(inputs.invariant_rows(inputs.atoms(sample[lo:lo + 2000])).astype(np.float64))
        total = total + x.sum(0)
        square = square + (x * x).sum(0)
        atoms += x.shape[0]
    mean = total / atoms
    std = (square / atoms - mean * mean).clamp_min(0.0).sqrt().clamp_min(1.0e-3)
    with torch.no_grad():
        overlay.uma_mean.copy_(mean.float())
        overlay.uma_std.copy_(std.float())


def fit(args) -> int:
    """Write the overlay and fit.json (losses and history) to --out."""

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    base, _ = load_model_bundle(args.member, device=device, backend="torch")
    model = extend(base, "head.r2scan.", **FIT_SETTINGS).to(device).eval()
    inputs = Inputs(args.inputs, args.invariants)
    labels = LabelSet(args.labels, inputs.material_id)
    targets, offsets = labels.targets(T_FIT)
    log(f"composition level of pet-omatpes-l: {json.dumps(offsets)}")
    split = labels.table.split.to_numpy(object).copy()
    if args.limit:
        split[args.limit:] = None
    set_standardization(model.head.r2scan, inputs, np.flatnonzero(split == "train"), rng)

    def rows(good: np.ndarray, name: str) -> Rows:
        chosen = np.flatnonzero(good & (split == name))
        return Rows(inputs, chosen, device, **{key: targets[key] for key in ("dS", "dZPE", "dlnV")})

    good = labels.volume_rows() & within(targets["dlnV"], VOLUME_CAP)
    volume, volume_history = fit_volume(model, inputs, {s: rows(good, s) for s in ("train", "validation")}, args, rng)
    good = labels.spectral_rows() & np.isfinite(targets["dS"]).all(axis=1)
    good &= np.isfinite(targets["dZPE"]) & np.isfinite(targets["dlnV"])
    sets, outside = {}, {}
    for name in ("train", "validation"):
        data = rows(good, name)
        set_pressures(model, data)
        inside = data.inside.cpu().numpy()
        outside[name] = int((~inside).sum())
        good[data.rows[~inside]] = False
        sets[name] = rows(good, name)
        set_pressures(model, sets[name])
    log(f"structures left out because p* is outside the bracket: {outside}")
    spectral, spectral_history = fit_spectrum(model, sets, args, rng)
    record = {"member": Path(args.member).name, "seed": args.seed, "labels": str(labels.root),
              "composition_level": {"teacher": "pet-omatpes-l", **offsets}, "volume": volume,
              "spectrum": {**spectral, "left_out": outside}}
    out = save_overlay(args.out, model.cpu().eval(), "r2scan", base_bundle=args.member, metadata=record)
    history = {"volume": volume_history, "spectrum": spectral_history}
    (out / "fit.json").write_text(json.dumps({**record, "history": history}, indent=1))
    log(f"done: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("invariants", help="the UMA invariants of the cache's atoms")
    q.add_argument("--member", required=True, help="base member whose config defines them")
    q.add_argument("--inputs", required=True, help="adapter inputs of this member (extract_adapter_inputs)")
    q.add_argument("--out", required=True)
    q.add_argument("--tasks", type=lambda v: [int(t) for t in v.split(",")], default=None,
                   help="comma-separated numbers of the input files (default all)")
    q = sub.add_parser("fit", help="the spectral and volume parts")
    q.add_argument("--member", required=True, help="training run of the base member")
    q.add_argument("--out", required=True)
    add_input_options(q)
    add_training_options(q, steps=6000)
    q.add_argument("--volume-steps", type=int, default=6000, help="steps of the volume part")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"invariants": build_invariants, "fit": fit}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
