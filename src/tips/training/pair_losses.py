"""Losses on differences between states or structures: anharmonic targets, MD pressure pairs, polymorph pairs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from ..data import MD_ANHARMONIC_TARGET_FIELD
from ..model import QUERY_MODE_CLASSICAL, QUERY_MODE_CLASSICAL_PHYSICAL
from ..thermo import ThermoOutput
from .runtime import sum_over_ranks

# Error (eV/atom) at which the Huber loss of the anharmonic targets turns linear.
MD_ANHARMONIC_HUBER_DELTA_EV = 1.0e-3
# Logged terms of md_anharmonic_target_losses: mean Huber loss, |error|, signed error and target (eV/atom).
MD_ANHARMONIC_LOG_TERMS = ("md_anh_huber", "md_anh_l1", "md_anh_bias", "md_anh_target")


def md_anharmonic_target_rows(batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    """Labeled queries with an anharmonic target, and their targets (eV/atom).

    These are the classical physical (mode 2) queries at P = 0 with a finite MD_ANHARMONIC_TARGET_FIELD.
    """

    target = batch.get(MD_ANHARMONIC_TARGET_FIELD)
    if target is None:
        temperature = batch["query_temperature_K"]
        empty = torch.zeros(0, dtype=torch.long, device=temperature.device)
        return empty, torch.zeros(0, dtype=torch.float32, device=temperature.device)
    classical = batch["query_mode"] == QUERY_MODE_CLASSICAL_PHYSICAL
    selected = torch.isfinite(target) & classical & (batch["query_pressure_GPa"] == 0.0)
    rows = torch.nonzero(selected, as_tuple=True)[0]
    return rows, target.index_select(0, rows)


def with_md_anharmonic_companions(
    model_batch: Mapping[str, Any], batch: Mapping[str, Any], rows: Tensor
) -> dict[str, Any]:
    """Append a classical-harmonic (mode 1) query at the state of each labeled query in ``rows``."""

    return {
        **model_batch,
        "query_temperature_K": torch.cat(
            (model_batch["query_temperature_K"], batch["query_temperature_K"].index_select(0, rows))
        ),
        "query_pressure_GPa": torch.cat(
            (model_batch["query_pressure_GPa"], batch["query_pressure_GPa"].index_select(0, rows))
        ),
        "query_to_graph": torch.cat((model_batch["query_to_graph"], batch["query_to_graph"].index_select(0, rows))),
        "query_mode": torch.cat((model_batch["query_mode"], torch.full_like(rows, QUERY_MODE_CLASSICAL))),
    }


def md_anharmonic_target_losses(
    output: ThermoOutput,
    companion: ThermoOutput | None,
    rows: Tensor,
    target: Tensor,
) -> tuple[Tensor, dict[str, Tensor], int]:
    """Huber loss of the classical anharmonic free energy, its MD_ANHARMONIC_LOG_TERMS and the global count.

    The error is e = [G(mode 2) - G(mode 1)] - target, target = F_MD - F_classical-QHA (eV/atom), with G(mode 1) from
    the ``companion`` queries of ``rows`` (None without rows). With delta = MD_ANHARMONIC_HUBER_DELTA_EV, the loss is
    e^2 / (2 delta) for |e| < delta and |e| - delta / 2 beyond, averaged over the targeted states of the global batch.
    """

    gibbs = output.gibbs_residual_eV_per_atom
    if companion is not None and rows.numel():
        error = (gibbs.index_select(0, rows) - companion.gibbs_residual_eV_per_atom) - target.to(gibbs.dtype)
        absolute = error.abs()
        delta = MD_ANHARMONIC_HUBER_DELTA_EV
        huber = torch.where(absolute < delta, 0.5 * error.square() / delta, absolute - 0.5 * delta)
        local_sum = huber.sum()
        stats = torch.stack(
            (
                huber.detach().sum(),
                absolute.detach().sum(),
                error.detach().sum(),
                target.detach().to(gibbs.dtype).sum(),
            )
        ).to(torch.float64)
    else:
        local_sum = gibbs.sum() * 0.0
        stats = torch.zeros(4, dtype=torch.float64, device=gibbs.device)
    count = torch.tensor([float(rows.numel())], dtype=torch.float64, device=gibbs.device)
    reduced = torch.cat((stats, count))
    world_size = sum_over_ranks(reduced)
    values = reduced.tolist()
    global_count = round(values[4])
    if global_count == 0:
        return local_sum, {name: gibbs.new_zeros(()) for name in MD_ANHARMONIC_LOG_TERMS}, 0
    loss = local_sum * (float(world_size) / float(global_count))
    terms = {
        name: gibbs.new_tensor(value / global_count)
        for name, value in zip(MD_ANHARMONIC_LOG_TERMS, values[:4], strict=True)
    }
    return loss, terms, global_count


def md_pair_losses(
    output: ThermoOutput,
    pair_index: Tensor,
    dg: Tensor,
    v0: Tensor,
    v: Tensor,
    volume_tolerance: float,
) -> dict[str, Tensor]:
    """MD pressure pairs: L1 of dG (eV/atom) and mean relative volume error beyond the tolerance."""

    gibbs = output.gibbs_residual_eV_per_atom
    volume = output.volume_A3_per_atom
    low, high = pair_index[:, 0], pair_index[:, 1]
    dg_error = (gibbs.index_select(0, high) - gibbs.index_select(0, low)) - dg.to(gibbs.dtype)
    rel_low = (volume.index_select(0, low) / v0.to(volume.dtype) - 1.0).abs()
    rel_high = (volume.index_select(0, high) / v.to(volume.dtype) - 1.0).abs()
    excess = 0.5 * (
        torch.relu(rel_low - volume_tolerance) + torch.relu(rel_high - volume_tolerance)
    )
    return {
        "md_dg": dg_error.abs().mean(),
        "md_volume_excess": excess.mean(),
        "md_volume_relative": 0.5 * (rel_low + rel_high).mean().detach(),
    }


def md_polymorph_loss(output: ThermoOutput, pair_index: Tensor, dg: Tensor, valid: Tensor) -> Tensor:
    """Mean L1 of the partner - anchor differences of the Gibbs residual (eV/atom) at the ``valid`` shared states.

    Rows of ``pair_index`` are ``[anchor, partner]`` queries at one shared state.
    """

    gibbs = output.gibbs_residual_eV_per_atom
    anchor, partner = pair_index[:, 0], pair_index[:, 1]
    error = (gibbs.index_select(0, partner) - gibbs.index_select(0, anchor)) - dg.to(gibbs.dtype)
    absolute = torch.where(valid, error.abs(), torch.zeros_like(error))
    return absolute.sum() / valid.sum().clamp_min(1).to(error.dtype)


def qha_pair_losses(output: ThermoOutput, pair_index: Tensor, ds: Tensor, valid: Tensor) -> dict[str, Tensor]:
    """Mean L1 of the partner - anchor differences of S (eV/atom/K) at the ``valid`` shared states of the QHA pairs.

    ``qha_pair_ds_slope`` is the regression slope through the origin of the predicted on the labeled differences (NaN
    without valid states).
    """

    entropy = output.entropy_eV_per_atom_K
    zeros = torch.zeros_like(entropy.index_select(0, pair_index[:, 0]))
    target = torch.where(valid, ds.to(dtype=entropy.dtype), zeros)
    predicted = entropy.index_select(0, pair_index[:, 1]) - entropy.index_select(0, pair_index[:, 0])
    absolute = torch.where(valid, (predicted - target).abs(), torch.zeros_like(target))
    terms = {"qha_pair_ds": absolute.sum() / valid.sum().clamp_min(1).to(target.dtype)}
    with torch.no_grad():
        predicted = torch.where(valid, predicted, torch.zeros_like(predicted)).to(torch.float64)
        target = target.to(torch.float64)
        denominator = (target * target).sum()
        terms["qha_pair_ds_slope"] = torch.where(
            denominator > 0.0,
            (predicted * target).sum() / denominator.clamp_min(1.0e-300),
            torch.full_like(denominator, math.nan),
        )
    return terms
