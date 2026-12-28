"""Penalties without labels: physical bounds at sampled states, and priors on the model coefficients."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..model import QUERY_MODE_CLASSICAL_PHYSICAL
from ..thermo import BOLTZMANN_EV_PER_K, ResponseDiagnostics, ThermoOutput
from .config import ExperimentConfig, TrainingConfig

PHYSICS_TEMPERATURE_RANGE_K = (5.0, 4000.0)
# Pressure scale of the (dV/dP)+ term of mechanical_penalty.
MECHANICAL_PENALTY_PRESSURE_GPa = 10.0
# States of the cold compressed queries.
COLD_TEMPERATURE_K = 5.0
COLD_PRESSURE_RANGE_GPa = (10.0, 40.0)


def physics_queries(
    n_graphs: int,
    per_graph: int,
    max_pressure_GPa: float,
    *,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Unlabeled ``(T, P, graph)`` queries, log-uniform in T and uniform in P."""

    low, high = (math.log(value) for value in PHYSICS_TEMPERATURE_RANGE_K)
    uniform = torch.rand(n_graphs * per_graph, 2, generator=generator, device=device)
    graph = torch.arange(n_graphs, device=device).repeat_interleave(per_graph)
    return torch.exp(low + (high - low) * uniform[:, 0]), max_pressure_GPa * uniform[:, 1], graph


def physics_penalty(
    output: ThermoOutput,
    loss_weights: Mapping[str, float],
    weight: float,
    cp_ceiling_kB: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Penalty on S < 0, C_P < 0 and C_P above a ceiling, in the units of the S and C_P losses."""

    entropy = output.entropy_eV_per_atom_K
    heat_capacity = output.heat_capacity_cp_eV_per_atom_K
    ceiling = cp_ceiling_kB * BOLTZMANN_EV_PER_K
    terms = {
        "physics_negative_entropy": torch.relu(-entropy).mean(),
        "physics_negative_cp": torch.relu(-heat_capacity).mean(),
        "physics_excess_cp": torch.relu(heat_capacity - ceiling).mean(),
    }
    total = weight * (
        float(loss_weights["entropy_eV_per_atom_K"]) * terms["physics_negative_entropy"]
        + float(loss_weights["heat_capacity_cp_eV_per_atom_K"])
        * (terms["physics_negative_cp"] + terms["physics_excess_cp"])
    )
    return total, terms


def classical_cp_penalty(
    output: ThermoOutput,
    loss_weights: Mapping[str, float],
    weight: float,
    cp_ceiling_kB: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Penalty on C_P < 0 and C_P above a ceiling, for classical statistics, where S < 0 is physical."""

    heat_capacity = output.heat_capacity_cp_eV_per_atom_K
    ceiling = cp_ceiling_kB * BOLTZMANN_EV_PER_K
    terms = {
        "physics_classical_negative_cp": torch.relu(-heat_capacity).mean(),
        "physics_classical_excess_cp": torch.relu(heat_capacity - ceiling).mean(),
        "physics_classical_negative_cp_rate": (heat_capacity < 0.0).to(heat_capacity.dtype).mean().detach(),
    }
    total = weight * float(loss_weights["heat_capacity_cp_eV_per_atom_K"]) * (
        terms["physics_classical_negative_cp"] + terms["physics_classical_excess_cp"]
    )
    return total, terms


def mechanical_penalty(
    output: ThermoOutput,
    diagnostics: ResponseDiagnostics,
    loss_weights: Mapping[str, float],
    weight: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Penalty on mechanically unstable states: mean of (dV/dP)+ x 10 GPa + (-V)+ in A^3/atom, with the raw dV/dP.

    The logged rates count the states with dV/dP >= 0 or V <= 0, and those without a minimum of the EOS.
    """

    volume = output.volume_A3_per_atom
    compliance = diagnostics.volume_pressure_derivative_A3_per_GPa
    terms = {
        "physics_positive_compliance": torch.relu(compliance).mean() * MECHANICAL_PENALTY_PRESSURE_GPa,
        "physics_negative_volume": torch.relu(-volume).mean(),
        "physics_unstable_rate": ((compliance >= 0.0) | (volume <= 0.0)).to(volume.dtype).mean().detach(),
    }
    if diagnostics.no_minimum is not None:
        terms["physics_no_minimum_rate"] = diagnostics.no_minimum.to(volume.dtype).mean().detach()
    total = weight * float(loss_weights["volume_A3_per_atom"]) * (
        terms["physics_positive_compliance"] + terms["physics_negative_volume"]
    )
    return total, terms


def _query_modes(training: TrainingConfig, graph: Tensor) -> Tensor:
    """TrainingConfig.physics_query_modes, given round-robin to the queries."""

    modes = torch.as_tensor(training.physics_query_modes, dtype=torch.long, device=graph.device)
    return modes[torch.arange(graph.shape[0], device=graph.device) % modes.shape[0]]


def unlabeled_queries(
    training: TrainingConfig, batch: Mapping[str, Any], generator: torch.Generator
) -> list[tuple[Tensor, Tensor, Tensor, Tensor, bool]]:
    """Parts ``(T, P, graph, mode, classical)`` of the physics, cold compressed and classical (mode 2) queries."""

    device = generator.device
    n_graphs = int(batch["node_to_graph"].max().item()) + 1
    parts: list[tuple[Tensor, Tensor, Tensor, Tensor, bool]] = []
    count = training.physics_queries_per_structure
    if count and training.physics_penalty_weight > 0.0:
        temperature, pressure, graph = physics_queries(
            n_graphs, count, training.physics_max_pressure_GPa, device=device, generator=generator
        )
        parts.append((temperature, pressure, graph, _query_modes(training, graph), False))
    count = training.physics_cold_queries_per_structure
    if count:
        graph = torch.arange(n_graphs, device=device).repeat_interleave(count)
        low, high = COLD_PRESSURE_RANGE_GPa
        pressure = low + (high - low) * torch.rand(graph.shape[0], generator=generator, device=device)
        temperature = torch.full_like(pressure, COLD_TEMPERATURE_K)
        parts.append((temperature, pressure, graph, _query_modes(training, graph), False))
    count = training.physics_classical_queries_per_structure
    if count:
        graph = torch.arange(n_graphs, device=device).repeat_interleave(count)
        uniform = torch.rand(graph.shape[0], 2, generator=generator, device=device)
        low, high = training.physics_classical_temperature_range_K
        factor = training.physics_classical_temperature_melting_factor
        if factor > 0.0:
            # Upper temperature: factor x melting point within [low, high], or high without a melting point.
            melting = batch["melting_point_K"].to(dtype=uniform.dtype)
            known = torch.isfinite(melting) & (melting > 0.0)
            upper = torch.where(known, factor * melting, torch.full_like(melting, high)).clamp(low, high)
            temperature = low + (upper.index_select(0, graph) - low) * uniform[:, 0]
        else:
            temperature = low + (high - low) * uniform[:, 0]
        pressure = training.physics_max_pressure_GPa * uniform[:, 1]
        parts.append((temperature, pressure, graph, torch.full_like(graph, QUERY_MODE_CLASSICAL_PHYSICAL), True))
    return parts


def unlabeled_penalties(
    output: ThermoOutput,
    diagnostics: ResponseDiagnostics,
    classical: Tensor,
    config: ExperimentConfig,
    physics_weight: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Penalties of the unlabeled queries: classical_cp_penalty on those that ``classical`` flags, physics_penalty on
    the others, and mechanical_penalty on all.
    """

    training = config.training
    total = output.gibbs_residual_eV_per_atom.new_zeros(())
    terms: dict[str, Tensor] = {}
    for penalty, flags in ((physics_penalty, ~classical), (classical_cp_penalty, classical)):
        rows = torch.nonzero(flags, as_tuple=True)[0]
        if rows.numel():
            states = ThermoOutput(*(value.index_select(0, rows) for value in output))
            loss, values = penalty(states, config.loss_weights, physics_weight, training.physics_cp_ceiling_kB)
            total = total + loss
            terms.update(values)
    loss, values = mechanical_penalty(output, diagnostics, config.loss_weights, training.physics_mechanical_weight)
    if training.physics_mechanical_weight > 0.0:
        total = total + loss
    terms.update((name, value.detach()) for name, value in values.items())
    return total, terms


def anharmonic_cubic_ridge(raw_cubic: Tensor, bound_eV: float) -> dict[str, Tensor]:
    """Mean over atoms of a3^2 (eV^2) and of |a3|, with a3 = B tanh(c / B) the bounded cubic coefficient."""

    bound = float(bound_eV)
    cubic = bound * torch.tanh(raw_cubic / bound)
    return {
        "anharmonic_cubic_l2": cubic.square().mean(),
        "anharmonic_cubic_abs": cubic.abs().mean().detach(),
    }


def _structure_means(atom_to_graph: Tensor, *values: Tensor, n_graphs: int | None = None) -> tuple[Tensor, ...]:
    """Mean of each per-atom tensor over the atoms of every structure (0 for a structure without atoms)."""

    first = values[0]
    graphs = atom_to_graph.to(device=first.device)
    if n_graphs is None:
        n_graphs = int(graphs.max().item()) + 1
    counts = first.new_zeros(n_graphs).index_add_(0, graphs, torch.ones_like(first)).clamp_min(1.0)
    return tuple(value.new_zeros(n_graphs).index_add_(0, graphs, value) / counts for value in values)


def anharmonic_volume_exponent_terms(exponent: Tensor, atom_to_graph: Tensor, prior: float) -> dict[str, Tensor]:
    """Mean over structures of the mean over their atoms of (k - prior)^2, k the anharmonic volume exponent.

    Logged: mean and standard deviation over structures of the mean exponent.
    """

    deviation, structure = _structure_means(atom_to_graph, (exponent - float(prior)).square(), exponent)
    detached = structure.detach()
    return {
        "anharmonic_volume_exponent_l2": deviation.mean(),
        "anharmonic_volume_exponent_mean": detached.mean(),
        "anharmonic_volume_exponent_std": detached.std(unbiased=False),
    }


def instability_targets(
    minimum_frequency_THz: Tensor, stable_THz: float, unstable_THz: float
) -> Tensor:
    """Gate targets from the minimum harmonic frequency f: 0 for f >= -stable, 1 for f <= -unstable, and
    ln(-f / stable) / ln(unstable / stable) between (NaN for an unknown frequency).
    """

    frequency = minimum_frequency_THz.to(torch.float32)
    depth = (-frequency).clamp_min(float(stable_THz))
    target = (torch.log(depth / float(stable_THz)) / math.log(unstable_THz / stable_THz)).clamp(
        0.0, 1.0
    )
    return torch.where(torch.isfinite(frequency), target, torch.full_like(target, math.nan))


def instability_gate_terms(
    logit: Tensor, target: Tensor, offset: Tensor, atom_to_graph: Tensor
) -> dict[str, Tensor]:
    """Mean binary cross-entropy of the structure gate logits over the structures with a finite target.

    Logged: the mean gate of the structures with target >= 1/2 (unstable) and < 1/2 (stable), and their mean structure
    offsets, from the per-atom ``offset`` a0 (eV).
    """

    target = target.to(device=logit.device, dtype=logit.dtype)
    labeled = torch.isfinite(target)
    safe = torch.where(labeled, target, torch.zeros_like(target))
    losses = F.binary_cross_entropy_with_logits(logit, safe, reduction="none")
    count = labeled.sum().clamp_min(1).to(logit.dtype)
    masked = torch.where(labeled, losses, torch.zeros_like(losses))
    terms = {"instability_gate_bce": masked.sum() / count}
    gate = torch.sigmoid(logit.detach())
    unstable = labeled & (safe >= 0.5)
    stable = labeled & (safe < 0.5)

    def group_mean(values: Tensor, selected: Tensor) -> Tensor:
        chosen = torch.where(selected, values, torch.zeros_like(values))
        return chosen.sum() / selected.sum().clamp_min(1).to(values.dtype)

    terms["instability_gate_unstable"] = group_mean(gate, unstable)
    terms["instability_gate_stable"] = group_mean(gate, stable)
    terms["instability_unstable_fraction"] = unstable.sum().to(gate.dtype) / count
    (structure,) = _structure_means(atom_to_graph, offset.detach(), n_graphs=logit.shape[0])
    terms["instability_offset_unstable"] = group_mean(structure, unstable)
    terms["instability_offset_stable"] = group_mean(structure, stable)
    return terms
