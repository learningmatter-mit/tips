"""Label losses: thermodynamic fields, static nodes and spectral nodes.

Each term is a sum over the entries of this rank times world_size / (global number of entries), so that DDP's average
of the gradients is the gradient of the mean over the global batch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from ..data import CACHE_LABEL_FIELDS
from ..model import (
    QUERY_MODE_CLASSICAL,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_QUANTUM,
    QUERY_MODE_QUANTUM_PHYSICAL,
)
from ..thermo import SpectralMoments, StaticIsotherm, ThermoOutput
from .config import TrainingConfig
from .runtime import sum_over_ranks


def _globally_normalized(
    local_sums: Tensor, local_count: Tensor, weights: Sequence[float], names: Sequence[str]
) -> tuple[Tensor, dict[str, Tensor], int]:
    """Weighted total of per-term sums over the global count, the global mean of each term, and the count."""

    count_tensor = local_count.reshape(1).clone()
    reported_sums = local_sums.detach().to(torch.float64)
    world_size = sum_over_ranks(count_tensor, reported_sums)
    global_count = int(count_tensor.item())
    scale = float(world_size) / float(max(global_count, 1))
    total = local_sums.sum() * 0.0
    reported: dict[str, Tensor] = {}
    for index, (name, weight) in enumerate(zip(names, weights, strict=True)):
        total = total + local_sums[index] * scale * float(weight)
        reported[name] = (reported_sums[index] / max(global_count, 1)).to(local_sums.dtype)
    return total, reported, global_count


# Logged name (also the label column of the batch), StaticIsotherm field and TrainingConfig weight.
STATIC_NODE_TERMS = (
    ("static_node_enthalpy_eV_per_atom", "enthalpy_eV_per_atom", "static_node_enthalpy_weight"),
    ("static_node_volume_A3_per_atom", "volume_A3_per_atom", "static_node_volume_weight"),
)
# Logged name and TrainingConfig weight.
SPECTRAL_NODE_TERMS = (
    ("spectral_node_log", "spectral_node_log_weight"),
    ("spectral_node_mean", "spectral_node_mean_weight"),
    ("spectral_node_square", "spectral_node_square_weight"),
    ("spectral_node_entropy", "spectral_node_entropy_weight"),
)


def _spectral_values(moments: SpectralMoments) -> list[Tensor]:
    """Predicted <ln hw>, ln<hw>, ln<(hw)^2> / 2 and entropy (eV/atom/K) of each node."""

    return [
        moments.log_energy,
        torch.log(moments.mean_energy_eV.clamp_min(1.0e-12)),
        0.5 * torch.log(moments.square_energy_eV2.clamp_min(1.0e-24)),
        moments.entropy_eV_per_atom_K,
    ]


def _spectral_labels(batch: Mapping[str, Tensor], dtype: torch.dtype) -> list[Tensor]:
    """Labels of the quantities of _spectral_values."""

    def label(name: str) -> Tensor:
        return batch[name].to(dtype=dtype)

    return [
        label("spectral_node_log_energy"),
        torch.log(label("spectral_node_mean_energy_eV").clamp_min(1.0e-12)),
        0.5 * torch.log(label("spectral_node_square_energy_eV2").clamp_min(1.0e-24)),
        label("spectral_node_entropy_eV_per_atom_K"),
    ]


def _absolute_errors(predicted: list[Tensor], labels: list[Tensor]) -> Tensor:
    """Absolute errors ``[rows, terms]``, the entropy averaged over its temperatures."""

    columns = []
    for value, label in zip(predicted, labels, strict=True):
        error = (value - label).abs()
        columns.append(error.mean(dim=1) if error.ndim == 2 else error)
    return torch.stack(columns, dim=1)


def spectral_node_l1_losses(
    moments: SpectralMoments,
    batch: Mapping[str, Tensor],
    training: TrainingConfig,
) -> tuple[Tensor, dict[str, Tensor], int]:
    """Spectral-node L1 terms, averaged over the nodes of each structure and then over the structures.

    Only the nodes of anchor draws count.
    """

    node_to_graph = batch["spectral_node_to_graph"]
    anchor = batch["spectral_node_anchor"].to(device=node_to_graph.device, dtype=torch.bool)
    errors = _absolute_errors(
        _spectral_values(moments), _spectral_labels(batch, moments.log_energy.dtype)
    )
    n_graphs = int(batch["node_to_graph"].max().item()) + 1 if node_to_graph.numel() else 1
    counts = errors.new_zeros(n_graphs)
    counts.index_add_(0, node_to_graph, anchor.to(errors.dtype))
    share = torch.where(
        anchor,
        1.0 / counts.clamp_min(1.0).index_select(0, node_to_graph),
        torch.zeros_like(counts.index_select(0, node_to_graph)),
    )
    local_sums = (errors * share.unsqueeze(1)).sum(dim=0)
    names = [name for name, _ in SPECTRAL_NODE_TERMS]
    weights = [float(getattr(training, weight)) for _, weight in SPECTRAL_NODE_TERMS]
    return _globally_normalized(local_sums, (counts > 0).sum(), weights, names)


def spectral_pair_l1_losses(
    moments: SpectralMoments,
    batch: Mapping[str, Tensor],
    training: TrainingConfig,
) -> tuple[Tensor, dict[str, Tensor], int]:
    """L1 of the partner - anchor differences of the spectral quantities, over the QHA pairs of the batch.

    ``spectral_pair_node_index`` holds the center nodes of anchor and partner. The weight of a term is its
    spectral_node_*_weight times spectral_pair_weight.
    """

    pairs = batch["spectral_pair_node_index"].to(device=moments.log_energy.device)
    anchor, partner = pairs[:, 0], pairs[:, 1]

    def contrast(values: list[Tensor]) -> list[Tensor]:
        return [value.index_select(0, partner) - value.index_select(0, anchor) for value in values]

    errors = _absolute_errors(
        contrast(_spectral_values(moments)),
        contrast(_spectral_labels(batch, moments.log_energy.dtype)),
    )
    local_sums = errors.sum(dim=0)
    names = [name.replace("spectral_node", "spectral_pair") for name, _ in SPECTRAL_NODE_TERMS]
    weights = [
        float(getattr(training, weight)) * float(training.spectral_pair_weight)
        for _, weight in SPECTRAL_NODE_TERMS
    ]
    local_count = torch.as_tensor(int(pairs.shape[0]), device=pairs.device)
    return _globally_normalized(local_sums, local_count, weights, names)


def static_node_l1_losses(
    static: StaticIsotherm,
    batch: Mapping[str, Tensor],
    training: TrainingConfig,
) -> tuple[Tensor, dict[str, Tensor], int]:
    """L1 of H (eV/atom) and V (A^3/atom), averaged over the nodes of each structure and then over the structures."""

    node_to_graph = batch["static_node_to_graph"]
    n_graphs = int(batch["node_to_graph"].max().item()) + 1 if node_to_graph.numel() else 0
    counts = torch.zeros(
        max(n_graphs, 1), dtype=static.volume_A3_per_atom.dtype, device=node_to_graph.device
    )
    counts.index_add_(0, node_to_graph, torch.ones_like(node_to_graph, dtype=counts.dtype))
    share = 1.0 / counts.clamp_min(1.0).index_select(0, node_to_graph)
    sums = []
    for name, field_name, _ in STATIC_NODE_TERMS:
        error = getattr(static, field_name) - batch[name].to(dtype=share.dtype)
        sums.append((error.abs() * share).sum())
    names = [name for name, _, _ in STATIC_NODE_TERMS]
    weights = [float(getattr(training, weight)) for _, _, weight in STATIC_NODE_TERMS]
    return _globally_normalized(torch.stack(sums), (counts > 0).sum(), weights, names)


VOLUME_INDEX = CACHE_LABEL_FIELDS.index("volume_A3_per_atom")
BULK_MODULUS_INDEX = CACHE_LABEL_FIELDS.index("bulk_modulus_GPa")
EXPANSION_INDEX = CACHE_LABEL_FIELDS.index("thermal_expansion_1_per_K")


def physical_response_mask(
    predictions: Tensor,
    targets: Tensor,
    mask: Tensor,
    bulk_modulus_max_GPa: float,
) -> Tensor:
    """Drop the bulk-modulus and expansion entries of ``mask`` where the labels or the predicted state break down.

    That is where the labeled bulk modulus is not in (0, bulk_modulus_max_GPa], and where the predicted volume is not
    positive, the pole of (dV/dT) / V.
    """

    label = targets[:, BULK_MODULUS_INDEX]
    outside = (label <= 0.0) | (label > bulk_modulus_max_GPa)
    breakdown = mask[:, BULK_MODULUS_INDEX] & outside
    collapsed = predictions[:, VOLUME_INDEX] <= 0.0
    responses = torch.zeros_like(mask)
    responses[:, BULK_MODULUS_INDEX] = True
    responses[:, EXPANSION_INDEX] = True
    return mask & ~((breakdown | collapsed).unsqueeze(1) & responses)


def bounded_bulk_modulus_error(
    prediction: Tensor, target: Tensor, mask: Tensor, bulk_modulus_max_GPa: float
) -> Tensor:
    """Sum over ``mask`` of |B - B_label|, continued linearly in 1/B above B_max.

    Above the bound the error is (B_max - B_label) + B_max (1 - B_max / B), with equal value and slope at the bound.
    Its slope in 1/B = -(dV/dP) / V is constant, so the gradient stays bounded at the pole of B (dV/dP -> 0). Labels
    must not exceed the bound (physical_response_mask).
    """

    maximum = float(bulk_modulus_max_GPa)
    label = torch.where(mask, target, torch.zeros_like(target))
    difference = torch.where(mask, prediction - label, torch.zeros_like(prediction))
    excess = mask & (prediction > maximum)
    stiff = torch.where(excess, prediction, torch.full_like(prediction, maximum))
    continued = (maximum - label) + maximum * (1.0 - maximum / stiff)
    return torch.where(excess, continued, difference.abs()).sum()


def masked_l1_losses(
    output: ThermoOutput,
    targets: Tensor,
    target_valid: Tensor,
    loss_weights: Mapping[str, float],
    bulk_modulus_max_GPa: float | None = None,
) -> tuple[Tensor, dict[str, Tensor], dict[str, int]]:
    """Weighted total, mean absolute errors and global counts of the fields, each normalized by its own count.

    With ``bulk_modulus_max_GPa``, physical_response_mask selects the entries and bounded_bulk_modulus_error is the loss
    of the bulk modulus.
    """

    if targets.ndim != 2 or targets.shape[1] != len(CACHE_LABEL_FIELDS):
        raise ValueError(f"targets must have shape [queries, {len(CACHE_LABEL_FIELDS)}].")
    expected_shape = (targets.shape[0], len(CACHE_LABEL_FIELDS))
    if target_valid.shape != expected_shape:
        raise ValueError(f"target_valid must have shape {expected_shape}.")
    if target_valid.dtype != torch.bool:
        raise ValueError("target_valid must use torch.bool.")

    # Unlabeled entries become exact zeros, and one host synchronization reads all counts and finiteness checks.
    predictions = torch.stack([getattr(output, name) for name in CACHE_LABEL_FIELDS], dim=1)
    target = targets.to(dtype=predictions.dtype)
    mask = target_valid & torch.isfinite(target)
    if bulk_modulus_max_GPa is not None:
        mask = physical_response_mask(predictions, target, mask, bulk_modulus_max_GPa)
    error = torch.where(mask, predictions - target, torch.zeros_like(predictions))
    local_metrics = error.abs().sum(dim=0)
    local_counts = mask.sum(dim=0)
    nonfinite = (mask & ~torch.isfinite(predictions)).any(dim=0)
    count_tensor = local_counts.clone()
    metric_sums = local_metrics.detach().to(torch.float64)
    world_size = sum_over_ranks(count_tensor, metric_sums)
    flags = torch.cat((nonfinite.long(), local_counts, count_tensor)).tolist()
    fields = len(CACHE_LABEL_FIELDS)
    for index, name in enumerate(CACHE_LABEL_FIELDS):
        if flags[index]:
            raise FloatingPointError(f"Model emitted non-finite values for {name}.")
    local_sums: list[Tensor] = []
    for index, name in enumerate(CACHE_LABEL_FIELDS):
        if flags[fields + index] == 0:
            local_sums.append(getattr(output, name).sum() * 0.0)
        elif bulk_modulus_max_GPa is not None and index == BULK_MODULUS_INDEX:
            local_sums.append(
                bounded_bulk_modulus_error(
                    predictions[:, index], target[:, index], mask[:, index], bulk_modulus_max_GPa
                )
            )
        else:
            local_sums.append(local_metrics[index])

    total = getattr(output, CACHE_LABEL_FIELDS[0]).sum() * 0.0
    losses: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    for index, (name, local_sum) in enumerate(zip(CACHE_LABEL_FIELDS, local_sums, strict=True)):
        global_count = int(flags[2 * fields + index])
        if global_count == 0:
            term = local_sum
            reported = metric_sums[index].to(dtype=local_sum.dtype) * 0.0
        else:
            term = local_sum * (float(world_size) / float(global_count))
            reported = (metric_sums[index] / float(global_count)).to(dtype=local_sum.dtype)
        total = total + term * float(loss_weights[name])
        losses[name] = reported
        counts[name] = global_count
    return total, losses, counts


# Label groups by query mode: log prefix, modes and TrainingConfig weight.
MODE_LOSS_GROUPS = (
    ("classical_", (QUERY_MODE_CLASSICAL,), "classical_loss_weight"),
    ("md_state_", (QUERY_MODE_CLASSICAL_PHYSICAL, QUERY_MODE_QUANTUM_PHYSICAL), "md_state_loss_weight"),
)


def mode_masked_l1_losses(
    output: ThermoOutput,
    targets: Tensor,
    target_valid: Tensor,
    query_mode: Tensor,
    loss_weights: Mapping[str, float],
    training: TrainingConfig,
    quantum_weight: float | None = None,
) -> tuple[Tensor, dict[str, Tensor], dict[str, int]]:
    """masked_l1_losses of the quantum (mode 0) labels plus one weighted term per other label group.

    A group is logged with its prefix, for the fields that have labels in the global batch. ``quantum_weight`` scales
    the quantum term.
    """

    bound = training.bulk_modulus_max_GPa if training.bulk_modulus_max_GPa > 0.0 else None
    mode = query_mode.unsqueeze(1)
    loss, losses, counts = masked_l1_losses(
        output, targets, target_valid & (mode == QUERY_MODE_QUANTUM), loss_weights, bound
    )
    if quantum_weight is not None:
        loss = loss * float(quantum_weight)
    for prefix, modes, weight_name in MODE_LOSS_GROUPS:
        selected = torch.zeros_like(mode, dtype=torch.bool)
        for value in modes:
            selected = selected | (mode == value)
        group_loss, group_losses, group_counts = masked_l1_losses(
            output, targets, target_valid & selected, loss_weights, bound
        )
        loss = loss + float(getattr(training, weight_name)) * group_loss
        for name, count in group_counts.items():
            if count:
                losses[prefix + name] = group_losses[name]
                counts[prefix + name] = count
    return loss, losses, counts
