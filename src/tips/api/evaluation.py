"""Evaluation of one model on the temperature-pressure grid, and its conversion to the returned records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from tips import api

from ..dimensionality import Dimensionality
from ..features import FeatureBatch
from ..melting import ABOVE_MELTING_FACTOR, melting_pressure_ratio
from ..model import QUERY_MODE_EXPERIMENTAL, ThermoModel, unsupported_element_structures
from ..thermo import ThermoCoefficients, ThermoOutput
from .query import DEFAULT_LEVEL, LevelName, PropertyName
from .results import J_PER_MOL_PER_EV, VALIDITY_STATE_FIELDS, AtomwisePrediction, ValidityFlags


def _concatenate_coefficients(
    parts: Sequence[ThermoCoefficients], graph_offsets: Sequence[int] | None = None
) -> ThermoCoefficients:
    """Join the coefficients of consecutive structure batches.

    The structure indices of part ``k`` are shifted by ``graph_offsets[k]`` (default ``k``: one structure per part)."""

    if graph_offsets is None:
        graph_offsets = range(len(parts))
    if len(parts) == 1 and graph_offsets[0] == 0:
        return parts[0]

    def joined(name: str) -> torch.Tensor | None:
        values = [getattr(part, name) for part in parts]
        return None if values[0] is None else torch.cat(values)

    indices = [part.atom_to_graph + offset for offset, part in zip(graph_offsets, parts, strict=True)]
    fields = {name: joined(name) for name in ThermoCoefficients._fields if name != "atom_to_graph"}
    return ThermoCoefficients(**fields, atom_to_graph=torch.cat(indices))


def _encode(model: ThermoModel, features: FeatureBatch, max_edges: int) -> ThermoCoefficients:
    """Coefficients of every structure, encoded in batches of at most ``max_edges`` edges plus atoms."""

    sizes = features.atom_counts + features.edge_ptr.diff()
    ranges = _query_ranges(sizes.numpy(), max_edges)
    parts = [model.encode(**features.structures(first, last)) for first, last in ranges]
    return _concatenate_coefficients(parts, [first for first, _ in ranges])


def _query_ranges(costs: np.ndarray, budget: int) -> list[tuple[int, int]]:
    """Contiguous ranges ``(start, stop)`` whose summed ``costs`` stay within ``budget`` (at least one item each)."""

    ranges, start, running = [], 0, 0
    for index, cost in enumerate(costs):
        if index > start and running + int(cost) > budget:
            ranges.append((start, index))
            start, running = index, 0
        running += int(cost)
    if len(costs):
        ranges.append((start, len(costs)))
    return ranges


ATOMWISE_FIELDS = ("gibbs_residual_eV", "entropy_eV_per_K", "volume_A3")


def _model_outputs(
    model: ThermoModel,
    features: FeatureBatch,
    temperatures: np.ndarray,
    pressures: np.ndarray,
    mode: int,
    *,
    atomwise: bool,
    max_atom_queries: int,
    max_trunk_edges: int = 131_072,
    level: LevelName = DEFAULT_LEVEL,
    validity: bool = False,
    level_static: bool = False,
    melting: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """One model on the temperature-pressure grid in query mode ``mode`` at ``level``: ``(outputs, local, flags)``.

    - ``outputs``: the ``ThermoOutput`` fields ``[B, nT, nP]``, float64 in model units. With ``level_static`` also
      ``level_static_energy_eV_per_atom`` ``[B]``, which the Gibbs residual still includes;
    - ``local`` (with ``atomwise``): ``ATOMWISE_FIELDS`` ``[atoms, nT, nP]``. With ``level_static`` the Gibbs residuals
      leave out each atom's static energy;
    - ``flags`` (with ``validity``): ``VALIDITY_STATE_FIELDS`` ``[B, nT, nP]``. With ``melting`` also
      ``melting_pressure_ratio`` ``[B, nP]``, T_m(P) / T_m(0).

    ``max_trunk_edges`` (edges plus atoms) and ``max_atom_queries`` bound the batches.
    """

    if atomwise and model.config.eos_form != "gruneisen":
        raise ValueError("per-atom contributions need a model with eos_form 'gruneisen'")
    device = features.embeddings.device
    count = len(features)
    state_temperature, state_pressure = np.meshgrid(temperatures, pressures, indexing="ij")
    states = state_temperature.size
    temperature = torch.as_tensor(np.tile(state_temperature.reshape(-1), count), device=device)
    pressure = torch.as_tensor(np.tile(state_pressure.reshape(-1), count), device=device)
    query_to_graph = torch.repeat_interleave(torch.arange(count, device=device), states)
    atom_counts = features.atom_counts.numpy()
    fields = {name: np.empty(count * states) for name in ThermoOutput._fields}
    n_atoms = int(atom_counts.sum())
    local = {name: np.empty((n_atoms, states)) for name in ATOMWISE_FIELDS} if atomwise else None
    flags = {name: np.zeros(count * states, dtype=bool) for name in VALIDITY_STATE_FIELDS} if validity else None
    static_atoms = melting_ratio = None
    with torch.no_grad():
        coefficients = api._encode(model, features, max_trunk_edges)
        if melting and validity:
            melting_ratio = melting_pressure_ratio(model, coefficients, count, pressures)
        if level_static:
            static = model.head.level_static_energy(coefficients, level)
            static_atoms = np.zeros(n_atoms) if static is None else static.double().cpu().numpy()
        if mode != QUERY_MODE_EXPERIMENTAL:
            coefficients = model.head.level_coefficients(coefficients, level)
        for start, stop in _query_ranges(np.repeat(atom_counts, states), max_atom_queries):
            arguments = (
                coefficients,
                temperature[start:stop],
                pressure[start:stop],
                query_to_graph[start:stop],
                None
                if mode == 0
                else torch.full((stop - start,), mode, dtype=torch.long, device=device),
            )
            if flags is None:
                output = model.evaluate(*arguments)
            else:
                output, checks = model.head.query_validity(*arguments)
                for name, value in zip(VALIDITY_STATE_FIELDS, checks, strict=True):
                    flags[name][start:stop] = value.cpu().numpy()
            for name, value in zip(ThermoOutput._fields, output, strict=True):
                fields[name][start:stop] = value.double().cpu().numpy()
            if local is not None:
                parts = model.atomwise_contributions(*arguments)
                atom = parts.atom_index.cpu().numpy()
                state = (parts.query_index.cpu().numpy() + start) % states
                for name in ATOMWISE_FIELDS:
                    local[name][atom, state] = getattr(parts, name).double().cpu().numpy()
    shape = (count, temperatures.size, pressures.size)
    outputs = {name: value.reshape(shape) for name, value in fields.items()}
    if local is not None:
        local = {name: value.reshape(n_atoms, *shape[1:]) for name, value in local.items()}
    if flags is not None:
        flags = {name: value.reshape(shape) for name, value in flags.items()}
        if melting_ratio is not None:
            flags["melting_pressure_ratio"] = melting_ratio
    if static_atoms is not None:
        pointer = np.concatenate(([0], np.cumsum(atom_counts)))
        outputs["level_static_energy_eV_per_atom"] = np.add.reduceat(static_atoms, pointer[:-1]) / atom_counts
        if local is not None:
            local["gibbs_residual_eV"] = local["gibbs_residual_eV"] - static_atoms[:, None, None]
    return outputs, local, flags


def _unsupported_elements(metadata: Mapping[str, Any] | None, features: FeatureBatch) -> np.ndarray | None:
    """Per structure, whether it has an element outside the element support of the member's experimental adapter.

    ``metadata`` is the member's bundle metadata. None if its adapter has no element references."""

    adapter = (metadata or {}).get("experimental_adapter") or {}
    support = adapter.get("metadata", {}).get("element_support")
    if support is None:
        return None
    return unsupported_element_structures(support, features.atomic_numbers, features.node_ptr).numpy()


def _validity_flags(
    members: Sequence[Mapping[str, np.ndarray]],
    dimensionality: Sequence[Dimensionality],
    temperatures: np.ndarray | None = None,
    melting_K: np.ndarray | None = None,
    unsupported: Sequence[np.ndarray] | None = None,
    compound: Sequence[np.ndarray] | None = None,
) -> ValidityFlags:
    """Combine the members' flags (any member sets a flag) into ValidityFlags.

    ``members`` holds the flags of :func:`_model_outputs`. ``melting_K`` is T_m(0) per structure and is combined with
    each member's ``melting_pressure_ratio``. ``unsupported`` and ``compound`` hold, per member, the per-structure flags
    ``element_reference_unsupported`` and ``outside_compound_range``."""

    stacked = {name: np.stack([member[name] for member in members]) for name in VALIDITY_STATE_FIELDS}
    melting = None
    if melting_K is not None:
        per_member = np.asarray(melting_K, dtype=np.float64)[None, :, None] * np.stack(
            [member["melting_pressure_ratio"] for member in members]
        )  # [members, B, nP]
        temperature = np.asarray(temperatures, dtype=np.float64)[None, None, :, None]
        stacked["above_melting"] = temperature > ABOVE_MELTING_FACTOR * per_member[:, :, None, :]
        melting = per_member.mean(axis=0)
    if unsupported is not None:
        stacked["element_reference_unsupported"] = np.stack([np.asarray(value, dtype=bool) for value in unsupported])
    if compound is not None:
        stacked["outside_compound_range"] = np.stack([np.asarray(value, dtype=bool) for value in compound])
    return ValidityFlags(
        **{name: value.any(axis=0) for name, value in stacked.items()},
        low_dimensional=np.array([value.low_dimensional for value in dimensionality], dtype=bool),
        dimensionality=np.array([value.dimtype for value in dimensionality], dtype=object),
        member_fraction=None if len(members) < 2 else {name: value.mean(axis=0) for name, value in stacked.items()},
        melting_temperature_K=melting,
    )


# EnsemblePrediction.few_finite_members marks entries with fewer than this fraction of the members finite.
FINITE_MEMBER_FRACTION = 0.5


def _member_statistics(
    values: np.ndarray, finite: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Mean, spread (ddof=1) and count over the members (axis 0).

    With ``finite`` each entry uses its finite members only: NaN mean without one, NaN spread with fewer than two.
    Otherwise the count is None."""

    if not finite:
        return values.mean(axis=0), values.std(axis=0, ddof=1), None
    kept = np.isfinite(values)
    count = kept.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mean, spread = values.mean(axis=0), values.std(axis=0, ddof=1)
        partial = count < len(values)
        if partial.any():
            subset_mean = np.where(kept, values, 0.0).sum(axis=0) / count
            deviation = np.where(kept, values - subset_mean, 0.0)
            subset_spread = np.where(count >= 2, np.sqrt(np.square(deviation).sum(axis=0) / (count - 1)), np.nan)
            mean = np.where(partial, subset_mean, mean)
            spread = np.where(partial, subset_spread, spread)
    return mean, spread, count


def _prediction_fields(
    outputs: Mapping[str, np.ndarray],
    requested: frozenset[PropertyName],
    electronic_energy: np.ndarray,
) -> dict[str, np.ndarray | None]:
    """The state fields of ThermoPrediction, in its units, from the outputs of :func:`_model_outputs`."""

    def pick(name: PropertyName, value: np.ndarray, factor: float = 1.0) -> np.ndarray | None:
        return value * factor if name in requested else None

    residual = outputs["gibbs_residual_eV_per_atom"]
    fields = {
        "gibbs_residual_eV_per_atom": residual,
        "gibbs_free_energy_eV_per_atom": electronic_energy[:, None, None] + residual,
        "volume_A3_per_atom": pick("volume", outputs["volume_A3_per_atom"]),
        "entropy_J_per_mol_K": pick("entropy", outputs["entropy_eV_per_atom_K"], J_PER_MOL_PER_EV),
        "heat_capacity_cp_J_per_mol_K": pick(
            "heat_capacity_cp", outputs["heat_capacity_cp_eV_per_atom_K"], J_PER_MOL_PER_EV
        ),
        "bulk_modulus_GPa": pick("bulk_modulus", outputs["bulk_modulus_GPa"]),
        "thermal_expansion_1_per_K": pick("thermal_expansion", outputs["thermal_expansion_1_per_K"]),
    }
    static = outputs.get("level_static_energy_eV_per_atom")
    if static is not None:
        fields["gibbs_residual_eV_per_atom"] = residual - static[:, None, None]
        fields["level_static_energy_eV_per_atom"] = static
    return fields


def _atomwise_prediction(
    features: FeatureBatch,
    members: Sequence[Mapping[str, np.ndarray]],
    finite: bool = False,
) -> AtomwisePrediction:
    """AtomwisePrediction from the members' per-atom outputs (``finite``: see :func:`_member_statistics`)."""

    values = {
        "gibbs_residual_eV": np.stack([m["gibbs_residual_eV"] for m in members]),
        "entropy_J_per_mol_K": np.stack([m["entropy_eV_per_K"] for m in members])
        * J_PER_MOL_PER_EV,
        "volume_A3": np.stack([m["volume_A3"] for m in members]),
    }
    spread = None
    if len(members) == 1:
        values = {name: value[0] for name, value in values.items()}
    else:
        moments = {name: _member_statistics(value, finite) for name, value in values.items()}
        values = {name: value[0] for name, value in moments.items()}
        spread = {name: value[1] for name, value in moments.items()}
    return AtomwisePrediction(
        structure_index=np.repeat(np.arange(len(features)), features.atom_counts.numpy()),
        atomic_numbers=features.atomic_numbers.cpu().numpy(),
        **values,
        spread=spread,
    )


def _element_reference(
    model: ThermoModel, features: FeatureBatch, mode: int
) -> np.ndarray | None:
    """Per structure, the composition average of the element reference energies (eV/atom), NaN without a trained one.

    None in other modes than the experimental one and for models without references."""

    if mode != QUERY_MODE_EXPERIMENTAL or not model.config.experimental_element_references:
        return None
    count = len(features)
    batch = torch.repeat_interleave(
        torch.arange(count, device=features.atomic_numbers.device),
        features.atom_counts.to(features.atomic_numbers.device),
    )
    with torch.no_grad():
        reference, known = model.element_reference_energy(features.atomic_numbers, batch)
    values = reference.double().cpu().numpy()
    return np.where(known.cpu().numpy(), values, np.nan)
