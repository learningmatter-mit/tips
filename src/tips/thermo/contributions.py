"""Decomposition of a structure's Gibbs energy, entropy and volume into atoms and physical parts."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from .coefficients import GPA_A3_TO_EV
from .gruneisen import gruneisen_terms
from .relaxation import atom_relaxation, gruneisen_relaxation_path
from .response import require_autograd
from .rows import expand_atom_rows


class AtomContributions(NamedTuple):
    """Values of each atom of each query, ``[rows]``.  Their mean over a query's rows is the query's value per atom.

    The last axis of the ``*_parts`` fields, ``[rows, 3]``, is static, vibrational and relaxation.
    """

    atom_index: Tensor
    query_index: Tensor
    graph_index: Tensor
    gibbs_residual_eV: Tensor
    entropy_eV_per_K: Tensor
    volume_A3: Tensor
    gibbs_parts_eV: Tensor
    entropy_parts_eV_per_K: Tensor
    volume_parts_A3: Tensor


def atomwise_contributions(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    query_to_graph: Tensor,
    **arguments: object,
) -> AtomContributions:
    """Per-atom Gibbs energy, ``-dg/dT`` and ``dg/dP`` of the "gruneisen" form.

    Arguments as in :func:`tips.thermo.response.atomwise_thermodynamic_response`.  In the exact relaxation each atom
    takes its own energy change at the common strain ``x*``.  ``x*`` is fixed in the derivatives, which still add up to
    the structure's because the energy is stationary there.
    """

    require_autograd()
    rows = expand_atom_rows(
        zero_pressure_coefficients,
        eos_coefficients,
        atom_to_graph,
        temperature_K,
        pressure_GPa,
        query_to_graph,
        **{"thermal_basis": "spectral", "eos_form": "gruneisen", **arguments},
    )
    options = rows.options
    if options.eos_form != "gruneisen":
        raise ValueError("atomwise contributions need the gruneisen equation of state")
    keywords = {**options.gruneisen, **rows.values}
    exact = options.thermal_relaxation == "exact"
    position = rows.relaxation_root().position.index_select(0, rows.query_index) if exact else None

    def parts_at(query_temperature: Tensor, query_pressure: Tensor) -> Tensor:
        state = (rows.zero, rows.eos, rows.row_temperature(query_temperature), rows.row_pressure(query_pressure))
        terms = gruneisen_terms(*state, **keywords)
        if exact:
            path = gruneisen_relaxation_path(*state, rows.query_index, **keywords)
            relaxation = (path.energy(position) - path.static_work) - terms.vibrational_eV
        else:
            relaxation = atom_relaxation(terms)
        return torch.stack((terms.static_eV, terms.vibrational_eV, relaxation), dim=1)

    # Forward mode gives every row's own derivative, reverse mode would sum over the rows of a query.
    temperature, pressure = rows.temperature, rows.pressure
    tangent = torch.ones_like(temperature)
    gibbs, temperature_slope = torch.func.jvp(lambda value: parts_at(value, pressure), (temperature,), (tangent,))
    _, pressure_slope = torch.func.jvp(lambda value: parts_at(temperature, value), (pressure,), (tangent,))
    entropy, volume = -temperature_slope, pressure_slope / GPA_A3_TO_EV
    return AtomContributions(
        rows.atom_index,
        rows.query_index,
        query_to_graph.index_select(0, rows.query_index),
        gibbs.sum(dim=1),
        entropy.sum(dim=1),
        volume.sum(dim=1),
        gibbs,
        entropy,
        volume,
    )
