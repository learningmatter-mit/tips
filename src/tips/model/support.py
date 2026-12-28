"""Which structures the experimental adapter's training covers, and a consistency check of the structure mask."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from .elements import STATIC_SCALE_NONMETALS
from .regions import local_pooling, sphere_means
from .thermo_model import ThermoModel


def structure_mask_problems(model: ThermoModel) -> list[str]:
    """Adapters whose mask zeroes the static offset of all-metal structures without a composition term to replace it.

    Saving and loading a model refuse them."""

    head = model.head
    static = head.r2scan.static if head.r2scan is not None else None
    problems = []
    for name, adapter in (("the experimental adapter", head.experimental), ("the r2scan static component", static)):
        if adapter is None or adapter.structure_mask == "none" or adapter.structure_mask_fill != "zero":
            continue
        output = adapter.networks["composition"][-1] if "composition" in adapter.networks else None
        if output is None or not (bool(output.weight.any()) or bool(output.bias.any())):
            problems.append(
                f"{name} has experimental_structure_mask with the fill 'zero' and a composition term that is "
                "identically zero: use experimental_structure_mask_fill 'teacher_composition'"
            )
    return problems


def _structure_index(node_ptr: Tensor, device: torch.device) -> tuple[Tensor, int]:
    """Structure of each atom, and the number of structures, from the offsets ``node_ptr``."""

    pointer = node_ptr.detach().long().cpu()
    count = pointer.shape[0] - 1
    return torch.repeat_interleave(torch.arange(count), pointer.diff()).to(device), count


def _any_atom(flags: Tensor, batch: Tensor, count: int) -> Tensor:
    """Per structure (on the CPU): whether any of its atoms is flagged."""

    hits = torch.zeros(count, dtype=torch.long, device=flags.device).index_add_(0, batch, flags.long())
    return (hits > 0).cpu()


def unsupported_element_structures(
    support: Mapping[str, Sequence[int]], atomic_numbers: Tensor, node_ptr: Tensor
) -> Tensor:
    """Per structure: whether it has an element whose experimental reference energy the training does not identify.

    ``support`` is the record ``element_support`` of the adapter's metadata: the identified elements for structures
    without a STATIC_SCALE_NONMETALS element (``all_metal``) and for the others (``with_nonmetal``)."""

    numbers = atomic_numbers.detach().long().cpu()
    batch, count = _structure_index(node_ptr, numbers.device)
    nonmetal = _any_atom(torch.isin(numbers, torch.tensor(STATIC_SCALE_NONMETALS, dtype=torch.long)), batch, count)
    all_metal, with_nonmetal = support["all_metal"], support["with_nonmetal"]
    size = int(max(numbers.max().item() if numbers.numel() else 0, *all_metal, *with_nonmetal, 0)) + 1
    allowed = torch.zeros(2, size, dtype=torch.bool)
    allowed[0, all_metal] = True
    allowed[1, with_nonmetal] = True
    return _any_atom(~allowed[nonmetal.long().index_select(0, batch), numbers], batch, count)


def outside_compound_range(
    model: ThermoModel, atomic_numbers: Tensor, node_ptr: Tensor, edge_index: Tensor, edge_vectors: Tensor
) -> Tensor | None:
    """Per structure: whether the sphere gates reduce a compound term of an atom.

    That is, an atom's cutoff sphere on the trunk's graph has a nonmetal (O or F for the +U offset) but the gate is
    below 1. None without an adapter with experimental_offset_gates "sphere"."""

    adapter = model.head.experimental
    if adapter is None or adapter.offset_gates != "sphere":
        return None
    device = adapter.nonmetal_mask.device
    numbers = atomic_numbers.detach().long().to(device)
    batch, count = _structure_index(node_ptr, device)
    pooling = local_pooling(edge_index.detach().to(device), edge_vectors.detach().to(device), model.config.cutoff_A)
    passes, weights = adapter.local_means_passes, adapter.local_means_weights
    sphere = sphere_means(None, pooling, passes, weights, atomic_numbers=numbers, n_elements=adapter.n_elements)
    gate = adapter.sphere_nonmetal_gate(sphere)
    faded = (sphere @ adapter.nonmetal_mask.to(sphere.dtype) > 0.0) & (gate < 1.0)
    scaled = torch.zeros(numbers.shape[0], dtype=torch.bool, device=device)
    if "metal" in adapter.groups:
        scaled |= adapter.metal_mask.index_select(0, numbers) & faded
    if "teacher_scale" in adapter.groups and adapter.teacher_scope == "not_all_metal":
        scaled |= faded
    if "hubbard" in adapter.groups:
        anion = sphere @ adapter.hubbard_anion_mask.to(sphere.dtype)
        whole = adapter.sphere_presence(anion) * gate
        scaled |= adapter.hubbard_mask.index_select(0, numbers) & (anion > 0.0) & (whole < 1.0)
    return _any_atom(scaled, batch, count)
