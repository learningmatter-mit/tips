"""Atom rows of state queries: every atom of the queried structure at the query's temperature and pressure."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .coefficients import zero_pressure_width
from .gibbs import GibbsOptions, evaluate_gibbs, polynomial_isotherm, temperature_variable
from .relaxation import RelaxationRoot, gruneisen_relaxation_root
from .tensors import check_query_shapes, working_dtype


def _expanded_atom_queries(atom_to_graph: Tensor, query_to_graph: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Atom and query index of every row, ``[rows]``, and the number of atoms of each query, ``[queries]``.

    Rows are sorted by query.  The atoms of a structure need not be contiguous.
    """

    if atom_to_graph.ndim != 1 or atom_to_graph.dtype != torch.long:
        raise ValueError("atom_to_graph must be a one-dimensional torch.long tensor")
    if query_to_graph.ndim != 1 or query_to_graph.dtype != torch.long:
        raise ValueError("query_to_graph must be a one-dimensional torch.long tensor")
    if atom_to_graph.device != query_to_graph.device:
        raise ValueError("atom_to_graph and query_to_graph must be on the same device")
    if atom_to_graph.numel() == 0:
        raise ValueError("at least one atom is required")

    # Read sizes and index ranges in two transfers, because each one stalls the GPU.
    no_query = query_to_graph.new_zeros(())
    low, high, query_low, query_high = torch.stack(
        (
            atom_to_graph.min(),
            atom_to_graph.max(),
            query_to_graph.min() if query_to_graph.numel() else no_query,
            query_to_graph.max() if query_to_graph.numel() else no_query,
        )
    ).tolist()
    if low < 0:
        raise ValueError("atom_to_graph indices must be nonnegative")
    n_graphs = high + 1
    if query_low < 0 or query_high >= n_graphs:
        raise ValueError("query_to_graph contains an out-of-range graph index")
    counts = torch.zeros(n_graphs, dtype=torch.long, device=atom_to_graph.device).index_add_(
        0, atom_to_graph, torch.ones_like(atom_to_graph)
    )
    query_counts = counts.index_select(0, query_to_graph)
    empty, total = torch.stack(((counts == 0).any().long(), query_counts.sum())).tolist()
    if empty:
        raise ValueError("atom_to_graph indices must be contiguous and nonempty")

    def expand(values: Tensor) -> Tensor:
        return torch.repeat_interleave(values, query_counts, output_size=total)

    def starts(sizes: Tensor) -> Tensor:
        result = torch.zeros_like(sizes)
        if sizes.numel() > 1:
            result[1:] = torch.cumsum(sizes[:-1], dim=0)
        return result

    query_index = expand(torch.arange(query_to_graph.numel(), device=query_to_graph.device))
    row = torch.arange(total, device=query_to_graph.device, dtype=torch.long)
    local_atom = row - expand(starts(query_counts))
    sorted_atom = expand(starts(counts).index_select(0, query_to_graph)) + local_atom
    atom_order = torch.argsort(atom_to_graph, stable=True)
    return atom_order.index_select(0, sorted_atom), query_index, query_counts


def atom_rows_of(
    name: str, values: Tensor | None, atom_to_graph: Tensor, atom_index: Tensor, like: Tensor
) -> Tensor | None:
    """Values per atom on the rows, in the dtype and on the device of ``like`` (None stays None)."""

    if values is None:
        return None
    if values.shape != atom_to_graph.shape:
        raise ValueError(f"{name} needs one entry per atom")
    return values.to(device=like.device, dtype=like.dtype).index_select(0, atom_index)


@dataclass(frozen=True)
class AtomRows:
    """Inputs of the Gibbs energy on the atom rows; ``[rows]`` unless noted, in the working dtype."""

    options: GibbsOptions
    atom_index: Tensor
    query_index: Tensor
    query_counts: Tensor  # [queries], atoms per query
    zero: Tensor  # [rows, zero_pressure_width]
    eos: Tensor  # [rows, 9]
    temperature: Tensor  # [queries], K
    pressure: Tensor  # [queries], GPa
    reference_volume_A3: Tensor | None
    classical: Tensor | None
    anharmonic_rows: Tensor | None
    pressure_offset: Tensor | None  # GPa, added to the query's pressure
    overflow_safe: bool

    @property
    def values(self) -> dict[str, object]:
        """Keywords of :func:`tips.thermo.gibbs.evaluate_gibbs` with one value per row."""

        return {
            "reference_volume_A3": self.reference_volume_A3,
            "classical": self.classical,
            "anharmonic_rows": self.anharmonic_rows,
            "overflow_safe": self.overflow_safe,
        }

    def row_temperature(self, query_temperature: Tensor) -> Tensor:
        return query_temperature.index_select(0, self.query_index)

    def row_pressure(self, query_pressure: Tensor) -> Tensor:
        expanded = query_pressure.index_select(0, self.query_index)
        return expanded if self.pressure_offset is None else expanded + self.pressure_offset

    def query_mean(self, values: Tensor) -> Tensor:
        """Mean over the atoms of each query, ``[queries]``."""

        total = values.new_zeros(self.temperature.shape).index_add_(0, self.query_index, values)
        return total / self.query_counts.to(dtype=self.temperature.dtype)

    def gibbs(self, query_temperature: Tensor, query_pressure: Tensor, root: RelaxationRoot | None) -> Tensor:
        """Gibbs energy per atom of each query, eV."""

        return self.query_mean(
            evaluate_gibbs(
                self.options,
                self.zero,
                self.eos,
                self.row_temperature(query_temperature),
                self.row_pressure(query_pressure),
                # The rows of a query are the atoms of its structure.
                relaxation_groups=self.query_index,
                relaxation_root=root,
                **self.values,
            )
        )

    def polynomial_isotherm(self, query_temperature: Tensor, row_pressure: Tensor) -> tuple[Tensor, Tensor]:
        """Volume and bulk modulus of the "polynomial" form on the rows."""

        temperature = self.row_temperature(query_temperature)
        variable = temperature_variable(self.options, self.zero, temperature, self.classical, self.overflow_safe)
        return polynomial_isotherm(self.options, self.eos, variable, row_pressure, self.reference_volume_A3)[1:]

    def relaxation_root(self) -> RelaxationRoot:
        """Minimum of the exact relaxation, one group per query (padded to ``[rows]``)."""

        return gruneisen_relaxation_root(
            self.zero,
            self.eos,
            self.row_temperature(self.temperature),
            self.row_pressure(self.pressure),
            self.query_index,
            **self.options.gruneisen,
            **self.values,
        )


def expand_atom_rows(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    query_to_graph: Tensor,
    *,
    reference_volume_A3: Tensor | None = None,
    classical: Tensor | None = None,
    anharmonic_rows: Tensor | None = None,
    atom_pressure_offset: Tensor | None = None,
    overflow_safe: bool = False,
    **options: object,
) -> AtomRows:
    """Check the inputs of a response and expand them to atom rows.

    Per atom: the coefficients, ``reference_volume_A3`` and ``atom_pressure_offset``.  Per query: temperature,
    pressure, structure, ``classical`` and ``anharmonic_rows`` (boolean).  ``options`` are the fields of
    :class:`tips.thermo.gibbs.GibbsOptions`.
    """

    settings = GibbsOptions(**options)
    check_query_shapes(temperature_K, pressure_GPa, query_to_graph)
    for name, flags in (("classical", classical), ("anharmonic_rows", anharmonic_rows)):
        if flags is not None and (flags.dtype != torch.bool or flags.shape != query_to_graph.shape):
            raise ValueError(f"{name} must be a boolean tensor with one entry per query")
    if anharmonic_rows is not None and not settings.anharmonic:
        raise ValueError("anharmonic_rows needs anharmonic=True")
    atoms = atom_to_graph.shape[0]
    width = zero_pressure_width(
        settings.thermal_basis, settings.anharmonic, settings.anharmonic_offset, settings.anharmonic_volume_coupling
    )
    for name, values, columns in (
        ("zero_pressure_coefficients", zero_pressure_coefficients, width),
        ("eos_coefficients", eos_coefficients, 9),
    ):
        if values.shape != (atoms, columns):
            raise ValueError(f"{name} must have shape [{atoms} atoms, {columns}], got {tuple(values.shape)}")
    if atom_to_graph.device != zero_pressure_coefficients.device:
        raise ValueError("atom_to_graph and coefficients must be on the same device")

    atom_index, query_index, query_counts = _expanded_atom_queries(atom_to_graph, query_to_graph)
    dtype = working_dtype(zero_pressure_coefficients, eos_coefficients, temperature_K, pressure_GPa)
    zero = zero_pressure_coefficients.to(dtype=dtype).index_select(0, atom_index)
    eos = eos_coefficients.to(dtype=dtype).index_select(0, atom_index)

    def on_rows(name: str, values: Tensor | None) -> Tensor | None:
        return atom_rows_of(name, values, atom_to_graph, atom_index, eos)

    return AtomRows(
        options=settings,
        atom_index=atom_index,
        query_index=query_index,
        query_counts=query_counts,
        zero=zero,
        eos=eos,
        temperature=temperature_K.to(device=eos.device, dtype=dtype),
        pressure=pressure_GPa.to(device=eos.device, dtype=dtype),
        reference_volume_A3=on_rows("reference_volume_A3", reference_volume_A3),
        classical=None if classical is None else classical.index_select(0, query_index),
        anharmonic_rows=None if anharmonic_rows is None else anharmonic_rows.index_select(0, query_index),
        pressure_offset=on_rows("atom_pressure_offset", atom_pressure_offset),
        overflow_safe=overflow_safe,
    )

