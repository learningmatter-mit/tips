"""Training queries of polymorph pairs (a mixin of CachedResponseProvider)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np
import numpy.typing as npt

from tips.data import CachedQHAPrimitives

from .md_tables import POLYMORPH_KEY_STRIDE, POLYMORPH_PAIR_FIELDS, QHA_POLYMORPH_SLOT_OFFSET
from .queries import Queries, append_md_pair_queries, append_queries, empty_queries, thin_rows
from .settings import QUERY_MODE_CLASSICAL_PHYSICAL, QUERY_MODE_QUANTUM, TRAIN_PRESSURE_RANGE_GPA


def _partners(pairs: Iterable[tuple[str, str]]) -> dict[str, tuple[str, ...]]:
    partners: dict[str, set[str]] = {}
    for a, b in pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    return {material: tuple(sorted(values)) for material, values in partners.items()}


def _partner_weights(
    partners: Mapping[str, tuple[str, ...]],
    degeneracy_meV: Mapping[tuple[str, str], float],
    scale_meV: float,
    floor: float,
) -> dict[str, tuple[float, ...]]:
    """``max(floor, exp(-d / scale_meV))`` per partner, with the near-degeneracy ``d`` of the pair (inf if unknown)."""

    if scale_meV == 0.0:
        return {material: (1.0,) * len(others) for material, others in partners.items()}
    if not 0.0 < floor <= 1.0:
        raise ValueError("The partner weight floor must lie in (0, 1].")
    weights: dict[str, tuple[float, ...]] = {}
    for material, others in partners.items():
        near = [degeneracy_meV.get((min(material, other), max(material, other)), math.inf) for other in others]
        weights[material] = tuple(max(floor, math.exp(-d / scale_meV)) for d in near)
    return weights


class PolymorphQueries:
    """Both materials of a pair get queries at the same states, so that the loss can train their differences.

    The states depend only on the epoch and the draw index that both sides carry. ``polymorph_key`` (draw index x
    POLYMORPH_KEY_STRIDE + slot) matches the two sides in a batch. The queries carry no regular targets.
    """

    def polymorph_partners(self) -> dict[str, tuple[str, ...]]:
        """Partners of each material that share MD states."""

        return _partners(self._polymorph_pairs or ())

    def qha_pair_partners(self) -> dict[str, tuple[str, ...]]:
        """Partners of each material in the table of QHA pairs."""

        return _partners(self._qha_pair_table or ())

    def qha_pair_partner_weights(self, scale_meV: float, floor: float = 0.05) -> dict[str, tuple[float, ...]]:
        """Selection weights aligned with :meth:`qha_pair_partners`, larger for near-degenerate pairs."""

        return _partner_weights(self.qha_pair_partners(), self._qha_pair_table or {}, scale_meV, floor)

    def polymorph_near_degeneracy(self) -> dict[tuple[str, str], float]:
        """Near-degeneracy of each pair ``(a, b)``, ``a < b``, with MD states, in meV/atom.

        This is the smallest ``|G_b - G_a|`` over the shared temperatures at the lowest shared pressure, 0 if the
        difference changes sign there, and infinite without finite labels.
        """

        degeneracy: dict[tuple[str, str], float] = {}
        for pair, states in (self._polymorph_pairs or {}).items():
            states = states[np.all(np.isfinite(states), axis=1)]
            if not len(states):
                degeneracy[pair] = math.inf
                continue
            pressure = np.rint(1000.0 * states[:, 1])  # mGPa, the benchmark's state key
            dg = 1000.0 * (states[:, 3] - states[:, 2])[pressure == pressure.min()]
            crosses = dg.min() <= 0.0 <= dg.max()
            degeneracy[pair] = 0.0 if crosses else float(np.abs(dg).min())
        return degeneracy

    def polymorph_partner_weights(self, scale_meV: float, floor: float = 0.05) -> dict[str, tuple[float, ...]]:
        """Selection weights aligned with :meth:`polymorph_partners`."""

        return _partner_weights(self.polymorph_partners(), self.polymorph_near_degeneracy(), scale_meV, floor)

    def _pair_side(
        self,
        temperature: npt.NDArray[np.float64],
        pressure: npt.NDArray[np.float64],
        mode: int,
        slot: npt.NDArray[np.int64],
        draw_index: int,
        role: int,
    ) -> Queries:
        """The queries of one side of a pair and the fields that match them across the batch."""

        n = temperature.shape[0]
        result = empty_queries()
        if self._md_pairs is not None:
            result = append_md_pair_queries(result, None, 0, np.random.default_rng(0))
        out = append_queries(result, temperature, pressure)
        out["query_mode"] = np.full(n, mode, dtype=np.int64)
        out["polymorph_local_index"] = np.arange(n, dtype=np.int64)
        out["polymorph_key"] = int(draw_index) * POLYMORPH_KEY_STRIDE + slot
        out["polymorph_role"] = np.full(n, int(role), dtype=np.int64)
        return out

    def _md_pair_queries(
        self, primitives: CachedQHAPrimitives, *, material_id: str, partner_id: str, draw_index: int, role: int
    ) -> Queries:
        """One side of a pair: md_polymorph_states_per_pair of the MD states that it shares, labeled with
        ``G - E_reference``."""

        a, b = sorted((material_id, partner_id))
        reference = float(primitives.reference_energy_eV_per_atom)
        states = self._polymorph_pairs.get((a, b)) if self._polymorph_pairs is not None else None
        if states is None:
            states = np.zeros((0, len(POLYMORPH_PAIR_FIELDS)), dtype=np.float64)
        rng = self._generator(draw_index, 13)
        k = min(self.md_polymorph_states_per_pair, len(states))
        pick = np.sort(rng.choice(len(states), size=k, replace=False)) if k else np.zeros(0, int)
        chosen = states[pick]
        own = chosen[:, 2] if material_id == a else chosen[:, 3]
        valid = np.full(k, self._passes_theta_qc(material_id, reference), dtype=np.bool_)
        if self._polymorph_pair_weights is not None and k:
            # Thinned with a generator of the pair, so that both sides keep the same states.
            valid &= thin_rows(self._polymorph_pair_weights[(a, b)][pick], self._generator(draw_index, 17))
        slot = np.arange(k, dtype=np.int64)
        out = self._pair_side(chosen[:, 0], chosen[:, 1], QUERY_MODE_CLASSICAL_PHYSICAL, slot, draw_index, role)
        out["polymorph_residual"] = (own - reference).astype(np.float32)
        out["polymorph_valid"] = valid
        return out

    def _qha_pair_queries(self, primitives: CachedQHAPrimitives, *, draw_index: int, role: int) -> Queries:
        """One side of a QHA pair: qha_pair_states quantum states labeled with the Gibbs residual and entropy.

        Temperatures off the material's native grid have no labels. The rows are flagged ``polymorph_stream``.
        """

        count = self.qha_pair_states
        generator = self._generator(draw_index, 31)
        low = math.ceil(self.qha_pair_min_temperature_K / 5.0)
        high = int(self.qha_pair_max_temperature_K // 5.0)
        temperature = 5.0 * generator.integers(low, high + 1, size=count).astype(np.float64)
        pressure = generator.uniform(TRAIN_PRESSURE_RANGE_GPA[0], self.qha_pair_max_pressure_GPa, size=count)
        zero = generator.random(count) < self.qha_pair_zero_pressure_fraction
        pressure = np.where(zero, TRAIN_PRESSURE_RANGE_GPA[0], pressure)
        labels, valid = self._pair_labels(primitives, temperature, pressure)
        slot = QHA_POLYMORPH_SLOT_OFFSET + np.arange(count, dtype=np.int64)
        out = self._pair_side(temperature, pressure, QUERY_MODE_QUANTUM, slot, draw_index, role)
        out["polymorph_residual"] = labels[:, 0].astype(np.float32)
        out["polymorph_valid"] = valid[:, 0]
        out["polymorph_entropy"] = labels[:, 1].astype(np.float32)
        out["polymorph_entropy_valid"] = valid[:, 1]
        out["polymorph_stream"] = np.ones(count, dtype=np.bool_)
        return out

    def _pair_labels(
        self, primitives: CachedQHAPrimitives, temperature: npt.NDArray[np.float64], pressure: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        """Gibbs residual and entropy ``[states, 2]`` at the states on the native temperature grid, and validity."""

        labels = np.full((temperature.size, 2), np.nan)
        valid = np.zeros((temperature.size, 2), dtype=np.bool_)
        native = np.asarray(primitives.temperatures_K, dtype=np.float64)
        if not native.size:
            return labels, valid
        nearest = native[np.clip(np.searchsorted(native, temperature), 0, native.size - 1)]
        on_grid = np.isclose(nearest, temperature, rtol=0.0, atol=1.0e-8)
        if not on_grid.any():
            return labels, valid
        try:
            response = self._labels(
                self._source_qha(primitives),
                temperature[on_grid],
                pressure[on_grid],
                float(primitives.reference_energy_eV_per_atom),
            )
        except (ValueError, FloatingPointError, OverflowError):
            return labels, valid
        labels[on_grid] = np.stack((response.gibbs_residual_eV_per_atom, response.entropy_eV_per_atom_K), axis=1)
        valid[on_grid] = response.valid[:, [0, 2]]  # columns of CACHE_LABEL_FIELDS
        return labels, valid & np.isfinite(labels)
