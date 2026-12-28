"""Batched evaluation of whole epochs of QHA training queries."""

from __future__ import annotations

import math
import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch

from tips.data import CACHE_LABEL_FIELDS
from tips.fit.cache.qha_source import (
    EV_A3_PER_GPA,
    GPA_PER_EV_A3,
    KB_EV_PER_K,
    CachedResponseProvider,
    _derivative_weights,
    _node_log_mean_phonon_temperature,
    _prepare_response,
    empty_queries,
    melting_pressure_scaling,
    volume_window_bounds,
)

from .windows import WindowFits, _dot3, fit_windows, interpolate_volume_property

BUILDER_VERSION = "qfast-batched-lmdif-v1"
# States per draw that are sampled at first (all of them only for the draws that need more), and that are fitted in
# one round, before it is known whether the resample loop reaches them.
FIRST_STATES = 48
ROUND_STATES = 4
MAX_FIT_ROWS = 600_000
N_FIELDS = len(CACHE_LABEL_FIELDS)
QUERY_ARRAYS = tuple(empty_queries())

_THREE_KB = 3.0 * KB_EV_PER_K
_WORKER: dict[str, Any] = {}


@dataclass
class MaterialEntry:
    """What the queries of one training row depend on besides the draw. NaN marks a failed reference fit."""

    row: int
    material_id: str
    fitted: bool  # whether the reference fit succeeded
    start: int = 0  # the label nodes are [start, start + count) of the cached nodes
    count: int = 0
    reference_energy: float = math.nan
    reference_volume: float = math.nan
    classical_reference_volume: float = math.nan
    lower: float = math.nan  # volume window
    upper: float = math.nan
    log_theta: npt.NDArray[np.float64] | None = None
    melting_point_K: float = math.nan
    scaling: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None


class _States(NamedTuple):
    """Outcome of the resample loop, for every draw."""

    temperature: torch.Tensor  # [draws, queries] temperature index
    pressure: torch.Tensor  # [draws, queries]
    fits: WindowFits  # [draws x queries]
    accepted: torch.Tensor  # [draws, queries]
    retries: torch.Tensor  # [draws]
    outside: torch.Tensor  # [draws] attempts rejected by the volume window


def _primitives(dataset: Any, row_index: int) -> Any:
    row = dataset.rows[row_index]
    return dataset._primitives(dataset._chunk(str(row["chunk_path"])), int(row["chunk_row"]))


def _material_entry(provider: CachedResponseProvider, dataset: Any, row_index: int) -> MaterialEntry:
    material_id = str(dataset.rows[row_index]["material_id"])
    primitives = _primitives(dataset, row_index)
    qha = provider._source_qha(primitives)
    volumes = np.asarray(primitives.volume_A3_per_atom, dtype=np.float64)
    count = int(qha.volume_A3_per_atom.size)
    start = int(np.flatnonzero(volumes == qha.volume_A3_per_atom[0])[0]) if count else 0
    if count and not np.array_equal(volumes[start : start + count], qha.volume_A3_per_atom):
        raise ValueError(f"Label nodes of {material_id} are not a contiguous run of its cached nodes.")
    reference = float(primitives.reference_energy_eV_per_atom)
    prepared = provider._prepared_response(qha, reference)
    try:
        classical_volume = _prepare_response(qha.classical_harmonic(), reference).reference_volume_A3_per_atom
    except (ValueError, FloatingPointError, OverflowError):
        classical_volume = math.nan
    melting, scaling = math.nan, None
    if provider.qha_temperature_melting_factor > 0.0:
        melting = provider._melting_points.get(material_id, math.nan)
        if math.isfinite(melting):
            scaling = melting_pressure_scaling(qha)
    lower, upper = volume_window_bounds(qha)
    return MaterialEntry(
        row=row_index,
        material_id=material_id,
        fitted=prepared is not None,
        start=start,
        count=count,
        reference_energy=reference,
        reference_volume=math.nan if prepared is None else float(prepared.reference_volume_A3_per_atom),
        classical_reference_volume=float(classical_volume),
        lower=float(lower),
        upper=float(upper),
        log_theta=np.asarray(_node_log_mean_phonon_temperature(qha), dtype=np.float64),
        melting_point_K=float(melting),
        scaling=scaling,
    )


def _prepare_task(rows: list[int]) -> list[MaterialEntry]:
    return [_material_entry(_WORKER["provider"], _WORKER["dataset"], row) for row in rows]


def _states_task(task: tuple[int, list[tuple[int, int]], int]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Draw ``count`` states of each draw with the provider's sampler."""

    epoch, items, count = task
    provider, dataset, materials = _WORKER["provider"], _WORKER["dataset"], _WORKER["materials"]
    provider.set_epoch(epoch)
    temperatures = _WORKER["temperatures"]
    indices = np.zeros((len(items), count), dtype=np.int64)
    pressures = np.zeros((len(items), count), dtype=np.float64)
    for i, (row, position) in enumerate(items):
        entry = materials[row]
        sample = provider._state_sampler(
            temperatures,
            entry.scaling,
            sample_index=row,
            draw_index=position,
            query_spec=dataset.query_spec,
            melting_point_K=entry.melting_point_K,
        )
        for k in range(count):
            indices[i, k], pressures[i, k] = sample()
    return indices, pressures


class FastQueryBuilder:
    """``CachedResponseProvider.qha_training_queries`` for all draws of an epoch at once."""

    def __init__(self, provider: CachedResponseProvider, dataset: Any, *, processes: int = 1) -> None:
        self.provider = provider
        self.dataset = dataset
        self.processes = max(1, int(processes))
        self.queries = int(provider.train_queries_per_material)
        self.attempts = int(provider.max_resample_attempts)
        self.classical = min(int(provider.classical_queries_per_material), self.queries)
        self.materials: dict[int, MaterialEntry] = {}
        self.temperatures: npt.NDArray[np.float64] | None = None
        self.equilibrium_fits = 0  # of the last epoch
        self._pool = None
        self._table: dict[str, torch.Tensor] | None = None

    def prepare(self, rows: Sequence[int]) -> None:
        """Prepare the materials of ``rows`` and collect their nodes."""

        todo = sorted({int(row) for row in rows} - set(self.materials))
        if todo:
            _WORKER.update(provider=self.provider, dataset=self.dataset)
            chunks = [todo[i : i + 64] for i in range(0, len(todo), 64)]
            if self.processes > 1:
                with mp.get_context("fork").Pool(self.processes) as pool:
                    parts = pool.map(_prepare_task, chunks)
            else:
                parts = [_prepare_task(chunk) for chunk in chunks]
            self.materials.update((entry.row, entry) for part in parts for entry in part)
        self._build_table()
        self._start_pool()

    def _build_table(self) -> None:
        slots, volume, energy, free, entropy, log_theta = {}, [], [], [], [], []
        counts, node_offsets, surface_offsets, scalars = [], [], [], []
        node_offset = surface_offset = 0
        temperatures = None
        for row, entry in sorted(self.materials.items()):
            primitives = _primitives(self.dataset, row)
            grid = np.asarray(primitives.temperatures_K, dtype=np.float64)
            if temperatures is None:
                temperatures = grid
            elif not np.array_equal(grid, temperatures):
                raise NotImplementedError("The batched builder needs one temperature grid.")
            nodes = slice(entry.start, entry.start + entry.count)
            slots[row] = len(counts)
            volume.append(np.asarray(primitives.volume_A3_per_atom, dtype=np.float64)[nodes])
            energy.append(np.asarray(primitives.energy_eV_per_atom, dtype=np.float64)[nodes])
            surface = np.asarray(primitives.free_energy_eV_per_atom, dtype=np.float64)
            free.append(np.ascontiguousarray(surface[:, nodes]).reshape(-1))
            entropy.append(
                np.ascontiguousarray(
                    np.asarray(primitives.entropy_eV_per_atom_K, dtype=np.float64)[:, nodes]
                ).reshape(-1)
            )
            log_theta.append(entry.log_theta)
            counts.append(entry.count)
            node_offsets.append(node_offset)
            surface_offsets.append(surface_offset)
            node_offset += entry.count
            surface_offset += entry.count * grid.size
            scalars.append(
                (
                    entry.reference_energy,
                    entry.reference_volume,
                    entry.classical_reference_volume,
                    entry.lower,
                    entry.upper,
                )
            )
        if temperatures is None:
            self._table, self._slots = None, {}
            return
        self.temperatures = temperatures

        def as64(values):
            return torch.from_numpy(np.concatenate(values) if values else np.zeros(0))

        weights = np.zeros((temperatures.size, 3), dtype=np.float64)
        for t in range(1, temperatures.size - 1):
            weights[t] = _derivative_weights(temperatures[t - 1 : t + 2], float(temperatures[t]))
        positive = temperatures > 0.0
        log_t = np.log(np.where(positive, temperatures, 1.0))
        scalar = torch.tensor(scalars, dtype=torch.float64)
        self._slots = slots
        self._table = {
            "volume": as64(volume),
            "energy": as64(energy),
            "free": as64(free),
            "entropy": as64(entropy),
            "log_theta": as64(log_theta),
            "count": torch.tensor(counts, dtype=torch.long),
            "node_offset": torch.tensor(node_offsets, dtype=torch.long),
            "surface_offset": torch.tensor(surface_offsets, dtype=torch.long),
            "reference_energy": scalar[:, 0],
            "reference_volume": scalar[:, 1],
            "classical_reference_volume": scalar[:, 2],
            "lower": scalar[:, 3],
            "upper": scalar[:, 4],
            "temperatures": torch.from_numpy(temperatures.copy()),
            "positive": torch.from_numpy(positive),
            "log_t": torch.from_numpy(log_t),
            "weights": torch.from_numpy(weights),
        }
        self.max_nodes = max(counts) if counts else 1

    def _start_pool(self) -> None:
        self.close()
        _WORKER.update(
            provider=self.provider,
            dataset=self.dataset,
            materials=self.materials,
            temperatures=self.temperatures,
        )
        if self.processes > 1:
            self._pool = mp.get_context("fork").Pool(self.processes)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def _rows(
        self, slot: torch.Tensor, t: torch.Tensor, pressure: torch.Tensor, classical: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Node volumes, potentials F + PV and entropies [rows, max_nodes] of the states, and their node counts."""

        table = self._table
        count = table["count"][slot]
        offsets = torch.arange(self.max_nodes)
        mask = offsets[None, :] < count[:, None]
        last = torch.clamp(count - 1, min=0)[:, None]
        node = table["node_offset"][slot][:, None] + torch.minimum(offsets[None, :], last)
        volume = table["volume"][node]
        energy = table["energy"][node]
        if classical:
            temperature = table["temperatures"][t][:, None]
            log_t = table["log_t"][t][:, None]
            positive = table["positive"][t][:, None]
            log_theta = table["log_theta"][node]
            free = torch.where(positive, (_THREE_KB * temperature) * (log_theta - log_t), 0.0)
            entropy = torch.where(positive, _THREE_KB * ((1.0 + log_t) - log_theta), 0.0)
            helmholtz = energy + free
        else:
            surface = (
                table["surface_offset"][slot][:, None]
                + t[:, None] * count[:, None]
                + torch.minimum(offsets[None, :], last)
            )
            helmholtz = energy + table["free"][surface]
            entropy = table["entropy"][surface]
        potential = helmholtz + (volume * pressure[:, None]) * EV_A3_PER_GPA
        volume = torch.where(mask, volume, torch.full_like(volume, math.inf))
        potential = torch.where(mask, potential, torch.full_like(potential, math.inf))
        return volume, potential, entropy, count

    def _fit(
        self,
        slot: torch.Tensor,
        t: torch.Tensor,
        pressure: torch.Tensor,
        *,
        classical: bool,
        start: torch.Tensor | None = None,
    ) -> WindowFits:
        reference = "classical_reference_volume" if classical else "reference_volume"
        parts = []
        for begin in range(0, max(slot.numel(), 1), MAX_FIT_ROWS):
            part = slice(begin, begin + MAX_FIT_ROWS)
            volume, potential, _entropy, count = self._rows(slot[part], t[part], pressure[part], classical)
            # fit_windows masks the padded nodes by their count.
            parts.append(
                fit_windows(
                    torch.where(torch.isfinite(volume), volume, torch.zeros_like(volume)),
                    torch.where(torch.isfinite(potential), potential, torch.zeros_like(potential)),
                    count,
                    self._table[reference][slot[part]],
                    self._table["reference_energy"][slot[part]],
                    start=None if start is None else start[part],
                )
            )
        return WindowFits(*(torch.cat(values) for values in zip(*parts, strict=True)))

    def _inside(self, slot: torch.Tensor, volume: torch.Tensor) -> torch.Tensor:
        """Whether equilibrium volumes lie in the volume window."""

        return (self._table["lower"][slot] <= volume) & (volume <= self._table["upper"][slot])

    def _states(
        self, epoch: int, items: list[tuple[int, int]], count: int
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Temperature indices and pressures [items, count] of the first states of each draw."""

        size = max(1, len(items) // (4 * self.processes) + 1)
        tasks = [(epoch, items[i : i + size], count) for i in range(0, len(items), size)]
        parts = map(_states_task, tasks) if self._pool is None else self._pool.map(_states_task, tasks)
        indices, pressures = zip(*parts, strict=True)
        return np.concatenate(indices), np.concatenate(pressures)

    def evaluate_epoch(self, epoch: int, draws: Sequence[tuple[int, int]]) -> list[tuple[Any, ...]]:
        """The entries that precompute_training_queries.evaluate_draws makes for the ``(row, position)`` draws."""

        self.provider.set_epoch(epoch)
        missing = sorted({int(row) for row, _ in draws} - set(self.materials))
        if missing:
            self.prepare(missing)
        fitted, failed = [], []
        for row, position in draws:
            group = fitted if self.materials[int(row)].fitted else failed
            group.append((int(row), int(position)))
        return self._static_failures(epoch, failed) + self._regular(epoch, fitted)

    def _entry(
        self, item: tuple[int, int], result: dict[str, npt.NDArray[Any]], counters: list[int]
    ) -> tuple[Any, ...]:
        """(position, row, material id, number of quantum queries, arrays, counter increments) of a draw."""

        row, position = item
        return position, row, self.materials[row].material_id, self.queries, result, counters

    def _static_failures(self, epoch: int, items: list[tuple[int, int]]) -> list[tuple[Any, ...]]:
        """Entries without labels of the draws whose reference fit failed."""

        if not items:
            return []
        indices, pressures = self._states(epoch, items, self.queries)
        total = self.queries + self.classical
        entries = []
        for item, index, pressure in zip(items, indices, pressures, strict=True):
            t = self.temperatures[index].astype(np.float32)
            p = pressure.astype(np.float32)
            result = {
                "query_temperature_K": np.concatenate((t, t[: self.classical])),
                "query_pressure_GPa": np.concatenate((p, p[: self.classical])),
                "targets": np.full((total, N_FIELDS), np.nan, dtype=np.float32),
                "target_valid": np.zeros((total, N_FIELDS), dtype=np.bool_),
                "query_generation_failed": np.arange(total) < self.queries,
            }
            entries.append(self._entry(item, result, [0, self.queries, 1, 0]))
        return entries

    def _labels(
        self,
        slot: torch.Tensor,
        t: torch.Tensor,
        pressure: torch.Tensor,
        central: WindowFits,
        accepted: torch.Tensor,
        *,
        classical: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Targets [rows, 6] and validity of states with the equilibrium fits ``central``.

        G, V and B come from every finite fit, the entropy and the stencil derivatives only from ``accepted`` states.
        """

        targets = torch.full((slot.numel(), N_FIELDS), math.nan, dtype=torch.float64)
        valid = torch.zeros((slot.numel(), N_FIELDS), dtype=torch.bool)
        finite = central.finite
        energy0, bulk, _derivative, volume0 = central.parameters.unbind(1)
        for column, values in (
            (0, energy0 - self._table["reference_energy"][slot]),
            (1, volume0),
            (4, bulk * GPA_PER_EV_A3),
        ):
            targets[:, column] = torch.where(finite, values, targets[:, column])
            valid[:, column] = finite
        index = torch.nonzero(accepted).flatten()
        if index.numel() == 0:
            return targets, valid
        s, tt, pp = slot[index], t[index], pressure[index]
        start = central.start[index]
        v0 = volume0[index]
        weights = self._table["weights"][tt]
        interior = (tt > 0) & (tt < self._table["temperatures"].numel() - 1)
        below = self._fit(s, tt - 1, pp, classical=classical, start=start)
        above = self._fit(s, tt + 1, pp, classical=classical, start=start)
        stencil = interior & below.valid & above.valid
        v_below, v_above = below.parameters[:, 3], above.parameters[:, 3]

        def entropy_at(state: torch.Tensor, equilibrium: torch.Tensor) -> torch.Tensor:
            volume, _potential, values, count = self._rows(s, state, pp, classical)
            return interpolate_volume_property(volume, values, count, equilibrium)

        entropy = entropy_at(tt, v0)
        expansion = _dot3(weights, v_below, v0, v_above) / v0
        entropy_slope = _dot3(weights, entropy_at(tt - 1, v_below), entropy, entropy_at(tt + 1, v_above))
        heat = self._table["temperatures"][tt] * entropy_slope
        defined = torch.ones_like(stencil)
        for column, values, usable in ((2, entropy, defined), (5, expansion, stencil), (3, heat, stencil)):
            usable = usable & torch.isfinite(values)
            targets[index, column] = torch.where(usable, values, targets[index, column])
            valid[index, column] = usable
        return targets, valid

    def _choose_states(self, epoch: int, items: list[tuple[int, int]], slots: torch.Tensor) -> _States:
        """Run the resample loop of ``CachedResponseProvider._training_queries`` for all draws."""

        queries, attempts = self.queries, self.attempts
        draws, most = len(items), queries * attempts
        generated = min(FIRST_STATES, most)

        def zeros(*shape: int, dtype: torch.dtype = torch.long) -> torch.Tensor:
            return torch.zeros((draws, *shape), dtype=dtype)

        def sample(rows: list[int], count: int) -> None:
            indices, pressures = self._states(epoch, [items[row] for row in rows], count)
            t_all[rows, :count] = torch.from_numpy(indices)
            p_all[rows, :count] = torch.from_numpy(pressures)

        t_all, p_all = zeros(most), zeros(most, dtype=torch.float64)
        sample(list(range(draws)), generated)
        fits_all: WindowFits | None = None
        acceptable, outside = zeros(most, dtype=torch.bool), zeros(most, dtype=torch.bool)
        query, attempt, first_attempt = zeros(), zeros(), zeros()
        retries, rejected = zeros(), zeros()
        chosen, accepted = zeros(queries), zeros(queries, dtype=torch.bool)
        done = zeros(dtype=torch.bool)
        column = 0
        while not bool(done.all()):
            stop = min(column + ROUND_STATES, most)
            active = torch.nonzero(~done).flatten()
            if stop > generated:
                sample(active.tolist(), most)
                generated = most
            d = active.repeat_interleave(stop - column)
            k = torch.arange(column, stop).repeat(active.numel())
            fits = self._fit(slots[d], t_all[d, k], p_all[d, k], classical=False)
            self.equilibrium_fits += int(d.numel())
            inside = self._inside(slots[d], fits.parameters[:, 3])
            acceptable[d, k] = fits.finite & inside
            outside[d, k] = fits.finite & ~inside
            if fits_all is None:
                fits_all = WindowFits(*(zeros(most, *values.shape[1:], dtype=values.dtype) for values in fits))
            for stored, values in zip(fits_all, fits, strict=True):
                stored[d, k] = values
            for state in range(column, stop):
                live = ~done
                accept = acceptable[:, state] & live
                fail = live & ~accept
                first_attempt = torch.where(live & (attempt == 0), torch.full_like(attempt, state), first_attempt)
                rejected = rejected + (live & outside[:, state]).long()
                retries = retries + (fail & (attempt + 1 < attempts)).long()
                record = accept | (fail & (attempt + 1 >= attempts))
                rows = torch.nonzero(record).flatten()
                # A query that runs out of attempts keeps its first one.
                keep = torch.where(accept, torch.full_like(attempt, state), first_attempt)
                chosen[rows, query[rows]] = keep[rows]
                accepted[rows, query[rows]] = accept[rows]
                query = query + record.long()
                attempt = torch.where(record, torch.zeros_like(attempt), torch.where(live, attempt + 1, attempt))
                done = done | (query >= queries)
            column = stop
        d = torch.arange(draws)[:, None]
        fits = WindowFits(*(values[d, chosen].flatten(0, 1) for values in fits_all))
        return _States(t_all[d, chosen], p_all[d, chosen], fits, accepted, retries, rejected)

    def _regular(self, epoch: int, items: list[tuple[int, int]]) -> list[tuple[Any, ...]]:
        self.equilibrium_fits = 0
        if not items:
            return []
        draws = len(items)
        slots = torch.tensor([self._slots[row] for row, _ in items], dtype=torch.long)
        states = self._choose_states(epoch, items, slots)
        slot = slots.repeat_interleave(self.queries)
        t, pressure = states.temperature.flatten(), states.pressure.flatten()
        accepted, rejected = states.accepted.flatten(), states.outside
        targets, valid = self._labels(slot, t, pressure, states.fits, accepted, classical=False)
        temperature32 = self._table["temperatures"][t].to(torch.float32)
        pressure32 = pressure.to(torch.float32)
        blocks = [(temperature32, pressure32, targets, valid & accepted[:, None], ~accepted)]
        if self.classical:
            # Classical queries at the first quantum states, with their pressures in single precision.
            first = torch.arange(slot.numel()).reshape(draws, -1)[:, : self.classical].flatten()
            slot, t, pressure = slot[first], t[first], pressure32[first].to(torch.float64)
            fits = self._fit(slot, t, pressure, classical=True)
            usable = torch.isfinite(self._table["classical_reference_volume"][slot])
            fits = fits._replace(valid=fits.valid & usable, finite=fits.finite & usable)
            inside = self._inside(slot, fits.parameters[:, 3])
            targets, valid = self._labels(slot, t, pressure, fits, fits.finite & inside, classical=True)
            outside = fits.finite & ~inside
            rejected = rejected + outside.reshape(draws, -1).sum(1)
            no_failure = torch.zeros_like(outside)
            blocks.append(
                (temperature32[first], pressure32[first], targets, valid & ~outside[:, None], no_failure)
            )
        columns = [
            torch.cat([part.reshape(draws, -1, *part.shape[1:]) for part in parts], 1)
            for parts in zip(*blocks, strict=True)
        ]
        columns[2] = columns[2].to(torch.float32)
        arrays = dict(zip(QUERY_ARRAYS, (column.numpy() for column in columns), strict=True))
        exhausted = (~states.accepted).sum(1)
        counters = torch.stack((states.retries, exhausted, torch.zeros_like(exhausted), rejected), 1).tolist()
        return [
            self._entry(item, {name: values[i] for name, values in arrays.items()}, counters[i])
            for i, item in enumerate(items)
        ]
