"""Batch and polymorph-pair samplers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from torch.utils.data import Sampler

from ..clustering import ClusterBalancedSampler
from ..data import (
    POLYMORPH_MD_ANCHOR,
    POLYMORPH_MD_PARTNER,
    POLYMORPH_QHA_ANCHOR,
    POLYMORPH_QHA_PARTNER,
    CachedQHADataset,
)


class AtomBudgetBatchSampler(Sampler[list[Any]]):
    """Pack sampler indices without exceeding atom or structure limits."""

    def __init__(
        self,
        sampler: Iterable[int | tuple[int, int]],
        node_counts: Sequence[int],
        *,
        max_atoms: int,
        max_structures: int,
        edge_counts: Sequence[int] | None = None,
        max_edges: int | None = None,
    ) -> None:
        self.sampler = sampler
        self.node_counts = tuple(int(value) for value in node_counts)
        self.max_atoms = int(max_atoms)
        self.max_structures = int(max_structures)
        self.edge_counts = (
            tuple(int(value) for value in edge_counts)
            if edge_counts is not None
            else tuple(0 for _ in self.node_counts)
        )
        self.max_edges = None if max_edges is None else int(max_edges)
        if self.max_atoms < 1 or self.max_structures < 1:
            raise ValueError("Batch limits must be positive.")
        if len(self.edge_counts) != len(self.node_counts):
            raise ValueError("Node and edge counts must have equal lengths.")
        if self.max_edges is not None and self.max_edges < 1:
            raise ValueError("The edge budget must be positive.")
        if any(value < 1 for value in self.node_counts):
            raise ValueError("Every cached structure must contain at least one atom.")
        if any(value < 0 for value in self.edge_counts):
            raise ValueError("Cached edge counts cannot be negative.")
        if any(value > self.max_atoms for value in self.node_counts):
            raise ValueError("A cached structure exceeds the configured atom budget.")
        if self.max_edges is not None and any(
            value > self.max_edges for value in self.edge_counts
        ):
            raise ValueError("A cached structure exceeds the configured edge budget.")

    def __iter__(self) -> Iterator[list[Any]]:
        # A list from the sampler (a draw and its polymorph partners) stays in one batch and counts as one structure
        # toward max_structures. All its atoms and edges count.
        batch: list[Any] = []
        units = 0
        atoms = 0
        edges = 0
        for raw_item in self.sampler:
            unit = raw_item if isinstance(raw_item, list) else [raw_item]
            rows = [int(raw[0] if isinstance(raw, tuple) else raw) for raw in unit]
            atom_count = sum(self.node_counts[row] for row in rows)
            edge_count = sum(self.edge_counts[row] for row in rows)
            exceeds_edges = self.max_edges is not None and edges + edge_count > self.max_edges
            if batch and (
                atoms + atom_count > self.max_atoms
                or exceeds_edges
                or units >= self.max_structures
            ):
                yield batch
                batch = []
                units = 0
                atoms = 0
                edges = 0
            batch.extend(unit)
            units += 1
            atoms += atom_count
            edges += edge_count
        if batch:
            yield batch

    def __len__(self) -> int:
        try:
            sample_count = len(self.sampler)  # type: ignore[arg-type]
        except TypeError:
            sample_count = len(self.node_counts)
        return math.ceil(sample_count / self.max_structures)


class _PartnerGraph:
    """Random pairs of a row and one of its partners.

    ``draw`` holds the draw probability of every row. The pair a -> b has probability proportional to
    p_a / n_a * w_ab * M^-family_balance, with p_a the draw probability of a, n_a its number of partners, w_ab the
    partner weight and M the sum of p_a / n_a * w_ab over the connected set of partners (the family).
    """

    def __init__(
        self,
        partners: Sequence[Sequence[int]],
        weights: Sequence[Sequence[float]],
        draw: np.ndarray,
        family_balance: float,
    ) -> None:
        self.partners = tuple(tuple(int(value) for value in row) for row in partners)
        # Cumulative partner weights of each row, normalized.
        self.cumulative = []
        totals = np.zeros(len(self.partners))
        for index, (options, row) in enumerate(zip(self.partners, weights, strict=True)):
            values = np.asarray(row, dtype=np.float64).reshape(-1)
            if values.size != len(options) or not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError("Every partner needs a positive finite weight.")
            total = np.cumsum(values)
            self.cumulative.append(total / total[-1] if total.size else total)
            totals[index] = total[-1] if total.size else 0.0
        paired = np.asarray([bool(options) for options in self.partners], dtype=np.bool_)
        # Probability that a draw hits a row with partners.
        self.rate = float(draw[paired].sum())
        # Cumulative distribution of the first row of a pair, None without pairs.
        self.anchors: np.ndarray | None = None
        if paired.any():
            rows = len(self.partners)
            families = self.families()
            counts = [len(self.partners[row]) for row in np.flatnonzero(paired)]
            mass = np.zeros(rows, dtype=np.float64)
            mass[paired] = draw[paired] * totals[paired] / counts
            family_mass = np.bincount(families[paired], weights=mass[paired], minlength=rows)
            anchor = np.zeros(rows, dtype=np.float64)
            anchor[paired] = mass[paired] * family_mass[families[paired]] ** -family_balance
            total = np.cumsum(anchor)
            self.anchors = total / total[-1]

    def families(self) -> np.ndarray:
        """The smallest row of each row's connected set of partners (union-find)."""

        parent = np.arange(len(self.partners))

        def root(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = int(parent[index])
            return index

        for row, options in enumerate(self.partners):
            for other in options:
                first, second = root(row), root(other)
                if first != second:
                    parent[max(first, second)] = min(first, second)
        return np.asarray([root(row) for row in range(len(self.partners))], dtype=np.int64)

    def pair(self, generator: np.random.Generator) -> tuple[int, int]:
        row = min(int(np.searchsorted(self.anchors, generator.random(), side="right")), len(self.partners) - 1)
        options = self.partners[row]
        choice = int(np.searchsorted(self.cumulative[row], generator.random(), side="right"))
        return row, options[min(choice, len(options) - 1)]


# Partners of every row, and their weights.
Partners = tuple[Sequence[Sequence[int]], Sequence[Sequence[float]]]


class _PairStream(NamedTuple):
    graph: _PartnerGraph
    # Probability that a draw is followed by a pair.
    rate: float
    # Number of the random stream, and offset of the keys in numbers of draws per epoch.
    seed: int
    key_offset: int
    # Roles of the two rows.
    roles: tuple[int, int]


class PolymorphPairSampler(Sampler[Any]):
    """Add independent polymorph pairs to the draws ``(row, position)`` of a cluster-balanced sampler.

    With the draw probability of the rows that have partners in ``md_partners``, a draw is followed by a pair
    ``(a, key, b, POLYMORPH_MD_ANCHOR), (b, key, a, POLYMORPH_MD_PARTNER)`` of :class:`_PartnerGraph` in the same batch
    unit. ``key`` is the position plus the number of draws of the epoch, so the states differ from those of every
    draw. With probability ``qha_rate``, a pair from ``qha_partners`` follows too, with its own roles and with keys
    offset by twice the number of draws. The random generators of the two streams depend on the rank.
    """

    def __init__(
        self,
        sampler: ClusterBalancedSampler,
        *,
        seed: int,
        md_partners: Partners | None = None,
        md_family_balance: float = 0.0,
        qha_partners: Partners | None = None,
        qha_family_balance: float = 0.0,
        qha_rate: float = 0.0,
    ) -> None:
        self.sampler = sampler
        self.seed = int(seed)
        # Draw probability of each row: uniform over clusters, then over the members of the cluster.
        draw = np.zeros(sum(len(rows) for rows in sampler.members.values()), dtype=np.float64)
        for rows in sampler.members.values():
            draw[rows] += 1.0 / (len(sampler.members) * rows.size)
        self.streams: list[_PairStream] = []
        if md_partners is not None:
            graph = _PartnerGraph(*md_partners, draw, md_family_balance)
            self.streams.append(_PairStream(graph, graph.rate, 23, 1, (POLYMORPH_MD_ANCHOR, POLYMORPH_MD_PARTNER)))
        if qha_partners is not None:
            graph = _PartnerGraph(*qha_partners, draw, qha_family_balance)
            roles = (POLYMORPH_QHA_ANCHOR, POLYMORPH_QHA_PARTNER)
            self.streams.append(_PairStream(graph, qha_rate, 29, 2, roles))

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self) -> Iterator[Any]:
        epoch, rank = self.sampler.epoch, self.sampler.rank
        streams = [
            (stream, np.random.default_rng(np.random.SeedSequence([self.seed, epoch, stream.seed, rank])))
            for stream in self.streams
            if stream.graph.anchors is not None
        ]
        draws = len(self.sampler) * self.sampler.world_size
        for draw in self.sampler:
            unit = [draw]
            for stream, generator in streams:
                if generator.random() < stream.rate:
                    row, partner = stream.graph.pair(generator)
                    key = stream.key_offset * draws + int(draw[1])
                    unit.append((row, key, partner, stream.roles[0]))
                    unit.append((partner, key, row, stream.roles[1]))
            yield unit


def partner_rows(
    material_ids: Sequence[str], partners: Mapping[str, Sequence[str]], weights: Mapping[str, Sequence[float]]
) -> Partners:
    """The rows and weights of each material's partners that have a training row."""

    row_of = {material: index for index, material in enumerate(material_ids)}
    rows: list[list[int]] = []
    row_weights: list[list[float]] = []
    for material in material_ids:
        kept = [
            (row_of[other], float(weight))
            for other, weight in zip(partners.get(material, ()), weights.get(material, ()), strict=True)
            if other in row_of
        ]
        rows.append([row for row, _ in kept])
        row_weights.append([weight for _, weight in kept])
    return rows, row_weights


def _cached_counts(dataset: CachedQHADataset, pointer: str) -> tuple[int, ...]:
    """Length of every row's slice in a chunk pointer array, without loading the features."""

    counts: list[int] = []
    for row in dataset.rows:
        pointers = dataset._chunk(str(row["chunk_path"]))[pointer]
        index = int(row["chunk_row"])
        counts.append(int(pointers[index + 1] - pointers[index]))
    return tuple(counts)


def cached_node_counts(dataset: CachedQHADataset) -> tuple[int, ...]:
    return _cached_counts(dataset, "node_ptr")


def cached_edge_counts(dataset: CachedQHADataset) -> tuple[int, ...]:
    return _cached_counts(dataset, "edge_ptr")
