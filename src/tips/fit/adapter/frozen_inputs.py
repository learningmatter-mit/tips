"""The frozen base model's inputs to the experimental adapter, computed once per structure."""

from __future__ import annotations

from collections import defaultdict

import torch

from tips.fit.level.teacher_set import TeacherSet
from tips.model import ModelConfig, ThermoModel, direct_head_inputs, encode_regions, uma_invariants
from tips.thermo import ThermoCoefficients

# Fields of ThermoCoefficients that FrozenInputs keeps as attributes, None where the model does not need them.
OPTIONAL_FIELDS = ("r2scan", "local_composition", "local_instability_logit", "local_softness",
                   "local_mean_composition", "local_mean_inputs", "atom_lattice")
CACHE_STRUCTURES = 30_000  # structures of cache_structures


def cache_structures(base: ThermoModel, args, config: ModelConfig, device: torch.device) -> TeacherSet:
    """The cache structures of --distill-inputs and --distill-targets with the inputs of the adapter of ``config``."""

    cache = TeacherSet(args.distill_inputs, args.distill_targets, device, splits=("train",),
                       max_train=CACHE_STRUCTURES, seed=args.seed,
                       uma_config=config if config.adapter_uma_inputs else None, level_model=base)
    if config.neighborhood_inputs:
        cache.set_neighborhood_inputs(base, config)
    return cache


class FrozenInputs:
    """The frozen base model's head inputs and coefficients of every structure, kept on the device.

    ``config`` (default: of ``model``) is the configuration of the model with the adapter that takes the inputs: what it
    reads of each atom's neighborhood and whether it reads the UMA invariants.  A base with an r2SCAN overlay also keeps
    the overlay's raw outputs, and the adapter is fitted on the r2scan level."""

    def __init__(self, model: ThermoModel, features: dict, device: torch.device, config: ModelConfig | None = None,
                 chunk_atoms: int = 4096):
        config = model.config if config is None else config
        self.ids = list(features["polymorph_id"])
        self.index = {pid: i for i, pid in enumerate(self.ids)}
        node_ptr = features["node_ptr"].long()[: len(self.ids) + 1]
        edge_ptr = features["edge_ptr"].long()[: len(self.ids) + 1]
        self.counts = node_ptr.diff()
        static = features["static_energy_eV"][: len(self.ids)].double()
        self.static_per_atom = (static / self.counts.double()).numpy()
        self.atomic_numbers = features["atomic_numbers"].long()
        self.device = device
        blocks = defaultdict(list)  # attribute -> its value on each chunk of structures
        start = 0
        n = len(self.ids)
        with torch.no_grad():
            while start < n:
                stop = start + 1
                while stop < n and int(node_ptr[stop + 1] - node_ptr[start]) <= chunk_atoms:
                    stop += 1
                a0, a1 = int(node_ptr[start]), int(node_ptr[stop])
                e0, e1 = int(edge_ptr[start]), int(edge_ptr[stop])
                batch = torch.repeat_interleave(torch.arange(stop - start), self.counts[start:stop]).to(device)
                embeddings = features["embeddings"][a0:a1].to(device)
                numbers = self.atomic_numbers[a0:a1].to(device)
                edge_index = (features["edge_index"][:, e0:e1].long() - a0).to(device)
                edge_vectors = features["edge_vectors_A"][e0:e1].to(device)
                state = model.trunk(embeddings=embeddings, atomic_numbers=numbers, edge_index=edge_index,
                                    edge_vectors=edge_vectors, batch=batch)
                reference = features["reference_volume_A3"][a0:a1].to(device)
                coefficients = model.head.coefficients(state, batch, reference, numbers,
                                                       **direct_head_inputs(embeddings, config),
                                                       **encode_regions(config, numbers, edge_index, edge_vectors))
                chunk = {
                    "scalar": state.scalar,
                    "invariants": uma_invariants(embeddings, config) if config.adapter_uma_inputs else None,
                    "zero": coefficients.zero_pressure,
                    "eos": coefficients.equation_of_state,
                    "logit": coefficients.instability_logit,
                    **{name: getattr(coefficients, name) for name in OPTIONAL_FIELDS},
                }
                for name, value in chunk.items():
                    blocks[name].append(value)
                start = stop

        def joined(name: str) -> torch.Tensor | None:
            values = blocks[name]
            return torch.cat(values) if values and values[0] is not None else None

        self.scalar = joined("scalar")
        self.invariants = joined("invariants")
        self.zero = joined("zero")
        self.eos = joined("eos")
        self.logit = joined("logit")  # per structure
        for name in OPTIONAL_FIELDS:
            setattr(self, name, joined(name))
        self.reference = features["reference_volume_A3"].to(device)
        self.node_ptr = node_ptr

    def subset(self, pids) -> tuple[torch.Tensor, ThermoCoefficients, torch.Tensor]:
        """Head input, coefficients (graphs numbered as ``pids``) and atomic numbers of a structure subset."""

        ids = torch.as_tensor([self.index[p] for p in pids], dtype=torch.long)
        counts = self.counts[ids]
        offsets = torch.cumsum(counts, 0) - counts
        atoms = torch.repeat_interleave(self.node_ptr[ids] - offsets, counts) + torch.arange(int(counts.sum()))
        atoms = atoms.to(self.device)
        batch = torch.repeat_interleave(torch.arange(len(pids)), counts).to(self.device)
        optional = {name: getattr(self, name).index_select(0, atoms) for name in OPTIONAL_FIELDS
                    if getattr(self, name) is not None}
        coefficients = ThermoCoefficients(
            self.zero.index_select(0, atoms),
            self.eos.index_select(0, atoms),
            batch,
            self.reference.index_select(0, atoms),
            None if self.logit is None else self.logit.index_select(0, ids.to(self.device)),
            **optional,
        )
        scalar = self.scalar.index_select(0, atoms)
        if self.invariants is not None:
            scalar = torch.cat((scalar, self.invariants.index_select(0, atoms)), dim=1)
        return scalar, coefficients, self.atomic_numbers[atoms.cpu()].to(self.device)
