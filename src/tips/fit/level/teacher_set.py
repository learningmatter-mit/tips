"""The structures of a base member's stored adapter inputs with the static targets of an r2SCAN teacher, for fits of the
experimental adapter without its trunk."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tips.fit.level.cache_inputs import (
    SOURCES,
    batches,
    chunk_embeddings,
    chunk_graphs,
    select_structures,
    structure_atoms,
    structure_graph,
)
from tips.fit.level.stored import task_files
from tips.model import (
    ANHARMONIC_OFFSET_COLUMN,
    ModelConfig,
    ThermoModel,
    direct_head_inputs,
    encode_regions,
    uma_invariants,
)
from tips.thermo import ThermoCoefficients

NEIGHBORHOOD_INPUTS = ("local_composition", "local_instability_logit", "local_softness", "local_mean_composition",
                       "local_mean_inputs", "atom_lattice")  # ThermoCoefficients fields


def structure_compositions(numbers: np.ndarray, node_ptr: np.ndarray) -> list[str]:
    """Each structure's composition "Z:fraction ..." (fractions rounded to 1e-4)."""

    keys = []
    for k in range(len(node_ptr) - 1):
        counts = Counter(numbers[node_ptr[k] : node_ptr[k + 1]].tolist())
        total = sum(counts.values())
        keys.append(" ".join(f"{z}:{counts[z] / total:.4f}" for z in sorted(counts)))
    return keys


class TeacherSet:
    """The structures of the stored inputs in ``inputs_dir`` (extract_adapter_inputs) that are in ``splits``, on
    ``device``, with the targets in ``targets_dir``/targets.parquet.

    static_target (eV/atom) is the teacher's energy minus the PBE energy and the baseline of the elements. hubbard_part
    is its +U part, and pressure_target (GPa) is -P of the teacher at the PBE cell. ``fit`` marks the structures to
    train on: valid ones of the training split (at most ``max_train`` of them) that are not in ``exclude``.
    ``uma_config`` adds the UMA invariants to the features. ``level_model`` is a base with an r2SCAN overlay, whose raw
    outputs the coefficients then hold."""

    # Inputs that set_neighborhood_inputs adds.
    r2scan = local_composition = local_instability_logit = local_softness = None
    local_mean_composition = local_mean_inputs = atom_lattice = None
    level_pending = False  # the overlay outputs are missing until then

    def __init__(self, inputs_dir: str | Path, targets_dir: str | Path, device: torch.device,
                 splits: tuple[str, ...] = ("train", "validation", "test"), max_train: int = 0, seed: int = 0,
                 uma_config: ModelConfig | None = None, exclude: set[str] = frozenset(),
                 level_model: ThermoModel | None = None):
        parts = [torch.load(path, weights_only=False) for path in task_files(inputs_dir, ".pt")]
        targets = pd.read_parquet(Path(targets_dir) / "targets.parquet").set_index("material_id")
        targets = targets.loc[[str(m) for part in parts for m in part["material_id"]]].reset_index()
        targets["chunk_path"] = [str(path) for part in parts for path in part["chunk_path"]]
        targets["chunk_row"] = torch.cat([part["chunk_row"] for part in parts]).numpy()
        keep = targets.split.isin(splits).to_numpy().copy()
        if max_train:
            train = np.flatnonzero(keep & (targets.split == "train").to_numpy())
            keep[np.random.default_rng(seed).permutation(train)[max_train:]] = False
        structures = np.flatnonzero(keep)
        counts = torch.cat([part["node_ptr"].diff() for part in parts])
        atoms = structure_atoms(torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(counts, 0)]), structures)

        def gather(name: str, index: torch.Tensor = atoms) -> torch.Tensor:
            return torch.cat([part[name] for part in parts]).index_select(0, index).to(device)

        self.device = device
        self.features = gather("features")  # layer-normalized head inputs
        self.invariants = None
        if uma_config is not None:
            self.invariants = torch.cat([uma_invariants(torch.from_numpy(chunk_embeddings(path)).to(device), uma_config)
                                         for path in targets.chunk_path.unique()]).index_select(0, atoms.to(device))
        self.zero, self.eos, self.reference = (gather(name) for name in ("zero", "eos", "reference"))
        self.numbers = gather("atomic_numbers").to(torch.long)
        self.logit = gather("logit", torch.as_tensor(structures))
        self.counts = counts[structures]
        self.node_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(self.counts, 0)])
        self.level_pending = level_model is not None and level_model.head.r2scan is not None

        self.frame = frame = targets.iloc[structures].reset_index(drop=True)
        self.split = frame.split.to_numpy()
        self.valid = frame.valid.to_numpy().astype(bool)
        self.fit = self.valid & (self.split == "train") & ~frame.material_id.isin(exclude).to_numpy()
        self.keys = structure_compositions(self.numbers.cpu().numpy(), self.node_ptr.numpy())

        def tensor(values) -> torch.Tensor:
            return torch.tensor(np.asarray(values, dtype=np.float32), device=device)

        self.static_target = tensor(frame.y_eV_per_atom - frame.baseline_elements_eV_per_atom)
        self.hubbard_part = self.static_target - tensor(frame.dE_target_eV_per_atom)
        self.pressure_target = tensor(frame.p_target_GPa)
        fitted = np.flatnonzero(self.fit)
        groups = pd.Series(fitted).groupby(np.asarray(self.keys, dtype=object)[fitted]).apply(list)
        self.polymorph_groups = [np.asarray(g) for g in groups if len(g) >= 2]  # fitted structures of a composition

    def __len__(self) -> int:
        return len(self.counts)

    def atom_indices(self, index: np.ndarray) -> torch.Tensor:
        """Positions of the atoms of the structures ``index`` in the per-atom arrays."""

        return structure_atoms(self.node_ptr, index).to(self.device)

    def batch(self, index: np.ndarray):
        """(features, coefficients, atomic numbers, structure indices) of the structures ``index``."""

        if self.level_pending:
            raise ValueError("the r2SCAN overlay needs the neighborhood inputs: call set_neighborhood_inputs first")
        ids = torch.as_tensor(index, dtype=torch.long)
        atoms = self.atom_indices(index)
        coefficients = ThermoCoefficients(self.zero.index_select(0, atoms), self.eos.index_select(0, atoms),
                                          structure_graph(self.counts[ids]).to(self.device),
                                          self.reference.index_select(0, atoms),
                                          self.logit.index_select(0, ids.to(self.device)))
        extra = {name: getattr(self, name) for name in ("r2scan", *NEIGHBORHOOD_INPUTS)}
        coefficients = coefficients._replace(
            **{name: value.index_select(0, atoms) for name, value in extra.items() if value is not None})
        features = self.features.index_select(0, atoms).float()
        if self.invariants is not None:
            features = torch.cat((features, self.invariants.index_select(0, atoms).float()), dim=1)
        return features, coefficients, self.numbers.index_select(0, atoms), ids

    @torch.no_grad()
    def set_neighborhood_inputs(self, model: ThermoModel, config: ModelConfig, sources: dict = SOURCES,
                                chunk_atoms: int = 4096) -> dict:
        """Compute what the adapter of ``config`` reads of each atom's neighborhood, by running the frozen base ``model``
        on the graphs of the cache (``sources``). Also the raw outputs of its r2SCAN overlay, and with
        instability_gate_local the anharmonic offset under each atom's own gate. Returns counts and the largest
        deviations of the recomputed coefficients from the stored ones."""

        model, level = model.eval(), self.level_pending
        gate = bool(model.config.instability_gate_local)
        kept = [k for k in range(self.zero.shape[1]) if not (gate and k == ANHARMONIC_OFFSET_COLUMN)]
        n_atoms = int(self.node_ptr[-1])
        stored: dict[str, torch.Tensor] = {}
        deviation = {"zero": 0.0, "eos": 0.0, "gate_offset": 0.0}

        def store(name: str, atoms: torch.Tensor, value: torch.Tensor) -> None:
            if name not in stored:
                stored[name] = value.new_zeros((n_atoms, *value.shape[1:]))
            stored[name][atoms] = value

        def compare(name: str, new: torch.Tensor, old: torch.Tensor) -> None:
            deviation[name] = max(deviation[name], float((new - old).abs().max()))

        paths = self.frame.chunk_path.to_numpy()
        rows = self.frame.chunk_row.to_numpy().astype(np.int64)
        for path in pd.unique(paths):
            members = np.flatnonzero(paths == path)
            data = select_structures(chunk_graphs(path, sources), rows[members])
            for start, stop, inputs in batches(data, chunk_atoms, self.device):
                atoms = self.atom_indices(members[start:stop])
                z, edges = inputs["atomic_numbers"], (inputs["edge_index"], inputs["edge_vectors"])
                if not torch.equal(z, self.numbers.index_select(0, atoms)):
                    raise ValueError(f"cache chunk {path}: atomic numbers differ from the stored adapter inputs")
                state = model.trunk(**inputs)
                coefficients = model.head.coefficients(
                    state, inputs["batch"], self.reference.index_select(0, atoms), z,
                    **direct_head_inputs(inputs["embeddings"], model.config), **encode_regions(config, z, *edges),
                )
                zero, before = coefficients.zero_pressure, self.zero.index_select(0, atoms)
                compare("zero", zero[:, kept], before[:, kept])
                compare("eos", coefficients.equation_of_state, self.eos.index_select(0, atoms))
                if gate:
                    offset = zero[:, ANHARMONIC_OFFSET_COLUMN]
                    compare("gate_offset", offset, before[:, ANHARMONIC_OFFSET_COLUMN])
                    store("gate_offset", atoms, offset.to(self.zero.dtype))
                if level:
                    store("r2scan", atoms, coefficients.r2scan)
                for name in NEIGHBORHOOD_INPUTS:
                    if getattr(coefficients, name) is not None:
                        store(name, atoms, getattr(coefficients, name))
        for name in NEIGHBORHOOD_INPUTS:
            setattr(self, name, stored.get(name))
        report = {"structures": len(self), "atoms": n_atoms, "chunks": len(pd.unique(paths)),
                  "max_dev_zero": deviation["zero"], "max_dev_eos": deviation["eos"]}
        if gate:
            self.zero = self.zero.clone()
            self.zero[:, ANHARMONIC_OFFSET_COLUMN] = stored["gate_offset"]
            report["max_gate_offset_change"] = deviation["gate_offset"]
        if level:
            self.r2scan = stored["r2scan"]
            self.level_pending = False
        return report

    def invariant_statistics(self, seed: int = 0, sample: int = 500_000) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and standard deviation (at least 1e-3) of each invariant over at most ``sample`` fitted atoms."""

        atoms = structure_atoms(self.node_ptr, np.flatnonzero(self.fit))
        generator = torch.Generator().manual_seed(seed)
        atoms = atoms[torch.randperm(len(atoms), generator=generator)[:sample]].to(self.device)
        values = self.invariants.index_select(0, atoms).float()
        return values.mean(0), values.std(0).clamp_min(1e-3)
