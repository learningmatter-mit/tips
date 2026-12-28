"""microUMA in PyTorch: model loading and an ASE calculator, on CPU or GPU without compiled code.

It evaluates the same network as the native CUDA core (:mod:`tips.microuma.native`), which is faster in molecular
dynamics. Forces are ``-dE/dx`` [eV/A] and the stress is ``dE/(V d strain)`` [eV/A^3] in ASE's Voigt order
``xx, yy, zz, yz, xz, xy``.

A model is two files (:func:`tips.microuma.pretrained.pretrained_model_path`): ``<name>.json`` with the sizes of the
network (:class:`tips.microuma.config.MicroUMAConfig`), and ``<name>.safetensors`` with its tensors.
"""

from __future__ import annotations

import json
import os
from typing import Any, ClassVar

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from .config import MicroUMAConfig
from .model import Graph, MicroUMA
from .neighbors import ase_graph
from .pretrained import pretrained_model_path


def load_model(
    name: str = "omat-uma50",
    *,
    directory: str | os.PathLike[str] | None = None,
    device: str | torch.device = "cpu",
) -> MicroUMA:
    """Load a model of ``models.json`` onto ``device``."""

    from safetensors.torch import load_file

    config_file = pretrained_model_path(name, artifact="torch_config", directory=directory)
    state_file = pretrained_model_path(name, artifact="torch_state", directory=directory)
    model = MicroUMA(MicroUMAConfig.from_record(json.loads(config_file.read_text(encoding="utf-8"))))
    model.load_state_dict(load_file(state_file))
    return model.requires_grad_(False).eval().to(device)


def atoms_graph(
    atoms: Any, cutoff: float, device: str | torch.device, dtype: torch.dtype = torch.float32
) -> Graph:
    """The model input of one periodic structure, with ASE's neighbor list."""

    if not np.all(atoms.pbc):
        raise ValueError("microUMA evaluates 3D-periodic structures only")
    edge_index, offsets = ase_graph(atoms, cutoff)
    return Graph(
        z=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
        pos=torch.as_tensor(atoms.positions, dtype=dtype, device=device),
        cell=torch.as_tensor(atoms.cell.array, dtype=dtype, device=device).unsqueeze(0),
        atom_batch=torch.zeros(len(atoms), dtype=torch.long, device=device),
        edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=device),
        edge_offsets=torch.as_tensor(offsets, dtype=dtype, device=device),
    )


def evaluate(model: MicroUMA, atoms: Any) -> dict[str, Any]:
    """Energy [eV], forces [eV/A] and stress [eV/A^3, Voigt] of one structure, in the precision of the model."""

    parameter = next(model.parameters())
    graph = atoms_graph(atoms, float(model.config.cutoff), parameter.device, parameter.dtype)
    with torch.enable_grad():
        positions = graph.pos.requires_grad_(True)
        strain = positions.new_zeros((graph.num_graphs, 6), requires_grad=True)
        energy = model(graph, strain)
        position_gradient, strain_gradient = torch.autograd.grad(energy.sum(), (positions, strain))
    volume = torch.linalg.det(graph.cell).abs()
    if bool(torch.any(volume <= torch.finfo(volume.dtype).eps)):
        raise ValueError("the stress requires a cell with a nonzero volume")
    stress = strain_gradient / volume.unsqueeze(-1)
    return {
        "energy": float(energy.detach().sum().double().item()),
        "forces": (-position_gradient).double().cpu().numpy(),
        "stress": stress[0].double().cpu().numpy(),
    }


class MicroUMACalculator(Calculator):
    """ASE calculator of the PyTorch model."""

    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        model: MicroUMA | None = None,
        *,
        name: str = "omat-uma50",
        directory: str | os.PathLike[str] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model if model is not None else load_model(name, directory=directory, device=device)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        result = evaluate(self.model, self.atoms)
        self.results = {**result, "free_energy": result["energy"]}


__all__ = ["MicroUMACalculator", "atoms_graph", "evaluate", "load_model"]
