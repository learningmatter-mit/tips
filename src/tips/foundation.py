"""The frozen foundation model UMA: atom embeddings, static energies, forces and stresses."""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from .batched_mole import install as install_batched_mole
from .batched_mole import installed as batched_mole_installed
from .batched_mole import uninstall as uninstall_batched_mole

if TYPE_CHECKING:
    from ase import Atoms


# UMA-S 1.1 in fairchem's pretrained registry, the foundation of every TIP model.
DEFAULT_FOUNDATION_MODEL = "uma-s-1p1"
DEFAULT_FOUNDATION_TASK = "omat"
# Environment variable with a local checkpoint file, used in place of the registry's download.
FOUNDATION_CHECKPOINT_ENVIRONMENT = "TIPS_FOUNDATION_CHECKPOINT"
# Environment variable that keeps fairchem's own MoLE layers when it is 0.
BATCHED_MOLE_ENVIRONMENT = "TIPS_BATCHED_MOLE"


@dataclass(frozen=True, slots=True)
class FrozenBatch:
    """Embeddings and static energies of a batch of structures (:meth:`FrozenFoundation.encode`).

    - ``embeddings``: final-layer node embeddings, ``[atoms, channels, 128]``;
    - ``batch``: structure index of each atom, ``[atoms]``;
    - ``atom_counts``: atoms per structure, ``[B]``;
    - ``static_energy_eV``: energy per structure, ``[B]``;
    - ``block_embeddings``: outputs of the requested backbone blocks, each ``[atoms, channels, 128]``.
    """

    embeddings: Tensor
    batch: Tensor
    atom_counts: Tensor
    static_energy_eV: Tensor
    block_embeddings: tuple[Tensor, ...] = ()


class FrozenFoundation:
    """UMA from fairchem, with access to its internal embeddings.

    - ``model_name``, ``task_name``: the model in fairchem's pretrained registry and its task. The registry downloads
      ``uma-s-1p1`` from the Hugging Face repository facebook/UMA, whose license must be accepted there, with a
      Hugging Face token;
    - ``cache_dir``: download folder (default: ``FAIRCHEM_CACHE_DIR`` or ``~/.cache/fairchem``);
    - ``checkpoint``: a local checkpoint file to load without the registry (default: ``TIPS_FOUNDATION_CHECKPOINT``).
      It lacks the reference energies of isolated atoms, which TIP does not use;
    - ``derivatives``: False skips the force and stress derivatives in :meth:`encode`, which are most of its cost.
      :meth:`calculator` and :meth:`evaluate` always compute them;
    - ``batched_mole``: use the faster layers of :mod:`tips.batched_mole` (default: on unless ``TIPS_BATCHED_MOLE=0``).
      An unsupported fairchem version keeps its own layers.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_FOUNDATION_MODEL,
        task_name: str = DEFAULT_FOUNDATION_TASK,
        device: str | torch.device = "cuda",
        cache_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
        internal_graph_version: int = 2,
        derivatives: bool = True,
        batched_mole: bool | None = None,
    ) -> None:
        cache = None
        if cache_dir is not None:
            cache = Path(cache_dir).expanduser().resolve()
            cache.mkdir(parents=True, exist_ok=True)
            # fairchem reads this at import time.
            os.environ["FAIRCHEM_CACHE_DIR"] = str(cache)
        if checkpoint is None and os.environ.get(FOUNDATION_CHECKPOINT_ENVIRONMENT, "").strip():
            checkpoint = os.environ[FOUNDATION_CHECKPOINT_ENVIRONMENT].strip()

        from fairchem.core import pretrained_mlip
        from fairchem.core.datasets import data_list_collater
        from fairchem.core.datasets.atomic_data import AtomicData
        from fairchem.core.units.mlip_unit import load_predict_unit
        from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

        settings = InferenceSettings(
            tf32=False,
            activation_checkpointing=False,
            merge_mole=False,
            compile=False,
            external_graph_gen=False,
            internal_graph_gen_version=int(internal_graph_version),
        )
        if checkpoint is not None:
            path = Path(checkpoint).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"foundation checkpoint {path} not found")
            self.predictor = load_predict_unit(path, inference_settings=settings, device=str(device))
        else:
            options = {} if cache is None else {"cache_dir": str(cache)}
            self.predictor = pretrained_mlip.get_predict_unit(
                model_name=model_name, inference_settings=settings, device=str(device), **options
            )
        self.predictor.move_to_device()
        wrapped = self.predictor.model
        self.model = wrapped.module if hasattr(wrapped, "module") else wrapped
        self.backbone = self.model.backbone
        self.model_name = str(model_name)
        self.task_name = str(task_name)
        self.device = torch.device(device)
        self.cache_dir = cache
        self.checkpoint = None if checkpoint is None else Path(checkpoint).expanduser()
        self.derivatives = bool(derivatives)
        self._atomic_data = AtomicData
        self._collate = data_list_collater
        self._calculator: Any = None
        if batched_mole is None:
            batched_mole = os.environ.get(BATCHED_MOLE_ENVIRONMENT, "1").strip() != "0"
        self.set_batched_mole(batched_mole)

    @property
    def batched_mole(self) -> bool:
        """Whether the predictor uses the batched layers of :mod:`tips.batched_mole`."""

        return batched_mole_installed(self.model)

    def set_batched_mole(self, enabled: bool) -> bool:
        """Switch the batched layers on or off. Returns whether they are on (never with an unsupported fairchem)."""

        if enabled:
            install_batched_mole(self.model)
        else:
            uninstall_batched_mole(self.model)
        return self.batched_mole

    def _to_atomic_data(self, atoms: Atoms) -> Any:
        self.predictor.validate_atoms_data(atoms, self.task_name)
        return self._atomic_data.from_ase(
            atoms,
            max_neigh=self.backbone.max_neighbors,
            radius=self.backbone.cutoff,
            task_name=self.task_name,
            r_edges=False,
            r_data_keys=["spin", "charge"],
        )

    def encode(
        self, structures: Sequence[Atoms], *, channels: int = 4, blocks: Sequence[int] = ()
    ) -> FrozenBatch:
        """Embeddings and static energies from one forward pass.

        ``channels`` is the number of spherical-harmonic components kept: 4 for ``l <= 1``, 9 for ``l <= 2``.
        ``blocks`` are the 0-based indices of the backbone blocks to return in ``FrozenBatch.block_embeddings``.
        """

        if not structures:
            raise ValueError("at least one structure is required")
        atom_counts = torch.tensor([len(atoms) for atoms in structures], dtype=torch.long)
        if bool((atom_counts <= 0).any()):
            raise ValueError("structures must contain at least one atom")
        requested = tuple(int(block) for block in blocks)
        block_count = len(self.backbone.blocks)
        if any(block < 0 or block >= block_count for block in requested):
            raise ValueError(f"blocks must lie in [0, {block_count}), got {requested}")
        data = self._collate([self._to_atomic_data(atoms) for atoms in structures], otf_graph=True)

        captured: dict[int | str, Tensor] = {}

        def capture(key: int | str) -> Any:
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                captured[key] = output["node_embedding"] if key == "final" else output

            return hook

        handles = [self.backbone.register_forward_hook(capture("final"))]
        handles.extend(
            self.backbone.blocks[block].register_forward_hook(capture(block))
            for block in dict.fromkeys(requested)
        )
        try:
            prediction = self.predictor.predict(data) if self.derivatives else self._energies(data)
        finally:
            for handle in handles:
                handle.remove()
        embedding = captured["final"]
        if embedding.ndim != 3 or embedding.shape[1] < channels or embedding.shape[2] != 128:
            raise RuntimeError(
                f"unexpected frozen embedding shape; expected [atoms, at least {channels}, 128], "
                f"got {tuple(embedding.shape)}"
            )
        energy = prediction["energy"].detach().reshape(-1)
        if energy.numel() != len(structures):
            raise RuntimeError("foundation energy batch length mismatch")
        batch = torch.repeat_interleave(
            torch.arange(len(structures), device=embedding.device),
            atom_counts.to(device=embedding.device),
        )
        return FrozenBatch(
            embeddings=embedding[:, :channels, :].detach().float(),
            batch=batch.long(),
            atom_counts=atom_counts.to(device=embedding.device),
            static_energy_eV=energy.to(device=embedding.device, dtype=torch.float32),
            block_embeddings=tuple(
                captured[block][:, :channels, :].detach().float() for block in requested
            ),
        )

    def _energies(self, data: Any) -> dict[str, Tensor]:
        """``predictor.predict(data)["energy"]`` without the force and stress derivatives.

        The steps of ``MLIPPredictUnit.predict`` for the energy tasks, with force and stress regression switched off
        for this forward. Autograd stays on, so that the same kernels run (fairchem's no-grad path is slower).
        """

        from fairchem.core.units.mlip_unit.single_atom_patch import (
            single_atom_prediction_from_lookup,
        )
        from fairchem.core.units.mlip_unit.utils import tf32_context_manager

        unit = self.predictor
        if not unit.lazy_model_intialized:
            unit._lazy_init(data)
        model = unit.model.module
        if not model.supports_single_atoms and (
            single_atom_prediction_from_lookup(
                data=data, atom_refs=unit.atom_refs, tasks=unit.tasks, device=unit.device
            )
            is not None
        ):
            return unit.predict(data)  # isolated atoms come from a lookup table
        inputs = data.to(unit.device).clone()
        dtype = unit.inference_settings.base_precision_dtype
        for key, value in inputs:
            if torch.is_tensor(value) and value.is_floating_point():
                inputs[key] = value.to(dtype)
        model.on_predict_check(inputs)
        configs = {
            id(config): config
            for config in (getattr(module, "regress_config", None) for module in model.modules())
            if config is not None
        }
        saved = [(config, config.forces, config.stress) for config in configs.values()]
        tf32 = tf32_context_manager() if unit.inference_settings.tf32 else nullcontext()
        try:
            for config, _, _ in saved:
                config.forces, config.stress = False, False
            with torch.enable_grad(), tf32:
                output = unit.model(inputs)
        finally:
            for config, forces, stress in saved:
                config.forces, config.stress = forces, stress
        values: dict[str, Tensor] = {}
        energies = []
        for index, dataset in enumerate(inputs.dataset):
            task = next(
                task for task in unit.dataset_to_tasks[dataset] if task.property == "energy"
            )
            if task.name not in values:
                value = task.normalizer.denorm(output[task.name][task.property])
                if task.element_references is not None:
                    value = task.element_references.undo_refs(inputs, value)
                values[task.name] = value.detach()
            energies.append(values[task.name][index].unsqueeze(0))
        return {"energy": torch.cat(energies)}

    def calculator(self):
        """An ASE calculator that uses the same predictor."""

        from fairchem.core import FAIRChemCalculator

        return FAIRChemCalculator(self.predictor, task_name=self.task_name)

    def evaluate(self, structures: Sequence[Atoms]) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Energy (eV), forces ``[atoms, 3]`` (eV/A) and Voigt stress ``[6]`` (eV/A^3, ASE sign) of each structure.

        One batched call that gives the results of :meth:`calculator` for each structure, to float rounding.
        """

        from ase.stress import full_3x3_to_voigt_6_stress
        from fairchem.core.calculate.ase_calculator import AllZeroUnitCellError

        items = list(structures)
        if not items:
            raise ValueError("at least one structure is required")
        if self._calculator is None:
            self._calculator = self.calculator()
        inputs = []
        for atoms in items:
            if len(atoms) == 0:
                raise ValueError("Atoms object has no atoms inside.")
            if np.all(atoms.pbc) and np.allclose(atoms.cell, 0):
                raise AllZeroUnitCellError
            self.predictor.validate_atoms_data(atoms, self.task_name)
            inputs.append(self._calculator.a2g(atoms))
        prediction = self.predictor.predict(self._collate(inputs, otf_graph=True))
        energy = prediction["energy"].detach().cpu().numpy().reshape(-1)
        forces = prediction["forces"].detach().cpu().numpy()
        stress = prediction["stress"].detach().cpu().numpy().reshape(len(items), 3, 3)
        if energy.shape != (len(items),) or forces.shape != (sum(len(atoms) for atoms in items), 3):
            raise RuntimeError("foundation prediction batch length mismatch")
        pointer = np.concatenate(([0], np.cumsum([len(atoms) for atoms in items])))
        return [
            (
                float(energy[index]),
                forces[pointer[index] : pointer[index + 1]].copy(),
                full_3x3_to_voigt_6_stress(stress[index]),
            )
            for index in range(len(items))
        ]


__all__ = [
    "DEFAULT_FOUNDATION_MODEL",
    "DEFAULT_FOUNDATION_TASK",
    "FOUNDATION_CHECKPOINT_ENVIRONMENT",
    "FrozenBatch",
    "FrozenFoundation",
]
