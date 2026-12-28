"""UMA for the quasi-harmonic labels: one new model per material and batched supercell forces.

The model runs in FP32 without TF32 and with merged mixture-of-linear-experts weights. Merged weights hold for one
composition, so every material loads the model again. The displaced supercells of a node are evaluated in batches of
at most 8 systems and ``force_batch_atoms`` atoms, reduced in proportion on GPUs with less than 139 GiB of memory and
halved after an out-of-memory error. If one supercell does not fit, activation checkpointing is switched on.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

MAXIMUM_FORCE_BATCH = 8
FULL_BATCH_MEMORY_BYTES = 139 * 1024**3  # GPU memory from which on a call has force_batch_atoms atoms


def checkpoint_path(model: dict) -> str:
    """``checkpoint_path`` of the model settings, or the file that fairchem downloads from its registry."""

    explicit = model.get("checkpoint_path")
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    from fairchem.core.calculate.pretrained_mlip import pretrained_checkpoint_path_from_name

    return str(pretrained_checkpoint_path_from_name(model["name"]))


def verify_checkpoint(path: str, expected_sha256: str | None) -> None:
    if not expected_sha256:
        return
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise RuntimeError(f"model_checkpoint_sha256_mismatch:{path}")


def configure_torch(model: dict) -> None:
    import torch

    tf32 = bool(model["inference"]["tf32"])
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def load_calculator(model: dict, path: str, device: str):
    """A fairchem calculator, after a check that it uses the requested inference settings."""

    from fairchem.core import FAIRChemCalculator
    from fairchem.core.calculate import pretrained_mlip
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    settings = dict(model["inference"])
    predict_unit = pretrained_mlip.load_predict_unit(
        path, device=device, inference_settings=InferenceSettings(**settings)
    )
    observed = predict_unit.inference_settings
    for key, expected in settings.items():
        actual = getattr(observed, key)
        if key in {"execution_mode", "base_precision_dtype"}:
            actual = str(actual).replace("torch.", "")
        if actual != expected:
            raise RuntimeError(f"calculator_inference_setting_mismatch:{key}")
    return FAIRChemCalculator(predict_unit, task_name=model["task"])


class ForceEvaluator:
    """Forces [eV/A] of displaced supercells of one material. ``batch_atoms`` 0 evaluates them one by one."""

    def __init__(self, calc, batch_atoms: int) -> None:
        self.calc = calc
        self.batch_atoms = int(batch_atoms)
        self._fitting_batch: dict[int, int] = {}

    def _enable_checkpointing(self) -> bool:
        try:
            from fairchem.core.models.uma.escn_md import (
                ESCNMD_DEFAULT_EDGE_ACTIVATION_CHECKPOINT_CHUNK_SIZE as chunk,
            )
        except ImportError:
            return False
        changed = False
        for module in self.calc.predictor.model.modules():
            if getattr(module, "activation_checkpoint_chunk_size", 0) is None:
                module.activation_checkpoint_chunk_size = chunk
                changed = True
        return changed

    def forces(self, supercells: list) -> list[np.ndarray]:
        if self.batch_atoms <= 0:
            rows = []
            for displaced in supercells:
                displaced.calc = self.calc
                rows.append(np.asarray(displaced.get_forces(), dtype=np.float64))
            return rows
        import torch
        from fairchem.core.datasets import data_list_collater

        natoms = len(supercells[0])
        budget = self.batch_atoms
        if torch.cuda.is_available():
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            budget = int(budget * min(1.0, device.total_memory / FULL_BATCH_MEMORY_BYTES))
        batch = max(1, min(MAXIMUM_FORCE_BATCH, budget // natoms, self._fitting_batch.get(natoms, MAXIMUM_FORCE_BATCH)))
        rows: list[np.ndarray] = []
        index = 0
        while index < len(supercells):
            group = supercells[index : index + batch]
            try:
                for displaced in group:
                    self.calc.predictor.validate_atoms_data(displaced, self.calc.task_name)
                data = data_list_collater([self.calc.a2g(displaced) for displaced in group], otf_graph=True)
                prediction = self.calc.predictor.predict(data)
                block = np.asarray(prediction["forces"].detach().cpu().numpy(), dtype=np.float64)
                block = block.reshape(len(group), natoms, 3)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    if not self._enable_checkpointing():
                        raise
                    continue
                batch = max(1, batch // 2)
                self._fitting_batch[natoms] = batch
                continue
            rows.extend(block)
            index += len(group)
        return rows


class MaterialModel:
    """The model settings, from which :meth:`fresh` makes the calculator and force evaluator of a material."""

    def __init__(self, model: dict, device: str, *, batch_atoms: int, verify_sha256: bool = True) -> None:
        self.model = model
        self.device = device
        self.batch_atoms = int(batch_atoms)
        self.path = checkpoint_path(model)
        if verify_sha256:
            verify_checkpoint(self.path, model.get("checkpoint_sha256"))
        configure_torch(model)

    def fresh(self) -> tuple[Any, ForceEvaluator]:
        calc = load_calculator(self.model, self.path, self.device)
        return calc, ForceEvaluator(calc, self.batch_atoms)

    @staticmethod
    def release() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001, S110 - a material must not fail here
            pass
