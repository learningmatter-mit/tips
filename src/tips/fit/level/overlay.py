"""The settings of the level's overlay (ModelConfig.r2scan_overlay), and the coefficients it gives the stored inputs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tips.fit.level.stored import Batch, Inputs, stored_coefficients
from tips.model import ThermoModel
from tips.thermo import ThermoCoefficients

# The settings of the fitted networks (fit_overlay), and what assemble_level adds to them.
FIT_SETTINGS = {"r2scan_overlay": True, "r2scan_pressure_shift": True, "r2scan_volume_local": True,
                "r2scan_local_means": True, "r2scan_local_passes": 6}
ASSEMBLY_SETTINGS = {"r2scan_metal_local": True, "r2scan_static_local": True, "r2scan_static_bound_sphere": True,
                     "r2scan_static_hubbard_fraction": 0.05, "r2scan_static_hubbard_fraction_start": 0.025,
                     "r2scan_static_hubbard_nonmetal_start": 0.07, "r2scan_static_hubbard_nonmetal_end": 0.11,
                     "r2scan_metal_rule": "composition", "r2scan_metal_gate": "spectral",
                     "r2scan_metal_spectral": "composition", "r2scan_metal_anchor": 8.0}
# Settings of the static component. In all-metal structures the teacher's composition offset replaces its energy, with
# a soft bound in meV/atom on the difference.
STATIC_SETTINGS = {"experimental_structure_mask": "all_metal", "experimental_structure_mask_fill": "teacher_composition",
                   "experimental_structure_mask_bound_meV": 20.0}


def overlay_payload(directory: str | Path) -> dict:
    return json.loads((Path(directory) / "r2scan_overlay.json").read_text())


def extend(base: ThermoModel, new: str, **switches) -> ThermoModel:
    """``base`` with more overlay components (r2scan_* ``switches``), its weights, and fresh parameters whose names
    start with ``new``."""

    model = ThermoModel(replace(base.config, **switches))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    if unexpected or not all(name.startswith(new) for name in missing):
        raise ValueError(f"unexpected parameters {[*unexpected, *missing]}")
    return model


def overlay_coefficients(model: ThermoModel, inputs: Inputs, batch: Batch, logit=None) -> ThermoCoefficients:
    """The batch's coefficients with the overlay's outputs as ThermoModel.encode makes them, but the static energy is
    zero. ``logit``: the instability logit of the structures."""

    overlay = model.head.r2scan
    regions = inputs.graphs().regions(model.config, batch.rows, batch.z, batch.z.device)
    coefficients = stored_coefficients(model.config, batch, regions, logit)
    features = batch.x.new_zeros(len(batch.x), model.config.hidden_dim)  # only the static energy reads them
    raw = model.head.r2scan_raw(features, batch.x, coefficients, batch.z, pooling=regions["pooling"])
    if overlay.static is not None:
        raw[:, overlay.columns["static"].start] = 0.0
    return coefficients._replace(r2scan=raw)


def static_parameters(model: ThermoModel, coefficients: ThermoCoefficients) -> tuple[torch.Tensor, ...]:
    """Per atom V0 (A^3), B0 (GPa) and B' of the static isotherm: the T = 0 decoding with the volume anchor."""

    return model.head._murnaghan(coefficients)


@torch.no_grad()
def level_coefficients(model: ThermoModel, inputs: Inputs, rows: np.ndarray, device) -> ThermoCoefficients:
    """The coefficients of the structures ``rows`` at the level r2scan, without the static energy."""

    coefficients = overlay_coefficients(model, inputs, inputs.batch(rows, device), inputs.logit[rows].to(device))
    return model.head.level_coefficients(coefficients, "r2scan")
