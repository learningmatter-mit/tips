"""Losses and errors of an adapter's static energies and pressure shift against the targets of a TeacherSet."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tips.fit.level.overlay import static_parameters
from tips.fit.level.teacher_set import TeacherSet
from tips.model import (
    EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION,
    EXPERIMENTAL_PRESSURE_BOUND_GPA,
    ThermoModel,
)

ENERGY_UNIT_EV = 0.01  # Huber units
PRESSURE_UNIT_GPA = 1.0
HUBER_DELTA = 2.0  # quadratic below 2 units
PRESSURE_TARGET_FRACTION = 0.95  # pressure targets are clipped to this fraction of the range of p


def structure_means(values: torch.Tensor, graph: torch.Tensor, n: int) -> torch.Tensor:
    counts = torch.bincount(graph, minlength=n).to(values.dtype)
    return values.new_zeros(n).index_add_(0, graph, values) / counts


def adapter_outputs(model: ThermoModel, features, coefficients, numbers) -> dict[str, torch.Tensor | None]:
    """Per structure the static terms in eV/atom (composition: composition and U offsets; composition_net: without U;
    structure) and the pressure shift p in GPa; None for terms the adapter lacks."""

    head = model.head
    coefficients = coefficients._replace(experimental=head.experimental_raw(features, coefficients, numbers))
    energies = head.experimental_energies(coefficients)
    graph = coefficients.atom_to_graph
    n = int(graph.max().item()) + 1

    def mean(*terms: str) -> torch.Tensor | None:
        present = [energies[k] for k in terms if k in energies]
        return structure_means(sum(present), graph, n) if present else None

    has_pressure = "pressure_shift" in head.experimental.columns
    return {"composition": mean("composition_offset", "hubbard_offset"), "composition_net": mean("composition_offset"),
            "structure": mean("static_offset"),
            "pressure": head.experimental_pressure(coefficients) if has_pressure else None}


def pressure_bounds(model: ThermoModel, coefficients) -> tuple[torch.Tensor, torch.Tensor]:
    """The range (lower < 0 < upper, GPa) of p per structure, as the adapter decodes it."""

    graph = coefficients.atom_to_graph
    _, bulk, derivative = static_parameters(model, coefficients)
    softest = bulk.new_full((int(graph.max().item()) + 1,), math.inf).scatter_reduce(0, graph, bulk / derivative,
                                                                                     reduce="amin")
    lower = -EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION * softest
    return lower, torch.full_like(lower, EXPERIMENTAL_PRESSURE_BOUND_GPA)


def huber(error: torch.Tensor, unit: float) -> torch.Tensor:
    return F.huber_loss(error / unit, torch.zeros_like(error), delta=HUBER_DELTA, reduction="none").mean()


def pressure_loss(model: ThermoModel, coefficients, pressure: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    lower, upper = pressure_bounds(model, coefficients)
    target = torch.maximum(target, PRESSURE_TARGET_FRACTION * lower)
    return huber(pressure - torch.minimum(target, PRESSURE_TARGET_FRACTION * upper), PRESSURE_UNIT_GPA)


def distillation_losses(model: ThermoModel, teacher: TeacherSet, index: np.ndarray) -> dict[str, torch.Tensor]:
    """Mean Huber losses on the structures ``index``: the structure offset fits the static target without its +U part,
    the composition terms fit the static target alone, and p fits -P of the teacher."""

    features, coefficients, numbers, ids = teacher.batch(index)
    out = adapter_outputs(model, features, coefficients, numbers)
    ids = ids.to(teacher.device)
    target, hubbard, pressure = (values.index_select(0, ids) for values in (
        teacher.static_target, teacher.hubbard_part, teacher.pressure_target))
    return {"structure": huber(out["structure"] - (target - hubbard), ENERGY_UNIT_EV),
            "composition": huber(out["composition"] - target, ENERGY_UNIT_EV),
            "pressure": pressure_loss(model, coefficients, out["pressure"], pressure)}


def polymorph_loss(model: ThermoModel, teacher: TeacherSet, target: torch.Tensor, rng: np.random.Generator,
                   groups: int = 512, per_group: int = 4) -> torch.Tensor:
    """Huber loss of the structure offset's deviations from its composition's mean against those of ``target`` (per
    structure), over a batch of ``groups`` compositions with at most ``per_group`` fitted structures each."""

    chosen = rng.choice(len(teacher.polymorph_groups), size=min(groups, len(teacher.polymorph_groups)), replace=False)
    index, member = [], []
    for j, k in enumerate(chosen):
        group = teacher.polymorph_groups[k]
        if len(group) > per_group:
            group = rng.choice(group, per_group, replace=False)
        index.append(group)
        member.append(np.full(len(group), j))
    member = torch.as_tensor(np.concatenate(member), device=teacher.device)
    features, coefficients, numbers, ids = teacher.batch(np.concatenate(index))
    structure = adapter_outputs(model, features, coefficients, numbers)["structure"]

    def centered(values: torch.Tensor) -> torch.Tensor:
        return values - structure_means(values, member, len(chosen)).index_select(0, member)

    return huber(centered(structure) - centered(target.index_select(0, ids.to(teacher.device))), ENERGY_UNIT_EV)


@torch.no_grad()
def predict(model: ThermoModel, teacher: TeacherSet, index: np.ndarray, chunk: int = 4096) -> pd.DataFrame:
    """adapter_outputs of the structures ``index`` (0 for terms the adapter lacks)."""

    rows = []
    for start in range(0, len(index), chunk):
        part = index[start:start + chunk]
        features, coefficients, numbers, _ = teacher.batch(part)
        out = adapter_outputs(model, features, coefficients, numbers)
        rows.append(pd.DataFrame({key: np.zeros(len(part)) if value is None else value.double().cpu().numpy()
                                  for key, value in out.items()}, index=part))
    return pd.concat(rows)


def evaluate(model: ThermoModel, teacher: TeacherSet, split: str) -> dict[str, float]:
    """Mean absolute errors of the composition terms alone, of the static energy, of its deviations from the
    composition means, and of p."""

    index = np.flatnonzero((teacher.split == split) & teacher.valid)
    pred = predict(model, teacher, index)
    target = teacher.static_target.cpu().numpy()[index]
    frame = pd.DataFrame({"key": [teacher.keys[i] for i in index], "target": target,
                          "energy": (pred.composition + pred.structure).to_numpy()})
    groups = frame.groupby("key")
    polymorphs = (groups.key.transform("size") > 1).to_numpy()
    deviation = (frame.energy - groups.energy.transform("mean")) - (frame.target - groups.target.transform("mean"))
    pressure = pred.pressure.to_numpy() - teacher.pressure_target.cpu().numpy()[index]
    return {"structures": len(index),
            "composition_mae_meV": float(1e3 * np.abs(pred.composition.to_numpy() - target).mean()),
            "energy_mae_meV": float(1e3 * np.abs(frame.energy - frame.target).mean()),
            "polymorph_mae_meV": float(1e3 * deviation[polymorphs].abs().mean()),
            "pressure_mae_GPa": float(np.abs(pressure).mean())}
