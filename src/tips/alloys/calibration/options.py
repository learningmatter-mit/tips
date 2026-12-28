"""The options of a fit (loop): the defaults, their merge with a configuration, and the trained parameters.

A configuration holds the keys of a config file that say what is fitted (docs/alloys.md):

  system                     the alloy (common.System)
  fit                        "cells" (directories written by relax or dilute), "T_K" (fitted temperatures), "sigma"
                             (uncertainty of log10 x in the table) and "size" (atoms of a dilute supercell)
  diagrams or measurements   the measured boundaries (targets)

and any of the options below.
"""

from __future__ import annotations

import copy
import math

GROUPS = {  # the trained adapter parameters by the start of their name below head.experimental.
    "composition": ("networks.composition.",),
    "thermal": ("networks.thermal.",),  # the pressure-shift network
    "spectral": ("networks.spectral_local.",),
    "scales": ("electronic_scale_log", "magnetic_scale_log", "anharmonic_scale_log"),
    "teacher_scale": ("teacher_scale",),
    "references": ("element_reference_eV",),
    "metal": ("metal_offset_eV",),
}

DEFAULT = {
    "rounds": 12,  # a round: Monte Carlo at the current adapter, boundary steps, replay of the experimental data
    "obs_steps": 8,  # at most this many boundary steps per round
    # boundary steps: Adam without momentum and a line search over the scales "alphas"
    "obs_lr": 2e-4,
    "obs_lr_groups": {},  # factors {group: factor} of obs_lr
    "ess_gate": 0.5,  # smallest effective sample size of an accepted step
    "alphas": [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125],
    "robust_delta": 3.0,  # standardized error beyond which the loss grows linearly
    "replay_steps": 5,  # replay steps per block
    "replay_blocks": 4,  # at most this many blocks per round, until the replay loss is back at its start
    "replay": {"lr_scale": 0.1},  # "recipe": the args.json of the run that fitted the member (set by tips.fit.alloy)
    "experimental_every": 4,  # rounds between evaluations of the experimental level's errors, for the record
    # Monte Carlo: lattice size, steps per window ("steps_fit": during the fit), samples kept per composition
    "mc": {"repeat": 6, "steps": 1_000_000, "steps_fit": 300_000, "keep": 128, "processes": 24},
    # stop after "patience" rounds in a row that lower the loss by less than "rel", or at a loss below "floor"
    "stop": {"rel": 0.05, "patience": 2, "min_rounds": 2, "floor": 0.05},
}


def merged(config: dict) -> dict:
    """DEFAULT updated by ``config``, dictionaries by their keys."""

    out = copy.deepcopy(DEFAULT)
    for key, value in config.items():
        if isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    return out


def group_of(name: str) -> str | None:
    """The GROUPS name of a model parameter, None outside every group."""

    short = name.removeprefix("head.experimental.")
    return next((g for g, prefixes in GROUPS.items() if short.startswith(prefixes)), None)


def select_parameters(model) -> list[tuple[str, object]]:
    """(name, parameter) of the trained adapter parameters."""

    return [(name, parameter) for name, parameter in model.named_parameters()
            if name.startswith("head.experimental.") and group_of(name) is not None]


def group_scales(params, spec: dict) -> dict:
    """{parameter name: factor} of the option ``obs_lr_groups`` (1.0 outside its groups)."""

    for g, factor in spec.items():
        if g not in GROUPS:
            raise ValueError(f"obs_lr_groups: unknown group {g!r} (GROUPS: {', '.join(GROUPS)})")
        if not (math.isfinite(float(factor)) and float(factor) > 0.0):
            raise ValueError(f"obs_lr_groups: the factor of {g!r} must be positive and finite, got {factor!r}")
    return {name: float(spec.get(group_of(name), 1.0)) for name, _ in params}
