"""Which adapter parameters a fit trains, their AdamW groups with early stops, and the non-finite step check."""

from __future__ import annotations

import math

import torch

from tips.model import ThermoModel

# Roles of the parameter groups that --energy-steps stops.
STATIC_ENERGY_ROLES = ("composition", "hubbard", "references", "metal", "tscale")
# --freeze name of each parameter outside the networks; a network is frozen by its own name.
FREEZE_NAMES = {
    "hubbard_offset_eV": "hubbard",
    "element_reference_eV": "references",
    "metal_offset_eV": "metal",
    "teacher_scale": "tscale",
    "electronic_scale_log": "escale",
    "magnetic_scale_log": "mscale",
    "anharmonic_scale_log": "ascale",
}
# The parts that are never trained: networks copied from other fits and the tabulated constants of element_electronic.
FIXED = {"networks.teacher_composition", "networks.magnetic_tstar", "element_gamma_raw"}
# Log-scales of the physical terms and the option of each one's ridge toward 0.
PHYSICS_SCALES = {
    "electronic_scale_log": "electronic_scale_l2",
    "magnetic_scale_log": "magnetic_scale_l2",
    "anharmonic_scale_log": "anharmonic_scale_l2",
}


def set_trainable(model: ThermoModel, frozen) -> None:
    """Set requires_grad: the adapter's parameters except the FIXED ones and the --freeze names ``frozen``."""

    prefix = "head.experimental."
    for name, parameter in model.named_parameters():
        trainable = name.startswith(prefix)
        if trainable:
            part, *rest = name.removeprefix(prefix).split(".")
            key = f"networks.{rest[0]}" if part == "networks" else part
            trainable = key not in FIXED and (rest[0] if part == "networks" else FREEZE_NAMES[part]) not in frozen
        parameter.requires_grad_(trainable)


def _group(params, lr: float, role: str, weight_decay: float = 0.0) -> dict:
    return {"params": list(params), "weight_decay": weight_decay, "lr": lr, "role": role}


def parameter_groups(adapter, args, frozen) -> list[dict]:
    """The AdamW groups of a fit, tagged with a ``role``: the networks, the constants of the static energy and the
    log-scales of the physical terms."""

    trained = {name: network for name, network in adapter.networks.items()
               if name not in frozen and f"networks.{name}" not in FIXED}
    own = {"composition": "composition", "spectral_local": "spectral"}  # networks with a group (a role) of their own
    shared = [p for name, network in trained.items() if name not in own for p in network.parameters()]
    groups = [_group(shared, args.lr, "networks", args.weight_decay)] if shared else []
    groups += [_group(trained[name].parameters(), args.lr, role, args.weight_decay) for name, role in own.items()
               if name in trained]
    for present, name, lr, role in (
        ("hubbard_offset" in adapter.columns, "hubbard_offset_eV", args.reference_lr, "hubbard"),
        (args.element_references, "element_reference_eV", args.reference_lr, "references"),
        ("metal_offset" in adapter.columns, "metal_offset_eV", args.reference_lr, "metal"),
        ("teacher_scale" in adapter.columns, "teacher_scale", args.scale_lr or args.reference_lr, "tscale"),
    ):
        if present and role not in frozen:
            groups.append(_group([getattr(adapter, name)], lr, role))
    return groups + [_group([parameter], args.reference_lr, "physics")
                     for parameter in physics_scales(adapter, frozen).values()]


def physics_scales(adapter, frozen) -> dict:
    """The trained log-scales of the adapter by name."""

    return {name: getattr(adapter, name) for name in PHYSICS_SCALES
            if hasattr(adapter, name) and FREEZE_NAMES[name] not in frozen}


def set_learning_rates(param_groups, step: int, args) -> None:
    """The learning rates of ``step``: linear warmup, and 0 for the static energy after --energy-steps."""

    factor = min(1.0, step / args.warmup) if args.warmup else 1.0
    for group in param_groups:
        if group["role"] in STATIC_ENERGY_ROLES and 0 < args.energy_steps < step:
            group["initial_lr"] = 0.0
        group["lr"] = group.setdefault("initial_lr", group["lr"]) * factor


def nonfinite_step(raw_terms: dict, total: float, model: ThermoModel) -> tuple[list[str], list[str]]:
    """The non-finite loss terms of a training step ("loss": the total) and the parameters with non-finite gradients."""

    terms = [name for name, value in raw_terms.items() if not math.isfinite(value)]
    if not math.isfinite(total):
        terms.append("loss")
    gradients = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    if not gradients:
        return terms, []
    finite = torch.stack([torch.isfinite(gradient).all() for gradient in gradients.values()]).tolist()
    return terms, [name for name, ok in zip(gradients, finite, strict=True) if not ok]
