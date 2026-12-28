"""The ModelConfig fields of the adapter that a run builds from its options."""

from __future__ import annotations

import argparse
from pathlib import Path


def fold_options(args, label: str) -> argparse.Namespace:
    """``args`` with the starting adapter and the ordering-temperature network of the fold plan ``label``."""

    changes = {}
    if args.init_fold_adapters:
        changes["init_adapter"] = args.init_fold_adapters.format(fold=label)
    if args.tstar_network_folds:
        changes["tstar_network_folds"] = path = args.tstar_network_folds.format(fold=label)
        if not Path(path).is_file():
            raise ValueError(f"--tstar-network-folds: no T* network {path} for the fold plan {label!r}")
    return argparse.Namespace(**{**vars(args), **changes})


def option_fields(args) -> dict:
    """The fields of the options given; an option at its "off" value leaves a starting adapter's field as saved."""

    fields = {}
    if args.hubbard_fraction > 0.0:
        lower, upper = args.hubbard_nonmetal or (0.0, 0.0)
        fields.update(experimental_hubbard_fraction=args.hubbard_fraction,
                      experimental_hubbard_fraction_start=args.hubbard_fraction_start,
                      experimental_hubbard_nonmetal_start=lower, experimental_hubbard_nonmetal_end=upper)
    elif args.hubbard_fraction_start or args.hubbard_nonmetal:
        raise ValueError("--hubbard-fraction-start and --hubbard-nonmetal need --hubbard-fraction")
    if args.offset_gates:
        fields["experimental_offset_gates"] = args.offset_gates
    if args.tstar_inputs:
        fields["experimental_magnetic_tstar_inputs"] = "" if args.tstar_inputs == "composition" else args.tstar_inputs
    if args.magnetic_site_gate != "none":
        fields["experimental_magnetic_site_gate"] = args.magnetic_site_gate
    if args.local_rules:
        fields.update(experimental_local_rules=True, experimental_local_request=args.local_request)
    if args.local_means:
        fields.update(experimental_local_means=True, experimental_local_means_passes=args.local_means_passes,
                      experimental_local_means_weights=args.local_means_weights)
    for value, field in ((args.electronic_pressure_exponent, "experimental_electronic_pressure_exponent"),
                         (args.element_electronic_scope, "experimental_element_electronic_scope"),
                         (args.element_electronic_cap, "experimental_element_electronic_cap_J")):
        if value is not None:
            fields[field] = value
    return fields
