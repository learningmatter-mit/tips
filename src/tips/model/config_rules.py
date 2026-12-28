"""Validation of ModelConfig: allowed choices, ranges, and the options each option needs."""

from __future__ import annotations

import math
from functools import cache
from numbers import Real
from typing import TYPE_CHECKING, Literal, get_args, get_origin, get_type_hints

from ..thermo import ANHARMONIC_VOLUME_EXPONENT_BOUND

if TYPE_CHECKING:
    from .config import ModelConfig

# Smallest value of each field.
_MINIMUM = {
    "embedding_dim": 1,
    "hidden_dim": 1,
    "num_rbf": 2,
    "num_layers": 1,
    "max_atomic_number": 1,
    "radial_table_bins": 2,
    "bulk_init_offset_GPa": 0,
    "experimental_adapter_width": 1,
    "experimental_adapter_layers": 1,
    "experimental_static_width": 0,
    "experimental_static_layers": 0,
    "experimental_electronic_pressure_exponent": 0,
    "thermal_uma_layers": 1,
    "r2scan_overlay_width": 1,
    "r2scan_overlay_layers": 1,
}
_POSITIVE = (
    "cutoff_A", "temperature_scale_K", "einstein_temperature_min", "anchor_log_volume_bound", "anharmonic_bound_eV",
    "gruneisen_log_scale_bound",
)
_POSITIVE_FINITE = ("gruneisen_compression_cap",)
_NONNEGATIVE_FINITE = (
    "gruneisen_negative_bound", "experimental_structure_mask_bound_meV", "experimental_hubbard_fraction",
    "experimental_hubbard_fraction_start", "experimental_hubbard_nonmetal_start", "experimental_hubbard_nonmetal_end",
    "experimental_element_electronic_cap_J", "r2scan_metal_anchor",
    "r2scan_static_hubbard_fraction", "r2scan_static_hubbard_fraction_start", "r2scan_static_hubbard_nonmetal_start",
    "r2scan_static_hubbard_nonmetal_end", "uma_invariant_smoothing", "uma_invariant_smoothing_l1",
)
# Number fields that do not accept True or False.
_NO_BOOL = ("r2scan_metal_anchor", "uma_invariant_smoothing", "uma_invariant_smoothing_l1")
# Options that are set together.
_PAIRS = (
    ("experimental_teacher_composition", "experimental_teacher_scale"),
    ("experimental_electronic_dos", "experimental_electronic_scale"),
)

_GRUNEISEN = "eos_form=gruneisen"
_GATE = "instability_gate=structure"
# If the first condition holds, all others must. _holds describes the syntax.
_NEEDS = (
    # Thermal basis, anharmonic term and trunk
    ("zero_point=include", "thermal_basis=spectral"),
    ("anharmonic", "thermal_basis=spectral"),
    (_GRUNEISEN, "thermal_basis=spectral"),
    ("not spectral_linear_correction", "thermal_basis=spectral"),
    ("mass_prior", "thermal_basis=spectral"),
    ("anharmonic_offset", "anharmonic"),
    ("anharmonic_offset_sign=nonpositive", "anharmonic_offset"),
    (_GATE, "anharmonic_offset_sign=nonpositive"),
    ("instability_gate_detach", _GATE),
    ("instability_gate_local", _GATE),
    ("anharmonic_volume_coupling", "anharmonic", _GRUNEISEN),
    ("anharmonic_volume_exponent_init", "anharmonic_volume_coupling"),
    ("anharmonic_zero_point", "anharmonic", _GRUNEISEN),
    ("trunk=esen", "l2_features=none"),
    ("trunk_norm=joint", "trunk=painn"),
    # Equation of state
    ("gruneisen_log_scale_bound!=None", _GRUNEISEN),
    ("gruneisen_compression_cap!=None", _GRUNEISEN),
    ("gruneisen_q_min!=None", _GRUNEISEN),
    ("gruneisen_negative_bound", _GRUNEISEN),
    ("gruneisen_spectral_components", _GRUNEISEN),
    ("thermal_relaxation!=atom", _GRUNEISEN),
    ("thermal_uma_columns!=harmonic", "thermal_uma_features"),
    ("thermal_uma_layers!=2", "thermal_uma_features"),
    # Experimental adapter: static terms
    ("has_experimental_adapter", "thermal_basis=spectral", _GRUNEISEN, "anharmonic"),
    ("experimental_static_features!=head", "experimental_static_offset"),
    ("experimental_static_local", "experimental_static_offset"),
    ("experimental_structure_mask!=none", "experimental_static_offset"),
    ("experimental_structure_mask_fill!=zero", "experimental_structure_mask!=none", "experimental_teacher_composition"),
    ("experimental_structure_mask_bound_meV", "experimental_structure_mask_fill=teacher_composition"),
    ("experimental_hubbard_fraction", "experimental_hubbard_offset or experimental_offset_gates=sphere",
     "experimental_local_means"),
    ("experimental_teacher_scope!=all", "experimental_teacher_composition", "experimental_structure_mask=none"),
    ("experimental_offset_gates=sphere", "experimental_local_means", "experimental_local_means_weights=balanced",
     "experimental_hubbard_fraction", "experimental_hubbard_nonmetal_end"),
    # Experimental adapter: local rules
    ("experimental_local_request!=structure", "experimental_local_rules"),
    ("experimental_local_rules", "has_experimental_adapter"),
    ("experimental_local_means_passes!=1", "experimental_local_means"),
    ("experimental_local_means_weights!=pooling", "experimental_local_means"),
    ("experimental_local_means", "experimental_local_rules", "experimental_local_request=atom",
     "experimental_static_features=head or experimental_static_local"),
    # Experimental adapter: thermal terms
    ("experimental_element_electronic_scope=atom_masked", "experimental_electronic_dos",
     "experimental_electronic_dos_rule=mp_atom"),
    ("experimental_magnetic_scale", "experimental_magnetic"),
    ("experimental_magnetic_site_gate", "experimental_magnetic"),
    ("experimental_magnetic_tstar", "experimental_magnetic"),
    ("experimental_magnetic_tstar_inputs", "experimental_magnetic_tstar"),
    ("experimental_spectral_local_inputs!=uma", "experimental_spectral_local"),
    ("experimental_electronic_pressure_exponent", "volume_anchor=reference"),
    # r2SCAN overlay
    ("r2scan_overlay", "thermal_basis=spectral"),
    ("r2scan_overlay_width!=256", "r2scan_overlay"),
    ("r2scan_overlay_layers!=3", "r2scan_overlay"),
    ("r2scan_pressure_shift", "r2scan_overlay", _GRUNEISEN),
    ("r2scan_static", "r2scan_overlay"),
    ("r2scan_static_local", "r2scan_static"),
    ("r2scan_static_bound_sphere", "r2scan_static_local"),
    ("r2scan_static_hubbard_fraction", "r2scan_static_local"),
    ("r2scan_eos_shift", "r2scan_overlay", _GRUNEISEN),
    ("r2scan_eos_volume", "r2scan_eos_shift", "r2scan_pressure_shift"),
    ("r2scan_metal_gate", "r2scan_overlay", "r2scan_metal_rule=composition"),
    ("r2scan_metal_rule", "r2scan_metal_gate"),
    ("r2scan_metal_spectral", "r2scan_metal_gate"),
    ("r2scan_metal_local", "r2scan_metal_gate"),
    ("r2scan_metal_anchor", "r2scan_metal_spectral=composition", "r2scan_metal_local", "r2scan_local_means"),
    ("r2scan_volume_local", "r2scan_pressure_shift", "not has_experimental_adapter or experimental_local_rules"),
    ("r2scan_local_means", "r2scan_overlay"),
)


def _holds(config: ModelConfig, condition: str) -> bool:
    """Evaluate ``a``, ``a=x``, ``a!=x`` or ``not ...`` for field ``a``, or several joined by ``or``."""

    if " or " in condition:
        return any(_holds(config, term) for term in condition.split(" or "))
    if condition.startswith("not "):
        return not _holds(config, condition.removeprefix("not "))
    name, equals, expected = condition.partition("=")
    if not equals:
        return bool(getattr(config, name))
    value = getattr(config, name.removesuffix("!"))
    same = value == float(expected) if isinstance(value, Real) and expected != "None" else str(value) == expected
    return same != name.endswith("!")


def _requirement(condition: str) -> str:
    if condition.startswith("not ") and " or " not in condition:
        return f"does not combine with {condition.removeprefix('not ')}"
    return f"needs {condition}"


@cache
def _choices() -> dict[str, tuple[str, ...]]:
    """The allowed values of every field with a Literal type."""

    from .config import ModelConfig

    hints = get_type_hints(ModelConfig)
    return {name: get_args(hint) for name, hint in hints.items() if get_origin(hint) is Literal}


def check_config(config: ModelConfig) -> None:
    """Raise ValueError if a value is out of range or an option lacks one it needs."""

    def check(valid: bool, name: str, requirement: str) -> None:
        if not valid:
            raise ValueError(f"{name} {requirement}, got {getattr(config, name)!r}")

    for name, choices in _choices().items():
        check(getattr(config, name) in choices, name, f"must be one of {choices}")
    for name, minimum in _MINIMUM.items():
        value = getattr(config, name)
        requirement = {0: "nonnegative", 1: "positive"}.get(minimum, f"at least {minimum}")
        check(value is None or not value < minimum, name, f"must be {requirement}")
    for name in _POSITIVE:
        value = getattr(config, name)
        check(value is None or not value <= 0.0, name, "must be positive")
    for name in (*_POSITIVE_FINITE, *_NONNEGATIVE_FINITE):
        value = getattr(config, name)
        if value is None:
            continue
        number = isinstance(value, Real) and not (isinstance(value, bool) and name in _NO_BOOL) and math.isfinite(value)
        if name in _POSITIVE_FINITE:
            check(number and value > 0.0, name, "must be positive and finite")
        else:
            check(number and value >= 0.0, name, "must be nonnegative and finite")
    _check_special_ranges(config, check)

    for first, second in _PAIRS:
        if getattr(config, first) != getattr(config, second):
            raise ValueError(f"{first} and {second} go together")
    for option, *needs in _NEEDS:
        if _holds(config, option):
            missing = [_requirement(need) for need in needs if not _holds(config, need)]
            if missing:
                raise ValueError(f"{option} {' and '.join(missing)}")


def _check_special_ranges(config: ModelConfig, check) -> None:
    """Ranges that depend on another field or a type."""

    bound = ANHARMONIC_VOLUME_EXPONENT_BOUND
    check(abs(config.anharmonic_volume_exponent_init) < bound, "anharmonic_volume_exponent_init",
          f"must lie within +-{bound}")
    lower, upper = config.gruneisen_q_min, config.gruneisen_q_max
    if (lower is None) != (upper is None) or (lower is not None and not float(lower) < 0.0 < float(upper)):
        raise ValueError(f"gruneisen_q_min < 0 < gruneisen_q_max required, or both None, got {lower} and {upper}")
    check(isinstance(config.experimental_local_means_passes, int) and config.experimental_local_means_passes >= 1,
          "experimental_local_means_passes", "must be a positive integer")
    passes = config.r2scan_local_passes
    check(not isinstance(passes, bool) and float(passes).is_integer() and passes >= 1, "r2scan_local_passes",
          "must be an integer of at least 1")
    for prefix in ("experimental_hubbard", "r2scan_static_hubbard"):
        names = ("fraction", "fraction_start", "nonmetal_start", "nonmetal_end")
        whole, start, lower, upper = (getattr(config, f"{prefix}_{name}") for name in names)
        if (start or lower or upper) and not (
            whole > 0.0 and start < whole and (lower < upper <= 1.0 or lower == upper == 0.0)
        ):
            raise ValueError(
                f"{prefix}_fraction_start < {prefix}_fraction and {prefix}_nonmetal_start < {prefix}_nonmetal_end <= 1 "
                "required"
            )
