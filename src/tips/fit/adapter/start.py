"""The experimental adapter a fit starts from: a fresh one, or a saved one with terms added or dropped."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from tips.checkpoint import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_MODEL_FILENAME,
    attach_experimental_adapter,
)
from tips.model import (
    EXPERIMENTAL_TERM_COLUMNS,
    EXPERIMENTAL_TERM_GROUPS,
    EXPERIMENTAL_TERMS,
    ThermoModel,
)

from .options import option_fields

NETWORKS = "head.experimental.networks."
# Defaults of the fields that only the static offset uses, restored when the term is dropped.
STATIC_OFFSET_ONLY_FIELDS = {
    "experimental_static_features": "head",
    "experimental_static_local": False,
    "experimental_structure_mask": "none",
    "experimental_structure_mask_fill": "zero",
    "experimental_structure_mask_bound_meV": 0.0,
}


def experimental_model(base: ThermoModel, args) -> ThermoModel:
    """The base model with the experimental adapter a fit starts from: the one saved in ``args.init_adapter``, else a
    fresh one with ``args.terms``.  With --stack-level r2scan the adapter is attached to that level of ``base``."""

    if args.init_adapter:
        return _saved_start(base, args)
    fields = {f"experimental_{term}": True for term in args.terms}
    fields.update(experimental_element_references=args.element_references, experimental_adapter_width=args.width,
                  experimental_adapter_layers=args.layers)
    if "spectral_local" in args.terms:
        fields["experimental_spectral_local_inputs"] = args.spectral_inputs
    fields.update(option_fields(args))
    if args.stack_level == "r2scan":
        fields.update(_stack_fields(base, set(args.terms)))
    model = _fresh_adapter(base, fields, args.seed)
    if "magnetic_tstar" in args.terms:
        copy_tstar_network(model, args.tstar_network_folds)
    return model


def _saved_start(base: ThermoModel, args) -> ThermoModel:
    """The adapter saved in ``args.init_adapter`` with the changes of the options."""

    source, stacked = Path(args.init_adapter), args.stack_level == "r2scan"
    payload = json.loads((source / ADAPTER_CONFIG_FILENAME).read_text())
    state = load_file(source / ADAPTER_MODEL_FILENAME)
    fields = dict(payload["model"])
    if args.element_references and not fields.get("experimental_element_references"):
        fields["experimental_element_references"] = True
        size = base.config.max_atomic_number + 1
        state["head.experimental.element_reference_eV"] = torch.zeros(size)
        state["head.experimental.element_reference_mask"] = torch.zeros(size, dtype=torch.bool)
    add, drop = set(args.add_terms), set(args.drop_terms)
    if args.physics_adapter:
        config = json.loads((Path(args.physics_adapter) / ADAPTER_CONFIG_FILENAME).read_text())["model"]
        terms = {"electronic_dos", "magnetic", "electronic_scale", "magnetic_scale"}
        if terms & drop or not all(config.get(f"experimental_{key}") for key in terms):
            raise ValueError("--physics-adapter needs both distilled heads and their scales")
        add.update(terms)
        fields["experimental_electronic_dos_rule"] = config["experimental_electronic_dos_rule"]
    if "spectral_local" in add and not fields.get("experimental_spectral_local"):
        fields["experimental_spectral_local_inputs"] = args.spectral_inputs
    if "spectral_local" in drop:
        fields.pop("experimental_spectral_local_inputs", None)
    if "static_offset" in drop:
        fields.update(STATIC_OFFSET_ONLY_FIELDS)
    fields.update(option_fields(args))
    if stacked:
        terms = {term for term in EXPERIMENTAL_TERMS if fields.get(f"experimental_{term}")} | add
        fields.update(_stack_fields(base, terms - drop))
    if add or drop:
        model = retermed_adapter(base, state, fields, add, drop, args.seed)
    else:
        model = attach_experimental_adapter(base, state, fields)
    if args.physics_adapter:
        _copy_physics(model.head.experimental, Path(args.physics_adapter))
    if "teacher_composition" in add:
        level = base.head.r2scan.static if stacked else None
        copy_teacher_composition(model, args.teacher_composition, level)
    if "magnetic_tstar" in model.head.experimental.networks and (args.tstar_network_folds or "magnetic_tstar" in add):
        copy_tstar_network(model, args.tstar_network_folds)
    if stacked and "r2scan" not in payload["stack"]:
        _zero_level_values(model)
    model.init_metadata = payload.get("metadata", {})
    return model


def _stack_fields(base: ThermoModel, terms: set) -> dict:
    """The adapter fields that a fit on the r2scan level adds (``terms``: the adapter's terms).

    The level's static component holds the structure term.  When it masks all-metal compositions, the
    teacher-composition term acts off them."""

    static = base.head.r2scan.static
    if static is not None and "static_offset" in terms:
        raise ValueError("--stack-level r2scan: the level's static component holds the structure term (--drop-terms "
                         "static_offset)")
    if static is not None and "teacher_composition" in terms and static.structure_mask == "all_metal":
        return {"experimental_teacher_scope": "not_all_metal"}
    return {}


def _zero_level_values(model: ThermoModel) -> None:
    """Zero, in place, the values of an adapter without a level below it that the r2scan level already holds: the +U
    constants and the pressure-shift rows of the output layer.  The composition MLP must have a zero output."""

    adapter = model.head.experimental
    with torch.no_grad():
        if "hubbard_offset" in adapter.columns:
            adapter.hubbard_offset_eV.zero_()
        if "pressure_shift" in adapter.columns:
            layer, rows = adapter.output_layer("pressure_shift")
            layer.weight[rows] = 0.0
            layer.bias[rows] = 0.0
    if "composition" in adapter.networks:
        final = adapter.networks["composition"][-1]
        if bool(final.weight.any()) or bool(final.bias.any()):
            raise ValueError("--stack-level r2scan: the composition MLP starts at a nonzero output, which the level's "
                             "static component already holds")


def _fresh_adapter(base: ThermoModel, fields: dict, seed: int) -> ThermoModel:
    """The base model with a newly initialized adapter of the given fields."""

    torch.manual_seed(seed)
    model = ThermoModel(replace(base.config, **fields))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("head.experimental.") for name in missing), (missing, unexpected)
    return model


def retermed_adapter(base: ThermoModel, state: dict, fields: dict, add: set, drop: set, seed: int) -> ThermoModel:
    """A saved adapter (``state``, ``fields``) with terms added or dropped.  Tensors of the kept terms are copied, and a
    new term starts with a zero output."""

    def terms(config: dict) -> list[str]:
        return [term for term in EXPERIMENTAL_TERMS if config.get(f"experimental_{term}")]

    def output_rows(config: dict, group: str) -> dict[str, slice]:
        """The output rows of each term of a network."""

        rows, start = {}, 0
        for term in terms(config):
            if EXPERIMENTAL_TERM_GROUPS[term] == group:
                rows[term] = slice(start, start + EXPERIMENTAL_TERM_COLUMNS[term])
                start += EXPERIMENTAL_TERM_COLUMNS[term]
        return rows

    new_fields = {**fields, **{f"experimental_{term}": True for term in add},
                  **{f"experimental_{term}": False for term in drop}}
    model = _fresh_adapter(base, new_fields, seed)
    networks = model.head.experimental.networks
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if not name.startswith("head.experimental.") or name not in state:
                continue
            old = state[name]
            group, _, layer = name.removeprefix(NETWORKS).partition(".")
            if name.startswith(NETWORKS) and int(layer.split(".")[0]) == len(networks[group]) - 1:
                kept = output_rows(fields, group)
                for term, rows in output_rows(new_fields, group).items():
                    if term in kept:
                        value[rows] = old[kept[term]]
            elif old.shape == value.shape:
                value.copy_(old)
    return model


def _copy_network(network, state: dict, group: str, source: str) -> None:
    """Copy the weights of the adapter network ``group`` of ``state`` into ``network``."""

    with torch.no_grad():
        for name, value in network.state_dict().items():
            key = f"{NETWORKS}{group}.{name}"
            if key not in state or state[key].shape != value.shape:
                raise ValueError(f"{source} has no matching {key}")
            value.copy_(state[key])


def copy_teacher_composition(model: ThermoModel, source: str | Path | None, level=None) -> None:
    """Copy the composition MLP of the adapter saved in ``source`` into the (frozen) teacher-composition MLP, in place.

    ``level``: the static component of the r2scan level under the adapter.  When it has a teacher composition, that one
    is the default source and any other source must equal it."""

    network = model.head.experimental.networks["teacher_composition"]
    held = level.networks["teacher_composition"].state_dict() \
        if level is not None and "teacher_composition" in level.networks else None
    if source:
        _copy_network(network, load_file(Path(source) / ADAPTER_MODEL_FILENAME), "composition",
                      f"--teacher-composition: {source}")
        if held is not None and any(not torch.equal(value.cpu(), held[name].cpu())
                                    for name, value in network.state_dict().items()):
            raise ValueError(f"--teacher-composition: {source} is not the teacher composition of the level")
    elif held is not None:
        network.load_state_dict(held)
    else:
        raise ValueError("--add-terms teacher_composition needs --teacher-composition ADAPTER_DIR")


def _copy_physics(adapter, source: Path) -> None:
    """Copy the electronic DOS and magnetic heads with their scales from the adapter saved by distill_physics."""

    weights = load_file(source / ADAPTER_MODEL_FILENAME)
    for group in ("electronic_dos", "magnetic"):
        _copy_network(adapter.networks[group], weights, group, f"--physics-adapter: {source}")
    with torch.no_grad():
        adapter.electronic_scale_log.copy_(weights["head.experimental.electronic_scale_log"])
        adapter.magnetic_scale_log.copy_(weights["head.experimental.magnetic_scale_log"])


def copy_tstar_network(model: ThermoModel, source: str | Path | None) -> None:
    """Copy the ordering-temperature MLP from a safetensors file (head.experimental.networks.magnetic_tstar.*)."""

    if not source:
        raise ValueError("--add-terms magnetic_tstar needs --tstar-network-folds FILE")
    _copy_network(model.head.experimental.networks["magnetic_tstar"], load_file(source), "magnetic_tstar",
                  f"--tstar-network-folds: {source}")
