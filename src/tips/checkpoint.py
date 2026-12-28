"""Save and load model bundles and level overlays.

A bundle directory has the weights and configuration of a model. An overlay directory has those of one level overlay
only, with the path of its base: a bundle or the overlay directory of the level below. load_model_bundle takes both.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors.torch import load_file, save_file

from .model import (
    STATIC_COMPONENT_FIELDS,
    BackendName,
    ModelConfig,
    ThermoModel,
    structure_mask_problems,
)

CHECKPOINT_FORMAT_VERSION = 1
MODEL_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"
ADAPTER_MODEL_FILENAME = "experimental_adapter.safetensors"
ADAPTER_CONFIG_FILENAME = "experimental_adapter.json"
ADAPTER_PREFIX = "head.experimental."
R2SCAN_MODEL_FILENAME = "r2scan_overlay.safetensors"
R2SCAN_CONFIG_FILENAME = "r2scan_overlay.json"
R2SCAN_PREFIX = "head.r2scan."
STATIC_PREFIX = R2SCAN_PREFIX + "static."
ELEMENT_OFFSET_KEY = R2SCAN_PREFIX + "element_offset_eV"


class Overlay(NamedTuple):
    """Files and names of one level overlay."""

    config_filename: str
    model_filename: str
    prefix: str  # of its keys in the state dict
    fields: str  # prefix of its ModelConfig fields
    metadata_key: str  # its configuration in the metadata returned by load_model_bundle


# From the lowest level to the highest, as in tips.model.LEVELS
OVERLAYS = {
    "r2scan": Overlay(R2SCAN_CONFIG_FILENAME, R2SCAN_MODEL_FILENAME, R2SCAN_PREFIX, "r2scan_", "r2scan_overlay"),
    "experimental": Overlay(
        ADAPTER_CONFIG_FILENAME, ADAPTER_MODEL_FILENAME, ADAPTER_PREFIX, "experimental_", "experimental_adapter"
    ),
}


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _save_weights(destination: Path, filename: str, config_filename: str, state: Mapping[str, torch.Tensor]) -> None:
    """Write the weights of a bundle or overlay. The configuration is removed first and must be written afterwards, so
    an interrupted save leaves no pair of mismatched files."""

    destination.mkdir(parents=True, exist_ok=True)
    (destination / config_filename).unlink(missing_ok=True)
    temporary = destination / f".{filename}.{os.getpid()}.tmp"
    save_file({name: value.detach().cpu().contiguous() for name, value in state.items()}, temporary)
    os.replace(temporary, destination / filename)


def save_model_bundle(
    directory: str | Path,
    model: ThermoModel,
    *,
    metadata: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Save the weights and configuration of a model."""

    destination = Path(directory).expanduser().resolve()
    _save_weights(destination, MODEL_FILENAME, CONFIG_FILENAME, model.state_dict())
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": model.config.to_dict(),
        "foundation": {
            "model_name": "uma-s-1p1",
            "task_name": "omat",
            "fairchem_core_version": "2.21.0",
        },
        "domain": {
            "temperature_K": [0.0, 4000.0],
            "pressure_GPa": [0.0, 40.0],
            "zero_point_energy": "included",
            "training_temperature_source": "native_5_K_grid_interior",
            "training_pressure_source": "continuous_uniform",
            "residual_reference": "archive_center_static_energy",
            "inference_static_energy": "frozen_foundation_model",
        },
        "metadata": dict(metadata or {}),
    }
    _atomic_json(destination / CONFIG_FILENAME, payload)
    if metrics is not None:
        _atomic_json(destination / "metrics.json", dict(metrics))
    return destination


def overlay_digest(directory: str | Path) -> str | None:
    """sha256 of an overlay directory's tensors, fields and components, None for a model bundle.

    An overlay fitted on another overlay records the digest of that one, and loading checks it."""

    source = Path(directory).expanduser()
    for overlay in OVERLAYS.values():
        config = source / overlay.config_filename
        if config.is_file():
            payload = json.loads(config.read_text(encoding="utf-8"))
            digest = hashlib.sha256((source / overlay.model_filename).read_bytes())
            described = {"model": payload.get("model"), "components": payload.get("components")}
            digest.update(json.dumps(described, sort_keys=True).encode("utf-8"))
            return digest.hexdigest()
    return None


def overlay_fields(config: ModelConfig, level: str) -> dict[str, Any]:
    """The ModelConfig fields of a level's overlay."""

    prefix = OVERLAYS[level].fields
    return {name: value for name, value in config.to_dict().items() if name.startswith(prefix)}


def save_overlay(
    directory: str | Path,
    model: ThermoModel,
    level: str,
    *,
    base_bundle: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save the overlay of ``level`` of ``model``, which was fitted on the directory ``base_bundle``.

    "stack" in its configuration lists the levels of the model up to this one."""

    if level not in OVERLAYS or level not in model.config.levels:
        raise ValueError(f"the model has no {level} overlay (levels {model.config.levels})")
    problems = structure_mask_problems(model)
    if problems:
        raise ValueError("; ".join(problems))
    overlay = OVERLAYS[level]
    destination = Path(directory).expanduser().resolve()
    state = {name: value for name, value in model.state_dict().items() if name.startswith(overlay.prefix)}
    _save_weights(destination, overlay.model_filename, overlay.config_filename, state)
    levels = model.config.levels
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "base_bundle": str(Path(base_bundle).expanduser().absolute()),  # keeps symbolic links
        "model": overlay_fields(model.config, level),
        "stack": list(levels[: levels.index(level) + 1]),
        "metadata": dict(metadata or {}),
    }
    below = overlay_digest(base_bundle)
    if below is not None:
        payload["base_overlay_sha256"] = below
    if level == "r2scan":
        payload["components"] = model.head.r2scan.layout()
    _atomic_json(destination / overlay.config_filename, payload)
    return destination


def save_experimental_adapter(
    directory: str | Path,
    model: ThermoModel,
    *,
    base_bundle: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """save_overlay for the experimental adapter."""

    if model.head.experimental is None:
        raise ValueError("the model has no experimental adapter")
    return save_overlay(directory, model, "experimental", base_bundle=base_bundle, metadata=metadata)


def _like(attached: ThermoModel, model: ThermoModel) -> ThermoModel:
    """Give ``attached`` the device and training mode of ``model``."""

    return attached.to(next(model.parameters()).device).train(model.training)


def attach_overlay(
    model: ThermoModel, level: str, overlay_state: Mapping[str, torch.Tensor], fields: Mapping[str, Any]
) -> ThermoModel:
    """A copy of ``model`` with an overlay of ``level``, from its ModelConfig ``fields`` and its tensors."""

    prefix = OVERLAYS[level].prefix
    attached = ThermoModel(replace(model.config, **dict(fields)))
    base = {name: value for name, value in model.state_dict().items() if not name.startswith(prefix)}
    missing, unexpected = attached.load_state_dict(base, strict=False)
    if unexpected or any(not name.startswith(prefix) for name in missing):
        raise ValueError(f"base weights do not fit: missing {missing}, unexpected {unexpected}")
    missing, unexpected = attached.load_state_dict(dict(overlay_state), strict=False)
    if unexpected or any(name.startswith(prefix) for name in missing):
        raise ValueError(f"{level} overlay weights do not fit: missing {missing}, unexpected {unexpected}")
    return _like(attached, model)


def attach_static_component(
    model: ThermoModel, adapter_dir: str | Path, element_offset_eV: Mapping[int, float]
) -> ThermoModel:
    """A copy of ``model`` whose r2SCAN overlay has a new static component (ModelConfig.r2scan_static).

    It has the static energy terms of the experimental adapter in ``adapter_dir`` and a constant for each atomic number
    in ``element_offset_eV``, such as the part of the adapter's targets that the adapter does not include."""

    if model.head.r2scan is None:
        raise ValueError("the static component needs a model with an r2scan overlay")
    source = Path(adapter_dir)
    payload = json.loads((source / ADAPTER_CONFIG_FILENAME).read_text(encoding="utf-8"))
    fields = {name: value for name, value in payload["model"].items() if name in STATIC_COMPONENT_FIELDS}
    attached = ThermoModel(replace(model.config, r2scan_static=json.dumps(fields, sort_keys=True)))
    keep = {
        name: value
        for name, value in model.state_dict().items()
        if not (name.startswith(STATIC_PREFIX) or name == ELEMENT_OFFSET_KEY)
    }
    adapter = load_file(source / ADAPTER_MODEL_FILENAME)
    names = {
        name: ADAPTER_PREFIX + name.removeprefix(STATIC_PREFIX)
        for name in attached.state_dict()
        if name.startswith(STATIC_PREFIX)
    }
    missing = sorted(name for name, source_name in names.items() if source_name not in adapter)
    if missing:
        raise ValueError(f"{source} lacks tensors of its static terms: {missing}")
    static = {name: adapter[source_name] for name, source_name in names.items()}
    offsets = torch.zeros_like(attached.state_dict()[ELEMENT_OFFSET_KEY])
    for number, value in element_offset_eV.items():
        offsets[int(number)] = float(value)
    attached.load_state_dict({**keep, **static, ELEMENT_OFFSET_KEY: offsets}, strict=True)
    return _like(attached, model)


def attach_static_teacher_composition(model: ThermoModel, adapter_dir: str | Path) -> ThermoModel:
    """A copy of ``model`` whose r2SCAN static component has the experimental_teacher_composition term.

    The term is the composition MLP of the experimental adapter in ``adapter_dir``. Its class factors are zero, so the
    energy does not change. experimental_structure_mask_fill "teacher_composition" uses it."""

    if model.head.r2scan is None or model.head.r2scan.static is None:
        raise ValueError("the teacher composition needs a model with an r2scan static component")
    terms = {"experimental_teacher_composition": True, "experimental_teacher_scale": True}
    fields = json.dumps({**json.loads(model.config.r2scan_static), **terms}, sort_keys=True)
    attached = ThermoModel(replace(model.config, r2scan_static=fields))
    source = load_file(Path(adapter_dir) / ADAPTER_MODEL_FILENAME)
    state = dict(model.state_dict())
    teacher = STATIC_PREFIX + "networks.teacher_composition."
    for name, value in attached.state_dict().items():
        if name in state:
            continue
        if name.startswith(teacher):
            key = ADAPTER_PREFIX + "networks.composition." + name.removeprefix(teacher)
            if key not in source or source[key].shape != value.shape:
                raise ValueError(f"{adapter_dir} has no composition MLP tensor matching {name}")
            state[name] = source[key]
        elif name == STATIC_PREFIX + "teacher_scale":
            state[name] = torch.zeros_like(value)
        else:
            raise ValueError(f"unexpected new tensor {name}")
    attached.load_state_dict(state, strict=True)
    return _like(attached, model)


def attach_experimental_adapter(
    model: ThermoModel, adapter_state: Mapping[str, torch.Tensor], fields: Mapping[str, Any]
) -> ThermoModel:
    """attach_overlay for the experimental adapter."""

    return attach_overlay(model, "experimental", adapter_state, fields)


def load_model_bundle(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    backend: BackendName | None = None,
    strict: bool = True,
    base_bundle: str | Path | None = None,
) -> tuple[ThermoModel, dict[str, Any]]:
    """The model in a bundle or overlay directory and its configuration (without the foundation model).

    An overlay is attached to its base, which must have the levels and content that the overlay was fitted on.
    ``base_bundle`` replaces the stored path of the base (a relative one starts at the overlay directory). The returned
    configuration is that of the bundle, with each overlay's under its Overlay.metadata_key."""

    source = Path(directory).expanduser().resolve()
    overlays = [level for level, overlay in OVERLAYS.items() if (source / overlay.config_filename).is_file()]
    if overlays and not (source / CONFIG_FILENAME).is_file():
        if len(overlays) > 1:
            raise ValueError(f"{source} holds the files of several overlays: {overlays}")
        return _load_overlay(source, overlays[0], device, backend, strict, base_bundle)
    if base_bundle is not None:
        raise ValueError(f"base_bundle applies to overlay directories; {source} is a model bundle")
    config_path, model_path = source / CONFIG_FILENAME, source / MODEL_FILENAME
    if not config_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"model bundle must contain {CONFIG_FILENAME} and {MODEL_FILENAME}: {source}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if int(payload.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format in {config_path}")
    config = ModelConfig(**payload["model"])
    if backend is not None:
        config = replace(config, backend=backend)
    model = ThermoModel(config)
    model.load_state_dict(load_file(model_path, device=str(device)), strict=strict)
    return model.to(device).eval(), payload


def _load_overlay(
    source: Path,
    level: str,
    device: str | torch.device,
    backend: BackendName | None,
    strict: bool,
    base_bundle: str | Path | None,
) -> tuple[ThermoModel, dict[str, Any]]:
    overlay = OVERLAYS[level]
    payload = json.loads((source / overlay.config_filename).read_text(encoding="utf-8"))
    if int(payload.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"unsupported {level} overlay format in {source / overlay.config_filename}")
    if base_bundle is not None:
        payload["base_bundle"] = str(Path(base_bundle).expanduser().absolute())
    base_path = Path(payload["base_bundle"]).expanduser()
    if not base_path.is_absolute():
        base_path = Path(os.path.normpath(source / base_path))
        if not base_path.exists():
            raise FileNotFoundError(
                f"the base {payload['base_bundle']!r} of the {level} overlay {source} (relative to it) does not "
                f"exist: {base_path}. Give its place with load_model_bundle(..., base_bundle=...), or load a packaged "
                "model with tips.load_pretrained"
            )
        payload["base_bundle"] = str(base_path)
    base, metadata = load_model_bundle(base_path, device=device, backend=backend, strict=strict)
    stack = payload["stack"]
    if stack != [*base.config.levels, level]:
        raise ValueError(
            f"the {level} overlay {source} was fitted on the levels {stack[:-1]}, but its base bundle "
            f"{payload['base_bundle']} provides {list(base.config.levels)}"
        )
    pinned = payload.get("base_overlay_sha256")
    if pinned is not None and overlay_digest(base_path) != pinned:
        raise ValueError(
            f"the {level} overlay {source} was fitted on the overlay {payload['base_bundle']} with content "
            f"sha256 {pinned}, which has changed since"
        )
    state = load_file(source / overlay.model_filename, device=str(device))
    model = attach_overlay(base, level, state, payload["model"]).eval()
    problems = structure_mask_problems(model)
    if problems:
        raise ValueError(f"{source}: " + "; ".join(problems))
    if level == "r2scan" and payload["components"] != model.head.r2scan.layout():
        raise ValueError(
            f"the {level} overlay {source} records the components {payload['components']}, but this code "
            f"builds {model.head.r2scan.layout()} from its fields"
        )
    return model, {**metadata, overlay.metadata_key: payload}


def bundle_root(path: str | Path, metadata: Mapping[str, Any]) -> Path:
    """The model bundle below all overlays of the directory ``path``, from the metadata of load_model_bundle."""

    for overlay in OVERLAYS.values():  # the base of the lowest overlay is the bundle
        if overlay.metadata_key in metadata:
            return Path(metadata[overlay.metadata_key]["base_bundle"])
    return Path(path)


__all__ = [
    "ADAPTER_CONFIG_FILENAME",
    "ADAPTER_MODEL_FILENAME",
    "CHECKPOINT_FORMAT_VERSION",
    "CONFIG_FILENAME",
    "MODEL_FILENAME",
    "OVERLAYS",
    "R2SCAN_CONFIG_FILENAME",
    "R2SCAN_MODEL_FILENAME",
    "Overlay",
    "attach_experimental_adapter",
    "attach_overlay",
    "attach_static_component",
    "attach_static_teacher_composition",
    "bundle_root",
    "load_model_bundle",
    "overlay_digest",
    "overlay_fields",
    "save_experimental_adapter",
    "save_model_bundle",
    "save_overlay",
]
