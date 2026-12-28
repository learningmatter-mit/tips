"""Campaign settings: a JSON specification becomes ``config.json`` and the task manifests of a root."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from .common import (
    FORMAT,
    SPEC_FORMAT,
    CampaignError,
    _artifact_path,
    _duration_tag,
    _external_artifact,
    _finite,
    _identifier,
    _implementation_identity,
    _package_versions,
    _positive,
    _positive_int,
    _reject_unknown_keys,
    _required_mapping,
    atomic_write_json,
    validate_external_output_root,
)
from .estimators import switching_steps

SCHEDULE = "ninth-order-polynomial"
SPECIFICATION_KEYS = (
    "format", "mode", "systems", "endpoints", "source_endpoint", "target_endpoint", "endpoint",
    "temperature_K", "pressure_GPa", "timestep_fs", "switching_ps", "reference_switching_ps",
    "replicas", "base_seed", "schedule", "npt", "frenkel_ladd", "checkpoint_interval_steps",
    "guard_interval_steps", "guards", "convergence", "ensemble_convention", "runtime_root",
)  # fmt: skip
SYSTEM_KEYS = (
    "structure", "repeat", "atom_count", "primitive_atoms", "nearest_neighbor_cutoff_A", "charge",
    "spin",
)  # fmt: skip
# Required and optional fields of an endpoint by backend.
ENDPOINT_KEYS = {
    "microuma": (
        ("device", "neighbor_backend", "neighbor_allocation"),
        ("environment", "pretrained_model", "weights", "native_library"),
    ),
    "fairchem": (
        ("device", "checkpoint", "task_name", "inference_settings"),
        ("environment", "required_execution_mode"),
    ),
}
NPT_KEYS = (
    "equilibration_steps", "sampling_steps", "sample_interval", "thermostat_damping_fs",
    "barostat_damping_fs", "cell_mode", "mts_outer_steps",
)  # fmt: skip
GUARD_LIMIT_KEYS = (
    "minimum_volume_per_atom_A3", "maximum_volume_per_atom_A3", "maximum_cell_condition_number",
    "maximum_force_eV_A",
)  # fmt: skip
SITE_CHECK_KEYS = ("site_check_interval_steps", "site_check_same_element")
CONVERGENCE_KEYS = ("free_energy_tolerance_meV_per_atom", "dissipation_tolerance_meV_per_atom")
FRENKEL_LADD_KEYS = (
    "equilibration_steps", "calibration_steps", "sample_interval", "thermostat_damping_fs",
)  # fmt: skip
# Endpoint settings that belong to the other mode.
FORBIDDEN_KEYS = {
    "alchemical": ("endpoint", "frenkel_ladd"),
    "frenkel-ladd": ("source_endpoint", "target_endpoint"),
}


# ---- settings read by the stages ----


def _workflow_mode(config: Mapping[str, Any]) -> str:
    mode = config.get("mode")
    if mode not in {"alchemical", "frenkel-ladd"}:
        raise CampaignError("mode must be 'alchemical' or 'frenkel-ladd'")
    return str(mode)


def _endpoint_ids(config: Mapping[str, Any]) -> tuple[str, str]:
    """Return the source and target endpoints of alchemical switching."""

    endpoints = _required_mapping(config.get("endpoints"), "endpoints")
    source, target = config.get("source_endpoint"), config.get("target_endpoint")
    for name, value in (("source_endpoint", source), ("target_endpoint", target)):
        if not isinstance(value, str) or value not in endpoints:
            raise CampaignError(f"{name} is not present in endpoints")
    if source == target:
        raise CampaignError("source_endpoint and target_endpoint must differ")
    return source, target


def _selected_endpoints(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the endpoints of the active mode."""

    if _workflow_mode(config) == "alchemical":
        return _endpoint_ids(config)
    endpoint = config.get("endpoint")
    endpoints = _required_mapping(config.get("endpoints"), "endpoints")
    if not isinstance(endpoint, str) or endpoint not in endpoints:
        raise CampaignError("endpoint is not present in endpoints")
    return (endpoint,)


def _npt_cell_mode(config: Mapping[str, Any]) -> Literal["isotropic", "full"]:
    mode = _required_mapping(config.get("npt"), "npt").get("cell_mode")
    if mode not in {"isotropic", "full"}:
        raise CampaignError("npt.cell_mode must be 'isotropic' or 'full'")
    return mode


def _npt_ensemble(config: Mapping[str, Any]) -> str:
    if _npt_cell_mode(config) == "full":
        return "fully-flexible-NPT-cell-and-volume"
    return "restricted-isotropic-NPT-fixed-cell-shape"


def _npt_mts_outer_steps(config: Mapping[str, Any]) -> int:
    """Steps between evaluations of the target model in alchemical switching; 1 evaluates it every step."""

    npt = _required_mapping(config.get("npt"), "npt")
    return _positive_int(npt.get("mts_outer_steps", 1), "npt.mts_outer_steps")


def _site_check_interval_steps(config: Mapping[str, Any]) -> int:
    guards = _required_mapping(config.get("guards"), "guards")
    return _positive_int(
        guards.get("site_check_interval_steps", 1), "guards.site_check_interval_steps"
    )


def _site_check_same_element(config: Mapping[str, Any]) -> bool:
    """Whether an atom competes only for sites of its own element in the alchemical site guard."""

    value = _required_mapping(config.get("guards"), "guards").get("site_check_same_element", False)
    if not isinstance(value, bool):
        raise CampaignError("guards.site_check_same_element must be a boolean")
    return value


def _seed(config: Mapping[str, Any], system: str, replica: int, stream: int | str) -> int:
    key = f"{system}\0{stream}".encode()
    deterministic_offset = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return (int(config["base_seed"]) + deterministic_offset + 100_003 * replica) % (2**63)


# ---- specification to config ----


def _switching_durations(raw: Any, timestep_fs: float) -> list[float]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise CampaignError("switching_ps must be a JSON array")
    try:
        durations = [float(value) for value in raw]
    except (TypeError, ValueError) as error:
        raise CampaignError("switching_ps must contain numeric durations") from error
    if not durations or len(set(durations)) != len(durations):
        raise CampaignError("switching_ps must contain unique durations")
    if len({switching_steps(duration, timestep_fs) for duration in durations}) != len(durations):
        raise CampaignError("switching_ps durations must map to unique timestep counts")
    return durations


def _normalize_systems(raw: Any, base: Path) -> dict[str, dict[str, Any]]:
    from ase.io import read

    normalized: dict[str, dict[str, Any]] = {}
    for raw_name, raw_specification in _required_mapping(raw, "systems").items():
        name = _identifier(raw_name, "system name")
        label = f"system {name!r}"
        specification = dict(_required_mapping(raw_specification, label))
        _reject_unknown_keys(specification, SYSTEM_KEYS, label)
        if "structure" not in specification:
            raise CampaignError(f"{label} has no structure")
        structure = _external_artifact(
            specification["structure"], base=base, label=f"{label} structure"
        )
        repeat_raw = specification.get("repeat", [1, 1, 1])
        if (
            not isinstance(repeat_raw, Sequence)
            or isinstance(repeat_raw, (str, bytes))
            or len(repeat_raw) != 3
        ):
            raise CampaignError(f"{label} repeat must have three integers")
        repeat = [_positive_int(value, f"{label} repeat") for value in repeat_raw]
        atoms = read(structure["path"])
        atom_count = len(atoms) * math.prod(repeat)
        requested = specification.get("atom_count")
        if requested is not None and _positive_int(requested, f"{label} atom_count") != atom_count:
            raise CampaignError(f"{label} repeat produces {atom_count} atoms, not {requested}")
        primitive_atoms = _positive_int(
            specification.get("primitive_atoms", len(atoms)), f"{label} primitive_atoms"
        )
        if primitive_atoms > atom_count:
            raise CampaignError(f"{label} primitive_atoms exceeds atom_count")
        symbols = atoms.get_chemical_symbols()
        normalized[name] = {
            **specification,
            "structure": structure,
            "repeat": repeat,
            "atom_count": atom_count,
            "primitive_atoms": primitive_atoms,
            "species": {
                symbol: int(symbols.count(symbol) * math.prod(repeat))
                for symbol in sorted(set(symbols))
            },
        }
        cutoff = specification.get("nearest_neighbor_cutoff_A")
        if cutoff is not None:
            normalized[name]["nearest_neighbor_cutoff_A"] = _positive(
                cutoff, f"{label} nearest_neighbor_cutoff_A"
            )
    return normalized


def _normalize_endpoints(raw: Any, base: Path) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for raw_name, raw_specification in _required_mapping(raw, "endpoints").items():
        name = _identifier(raw_name, "endpoint name")
        label = f"endpoint {name!r}"
        specification = dict(_required_mapping(raw_specification, label))
        backend = specification.get("backend")
        if backend not in ENDPOINT_KEYS:
            raise CampaignError(f"{label} backend must be 'microuma' or 'fairchem'")
        required, optional = ENDPOINT_KEYS[backend]
        _reject_unknown_keys(specification, ("backend", *required, *optional), label)
        for key in required:
            if key not in specification:
                raise CampaignError(f"{label} must specify {key}")
        environment = specification.get("environment", {})
        if not isinstance(environment, Mapping):
            raise CampaignError(f"{label} environment must be an object")
        result = {**specification, "environment": dict(environment)}
        files: tuple[str, ...] = ()
        if backend == "fairchem":
            files = ("checkpoint",)
        else:
            result["neighbor_allocation"] = _positive_int(
                specification["neighbor_allocation"], f"{label} neighbor_allocation"
            )
            pretrained = specification.get("pretrained_model")
            external = {"weights", "native_library"} & set(specification)
            if len(external) != (2 if pretrained is None else 0):
                raise CampaignError(
                    f"{label} requires either pretrained_model or weights/native_library"
                )
            if pretrained is None:
                files = ("weights", "native_library")
            else:
                from tips.microuma.pretrained import model_manifest

                models = model_manifest().get("models", {})
                if pretrained not in models:
                    raise CampaignError(f"unknown packaged pretrained model: {pretrained!r}")
                result["pretrained_manifest"] = json.loads(json.dumps(models[pretrained]))
        for key in files:
            result[key] = _external_artifact(
                specification[key], base=base, label=f"{label} {key.replace('_', ' ')}"
            )
        normalized[name] = result
    return normalized


def _ensemble_convention(config: Mapping[str, Any]) -> dict[str, str]:
    if config["mode"] == "frenkel-ladd":
        return {
            "frenkel_ladd": (
                "fixed-volume NVT at the selected endpoint's mean NPT volume with fixed "
                "center of mass; F(Vbar)+P*Vbar is a saddle-volume approximation"
            )
        }
    source, target = _endpoint_ids(config)
    ensemble = (
        "restricted isotropic NPT with fixed cell shape"
        if _npt_cell_mode(config) == "isotropic"
        else "fully flexible NPT with fluctuating cell shape"
    )
    return {"alchemical": f"{ensemble}; signed protocol work uses A={source} and B={target}"}


def _config_from_spec(
    output_root: Path, specification: Mapping[str, Any], base: Path
) -> dict[str, Any]:
    """Resolve a specification into a campaign config: defaults filled in and input files hashed."""

    if specification.get("format") not in {None, SPEC_FORMAT}:
        raise CampaignError("unsupported campaign specification format")
    _reject_unknown_keys(specification, SPECIFICATION_KEYS, "campaign specification")
    mode = _workflow_mode(specification)
    alchemical = mode == "alchemical"
    config = json.loads(json.dumps(specification))
    config["format"] = FORMAT
    config["output_root"] = str(output_root)
    config["implementation"] = _implementation_identity()
    config["systems"] = _normalize_systems(specification.get("systems"), base)
    config["endpoints"] = _normalize_endpoints(specification.get("endpoints"), base)
    for key in ("temperature_K", "timestep_fs"):
        config[key] = _positive(specification.get(key), key)
    config["pressure_GPa"] = _finite(specification.get("pressure_GPa"), "pressure_GPa")
    default_ps = 3.0 if alchemical else None
    switching_ps = specification.get("switching_ps")
    if switching_ps is None and alchemical:
        switching_ps = [default_ps]
    config["switching_ps"] = _switching_durations(switching_ps, config["timestep_fs"])
    config["reference_switching_ps"] = _positive(
        specification.get("reference_switching_ps", default_ps), "reference_switching_ps"
    )
    config.setdefault("replicas", 1 if alchemical else None)
    for key in ("replicas", "checkpoint_interval_steps", "guard_interval_steps"):
        config[key] = _positive_int(config.get(key), key)
    config.setdefault("schedule", SCHEDULE)
    npt = config["npt"] = dict(_required_mapping(config.get("npt"), "npt"))
    if alchemical:
        npt.setdefault("equilibration_steps", switching_steps(1.0, config["timestep_fs"]))
        npt.setdefault("sampling_steps", 0)
    npt.setdefault("cell_mode", "full" if alchemical else "isotropic")
    if "ensemble_convention" not in config:
        config["ensemble_convention"] = _ensemble_convention(config)
    _validate_config(config, output_root)
    return config


# ---- checks of a config, on initialization and on every load ----


def _validate_model_artifacts(config: Mapping[str, Any]) -> None:
    for name, system in config["systems"].items():
        _artifact_path(system["structure"], f"system {name!r} structure")
    for name, endpoint in config["endpoints"].items():
        if endpoint.get("pretrained_model") is not None:
            from tips.microuma.pretrained import native_library_path, pretrained_model_path

            pretrained_model_path(str(endpoint["pretrained_model"]), artifact="weights")
            native_library_path()
            continue
        for key in ("weights", "native_library", "checkpoint"):
            if key in endpoint:
                _artifact_path(endpoint[key], f"endpoint {name!r} {key.replace('_', ' ')}")


def _validate_endpoint(name: str, specification: Mapping[str, Any]) -> None:
    label = f"endpoint {_identifier(name, 'endpoint name')!r}"
    backend = specification.get("backend")
    if backend not in ENDPOINT_KEYS:
        raise CampaignError(f"{label} has an unsupported backend")
    for key in ENDPOINT_KEYS[backend][0]:
        if specification.get(key) is None:
            raise CampaignError(f"{label} has no {key}")
    device = specification["device"]
    if isinstance(device, bool) or not isinstance(device, (int, str)):
        raise CampaignError(f"{label} device must be a string or integer")
    environment = _required_mapping(specification.get("environment", {}), f"{label} environment")
    for key in environment:
        if not isinstance(key, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise CampaignError(f"{label} has an invalid environment key")
    for key in ("pretrained_model", "task_name", "required_execution_mode"):
        value = specification.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise CampaignError(f"{label} {key} must be a nonempty string")
    if backend == "microuma":
        if specification["neighbor_backend"] not in {"auto", "nvidia", "ase"}:
            raise CampaignError(f"{label} has an invalid neighbor_backend")
        _positive_int(specification["neighbor_allocation"], f"{label} neighbor_allocation")
        if specification.get("pretrained_model") is None and not all(
            key in specification for key in ("weights", "native_library")
        ):
            raise CampaignError(f"{label} has incomplete external artifacts")
    else:
        settings = specification["inference_settings"]
        if not isinstance(settings, Mapping) and not (isinstance(settings, str) and settings):
            raise CampaignError(
                f"{label} inference_settings must be a name or an object of "
                "fairchem InferenceSettings fields"
            )


def _validate_system(name: str, specification: Mapping[str, Any]) -> None:
    label = f"system {_identifier(name, 'system name')!r}"
    repeat = specification.get("repeat")
    if not isinstance(repeat, list) or len(repeat) != 3:
        raise CampaignError(f"{label} has invalid repeat")
    for value in repeat:
        _positive_int(value, f"{label} repeat")
    for key in ("atom_count", "primitive_atoms"):
        _positive_int(specification.get(key), f"{label} {key}")
    if specification.get("nearest_neighbor_cutoff_A") is not None:
        _positive(specification["nearest_neighbor_cutoff_A"], f"{label} nearest_neighbor_cutoff_A")


def _validate_stage_lengths(config: Mapping[str, Any]) -> None:
    """Checkpoints, lambda updates and stage ends must fall on outer steps and on site checks."""

    lengths = {"checkpoint_interval_steps": int(config["checkpoint_interval_steps"])}
    for duration in config["switching_ps"]:
        lengths[f"switching_ps {float(duration):g}"] = switching_steps(
            float(duration), float(config["timestep_fs"])
        )
    npt = {"npt.equilibration_steps": int(config["npt"]["equilibration_steps"])}
    for label, multiple, checked in (
        ("npt.mts_outer_steps", _npt_mts_outer_steps(config), {**npt, **lengths}),
        ("guards.site_check_interval_steps", _site_check_interval_steps(config), lengths),
    ):
        for name, steps in checked.items():
            if steps % multiple:
                raise CampaignError(f"{name} must be a multiple of {label}")


def _validate_config(config: Mapping[str, Any], root: Path) -> None:
    if config.get("format") != FORMAT:
        raise CampaignError("unsupported campaign config format")
    if Path(str(config.get("output_root"))).resolve() != root:
        raise CampaignError("config output_root does not match requested root")
    for key in ("temperature_K", "timestep_fs", "reference_switching_ps"):
        _positive(config.get(key), key)
    _finite(config.get("pressure_GPa"), "pressure_GPa")
    for key in ("replicas", "checkpoint_interval_steps", "guard_interval_steps"):
        _positive_int(config.get(key), key)
    durations = _switching_durations(config.get("switching_ps"), float(config["timestep_fs"]))
    if float(config["reference_switching_ps"]) not in durations:
        raise CampaignError("reference_switching_ps must occur in switching_ps")
    if config.get("schedule") != SCHEDULE:
        raise CampaignError("unsupported switching schedule")
    base_seed = config.get("base_seed")
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise CampaignError("base_seed must be a non-negative integer")
    mode = _workflow_mode(config)
    if any(key in config for key in FORBIDDEN_KEYS[mode]):
        raise CampaignError(f"{mode} mode forbids {' and '.join(FORBIDDEN_KEYS[mode])} settings")
    _selected_endpoints(config)
    for name, specification in config["endpoints"].items():
        _validate_endpoint(name, specification)
    systems = _required_mapping(config.get("systems"), "systems")
    if not systems:
        raise CampaignError("systems must not be empty")
    for name, specification in systems.items():
        _validate_system(name, specification)

    npt = _required_mapping(config.get("npt"), "npt")
    guards = _required_mapping(config.get("guards"), "guards")
    convergence = _required_mapping(config.get("convergence"), "convergence")
    _reject_unknown_keys(npt, NPT_KEYS, "npt")
    _reject_unknown_keys(guards, GUARD_LIMIT_KEYS + SITE_CHECK_KEYS, "guards")
    _reject_unknown_keys(convergence, CONVERGENCE_KEYS, "convergence")
    counts = ["equilibration_steps", "sample_interval"]
    if mode != "alchemical" or npt.get("sampling_steps") != 0:
        counts.append("sampling_steps")
    for key in counts:
        _positive_int(npt.get(key), f"npt.{key}")
    for key in ("thermostat_damping_fs", "barostat_damping_fs"):
        _positive(npt.get(key), f"npt.{key}")
    _npt_cell_mode(config)
    for key in GUARD_LIMIT_KEYS:
        _positive(guards.get(key), f"guards.{key}")
    if float(guards["maximum_volume_per_atom_A3"]) <= float(guards["minimum_volume_per_atom_A3"]):
        raise CampaignError("maximum volume guard must exceed minimum volume guard")
    for key in CONVERGENCE_KEYS:
        _positive(convergence.get(key), f"convergence.{key}")
    if mode == "alchemical":
        _site_check_same_element(config)
        _validate_stage_lengths(config)
    else:
        for section, keys in (("npt", ("mts_outer_steps",)), ("guards", SITE_CHECK_KEYS)):
            for key in keys:
                if key in config[section]:
                    raise CampaignError(f"{section}.{key} applies only to alchemical switching")
        frenkel_ladd = _required_mapping(config.get("frenkel_ladd"), "frenkel_ladd")
        unexpected = sorted(set(frenkel_ladd) - set(FRENKEL_LADD_KEYS))
        if unexpected:
            raise CampaignError("frenkel_ladd contains mode-level fields: " + ", ".join(unexpected))
        for key in ("equilibration_steps", "calibration_steps", "sample_interval"):
            _positive_int(frenkel_ladd.get(key), f"frenkel_ladd.{key}")
        _positive(frenkel_ladd.get("thermostat_damping_fs"), "frenkel_ladd.thermostat_damping_fs")
    _validate_model_artifacts(config)


# ---- campaign root ----


def _task_manifest(
    config: Mapping[str, Any], root: Path, *, kinds: set[str] | None = None
) -> dict[str, Any]:
    """Tasks of every system and replica with the ids of the tasks each one requires."""

    tasks: list[dict[str, Any]] = []
    mode = _workflow_mode(config)
    for system in config["systems"]:
        for replica in range(int(config["replicas"])):
            common: dict[str, Any] = {"system": system, "replica": replica}
            prefix, requires = "alchemical", []
            suffix = f"{system}-r{replica:02d}"
            if mode == "frenkel-ladd":
                endpoint = common["endpoint"] = _selected_endpoints(config)[0]
                prefix = "fl"
                suffix += f"-{endpoint}"
                for stage, kind in (
                    ("prepare", "prepare-endpoint"),
                    ("prepare-fl", "prepare-frenkel-ladd"),
                ):
                    task = {"id": f"{stage}-{suffix}", "kind": kind, **common, "requires": requires}
                    tasks.append(task)
                    requires = [task["id"]]
            for duration in config["switching_ps"]:
                tasks.append(
                    {
                        "id": f"{prefix}-{suffix}-{_duration_tag(float(duration))}",
                        "kind": mode,
                        **common,
                        "switching_ps": duration,
                        "requires": requires,
                    }
                )
    if kinds is not None:
        tasks = [task for task in tasks if task["kind"] in kinds]
    indexed = [{"array_index": index, **task} for index, task in enumerate(tasks)]
    return {"format": FORMAT, "mode": mode, "root": str(root), "tasks": indexed}


def initialize_campaign(
    output_root: str | Path, specification: str | Path | Mapping[str, Any]
) -> dict[str, Any]:
    """Create a campaign root from a JSON specification, or check that an existing root matches it.

    Relative paths in a specification file start from its directory, those of a mapping from the
    working directory.
    """

    root = validate_external_output_root(output_root)
    root.mkdir(parents=True, exist_ok=True)
    for directory in ("runs", "analysis", "cache", "tmp", "logs"):
        (root / directory).mkdir(exist_ok=True)
    base = Path.cwd()
    if not isinstance(specification, Mapping):
        path = Path(specification).expanduser().resolve(strict=True)
        try:
            specification = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CampaignError(f"invalid campaign specification: {path}") from error
        if not isinstance(specification, Mapping):
            raise CampaignError("campaign specification must contain a JSON object")
        base = path.parent
    config = _config_from_spec(root, specification, base)
    config_path = root / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if {**existing, "implementation": None} != {**config, "implementation": None}:
            raise CampaignError(f"refusing to replace incompatible config: {config_path}")
        config = existing
    else:
        atomic_write_json(config_path, config)

    manifests: dict[str, set[str] | None] = {"tasks.json": None}
    if _workflow_mode(config) == "alchemical":
        manifests["alchemical-tasks.json"] = {"alchemical"}
    else:
        manifests["endpoint-tasks.json"] = {"prepare-endpoint"}
        manifests["fl-preparation-tasks.json"] = {"prepare-frenkel-ladd"}
        manifests["frenkel-ladd-tasks.json"] = {"frenkel-ladd"}
    for filename, kinds in manifests.items():
        manifest, manifest_path = _task_manifest(config, root, kinds=kinds), root / filename
        if not manifest_path.exists():
            atomic_write_json(manifest_path, manifest)
        elif json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise CampaignError(f"refusing to replace incompatible task manifest: {manifest_path}")

    provenance_path = root / "provenance.json"
    if not provenance_path.exists():
        provenance = {
            "format": FORMAT,
            "created_unix_s": time.time(),
            "host": platform.node(),
            "python": sys.version,
            "packages": _package_versions(),
            "implementation": config["implementation"],
            "mode": config["mode"],
            "selected_endpoints": list(_selected_endpoints(config)),
            "endpoints": config["endpoints"],
        }
        atomic_write_json(provenance_path, provenance)
    return config


def load_campaign(output_root: str | Path) -> tuple[Path, dict[str, Any]]:
    root = validate_external_output_root(output_root)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise CampaignError(f"campaign is not initialized: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_config(config, root)
    return root, config
