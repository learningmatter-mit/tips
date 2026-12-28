"""Settings of a Frenkel-Ladd run, their validation, and the errors of the workflow."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

_CONFIG_FORMAT = "microuma-frenkel-ladd-config-v1"
_KELVIN_COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")
# Site identity is checked on positions averaged over this many consecutive samples
# (1 ps at the default 100-step stride and 1 fs timestep), which removes thermal noise.
_SITE_BLOCK_SAMPLES = 10
_RUNTIME_PATHS = ("core_library", "plugin_library", "lammps_executable")


class FrenkelLaddError(RuntimeError):
    """A workflow or analysis failure."""


class _ScientificRejection(FrenkelLaddError):
    """A completed simulation whose state cannot be labeled."""

    def __init__(self, reason: str, message: str, *, diagnostics: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.diagnostics = dict(diagnostics or {})

    def to_dict(self) -> dict[str, Any]:
        """Record stored in stage manifests and campaigns."""

        return {"reason": self.reason, "message": str(self), "diagnostics": self.diagnostics}


class NPTScientificRejection(_ScientificRejection):
    """NPT found an unusable solid state."""


class FLScientificRejection(_ScientificRejection):
    """Calibration or switching lost the reference solid."""


class ConfigurationError(ValueError):
    """An inconsistent Frenkel-Ladd configuration."""


def _number(value: Any, name: str, kind: type, valid: Callable[[Any], bool], description: str) -> Any:
    """Convert a setting to ``kind``, or raise an error that names it."""

    if not isinstance(value, bool):
        try:
            result = kind(value)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(f"{name} must be {description}") from error
        if valid(result) and (kind is float or result == value):
            return result
    raise ConfigurationError(f"{name} must be {description}")


def _positive_float(value: Any, name: str) -> float:
    return _number(value, name, float, lambda x: math.isfinite(x) and x > 0.0, "a finite positive number")


def _finite_float(value: Any, name: str) -> float:
    return _number(value, name, float, math.isfinite, "a finite number")


def _positive_int(value: Any, name: str) -> int:
    return _number(value, name, int, lambda x: x > 0, "a positive integer")


def _nonnegative_int(value: Any, name: str) -> int:
    return _number(value, name, int, lambda x: x >= 0, "a non-negative integer")


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean")
    return value


def _repeat(value: Any, name: str) -> tuple[int, ...]:
    try:
        repeat = tuple(_positive_int(item, f"{name}[{index}]") for index, item in enumerate(value))
    except TypeError as error:
        raise ConfigurationError(f"{name} must contain three positive integers") from error
    if len(repeat) != 3:
        raise ConfigurationError(f"{name} must contain three positive integers")
    return repeat


def _springs(value: Any, name: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise ConfigurationError(f"{name} must be a nonempty object of spring types and values")
    return {str(label): _positive_float(spring, f"{name}.{label}") for label, spring in value.items()}


def _lammps_seed(value: Any, name: str = "seed") -> int:
    seed = _positive_int(value, name)
    if seed >= 900_000_000:
        raise ConfigurationError(f"{name} must be less than 900000000")
    return seed


def _optional_path(value: Any, *, base_directory: Path) -> Path | None:
    if value is None:
        return None
    path = Path(os.fspath(value)).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def _coerce(config: Any, converters: Mapping[str, Callable[[Any, str], Any]], prefix: str = "") -> None:
    """Replace fields of a frozen configuration with their validated values."""

    for name, convert in converters.items():
        object.__setattr__(config, name, convert(getattr(config, name), prefix + name))


def _reject_unknown_keys(value: Mapping[str, Any], allowed: set[str], section: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ConfigurationError(f"unknown {section} keys: {', '.join(sorted(unknown))}")


def _section(cls: type, value: Any, name: str) -> Any:
    """Build the nested configuration ``cls`` from an instance, a mapping, or None for the defaults."""

    if isinstance(value, cls):
        return value
    if value is None:
        return cls()
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be an object")
    _reject_unknown_keys(value, {item.name for item in fields(cls)}, name)
    return cls(**value)


def _check_sampling(config: NPTConfig | SpringCalibrationConfig, name: str) -> None:
    if config.sampling_steps < _SITE_BLOCK_SAMPLES * config.sample_stride:
        raise ConfigurationError(
            f"{name}.sampling_steps must cover {_SITE_BLOCK_SAMPLES} samples for the site-identity check"
        )
    if config.sampling_steps % config.sample_stride:
        raise ConfigurationError(f"{name}.sampling_steps must be divisible by {name}.sample_stride")


@dataclass(frozen=True)
class FrenkelLaddSchedule:
    """Switching schedule understood by the native LAMMPS fix."""

    kind: str = "polynomial"
    table_path: Path | None = None

    def __post_init__(self) -> None:
        kind = str(self.kind).lower()
        if kind == "table":
            kind = "file"
        if kind not in {"polynomial", "linear", "file"}:
            raise ConfigurationError("schedule kind must be polynomial, linear, or file")
        if (kind == "file") != (self.table_path is not None):
            raise ConfigurationError("schedule table_path is required for, and only valid with, kind file")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "table_path", _optional_path(self.table_path, base_directory=Path()))

    @classmethod
    def from_value(cls, value: Any, *, base_directory: Path) -> FrenkelLaddSchedule:
        """Build a schedule from a name, a table path, a mapping, or None for the default."""

        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, (str, os.PathLike)):
            text = os.fspath(value)
            if text.lower() in {"polynomial", "linear"}:
                return cls(kind=text.lower())
            return cls(kind="file", table_path=_optional_path(text, base_directory=base_directory))
        if not isinstance(value, Mapping):
            raise ConfigurationError("schedule must be a name, path, or object")
        _reject_unknown_keys(value, {"kind", "table_path", "path"}, "schedule")
        path = value.get("table_path", value.get("path"))
        return cls(
            kind=str(value.get("kind", "file" if path is not None else "polynomial")),
            table_path=_optional_path(path, base_directory=base_directory),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table_path": None if self.table_path is None else str(self.table_path),
        }


@dataclass(frozen=True)
class NPTBarostatSpec:
    """Built-in LAMMPS pressure degrees of freedom for a symmetry-aligned cell.

    Trigonal and hexagonal cells use the hexagonal setting with ``c`` along ``z``. A monoclinic
    cell uses the unique-``b`` setting and therefore the ``xz`` tilt.
    """

    name: str
    normal_components: tuple[str, ...]
    shear_components: tuple[str, ...] = ()
    couple: str = "none"

    @property
    def requires_triclinic_box(self) -> bool:
        """Whether the LAMMPS box needs tilt factors."""

        return bool(self.shear_components) or self.name in {"trigonal", "hexagonal"}

    @property
    def kelvin_component_groups(self) -> tuple[tuple[str, ...], ...]:
        """Independent strain components, with coupled normals in one group."""

        axes = () if self.couple == "none" else tuple(self.couple)
        coupled = tuple(2 * axis for axis in self.normal_components if axis in axes)
        groups: list[tuple[str, ...]] = []
        for axis in self.normal_components:
            group = coupled if axis in axes else (2 * axis,)
            if group not in groups:
                groups.append(group)
        groups.extend((component,) for component in _KELVIN_COMPONENTS if component in self.shear_components)
        return tuple(groups)


_NPT_BAROSTAT_POLICIES = {
    "iso": NPTBarostatSpec("iso", ("x", "y", "z"), couple="xyz"),
    "aniso": NPTBarostatSpec("aniso", ("x", "y", "z")),
    "tri": NPTBarostatSpec("tri", ("x", "y", "z"), ("xy", "xz", "yz")),
    "cubic": NPTBarostatSpec("cubic", ("x", "y", "z"), couple="xyz"),
    "tetragonal": NPTBarostatSpec("tetragonal", ("x", "y", "z"), couple="xy"),
    "trigonal": NPTBarostatSpec("trigonal", ("x", "y", "z"), couple="xy"),
    "hexagonal": NPTBarostatSpec("hexagonal", ("x", "y", "z"), couple="xy"),
    "orthorhombic": NPTBarostatSpec("orthorhombic", ("x", "y", "z")),
    "monoclinic": NPTBarostatSpec("monoclinic", ("x", "y", "z"), ("xz",)),
    "triclinic": NPTBarostatSpec("triclinic", ("x", "y", "z"), ("xy", "xz", "yz")),
}
# LAMMPS coupling keywords, written in fix nph's compact form.
_KEYWORD_NPT_MODES = frozenset({"iso", "aniso", "tri"})


def npt_barostat_spec(mode: str) -> NPTBarostatSpec:
    """Barostat of a LAMMPS coupling keyword (iso, aniso, tri) or a crystal system."""

    try:
        return _NPT_BAROSTAT_POLICIES[str(mode).lower()]
    except KeyError as error:
        choices = ", ".join(_NPT_BAROSTAT_POLICIES)
        raise ConfigurationError(f"npt.mode must be one of: {choices}") from error


@dataclass(frozen=True)
class NPTConfig:
    """Settings of the optional NPT stage that prepares the cell."""

    mode: str = "iso"
    target_pressure_GPa: float = 0.0
    equilibration_steps: int = 20_000
    sampling_steps: int = 20_000
    sample_stride: int = 100
    pressure_damping_fs: float = 1_000.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", str(self.mode).lower())
        npt_barostat_spec(self.mode)
        converters = {
            "target_pressure_GPa": _finite_float,
            "equilibration_steps": _positive_int,
            "sampling_steps": _positive_int,
            "sample_stride": _positive_int,
            "pressure_damping_fs": _positive_float,
        }
        _coerce(self, converters, prefix="npt.")
        _check_sampling(self, "npt")

    @property
    def barostat_spec(self) -> NPTBarostatSpec:
        return npt_barostat_spec(self.mode)


@dataclass(frozen=True)
class SpringCalibrationConfig:
    """Settings of the fixed-cell trajectory that estimates the Einstein springs.

    A mean position farther than ``maximum_mean_site_displacement_A`` from its site rejects the
    state, except that up to ``tolerated_shifted_atoms`` atoms may sit within
    ``tolerated_mean_site_displacement_A``: a few large-amplitude atoms can exceed the limit by
    sampling noise alone.
    """

    equilibration_steps: int = 20_000
    sampling_steps: int = 20_000
    sample_stride: int = 100
    temperature_damping_fs: float = 100.0
    maximum_mean_site_displacement_A: float = 0.3
    tolerated_shifted_atoms: int = 0
    tolerated_mean_site_displacement_A: float | None = None

    def __post_init__(self) -> None:
        converters = {
            "equilibration_steps": _positive_int,
            "sampling_steps": _positive_int,
            "sample_stride": _positive_int,
            "temperature_damping_fs": _positive_float,
            "maximum_mean_site_displacement_A": _positive_float,
            "tolerated_shifted_atoms": _nonnegative_int,
        }
        if self.tolerated_mean_site_displacement_A is not None:
            converters["tolerated_mean_site_displacement_A"] = _positive_float
        _coerce(self, converters, prefix="calibration.")
        if self.tolerated_mean_site_displacement_A is None:
            if self.tolerated_shifted_atoms:
                raise ConfigurationError(
                    "calibration.tolerated_shifted_atoms requires calibration.tolerated_mean_site_displacement_A"
                )
        elif self.tolerated_mean_site_displacement_A < self.maximum_mean_site_displacement_A:
            raise ConfigurationError(
                "calibration.tolerated_mean_site_displacement_A must not be below "
                "calibration.maximum_mean_site_displacement_A"
            )
        _check_sampling(self, "calibration")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        # Written only when in use, so that stage digests depend only on the options in use.
        if not self.tolerated_shifted_atoms:
            del value["tolerated_shifted_atoms"], value["tolerated_mean_site_displacement_A"]
        return value


@dataclass(frozen=True)
class FrenkelLaddConfig:
    """Complete, JSON-serializable configuration of a Frenkel-Ladd run."""

    structure: Path
    output_directory: Path
    temperature_K: float
    timestep_fs: float
    equilibration_steps: int
    switching_steps: int
    model: str | Path = "omat-uma50"
    repeat: tuple[int, int, int] = (1, 1, 1)
    replicas: int = 3
    replicas_per_gpu: int = 1
    base_seed: int = 20_260_829
    schedule: FrenkelLaddSchedule = field(default_factory=FrenkelLaddSchedule)
    cell_mode: str = "fixed"
    npt: NPTConfig = field(default_factory=NPTConfig)
    calibration: SpringCalibrationConfig = field(default_factory=SpringCalibrationConfig)
    spring_constants_eV_A2: Mapping[str, float] | None = None
    primitive_cell_volume_A3: float | None = None
    report_gibbs: bool = False
    thermo_interval: int = 1_000
    max_com_drift_A: float = 1.0e-6
    langevin_gjf: bool = False
    core_library: Path | None = None
    plugin_library: Path | None = None
    lammps_executable: Path | None = None
    lammps_arguments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("structure", "output_directory"):
            object.__setattr__(self, name, Path(getattr(self, name)).expanduser().resolve())
        if isinstance(self.model, os.PathLike):
            object.__setattr__(self, "model", Path(self.model).expanduser().resolve())
        elif not isinstance(self.model, str) or not self.model.strip():
            raise ConfigurationError("model must be a pretrained model name or weights path")
        converters = {
            "temperature_K": _positive_float,
            "timestep_fs": _positive_float,
            "equilibration_steps": _nonnegative_int,
            "switching_steps": _positive_int,
            "repeat": _repeat,
            "replicas": _positive_int,
            "replicas_per_gpu": _positive_int,
            "base_seed": _lammps_seed,
            "schedule": lambda value, _: FrenkelLaddSchedule.from_value(value, base_directory=Path()),
            "cell_mode": lambda value, _: str(value).lower(),
            "npt": lambda value, name: _section(NPTConfig, value, name),
            "calibration": lambda value, name: _section(SpringCalibrationConfig, value, name),
            "report_gibbs": _boolean,
            "thermo_interval": _positive_int,
            "max_com_drift_A": _positive_float,
            "langevin_gjf": _boolean,
        }
        if self.spring_constants_eV_A2 is not None:
            converters["spring_constants_eV_A2"] = _springs
        if self.primitive_cell_volume_A3 is not None:
            converters["primitive_cell_volume_A3"] = _positive_float
        for name in _RUNTIME_PATHS:
            converters[name] = lambda value, _: _optional_path(value, base_directory=Path())
        _coerce(self, converters)
        if self.replicas_per_gpu > self.replicas:
            raise ConfigurationError("replicas_per_gpu must not exceed replicas")
        # The bath of the last replica uses the largest seed.
        if self.base_seed + 10_000 + 104_729 * (self.replicas - 1) + 17 >= 900_000_000:
            raise ConfigurationError("base_seed and replicas produce a LAMMPS seed >= 900000000")
        if self.cell_mode not in {"fixed", "npt"}:
            raise ConfigurationError("cell_mode must be fixed or npt")
        if isinstance(self.lammps_arguments, str):
            raise ConfigurationError("lammps_arguments must be an array of strings")
        object.__setattr__(self, "lammps_arguments", tuple(str(value) for value in self.lammps_arguments))

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], *, base_directory: str | os.PathLike[str] | None = None
    ) -> FrenkelLaddConfig:
        """Build a configuration, resolving relative paths against ``base_directory``."""

        if not isinstance(value, Mapping):
            raise ConfigurationError("configuration root must be a JSON object")
        if value.get("format", _CONFIG_FORMAT) != _CONFIG_FORMAT:
            raise ConfigurationError(f"unsupported Frenkel-Ladd config format: {value['format']}")
        base = Path.cwd() if base_directory is None else Path(base_directory).expanduser().resolve()
        _reject_unknown_keys(value, {"format", *(item.name for item in fields(cls))}, "configuration")
        required = {item.name for item in fields(cls) if item.default is MISSING and item.default_factory is MISSING}
        missing = required - set(value)
        if missing:
            raise ConfigurationError(f"missing required configuration keys: {', '.join(sorted(missing))}")
        data = dict(value)
        data.pop("format", None)
        data["schedule"] = FrenkelLaddSchedule.from_value(data.get("schedule"), base_directory=base)
        data["npt"] = _section(NPTConfig, data.get("npt"), "npt")
        data["calibration"] = _section(SpringCalibrationConfig, data.get("calibration"), "calibration")
        paths = ["structure", "output_directory", *_RUNTIME_PATHS]
        model = data.get("model")
        if isinstance(model, os.PathLike) or (
            isinstance(model, str) and (Path(model).suffix != "" or "/" in model or "\\" in model)
        ):
            paths.append("model")
        for key in paths:
            if key in data:
                data[key] = _optional_path(data[key], base_directory=base)
        for key in ("repeat", "lammps_arguments"):
            if key in data and not isinstance(data[key], str):
                data[key] = tuple(data[key])
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> FrenkelLaddConfig:
        config_path = Path(path).expanduser().resolve(strict=True)
        try:
            value = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ConfigurationError(f"invalid JSON in {config_path}: {error}") from error
        return cls.from_mapping(value, base_directory=config_path.parent)

    def to_dict(self) -> dict[str, Any]:
        data = {"format": _CONFIG_FORMAT} | {item.name: getattr(self, item.name) for item in fields(self)}
        for name in ("structure", "output_directory", "model", *_RUNTIME_PATHS):
            if data[name] is not None:
                data[name] = str(data[name])
        for name in ("repeat", "lammps_arguments"):
            data[name] = list(data[name])
        data["schedule"] = self.schedule.to_dict()
        data["npt"] = asdict(self.npt)
        data["calibration"] = self.calibration.to_dict()
        # Written only when in use, so that stage digests depend only on the options in use.
        if not self.langevin_gjf:
            del data["langevin_gjf"]
        return data


def _validate_schedule_table(path: Path, switching_steps: int) -> np.ndarray:
    """Read the ``switching_steps + 1`` lambda values of a schedule table."""

    try:
        values = np.asarray(path.read_text(encoding="utf-8").split(), dtype=np.float64)
    except (OSError, ValueError) as error:
        raise ConfigurationError(f"cannot read schedule table {path}: {error}") from error
    if values.size != switching_steps + 1:
        raise ConfigurationError(f"schedule table must contain {switching_steps + 1} lambda values")
    if not np.isfinite(values).all() or np.any(np.diff(values) < 0.0):
        raise ConfigurationError("schedule table values must be finite and nondecreasing")
    if np.any((values < 0.0) | (values > 1.0)) or values[0] > 1.0e-12 or values[-1] < 1.0 - 1.0e-12:
        raise ConfigurationError("schedule table values must lie in [0, 1], start at 0, and end at 1")
    return values
