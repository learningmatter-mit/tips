"""ASE calculators of the workflow: the microUMA and fairchem endpoints and the potentials that mix them."""

from __future__ import annotations

import gc
import json
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from .common import (
    CampaignError,
    _artifact_path,
    _artifact_record,
    _finite,
    _positive_int,
    json_fingerprint,
)
from .dynamics import _load_system_atoms

# ---- endpoint calculators ----


def resolved_execution_mode(calculator: Any) -> str | None:
    """The backend mode a fairchem calculator resolved to, or ``None`` when it reports none."""

    predictor = getattr(calculator, "predictor", None)
    settings = getattr(predictor, "inference_settings", None)
    mode = getattr(settings, "execution_mode", None)
    return None if mode is None else str(getattr(mode, "value", mode))


def assert_resolved_execution_mode(calculator: Any, required_mode: str | None) -> str | None:
    """Return the resolved backend mode and fail when it differs from a required one."""

    observed = resolved_execution_mode(calculator)
    if required_mode is not None and observed != required_mode:
        raise RuntimeError(
            f"fairchem calculator resolved execution mode {observed!r}; required {required_mode!r}"
        )
    return observed


def fairchem_inference_settings(value: str | Mapping[str, Any]) -> Any:
    """A registered fairchem setting name (``"default"``, ``"turbo"``) or an InferenceSettings object."""

    if isinstance(value, str):
        return value
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    return InferenceSettings(**dict(value))


def _fairchem_revision_provenance() -> dict[str, Any]:
    """Version of the installed fairchem and, when pip recorded it, the repository and commit."""

    try:
        distribution = metadata.distribution("fairchem-core")
    except metadata.PackageNotFoundError as error:
        raise CampaignError("fairchem-core is not installed") from error
    record: dict[str, Any] = {"package": "fairchem-core", "version": distribution.version}
    try:
        direct_url = json.loads(distribution.read_text("direct_url.json"))
    except (TypeError, json.JSONDecodeError):
        return record
    if not isinstance(direct_url, Mapping):
        return record
    vcs_info = direct_url.get("vcs_info")
    vcs_info = vcs_info if isinstance(vcs_info, Mapping) else {}
    repository = direct_url.get("url")
    if isinstance(repository, str) and not repository.startswith(("https://", "ssh://", "git+")):
        repository = None
    fields = {
        "repository": repository,
        "vcs": vcs_info.get("vcs"),
        "commit": vcs_info.get("commit_id"),
        "subdirectory": direct_url.get("subdirectory"),
    }
    return record | {key: value for key, value in fields.items() if isinstance(value, str)}


def _configure_runtime(
    root: Path,
    requested_environment: Mapping[str, Any] | None = None,
    runtime_root: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Set the cache directories and the environment requested by an endpoint.

    The caches lie below ``$MICROUMA_RUNTIME_ROOT``, else *runtime_root*, else the campaign root.
    """

    configured_root = os.environ.get("MICROUMA_RUNTIME_ROOT") or runtime_root
    workspace = root
    if configured_root is not None:
        workspace = (root / Path(configured_root).expanduser()).resolve()
    cache = workspace / "cache"
    runtime = {
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "TORCH_HOME": str(cache / "torch"),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch-extensions"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "WARP_CACHE_PATH": str(cache / "warp"),
        "TMPDIR": str(workspace / "tmp"),
    }
    for directory in runtime.values():
        Path(directory).mkdir(parents=True, exist_ok=True)
    os.environ.update(runtime)
    for key, raw_value in (requested_environment or {}).items():
        value = str(raw_value)
        previous = os.environ.get(key)
        if previous is not None and previous != value:
            raise CampaignError(f"{key}={previous!r}; this campaign requires {value!r}")
        os.environ[key] = runtime[key] = value
    return runtime


def make_microuma_calculator(
    config: Mapping[str, Any], root: Path, endpoint: str
) -> tuple[Any, dict[str, Any]]:
    """Build a native microUMA calculator and its provenance record."""

    specification = config["endpoints"][endpoint]
    runtime = _configure_runtime(root, specification.get("environment"), config.get("runtime_root"))
    from tips.microuma.native import NativeMicroUMACalculator

    arguments = {
        "device": specification["device"],
        "neighbor_backend": specification["neighbor_backend"],
        "neighbor_allocation": int(specification["neighbor_allocation"]),
    }
    pretrained = specification.get("pretrained_model")
    if pretrained is not None:
        calculator = NativeMicroUMACalculator.from_pretrained(str(pretrained), **arguments)
    else:
        calculator = NativeMicroUMACalculator(
            weights_path=_artifact_path(specification["weights"], f"{endpoint} weights"),
            core_path=_artifact_path(specification["native_library"], f"{endpoint} native library"),
            **arguments,
        )
    potential = calculator.potential
    provenance = {
        "endpoint": endpoint,
        "backend": "microuma",
        "calculator": "tips.microuma.native.NativeMicroUMACalculator",
        "pretrained_model": pretrained,
        "weights": _artifact_record(potential.weights_path),
        "native_library": _artifact_record(potential.core_path),
        "device": str(specification["device"]),
        "neighbor_backend": calculator.resolved_neighbor_backend,
        "neighbor_allocation": calculator.neighbor_allocation,
        "runtime_environment": runtime,
    }
    return calculator, provenance


def make_fairchem_calculator(
    config: Mapping[str, Any], root: Path, endpoint: str
) -> tuple[Any, dict[str, Any]]:
    """Build a fairchem calculator, check its backend mode, and return it with its provenance record."""

    specification = config["endpoints"][endpoint]
    checkpoint = _artifact_path(specification["checkpoint"], f"{endpoint} checkpoint")
    fairchem_provenance = _fairchem_revision_provenance()
    runtime = _configure_runtime(root, specification.get("environment"), config.get("runtime_root"))
    from fairchem.core import FAIRChemCalculator

    calculator = FAIRChemCalculator.from_model_checkpoint(
        str(checkpoint),
        task_name=specification["task_name"],
        inference_settings=fairchem_inference_settings(specification["inference_settings"]),
        device=specification["device"],
    )
    actual_mode = assert_resolved_execution_mode(
        calculator, specification.get("required_execution_mode")
    )
    provenance = {
        "endpoint": endpoint,
        "backend": "fairchem",
        "calculator": "fairchem.core.FAIRChemCalculator",
        "checkpoint": _artifact_record(checkpoint),
        "requested_inference_setting": specification["inference_settings"],
        "actual_execution_mode": actual_mode,
        "fairchem": fairchem_provenance,
        "device": str(specification["device"]),
        "runtime_environment": runtime,
    }
    return calculator, provenance


# Fingerprint, calculator and provenance by endpoint, kept between the tasks of a process inside
# reusable_calculators(); None disables reuse.
_REUSABLE_CALCULATORS: dict[str, tuple[str, Any, dict[str, Any]]] | None = None


@contextmanager
def reusable_calculators():
    """Reuse each endpoint's calculator across tasks with the same endpoint and composition.

    fairchem calculators with merged experts (``merge_mole``) serve one composition only.
    """

    global _REUSABLE_CALCULATORS
    previous = _REUSABLE_CALCULATORS
    _REUSABLE_CALCULATORS = {}
    try:
        yield
    finally:
        _REUSABLE_CALCULATORS = previous


def _release_gpu_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_calculator(
    endpoint: str, config: Mapping[str, Any], root: Path
) -> tuple[Any, dict[str, Any]]:
    if config["endpoints"][endpoint]["backend"] == "microuma":
        return make_microuma_calculator(config, root, endpoint)
    return make_fairchem_calculator(config, root, endpoint)


def make_calculator(
    endpoint: str, config: Mapping[str, Any], root: Path, *, system: str | None = None
) -> tuple[Any, dict[str, Any]]:
    """Build an endpoint calculator, or reuse one inside :func:`reusable_calculators`."""

    if _REUSABLE_CALCULATORS is None or system is None:
        return _build_calculator(endpoint, config, root)
    specification = config["endpoints"][endpoint]
    composition = _load_system_atoms(config, system).get_chemical_formula()
    key = json_fingerprint({"endpoint": specification, "composition": composition})
    cached = _REUSABLE_CALCULATORS.pop(endpoint, None)
    if cached is not None and cached[0] == key:
        _, calculator, provenance = cached
        # A fairchem calculator that fell back to another backend is rebuilt.
        required_mode = specification.get("required_execution_mode")
        if required_mode in (None, resolved_execution_mode(calculator)):
            _configure_runtime(root, specification.get("environment"), config.get("runtime_root"))
            _REUSABLE_CALCULATORS[endpoint] = cached
            return calculator, {**provenance, "reused_in_process": True}
        del calculator
    del cached
    _release_gpu_memory()
    calculator, provenance = _build_calculator(endpoint, config, root)
    _REUSABLE_CALCULATORS[endpoint] = (key, calculator, provenance)
    return calculator, provenance


# ---- mixed potentials ----


class AlchemicalCalculator(Calculator):
    """The mixed potential ``(1 - lambda) U_A + lambda U_B`` and its gap ``U_B - U_A``."""

    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, calculator_a: Any, calculator_b: Any, lambda_value: float = 0.0) -> None:
        super().__init__()
        self.calculator_a = calculator_a
        self.calculator_b = calculator_b
        self.lambda_value = 0.0
        self.set_lambda(lambda_value)

    def set_lambda(self, value: float) -> None:
        new_value = _finite(value, "lambda")
        if not 0.0 <= new_value <= 1.0:
            raise ValueError("lambda must lie in [0, 1]")
        if new_value != self.lambda_value:
            self.lambda_value = new_value
            self.reset()

    def _endpoint_results(self, calculator: Any) -> tuple[float, np.ndarray, np.ndarray]:
        energy = float(calculator.get_potential_energy(self.atoms))
        forces = np.asarray(calculator.get_forces(self.atoms), dtype=np.float64)
        stress = np.asarray(calculator.get_stress(self.atoms), dtype=np.float64)
        return energy, forces, stress

    def _mixture(self, force_weight_b: float) -> dict[str, Any]:
        """Energy at lambda, with forces and stress mixed at the weight *force_weight_b* of B."""

        energy_a, forces_a, stress_a = self._endpoint_results(self.calculator_a)
        energy_b, forces_b, stress_b = self._endpoint_results(self.calculator_b)
        energy = (1.0 - self.lambda_value) * energy_a + self.lambda_value * energy_b
        force_weight_a = 1.0 - force_weight_b
        return {
            "energy": energy,
            "free_energy": energy,
            "forces": force_weight_a * forces_a + force_weight_b * forces_b,
            "stress": force_weight_a * stress_a + force_weight_b * stress_b,
            "endpoint_energies_eV": np.asarray([energy_a, energy_b]),
            "energy_gap_eV": energy_b - energy_a,
        }

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results = self._mixture(self.lambda_value)

    def energy_gap(self, atoms: Any) -> float:
        self.get_potential_energy(atoms)
        return float(self.results["energy_gap_eV"])


class MultipleTimeStepCalculator(AlchemicalCalculator):
    """Impulse multiple-time-step forces of ``U_A + lambda (U_B - U_A)``.

    On an outer configuration, one in every ``outer_steps``, the force and stress of the slow term
    ``lambda (U_B - U_A)`` are scaled by ``outer_steps``. The two half steps of the integrator around
    it then apply the impulse of one whole outer step. Other configurations evaluate calculator A only.
    The driver sets ``next_configuration_is_outer`` before each step, and a configuration seen again
    keeps the status it got first.
    """

    def __init__(
        self,
        calculator_a: Any,
        calculator_b: Any,
        outer_steps: int,
        lambda_value: float = 0.0,
    ) -> None:
        super().__init__(calculator_a, calculator_b, lambda_value)
        self.outer_steps = _positive_int(outer_steps, "outer_steps")
        self.next_configuration_is_outer = True
        self._configuration: tuple[bytes, bytes] | None = None
        self._configuration_is_outer = True

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        configuration = (
            np.ascontiguousarray(self.atoms.positions, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.atoms.cell.array, dtype=np.float64).tobytes(),
        )
        if configuration != self._configuration:
            self._configuration = configuration
            self._configuration_is_outer = bool(self.next_configuration_is_outer)
        if self._configuration_is_outer:
            self.results = self._mixture(self.outer_steps * self.lambda_value)
        else:
            energy, forces, stress = self._endpoint_results(self.calculator_a)
            self.results = {
                "energy": energy,
                "free_energy": energy,
                "forces": forces,
                "stress": stress,
            }

    def energy_gap(self, atoms: Any) -> float:
        self.get_potential_energy(atoms)
        if "energy_gap_eV" not in self.results:
            raise CampaignError("the energy gap is evaluated only on outer configurations")
        return float(self.results["energy_gap_eV"])


class EinsteinCalculator(Calculator):
    """Fixed-cell Einstein crystal ``sum_i k_i |r_i - r_i0|^2 / 2`` of unwrapped displacements."""

    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        reference_scaled_positions: Sequence[Sequence[float]] | np.ndarray,
        spring_constants_eV_A2: Sequence[float] | np.ndarray,
        reference_cell_A: Sequence[Sequence[float]] | np.ndarray,
    ) -> None:
        super().__init__()
        self.reference_scaled_positions = np.asarray(reference_scaled_positions, dtype=np.float64)
        self.spring_constants = np.asarray(spring_constants_eV_A2, dtype=np.float64)
        self.reference_cell = np.asarray(reference_cell_A, dtype=np.float64)
        if self.reference_scaled_positions.shape != (self.spring_constants.size, 3):
            raise ValueError("one reference site and spring constant are required per atom")
        if self.reference_cell.shape != (3, 3) or not np.all(self.spring_constants > 0.0):
            raise ValueError("invalid Einstein reference cell or spring constants")
        self.anchor_positions = self.reference_scaled_positions @ self.reference_cell

    def displacements(self, atoms: Any) -> np.ndarray:
        cell = np.asarray(atoms.cell, dtype=np.float64)
        if not np.allclose(cell, self.reference_cell, rtol=1.0e-10, atol=1.0e-10):
            raise CampaignError("Einstein switching is fixed-volume; the cell changed")
        return np.asarray(atoms.positions, dtype=np.float64) - self.anchor_positions

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        displacement = self.displacements(self.atoms)
        forces = -self.spring_constants[:, None] * displacement
        energy = 0.5 * float(np.sum(self.spring_constants[:, None] * displacement * displacement))
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": forces,
            # Never drives the fixed cell; the runtime guards read it.
            "stress": np.zeros(6, dtype=np.float64),
        }
