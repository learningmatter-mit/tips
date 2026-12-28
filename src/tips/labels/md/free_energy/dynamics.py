"""Integrators of the workflow, their checkpoint arrays, and the runtime guards on an ``Atoms`` object."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from .common import CampaignError, GuardViolation, _json_array, _positive
from .settings import _npt_cell_mode

# Cell degrees of freedom counted by the thermostat chain of the full-cell MTK barostat: all nine
# components of the cell momentum. ASE 3.30 counts six; the difference in the ensemble is O(1/N).
LABEL_MTK_CELL_DOF = 9


# ---- structures and state arrays ----


def _load_system_atoms(config: Mapping[str, Any], system: str) -> Any:
    from ase.io import read

    if system not in config["systems"]:
        raise ValueError(f"unknown system: {system}")
    specification = config["systems"][system]
    atoms = read(specification["structure"]["path"])
    atoms = atoms.repeat(tuple(int(value) for value in specification["repeat"]))
    for key in ("charge", "spin"):
        atoms.info[key] = int(specification.get(key, atoms.info.get(key, 0)))
    expected = int(specification["atom_count"])
    if len(atoms) != expected:
        raise CampaignError(
            f"{system} construction produced {len(atoms)} atoms, expected {expected}"
        )
    return atoms


def _atoms_arrays(atoms: Any) -> dict[str, np.ndarray]:
    return {
        "numbers": np.asarray(atoms.numbers, dtype=np.int64),
        "positions_A": np.asarray(atoms.positions, dtype=np.float64),
        "cell_A": np.asarray(atoms.cell, dtype=np.float64),
        "pbc": np.asarray(atoms.pbc, dtype=np.uint8),
        "momenta": np.asarray(atoms.get_momenta(), dtype=np.float64),
        "charge": np.asarray(int(atoms.info.get("charge", 0)), dtype=np.int64),
        "spin": np.asarray(int(atoms.info.get("spin", 0)), dtype=np.int64),
    }


def _atoms_from_arrays(arrays: Mapping[str, np.ndarray]) -> Any:
    from ase import Atoms

    atoms = Atoms(
        numbers=np.asarray(arrays["numbers"], dtype=np.int64),
        positions=np.asarray(arrays["positions_A"], dtype=np.float64),
        cell=np.asarray(arrays["cell_A"], dtype=np.float64),
        pbc=np.asarray(arrays["pbc"], dtype=bool),
    )
    atoms.set_momenta(np.asarray(arrays["momenta"], dtype=np.float64))
    atoms.info["charge"] = int(np.asarray(arrays["charge"]).item())
    atoms.info["spin"] = int(np.asarray(arrays["spin"]).item())
    return atoms


def _rng_arrays(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {"rng_state_json": _json_array(rng.bit_generator.state)}


def _restore_rng(rng: np.random.Generator, arrays: Mapping[str, np.ndarray]) -> None:
    rng.bit_generator.state = json.loads(str(arrays["rng_state_json"].item()))


_MTK_COMMON_ARRAY_NAMES = frozenset(
    {
        "mtk_q",
        "mtk_p",
        "mtk_thermostat_eta",
        "mtk_thermostat_p_eta",
        "mtk_barostat_xi",
        "mtk_barostat_p_xi",
    }
)
_MTK_ISOTROPIC_ARRAY_NAMES = frozenset({"mtk_eps", "mtk_p_eps", "mtk_cell0", "mtk_volume0"})
_MTK_FULL_ARRAY_NAMES = frozenset({"mtk_h", "mtk_p_g"})


def _mtk_dynamics_cell_mode(dynamics: Any) -> Literal["isotropic", "full"]:
    return "full" if hasattr(dynamics, "_h") else "isotropic"


def _required_mtk_array_names(arrays: Mapping[str, np.ndarray]) -> frozenset[str]:
    if "mtk_cell_mode" not in arrays:
        raise CampaignError("checkpoint is missing mtk_cell_mode")
    mode = str(np.asarray(arrays["mtk_cell_mode"]).item())
    if mode not in {"isotropic", "full"}:
        raise CampaignError(f"checkpoint has an invalid MTK cell mode: {mode!r}")
    cell_names = _MTK_FULL_ARRAY_NAMES if mode == "full" else _MTK_ISOTROPIC_ARRAY_NAMES
    return _MTK_COMMON_ARRAY_NAMES | cell_names


def _mtk_arrays(dynamics: Any) -> dict[str, np.ndarray]:
    """State of an MTK integrator beyond the atoms: particle, cell and thermostat-chain variables."""

    mode = _mtk_dynamics_cell_mode(dynamics)
    state = {
        "mtk_q": dynamics._q,
        "mtk_p": dynamics._p,
        "mtk_thermostat_eta": dynamics._thermostat._eta,
        "mtk_thermostat_p_eta": dynamics._thermostat._p_eta,
        "mtk_barostat_xi": dynamics._barostat._xi,
        "mtk_barostat_p_xi": dynamics._barostat._p_xi,
    }
    if mode == "full":
        state.update(mtk_h=dynamics._h, mtk_p_g=dynamics._p_g)
    else:
        state.update(
            mtk_eps=dynamics._eps,
            mtk_p_eps=dynamics._p_eps,
            mtk_cell0=dynamics._cell0,
            mtk_volume0=dynamics._volume0,
        )
    return {
        "mtk_cell_mode": np.asarray(mode),
        **{key: np.asarray(value, dtype=np.float64) for key, value in state.items()},
    }


def _restore_mtk(dynamics: Any, arrays: Mapping[str, np.ndarray]) -> None:
    mode = _mtk_dynamics_cell_mode(dynamics)
    missing = _required_mtk_array_names(arrays) - set(arrays)
    stored_mode = str(np.asarray(arrays["mtk_cell_mode"]).item())
    if stored_mode != mode:
        raise CampaignError(f"cannot restore {stored_mode} MTK state into {mode} MTK dynamics")
    if missing:
        raise CampaignError(f"checkpoint is missing MTK fields: {sorted(missing)}")
    dynamics._q = np.asarray(arrays["mtk_q"], dtype=np.float64).copy()
    dynamics._p = np.asarray(arrays["mtk_p"], dtype=np.float64).copy()
    if mode == "full":
        dynamics._h = np.asarray(arrays["mtk_h"], dtype=np.float64).copy()
        dynamics._p_g = np.asarray(arrays["mtk_p_g"], dtype=np.float64).copy()
    else:
        dynamics._eps = float(np.asarray(arrays["mtk_eps"]).item())
        dynamics._p_eps = float(np.asarray(arrays["mtk_p_eps"]).item())
        dynamics._cell0 = np.asarray(arrays["mtk_cell0"], dtype=np.float64).copy()
        dynamics._volume0 = float(np.asarray(arrays["mtk_volume0"]).item())
    dynamics._thermostat._eta[:] = arrays["mtk_thermostat_eta"]
    dynamics._thermostat._p_eta[:] = arrays["mtk_thermostat_p_eta"]
    dynamics._barostat._xi[:] = arrays["mtk_barostat_xi"]
    dynamics._barostat._p_xi[:] = arrays["mtk_barostat_p_xi"]
    dynamics._update_atoms()


# ---- integrators ----


def _initialize_velocities(atoms: Any, temperature_K: float, rng: np.random.Generator) -> None:
    from ase.md.velocitydistribution import Stationary, thermalize_momenta

    thermalize_momenta(atoms, temperature_K, rng=rng)
    Stationary(atoms, preserve_temperature=True)


def _label_protocol_barostat(dynamics: Any) -> None:
    """Give a full-cell MTK barostat the cell degrees of freedom of the label protocol."""

    barostat = getattr(dynamics, "_barostat", None)
    if barostat is None or not hasattr(barostat, "_cell_dof"):
        return
    if barostat._cell_dof != LABEL_MTK_CELL_DOF:
        barostat._cell_dof = LABEL_MTK_CELL_DOF
        barostat._R[0] = barostat._cell_dof * barostat._kT * barostat._pdamp**2


def _new_mtk(atoms: Any, config: Mapping[str, Any]) -> Any:
    """Martyna-Tobias-Klein NPT dynamics in the configured cell mode."""

    from ase import units
    from ase.md.nose_hoover_chain import MTKNPT, IsotropicMTKNPT

    npt = config["npt"]
    full = _npt_cell_mode(config) == "full"
    dynamics = (MTKNPT if full else IsotropicMTKNPT)(
        atoms,
        timestep=float(config["timestep_fs"]) * units.fs,
        temperature_K=float(config["temperature_K"]),
        pressure_au=float(config["pressure_GPa"]) * units.GPa,
        tdamp=float(npt["thermostat_damping_fs"]) * units.fs,
        pdamp=float(npt["barostat_damping_fs"]) * units.fs,
    )
    if full:
        _label_protocol_barostat(dynamics)
    return dynamics


def _new_langevin(atoms: Any, config: Mapping[str, Any], rng: np.random.Generator) -> Any:
    """Langevin dynamics with a fixed center of mass."""

    from ase import units
    from ase.constraints import FixCom
    from ase.md.langevin import Langevin

    if not any(isinstance(constraint, FixCom) for constraint in atoms.constraints):
        atoms.set_constraint([*atoms.constraints, FixCom()])
    damping = float(config["frenkel_ladd"]["thermostat_damping_fs"])
    return Langevin(
        atoms,
        timestep=float(config["timestep_fs"]) * units.fs,
        temperature_K=float(config["temperature_K"]),
        friction=1.0 / (damping * units.fs),
        # The analytic correction assumes the ensemble constrained by FixCom, which the noise
        # rescaling of ``fixcm`` does not sample.
        fixcm=False,
        rng=rng,
    )


# ---- runtime guards and nearest neighbors ----


def _guard_atoms(atoms: Any, config: Mapping[str, Any]) -> dict[str, float]:
    """Check cell, temperature, energy and forces against the configured limits."""

    guards = config["guards"]
    positions = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell, dtype=np.float64)
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(cell)):
        raise CampaignError("positions or cell became nonfinite")
    condition = float(np.linalg.cond(cell))
    volume = float(atoms.get_volume())
    volume_per_atom = volume / len(atoms)
    if float(np.linalg.det(cell)) <= 0.0 or volume <= 0.0:
        raise CampaignError("cell became left-handed or singular")
    if condition > float(guards["maximum_cell_condition_number"]):
        raise CampaignError(f"cell condition number {condition:g} exceeds guard")
    minimum = float(guards["minimum_volume_per_atom_A3"])
    maximum = float(guards["maximum_volume_per_atom_A3"])
    if not minimum <= volume_per_atom <= maximum:
        raise GuardViolation(
            f"volume per atom {volume_per_atom:g} A^3 exceeds guard",
            details={
                "volume_per_atom_A3": volume_per_atom,
                "minimum_volume_per_atom_A3": minimum,
                "maximum_volume_per_atom_A3": maximum,
            },
        )
    temperature = float(atoms.get_temperature())
    if not math.isfinite(temperature) or temperature < 0.0 or temperature > 10_000.0:
        raise CampaignError(f"instantaneous temperature {temperature:g} K exceeds guard")
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    stress = np.asarray(atoms.get_stress(), dtype=np.float64)
    if not all(np.all(np.isfinite(value)) for value in (energy, forces, stress)):
        raise CampaignError("calculator returned nonfinite energy, forces or stress")
    maximum_force = float(np.max(np.linalg.norm(forces, axis=1), initial=0.0))
    if maximum_force > float(guards["maximum_force_eV_A"]):
        raise CampaignError(f"maximum force {maximum_force:g} eV/A exceeds guard")
    return {
        "volume_A3": volume,
        "volume_per_atom_A3": volume_per_atom,
        "cell_condition_number": condition,
        "maximum_force_eV_A": maximum_force,
        "temperature_K": temperature,
    }


# Neighbor cutoffs tried in turn, in units of the cube root of the volume per atom.
_NEIGHBOR_CUTOFF_FACTORS = (0.75, 1.5, 3.0, 6.0)


def _nearest_neighbor_distance(atoms: Any, cutoff_A: float | None = None) -> float:
    """Shortest periodic pair distance within *cutoff_A*, or within a cutoff that grows until it finds one."""

    from ase.neighborlist import neighbor_list

    if cutoff_A is not None:
        cutoffs = [_positive(cutoff_A, "nearest_neighbor_cutoff_A")]
    else:
        characteristic = (float(atoms.get_volume()) / len(atoms)) ** (1.0 / 3.0)
        cutoffs = [characteristic * factor for factor in _NEIGHBOR_CUTOFF_FACTORS]
    for cutoff in cutoffs:
        distances = np.asarray(neighbor_list("d", atoms, cutoff=cutoff), dtype=np.float64)
        positive = distances[distances > 1.0e-8]
        if positive.size:
            return float(positive.min())
    raise CampaignError(f"could not identify a periodic nearest neighbor within {cutoffs[-1]:g} A")


def _element_nearest_neighbor_distances(atoms: Any) -> dict[int, float]:
    """Shortest periodic distance between two distinct sites of each element with several atoms."""

    from ase.neighborlist import neighbor_list

    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    distances: dict[int, float] = {}
    for number in np.unique(numbers):
        count = int(np.count_nonzero(numbers == number))
        if count < 2:
            continue
        characteristic = (float(atoms.get_volume()) / count) ** (1.0 / 3.0)
        for factor in _NEIGHBOR_CUTOFF_FACTORS:
            first, second, values = neighbor_list("ijd", atoms, cutoff=characteristic * factor)
            same = (first != second) & (numbers[first] == number) & (numbers[second] == number)
            positive = values[same & (values > 1.0e-8)]
            if positive.size:
                distances[int(number)] = float(positive.min())
                break
        else:
            raise CampaignError(f"could not identify a periodic same-element site for Z={number}")
    return distances
