"""LAMMPS input scripts and structure files of the NPT, spring calibration, and switching stages.

The temperature compute removes three degrees of freedom for the fixed center of mass. ``fix
momentum`` removes the mass-weighted drift, so the per-atom force subtraction of ``fix langevin``
stays off.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .fl_config import (
    _KEYWORD_NPT_MODES,
    _SITE_BLOCK_SAMPLES,
    ConfigurationError,
    FrenkelLaddConfig,
    NPTConfig,
    SpringCalibrationConfig,
    _lammps_seed,
    _validate_schedule_table,
)
from .fl_records import _atomic_path
from .spring_groups import SPRING_GROUP_ARRAY

_RESULT_PREFIX = "MICROUMA_FL_RESULT"
_DUMP_OPTIONS = "modify sort id format float %.16e"
_MOMENTUM_FIX = "fix fl_momentum all momentum/kk 1 linear 1 1 1"
_CELL_COMPONENTS = ("lx", "ly", "lz", "xy", "xz", "yz")
_CENTER_FIX = "fix fl_center all recenter/kk INIT INIT INIT units box"


def _lammps_path(path: str | os.PathLike[str]) -> str:
    return json.dumps(str(Path(path).expanduser().resolve()))


def _potential(data_path: str | os.PathLike[str], elements: Sequence[str], timestep_fs: float) -> list[str]:
    """Units, structure, pair style, and timestep."""

    if not elements:
        raise ValueError("elements must not be empty")
    return [
        "units metal",
        "boundary p p p",
        "atom_style atomic",
        "atom_modify map yes",
        f"read_data {_lammps_path(data_path)}",
        "pair_style microuma/kk ${microuma_weights}",
        f"pair_coeff * * {' '.join(str(element) for element in elements)}",
        "neighbor 1.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        f"timestep {timestep_fs / 1000.0:.15g}",
    ]


def _initial_state(config: FrenkelLaddConfig, seed: int, coordinates: str) -> list[str]:
    """Temperature compute, initial velocities, and the dump of the starting positions."""

    seed = _lammps_seed(seed)
    return [
        "compute fl_temperature all temp/kk",
        "compute_modify fl_temperature extra/dof 3",
        f"velocity all create {config.temperature_K:.17g} {seed} mom yes rot yes dist gaussian",
        "velocity all zero linear",
        f"write_dump all custom initial.dump id type {coordinates} {_DUMP_OPTIONS}",
    ]


def _langevin(config: FrenkelLaddConfig, seed: int, options: str = "") -> list[str]:
    seed = _lammps_seed(seed + 17, "thermostat seed")
    target = f"{config.temperature_K:.17g}"
    damping_ps = config.calibration.temperature_damping_fs / 1000.0
    return [
        f"fix fl_bath all langevin/kk {target} {target} {damping_ps:.15g} {seed} zero no{options}",
        "fix_modify fl_bath temp fl_temperature",
    ]


def _fixed_cell_integration(config: FrenkelLaddConfig, seed: int, switch: Sequence[str] = ()) -> list[str]:
    """Fixed-cell integrator, thermostat, and recentering fixes.

    The default adds Langevin forces to velocity Verlet. With ``langevin_gjf`` the thermostat uses
    the Gronbech-Jensen-Farago form, whose configurational sampling is nearly independent of the
    timestep. LAMMPS requires it ahead of fix nve, and the switching fix comes first so that the
    update sees the spring forces.
    """

    integrate = ["fix fl_integrate all nve/kk", _CENTER_FIX]
    if config.langevin_gjf:
        return [*switch, *_langevin(config, seed, " gjf vhalf"), *integrate, _MOMENTUM_FIX]
    return [*integrate, *switch, *_langevin(config, seed), _MOMENTUM_FIX]


def _thermo(config: FrenkelLaddConfig, total_steps: int, columns: str) -> list[str]:
    return [
        f"thermo {max(1, min(config.thermo_interval, total_steps))}",
        f"thermo_style custom step c_fl_temperature pe ke etotal press {columns}".rstrip(),
        "thermo_modify temp fl_temperature norm no format float %.16e",
    ]


def _components(name: str, count: int) -> str:
    """Dump columns ``f_name[1] ... f_name[count]`` of a per-atom fix."""

    return " ".join(f"f_{name}[{index}]" for index in range(1, count + 1))


def _site_averages(settings: NPTConfig | SpringCalibrationConfig, fix: str, moments: str) -> str:
    """Average ``moments`` over the sampling run."""

    samples = settings.sampling_steps // settings.sample_stride
    return f"fix {fix} all ave/atom {settings.sample_stride} {samples} {settings.sampling_steps} {moments}"


def _site_blocks(
    settings: NPTConfig | SpringCalibrationConfig, fix: str, dump: str, path: str, positions: str
) -> list[str]:
    """Dump positions averaged over consecutive blocks of samples."""

    block_steps = _SITE_BLOCK_SAMPLES * settings.sample_stride
    return [
        f"fix {fix} all ave/atom {settings.sample_stride} {_SITE_BLOCK_SAMPLES} {block_steps} {positions}",
        f"dump {dump} all custom {block_steps} {path} id {_components(fix, 3)}",
        f"dump_modify {dump} sort id delay {block_steps} format float %.16e",
    ]


def _pressure_arguments(npt: NPTConfig) -> str:
    """Pressure arguments of fix nph, in its compact form for the modes that LAMMPS names."""

    barostat = npt.barostat_spec
    damping_ps = npt.pressure_damping_fs / 1000.0
    pressure_bar = npt.target_pressure_GPa * 10_000.0
    target = f"{pressure_bar:.17g} {pressure_bar:.17g} {damping_ps:.15g}"
    if npt.mode in _KEYWORD_NPT_MODES:
        terms = [f"{npt.mode} {target}"]
    else:
        terms = [f"{component} {target}" for component in barostat.normal_components]
        terms += [f"{component} 0 0 {damping_ps:.15g}" for component in barostat.shear_components]
        terms += ["couple", barostat.couple]
    return " ".join(terms) + (" flip no" if barostat.requires_triclinic_box else "")


def render_npt_input(
    config: FrenkelLaddConfig,
    *,
    data_path: str | os.PathLike[str],
    elements: Sequence[str],
    seed: int,
) -> str:
    """Render the NPT stage: average the cell and the scaled site positions at the target pressure.

    Scaled positions ``fl_q*`` are unwrapped and relative to the center of mass, and their first and
    second moments give the non-affine motion. The run quits when equilibration doubles the volume.
    """

    npt = config.npt
    cell = " ".join(f"v_fl_{name}" for name in (*_CELL_COMPONENTS, "pressure"))
    lines = [
        *_potential(data_path, elements, config.timestep_fs),
        "variable fl_initial_volume equal $(vol:%.17g)",
        *_initial_state(config, seed, "xsu ysu zsu"),
        f"fix fl_integrate all nph/kk {_pressure_arguments(npt)}",
        _CENTER_FIX,
        *_langevin(config, seed),
        "fix_modify fl_integrate temp fl_temperature",
        _MOMENTUM_FIX,
        *_thermo(
            config,
            npt.equilibration_steps + npt.sampling_steps,
            "pxx pyy pzz pxy pxz pyz vol lx ly lz xy xz yz",
        ),
        f"run {npt.equilibration_steps}",
        "variable fl_equilibrated_volume equal $(vol:%.17g)",
        "variable fl_equilibration_volume_ratio equal $(vol/v_fl_initial_volume:%.17g)",
        'if "${fl_equilibration_volume_ratio} > 2.0" then &',
        (
            "  \"print 'volume-runaway ${fl_initial_volume} ${fl_equilibrated_volume} "
            "${fl_equilibration_volume_ratio}' file npt-rejection.txt screen yes\" &"
        ),
        '  "quit 0"',
        "reset_timestep 0",
        *(f"variable fl_{name} equal {name}" for name in (*_CELL_COMPONENTS, "xlo", "ylo", "zlo")),
        "variable fl_pressure equal press",
        "compute fl_unwrapped all property/atom xu yu zu",
        "compute fl_com all com",
        "variable fl_sz atom (c_fl_unwrapped[3]-v_fl_zlo)/v_fl_lz",
        "variable fl_sy atom (c_fl_unwrapped[2]-v_fl_ylo-v_fl_sz*v_fl_yz)/v_fl_ly",
        "variable fl_sx atom (c_fl_unwrapped[1]-v_fl_xlo-v_fl_sy*v_fl_xy-v_fl_sz*v_fl_xz)/v_fl_lx",
        "variable fl_com_sz equal (c_fl_com[3]-v_fl_zlo)/v_fl_lz",
        "variable fl_com_sy equal (c_fl_com[2]-v_fl_ylo-v_fl_com_sz*v_fl_yz)/v_fl_ly",
        "variable fl_com_sx equal (c_fl_com[1]-v_fl_xlo-v_fl_com_sy*v_fl_xy-v_fl_com_sz*v_fl_xz)/v_fl_lx",
        *(f"variable fl_q{axis} atom v_fl_s{axis}-v_fl_com_s{axis}" for axis in "xyz"),
        *(f"variable fl_q{axis}2 atom v_fl_q{axis}*v_fl_q{axis}" for axis in "xyz"),
        *(f"variable fl_q{a}q{b} atom v_fl_q{a}*v_fl_q{b}" for a, b in ("xy", "xz", "yz")),
        f"fix fl_cell_average all ave/time {npt.sample_stride} 1 {npt.sample_stride} {cell} file cell_samples.dat",
        _site_averages(
            npt,
            "fl_site_average",
            "v_fl_qx v_fl_qy v_fl_qz v_fl_qx2 v_fl_qy2 v_fl_qz2 v_fl_qxqy v_fl_qxqz v_fl_qyqz",
        ),
        *_site_blocks(npt, "fl_site_blocks", "fl_site_block_dump", "site_blocks.dump", "v_fl_qx v_fl_qy v_fl_qz"),
        f"run {npt.sampling_steps}",
        f"write_dump all custom site_moments.dump id type {_components('fl_site_average', 9)} {_DUMP_OPTIONS}",
        f"write_dump all custom final.dump id type xsu ysu zsu xu yu zu {_DUMP_OPTIONS}",
    ]
    return "\n".join(lines) + "\n"


def render_spring_calibration_input(
    config: FrenkelLaddConfig,
    *,
    data_path: str | os.PathLike[str],
    elements: Sequence[str],
    seed: int,
) -> str:
    """Render fixed-cell NVT sampling with per-atom moments and block-averaged positions."""

    calibration = config.calibration
    lines = [
        *_potential(data_path, elements, config.timestep_fs),
        *_initial_state(config, seed, "xu yu zu"),
        *_fixed_cell_integration(config, seed),
        *_thermo(config, calibration.equilibration_steps + calibration.sampling_steps, ""),
        f"run {calibration.equilibration_steps}",
        "reset_timestep 0",
        "compute fl_unwrapped all property/atom xu yu zu",
        *(f"variable fl_{x}u atom c_fl_unwrapped[{i}]" for i, x in enumerate("xyz", 1)),
        *(f"variable fl_{x}u2 atom c_fl_unwrapped[{i}]*c_fl_unwrapped[{i}]" for i, x in enumerate("xyz", 1)),
        _site_averages(calibration, "fl_average", "v_fl_xu v_fl_yu v_fl_zu v_fl_xu2 v_fl_yu2 v_fl_zu2"),
        *_site_blocks(calibration, "fl_blocks", "fl_block_dump", "blocks.dump", "v_fl_xu v_fl_yu v_fl_zu"),
        f"run {calibration.sampling_steps}",
        f"write_dump all custom moments.dump id type {_components('fl_average', 6)} {_DUMP_OPTIONS}",
    ]
    return "\n".join(lines) + "\n"


def _springs_in_type_order(
    labels: Sequence[str], spring_constants_eV_A2: Mapping[str, float] | Sequence[float]
) -> tuple[float, ...]:
    if isinstance(spring_constants_eV_A2, Mapping):
        if set(spring_constants_eV_A2) != set(labels):
            raise ValueError(
                f"spring constants are given for {', '.join(sorted(spring_constants_eV_A2))}, "
                f"but the atom types are {', '.join(labels)}"
            )
        values = tuple(float(spring_constants_eV_A2[label]) for label in labels)
    else:
        values = tuple(float(value) for value in spring_constants_eV_A2)
        if len(values) != len(labels):
            raise ValueError("one spring constant is required per atom type")
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("spring constants must be finite and positive")
    return values


def render_switching_input(
    config: FrenkelLaddConfig,
    *,
    data_path: str | os.PathLike[str],
    elements: Sequence[str],
    spring_constants_eV_A2: Mapping[str, float] | Sequence[float],
    spring_type_labels: Sequence[str] | None = None,
    seed: int,
) -> str:
    """Render one switching trajectory: equilibrate, forward, equilibrate, backward."""

    labels = tuple(elements) if spring_type_labels is None else tuple(spring_type_labels)
    if len(labels) != len(elements):
        raise ValueError("spring_type_labels must match the LAMMPS atom-type count")
    springs = " ".join(f"{value:.17g}" for value in _springs_in_type_order(labels, spring_constants_eV_A2))
    schedule = config.schedule.kind
    if schedule == "file":
        _validate_schedule_table(config.schedule.table_path, config.switching_steps)
        schedule = f"file {_lammps_path(config.schedule.table_path)}"
    switch = (
        f"fix fl_switch all microuma/frenkel-ladd/kk {config.switching_steps} "
        f"{config.equilibration_steps} spring {springs} schedule {schedule}"
    )
    total = 2 * (config.equilibration_steps + config.switching_steps)
    outputs = {
        "lambda": "f_fl_switch[1]",
        "delta_lambda": "f_fl_switch[2]",
        "einstein_energy_eV": "f_fl_switch",
        "physical_energy_eV": "f_fl_switch[3]",
        "forward_work_eV": "f_fl_switch[4]",
        "backward_work_eV": "f_fl_switch[5]",
        "native_delta_free_energy_eV": "f_fl_switch[6]",
        "native_dissipation_eV": "f_fl_switch[7]",
    }
    result = " ".join(f"{name}=$({value}:%.17g)" for name, value in outputs.items())
    lines = [
        *_potential(data_path, elements, config.timestep_fs),
        *_initial_state(config, seed, "xu yu zu"),
        *_fixed_cell_integration(config, seed, [switch]),
        *_thermo(config, total, f"f_fl_switch {_components('fl_switch', 7)}"),
        f"run {total}",
        f"write_dump all custom final.dump id type xu yu zu {_DUMP_OPTIONS}",
        f'print "{_RESULT_PREFIX} {result}"',
    ]
    return "\n".join(lines) + "\n"


def _load_atoms(path: Path) -> Any:
    """Read the last frame of a structure file and check that it is a periodic solid."""

    from ase.io import read

    atoms = read(path, index=-1)
    if len(atoms) == 0:
        raise ConfigurationError("structure contains no atoms")
    if not np.all(atoms.pbc) or not 0.0 < atoms.cell.volume < math.inf:
        raise ConfigurationError("structure must be periodic in three dimensions with a positive volume")
    return atoms


def _element_order(atoms: Any) -> tuple[str, ...]:
    from ase.data import atomic_numbers

    return tuple(sorted(set(atoms.get_chemical_symbols()), key=atomic_numbers.__getitem__))


def _spring_type_layout(atoms: Any) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    """Element and label of each spring type, and one-based LAMMPS atom types."""

    symbols = atoms.get_chemical_symbols()
    group_ids, first, inverse = np.unique(atoms.arrays[SPRING_GROUP_ARRAY], return_index=True, return_inverse=True)
    elements = tuple(symbols[index] for index in first)
    labels = tuple(f"{element}@orbit-{group:04d}" for element, group in zip(elements, group_ids, strict=True))
    return elements, labels, inverse.astype(np.int64) + 1


def _masses_by_type(atoms: Any, elements: Sequence[str]) -> list[float]:
    """Mass of each LAMMPS type (amu), which all atoms of the type must share."""

    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    result = []
    for type_index, element in enumerate(elements, start=1):
        selected = masses[atoms.arrays["type"] == type_index]
        if not np.isfinite(selected).all() or np.any(selected <= 0.0):
            raise ConfigurationError(f"atom type {type_index} ({element}) must have a finite positive mass")
        if not np.allclose(selected, selected[0], rtol=0.0, atol=1.0e-12):
            raise ConfigurationError(f"all atoms of type {type_index} ({element}) must have the same mass")
        result.append(float(selected[0]))
    return result


def _write_lammps_data(path: Path, atoms: Any, elements: Sequence[str], *, force_skew: bool) -> None:
    """Write the LAMMPS data file with full-precision masses, unless it exists."""

    from ase.io import write

    if path.exists():
        return
    masses = _masses_by_type(atoms, elements)
    mass_lines = "".join(
        f"{index} {mass:23.17g} # {element}\n"
        for index, (element, mass) in enumerate(zip(elements, masses, strict=True), start=1)
    )
    with _atomic_path(path) as temporary:
        write(
            temporary,
            atoms,
            format="lammps-data",
            atom_style="atomic",
            specorder=list(elements),
            masses=True,
            force_skew=force_skew,
        )
        contents = temporary.read_text(encoding="utf-8")
        masses_start = contents.index("\nMasses\n\n")
        atoms_start = contents.index("\nAtoms #", masses_start)
        contents = contents[:masses_start] + "\nMasses\n\n" + mass_lines + contents[atoms_start:]
        temporary.write_text(contents, encoding="utf-8")


def _write_extxyz(path: Path, atoms: Any) -> None:
    """Write a structure without wrapping its positions, unless the file exists."""

    from ase.io import write

    if path.exists():
        return
    clean = atoms.copy()
    clean.calc = None
    with _atomic_path(path) as temporary:
        write(temporary, clean, format="extxyz")
