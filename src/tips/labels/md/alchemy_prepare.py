"""Prepare the switch from microUMA to UMA for each complete state of a Frenkel-Ladd campaign.

A state starts from its FL reference and runs a full-cell NPT round trip at its temperature and
pressure: 1 ps equilibration with microUMA, forward switching, 1 ps equilibration with UMA, and
reverse switching. ``states.json`` lists the prepared states for :mod:`tips.labels.md.alchemy_lane`,
without those that are already packed. Preparing a state takes about 0.7 s.
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
from pathlib import Path
from typing import Any

from ase.io import read
from ase.neighborlist import neighbor_list

from .assemble import state_name
from .free_energy.workflow import initialize_campaign
from .retention import payload_bytes, read_material_bundle, temperature_key

# Fit of the peak GPU memory of one task to the directed neighbor pairs within 6 A.
MEMORY_INTERCEPT_GIB = 1.46
MEMORY_PER_MILLION_PAIRS_GIB = 167.4
DISSIPATION_TOLERANCE_MEV_PER_ATOM = 2.0
# fairchem uses its fast GPU backend with these settings. Merged experts need a fixed composition.
UMA_INFERENCE_SETTINGS = {
    "tf32": False,
    "activation_checkpointing": False,
    "merge_mole": True,
    "compile": False,
    "external_graph_gen": False,
}


def resolve_uma_checkpoint(value: str | Path) -> Path:
    """Path of a checkpoint file or of a fairchem model in the Hugging Face cache."""

    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    from fairchem.core.calculate.pretrained_mlip import pretrained_checkpoint_path_from_name

    return Path(pretrained_checkpoint_path_from_name(str(value))).resolve(strict=True)


def specification(
    structure: Path,
    atoms: Any,
    *,
    microuma_weights: Path,
    microuma_library: Path,
    uma_checkpoint: Path,
    temperature_K: float,
    pressure_GPa: float,
    base_seed: int,
    timestep_fs: float,
    outer_steps: int,
    switching_ps: float,
    replicas: int,
    neighbor_backend: str = "auto",
) -> dict:
    """Switching specification of a state (``switching init``)."""

    volume_per_atom = atoms.get_volume() / len(atoms)
    steps_per_ps = round(1000.0 / timestep_fs)
    return {
        "format": "microuma-free-energy-spec-v1",
        "mode": "alchemical",
        "systems": {"crystal": {"structure": str(structure), "repeat": [1, 1, 1]}},
        "endpoints": {
            "microUMA": {
                "backend": "microuma",
                "weights": str(microuma_weights),
                "native_library": str(microuma_library),
                "device": "cuda",
                "neighbor_backend": neighbor_backend,
                "neighbor_allocation": 512,
            },
            "UMA": {
                "backend": "fairchem",
                "checkpoint": str(uma_checkpoint),
                "task_name": "omat",
                "inference_settings": dict(UMA_INFERENCE_SETTINGS),
                "device": "cuda",
            },
        },
        "source_endpoint": "microUMA",
        "target_endpoint": "UMA",
        "temperature_K": temperature_K,
        "pressure_GPa": pressure_GPa,
        "timestep_fs": timestep_fs,
        "switching_ps": [switching_ps],
        "reference_switching_ps": switching_ps,
        "replicas": replicas,
        "base_seed": base_seed,
        "npt": {
            "sample_interval": steps_per_ps // 10,
            "thermostat_damping_fs": 100.0,
            "barostat_damping_fs": 1000.0,
            "mts_outer_steps": outer_steps,
        },
        "checkpoint_interval_steps": steps_per_ps,
        "guard_interval_steps": steps_per_ps // 10,
        "guards": {
            "minimum_volume_per_atom_A3": 0.5 * volume_per_atom,
            "maximum_volume_per_atom_A3": 2.0 * volume_per_atom,
            "maximum_cell_condition_number": 100.0,
            "maximum_force_eV_A": 10000.0,
            "site_check_interval_steps": outer_steps,
            "site_check_same_element": True,
        },
        "convergence": {
            "free_energy_tolerance_meV_per_atom": 0.5,
            "dissipation_tolerance_meV_per_atom": DISSIPATION_TOLERANCE_MEV_PER_ATOM,
        },
    }


def prepare_state(record: dict, *, campaign: Path, alchemy: Path, settings: dict) -> dict:
    """Write the inputs of a state, initialize its root, and return its ``states.json`` entry."""

    mpid = str(record["mpid"])
    temperature = float(record["temperature_K"])
    name = state_name(mpid, temperature)
    root = alchemy / "states" / name
    metadata, payloads = read_material_bundle(campaign / record["bundle"])
    state = metadata["states"][temperature_key(temperature)]
    structure = alchemy / "inputs" / f"{name}.extxyz"
    if not structure.exists():
        structure.write_bytes(payload_bytes(payloads, state["payloads"]["fl_reference_extxyz"]))
    atoms = read(structure)
    hydrogen = "H" in atoms.get_chemical_symbols()
    spec = specification(
        structure,
        atoms,
        microuma_weights=settings["microuma_weights"],
        microuma_library=settings["microuma_library"],
        uma_checkpoint=settings["uma_checkpoint"],
        temperature_K=temperature,
        pressure_GPa=float(record.get("pressure_GPa", 0.0)),
        base_seed=int(state["metadata"]["base_seed"]),
        timestep_fs=settings["hydrogen_timestep_fs"] if hydrogen else settings["timestep_fs"],
        outer_steps=settings["outer_steps"],
        switching_ps=settings["switching_ps"],
        replicas=settings["replicas"],
        neighbor_backend=settings.get("neighbor_backend", "auto"),
    )
    spec_path = alchemy / "specs" / f"{name}.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    if not (root / "config.json").exists():
        initialize_campaign(root, spec_path)
    pairs = len(neighbor_list("i", atoms, 6.0)) / 1.0e6
    manifest = root / "alchemical-tasks.json"
    return {
        "root": str(root),
        "manifest": str(manifest),
        "tasks": len(json.loads(manifest.read_text(encoding="utf-8"))["tasks"]),
        "material": mpid,
        "structure": str(structure),
        "spec": str(spec_path),
        "atoms": len(atoms),
        "timestep_fs": spec["timestep_fs"],
        "predicted_peak_gib": MEMORY_INTERCEPT_GIB + MEMORY_PER_MILLION_PAIRS_GIB * pairs,
    }


def prepare(
    campaign: Path,
    alchemy: Path,
    *,
    microuma_weights: Path,
    microuma_library: Path,
    uma_checkpoint: str | Path = "uma-s-1p1",
    replicas: int = 1,
    switching_ps: float = 2.0,
    timestep_fs: float = 2.0,
    hydrogen_timestep_fs: float = 1.0,
    outer_steps: int = 2,
    neighbor_backend: str = "auto",
    workers: int = 1,
) -> dict[str, int]:
    """Prepare every FL-complete state of ``campaign`` (``fl-results.jsonl``) below ``alchemy``."""

    campaign = campaign.resolve()
    alchemy = alchemy.resolve()
    for directory in ("inputs", "specs", "states"):
        (alchemy / directory).mkdir(parents=True, exist_ok=True)
    records = []
    packed = 0
    for line in (campaign / "fl-results.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["status"] != "complete":
            continue
        name = state_name(str(record["mpid"]), float(record["temperature_K"]))
        if (alchemy / "states" / f"{name}.tar.gz").exists():
            packed += 1
        else:
            records.append(record)
    settings = {
        "microuma_weights": Path(microuma_weights).resolve(strict=True),
        "microuma_library": Path(microuma_library).resolve(strict=True),
        "uma_checkpoint": resolve_uma_checkpoint(uma_checkpoint),
        "replicas": replicas,
        "switching_ps": switching_ps,
        "timestep_fs": timestep_fs,
        "hydrogen_timestep_fs": hydrogen_timestep_fs,
        "outer_steps": outer_steps,
        "neighbor_backend": neighbor_backend,
    }
    function = functools.partial(prepare_state, campaign=campaign, alchemy=alchemy, settings=settings)
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            plan = list(pool.imap(function, records, chunksize=4))
    else:
        plan = [function(record) for record in records]
    (alchemy / "states.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    return {"alchemy_roots": len(plan), "packed": packed}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--campaign", type=Path, required=True, help="Frenkel-Ladd campaign root")
    parser.add_argument("--alchemy", type=Path, required=True, help="alchemy root to create")
    parser.add_argument("--microuma-weights", type=Path, required=True, help="native weights-v2 file")
    parser.add_argument("--microuma-library", type=Path, required=True, help="libmicrouma_md_native.so")
    parser.add_argument("--uma-checkpoint", default="uma-s-1p1", help="fairchem model name or checkpoint file")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--switching-ps", type=float, default=2.0)
    parser.add_argument("--timestep-fs", type=float, default=2.0)
    parser.add_argument(
        "--hydrogen-timestep-fs", type=float, default=1.0, help="timestep of the states that contain hydrogen"
    )
    parser.add_argument(
        "--outer-steps", type=int, default=2, help="timesteps per outer step of the multiple time stepping"
    )
    parser.add_argument(
        "--neighbor-backend",
        choices=("auto", "nvidia", "ase"),
        default="auto",
        help="microUMA neighbor list: GPU (nvidia, optional packages) or ASE; auto picks nvidia when installed",
    )
    parser.add_argument("--workers", type=int, default=1, help="processes that prepare states concurrently")


def run(args: argparse.Namespace) -> dict[str, int]:
    settings = (
        "microuma_weights",
        "microuma_library",
        "uma_checkpoint",
        "replicas",
        "switching_ps",
        "timestep_fs",
        "hydrogen_timestep_fs",
        "outer_steps",
        "neighbor_backend",
        "workers",
    )
    return prepare(args.campaign, args.alchemy, **{name: getattr(args, name) for name in settings})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
