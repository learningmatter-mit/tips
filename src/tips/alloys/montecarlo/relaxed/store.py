"""The storage of a run: one directory per walker (``w<k>``), one chunk of files per checkpoint.

- ``configs-<k>.npz``: one row per stored configuration (the starting one, every flip proposal and every accepted
  swap): ``config_id`` (unique within the run), ``n``, ``kind`` (0 start, 1 flip, 2 swap), ``parent_id``,
  ``occupation`` [N], ``static_energy_eV`` (UMA, from the feature pass), ``relax_energy_eV``, ``relax_steps``,
  ``relax_converged``, ``relax_fmax``, ``volume_A3``, ``cell`` [3, 3], ``positions`` [N, 3], ``sro`` [2]
  (Warren-Cowley parameters of the first two shells on the ideal lattice), ``residual_eV_per_atom``
  [variants, members, T] (G residual per atom), ``seconds_relax`` and ``seconds_eval``;
- ``configs-<k>.extxyz``: the same relaxed structures;
- ``records-<k>.npz``: one row per evaluated proposal: ``step``, ``kind``, ``from_id``, ``to_id`` (-1 for a rejected
  swap, which is not stored), ``n_from``, ``n_to``, ``accepted``, ``delta_eV`` (sampling weight), ``bias_from`` and
  ``bias_to`` (diagnostics), ``sites`` [2];
- ``visits-<k>.npz``: the state after every step: ``step``, ``config_id``, ``n``, ``bias``;
- ``state.pkl``: the checkpoint of the walker.

``run.json`` in the run directory holds the settings, the temperature grid and the variants.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..estimator import FlipRecords
from ..lattice import SHELL_SIZES
from ..sampler import FlatHistogramWalker, Proposal
from .evaluator import ConfigEntry
from .models import WEIGHT_VARIANT, normalize_variant, variant_name


def atomic_write(path: Path, writer) -> None:
    """Write ``path`` through a temporary file: ``writer(handle)`` fills it."""

    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        writer(handle)
    os.replace(tmp, path)


def _save_arrays(path: Path, **arrays) -> None:
    atomic_write(path, lambda handle: np.savez(handle, **arrays))


class RunStore:
    """The recorder of one walker, which writes the chunks."""

    def __init__(self, directory: Path, *, id_base: int, table: np.ndarray) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.next_id = int(id_base)
        self.table = table  # neighbors of every site: 12 in the first shell, 6 in the second
        self.chunk = 0
        self._configs: list[ConfigEntry] = []
        self._records: list[tuple] = []
        self._visits: list[tuple] = []

    def sro(self, occupation: np.ndarray) -> np.ndarray:
        """Warren-Cowley parameters 1 - N_unlike / (z N x (1 - x)) of the first two shells."""

        x = occupation.mean()
        if x <= 0.0 or x >= 1.0:
            return np.array([np.nan, np.nan])
        unlike = occupation[:, None] != occupation[self.table]
        n1 = unlike[:, :12].sum() / 2.0
        n2 = unlike[:, 12:].sum() / 2.0
        denom = occupation.size * x * (1.0 - x)
        return np.array([1.0 - n1 / (SHELL_SIZES[0] * denom), 1.0 - n2 / (SHELL_SIZES[1] * denom)])

    def add_config(self, entry: ConfigEntry) -> int:
        entry.config_id = self.next_id
        self.next_id += 1
        self._configs.append(entry)
        return entry.config_id

    def proposal(self, walker: FlatHistogramWalker, proposal: Proposal, n_from: int, n_to: int,
                 accepted: bool) -> None:
        kind = 1 if proposal.kind == "flip" else 2
        to_id = self.add_config(proposal.payload) if (kind == 1 or accepted) else -1
        sites = tuple(proposal.sites) + (-1,) * (2 - len(proposal.sites))
        self._records.append((walker.stats.steps, kind, walker.backend.current.config_id, to_id, n_from, n_to,
                              accepted, proposal.delta_eV, walker.bias(n_from), walker.bias(n_to), sites))

    def visit(self, walker: FlatHistogramWalker) -> None:
        self._visits.append((walker.stats.steps, walker.backend.current.config_id, walker.n, walker.bias(walker.n)))

    def flush(self) -> None:
        if not (self._configs or self._records or self._visits):
            return
        tag = f"{self.chunk:05d}"
        if self._configs:
            self._write_configs(tag)
        if self._records:
            columns = {"step": np.int64, "kind": np.int8, "from_id": np.int64, "to_id": np.int64, "n_from": np.int32,
                       "n_to": np.int32, "accepted": bool, "delta_eV": float, "bias_from": float, "bias_to": float,
                       "sites": np.int32}
            _save_arrays(self.directory / f"records-{tag}.npz",
                         **{name: np.array(values, dtype=dtype) for (name, dtype), values
                            in zip(columns.items(), zip(*self._records), strict=True)})
        if self._visits:
            columns = {"step": np.int64, "config_id": np.int64, "n": np.int32, "bias": float}
            _save_arrays(self.directory / f"visits-{tag}.npz",
                         **{name: np.array(values, dtype=dtype) for (name, dtype), values
                            in zip(columns.items(), zip(*self._visits), strict=True)})
        self._configs, self._records, self._visits = [], [], []
        self.chunk += 1

    def _write_configs(self, tag: str) -> None:
        entries = self._configs
        arrays = {
            "config_id": np.array([e.config_id for e in entries], dtype=np.int64),
            "n": np.array([int(e.occupation.sum()) for e in entries], dtype=np.int32),
            "kind": np.array([e.kind for e in entries], dtype=np.int8),
            "parent_id": np.array([e.parent_id for e in entries], dtype=np.int64),
            "occupation": np.stack([e.occupation for e in entries]).astype(np.uint8),
            "static_energy_eV": np.array([e.static_eV for e in entries]),
            "relax_energy_eV": np.array([e.relaxed.energy_eV for e in entries]),
            "relax_steps": np.array([e.relaxed.steps for e in entries], dtype=np.int16),
            "relax_converged": np.array([e.relaxed.converged for e in entries], dtype=bool),
            "relax_fmax": np.array([e.relaxed.fmax for e in entries], dtype=np.float32),
            "volume_A3": np.array([e.atoms.get_volume() for e in entries]),
            "cell": np.stack([e.atoms.cell.array for e in entries]),
            "positions": np.stack([e.atoms.positions for e in entries]).astype(np.float32),
            "sro": np.stack([self.sro(e.occupation) for e in entries]),
            "residual_eV_per_atom": np.stack([e.residual for e in entries]),
            "seconds_relax": np.array([e.relaxed.seconds for e in entries]),
            "seconds_eval": np.array([e.seconds_eval for e in entries]),
        }
        _save_arrays(self.directory / f"configs-{tag}.npz", **arrays)
        self._write_structures(tag, entries)

    def _write_structures(self, tag: str, entries: list[ConfigEntry]) -> None:
        from ase.io import write

        images = []
        for e in entries:
            atoms = e.atoms.copy()
            atoms.info = {"config_id": int(e.config_id), "n_B": int(e.occupation.sum()), "kind": int(e.kind),
                          "parent_id": int(e.parent_id), "static_energy_eV": float(e.static_eV),
                          "relax_energy_eV": float(e.relaxed.energy_eV)}
            images.append(atoms)
        buffer = io.StringIO()
        write(buffer, images, format="extxyz")
        atomic_write(self.directory / f"configs-{tag}.extxyz",
                     lambda handle: handle.write(buffer.getvalue().encode()))

    def state(self) -> dict:
        return {"next_id": self.next_id, "chunk": self.chunk}

    def restore(self, state: dict) -> None:
        self.next_id = int(state["next_id"])
        self.chunk = int(state["chunk"])
        for path in self.directory.iterdir():  # chunks written after the checkpoint
            stem = path.name.split(".")[0]
            if "-" in stem and stem.split("-")[-1].isdigit() and int(stem.split("-")[-1]) >= self.chunk:
                path.unlink()


@dataclass
class RunData:
    """Everything the walkers of one run stored (one temperature, one sampling weight)."""

    run_dir: Path
    n_sites: int
    temperature_K: float
    weight: str
    temperatures_K: np.ndarray
    config_id: np.ndarray  # stored ids (row order of the tables below)
    n: np.ndarray
    walker: np.ndarray
    static_eV: np.ndarray
    residuals: dict  # variant name -> G residual per atom [configurations, members, temperatures]
    volume_A3: np.ndarray
    sro: np.ndarray
    relax_steps: np.ndarray
    relax_converged: np.ndarray
    relax_fmax: np.ndarray
    seconds_relax: np.ndarray
    seconds_eval: np.ndarray
    records: dict  # raw record arrays (all evaluated proposals)
    visits: dict  # raw visit arrays (the state after every step)
    jobs: dict
    in_loop: tuple = ()  # names of the variants (the first is the weight)
    occupation: np.ndarray | None = None  # [configurations, N]
    _lookup: dict | None = None

    def index_of(self, ids: np.ndarray) -> np.ndarray:
        """Rows of the configurations with these ids."""

        if self._lookup is None:
            self._lookup = {int(c): i for i, c in enumerate(self.config_id)}
        return np.array([self._lookup[int(c)] for c in ids], dtype=np.int64)

    def G(self, variant: str = "weight", temperature_K: float | None = None,
          member: int | None = None) -> np.ndarray:
        """Free energy per cell (eV) of every stored configuration: ``"static"``, ``"weight"`` (the sampling weight)
        or a variant name; the ensemble mean or one member."""

        if variant == "weight":
            variant = "static" if self.weight == "static" else self.in_loop[WEIGHT_VARIANT]
        if variant == "static":
            return self.static_eV.copy()
        k = int(np.flatnonzero(np.isclose(self.temperatures_K, float(temperature_K or self.temperature_K)))[0])
        part = self.residuals[variant][:, :, k]
        return self.static_eV + self.n_sites * (part.mean(axis=1) if member is None else part[:, member])

    def flip_records(self, burn_in: int = 0, walkers=None) -> FlipRecords:
        """The flip proposals after step ``burn_in``."""

        r = self.records
        keep = (r["kind"] == 1) & (r["step"] > burn_in)
        if walkers is not None:
            keep &= np.isin(r["walker"], np.asarray(list(walkers)))
        return FlipRecords(self.index_of(r["from_id"][keep]), self.index_of(r["to_id"][keep]),
                           r["n_from"][keep], r["n_to"][keep], self.temperature_K, r["accepted"][keep])


def _load_chunks(directory: Path, prefix: str) -> dict:
    parts: dict[str, list] = {}
    for path in sorted(directory.glob(f"{prefix}-[0-9]*.npz")):
        with np.load(path) as data:
            for key in data.files:
                parts.setdefault(key, []).append(data[key])
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_run(run_dir: str | Path, walkers=None) -> RunData:
    """Read a run (or the listed walkers of it)."""

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    tables = {"configs": [], "records": [], "visits": []}
    jobs = {}
    for directory in sorted(run_dir.glob("w[0-9][0-9][0-9]")):
        w = int(directory.name[1:])
        if (walkers is not None and w not in walkers) or not any(directory.glob("configs-[0-9]*.npz")):
            continue
        for prefix, parts in tables.items():
            part = _load_chunks(directory, prefix)
            part["walker"] = np.full(len(part["n_from" if prefix == "records" else "n"]), w)
            parts.append(part)
        jobs[w] = json.loads((directory / "job.json").read_text())
    configs, records, visits = ({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                                for parts in tables.values())
    in_loop = tuple(variant_name(*normalize_variant(v)) for v in meta["variants"])
    residuals = {name: configs["residual_eV_per_atom"][:, v] for v, name in enumerate(in_loop)}
    return RunData(
        run_dir, int(meta["n_sites"]), float(meta["temperature_K"]), meta["weight"],
        np.asarray(meta["temperatures_K"]), configs["config_id"], configs["n"], configs["walker"],
        configs["static_energy_eV"], residuals, configs["volume_A3"], configs["sro"], configs["relax_steps"],
        configs["relax_converged"], configs["relax_fmax"], configs["seconds_relax"], configs["seconds_eval"],
        records, visits, jobs, in_loop, configs["occupation"])
