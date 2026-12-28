"""The members of a model at one level, and their exact free energies on cached cells.

A member is a ThermoModel that predicts one level: a base member (level pbe) or an experimental adapter on its r2SCAN
overlay (level experimental).  A model is the name of a package model ("tip-esen") or the file model.json of a fitted
single-member model (``model_spec``).

MemberInputs runs the trunk and the head coefficients of every cell once (post_train_experimental.FrozenInputs, the
inputs of the experimental level's fit).  Each evaluation then runs the adapter's MLPs and the head's response:

    G(sigma, T) = E_UMA(sigma) + N g(sigma, T),   H = G + T S,

with g the head's Gibbs residual per atom at P = 0.  Element reference energies are left out: they are linear in the
composition and drop out of every mixing quantity.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tips.alloys.features import concat_features

from .common import QUERY_MODE, T_GRID


@dataclass
class Member:
    level: str
    label: str
    model: object  # tips.model.ThermoModel
    adapter: str | None = None


def model_spec(model: str | Path) -> dict:
    """{"name", "pbe": [base bundles], "experimental": [(adapter, overlay), ...]} of a model.  The file of a fitted
    model may add its "mixing_reset" (mixreset).  Its relative paths start at the file's directory, and its
    ``data:NAME`` values are dataset names."""

    if str(model).endswith(".json"):
        return _file_spec(Path(model).expanduser().resolve())
    from tips import api

    if model not in api.PRETRAINED_MODELS:
        raise KeyError(f"{model!r} is neither a model of the package {api.MODEL_DIR} "
                       f"({', '.join(api.PRETRAINED_MODELS)}) nor a file model.json")
    entry = api.PRETRAINED_MODELS[model]
    layer = entry.experimental
    return {"name": str(model), "pbe": [str(path) for path in entry.members],
            "experimental": [(str(a), str(o)) for a, o in zip(layer.adapters, layer.overlays, strict=True)]}


def _file_spec(path: Path) -> dict:
    from tips.fit import catalog

    spec = json.loads(path.read_text())

    def bundle(value: str) -> str:
        if value.startswith(catalog.PREFIX):
            return value
        return str((path.parent / Path(value).expanduser()).resolve())

    spec["pbe"] = [bundle(base) for base in spec["pbe"]]
    spec["experimental"] = [(bundle(adapter), bundle(overlay)) for adapter, overlay in spec["experimental"]]
    if spec.get("mixing_reset"):
        spec["mixing_reset"]["start"] = [bundle(value) for value in spec["mixing_reset"]["start"]]
    return catalog.resolve_tree(spec)


def member_model(name: str, model: str, member: int, adapter: str | Path | None = None) -> dict:
    """The spec of a single-member model ``name``: experimental member ``member`` of ``model`` with its own adapter or
    ``adapter``, and for level pbe the base member below it (member mod 5)."""

    spec = model_spec(model)
    own, overlay = spec["experimental"][member]
    return {"name": name, "pbe": [spec["pbe"][member % len(spec["pbe"])]],
            "experimental": [[str(adapter or own), overlay]]}


def _frozen(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def adapter_member(adapter: str | Path, overlay: str | Path, device: str = "cuda", label: str | None = None) -> Member:
    """An experimental adapter directory loaded on its r2SCAN overlay, with every parameter frozen."""

    from tips.checkpoint import load_model_bundle

    model, _ = load_model_bundle(adapter, device=device, backend="auto", base_bundle=overlay)
    return Member("experimental", label or Path(adapter).name, _frozen(model), str(adapter))


def load_members(level: str, model: str, device: str = "cuda", picks=None) -> list[Member]:
    """The members of ``model`` at ``level`` (all, or the indices in ``picks``)."""

    from tips import api

    spec = model_spec(model)
    if level == "experimental":
        return [adapter_member(adapter, overlay, device) for k, (adapter, overlay) in enumerate(spec["experimental"])
                if picks is None or k in picks]
    return [Member("pbe", Path(path).name, _frozen(api._load_member(path, device, "auto")[0]))
            for k, path in enumerate(spec["pbe"]) if picks is None or k in picks]


def load_features(cell_dirs) -> tuple[dict, dict]:
    """(features, cells record) of several relax output directories, concatenated in order."""

    import torch

    feats, records = [], []
    for directory in map(Path, cell_dirs):
        feats.append(torch.load(directory / "features.pt", weights_only=False))
        with np.load(directory / "cells.npz") as data:
            records.append({k: data[k] for k in data.files})
    record = {key: np.concatenate([r[key] for r in records]) for key in ("ids", "sources", "occupations")
              if all(key in r for r in records)}
    return concat_features(feats), record


@contextlib.contextmanager
def without_adapter(model):
    """The model with its experimental adapter detached: the level that FrozenInputs reads."""

    adapter = getattr(model.head, "experimental", None)
    model.head.experimental = None
    try:
        yield
    finally:
        model.head.experimental = adapter


def frozen_inputs(model, features: dict, device):
    """The FrozenInputs of the cells ``features`` for a member's model."""

    from tips.fit.adapter.frozen_inputs import FrozenInputs

    with without_adapter(model):
        return FrozenInputs(model, features, device, model.config)


class MemberInputs:
    """One member's cached head inputs of a set of cells, and its evaluations."""

    def __init__(self, member: Member, features: dict, device: str = "cuda", chunk_atom_queries: int = 400_000):
        import torch

        self.member = member
        self.device = torch.device(device)
        self.experimental = member.level == "experimental"
        self.inputs = frozen_inputs(member.model, features, self.device)
        self.ids = list(self.inputs.ids)
        self.counts = self.inputs.counts.numpy().astype(np.int64)
        self.static = np.asarray(self.inputs.static_per_atom, dtype=float) * self.counts  # eV per cell
        self.shift = None  # eV per cell added to G and H at every temperature (the mixing reset), or None
        self.chunk_atom_queries = int(chunk_atom_queries)
        self.mode = QUERY_MODE[member.level]

    def chunks(self, index: np.ndarray, n_temperatures: int) -> list[np.ndarray]:
        """``index`` in parts of at most ``chunk_atom_queries`` atoms times temperatures."""

        index = np.asarray(index, dtype=np.int64)
        out, start, running = [], 0, 0
        for k, i in enumerate(index):
            cost = int(self.counts[i]) * n_temperatures
            if k > start and running + cost > self.chunk_atom_queries:
                out.append(index[start:k])
                start, running = k, 0
            running += cost
        if len(index):
            out.append(index[start:])
        return out

    def _output(self, index: np.ndarray, temperatures):
        """The head's ThermoOutput of cells ``index`` at every temperature (queries cell-major), P = 0."""

        import torch

        model = self.member.model
        pids = [self.ids[i] for i in index]
        scalar, coefficients, numbers = self.inputs.subset(pids)
        temps = torch.as_tensor(np.asarray(temperatures, dtype=np.float32), device=self.device)
        n_t = temps.numel()
        T = temps.repeat(len(pids))
        P = torch.zeros_like(T)
        graph = torch.repeat_interleave(torch.arange(len(pids), device=self.device), n_t)
        mode = torch.full((T.shape[0],), self.mode, dtype=torch.long, device=self.device)
        if self.experimental:
            raw = model.head.experimental_raw(scalar, coefficients, numbers)
            coefficients = coefficients._replace(experimental=raw)
        return model.head(coefficients, T, P, graph, mode)

    def fields_torch(self, index: np.ndarray, temperatures) -> dict:
        """G, H (eV per cell), S (eV/K per cell) and V (A^3 per cell) [len(index), T] of one chunk, with the autograd
        graph to the adapter's parameters."""

        import torch

        def tensor(values):
            return torch.as_tensor(np.asarray(values, dtype=float), dtype=torch.float64, device=self.device)

        out = self._output(index, temperatures)
        g, s, v = (values.double().reshape(len(index), len(temperatures))
                   for values in (out.gibbs_residual_eV_per_atom, out.entropy_eV_per_atom_K, out.volume_A3_per_atom))
        counts = tensor(self.counts[index])[:, None]
        static = tensor(self.static[index] if self.shift is None else self.static[index] + self.shift[index])
        G = static[:, None] + counts * g
        return {"G": G, "H": G + tensor(temperatures)[None, :] * counts * s, "S": counts * s, "V": counts * v}

    def values(self, index=None, temperatures=T_GRID, fields=("G", "H", "S", "V")) -> dict:
        """The numbers of ``fields`` [len(index), T] (units: ``fields_torch``) for any number of cells."""

        import torch

        index = np.arange(len(self.ids)) if index is None else np.asarray(index, dtype=np.int64)
        out = {f: np.zeros((index.size, len(temperatures))) for f in fields}
        start = 0
        with torch.no_grad():
            for part in self.chunks(index, len(temperatures)):
                values = self.fields_torch(part, temperatures)
                for f in fields:
                    out[f][start:start + part.size] = values[f].cpu().numpy()
                start += part.size
        return out
