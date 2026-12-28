"""Feature files: the model inputs of many structures in one dictionary of tensors.

The layout is that of the thermochemistry feature files: ``polymorph_id``, ``info`` and ``spec``, the per-atom tensors
``embeddings``, ``atomic_numbers`` and ``reference_volume_A3``, the graph ``edge_index`` and ``edge_vectors_A``, the
offsets ``node_ptr`` and ``edge_ptr`` of every structure, and ``static_energy_eV`` and ``volume_A3`` per structure.
"""

from __future__ import annotations

import numpy as np

JOINED = ("embeddings", "atomic_numbers", "edge_vectors_A", "static_energy_eV", "reference_volume_A3", "volume_A3")


def features_dict(batch, ids: list[str], volumes, info: list[dict], spec: str) -> dict:
    """A FeatureBatch as a feature dictionary on the CPU."""

    import torch

    return {
        "polymorph_id": list(ids),
        "info": info,
        "spec": spec,
        "embeddings": batch.embeddings.detach().cpu(),
        "atomic_numbers": batch.atomic_numbers.detach().cpu().long(),
        "edge_index": batch.edge_index.detach().cpu().long(),
        "edge_vectors_A": batch.edge_vectors_A.detach().cpu(),
        "node_ptr": batch.node_ptr.detach().cpu().long(),
        "edge_ptr": batch.edge_ptr.detach().cpu().long(),
        "static_energy_eV": batch.static_energy_eV.detach().cpu().double(),
        "reference_volume_A3": batch.reference_volume_A3.detach().cpu(),
        "volume_A3": torch.as_tensor(np.asarray(volumes, dtype=float), dtype=torch.float64),
    }


def concat_features(parts: list[dict]) -> dict:
    """Several feature dictionaries in one, with atoms and edges renumbered.  A field that some part lacks is left out,
    and ``spec`` is the first part's."""

    import torch

    if len(parts) == 1:
        return parts[0]
    first_atom, first_edge = ([0, *np.cumsum([int(p[name][-1]) for p in parts if name in p]).tolist()]
                              for name in ("node_ptr", "edge_ptr"))
    out = {}
    for name in parts[0]:
        if any(name not in p for p in parts):
            continue
        values = [p[name] for p in parts]
        if name in ("polymorph_id", "info"):
            out[name] = [item for value in values for item in value]
        elif name == "spec":
            out[name] = values[0]
        elif name == "edge_index":
            out[name] = torch.cat([v + shift for v, shift in zip(values, first_atom)], dim=1)
        elif name in ("node_ptr", "edge_ptr"):
            shifts = first_atom if name == "node_ptr" else first_edge
            out[name] = torch.cat([values[0][:1], *(v[1:] + shift for v, shift in zip(values, shifts))])
        elif name in JOINED:
            out[name] = torch.cat(values)
    return out
