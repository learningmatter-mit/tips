"""The calibration's mixing reset: the starting adapter's composition-offset mixing of a fitted pair that the member's
experimental-level data do not cover, removed from TIP's free energies.

The composition offset is a bounded MLP of each atom's element and its sphere composition, trained on formation
energies.  For a metal pair (A, B) that no all-metal training formation structure of the member's run holds, its mixing
energy is an extrapolation.  Every cell made of A and B then gets the constant

    shift(cell) = - sum_i [c0_i(cell) - c0(Z_i, pure)]

in G and H at every temperature, with c0 the starting adapter's offset.  The offset enters only the static energy, so
S and V do not change, and pure cells and the replay are unaffected.

The record of the reset (mixing_reset.json of a fit, "mixing_reset" of a fitted model's model.json) holds the
decision and its reason for the system, the reset ``pairs`` of atomic numbers and the starting adapter.
"""

from __future__ import annotations

from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np

from tips.alloys.features import concat_features

from .common import System
from .members import MemberInputs, adapter_member
from .recipe import recipe_args, recipe_path

PURE_TOLERANCE_EV = 1e-6  # |c0_i(pure cell) - c0(Z, pure)| allowed (float32 sphere means)


def formula(numbers) -> str:
    """The reduced formula of a structure's atomic numbers (elements by atomic number)."""

    from ase.data import chemical_symbols

    counts = Counter(int(z) for z in numbers)
    g = 0
    for n in counts.values():
        g = gcd(g, n)
    return "".join(chemical_symbols[z] + (str(n // g) if n // g > 1 else "") for z, n in sorted(counts.items()))


def coverage(pattern: str, member: int) -> dict:
    """The metal pairs that the all-metal training formation structures of the member's experimental-level run hold (the
    rule of post_train_experimental.probe_composition_set): {"metals", "covered": {(a, b): [polymorph ids]}, "formula":
    {id: formula}, counts}.  Only the composition and the static energies of the feature files are read
    (memory-mapped)."""

    import torch

    from tips.fit.adapter.targets import composition_table, drop_energy_artifacts, load_targets
    from tips.model import STATIC_SCALE_NONMETALS

    args = recipe_args(pattern, member)
    fields = ("polymorph_id", "atomic_numbers", "node_ptr", "static_energy_eV")
    parts = [torch.load(path, weights_only=False, mmap=True) for path in args.features]
    feats = concat_features([{name: part[name] for name in fields} for part in parts])
    if getattr(args, "limit", 0):
        keep = int(args.limit)
        feats = {**feats, "polymorph_id": feats["polymorph_id"][:keep], "node_ptr": feats["node_ptr"][:keep + 1]}
    ids = list(feats["polymorph_id"])
    ptr = feats["node_ptr"].long()[: len(ids) + 1]
    counts = ptr.diff()
    static = (feats["static_energy_eV"][: len(ids)].double() / counts.double()).numpy()  # eV per atom
    numbers = feats["atomic_numbers"].long()
    comp = composition_table({**feats, "atomic_numbers": numbers})
    t = load_targets(args, set(ids))
    broken = drop_energy_artifacts(t, dict(zip(ids, static)))
    train = set(t["pol"].polymorph_id)
    form = set(t["form"].polymorph_id) & train
    nonmetals = set(STATIC_SCALE_NONMETALS)
    rows = comp.loc[[p for p in sorted(train) if p in comp.index]]
    present = rows.columns[(rows > 0).any(axis=0).to_numpy()]
    metals = sorted(int(z) for z in present if int(z) not in nonmetals)
    covered: dict = {}
    index = {p: k for k, p in enumerate(ids)}
    names = {}
    for pid, row in comp.loc[[p for p in sorted(form) if p in comp.index]].iterrows():
        elements = sorted(int(z) for z in row.index[row.to_numpy() > 0])
        if len(elements) < 2 or any(z in nonmetals for z in elements):
            continue
        k = index[pid]
        names[pid] = formula(numbers[int(ptr[k]):int(ptr[k + 1])].tolist())
        for i, a in enumerate(elements):
            for b in elements[i + 1:]:
                if a in metals and b in metals:
                    covered.setdefault((a, b), []).append(pid)
    return {"structures": len(ids), "training": len(train), "formation": len(form), "energy_artifacts": sorted(broken),
            "metals": metals, "covered": covered, "formula": names}


def plan(cfg: dict, member: int, start: tuple[str, str]) -> dict:
    """The decision for the system of ``cfg`` and the starting (adapter, overlay) ``start``."""

    system, pattern = System(**cfg["system"]), cfg["replay"]["recipe"]
    cov = coverage(pattern, member)
    names, zs = system.elements, system.numbers
    pair = tuple(sorted(zs))
    held = cov["covered"].get(pair, [])
    rec = {"species": list(names), "numbers": list(pair),
           "formation_structures": [[p, cov["formula"][p]] for p in held],
           "training_metals": {name: z in cov["metals"] for name, z in zip(names, zs)}}
    who = "all-metal training formation structure(s) of the member's experimental-level run hold"
    if held:
        examples = ", ".join(f"{p} ({cov['formula'][p]})" for p in held[:8])
        rec.update(decision="kept", reason=f"{len(held)} {who} {' and '.join(names)}: {examples}")
    else:
        absent = [name for name, z in zip(names, zs) if z not in cov["metals"]]
        rec.update(decision="reset", reason=(
            f"0 {who} {' and '.join(names)} ({cov['formation']} formation structures, {len(cov['metals'])} training "
            f"metals{'; in no training structure: ' + ', '.join(absent) if absent else ''})"))
    return {"member": int(member), "start": [str(path) for path in start],
            "experimental_run": str(recipe_path(pattern, member)), "systems": {system.key: rec},
            "pairs": [] if held else [list(pair)]}


def _composition_network(model):
    """The adapter's composition MLP, or None when it has no composition offset."""

    adapter = model.head.experimental
    if adapter is None or "composition_offset" not in adapter.columns:
        return None
    if list(adapter.groups.get("composition", [])) != ["composition_offset"]:
        raise RuntimeError(f"the adapter's composition group holds {adapter.groups.get('composition')}, not the "
                           "composition offset alone")
    return adapter.networks["composition"]


def _decode(raw):
    """The composition offset (eV) from the network's raw output (as ThermodynamicHead decodes it)."""

    import torch

    from tips.model import EXPERIMENTAL_STATIC_BOUND_EV, EXPERIMENTAL_STATIC_SCALE_EV

    bound = EXPERIMENTAL_STATIC_BOUND_EV
    return bound * torch.tanh(EXPERIMENTAL_STATIC_SCALE_EV * raw / bound)


def probe_offsets(model, rows) -> np.ndarray:
    """The composition offset (eV) of probe atoms ``rows`` [(Z, {Z': sphere fraction})]."""

    import torch

    network = _composition_network(model)
    adapter = model.head.experimental
    first = next(network.parameters())
    n = adapter.n_elements
    x = torch.zeros(len(rows), 2 * n, dtype=first.dtype, device=first.device)
    for k, (z, sphere) in enumerate(rows):
        x[k, int(z)] = 1.0
        for zz, f in sphere.items():
            x[k, n + int(zz)] = float(f)
    with torch.no_grad():
        return _decode(network(x)[:, 0]).double().cpu().numpy()


def pure_offsets(model, numbers) -> dict[int, float]:
    """c0(Z, pure) of each atomic number: the offset of an atom of Z whose sphere is pure Z."""

    zs = sorted({int(z) for z in numbers})
    return dict(zip(zs, probe_offsets(model, [(z, {z: 1.0}) for z in zs]).tolist()))


def atom_offsets(model, inputs, index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(c [atoms], position in ``index`` [atoms], Z [atoms]): the composition offset (eV) of every atom of the cells
    ``index`` of ``inputs`` (members.MemberInputs of ``model``)."""

    import torch

    cs, cells, zs, start = [], [], [], 0
    with torch.no_grad():
        for part in inputs.chunks(np.asarray(index, dtype=np.int64), 1):
            pids = [inputs.ids[i] for i in part]
            scalar, coefficients, numbers = inputs.inputs.subset(pids)
            raw = model.head.experimental_raw(scalar, coefficients, numbers)
            energies = model.head.experimental_energies(coefficients._replace(experimental=raw))
            cs.append(energies["composition_offset"].double().cpu().numpy())
            cells.append(coefficients.atom_to_graph.cpu().numpy() + start)
            zs.append(numbers.cpu().numpy())
            start += len(part)
    return np.concatenate(cs), np.concatenate(cells), np.concatenate(zs).astype(np.int64)


def cell_elements(inputs) -> list[frozenset]:
    """The element set of every cell of ``inputs`` (members.MemberInputs)."""

    numbers = inputs.inputs.atomic_numbers.cpu().numpy()
    ptr = inputs.inputs.node_ptr.cpu().numpy()
    return [frozenset(np.unique(numbers[ptr[k]:ptr[k + 1]]).tolist()) for k in range(len(inputs.ids))]


def species_of(spec: dict, pair) -> tuple[str, str]:
    """(A, B) of a reset pair in its fitted system's order (x: the fraction of B)."""

    key = sorted(int(z) for z in pair)
    for rec in spec.get("systems", {}).values():
        if sorted(rec["numbers"]) == key:
            return tuple(rec["species"])
    from ase.data import chemical_symbols

    return chemical_symbols[key[0]], chemical_symbols[key[1]]


def _pair_shift(model, inputs, cells: np.ndarray, pure: np.ndarray, species) -> tuple[np.ndarray, dict]:
    """(shift in eV per cell of ``cells``, the record) of the pair ``species``.  ``pure`` holds the set's pure cells."""

    from ase.data import atomic_numbers

    za, zb = (atomic_numbers[s] for s in species)
    c0 = pure_offsets(model, (za, zb))
    c, position, z = atom_offsets(model, inputs, np.concatenate([cells, pure]))
    excess = c - np.array([c0[int(v)] for v in z])
    shift = -np.bincount(position, weights=excess, minlength=len(cells) + len(pure))[:len(cells)]
    on_pure = position >= len(cells)
    pure_dev = float(np.abs(excess[on_pure]).max()) if on_pure.any() else None
    if pure_dev is not None and pure_dev > PURE_TOLERANCE_EV:
        raise RuntimeError(f"pair {tuple(sorted((za, zb)))}: the pure cells' composition offset differs from the "
                           f"pure-sphere value by {pure_dev:.3g} eV (> {PURE_TOLERANCE_EV:g}): the offset reads more "
                           "than the element and its sphere composition")
    per_atom = 1e3 * shift / inputs.counts[cells]
    return shift, {"cells": len(cells), "pure_cells": len(pure), "pure_max_abs_eV": pure_dev,
                   "c0_pure_eV": {species[0]: c0[za], species[1]: c0[zb]},
                   "shift_meV_per_atom": {name: round(float(getattr(per_atom, name)()), 4)
                                          for name in ("mean", "min", "max")}}


def cell_shifts(spec: dict, model, inputs) -> tuple[np.ndarray | None, dict]:
    """(shift [cells] in eV per cell, the record per pair) of the pairs ``spec["pairs"]`` on the starting adapter's
    ``model`` and ``inputs`` (members.MemberInputs).  The shift is None when no cell is made of a pair."""

    elements = cell_elements(inputs) if spec.get("pairs") else []
    shift, records = None, {}
    for pair in (frozenset(int(z) for z in p) for p in spec.get("pairs", [])):
        cells = np.array([k for k, e in enumerate(elements) if e == pair], dtype=np.int64)
        if not len(cells):
            continue
        species = species_of(spec, pair)
        if _composition_network(model) is None:
            records["-".join(species)] = {"cells": 0, "note": "the adapter has no composition offset"}
            continue
        pure = np.array([k for k, e in enumerate(elements) if len(e) == 1 and e <= pair], dtype=np.int64)
        shift = np.zeros(len(elements)) if shift is None else shift
        shift[cells], records["-".join(species)] = _pair_shift(model, inputs, cells, pure, species)
    return shift, records


def apply_plan(cfg: dict, member: int, start: tuple[str, str], inputs, model) -> dict:
    """The plan of a fit's starting adapter ``model``, with the shift set on the ``inputs`` of the fitted cells."""

    spec = plan(cfg, member, start)
    inputs.shift, spec["shifts"] = cell_shifts(spec, model, inputs)
    return spec


def table_shift(spec: dict, member, inputs, features: dict, device) -> tuple[np.ndarray | None, dict]:
    """The shift of a table's cells from the starting adapter ``spec["start"]``, and its record; (None, {}) when no
    cell is made of a reset pair."""

    import torch

    pairs = {frozenset(int(z) for z in p) for p in spec.get("pairs", [])}
    if not pairs or not any(e in pairs for e in cell_elements(inputs)):
        return None, {}
    start, overlay = spec["start"]
    if Path(member.adapter).resolve() == Path(start).resolve():
        return cell_shifts(spec, member.model, inputs)
    first = adapter_member(start, overlay, device, label="mixing-reset-start")
    first_inputs = MemberInputs(first, features, device)
    try:
        return cell_shifts(spec, first.model, first_inputs)
    finally:
        del first_inputs, first
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
