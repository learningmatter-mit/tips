"""What the training formation rows fix per element: the element references and compound offsets of the least-squares
start, and which references the rows identify."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tips.model import HUBBARD_ANIONS, HUBBARD_ELEMENTS, STATIC_SCALE_NONMETALS

from .element_gamma import element_gamma_metadata
from .frozen_inputs import FrozenInputs
from .metrics import evaluate_queries
from .targets import J_PER_EV

HUBER_DELTA_EV = 0.1  # robust element-reference initialization


def formation_training_pids(objectives) -> list:
    """The polymorph of every training formation row of the objectives."""

    pids = []
    for objective in objectives:
        if "form" in objective.terms:
            pids += [objective.pids[i] for i in objective.form["graph"].cpu().numpy()]
    return pids


def reference_classes(comp: pd.DataFrame, pids, tied) -> dict[int, dict]:
    """Per element of the training formation polymorphs ``pids``: how many hold a nonmetal, how many are all-metal, and
    whether the element is tied."""

    full = comp.loc[list(dict.fromkeys(pids))]
    nonmetal = full[[z for z in full.columns if int(z) in STATIC_SCALE_NONMETALS]].gt(0).any(axis=1).to_numpy()
    classes = {}
    for z in full.columns:
        present = full[z].to_numpy() > 0
        if present.any():
            classes[int(z)] = {"with_nonmetal": int((present & nonmetal).sum()),
                               "all_metal": int((present & ~nonmetal).sum()), "tied": int(z) in tied}
    for z in tied:
        classes.setdefault(int(z), {"with_nonmetal": 0, "all_metal": 0, "tied": True})["tied"] = True
    return classes


def unidentified_metals(classes: dict[int, dict]) -> list[int]:
    """The untied metals that occur with nonmetals but in no all-metal row.  Their reference and metal offset columns
    are identical on every training row, so the fit cannot separate the two."""

    return sorted(z for z, c in classes.items() if z > 0 and z not in STATIC_SCALE_NONMETALS and not c["tied"]
                  and c["all_metal"] == 0 and c["with_nonmetal"] > 0)


def element_support(classes: dict[int, dict]) -> dict:
    """The elements whose reference the training rows identify, by bonding class: all-metal structures (tied, or in an
    all-metal row) and structures with a nonmetal.  Read by the API flag element_reference_unsupported."""

    return {"all_metal": sorted(z for z, c in classes.items()
                                if z > 0 and z not in STATIC_SCALE_NONMETALS and (c["tied"] or c["all_metal"] > 0)),
            "with_nonmetal": sorted(z for z, c in classes.items() if c["with_nonmetal"] > 0)}


def support_metadata(model, args) -> dict:
    """Saved-adapter metadata: element_support, the metals with offsets held at zero, and element_gamma_metadata."""

    record = element_gamma_metadata(model, args)
    if model.element_support is None:
        return record
    return {"element_support": model.element_support,
            "unidentified_metal_offsets": {"zeroed": list(model.zeroed_metal_offsets)}, **record}


def sphere_gate_factors(adapter, full: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The adapter's sphere gates evaluated on whole structures (``full``: atom fractions), None for a gate that is off.

    With x the O + F and y the nonmetal fraction, the nonmetal gate is clip((y - y_a) / (y_b - y_a)).  The +U factor is
    clip((x - x_a) / (x_b - x_a)) times that gate, and the metal offset has the nonmetal gate alone."""

    hubbard = adapter.hubbard_fraction > 0.0
    sphere = adapter.offset_gates == "sphere"
    if not (hubbard or sphere):
        return None, None
    x = full[[z for z in full.columns if int(z) in HUBBARD_ANIONS]].sum(axis=1).to_numpy()
    y = full[[z for z in full.columns if int(z) in STATIC_SCALE_NONMETALS]].sum(axis=1).to_numpy()
    start, top = adapter.hubbard_fraction_start, adapter.hubbard_fraction
    lower, upper = adapter.hubbard_nonmetal
    nonmetal = np.clip((y - lower) / (upper - lower), 0.0, 1.0) if upper > 0.0 else np.ones_like(y)
    factor = np.clip((x - start) / (top - start), 0.0, 1.0) * nonmetal if hubbard else None
    return factor, (nonmetal if sphere else None)


def _offset_columns(adapter, full: pd.DataFrame, hubbard: bool, metal: bool, drop_metals) -> list[tuple]:
    """(adapter parameter, elements, design columns) of each compound offset that is fitted with the references.  A
    column is the element's atom fraction times the offset's composition rule."""

    hubbard_gate, metal_gate = sphere_gate_factors(adapter, full)
    blocks = []

    def rule(gate, elements) -> np.ndarray:  # whether the structure holds one of the elements, or the sphere gate
        if gate is not None:
            return gate
        return full[[z for z in full.columns if int(z) in elements]].gt(0).any(axis=1).to_numpy()

    def add(parameter, elements, factor) -> None:
        elements = [z for z in elements if (full[z].to_numpy() * factor).any()]
        if elements:
            blocks.append((parameter, elements, full[elements].to_numpy() * factor[:, None]))

    if hubbard:
        add(adapter.hubbard_offset_eV, [z for z in HUBBARD_ELEMENTS if z in full.columns],
            rule(hubbard_gate, HUBBARD_ANIONS))
    if metal:
        excluded = {*STATIC_SCALE_NONMETALS, *map(int, drop_metals)}
        add(adapter.metal_offset_eV, [z for z in full.columns if int(z) > 0 and int(z) not in excluded],
            rule(metal_gate, STATIC_SCALE_NONMETALS))
    return blocks


def initialize_references(model, parts, comp: pd.DataFrame, ridge: float, hubbard: bool = False,
                          fixed: dict | None = None, metal: bool = False, drop_metals=()) -> int:
    """Set the element references, and with ``hubbard`` and ``metal`` those offsets, to the least-squares fit of the
    training formation rows from the starting enthalpies.  Returns the number of elements.

    ``parts``: (Objective, ThermoOutput) pairs.  ``fixed``: references held at given values (atomic number -> eV/atom).
    ``drop_metals``: atomic numbers without a metal offset.  The Huber weights (HUBER_DELTA_EV) limit the influence of
    large static-energy errors, e.g. of f-electron metals (up to 2 eV/atom)."""

    adapter = model.head.experimental
    fixed = dict(fixed or {})
    habs, target, w, pids = [], [], [], []
    for objective, out in parts:
        if "form" not in objective.terms:
            continue
        f = objective.form
        H = out.gibbs_residual_eV_per_atom + objective.T * out.entropy_eV_per_atom_K + objective.static
        habs.append(H[f["q"]].double().cpu().numpy())  # eV/atom
        target.append(f["h"].double().cpu().numpy() / 1e3)
        w.append(f.get("wf", f["w"]).double().cpu().numpy())
        pids += [objective.pids[i] for i in f["graph"].cpu().numpy()]
    habs, target, w = np.concatenate(habs), np.concatenate(target), np.concatenate(w)
    full = comp.loc[pids]
    full = full.loc[:, (full > 0).any(axis=0)]
    free = full
    held = [z for z in full.columns if int(z) in fixed]
    if held:
        habs = habs - full[held].to_numpy() @ np.array([fixed[int(z)] for z in held])
        free = full.drop(columns=held)
    design = free.to_numpy()
    offsets = _offset_columns(adapter, full, hubbard, metal, drop_metals)
    for _, _, block in offsets:
        design = np.hstack([design, block])
    robust = np.ones_like(w)
    for _ in range(20):  # iteratively reweighted
        weight = w * robust
        A = design * np.sqrt(weight)[:, None]
        y = (habs - target) * np.sqrt(weight)
        coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
        residual = np.abs(design @ coef - (habs - target))
        robust = np.minimum(1.0, HUBER_DELTA_EV / np.maximum(residual, 1e-12))
    with torch.no_grad():
        adapter.element_reference_eV.zero_()
        adapter.element_reference_mask.zero_()
        z = torch.as_tensor(free.columns.to_numpy(), dtype=torch.long, device=adapter.element_reference_eV.device)
        start = len(z)
        adapter.element_reference_eV[z] = torch.as_tensor(coef[:start], dtype=torch.float32, device=z.device)
        adapter.element_reference_mask[z] = True
        for element, value in fixed.items():
            adapter.element_reference_eV[int(element)] = float(value)
            adapter.element_reference_mask[int(element)] = True
        for parameter, elements, _ in offsets:  # H_pred = H_abs - mu, so an offset is minus its coefficient
            for element, value in zip(elements, coef[start:]):
                parameter[int(element)] -= float(value)
            start += len(elements)
    return len(z) + len(fixed)


def tied_reference_values(model, inputs: FrozenInputs, tie: dict) -> dict:
    """The model's experimental-mode H(298.15 K, P = 0) (eV/atom, UMA scale) of each tied element's standard-state
    structure (``tie``: atomic number -> polymorph_id)."""

    if not tie:
        return {}
    q = pd.DataFrame({"polymorph_id": list(tie.values()), "T": 298.15, "P": 0.0})
    pred = evaluate_queries(model, inputs, q)
    static = np.array([inputs.static_per_atom[inputs.index[p]] for p in pred.polymorph_id])
    h = (pred.G.to_numpy() + pred["T"].to_numpy() * pred.S.to_numpy() / J_PER_EV * 1e3) / 1e3 + static
    by_pid = dict(zip(pred.polymorph_id, h))
    return {z: float(by_pid[p]) for z, p in tie.items()}
