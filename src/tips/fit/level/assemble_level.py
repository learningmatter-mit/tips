"""Assemble the r2SCAN overlay of a base member from its fitted parts.

    python -m tips.fit.level.assemble_level --fit OVERLAY --static-run RUN --table TABLE.json --out DIR

OVERLAY has the spectral and volume parts (fit_overlay fit), RUN the static energy (distill_experimental), and TABLE the
phonon shift of all-metal compositions (fit_metal_shift).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from tips.checkpoint import (
    attach_static_component,
    attach_static_teacher_composition,
    load_model_bundle,
    save_overlay,
)
from tips.fit import catalog
from tips.fit.level.overlay import ASSEMBLY_SETTINGS, STATIC_SETTINGS, extend, overlay_payload
from tips.model import ThermoModel


def with_static_energy(model: ThermoModel, run: Path) -> tuple[ThermoModel, dict]:
    """``model`` with the static energy of a distill_experimental run (STATIC_SETTINGS), and its record for the
    overlay's metadata."""

    targets = Path(catalog.recorded(run / "args.json")["targets"])
    elements = json.loads((targets / "baseline.json").read_text())["element_baseline_eV"]
    adapter, composition = run / "adapter_distilled", run / "adapter_composition_aux"
    model = attach_static_component(model, adapter, {int(z): float(v) for z, v in elements.items()})
    model = attach_static_teacher_composition(model, composition)
    static = json.dumps({**json.loads(model.config.r2scan_static), **STATIC_SETTINGS}, sort_keys=True)
    masked = ThermoModel(replace(model.config, r2scan_static=static))
    masked.load_state_dict(model.state_dict())
    return masked, {"adapter": str(adapter), "targets": str(targets),
                    "structure_mask": {"teacher_composition": str(composition)}}


def set_metal_shift(model: ThermoModel, table: dict[str, float], anchors: dict[str, float]) -> None:
    """Set the phonon shift t_Z of each element in all-metal compositions, and the difference a_Z - t_Z to the shift a_Z
    of the pure element (0 without a label of the element)."""

    overlay = model.head.r2scan
    with torch.no_grad():
        for z, value in table.items():
            overlay.metal_element_shift[int(z)] = value
        overlay.metal_anchor_offset.zero_()
        for z, value in anchors.items():
            overlay.metal_anchor_offset[int(z)] = value - float(overlay.metal_element_shift[int(z)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True, help="output of fit_overlay fit")
    parser.add_argument("--static-run", required=True, help="output of distill_experimental")
    parser.add_argument("--table", required=True, help="output of fit_metal_shift")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    fit, _ = load_model_bundle(args.fit, backend="torch")
    static, record = with_static_energy(fit, Path(args.static_run))
    model = extend(static, "head.r2scan.metal_", **ASSEMBLY_SETTINGS)
    table = json.loads(Path(args.table).read_text())
    set_metal_shift(model, table["table"], table["anchors"])
    payload = overlay_payload(args.fit)
    metadata = {**payload["metadata"], "components": {"static": record, "metal_shift": {"table": str(args.table)}}}
    save_overlay(args.out, model.eval(), "r2scan", base_bundle=payload["base_bundle"], metadata=metadata)
    print(f"{args.out}: components {list(model.head.r2scan.components)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
