"""The per-element Sommerfeld coefficients gamma_Z (term element_electronic), constants from a table.

Values are in mJ/(K^2 mol-atom).  A measured low-temperature gamma includes the electron-phonon enhancement 1 + lambda,
which vanishes above the Debye temperature, and depends on magnetic order, so the table holds bare-band values."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tips.model import (
    ELEMENT_ELECTRONIC_ELEMENTS,
    EXPERIMENTAL_ELECTRONIC_SCALE,
    EXPERIMENTAL_ELECTRONIC_START,
    EXPERIMENTAL_POSITIVE_GAIN,
)

from .targets import J_PER_EV

MJ_PER_EV_K2 = J_PER_EV * 1.0e3  # mJ/(K^2 mol-atom) per eV/K^2 per atom
ELEMENT_GAMMA_FLOOR_MJ = EXPERIMENTAL_ELECTRONIC_SCALE * EXPERIMENTAL_ELECTRONIC_START * MJ_PER_EV_K2  # the zero start


def element_gamma_mJ(adapter) -> torch.Tensor:
    """Each atomic number's gamma (mJ/(K^2 mol-atom)): s softplus(k r + c) of the raw constants r."""

    start = math.log(math.expm1(EXPERIMENTAL_ELECTRONIC_START))
    raw = adapter.element_gamma_raw.detach().double()
    return EXPERIMENTAL_ELECTRONIC_SCALE * torch.nn.functional.softplus(EXPERIMENTAL_POSITIVE_GAIN * raw + start) * (
        MJ_PER_EV_K2)


def element_gamma_raw(gamma_mJ) -> torch.Tensor:
    """The raw constants of ``gamma_mJ``, floored at the zero start's value (inverse of element_gamma_mJ)."""

    gamma = torch.as_tensor(gamma_mJ, dtype=torch.float64).clamp_min(ELEMENT_GAMMA_FLOOR_MJ)
    start = math.log(math.expm1(EXPERIMENTAL_ELECTRONIC_START))
    units = gamma / (EXPERIMENTAL_ELECTRONIC_SCALE * MJ_PER_EV_K2)
    return (torch.log(torch.expm1(units)) - start) / EXPERIMENTAL_POSITIVE_GAIN


def element_symbols() -> list[str]:
    from ase.data import chemical_symbols

    return list(chemical_symbols)


def load_gamma_table(path: str | Path) -> pd.DataFrame:
    """The rows (Z, symbol, gamma_mJ) of a gamma table in ELEMENT_ELECTRONIC_ELEMENTS.  Columns: element (symbol or
    atomic number) and gamma_mJ (parquet: gamma_mJ_per_K2_mol)."""

    if Path(path).suffix == ".parquet":
        frame = pd.read_parquet(path).rename(columns={"gamma_mJ_per_K2_mol": "gamma_mJ"})
    else:
        frame = pd.read_csv(path)
    where = f"--element-gamma-table {path}:"
    if not {"element", "gamma_mJ"} <= set(frame.columns):
        raise ValueError(f"{where} needs the columns element and gamma_mJ")
    symbols = element_symbols()
    names = [str(value).strip() for value in frame.element]
    unknown = [name for name in names if not name.isdigit() and name not in symbols]
    if unknown:
        raise ValueError(f"{where} unknown element {unknown[0]!r}")
    frame = frame.assign(Z=[int(name) if name.isdigit() else symbols.index(name) for name in names],
                         gamma_mJ=frame.gamma_mJ.astype(float))
    if frame.Z.duplicated().any():
        raise ValueError(f"{where} elements listed twice {sorted(set(frame.Z[frame.Z.duplicated()]))}")
    if not (np.isfinite(frame.gamma_mJ) & (frame.gamma_mJ >= 0.0)).all():
        raise ValueError(f"{where} gamma_mJ must be finite and nonnegative")
    frame = frame[frame.Z.isin(ELEMENT_ELECTRONIC_ELEMENTS)]
    return frame.assign(symbol=[symbols[z] for z in frame.Z])[["Z", "symbol", "gamma_mJ"]].reset_index(drop=True)


def set_element_gamma(adapter, path: str | Path) -> None:
    """Set the adapter's constants to the table at ``path``."""

    if not hasattr(adapter, "element_gamma_raw"):
        raise ValueError("--element-gamma-table needs --add-terms element_electronic")
    table = load_gamma_table(path)
    raw = adapter.element_gamma_raw
    with torch.no_grad():
        z = torch.tensor(table.Z.tolist(), dtype=torch.long, device=raw.device)
        raw[z] = element_gamma_raw(table.gamma_mJ.to_numpy(copy=True)).to(raw)


def element_gamma_record(adapter, digits: int = 3) -> dict:
    """The term's gamma (mJ/(K^2 mol-atom)) by element symbol."""

    gamma = element_gamma_mJ(adapter)
    symbols = element_symbols()
    return {symbols[z]: round(float(gamma[z]), digits) for z in ELEMENT_ELECTRONIC_ELEMENTS if z < gamma.shape[0]}


def element_gamma_metadata(model, args) -> dict:
    """Saved-adapter metadata of the term: its values and their table ({} without the term)."""

    adapter = model.head.experimental
    if not hasattr(adapter, "element_gamma_raw"):
        return {}
    table = str(args.element_gamma_table) if args.element_gamma_table else None
    return {"element_gamma": {"gamma_mJ": element_gamma_record(adapter), "table": table}}
