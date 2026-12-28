"""Melting-temperature estimate behind ``ValidityFlags.above_melting`` (T > ``ABOVE_MELTING_FACTOR`` x T_m(P)).

The zero-pressure value T_m(0) of a reduced formula is its Materials Project melting label (Hong et al. 2022), or for
a formula without a label the prediction of gradient-boosted trees on composition features
(:class:`MeltingTemperatureModel`).  The model package stores labels, element table and trees in
``melting_model.npz``.

The pressure scaling is Lindemann's law along the static isotherm, as in the taper of the training temperatures:
T_m(P) / T_m(0) = (V(P) / V(0))^(2/3) (theta_log(P) / theta_log(0))^2 with the log-mean phonon temperature theta_log
(:func:`melting_pressure_ratio`).
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .package import MODEL_DIR
from .trees import TreeEnsemble

if TYPE_CHECKING:
    from .model import ThermoModel
    from .thermo import ThermoCoefficients

ABOVE_MELTING_FACTOR = 1.5
# Bounds on T_m(P) / T_m(0), as in the training data (tips.fit.cache.qha_source).
MELTING_PRESSURE_RATIO_BOUNDS = (0.5, 5.0)
MELTING_MODEL_FORMAT = 3  # format 2 was a pickle (MeltingTemperatureModel.from_pickle)
DEFAULT_MELTING_MODEL = MODEL_DIR / "melting_model.npz"
LABEL_SOURCE = "label"
MODEL_SOURCE = "composition model"
# Statistics of each element property over a composition, weighted by atom fractions.
PROPERTY_STATISTICS = ("mean", "std", "min", "max", "range")
FRACTION_FEATURES = ("elements", "atoms_per_formula", "fraction_max", "fraction_min", "fraction_l2", "fraction_l3",
                     "mixing_entropy")
IONIC_FEATURES = ("ionic_character_max", "ionic_character_mean", "electronegativity_nonmetal_minus_metal")
_MAX_MULTIPLIER = 12  # largest multiplier that may turn fractional counts into integers

_TOKEN = re.compile(r"([A-Z][a-z]?)|(\d+\.\d+|\.\d+|\d+)|(\()|(\))")


# ---------------------------------------------------------------------------------------------- formulas
def parse_formula(text: str) -> dict[str, float]:
    """Element counts of a formula such as 'Fe2O3', 'Li2 Cr2 P4 O14', 'Ca(OH)2' or 'Fe0.5Ni0.5'.

    Repeated elements add up.  Unknown symbols, hydrate dots and charges raise a ValueError.
    """

    from ase.data import atomic_numbers

    source = str(text).replace(" ", "")
    stack: list[dict[str, float]] = [{}]
    position, last = 0, None  # last: the element or closed group that a following number multiplies
    for match in _TOKEN.finditer(source):
        if match.start() != position:
            break
        position = match.end()
        symbol, number, opening, _closing = match.groups()
        if symbol is not None:
            if symbol not in atomic_numbers or symbol == "X":
                raise ValueError(f"unknown element {symbol!r} in formula {text!r}")
            stack[-1][symbol] = stack[-1].get(symbol, 0.0) + 1.0
            last = ("element", symbol)
        elif number is not None:
            if last is None:
                raise ValueError(f"count without an element in formula {text!r}")
            value = float(number)
            if last[0] == "element":
                stack[-1][last[1]] += value - 1.0
            else:
                for key, count in last[1].items():
                    stack[-1][key] = stack[-1].get(key, 0.0) + count * (value - 1.0)
            last = None
        elif opening is not None:
            stack.append({})
            last = None
        else:
            if len(stack) == 1:
                raise ValueError(f"unbalanced ')' in formula {text!r}")
            group = stack.pop()
            for key, count in group.items():
                stack[-1][key] = stack[-1].get(key, 0.0) + count
            last = ("group", group)
    if position != len(source) or len(stack) != 1:
        raise ValueError(f"cannot parse formula {text!r}")
    counts = {key: value for key, value in stack[0].items() if value != 0.0}
    if not counts or min(counts.values()) < 0.0:
        raise ValueError(f"no composition in formula {text!r}")
    return counts


def reduced_counts(counts: Mapping[str, float]) -> dict[str, int] | None:
    """The counts as the smallest integers, elements sorted, or None when no multiplier up to 12 makes them integers."""

    for multiplier in range(1, _MAX_MULTIPLIER + 1):
        scaled = {key: value * multiplier for key, value in counts.items()}
        if all(abs(value - round(value)) < 1e-6 for value in scaled.values()):
            integers = {key: round(value) for key, value in scaled.items() if round(value) != 0}
            if not integers:
                return None
            divisor = 0
            for value in integers.values():
                divisor = math.gcd(divisor, value)
            return {key: value // divisor for key, value in sorted(integers.items())}
    return None


def reduced_formula(counts: Mapping[str, float]) -> str | None:
    """The key of the melting labels, with sorted elements ({'O': 3, 'Fe': 2} -> 'Fe2O3', {'Si': 1, 'O': 2} -> 'O2Si').
    """

    reduced = reduced_counts(counts)
    if reduced is None:
        return None
    return "".join(f"{key}{value if value != 1 else ''}" for key, value in reduced.items())


def composition_of_numbers(numbers: Sequence[int] | np.ndarray) -> dict[str, int]:
    """Element counts of a structure's atomic numbers."""

    from ase.data import chemical_symbols

    values, counts = np.unique(np.asarray(numbers, dtype=np.int64), return_counts=True)
    if values.size and (values[0] < 1 or values[-1] >= len(chemical_symbols)):
        raise ValueError("atomic numbers must lie in 1-118")
    return {chemical_symbols[int(z)]: int(count) for z, count in zip(values, counts, strict=True)}


# --------------------------------------------------------------------------------------- composition features
@dataclass(frozen=True, eq=False)
class ElementTable:
    """pymatgen's element properties for Z = 1-118 (row Z - 1, NaN where missing)."""

    symbols: tuple[str, ...]
    numeric: tuple[str, ...]  # names of the numeric properties
    kinds: tuple[str, ...]  # names of the element kinds (0 or 1)
    values: np.ndarray  # [elements, numeric + kinds]

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ElementTable:
        values = np.array([[np.nan if value is None else float(value) for value in row] for row in record["values"]])
        table = cls(tuple(record["symbols"]), tuple(record["numeric"]), tuple(record["kinds"]), values)
        if values.shape != (len(table.symbols), len(table.numeric) + len(table.kinds)):
            raise ValueError("element table: values do not match the symbols and properties")
        return table

    @functools.cached_property
    def index(self) -> dict[str, int]:
        return {symbol: row for row, symbol in enumerate(self.symbols)}

    @property
    def feature_names(self) -> list[str]:
        names = [f"{name}_{statistic}" for name in self.numeric for statistic in PROPERTY_STATISTICS]
        names += [f"{kind}_fraction" for kind in self.kinds]
        names += [*FRACTION_FEATURES, *IONIC_FEATURES]
        return names + [f"x_{symbol}" for symbol in self.symbols]


def composition_features(compositions: Sequence[Mapping[str, float]], table: ElementTable,
                         chunk: int = 65_536) -> np.ndarray:
    """The features ``table.feature_names`` of element-count mappings, float32 ``[compositions, features]``."""

    rows = []
    for first in range(0, len(compositions), chunk):
        rows.append(_composition_features(compositions[first:first + chunk], table))
    if not rows:
        return np.zeros((0, len(table.feature_names)), dtype=np.float32)
    return np.concatenate(rows)


def _composition_features(compositions: Sequence[Mapping[str, float]], table: ElementTable) -> np.ndarray:
    count, width = len(compositions), max((len(value) for value in compositions), default=1)
    rows = np.zeros((count, max(width, 1)), dtype=np.int64)
    amounts = np.zeros((count, max(width, 1)))
    atoms = np.full(count, np.nan)
    for position, composition in enumerate(compositions):
        for column, (symbol, value) in enumerate(composition.items()):
            if symbol not in table.index:
                raise ValueError(f"element {symbol!r} is not in the melting model's element table")
            rows[position, column] = table.index[symbol]
            amounts[position, column] = float(value)
        reduced = reduced_counts(composition)
        if reduced is not None:
            atoms[position] = sum(reduced.values())
    total = amounts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        fractions = np.where(total > 0, amounts / total, 0.0)
    present = fractions > 0
    numeric = len(table.numeric)
    values = table.values[rows]  # [n, k, properties]
    finite = np.isfinite(values[..., :numeric]) & present[..., None]
    weights = fractions[..., None] * finite
    weight = weights.sum(axis=1)
    filled = np.where(finite, values[..., :numeric], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (weights * filled).sum(axis=1) / weight
        std = np.sqrt(np.maximum((weights * (filled - mean[:, None]) ** 2).sum(axis=1) / weight, 0.0))
        low = np.where(finite, filled, np.inf).min(axis=1)
        high = np.where(finite, filled, -np.inf).max(axis=1)
    known = weight > 0
    mean, std = np.where(known, mean, np.nan), np.where(known, std, np.nan)
    low, high = np.where(known, low, np.nan), np.where(known, high, np.nan)
    statistics = np.stack([mean, std, low, high, high - low], axis=2).reshape(count, -1)  # property-major
    kinds = (fractions[..., None] * np.nan_to_num(values[..., numeric:])).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(present, fractions * np.log(np.where(present, fractions, 1.0)), 0.0).sum(axis=1)
    shares = np.stack([
        present.sum(axis=1).astype(float), atoms, np.where(present, fractions, -np.inf).max(axis=1),
        np.where(present, fractions, np.inf).min(axis=1), np.sqrt((fractions**2).sum(axis=1)),
        np.cbrt((fractions**3).sum(axis=1)), entropy,
    ], axis=1)
    ionic = _ionic_features(fractions, present, values, table)
    dense = np.zeros((count, len(table.symbols)))
    np.add.at(dense, (np.repeat(np.arange(count), rows.shape[1]), rows.reshape(-1)), fractions.reshape(-1))
    out = np.concatenate([statistics, kinds, shares, ionic, dense], axis=1)
    out[total[:, 0] <= 0] = np.nan
    return out.astype(np.float32)


def _ionic_features(fractions: np.ndarray, present: np.ndarray, values: np.ndarray, table: ElementTable) -> np.ndarray:
    """Ionic character and electronegativity difference of the elements of each composition.

    The columns are the maximum and the weighted mean over element pairs (weights x_i x_j) of Pauling's ionic character
    1 - exp(-(dX)^2 / 4), and the mean electronegativity of the nonmetals minus that of the metals.
    """

    electronegativity = values[..., table.numeric.index("electronegativity")]
    metal = values[..., len(table.numeric) + table.kinds.index("is_metal")] > 0.5
    usable = present & np.isfinite(electronegativity)
    difference = electronegativity[:, :, None] - electronegativity[:, None, :]
    pair = usable[:, :, None] & usable[:, None, :]
    with np.errstate(invalid="ignore"):
        character = np.where(pair, 1.0 - np.exp(-0.25 * difference**2), 0.0)
    weight = (fractions[:, :, None] * fractions[:, None, :] * pair).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (fractions[:, :, None] * fractions[:, None, :] * character).sum(axis=(1, 2)) / weight
        nonmetal = usable & ~metal
        metallic = usable & metal
        x = np.nan_to_num(electronegativity)
        gap = ((fractions * x * nonmetal).sum(axis=1) / (fractions * nonmetal).sum(axis=1)
               - (fractions * x * metallic).sum(axis=1) / (fractions * metallic).sum(axis=1))
    highest = np.where(pair.any(axis=(1, 2)), character.max(axis=(1, 2)), np.nan)
    return np.stack([highest, np.where(weight > 0, mean, np.nan), gap], axis=1)


# ------------------------------------------------------------------------------------------------- models
@dataclass(frozen=True)
class MeltingTemperatureModel:
    """T_m(0) per reduced formula: ``labels[formula]`` (K), else exp of the ``regressor`` (ln T_m) on its features."""

    regressor: TreeEnsemble
    labels: Mapping[str, float]
    elements: ElementTable
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regressor", TreeEnsemble.coerce(self.regressor))

    def features(self, compositions: Sequence[Mapping[str, float]]) -> np.ndarray:
        return composition_features(compositions, self.elements)

    def composition_estimate_K(self, compositions: Sequence[Mapping[str, float]]) -> np.ndarray:
        """The regressor's T_m(0) in K, without the label lookup."""

        values = self.features(compositions)
        result = np.full(len(values), np.nan)
        usable = ~np.isnan(values).all(axis=1)
        if usable.any():
            result[usable] = np.exp(np.asarray(self.regressor.predict(values[usable]), dtype=np.float64))
        return result

    def melting_temperature_K(
        self, compositions: Sequence[Mapping[str, float]], *, return_source: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """T_m(0) (K) per element-count mapping, optionally with its source (``LABEL_SOURCE`` or ``MODEL_SOURCE``)."""

        compositions = list(compositions)
        keys = [reduced_formula(composition) for composition in compositions]
        result = np.array([self.labels.get(key, np.nan) if key is not None else np.nan for key in keys], dtype=float)
        missing = np.flatnonzero(np.isnan(result))
        if missing.size:
            result[missing] = self.composition_estimate_K([compositions[index] for index in missing])
        if not return_source:
            return result
        source = np.full(len(result), LABEL_SOURCE, dtype=object)
        source[missing] = MODEL_SOURCE
        return result, source

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the model as arrays (``.npz``, no pickles)."""

        from .uncertainty import _save_arrays

        if not isinstance(self.regressor, TreeEnsemble):
            raise TypeError("only a HistGradientBoostingRegressor saves")
        table = self.elements
        formulas = list(self.labels)
        arrays = {
            "format_version": np.int64(MELTING_MODEL_FORMAT),
            "label_formulas": np.array(formulas, dtype=np.str_),
            "label_values_K": np.array([float(self.labels[key]) for key in formulas], dtype=np.float64),
            "element_symbols": np.array(table.symbols, dtype=np.str_),
            "element_numeric": np.array(table.numeric, dtype=np.str_),
            "element_kinds": np.array(table.kinds, dtype=np.str_),
            "element_values": np.asarray(table.values, dtype=np.float64),
            "feature_names": np.array(table.feature_names, dtype=np.str_),
            "metadata": np.str_(json.dumps(dict(self.metadata), sort_keys=True)),
            **self.regressor.arrays("regressor/"),
        }
        return _save_arrays(path, arrays)

    @classmethod
    def from_pickle(cls, path: str | os.PathLike[str]) -> MeltingTemperatureModel:
        """Convert a format-2 pickle with scikit-learn objects.  Unpickling runs code: convert only files you trust."""

        import pickle

        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if int(payload.get("format_version", -1)) != 2:
            raise ValueError(f"{path} is not a format-2 melting model pickle")
        elements = ElementTable.from_record(payload["elements"])
        if payload.get("feature_names") not in (None, elements.feature_names):
            raise ValueError(f"melting model {path}: its features differ from tips.melting.composition_features")
        return cls(regressor=payload["regressor"], labels={str(k): float(v) for k, v in payload["labels"].items()},
                   elements=elements, metadata=dict(payload.get("metadata", {})))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MeltingTemperatureModel:
        with np.load(Path(path), allow_pickle=False) as arrays:
            if int(arrays["format_version"]) != MELTING_MODEL_FORMAT:
                raise ValueError(f"unsupported melting model format in {path}")
            elements = ElementTable(
                tuple(str(value) for value in arrays["element_symbols"]),
                tuple(str(value) for value in arrays["element_numeric"]),
                tuple(str(value) for value in arrays["element_kinds"]),
                np.asarray(arrays["element_values"], dtype=np.float64),
            )
            if [str(value) for value in arrays["feature_names"]] != elements.feature_names:
                raise ValueError(f"melting model {path}: its features differ from tips.melting.composition_features")
            labels = dict(zip((str(key) for key in arrays["label_formulas"]),
                              (float(value) for value in arrays["label_values_K"]), strict=True))
            return cls(
                regressor=TreeEnsemble.from_arrays(arrays, "regressor/"),
                labels=labels,
                elements=elements,
                metadata=json.loads(str(arrays["metadata"])),
            )


def load_melting_model(path: str | os.PathLike[str]) -> MeltingTemperatureModel:
    """The melting estimate saved at ``path``."""

    return MeltingTemperatureModel.load(path)


@functools.lru_cache(maxsize=4)
def _cached_model(path: str) -> MeltingTemperatureModel:
    return MeltingTemperatureModel.load(path)


def melting_temperature_for_formulas(
    formulas: Iterable[str], *, model: MeltingTemperatureModel | None = None, return_source: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """T_m(0) (K) per formula, the value behind ``predict(melting=True)`` at P = 0.

    ``model`` defaults to the one of the model package.  ``return_source`` adds the source of each value
    (``LABEL_SOURCE`` or ``MODEL_SOURCE``).
    """

    if model is None:
        if not DEFAULT_MELTING_MODEL.is_file():
            raise FileNotFoundError(f"melting model {DEFAULT_MELTING_MODEL} not found; pass model=")
        model = _cached_model(str(DEFAULT_MELTING_MODEL))
    return model.melting_temperature_K([parse_formula(text) for text in formulas], return_source=return_source)


def melting_pressure_ratio(
    model: ThermoModel, coefficients: ThermoCoefficients, count: int, pressures_GPa: Sequence[float] | np.ndarray
) -> np.ndarray:
    """T_m(P) / T_m(0) ``[count, nP]`` of ``count`` encoded structures by Lindemann's law (see the module docstring).

    The ratio is clipped to ``MELTING_PRESSURE_RATIO_BOUNDS``.  It is one for heads without the spectral basis and the
    gruneisen form.
    """

    pressures = np.asarray(pressures_GPa, dtype=np.float64).reshape(-1)
    config = model.config
    if config.thermal_basis != "spectral" or config.eos_form != "gruneisen":
        return np.ones((count, pressures.size))
    device = coefficients.equation_of_state.device
    nodes = np.concatenate(([0.0], pressures))
    node_to_graph = torch.arange(count, device=device).repeat_interleave(nodes.size)
    node_pressure = torch.as_tensor(np.tile(nodes, count), device=device)
    with torch.no_grad():
        moments = model.head.spectral_moments(coefficients, node_pressure, node_to_graph)
        isotherm = model.head.static_isotherm(coefficients, node_pressure, node_to_graph)
    log_theta = moments.log_energy.double().cpu().numpy().reshape(count, nodes.size)
    log_volume = np.log(isotherm.volume_A3_per_atom.double().cpu().numpy().reshape(count, nodes.size))
    with np.errstate(invalid="ignore", over="ignore"):
        ratio = np.exp(
            2.0 / 3.0 * (log_volume[:, 1:] - log_volume[:, :1]) + 2.0 * (log_theta[:, 1:] - log_theta[:, :1])
        )
    return np.clip(ratio, *MELTING_PRESSURE_RATIO_BOUNDS)


__all__ = [
    "ABOVE_MELTING_FACTOR",
    "DEFAULT_MELTING_MODEL",
    "LABEL_SOURCE",
    "MELTING_PRESSURE_RATIO_BOUNDS",
    "MODEL_SOURCE",
    "ElementTable",
    "MeltingTemperatureModel",
    "composition_features",
    "composition_of_numbers",
    "load_melting_model",
    "melting_pressure_ratio",
    "melting_temperature_for_formulas",
    "parse_formula",
    "reduced_counts",
    "reduced_formula",
]
