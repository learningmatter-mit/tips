"""The predictors: relaxation, model inputs and predictions of one model or an ensemble."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch
from ase import Atoms

from tips import api

from ..dimensionality import Dimensionality, structure_dimensionalities
from ..features import FeatureBatch, FeatureSpec, check_structure, extract_features
from ..foundation import FrozenFoundation
from ..melting import (
    DEFAULT_MELTING_MODEL,
    MeltingTemperatureModel,
    composition_of_numbers,
    load_melting_model,
)
from ..model import QUERY_MODE_EXPERIMENTAL, BackendName, ThermoModel, outside_compound_range
from ..uncertainty import (
    DSPRiskModel,
    IntervalCalibrator,
    calibrated_interval,
    pooled_risk_features,
    teacher_group,
)
from .evaluation import (
    FINITE_MEMBER_FRACTION,
    _atomwise_prediction,
    _element_reference,
    _member_statistics,
    _model_outputs,
    _prediction_fields,
    _unsupported_elements,
    _validity_flags,
)
from .query import (
    DEFAULT_LEVEL,
    LevelName,
    PropertyName,
    StatisticsName,
    _as_grid,
    _normalize_properties,
    _query,
)
from .registry import ExperimentalLayer
from .relaxation import RelaxationResult, _relax_structure, _relax_structures
from .results import EnsemblePrediction, ThermoPrediction


@dataclass(frozen=True, slots=True)
class _MemberPredictions:
    """What each member predicts for one request, before the members are combined."""

    features: FeatureBatch
    common: dict[str, Any]  # the ThermoPrediction fields that all members share
    fields: list[dict[str, np.ndarray | None]]  # state fields per member
    atomwise: list[dict[str, np.ndarray] | None]
    element_reference: list[np.ndarray | None]


class _StructurePredictor:
    """Relaxation and model inputs, shared by the single-model and the ensemble predictor."""

    models: list[ThermoModel]
    foundation: Any
    device: torch.device
    feature_spec: FeatureSpec
    # Batch bounds, which limit the GPU memory: atoms per UMA forward, edges plus atoms per trunk forward,
    # atoms times states per head evaluation, and atoms and structures per UMA call when relaxing several structures.
    max_foundation_atoms: int = 4096
    max_trunk_edges: int = 131_072
    max_atom_queries: int = 500_000
    max_relax_atoms: int = 2048
    max_relax_structures: int = 512
    # The melting estimate, loaded from the package on first use unless it is set.
    melting_model: MeltingTemperatureModel | None = None
    _melting_model_path: Path | None = None
    # Precision of the UMA block features: torch.float32 keeps them unrounded, None takes TIPS_BLOCK_FEATURES_DTYPE or
    # float16, the precision of the training caches. load_pretrained sets the package's precision.
    block_features_dtype: torch.dtype | None = None

    def zero_pressure_melting_temperature(self, features: FeatureBatch) -> np.ndarray:
        """T_m (K) at zero pressure ``[B]``: the label of the reduced formula, else a regression on the composition."""

        if self.melting_model is None:
            path = self._melting_model_path or DEFAULT_MELTING_MODEL
            if not path.is_file():
                raise FileNotFoundError(
                    f"melting model {path} not found. Install the package's melting_model.npz "
                    "or set the predictor's melting_model."
                )
            self.melting_model = load_melting_model(path)
        numbers = _numbers_per_structure(features)
        return self.melting_model.melting_temperature_K([composition_of_numbers(value) for value in numbers])

    @overload
    def relax(self, atoms: Atoms, **options: Any) -> RelaxationResult: ...

    @overload
    def relax(self, atoms: Sequence[Atoms], **options: Any) -> list[RelaxationResult]: ...

    def relax(
        self,
        atoms: Atoms | Sequence[Atoms],
        *,
        fmax_eV_per_A: float = 0.01,
        max_steps: int = 500,
        relax_cell: bool = True,
        fix_symmetry: bool = True,
        symprec_A: float | None = None,
        exp_cell_factor: float | None = None,
    ) -> RelaxationResult | list[RelaxationResult]:
        """Relax periodic structures with the UMA potential. The inputs are not modified.

        One structure returns a :class:`RelaxationResult`, a sequence returns a list of them in input order. Structures
        given together are relaxed at the same time with batched UMA calls, which is several times faster than one by
        one.

        - ``fmax_eV_per_A``: force tolerance on the atoms and the cell;
        - ``max_steps``: largest number of FIRE steps;
        - ``relax_cell``: relax the cell too (ASE's FrechetCellFilter);
        - ``fix_symmetry``: keep the space group (ASE's FixSymmetry), as for the training structures;
        - ``symprec_A``: symmetry tolerance in A. The default is 0.01, or 0.001 when symmetrizing at 0.01 moves an atom
          by more than 0.03 A;
        - ``exp_cell_factor``: scaling of the cell in the filter. The default, the number of atoms, divides the cell
          force by it. Use 1 for a cell criterion that does not depend on the cell size, e.g. for defects in supercells.
        """

        if fmax_eV_per_A <= 0.0 or max_steps < 1:
            raise ValueError("fmax must be positive and max_steps must be at least one")
        options = {
            "fmax_eV_per_A": fmax_eV_per_A,
            "max_steps": max_steps,
            "relax_cell": relax_cell,
            "fix_symmetry": fix_symmetry,
            "symprec_A": symprec_A,
            "exp_cell_factor": exp_cell_factor,
        }
        if isinstance(atoms, Atoms):
            check_structure(atoms)
            return _relax_structure(atoms, self.foundation.calculator(), **options)
        items = list(atoms)
        if not items:
            raise ValueError("at least one structure is required")
        for item in items:
            check_structure(item)
        return _relax_structures(
            items,
            self.foundation.evaluate,
            max_atoms=self.max_relax_atoms,
            max_structures=self.max_relax_structures,
            **options,
        )

    def dimensionality(self, structures: Atoms | Sequence[Atoms]) -> list[Dimensionality]:
        """The dimensionality of each structure's bonding network (:mod:`tips.dimensionality`), cached by geometry."""

        cache: dict[bytes, Dimensionality] = getattr(self, "_dimensionality_cache", None) or {}
        self._dimensionality_cache = cache
        items = [structures] if isinstance(structures, Atoms) else list(structures)
        keys = [
            b"|".join(
                (
                    np.asarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes(),
                    np.round(np.asarray(atoms.get_positions(), dtype=np.float64), 6).tobytes(),
                    np.round(np.asarray(atoms.get_cell(), dtype=np.float64), 6).tobytes(),
                )
            )
            for atoms in items
        ]
        missing: dict[bytes, Atoms] = {}
        for key, atoms in zip(keys, items, strict=True):
            if key not in cache and key not in missing:
                missing[key] = atoms
        if missing:
            cache.update(zip(missing, structure_dimensionalities(missing.values()), strict=True))
        return [cache[key] for key in keys]

    def instability(self, structures: Atoms | Sequence[Atoms] | FeatureBatch) -> np.ndarray:
        """Predicted probability that each structure is dynamically unstable at 0 K, ``[models, B]``.

        This is the gate of the anharmonic free energy at levels "pbe" and "r2scan". It was trained on the lowest
        harmonic frequency of the training structures (0 above -0.1 THz, 1 below -1 THz, negative meaning imaginary).
        NaN for a model without a gate. The features of the structures (:meth:`features`) are accepted as well."""

        features = structures if isinstance(structures, FeatureBatch) else self.features(structures)
        rows = []
        for model in self.models:
            with torch.no_grad():
                logit = api._encode(model, features, self.max_trunk_edges).instability_logit
            if logit is None:
                rows.append(np.full(len(features.atom_counts), np.nan))
            else:
                rows.append(torch.sigmoid(logit.double()).cpu().numpy())
        return np.stack(rows)

    def features(self, structures: Atoms | Sequence[Atoms]) -> FeatureBatch:
        """The model inputs of relaxed structures."""

        dtype = self.block_features_dtype
        return extract_features(
            self.foundation,
            [structures] if isinstance(structures, Atoms) else list(structures),
            self.feature_spec,
            device=self.device,
            max_atoms=self.max_foundation_atoms,
            layer_dtype=_environment_block_dtype() if dtype is None else dtype,
        )

    def _members_of(self, level: str) -> tuple[list[ThermoModel], list[Mapping[str, Any] | None]]:
        """The models that predict ``level`` and their bundle metadata (None where unknown)."""

        raise NotImplementedError

    def _predict_members(
        self,
        structures: Atoms | Sequence[Atoms],
        temperature_K: float | Sequence[float] | np.ndarray,
        pressure_GPa: float | Sequence[float] | np.ndarray,
        properties: Literal["all"] | PropertyName | Iterable[PropertyName],
        statistics: StatisticsName | int | None,
        level: LevelName,
        *,
        atomwise: bool,
        validity: bool,
        level_static: bool,
        melting: bool,
    ) -> _MemberPredictions:
        """Check the request of ``predict`` and evaluate every member of ``level`` on it."""

        if level_static and level == "experimental":
            raise ValueError("level_static separates the static energy at levels 'pbe' and 'r2scan' only")
        if melting and not validity:
            raise ValueError("melting adds ValidityFlags.above_melting: it needs validity=True")
        models, metadata = self._members_of(level)
        items = [structures] if isinstance(structures, Atoms) else list(structures)
        if not items:
            raise ValueError("at least one structure is required")
        temperatures = _as_grid(temperature_K, name="temperature_K", maximum=4000.0)
        pressures = _as_grid(pressure_GPa, name="pressure_GPa", maximum=40.0)
        requested = _normalize_properties(properties)
        statistics, level, mode = _query(statistics, level, models)

        features = self.features(items)
        atom_counts = features.atom_counts.numpy()
        electronic = features.static_energy_eV.double().cpu().numpy() / atom_counts
        fields, local, flags = [], [], []
        for model in models:
            outputs, atoms, member_flags = _model_outputs(
                model,
                features,
                temperatures,
                pressures,
                mode,
                atomwise=atomwise,
                max_atom_queries=self.max_atom_queries,
                max_trunk_edges=self.max_trunk_edges,
                level=level,
                validity=validity,
                level_static=level_static,
                melting=melting,
            )
            fields.append(_prediction_fields(outputs, requested, electronic))
            local.append(atoms)
            flags.append(member_flags)

        validity_flags = None
        if validity:
            unsupported = compound = None
            if mode == QUERY_MODE_EXPERIMENTAL:
                unsupported = [_unsupported_elements(record, features) for record in metadata]
                compound = [
                    outside_compound_range(
                        model, features.atomic_numbers, features.node_ptr, features.edge_index, features.edge_vectors_A
                    )
                    for model in models
                ]
                unsupported = None if any(value is None for value in unsupported) else unsupported
                compound = None if any(value is None for value in compound) else [value.numpy() for value in compound]
            melting_K = self.zero_pressure_melting_temperature(features) if melting else None
            validity_flags = _validity_flags(
                flags, self.dimensionality(items), temperatures, melting_K, unsupported, compound
            )
        return _MemberPredictions(
            features=features,
            common={
                "temperature_K": temperatures,
                "pressure_GPa": pressures,
                "atom_counts": atom_counts,
                "electronic_energy_eV_per_atom": electronic,
                "statistics": statistics,
                "level": level,
                "validity": validity_flags,
            },
            fields=fields,
            atomwise=local,
            element_reference=[_element_reference(model, features, mode) for model in models],
        )


class ThermoPredictor(_StructurePredictor):
    """Predictor of one model, as returned by :func:`tips.load_model`.

    ``metadata`` is the bundle metadata of :func:`tips.checkpoint.load_model_bundle`. ``feature_spec`` names the UMA
    inputs (default: those that the model configuration implies).
    """

    def __init__(
        self,
        model: ThermoModel,
        foundation: FrozenFoundation,
        *,
        device: str | torch.device,
        metadata: dict,
        feature_spec: FeatureSpec | None = None,
    ) -> None:
        self.model = model
        self.models = [model]
        self.foundation = foundation
        self.device = torch.device(device)
        self.metadata = metadata
        self.feature_spec = feature_spec or FeatureSpec.for_model(model.config)
        self.feature_spec.check(model.config)

    def _members_of(self, level: str) -> tuple[list[ThermoModel], list[Mapping[str, Any] | None]]:
        return [self.model], [self.metadata]

    def predict(
        self,
        structures: Atoms | Sequence[Atoms],
        *,
        temperature_K: float | Sequence[float] | np.ndarray,
        pressure_GPa: float | Sequence[float] | np.ndarray = 0.0,
        properties: Literal["all"] | PropertyName | Iterable[PropertyName] = "gibbs_free_energy",
        statistics: StatisticsName | int | None = None,
        level: LevelName = DEFAULT_LEVEL,
        atomwise: bool = False,
        validity: bool = True,
        level_static: bool = False,
        melting: bool = False,
    ) -> ThermoPrediction:
        """Predict relaxed structures on a temperature-pressure grid.

        The arguments are those of :meth:`EnsemblePredictor.predict`. The levels "r2scan" and "experimental" need a
        bundle that holds them.
        """

        run = self._predict_members(
            structures, temperature_K, pressure_GPa, properties, statistics, level,
            atomwise=atomwise, validity=validity, level_static=level_static, melting=melting,
        )
        return ThermoPrediction(
            **run.common,
            **run.fields[0],
            atomwise=_atomwise_prediction(run.features, run.atomwise) if atomwise else None,
            element_reference_eV_per_atom=run.element_reference[0],
        )


class EnsemblePredictor(_StructurePredictor):
    """Predictor of an ensemble, as returned by :func:`tips.load_pretrained` and :func:`tips.load_ensemble`.

    All members share one UMA forward. ``calibrators`` (:func:`tips.uncertainty.load_calibrators`) give the intervals
    and ``risk_model`` the flag of dynamically stabilized phases. Both are optional. ``metadata["model_version"]`` is
    the release of a packaged model.
    """

    def __init__(
        self,
        models: Sequence[ThermoModel],
        foundation: FrozenFoundation,
        *,
        device: str | torch.device,
        metadata: dict | None = None,
        feature_spec: FeatureSpec | None = None,
        calibrators: Mapping[str, IntervalCalibrator] | None = None,
        risk_model: DSPRiskModel | None = None,
    ) -> None:
        self.models = list(models)
        if len(self.models) < 2:
            raise ValueError("an ensemble needs at least two models")
        self.foundation = foundation
        self.device = torch.device(device)
        self.metadata = dict(metadata or {})
        self.feature_spec = feature_spec or FeatureSpec.for_model(self.models[0].config)
        for model in self.models:
            self.feature_spec.check(model.config)
        self.calibrators = dict(calibrators or {})
        self.risk_model = risk_model
        # Levels with members of their own: how to load them, and the loaded models with their bundle metadata.
        self._level_layers: dict[str, tuple[ExperimentalLayer, BackendName | None]] = {}
        self._level_members: dict[str, tuple[list[ThermoModel], list[dict[str, Any]]]] = {}

    def _add_level_layer(self, level: str, layer: ExperimentalLayer, backend: BackendName | None) -> None:
        """Predict ``level`` with the members of ``layer``, loaded on the first request."""

        self._level_layers[level] = (layer, backend)
        self._level_members.pop(level, None)

    def _members_of(self, level: str) -> tuple[list[ThermoModel], list[Mapping[str, Any] | None]]:
        if level not in self._level_layers:
            metadata = self.metadata.get("member_metadata") or [None] * len(self.models)
            return self.models, list(metadata)
        if level not in self._level_members:
            layer, backend = self._level_layers[level]
            models, metadata = layer.load(self.device, backend)
            for model in models:
                self.feature_spec.check(model.config)
            expected = {_foundation_name(item) for item in self.metadata.get("member_metadata") or () if item}
            found = {_foundation_name(item) for item in metadata}
            if expected and found != expected:
                raise ValueError(f"the level {level!r} members use the foundation {found}, the ensemble {expected}")
            self._level_members[level] = (models, metadata)
        return self._level_members[level]

    def level_models(self, level: LevelName = DEFAULT_LEVEL) -> list[ThermoModel]:
        """The models that predict ``level``. The packaged models use ten of their own at level "experimental",
        loaded on the first call."""

        return self._members_of(level)[0]

    def risk(self, features: FeatureBatch) -> tuple[np.ndarray, np.ndarray] | None:
        """``(p_dsp, risk_flag)`` per structure (:class:`EnsemblePrediction`), or None without a risk model."""

        if self.risk_model is None:
            return None
        pooled = pooled_risk_features(
            features.foundation_embeddings.cpu().numpy(), features.atom_counts.numpy()
        )
        p_dsp = self.risk_model.p_dsp(pooled)
        return p_dsp, self.risk_model.flag(p_dsp)

    def predict(
        self,
        structures: Atoms | Sequence[Atoms],
        *,
        temperature_K: float | Sequence[float] | np.ndarray,
        pressure_GPa: float | Sequence[float] | np.ndarray = 0.0,
        properties: Literal["all"] | PropertyName | Iterable[PropertyName] = "gibbs_free_energy",
        statistics: StatisticsName | int | None = None,
        level: LevelName = DEFAULT_LEVEL,
        atomwise: bool = False,
        validity: bool = True,
        level_static: bool = False,
        melting: bool = False,
        finite_mean: bool = False,
    ) -> EnsemblePrediction:
        """Predict relaxed structures on a temperature-pressure grid.

        The inputs are used as they are: relax them first with :meth:`relax`. Every temperature is combined with every
        pressure, so the results have shape ``[B, nT, nP]``.

        - ``temperature_K``: one or more temperatures, 0 to 4000 K;
        - ``pressure_GPa``: one or more pressures, 0 to 40 GPa;
        - ``properties``: ``"all"``, or any of "gibbs_free_energy" (always included), "volume", "entropy",
          "heat_capacity_cp", "bulk_modulus" and "thermal_expansion";
        - ``statistics``: "quantum_harmonic" (default), "classical_harmonic", or with the learned anharmonic term
          "quantum" and "classical". The level "experimental" has "quantum" only, its default;
        - ``level``: level of theory, "pbe" (default), "r2scan" or "experimental" (loaded on the first request);
        - ``atomwise``: add per-atom shares of G, S and V;
        - ``validity``: add :class:`ValidityFlags`;
        - ``level_static``: at levels "pbe" and "r2scan", report the static energy of the level separately from the
          Gibbs residual;
        - ``melting``: add melting temperatures and the flag ``above_melting`` to the validity flags;
        - ``finite_mean``: take mean and spread over the members with a finite value.

        See :class:`EnsemblePrediction` for the results.
        """

        run = self._predict_members(
            structures, temperature_K, pressure_GPa, properties, statistics, level,
            atomwise=atomwise, validity=validity, level_static=level_static, melting=melting,
        )
        names = [field for field, value in run.fields[0].items() if value is not None]
        members = {field: np.stack([values[field] for values in run.fields]) for field in names}
        moments = {field: _member_statistics(value, finite_mean) for field, value in members.items()}
        mean = dict.fromkeys(run.fields[0]) | {field: value[0] for field, value in moments.items()}
        spread = {field: value[1] for field, value in moments.items()}
        finite_members = few_finite_members = None
        if finite_mean:
            finite_members = {field: value[2] for field, value in moments.items()}
            few_finite_members = {
                field: count < FINITE_MEMBER_FRACTION * len(run.fields) for field, count in finite_members.items()
            }
        reference = None
        if run.element_reference[0] is not None:
            members["element_reference_eV_per_atom"] = np.stack(run.element_reference)
            reference = members["element_reference_eV_per_atom"].mean(axis=0)
        p_dsp, risk_flag = self.risk(run.features) or (None, None)
        return EnsemblePrediction(
            **run.common,
            **mean,
            atomwise=_atomwise_prediction(run.features, run.atomwise, finite_mean) if atomwise else None,
            members=members,
            spread=spread,
            intervals=self._intervals(run, mean, spread, p_dsp, level_static),
            p_dsp=p_dsp,
            risk_flag=risk_flag,
            element_reference_eV_per_atom=reference,
            finite_members=finite_members,
            few_finite_members=few_finite_members,
        )

    def _intervals(
        self,
        run: _MemberPredictions,
        mean: Mapping[str, np.ndarray | None],
        spread: Mapping[str, np.ndarray],
        p_dsp: np.ndarray | None,
        level_static: bool,
    ) -> dict[str, dict[str, np.ndarray]]:
        """The calibrated bounds of every field with a calibrator."""

        if not self.calibrators:
            return {}
        level = run.common["level"]
        temperature, pressure = np.meshgrid(
            run.common["temperature_K"].astype(float), run.common["pressure_GPa"].astype(float), indexing="ij"
        )
        groups = None
        if any(c.teacher is not None for c in self.calibrators.values()):
            numbers = _numbers_per_structure(run.features)
            groups = np.asarray([teacher_group(n) for n in numbers], dtype=object)[:, None, None]
        intervals = {}
        for field in spread:
            if level_static and level == "r2scan" and field == "gibbs_residual_eV_per_atom":
                continue  # the calibrator of G includes the static energy, which this residual leaves out
            bounds = calibrated_interval(
                self.calibrators,
                run.common["statistics"],
                field,
                mean[field],
                spread[field],
                temperature_K=temperature[None],
                pressure_GPa=pressure[None],
                p_dsp=None if p_dsp is None else p_dsp[:, None, None],
                theory_level=level,
                teacher_group=groups,
            )
            if bounds is not None:
                intervals[field] = bounds
        return intervals


def _numbers_per_structure(features: FeatureBatch) -> list[np.ndarray]:
    """The atomic numbers of each structure."""

    return np.split(features.atomic_numbers.cpu().numpy(), features.node_ptr.cpu().numpy()[1:-1])


def _environment_block_dtype() -> torch.dtype | None:
    """The dtype named by TIPS_BLOCK_FEATURES_DTYPE ("float16" or "float32"), None when unset."""

    name = os.environ.get("TIPS_BLOCK_FEATURES_DTYPE")
    if not name:
        return None
    if name not in ("float16", "float32"):
        raise ValueError(f"TIPS_BLOCK_FEATURES_DTYPE must be float16 or float32, got {name!r}")
    return getattr(torch, name)


def _foundation_name(metadata: Mapping[str, Any]) -> tuple[str, str]:
    """The model and task names of the foundation in a bundle's metadata."""

    spec = metadata.get("foundation", {})
    return str(spec.get("model_name", "uma-s-1p1")), str(spec.get("task_name", "omat"))
