"""CachedResponseProvider: the query labels of one structure for training and evaluation batches."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import (
    POLYMORPH_MD_PARTNER,
    POLYMORPH_QHA_ANCHOR,
    POLYMORPH_QHA_PARTNER,
    CachedQHAPrimitives,
)

from .archive import QHAData
from .fixed_targets import (
    _canonical_query_spec,
    _fixed_cache_arrays,
    _fixed_query_coordinates,
    _primitive_digest,
    _read_fixed_target_cache,
    _validate_fixed_cache_arrays,
    _write_fixed_target_cache,
    fixed_target_cache_path,
    fixed_target_digest,
)
from .md_tables import (
    POLYMORPH_KEY_STRIDE,
    QHA_POLYMORPH_SLOT_OFFSET,
    _load_md_anharmonic_targets,
    _load_md_pairs,
    _load_md_row_weights,
    _load_md_states,
    _load_polymorph_pair_weights,
    _load_polymorph_pairs,
    _load_qha_pair_table,
)
from .polymorph_queries import PolymorphQueries
from .precomputed import (
    PRECOMPUTED_QUERY_ARRAYS,
    PRECOMPUTED_QUERY_FORMAT_VERSION,
    material_hash,
    read_precomputed_epoch,
)
from .queries import (
    Queries,
    append_md_pair_queries,
    append_md_state_queries,
    empty_queries,
    md_state_log_theta_eff,
)
from .response import (
    ResponseQueries,
    _prepare_response,
    _PreparedResponse,
    derive_response_queries,
    outside_volume_window,
    volume_window_bounds,
)
from .settings import (
    DEFAULT_MAX_RESAMPLE_ATTEMPTS,
    LABEL_SETTINGS,
    MELTING_MIN_CAP_K,
    MELTING_PRESSURE_RULE,
    QUERY_MODE_CLASSICAL,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_QUANTUM,
    TRAIN_PRESSURE_RANGE_GPA,
    central_fit_specification,
    label_qc_specification,
)
from .training_queries import TrainingQueries, _add
from .vinet import label_nodes


class CachedResponseProvider(TrainingQueries, PolymorphQueries):
    """Labels of the training draws, or of the fixed evaluation grids, from the cached QHA surfaces and MD tables.

    A training draw holds, in this order, quantum queries at random states, classical-harmonic ones at the first of
    these states, MD states and MD pressure pairs. Each option below belongs to one of these groups, and the options of
    a group with a count of zero have no effect.
    """

    def __init__(
        self,
        *,
        train_queries_per_material: int = 1,
        base_seed: int = 42,
        max_resample_attempts: int = DEFAULT_MAX_RESAMPLE_ATTEMPTS,
        classical_queries_per_material: int = 0,
        qha_temperature_melting_factor: float = 0.0,
        qha_temperature_melting_taper: float = 0.0,
        melting_points: Mapping[str, float] | None = None,
        precomputed_root: str | os.PathLike[str] | None = None,
        fixed_cache_root: str | os.PathLike[str] | None = None,
        lazy_fixed_splits: Sequence[str] = ("test",),
        overwrite_fixed_targets: bool = False,
        mask_fixed_targets: bool = False,
        md_states_path: str | os.PathLike[str] | None = None,
        md_states_per_material: int = 0,
        md_pairs_path: str | os.PathLike[str] | None = None,
        md_pairs_per_material: int = 0,
        md_min_theta_eff_K: float = 0.0,
        md_weight_materials: Iterable[str] | None = None,
        md_weight_factor: int = 1,
        md_label_weight_column: str | None = None,
        md_anharmonic_target_path: str | os.PathLike[str] | None = None,
        md_polymorph_pairs_path: str | os.PathLike[str] | None = None,
        md_polymorph_states_per_pair: int = 0,
        qha_pair_table_path: str | os.PathLike[str] | None = None,
        qha_pair_states: int = 0,
        qha_pair_min_temperature_K: float = 100.0,
        qha_pair_max_temperature_K: float = 2000.0,
        qha_pair_max_pressure_GPa: float = TRAIN_PRESSURE_RANGE_GPA[1],
        qha_pair_zero_pressure_fraction: float = 0.0,
    ) -> None:
        self._check_options({name: value for name, value in locals().items() if name != "self"})
        self.train_queries_per_material = int(train_queries_per_material)
        self.base_seed = int(base_seed)
        self.max_resample_attempts = int(max_resample_attempts)
        self.classical_queries_per_material = int(classical_queries_per_material)
        # With a factor > 0, temperatures reach only factor x T_m(P), and at least MELTING_MIN_CAP_K. T_m(P) scales the
        # entry of melting_points with pressure, and materials without one keep the full range. With a taper w > 0,
        # the density falls linearly to zero over w x T_m(P) above that cap.
        self.qha_temperature_melting_factor = float(qha_temperature_melting_factor)
        self.qha_temperature_melting_taper = float(qha_temperature_melting_taper)
        self._melting_points = dict(melting_points or {})
        self.precomputed_root = None if precomputed_root is None else Path(precomputed_root)
        self._precomputed_epochs: dict[int, Queries | None] = {}
        self._precomputed_verified = False

        self.fixed_cache_root = None if fixed_cache_root is None else Path(fixed_cache_root)
        self.lazy_fixed_splits = frozenset(lazy_fixed_splits)
        self.overwrite_fixed_targets = bool(overwrite_fixed_targets)
        # Invalidate the fixed labels whose equilibrium volume lies outside the volume grid, as in training queries.
        self.mask_fixed_targets = bool(mask_fixed_targets)

        def load(count: int, path: Any, loader: Callable[..., Any], *arguments: Any) -> Any:
            """The table at ``path``, or None if no queries are drawn from it."""

            return loader(path, *arguments) if path is not None and count > 0 else None

        def load_weights(rows: Any, path: Any, loader: Callable[..., Any]) -> Any:
            return loader(path, md_label_weight_column) if rows is not None and md_label_weight_column else None

        self.md_states_per_material = int(md_states_per_material)
        self._md_states = load(self.md_states_per_material, md_states_path, _load_md_states)
        self.md_pairs_per_material = int(md_pairs_per_material)
        self._md_pairs = load(self.md_pairs_per_material, md_pairs_path, _load_md_pairs)
        # A material with an MD state below this implied phonon temperature loses all MD state queries, because an
        # error of the static reference shifts all its states. Its pressure pairs do not depend on the reference.
        self.md_min_theta_eff_K = float(md_min_theta_eff_K)
        # These materials draw md_weight_factor times more MD states and pairs.
        self.md_weight_factor = int(md_weight_factor)
        self.md_weight_materials = frozenset(md_weight_materials or ())
        # Targets F_MD - F_classical-QHA (eV/atom) of the MD states, for TrainingConfig.md_anharmonic_target_weight.
        self.md_anharmonic_target_path = None if md_anharmonic_target_path is None else str(md_anharmonic_target_path)
        self._md_anharmonic_targets = load(
            int(self._md_states is not None), md_anharmonic_target_path, _load_md_anharmonic_targets, md_states_path
        )

        # Queries at states shared with the same-formula partner that the sampler draws (tips.training
        # PolymorphPairSampler): MD states, or quantum states labeled by each material's own QHA surfaces.
        self.md_polymorph_states_per_pair = int(md_polymorph_states_per_pair)
        self._polymorph_pairs = load(
            self.md_polymorph_states_per_pair, md_polymorph_pairs_path, _load_polymorph_pairs
        )
        self.qha_pair_states = int(qha_pair_states)
        self.qha_pair_min_temperature_K = float(qha_pair_min_temperature_K)
        self.qha_pair_max_temperature_K = float(qha_pair_max_temperature_K)
        self.qha_pair_max_pressure_GPa = float(qha_pair_max_pressure_GPa)
        self.qha_pair_zero_pressure_fraction = float(qha_pair_zero_pressure_fraction)
        self._qha_pair_table = load(self.qha_pair_states, qha_pair_table_path, _load_qha_pair_table)

        # Row weights in [0, 1] of the MD tables: a drawn row is kept with the probability of its weight. Without
        # md_label_weight_column every row has weight 1.
        self._md_state_weights = load_weights(self._md_states, md_states_path, _load_md_row_weights)
        self._md_pair_weights = load_weights(self._md_pairs, md_pairs_path, _load_md_row_weights)
        self._polymorph_pair_weights = load_weights(
            self._polymorph_pairs, md_polymorph_pairs_path, _load_polymorph_pair_weights
        )

        # Shared between the loader's worker processes.
        self._epoch = mp.Value("q", 0)
        self._retry_count = mp.Value("q", 0)
        self._exhausted_count = mp.Value("q", 0)
        self._static_reference_failure_count = mp.Value("q", 0)
        self._fixed_cache_hit_count = mp.Value("q", 0)
        self._fixed_cache_write_count = mp.Value("q", 0)
        self._window_rejection_count = mp.Value("q", 0)
        self._md_theta_rejection_count = mp.Value("q", 0)

    @staticmethod
    def _check_options(options: Mapping[str, Any]) -> None:
        """Raise ValueError for an option outside its range."""

        at_least = {
            "train_queries_per_material": 1,
            "max_resample_attempts": 1,
            "md_weight_factor": 1,
            "classical_queries_per_material": 0,
            "md_pairs_per_material": 0,
            "md_states_per_material": 0,
            "md_min_theta_eff_K": 0,
            "qha_temperature_melting_factor": 0,
            "qha_temperature_melting_taper": 0,
        }
        for name, low in at_least.items():
            if not low <= options[name] < math.inf:
                raise ValueError(f"{name} must be finite and at least {low}.")
        for name, low, high in (
            ("qha_pair_zero_pressure_fraction", 0.0, 1.0),
            ("md_polymorph_states_per_pair", 0, QHA_POLYMORPH_SLOT_OFFSET),
            ("qha_pair_states", 0, POLYMORPH_KEY_STRIDE - QHA_POLYMORPH_SLOT_OFFSET),
            ("qha_pair_min_temperature_K", 5.0, options["qha_pair_max_temperature_K"]),
            ("qha_pair_max_temperature_K", 5.0, 4000.0),
        ):
            if not low <= options[name] <= high:
                raise ValueError(f"{name} must lie in [{low}, {high}].")
        if not 0.0 < options["qha_pair_max_pressure_GPa"] <= TRAIN_PRESSURE_RANGE_GPA[1]:
            raise ValueError(f"qha_pair_max_pressure_GPa must lie in (0, {TRAIN_PRESSURE_RANGE_GPA[1]}].")
        unknown = sorted(set(options["lazy_fixed_splits"]).difference({"validation", "test"}))
        if unknown:
            raise ValueError(f"lazy_fixed_splits has unsupported splits: {unknown}.")
        if options["qha_temperature_melting_factor"] > 0.0 and options["melting_points"] is None:
            raise ValueError("qha_temperature_melting_factor needs melting_points.")

    def _generator(self, *keys: int) -> np.random.Generator:
        """Random generator of the seed, the epoch and ``keys`` (indices of the draw and a number per stream)."""

        entropy = [self.base_seed, self._epoch.value, *(int(key) for key in keys)]
        return np.random.default_rng(np.random.SeedSequence(entropy))

    def set_epoch(self, epoch: int) -> None:
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)

    def _source_qha(self, primitives: CachedQHAPrimitives) -> QHAData:
        """The volume nodes that label a material."""

        return label_nodes(QHAData.from_cached_primitives(primitives))

    def _prepared_response(
        self, qha: QHAData, reference_energy_eV_per_atom: float
    ) -> _PreparedResponse | None:
        """The reference fit of a material, or None if it fails."""

        try:
            return _prepare_response(qha, reference_energy_eV_per_atom)
        except (ValueError, FloatingPointError, OverflowError):
            return None

    def _labels(
        self,
        qha: QHAData,
        temperatures_K: npt.NDArray[np.float64],
        pressures_GPa: npt.NDArray[np.float64],
        reference_energy_eV_per_atom: float,
        _prepared: _PreparedResponse | None = None,
    ) -> ResponseQueries:
        """Labels whose equilibrium volume lies on the volume grid. The other queries are invalid."""

        response = derive_response_queries(
            qha,
            temperatures_K,
            pressures_GPa,
            reference_energy_eV_per_atom=reference_energy_eV_per_atom,
            masked_outside=volume_window_bounds(qha),
            _prepared=_prepared,
        )
        outside = outside_volume_window(qha, response.volume_A3_per_atom) & response.valid[:, 1]
        if not bool(outside.any()):
            return response
        _add(self._window_rejection_count, int(outside.sum()))
        valid = response.valid.copy()
        valid[outside] = False
        return replace(response, valid=valid)

    def _md_states_of(
        self, material_id: str, reference_energy_eV_per_atom: float
    ) -> npt.NDArray[np.float64] | None:
        """MD states of a material, or None if it has none or fails md_min_theta_eff_K."""

        states = self._md_states.get(material_id) if self._md_states is not None else None
        if states is None or self._passes_theta_qc(material_id, reference_energy_eV_per_atom):
            return states
        _add(self._md_theta_rejection_count, 1)
        return None

    def _passes_theta_qc(self, material_id: str, reference_energy_eV_per_atom: float) -> bool:
        """Whether all MD states of a material pass md_min_theta_eff_K."""

        states = self._md_states.get(material_id) if self._md_states is not None else None
        if states is None or self.md_min_theta_eff_K <= 0.0:
            return True
        log_theta = md_state_log_theta_eff(states, reference_energy_eV_per_atom)
        return bool(np.all(log_theta >= math.log(self.md_min_theta_eff_K)))

    def _anharmonic_target_rows(
        self, material_id: str, states: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64] | None:
        if self._md_anharmonic_targets is None or states is None:
            return None
        targets = self._md_anharmonic_targets.get(material_id)
        if targets is None or len(targets) != len(states):
            raise ValueError(f"Anharmonic targets are not aligned with the MD states of {material_id!r}.")
        return targets

    def _with_md_queries(
        self,
        result: Queries,
        modes: list[npt.NDArray[np.int64]],
        *,
        material_id: str,
        sample_index: int,
        draw_index: int,
        reference_energy_eV_per_atom: float,
    ) -> Queries:
        """``result`` with the MD states and pressure pairs of the draw. ``modes`` are the modes of its queries."""

        rng = self._generator(sample_index, draw_index, 7)
        before = result["query_temperature_K"].shape[0]
        factor = self.md_weight_factor if material_id in self.md_weight_materials else 1

        def weights(table: dict[str, npt.NDArray[np.float64]] | None) -> npt.NDArray[np.float64] | None:
            return None if table is None else table.get(material_id, np.zeros(0, dtype=np.float64))

        if self._md_states is not None:
            states = self._md_states_of(material_id, reference_energy_eV_per_atom)
            result = append_md_state_queries(
                result,
                states,
                self.md_states_per_material * factor,
                reference_energy_eV_per_atom,
                rng,
                replace=factor > 1,
                weights=weights(self._md_state_weights),
                anharmonic_targets=self._anharmonic_target_rows(material_id, states),
            )
        if self._md_pairs is not None:
            result = append_md_pair_queries(
                result,
                self._md_pairs.get(material_id),
                self.md_pairs_per_material * factor,
                rng,
                replace=factor > 1,
                weights=weights(self._md_pair_weights),
            )
        added = np.full(result["query_temperature_K"].shape[0] - before, QUERY_MODE_CLASSICAL_PHYSICAL)
        result["query_mode"] = np.concatenate([*modes, added]).astype(np.int64)
        return result

    def training_query_settings(self, query_spec: Mapping[str, Any]) -> dict[str, Any]:
        """Settings and label rules that determine the QHA training queries of an epoch, sample and draw index."""

        settings = {
            "format_version": PRECOMPUTED_QUERY_FORMAT_VERSION,
            "base_seed": self.base_seed,
            "train_queries_per_material": self.train_queries_per_material,
            "max_resample_attempts": self.max_resample_attempts,
            "zero_point": "include",
            "classical_queries_per_material": self.classical_queries_per_material,
            "query_spec": _canonical_query_spec(dict(query_spec)),
            **LABEL_SETTINGS,
            "central_fit": central_fit_specification(),
            "label_qc_rules": label_qc_specification(),
        }
        if self.qha_temperature_melting_factor > 0.0:
            settings["qha_temperature_melting_factor"] = self.qha_temperature_melting_factor
            settings["qha_temperature_melting_taper"] = self.qha_temperature_melting_taper
            settings["qha_temperature_melting_min_K"] = MELTING_MIN_CAP_K
            settings["qha_temperature_melting_rule"] = MELTING_PRESSURE_RULE
            settings["qha_temperature_melting_points"] = len(self._melting_points)
        return settings

    def _counters(self) -> tuple[Any, ...]:
        return (
            self._retry_count,
            self._exhausted_count,
            self._static_reference_failure_count,
            self._window_rejection_count,
        )

    def _precomputed_queries(
        self,
        *,
        material_id: str,
        sample_index: int,
        draw_index: int,
        query_spec: Mapping[str, Any],
    ) -> tuple[Queries, int] | None:
        """The stored queries of this draw, or None if the table lacks it."""

        if self.precomputed_root is None:
            return None
        if not self._precomputed_verified:
            with (self.precomputed_root / "manifest.json").open(encoding="utf-8") as handle:
                stored = json.load(handle).get("settings")
            expected = json.loads(json.dumps(self.training_query_settings(query_spec)))
            if stored != expected:
                raise ValueError(
                    f"Precomputed queries in {self.precomputed_root} were made with other settings."
                )
            self._precomputed_verified = True
        epoch = int(self._epoch.value)
        if epoch not in self._precomputed_epochs:
            self._precomputed_epochs[epoch] = read_precomputed_epoch(self.precomputed_root, epoch)
        table = self._precomputed_epochs[epoch]
        position = int(draw_index)
        if table is None or not 0 <= position < table["quantum"].shape[0]:
            return None
        quantum = int(table["quantum"][position])
        if (
            quantum < 0
            or int(table["sample_index"][position]) != int(sample_index)
            or int(table["material_hash"][position]) != material_hash(material_id)
        ):
            return None
        start, stop = (int(value) for value in table["offsets"][position : position + 2])
        result = {name: np.array(table[name][start:stop]) for name in PRECOMPUTED_QUERY_ARRAYS}
        for counter, increment in zip(self._counters(), table["counters"][position], strict=True):
            if increment:
                _add(counter, int(increment))
        return result, quantum

    def diagnostics(self) -> dict[str, int]:
        """Counters of retried, failed and masked queries, summed over the worker processes."""

        counters = {
            "retry_count": self._retry_count,
            "exhausted_query_count": self._exhausted_count,
            "static_reference_failure_count": self._static_reference_failure_count,
            "fixed_cache_hit_count": self._fixed_cache_hit_count,
            "fixed_cache_write_count": self._fixed_cache_write_count,
            "window_rejection_count": self._window_rejection_count,
        }
        if self.md_min_theta_eff_K > 0.0:
            counters["md_theta_rejection_count"] = self._md_theta_rejection_count
        return {name: int(counter.value) for name, counter in counters.items()}

    def _fixed_queries(
        self,
        primitives: CachedQHAPrimitives,
        qha: QHAData,
        *,
        material_id: str,
        query_kind: str,
        query_spec: Mapping[str, Any],
    ) -> Mapping[str, npt.NDArray[Any]]:
        """Labels of a fixed grid, read from the cache or computed and stored."""

        if self.fixed_cache_root is None:
            raise ValueError("Fixed evaluation targets require fixed_cache_root on CachedResponseProvider.")
        grid = {"material_id": material_id, "query_kind": query_kind, "query_spec": query_spec}
        primitive_digest = _primitive_digest(primitives)
        cache_path = fixed_target_cache_path(self.fixed_cache_root, **grid)
        if cache_path.is_file() and not self.overwrite_fixed_targets:
            result = _read_fixed_target_cache(cache_path, primitive_digest=primitive_digest, **grid)
            _add(self._fixed_cache_hit_count, 1)
            return result
        if query_kind not in self.lazy_fixed_splits and not self.overwrite_fixed_targets:
            raise FileNotFoundError(
                f"Fixed targets are not cached for {material_id!r} ({query_kind}); "
                "run tips.fit.cache.cache_fixed_targets first."
            )

        temperatures, pressures = _fixed_query_coordinates(query_spec)
        response = derive_response_queries(
            qha,
            temperatures,
            pressures,
            reference_energy_eV_per_atom=primitives.reference_energy_eV_per_atom,
        )
        arrays = _fixed_cache_arrays(
            response,
            material_id=material_id,
            query_kind=query_kind,
            query_digest=fixed_target_digest(query_kind, query_spec),
            primitive_digest=primitive_digest,
        )
        result = _validate_fixed_cache_arrays(arrays, primitive_digest=primitive_digest, **grid)
        _write_fixed_target_cache(cache_path, arrays)
        _add(self._fixed_cache_write_count, 1)
        return result

    def __call__(
        self,
        primitives: CachedQHAPrimitives,
        *,
        material_id: str,
        sample_index: int,
        draw_index: int,
        query_kind: str,
        query_spec: Mapping[str, Any],
        polymorph: tuple[str, int] | None = None,
    ) -> Mapping[str, npt.NDArray[Any]]:
        """Queries and labels of one draw.

        ``polymorph = (partner id, role)`` marks one side of a pair of materials (POLYMORPH_MD_ANCHOR and the other
        roles of tips.data), which gets only the states that it shares with the partner.
        """

        if polymorph is not None:
            partner_id, role = polymorph
            side = {"draw_index": draw_index, "role": int(role in (POLYMORPH_MD_PARTNER, POLYMORPH_QHA_PARTNER))}
            if role in (POLYMORPH_QHA_ANCHOR, POLYMORPH_QHA_PARTNER):
                return self._qha_pair_queries(primitives, **side)
            return self._md_pair_queries(primitives, material_id=material_id, partner_id=str(partner_id), **side)
        draw = {"material_id": material_id, "sample_index": sample_index, "draw_index": draw_index}
        reference = primitives.reference_energy_eV_per_atom
        if np.asarray(primitives.temperatures_K).size == 0:  # MD labels only
            result = empty_queries()
            if query_kind != "train":
                del result["query_generation_failed"]
                return result
            return self._with_md_queries(result, [], reference_energy_eV_per_atom=reference, **draw)
        if query_kind == "train":
            stored = self._precomputed_queries(query_spec=query_spec, **draw)
            if stored is None:
                stored = self.qha_training_queries(primitives, query_spec=query_spec, **draw)
            result, quantum = stored
            classical = result["query_temperature_K"].shape[0] - quantum
            modes = [np.full(quantum, QUERY_MODE_QUANTUM), np.full(classical, QUERY_MODE_CLASSICAL)]
            return self._with_md_queries(result, modes, reference_energy_eV_per_atom=reference, **draw)
        if query_kind not in {"validation", "test"}:
            raise ValueError(f"Unsupported query kind: {query_kind!r}")
        qha = self._source_qha(primitives)
        result = self._fixed_queries(
            primitives, qha, material_id=material_id, query_kind=query_kind, query_spec=query_spec
        )
        if self.mask_fixed_targets:
            valid = np.array(result["target_valid"], dtype=np.bool_, copy=True)
            valid[outside_volume_window(qha, np.asarray(result["targets"])[:, 1]) & valid[:, 1]] = False
            result = {**result, "target_valid": valid}
        return result
