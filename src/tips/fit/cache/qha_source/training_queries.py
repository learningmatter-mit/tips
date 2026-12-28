"""Quantum and classical QHA training queries of a draw (a mixin of CachedResponseProvider)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import CachedQHAPrimitives

from .archive import QHAData
from .melting import MELTING_TAPER_PROPOSALS, melting_pressure_scaling
from .queries import Queries, append_queries
from .response import (
    ResponseQueries,
    _empty_response_queries,
    _PreparedResponse,
    concatenate_responses,
)
from .settings import MELTING_MIN_CAP_K, TRAIN_PRESSURE_RANGE_GPA


def _add(counter: Any, increment: int) -> None:
    """Add to a counter shared between processes."""

    with counter.get_lock():
        counter.value += increment


def _pressure_range(query_spec: Mapping[str, Any]) -> npt.NDArray[np.float64]:
    return np.asarray(query_spec.get("pressure_range_GPa", TRAIN_PRESSURE_RANGE_GPA), dtype=np.float64)


class TrainingQueries:
    def qha_training_queries(
        self,
        primitives: CachedQHAPrimitives,
        *,
        sample_index: int,
        draw_index: int,
        query_spec: Mapping[str, Any],
        material_id: str | None = None,
    ) -> tuple[Queries, int]:
        """Quantum queries followed by classical ones at the same states, and the number of quantum queries.

        ``material_id`` is needed for the melting estimate.
        """

        qha = self._source_qha(primitives)
        reference = primitives.reference_energy_eV_per_atom
        prepared = self._prepared_response(qha, reference)
        response, exhausted = self._training_queries(
            qha,
            prepared,
            reference_energy_eV_per_atom=reference,
            melting_point_K=self._melting_points.get(str(material_id), math.nan),
            sample_index=sample_index,
            draw_index=draw_index,
            query_spec=query_spec,
        )
        result = self._result(response)
        result["query_generation_failed"] = exhausted
        quantum = int(result["query_temperature_K"].shape[0])
        if self.classical_queries_per_material:
            result = self._append_classical_queries(result, qha, reference)
        return result, quantum

    def _append_classical_queries(
        self, result: Queries, qha: QHAData, reference_energy_eV_per_atom: float
    ) -> Queries:
        """Append classical-harmonic queries at the first classical_queries_per_material quantum states."""

        count = min(self.classical_queries_per_material, result["query_temperature_K"].shape[0])
        temperatures = result["query_temperature_K"][:count].astype(np.float64)
        pressures = result["query_pressure_GPa"][:count].astype(np.float64)
        try:
            response = self._labels(
                qha.classical_harmonic(), temperatures, pressures, reference_energy_eV_per_atom
            )
        except (ValueError, FloatingPointError, OverflowError):
            response = _empty_response_queries(temperatures, pressures)
        return append_queries(result, temperatures, pressures, response.stacked(), response.valid)

    @staticmethod
    def _result(response: ResponseQueries) -> Queries:
        return {
            "query_temperature_K": response.temperature_K.astype(np.float32, copy=False),
            "query_pressure_GPa": response.pressure_GPa.astype(np.float32, copy=False),
            "targets": response.stacked(),
            "target_valid": response.valid,
        }

    def _state_sampler(
        self,
        temperatures_K: npt.NDArray[np.float64],
        scaling: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
        *,
        sample_index: int,
        draw_index: int,
        query_spec: Mapping[str, Any],
        melting_point_K: float = math.nan,
    ) -> Callable[[], tuple[int, float]]:
        """A function that draws the next (native temperature index, pressure) of the quantum queries.

        With ``scaling`` (:func:`melting_pressure_scaling`), the temperature is capped at
        ``qha_temperature_melting_factor x T_m(P)``. Without it, it is uniform on the interior of the grid.
        """

        pressure_range = _pressure_range(query_spec)
        if pressure_range.shape != (2,) or not pressure_range[0] < pressure_range[1]:
            raise ValueError("Training pressure range must contain two increasing values.")
        rng = self._generator(sample_index, draw_index)
        count = int(np.asarray(temperatures_K).size)

        def sample_pressure() -> float:
            return float(rng.uniform(pressure_range[0], pressure_range[1]))

        def sample_state() -> tuple[int, float]:
            temperature_index = int(rng.integers(1, count - 1))
            return temperature_index, sample_pressure()

        if scaling is None:
            return sample_state
        interior = np.asarray(temperatures_K)[1:-1]
        taper = self.qha_temperature_melting_taper

        def sample_melting_state() -> tuple[int, float]:
            pressure = sample_pressure()
            melting = melting_point_K * float(np.interp(pressure, *scaling))
            cap = max(self.qha_temperature_melting_factor * melting, MELTING_MIN_CAP_K)
            if taper > 0.0:
                width = taper * melting
                for _ in range(MELTING_TAPER_PROPOSALS):
                    proposal = int(rng.integers(0, interior.size))
                    excess = float(interior[proposal]) - cap
                    if excess <= 0.0 or rng.random() < 1.0 - excess / width:
                        return proposal + 1, pressure
            allowed = min(max(int(np.searchsorted(interior, cap, side="right")), 1), interior.size)
            return int(rng.integers(0, allowed)) + 1, pressure

        return sample_melting_state

    def _training_queries(
        self,
        qha: QHAData,
        prepared: _PreparedResponse | None,
        *,
        sample_index: int,
        draw_index: int,
        query_spec: Mapping[str, Any],
        reference_energy_eV_per_atom: float,
        melting_point_K: float,
    ) -> tuple[ResponseQueries, npt.NDArray[np.bool_]]:
        """The quantum queries of a draw, and whether each ran out of attempts without a Gibbs label.

        ``prepared`` is None if the reference fit failed.
        """

        if qha.temperatures_K.size < 3:
            raise RuntimeError("Training response queries require three native temperatures.")
        scaling = None
        if self.qha_temperature_melting_factor > 0.0 and math.isfinite(melting_point_K):
            scaling = melting_pressure_scaling(qha)
        next_state = self._state_sampler(
            qha.temperatures_K,
            scaling,
            sample_index=sample_index,
            draw_index=draw_index,
            query_spec=query_spec,
            melting_point_K=melting_point_K,
        )
        count = self.train_queries_per_material
        if prepared is None:
            sampled = [next_state() for _ in range(count)]
            _add(self._static_reference_failure_count, 1)
            _add(self._exhausted_count, count)
            response = _empty_response_queries(
                np.asarray([qha.temperatures_K[index] for index, _ in sampled], dtype=np.float64),
                np.asarray([pressure for _, pressure in sampled], dtype=np.float64),
            )
            return response, np.ones(count, dtype=np.bool_)

        accepted: list[ResponseQueries] = []
        retry_count = 0
        for _ in range(count):
            best: ResponseQueries | None = None
            for attempt in range(self.max_resample_attempts):
                index, pressure = next_state()
                response = self._labels(
                    qha,
                    np.asarray([qha.temperatures_K[index]], dtype=np.float64),
                    np.asarray([pressure], dtype=np.float64),
                    reference_energy_eV_per_atom,
                    _prepared=prepared,
                )
                if response.valid[0, 0]:
                    best = response
                    break
                if best is None or np.count_nonzero(response.valid[0]) > np.count_nonzero(best.valid[0]):
                    best = response
                if attempt + 1 < self.max_resample_attempts:
                    retry_count += 1
            accepted.append(best)
        exhausted = np.asarray([not item.valid[0, 0] for item in accepted], dtype=np.bool_)
        _add(self._retry_count, retry_count)
        _add(self._exhausted_count, int(np.count_nonzero(exhausted)))
        return concatenate_responses(accepted), exhausted
