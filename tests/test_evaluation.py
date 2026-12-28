from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from tips.data import CACHE_LABEL_FIELDS
from tips.evaluation import (
    EVALUATION_FIELDS,
    FIELD_UNITS,
    TOTAL_GIBBS_FIELD,
    ErrorSums,
    EvaluationAccumulator,
    PredictionWriter,
    _budgeted_query_ranges,
    render_report,
)


def test_error_sums_tracks_prediction_and_target_coverage() -> None:
    sums = ErrorSums()
    sums.add(
        np.asarray([2.0, np.nan, 9.0, 4.0]),
        np.asarray([1.0, 2.0, np.nan, 1.0]),
        np.asarray([True, True, True, False]),
        scale=2.0,
    )
    metrics = sums.metrics()
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(2.0)
    assert metrics["prediction_coverage"] == pytest.approx(0.5)
    assert metrics["target_coverage"] == pytest.approx(0.5)
    assert metrics["total_count"] == 4


def _add_material(
    accumulator: EvaluationAccumulator,
    material_id: str,
    representative_id: str,
    scaled_error: float,
    **overrides: object,
) -> None:
    """Two queries whose predictions are off by ``scaled_error`` in the reported units."""

    arguments = {
        "melting_point_K": 250.0,
        "static_energy_eV_per_atom": -1.5,
        "qha_reference_energy_eV_per_atom": -1.5,
        "temperature_K": np.asarray([100.0, 300.0]),
        "pressure_GPa": np.asarray([0.0, 5.0]),
        "predictions": {name: np.full(2, scaled_error / FIELD_UNITS[name][1]) for name in CACHE_LABEL_FIELDS},
        "targets": np.zeros((2, len(CACHE_LABEL_FIELDS))),
        "target_valid": np.ones((2, len(CACHE_LABEL_FIELDS)), dtype=np.bool_),
    }
    accumulator.add_material(material_id=material_id, representative_id=representative_id, **(arguments | overrides))


def test_accumulator_reports_micro_material_cluster_and_slices() -> None:
    accumulator = EvaluationAccumulator()
    _add_material(accumulator, "a", "cluster-1", 1.0)
    _add_material(accumulator, "b", "cluster-1", 3.0)
    _add_material(accumulator, "c", "cluster-2", 10.0)
    metrics = accumulator.metrics()

    for name in EVALUATION_FIELDS:
        field = metrics["fields"][name]
        assert field["micro"]["mae"] == pytest.approx(14.0 / 3.0, abs=5.0e-5)
        assert field["macro_material"]["mae"] == pytest.approx(14.0 / 3.0, abs=5.0e-5)
        assert field["macro_material"]["rmse"] == pytest.approx(
            math.sqrt(110.0 / 3.0), abs=5.0e-5
        )
        assert field["macro_cluster"]["mae"] == pytest.approx(6.0, abs=5.0e-5)
        assert field["micro"]["prediction_coverage"] == 1.0
        assert metrics["slices"]["temperature_K"]["100"][name]["mae"] == pytest.approx(
            14.0 / 3.0, abs=5.0e-5
        )
        assert metrics["slices"]["below_melting_temperature"][name]["predicted_count"] == 3
    assert metrics["material_count"] == 3
    assert metrics["cluster_count"] == 2
    assert len(accumulator.material_rows()) == 3 * len(EVALUATION_FIELDS)
    assert len(accumulator.cluster_rows()) == 2 * len(EVALUATION_FIELDS)


def test_accumulator_uses_independent_field_masks() -> None:
    valid = np.zeros((2, len(CACHE_LABEL_FIELDS)), dtype=np.bool_)
    valid[:, 0] = True
    valid[0, 1] = True
    accumulator = EvaluationAccumulator()
    _add_material(accumulator, "a", "cluster-a", 0.0, target_valid=valid)
    metrics = accumulator.metrics()["fields"]
    assert metrics[CACHE_LABEL_FIELDS[0]]["micro"]["target_valid_count"] == 2
    assert metrics[TOTAL_GIBBS_FIELD]["micro"]["target_valid_count"] == 2
    assert metrics[CACHE_LABEL_FIELDS[1]]["micro"]["target_valid_count"] == 1
    assert metrics[CACHE_LABEL_FIELDS[2]]["micro"]["target_valid_count"] == 0


def test_total_gibbs_includes_foundation_archive_alignment() -> None:
    accumulator = EvaluationAccumulator()
    references = {"static_energy_eV_per_atom": -1.0, "qha_reference_energy_eV_per_atom": -1.2}
    _add_material(accumulator, "a", "cluster-a", 0.0, **references)
    metrics = accumulator.metrics()
    assert metrics["fields"][CACHE_LABEL_FIELDS[0]]["micro"]["mae"] == 0.0
    assert metrics["fields"][TOTAL_GIBBS_FIELD]["micro"]["mae"] == pytest.approx(200.0)
    assert metrics["foundation_alignment"]["mean_signed_error"] == pytest.approx(200.0)
    assert metrics["foundation_alignment"]["mae"] == pytest.approx(200.0)


def test_merged_shards_equal_one_accumulator() -> None:
    whole, left, right = (EvaluationAccumulator() for _ in range(3))
    for shard, material in ((left, ("a", "one", 1.0)), (right, ("b", "one", 4.0)), (right, ("c", "two", 2.0))):
        _add_material(shard, *material)
        _add_material(whole, *material)
    left.merge(right)
    assert left.metrics() == whole.metrics()
    assert left.material_rows() == whole.material_rows() and left.cluster_rows() == whole.cluster_rows()


def test_prediction_writer_and_report(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    writer = PredictionWriter(path)
    valid = torch.tensor(
        [[True] * len(CACHE_LABEL_FIELDS), [False] * len(CACHE_LABEL_FIELDS)]
    )
    batch = {
        "query_to_graph": torch.tensor([0, 0]),
        "material_id": ["id-a"],
        "representative_id": ["rep-a"],
        "cluster_size": torch.tensor([2]),
        "query_temperature_K": torch.tensor([100.0, 300.0]),
        "query_pressure_GPa": torch.tensor([0.0, 5.0]),
        "melting_point_K": torch.tensor([250.0]),
        "static_energy_eV_per_atom": torch.tensor([-1.5]),
        "qha_reference_energy_eV_per_atom": torch.tensor([-1.7]),
        "foundation_alignment_error_eV_per_atom": torch.tensor([0.2]),
        "target_valid": valid,
        "targets": torch.zeros((2, len(CACHE_LABEL_FIELDS))),
    }
    predictions = {name: np.ones(2, dtype=np.float32) for name in CACHE_LABEL_FIELDS}
    writer.write(batch, predictions)
    writer.close()
    table = pq.read_table(path)
    assert table.num_rows == 2
    assert table["material_id"].to_pylist() == ["id-a", "id-a"]
    assert f"target_valid_{CACHE_LABEL_FIELDS[0]}" in table.column_names
    assert "target_valid" not in table.column_names
    np.testing.assert_allclose(
        table[f"prediction_{TOTAL_GIBBS_FIELD}"].to_numpy(), [-0.5, -0.5]
    )
    np.testing.assert_allclose(table[f"target_{TOTAL_GIBBS_FIELD}"].to_numpy(), [-1.7, -1.7])
    np.testing.assert_allclose(
        table["foundation_minus_qha_reference_eV_per_atom"].to_numpy(),
        [0.2, 0.2],
        atol=1.0e-7,
    )

    accumulator = EvaluationAccumulator()
    _add_material(accumulator, "id-a", "rep-a", 1.0)
    metrics = accumulator.metrics()
    report = render_report(metrics, split="test", checkpoint=Path("best"))
    assert "Micro MAE" in report
    assert "Materials: 1" in report
    assert TOTAL_GIBBS_FIELD in report
    assert "Frozen-foundation alignment" in report


def test_budgeted_query_ranges_preserve_order() -> None:
    assert _budgeted_query_ranges(np.asarray([2, 2, 3, 3, 3]), 5) == [
        (0, 2),
        (2, 3),
        (3, 4),
        (4, 5),
    ]
    assert _budgeted_query_ranges(np.asarray([7]), 5) == [(0, 1)]
