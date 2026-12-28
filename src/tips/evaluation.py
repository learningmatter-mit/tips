"""Held-out evaluation and report generation for thermodynamic response models."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .data import CACHE_LABEL_FIELDS, CachedQHADataset, CachedQueryProvider, collate_cached_qha
from .model import ModelConfig, ThermoModel
from .thermo import ThermoOutput
from .training import (
    AtomBudgetBatchSampler,
    DistributedContext,
    ExperimentConfig,
    cached_edge_counts,
    cached_node_counts,
    initialize_distributed,
    load_checkpoint,
    move_batch,
)
from .training.checkpoints import _checkpoint_paths
from .training.files import atomic_path, atomic_text

EV_PER_PARTICLE_TO_J_PER_MOL = 96_485.332_123_310_02
TOTAL_GIBBS_FIELD = "gibbs_free_energy_eV_per_atom"
EVALUATION_FIELDS = (CACHE_LABEL_FIELDS[0], TOTAL_GIBBS_FIELD, *CACHE_LABEL_FIELDS[1:])
# Reported unit of each field and the factor from its stored unit.
FIELD_UNITS: dict[str, tuple[str, float]] = {
    "gibbs_residual_eV_per_atom": ("meV/atom", 1_000.0),
    TOTAL_GIBBS_FIELD: ("meV/atom", 1_000.0),
    "volume_A3_per_atom": ("A^3/atom", 1.0),
    "entropy_eV_per_atom_K": ("J mol^-1 K^-1", EV_PER_PARTICLE_TO_J_PER_MOL),
    "heat_capacity_cp_eV_per_atom_K": ("J mol^-1 K^-1", EV_PER_PARTICLE_TO_J_PER_MOL),
    "bulk_modulus_GPa": ("GPa", 1.0),
    "thermal_expansion_1_per_K": ("1e-5/K", 100_000.0),
}


@dataclass(slots=True)
class ErrorSums:
    """Error sums and counts of one property, which can be merged over shards."""

    absolute: float = 0.0
    squared: float = 0.0
    predicted_count: int = 0
    target_valid_count: int = 0
    total_count: int = 0

    def add(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        target_valid: np.ndarray,
        *,
        scale: float,
    ) -> None:
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        target_valid = np.asarray(target_valid, dtype=np.bool_)
        if prediction.shape != target.shape or target.shape != target_valid.shape:
            raise ValueError("Prediction, target, and validity arrays must have equal shapes.")
        finite_target = target_valid & np.isfinite(target)
        usable = finite_target & np.isfinite(prediction)
        error = (prediction[usable] - target[usable]) * float(scale)
        self.absolute += float(np.abs(error).sum(dtype=np.float64))
        self.squared += float(np.square(error).sum(dtype=np.float64))
        self.predicted_count += int(usable.sum())
        self.target_valid_count += int(finite_target.sum())
        self.total_count += int(target.size)

    def merge(self, other: ErrorSums) -> None:
        self.absolute += other.absolute
        self.squared += other.squared
        self.predicted_count += other.predicted_count
        self.target_valid_count += other.target_valid_count
        self.total_count += other.total_count

    def metrics(self) -> dict[str, float | int | None]:
        return {
            "mae": self.absolute / self.predicted_count if self.predicted_count else None,
            "rmse": math.sqrt(self.squared / self.predicted_count) if self.predicted_count else None,
            "prediction_coverage": (
                self.predicted_count / self.target_valid_count if self.target_valid_count else None
            ),
            "target_coverage": (
                self.target_valid_count / self.total_count if self.total_count else None
            ),
            "predicted_count": self.predicted_count,
            "target_valid_count": self.target_valid_count,
            "prediction_failure_count": self.target_valid_count - self.predicted_count,
            "target_invalid_count": self.total_count - self.target_valid_count,
            "total_count": self.total_count,
        }


@dataclass(slots=True)
class AlignmentSums:
    """Difference of the static energy of the foundation model and the QHA reference energy over the structures."""

    signed: float = 0.0
    absolute: float = 0.0
    squared: float = 0.0
    count: int = 0
    total_count: int = 0

    def add(self, foundation: float, archive: float) -> None:
        self.total_count += 1
        if not math.isfinite(foundation) or not math.isfinite(archive):
            return
        error_meV = (float(foundation) - float(archive)) * 1_000.0
        self.signed += error_meV
        self.absolute += abs(error_meV)
        self.squared += error_meV**2
        self.count += 1

    def merge(self, other: AlignmentSums) -> None:
        self.signed += other.signed
        self.absolute += other.absolute
        self.squared += other.squared
        self.count += other.count
        self.total_count += other.total_count

    def metrics(self) -> dict[str, float | int | None]:
        if not self.count:
            return {
                "mean_signed_error": None,
                "mae": None,
                "rmse": None,
                "coverage": None if not self.total_count else 0.0,
                "count": 0,
                "total_count": self.total_count,
            }
        return {
            "mean_signed_error": self.signed / self.count,
            "mae": self.absolute / self.count,
            "rmse": math.sqrt(self.squared / self.count),
            "coverage": self.count / self.total_count,
            "count": self.count,
            "total_count": self.total_count,
        }


def _new_field_sums() -> dict[str, ErrorSums]:
    return {name: ErrorSums() for name in EVALUATION_FIELDS}


@dataclass(slots=True)
class EvaluationAccumulator:
    """Errors over all queries, per material, per cluster, per temperature and pressure, and below the melting point."""

    micro: dict[str, ErrorSums] = field(default_factory=_new_field_sums)
    materials: dict[str, dict[str, ErrorSums]] = field(default_factory=dict)
    material_clusters: dict[str, str] = field(default_factory=dict)
    material_melting_K: dict[str, float] = field(default_factory=dict)
    material_anchors: dict[str, tuple[float, float]] = field(default_factory=dict)
    temperatures: dict[str, dict[str, ErrorSums]] = field(default_factory=dict)
    pressures: dict[str, dict[str, ErrorSums]] = field(default_factory=dict)
    below_melting: dict[str, ErrorSums] = field(default_factory=_new_field_sums)
    foundation_alignment: AlignmentSums = field(default_factory=AlignmentSums)

    @staticmethod
    def _slice_key(value: float) -> str:
        return np.format_float_positional(float(value), trim="-")

    def add_material(
        self,
        *,
        material_id: str,
        representative_id: str,
        melting_point_K: float,
        static_energy_eV_per_atom: float,
        qha_reference_energy_eV_per_atom: float,
        temperature_K: np.ndarray,
        pressure_GPa: np.ndarray,
        predictions: Mapping[str, np.ndarray],
        targets: np.ndarray,
        target_valid: np.ndarray,
    ) -> None:
        temperatures = np.asarray(temperature_K, dtype=np.float64)
        pressures = np.asarray(pressure_GPa, dtype=np.float64)
        target_array = np.asarray(targets, dtype=np.float64)
        valid = np.asarray(target_valid, dtype=np.bool_)
        if temperatures.shape != pressures.shape:
            raise ValueError("Temperature and pressure queries must have equal shapes.")
        expected_shape = (temperatures.size, len(CACHE_LABEL_FIELDS))
        if target_array.shape != expected_shape:
            raise ValueError("Targets have an incompatible shape.")
        if valid.shape != expected_shape:
            raise ValueError("Per-field validity has an incompatible shape.")
        if material_id in self.materials:
            raise ValueError(f"Material {material_id!r} was evaluated more than once.")

        material_sums = _new_field_sums()
        self.materials[material_id] = material_sums
        self.material_clusters[material_id] = representative_id
        self.material_melting_K[material_id] = float(melting_point_K)
        static_energy = float(static_energy_eV_per_atom)
        qha_reference = float(qha_reference_energy_eV_per_atom)
        self.material_anchors[material_id] = (static_energy, qha_reference)
        self.foundation_alignment.add(static_energy, qha_reference)
        # Without a known melting point no query counts as below it.
        below_melting = (temperatures < float(melting_point_K)) & math.isfinite(float(melting_point_K))

        field_predictions = {name: np.asarray(predictions[name], dtype=np.float64) for name in CACHE_LABEL_FIELDS}
        field_targets = {name: target_array[:, index] for index, name in enumerate(CACHE_LABEL_FIELDS)}
        field_valid = {name: valid[:, index] for index, name in enumerate(CACHE_LABEL_FIELDS)}
        # The deployed prediction adds the static energy to the residual in float32.
        residual_name = CACHE_LABEL_FIELDS[0]
        field_predictions[TOTAL_GIBBS_FIELD] = np.add(
            np.float32(static_energy),
            field_predictions[residual_name].astype(np.float32, copy=False),
            dtype=np.float32,
        )
        field_targets[TOTAL_GIBBS_FIELD] = qha_reference + field_targets[residual_name]
        field_valid[TOTAL_GIBBS_FIELD] = field_valid[residual_name]

        for name in EVALUATION_FIELDS:
            prediction = field_predictions[name]
            if prediction.shape != temperatures.shape:
                raise ValueError(f"Prediction {name} has an incompatible shape.")
            target = field_targets[name]
            is_valid = field_valid[name]
            scale = FIELD_UNITS[name][1]
            self.micro[name].add(prediction, target, is_valid, scale=scale)
            material_sums[name].add(prediction, target, is_valid, scale=scale)
            self.below_melting[name].add(
                prediction[below_melting], target[below_melting], is_valid[below_melting], scale=scale
            )
            for coordinate, slices in ((temperatures, self.temperatures), (pressures, self.pressures)):
                for value in np.unique(coordinate):
                    mask = coordinate == value
                    sums = slices.setdefault(self._slice_key(value), _new_field_sums())
                    sums[name].add(prediction[mask], target[mask], is_valid[mask], scale=scale)

    def merge(self, other: EvaluationAccumulator) -> None:
        overlap = set(self.materials).intersection(other.materials)
        if overlap:
            raise ValueError(f"Evaluation shards overlap materials: {sorted(overlap)[:3]}")
        for name in EVALUATION_FIELDS:
            self.micro[name].merge(other.micro[name])
            self.below_melting[name].merge(other.below_melting[name])
        self.materials.update(other.materials)
        self.material_clusters.update(other.material_clusters)
        self.material_melting_K.update(other.material_melting_K)
        self.material_anchors.update(other.material_anchors)
        self.foundation_alignment.merge(other.foundation_alignment)
        for slices, others in ((self.temperatures, other.temperatures), (self.pressures, other.pressures)):
            for key, fields in others.items():
                destination = slices.setdefault(key, _new_field_sums())
                for name in EVALUATION_FIELDS:
                    destination[name].merge(fields[name])

    @staticmethod
    def _macro(groups: Mapping[str, ErrorSums]) -> dict[str, float | int | None]:
        """Errors averaged over groups of equal weight."""

        usable = [value for value in groups.values() if value.predicted_count]
        if not usable:
            return {"mae": None, "rmse": None, "group_count": 0}
        mean_absolute = np.mean([value.absolute / value.predicted_count for value in usable])
        mean_squared = np.mean([value.squared / value.predicted_count for value in usable])
        return {
            "mae": float(mean_absolute),
            "rmse": float(math.sqrt(float(mean_squared))),
            "group_count": len(usable),
        }

    def _cluster_sums(self, field_name: str) -> dict[str, ErrorSums]:
        result: dict[str, ErrorSums] = {}
        for material_id, fields in self.materials.items():
            cluster = self.material_clusters[material_id]
            result.setdefault(cluster, ErrorSums()).merge(fields[field_name])
        return result

    @staticmethod
    def _field_metrics(fields: Mapping[str, ErrorSums]) -> dict[str, Any]:
        return {name: {"unit": FIELD_UNITS[name][0], **fields[name].metrics()} for name in EVALUATION_FIELDS}

    def _slice_metrics(self, values: Mapping[str, dict[str, ErrorSums]]) -> dict[str, Any]:
        ordered = sorted(values.items(), key=lambda item: float(item[0]))
        return {key: self._field_metrics(fields) for key, fields in ordered}

    def metrics(self) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        for name in EVALUATION_FIELDS:
            material_groups = {material_id: values[name] for material_id, values in self.materials.items()}
            fields[name] = {
                "unit": FIELD_UNITS[name][0],
                "micro": self.micro[name].metrics(),
                "macro_material": self._macro(material_groups),
                "macro_cluster": self._macro(self._cluster_sums(name)),
            }
        return {
            "fields": fields,
            "foundation_alignment": {
                "definition": "frozen static energy minus archive QHA reference energy",
                "unit": "meV/atom",
                **self.foundation_alignment.metrics(),
            },
            "slices": {
                "temperature_K": self._slice_metrics(self.temperatures),
                "pressure_GPa": self._slice_metrics(self.pressures),
                "below_melting_temperature": self._field_metrics(self.below_melting),
            },
            "material_count": len(self.materials),
            "cluster_count": len(set(self.material_clusters.values())),
        }

    def material_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for material_id in sorted(self.materials):
            static_energy, qha_reference = self.material_anchors[material_id]
            for name in EVALUATION_FIELDS:
                rows.append(
                    {
                        "material_id": material_id,
                        "representative_id": self.material_clusters[material_id],
                        "melting_point_K": self.material_melting_K[material_id],
                        "foundation_static_energy_eV_per_atom": static_energy,
                        "qha_reference_energy_eV_per_atom": qha_reference,
                        "foundation_minus_qha_reference_eV_per_atom": static_energy - qha_reference,
                        "field": name,
                        "unit": FIELD_UNITS[name][0],
                        **self.materials[material_id][name].metrics(),
                    }
                )
        return rows

    def cluster_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        material_counts = Counter(self.material_clusters.values())
        cluster_fields = {name: self._cluster_sums(name) for name in EVALUATION_FIELDS}
        for representative_id in sorted(material_counts):
            for name in EVALUATION_FIELDS:
                rows.append(
                    {
                        "representative_id": representative_id,
                        "material_count": material_counts[representative_id],
                        "field": name,
                        "unit": FIELD_UNITS[name][0],
                        **cluster_fields[name][representative_id].metrics(),
                    }
                )
        return rows


class PredictionWriter:
    """Write prediction batches to a temporary Parquet file that ``close`` moves to ``path``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        os.close(descriptor)
        self.temporary_path = Path(temporary_name)
        self.writer: pq.ParquetWriter | None = None

    def write(self, batch: Mapping[str, Any], predictions: Mapping[str, np.ndarray]) -> None:
        query_to_graph = batch["query_to_graph"].detach().cpu().numpy()

        def per_query(name: str) -> np.ndarray:
            """A field of the structures, repeated for their queries."""

            return batch[name].detach().cpu().numpy()[query_to_graph]

        static_energy = per_query("static_energy_eV_per_atom")
        qha_reference = per_query("qha_reference_energy_eV_per_atom")
        targets = batch["targets"].detach().cpu().numpy()
        target_valid = batch["target_valid"].detach().cpu().numpy().astype(np.bool_, copy=False)
        expected_shape = (targets.shape[0], len(CACHE_LABEL_FIELDS))
        if targets.shape != expected_shape or target_valid.shape != expected_shape:
            raise ValueError("Targets and per-field validity have incompatible shapes.")
        columns: dict[str, Any] = {
            "material_id": np.asarray(batch["material_id"], dtype=object)[query_to_graph].tolist(),
            "representative_id": np.asarray(batch["representative_id"], dtype=object)[query_to_graph].tolist(),
            "cluster_size": per_query("cluster_size"),
            "temperature_K": batch["query_temperature_K"].detach().cpu().numpy(),
            "pressure_GPa": batch["query_pressure_GPa"].detach().cpu().numpy(),
            "melting_point_K": per_query("melting_point_K"),
            "foundation_static_energy_eV_per_atom": static_energy,
            "qha_reference_energy_eV_per_atom": qha_reference,
            "foundation_minus_qha_reference_eV_per_atom": static_energy - qha_reference,
            "cached_foundation_alignment_error_eV_per_atom": per_query("foundation_alignment_error_eV_per_atom"),
            f"target_valid_{TOTAL_GIBBS_FIELD}": target_valid[:, 0] & np.isfinite(qha_reference),
            f"target_{TOTAL_GIBBS_FIELD}": qha_reference + targets[:, 0],
            f"prediction_{TOTAL_GIBBS_FIELD}": static_energy + np.asarray(predictions[CACHE_LABEL_FIELDS[0]]),
        }
        for index, name in enumerate(CACHE_LABEL_FIELDS):
            columns[f"target_valid_{name}"] = target_valid[:, index]
            columns[f"target_{name}"] = targets[:, index]
            columns[f"prediction_{name}"] = np.asarray(predictions[name])
        table = pa.table(columns)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.temporary_path, table.schema, compression="zstd")
        self.writer.write_table(table)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        else:
            pq.write_table(
                pa.table({"material_id": pa.array([], type=pa.string())}), self.temporary_path
            )
        os.replace(self.temporary_path, self.path)

    def abort(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.temporary_path.unlink(missing_ok=True)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    with atomic_path(path) as temporary_name:
        pq.write_table(pa.Table.from_pylist(rows), temporary_name, compression="zstd")


def render_report(metrics: Mapping[str, Any], *, split: str, checkpoint: Path) -> str:
    lines = [
        "# Thermodynamic response evaluation",
        "",
        f"Split: `{split}`  ",
        f"Checkpoint: `{checkpoint}`  ",
        f"Materials: {metrics['material_count']}  ",
        f"Structural clusters: {metrics['cluster_count']}",
        "",
        "| Property | Unit | Micro MAE | Micro RMSE | Material MAE | Cluster MAE | Target coverage | Prediction coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def formatted(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.6g}"

    def percent(value: float | None) -> str:
        return "n/a" if value is None else f"{100.0 * value:.3f}%"

    for name in EVALUATION_FIELDS:
        values = metrics["fields"][name]
        micro = values["micro"]
        cells = (
            name,
            values["unit"],
            formatted(micro["mae"]),
            formatted(micro["rmse"]),
            formatted(values["macro_material"]["mae"]),
            formatted(values["macro_cluster"]["mae"]),
            percent(micro["target_coverage"]),
            percent(micro["prediction_coverage"]),
        )
        lines.append("| " + " | ".join(cells) + " |")
    alignment = metrics["foundation_alignment"]
    lines.extend(
        (
            "",
            "## Frozen-foundation alignment",
            "",
            "The diagnostic is the frozen static-energy anchor minus the archive QHA reference anchor.",
            "",
            "| Unit | Mean signed error | MAE | RMSE | Structures |",
            "|---|---:|---:|---:|---:|",
            (
                f"| {alignment['unit']} | {formatted(alignment['mean_signed_error'])} | "
                f"{formatted(alignment['mae'])} | {formatted(alignment['rmse'])} | "
                f"{alignment['count']} |"
            ),
            "",
            (
                "Absolute Gibbs error uses archive reference + target residual as the target, "
                "and frozen static energy + predicted residual as the deployed prediction."
            ),
            (
                "Each response uses its own validity mask. Temperature, pressure, and "
                "below-melting slices are recorded in `metrics.json`."
            ),
            "",
        )
    )
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    output_dir: Path
    metrics: Mapping[str, Any] | None


def _budgeted_query_ranges(atom_costs: np.ndarray, budget: int) -> list[tuple[int, int]]:
    """Consecutive query ranges whose summed atom counts stay within ``budget`` (a single query may exceed it)."""

    costs = np.asarray(atom_costs, dtype=np.int64)
    if costs.ndim != 1 or bool((costs < 1).any()):
        raise ValueError("Every query must have a positive atom cost.")
    if budget < 1:
        raise ValueError("The expanded atom-query budget must be positive.")
    result: list[tuple[int, int]] = []
    start = 0
    running = 0
    for index, cost in enumerate(costs):
        value = int(cost)
        if index > start and running + value > budget:
            result.append((start, index))
            start = index
            running = 0
        running += value
    if start < len(costs):
        result.append((start, len(costs)))
    return result


def _predict_batch_chunked(
    model: ThermoModel,
    batch: Mapping[str, Any],
    *,
    max_expanded_atom_queries: int,
) -> dict[str, np.ndarray]:
    """Encode a batch once, then evaluate its queries in chunks of at most ``max_expanded_atom_queries`` atoms."""

    volume = batch.get("reference_volume_A3")
    anchor = {} if volume is None else {"reference_volume_A3": volume}
    coefficients = model.encode(
        batch["node_embeddings"].to(dtype=torch.float32),
        batch["atomic_numbers"],
        batch["edge_index"],
        batch["edge_vectors_A"].to(dtype=torch.float32),
        batch["node_to_graph"],
        **anchor,
    )
    graph_count = len(batch["material_id"])
    atom_counts = torch.bincount(batch["node_to_graph"], minlength=graph_count)
    query_atom_costs = atom_counts.index_select(0, batch["query_to_graph"])
    ranges = _budgeted_query_ranges(query_atom_costs.detach().cpu().numpy(), max_expanded_atom_queries)
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in CACHE_LABEL_FIELDS}
    for start, stop in ranges:
        output: ThermoOutput = model.evaluate(
            coefficients,
            batch["query_temperature_K"][start:stop].to(dtype=torch.float32),
            batch["query_pressure_GPa"][start:stop].to(dtype=torch.float32),
            batch["query_to_graph"][start:stop],
        )
        for name in CACHE_LABEL_FIELDS:
            chunks[name].append(getattr(output, name).to(dtype=torch.float32).cpu().numpy())
    return {
        name: np.concatenate(values).astype(np.float32, copy=False) if values else np.empty(0, dtype=np.float32)
        for name, values in chunks.items()
    }


def _load_model(checkpoint: str | os.PathLike[str], backend: str, device: torch.device) -> ThermoModel:
    """The model of a training checkpoint, with the graph backend of the evaluation configuration."""

    metadata = json.loads(_checkpoint_paths(checkpoint)[1].read_text(encoding="utf-8"))
    saved = metadata.get("config", {}).get("model")
    if not isinstance(saved, Mapping):
        raise TypeError("Checkpoint does not contain its training model configuration.")
    model = ThermoModel(replace(ModelConfig(**dict(saved)), backend=backend))
    model = model.to(device=device, dtype=torch.float32).eval()
    load_checkpoint(checkpoint, model, device=device)
    return model


def _add_batch(
    accumulator: EvaluationAccumulator, batch: Mapping[str, Any], predictions: Mapping[str, np.ndarray]
) -> None:
    """Add every structure of a batch to the accumulator."""

    def values(name: str) -> np.ndarray:
        return batch[name].to(dtype=torch.float32).cpu().numpy()

    targets, valid = values("targets"), batch["target_valid"].cpu().numpy()
    temperatures, pressures = values("query_temperature_K"), values("query_pressure_GPa")
    melting, static_energy = values("melting_point_K"), values("static_energy_eV_per_atom")
    qha_reference = batch["qha_reference_energy_eV_per_atom"].cpu().numpy()
    query_to_graph = batch["query_to_graph"].cpu().numpy()
    for index, (material_id, representative_id) in enumerate(
        zip(batch["material_id"], batch["representative_id"], strict=True)
    ):
        mask = query_to_graph == index
        accumulator.add_material(
            material_id=str(material_id),
            representative_id=str(representative_id),
            melting_point_K=float(melting[index]),
            static_energy_eV_per_atom=float(static_energy[index]),
            qha_reference_energy_eV_per_atom=float(qha_reference[index]),
            temperature_K=temperatures[mask],
            pressure_GPa=pressures[mask],
            predictions={name: column[mask] for name, column in predictions.items()},
            targets=targets[mask],
            target_valid=valid[mask],
        )


@torch.no_grad()
def evaluate(
    config: ExperimentConfig,
    *,
    checkpoint: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    query_provider: CachedQueryProvider,
    split: str = "test",
    max_structures_per_batch: int = 1,
    max_expanded_atom_queries: int = 1_000_000,
) -> EvaluationResult:
    """Evaluate a checkpoint on the query grid of a split, and write predictions, metrics and a report."""

    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test.")
    if max_structures_per_batch < 1 or max_expanded_atom_queries < 1:
        raise ValueError("Evaluation batch limits must be positive.")
    context: DistributedContext = initialize_distributed()
    destination = Path(output_dir)
    if context.is_primary:
        destination.mkdir(parents=True, exist_ok=True)
    if context.world_size > 1:
        dist.barrier()

    dataset = CachedQHADataset(
        config.cache_root,
        require_qha=True,
        split=split,
        query_grid=split,
        query_provider=query_provider,
        sidecar_root=config.sidecar_root,
        l2_root=config.l2_root,
        layers_root=config.layers_root,
    )
    max_structures = min(config.loader.max_structures, max_structures_per_batch)
    batches = AtomBudgetBatchSampler(
        list(range(context.rank, len(dataset), context.world_size)),
        cached_node_counts(dataset),
        max_atoms=config.loader.max_atoms,
        max_structures=max_structures,
        edge_counts=cached_edge_counts(dataset),
        max_edges=config.loader.max_edges,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_cached_qha,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory and context.device.type == "cuda",
        persistent_workers=config.loader.num_workers > 0,
    )
    model = _load_model(checkpoint, config.model.backend, context.device)

    shard_name = (
        "predictions.parquet"
        if context.world_size == 1
        else f"predictions-rank-{context.rank:05d}.parquet"
    )
    writer = PredictionWriter(destination / shard_name)
    accumulator = EvaluationAccumulator()
    try:
        for cpu_batch in loader:
            batch = move_batch(cpu_batch, context.device)
            predictions = _predict_batch_chunked(
                model,
                batch,
                max_expanded_atom_queries=max_expanded_atom_queries,
            )
            writer.write(batch, predictions)
            _add_batch(accumulator, batch, predictions)
        writer.close()
    except BaseException:
        writer.abort()
        raise

    if context.world_size > 1:
        gathered: list[EvaluationAccumulator | None] | None = (
            [None] * context.world_size if context.is_primary else None
        )
        dist.gather_object(accumulator, gathered, dst=0)
        if context.is_primary:
            merged = EvaluationAccumulator()
            assert gathered is not None
            for shard in gathered:
                if shard is not None:
                    merged.merge(shard)
            accumulator = merged
        dist.barrier()

    result_metrics: Mapping[str, Any] | None = None
    if context.is_primary:
        result_metrics = {
            "format_version": 2,
            "split": split,
            "checkpoint": str(Path(checkpoint)),
            "query_spec": dataset.query_spec,
            "dtype": "float32",
            "max_structures_per_batch": max_structures,
            "max_expanded_atom_queries": max_expanded_atom_queries,
            "absolute_gibbs_error_definition": (
                "target = archive QHA reference + target residual; prediction = frozen "
                "static energy + predicted residual"
            ),
            **accumulator.metrics(),
        }
        atomic_text(destination / "metrics.json", json.dumps(result_metrics, indent=2, sort_keys=True) + "\n")
        _write_parquet(destination / "per-material.parquet", accumulator.material_rows())
        _write_parquet(destination / "per-cluster.parquet", accumulator.cluster_rows())
        report = render_report(result_metrics, split=split, checkpoint=Path(checkpoint))
        atomic_text(destination / "report.md", report)
    if context.initialized_here and dist.is_initialized():
        dist.destroy_process_group()
    return EvaluationResult(destination, result_metrics)


__all__ = [
    "EVALUATION_FIELDS",
    "EV_PER_PARTICLE_TO_J_PER_MOL",
    "FIELD_UNITS",
    "TOTAL_GIBBS_FIELD",
    "AlignmentSums",
    "ErrorSums",
    "EvaluationAccumulator",
    "EvaluationResult",
    "PredictionWriter",
    "evaluate",
    "render_report",
]
