"""The classifier of dynamically stabilized phases, whose errors the ensemble spread underestimates."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from ..trees import IsotonicCalibration, TreeEnsemble

# The risk flag is set for p_dsp at or above this threshold.
DEFAULT_FLAG_THRESHOLD = 0.1
RISK_MODEL_FORMAT = 2


def pooled_risk_features(embeddings: np.ndarray, atom_counts: Sequence[int]) -> np.ndarray:
    """Inputs of the risk classifier, ``[structures, 384]`` float32, as in :mod:`tips.fit.train.uq_risk`.

    ``embeddings`` are the final-layer UMA embeddings ``[atoms, >= 4, 128]`` of consecutive structures. The features
    are the mean ``l = 0`` channels (once accumulated in float64, once in float32) and the mean norms of the ``l = 1``
    channels.
    """

    node = np.asarray(embeddings, dtype=np.float32)[:, :4, :]
    counts = np.asarray(atom_counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 1) or int(counts.sum()) != node.shape[0]:
        raise ValueError("atom_counts must be positive and add up to the embedding rows")
    pointer = np.concatenate(([0], np.cumsum(counts)))
    invariant = np.stack(
        [node[start:stop, 0, :].mean(axis=0, dtype=np.float64) for start, stop in pairwise(pointer)]
    ).astype(np.float32)
    count = counts.astype(np.float32)[:, None]
    scalar = np.add.reduceat(node[:, 0, :], pointer[:-1], axis=0) / count
    vector = np.add.reduceat(np.linalg.norm(node[:, 1:, :], axis=1), pointer[:-1], axis=0) / count
    return np.hstack([invariant, scalar, vector])


@dataclass(frozen=True)
class DSPRiskModel:
    """Calibrated probability ``p_dsp`` that a structure looks like a dynamically stabilized phase.

    A gradient-boosted classifier on :func:`pooled_risk_features` with an isotonic calibration of its score, fitted by
    :mod:`tips.fit.train.uq_risk`. Fitted scikit-learn models are converted to the array forms of :mod:`tips.trees`.
    """

    classifier: TreeEnsemble
    calibration: IsotonicCalibration
    flag_threshold: float = DEFAULT_FLAG_THRESHOLD
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "classifier", TreeEnsemble.coerce(self.classifier))
        object.__setattr__(self, "calibration", IsotonicCalibration.coerce(self.calibration))
        if isinstance(self.classifier, TreeEnsemble) and self.classifier.link != "logit":
            raise ValueError("the risk classifier must be a binary classifier")

    def p_dsp(self, features: np.ndarray) -> np.ndarray:
        """``p_dsp`` ``[B]`` from pooled risk features ``[B, 384]``."""

        score = self.classifier.predict_proba(np.asarray(features, dtype=np.float32))[:, 1]
        return np.asarray(self.calibration.predict(score), dtype=float)

    def flag(self, p_dsp: np.ndarray) -> np.ndarray:
        """Whether ``p_dsp`` reaches the threshold (False for NaN)."""

        return np.nan_to_num(np.asarray(p_dsp, dtype=float), nan=0.0) >= self.flag_threshold

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the model as arrays (``.npz``)."""

        if not isinstance(self.classifier, TreeEnsemble) or not isinstance(self.calibration, IsotonicCalibration):
            raise TypeError("only a HistGradientBoostingClassifier with an IsotonicRegression calibration saves")
        arrays = {
            "format_version": np.int64(RISK_MODEL_FORMAT),
            "flag_threshold": np.float64(self.flag_threshold),
            "metadata": np.str_(json.dumps(dict(self.metadata), sort_keys=True)),
            **self.classifier.arrays("classifier/"),
            **self.calibration.arrays("calibration/"),
        }
        return _save_arrays(path, arrays)

    @classmethod
    def from_pickle(cls, path: str | os.PathLike[str]) -> DSPRiskModel:
        """Convert a format-1 pickle of scikit-learn models. Unpickling runs code, so use only files you trust."""

        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if int(payload.get("format_version", -1)) != 1:
            raise ValueError(f"{path} is not a format-1 risk model pickle")
        return cls(
            classifier=payload["classifier"],
            calibration=payload["calibration"],
            flag_threshold=float(payload.get("flag_threshold", DEFAULT_FLAG_THRESHOLD)),
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> DSPRiskModel:
        """Load a file written by :meth:`save`."""

        with np.load(Path(path), allow_pickle=False) as arrays:
            if int(arrays["format_version"]) != RISK_MODEL_FORMAT:
                raise ValueError(f"unsupported risk model format in {path}")
            return cls(
                classifier=TreeEnsemble.from_arrays(arrays, "classifier/"),
                calibration=IsotonicCalibration.from_arrays(arrays, "calibration/"),
                flag_threshold=float(arrays["flag_threshold"]),
                metadata=json.loads(str(arrays["metadata"])),
            )


def _save_arrays(path: str | os.PathLike[str], arrays: Mapping[str, np.ndarray]) -> Path:
    """Write ``arrays`` as a compressed ``.npz`` through a temporary file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)  # mkstemp creates the file with 0600
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination
