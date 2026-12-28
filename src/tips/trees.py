"""Gradient-boosted trees and isotonic calibrations stored as plain arrays.

The risk classifier (:class:`tips.uncertainty.DSPRiskModel`) and the melting regressor
(:class:`tips.melting.MeltingTemperatureModel`) are fitted with scikit-learn's ``HistGradientBoosting*`` models and
``IsotonicRegression``.  The classes here hold them as arrays, which the model package stores in ``.npz`` files without
pickles, and reproduce scikit-learn's predictions.  Only fitting and conversion need scikit-learn.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

LINKS = ("identity", "logit")


@dataclass(frozen=True, eq=False)
class TreeEnsemble:
    """A boosted ensemble of binary trees on numeric features.

    The nodes of all trees are concatenated.  A row goes left where ``x <= threshold``, or for a missing value where
    ``missing_left`` is set.
    """

    baseline: float
    tree_ptr: np.ndarray  # [trees + 1], node range of each tree, its root first
    feature: np.ndarray  # [nodes], this and the following arrays
    threshold: np.ndarray
    missing_left: np.ndarray
    left: np.ndarray  # child nodes, counted from the root of the tree
    right: np.ndarray
    leaf: np.ndarray
    value: np.ndarray
    n_features: int
    link: str = "identity"  # "identity" for a regressor, "logit" for a binary classifier

    def __post_init__(self) -> None:
        if self.link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {self.link!r}")
        nodes = int(self.tree_ptr[-1]) if len(self.tree_ptr) else 0
        for name in ("feature", "threshold", "missing_left", "left", "right", "leaf", "value"):
            if len(getattr(self, name)) != nodes:
                raise ValueError(f"tree arrays disagree: {name} has {len(getattr(self, name))} nodes, not {nodes}")

    @property
    def n_trees(self) -> int:
        return len(self.tree_ptr) - 1

    @classmethod
    def from_sklearn(cls, model: Any) -> TreeEnsemble:
        """Convert a fitted ``HistGradientBoostingRegressor`` or binary ``HistGradientBoostingClassifier``."""

        name = type(model).__name__
        if name not in ("HistGradientBoostingRegressor", "HistGradientBoostingClassifier"):
            raise TypeError(f"expected a fitted HistGradientBoosting model, got {name}")
        if int(model.n_trees_per_iteration_) != 1:
            raise ValueError("only one tree per iteration (regression or binary classification) is supported")
        if getattr(model, "is_categorical_", None) is not None and np.any(model.is_categorical_):
            raise ValueError("categorical features are not supported")
        link = "logit" if name == "HistGradientBoostingClassifier" else "identity"
        loss = type(model._loss).__name__
        if (link, loss) not in (("logit", "HalfBinomialLoss"), ("identity", "HalfSquaredError")):
            raise ValueError(f"unsupported loss {loss} for {name}")
        trees = [iteration[0].nodes for iteration in model._predictors]
        if any(np.any(nodes["is_categorical"]) for nodes in trees):
            raise ValueError("categorical splits are not supported")
        sizes = np.array([len(nodes) for nodes in trees], dtype=np.int64)
        nodes = np.concatenate(trees) if trees else np.zeros(0, dtype=model._predictors[0][0].nodes.dtype)
        baseline = np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1)
        return cls(
            baseline=float(baseline[0]),
            tree_ptr=np.concatenate(([0], np.cumsum(sizes))).astype(np.int64),
            feature=nodes["feature_idx"].astype(np.int64),
            threshold=nodes["num_threshold"].astype(np.float64),
            missing_left=nodes["missing_go_to_left"].astype(bool),
            left=nodes["left"].astype(np.int64),
            right=nodes["right"].astype(np.int64),
            leaf=nodes["is_leaf"].astype(bool),
            value=nodes["value"].astype(np.float64),
            n_features=int(model.n_features_in_),
            link=link,
        )

    @classmethod
    def coerce(cls, model: Any) -> Any:
        """Convert a scikit-learn ``HistGradientBoosting*`` model and return any other model unchanged."""

        if type(model).__name__ in ("HistGradientBoostingRegressor", "HistGradientBoostingClassifier"):
            return cls.from_sklearn(model)
        return model

    @functools.cached_property
    def _children(self) -> tuple[np.ndarray, np.ndarray]:
        """``left`` and ``right`` as indices into the concatenated nodes."""

        start = np.repeat(self.tree_ptr[:-1], np.diff(self.tree_ptr))
        return start + self.left, start + self.right

    def raw_predict(self, features: np.ndarray, *, chunk_rows: int = 2048) -> np.ndarray:
        """The baseline plus the leaf value of every tree, float64 ``[rows]``.

        The leaf values are added tree by tree, which gives scikit-learn's rounding.
        """

        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(f"features must be [rows, {self.n_features}], got {x.shape}")
        left, right = self._children
        trees = self.n_trees
        raw = np.full(len(x), self.baseline, dtype=np.float64)
        for first in range(0, len(x), chunk_rows):
            rows = x[first : first + chunk_rows]
            node = np.tile(self.tree_ptr[:-1], len(rows))  # entry r * trees + t: row r's node in tree t
            row = np.repeat(np.arange(len(rows)), trees)
            active = np.flatnonzero(~self.leaf[node])
            while active.size:
                at = node[active]
                value = rows[row[active], self.feature[at]]
                go_left = np.where(np.isnan(value), self.missing_left[at], value <= self.threshold[at])
                node[active] = np.where(go_left, left[at], right[at])
                active = active[~self.leaf[node[active]]]
            leaves = self.value[node].reshape(len(rows), trees)
            out = raw[first : first + chunk_rows]
            for tree in range(trees):
                out += leaves[:, tree]
        return raw

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.link != "identity":
            raise ValueError("predict() is the regressor's; a classifier has predict_proba()")
        return self.raw_predict(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Class probabilities ``[rows, 2]``."""

        if self.link != "logit":
            raise ValueError("predict_proba() is the classifier's; a regressor has predict()")
        from scipy.special import expit

        positive = expit(self.raw_predict(features))
        return np.stack([1.0 - positive, positive], axis=1)

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        """The fields as arrays ``prefix + name`` for :func:`numpy.savez`."""

        return {
            prefix + "baseline": np.float64(self.baseline),
            prefix + "tree_ptr": self.tree_ptr,
            prefix + "feature": self.feature,
            prefix + "threshold": self.threshold,
            prefix + "missing_left": self.missing_left,
            prefix + "left": self.left,
            prefix + "right": self.right,
            prefix + "leaf": self.leaf,
            prefix + "value": self.value,
            prefix + "n_features": np.int64(self.n_features),
            prefix + "link": np.str_(self.link),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray], prefix: str) -> TreeEnsemble:
        def get(name: str) -> np.ndarray:
            return np.asarray(arrays[prefix + name])

        return cls(
            baseline=float(get("baseline")),
            tree_ptr=get("tree_ptr").astype(np.int64),
            feature=get("feature").astype(np.int64),
            threshold=get("threshold").astype(np.float64),
            missing_left=get("missing_left").astype(bool),
            left=get("left").astype(np.int64),
            right=get("right").astype(np.int64),
            leaf=get("leaf").astype(bool),
            value=get("value").astype(np.float64),
            n_features=int(get("n_features")),
            link=str(get("link")),
        )


@dataclass(frozen=True, eq=False)
class IsotonicCalibration:
    """A fitted ``IsotonicRegression``: linear interpolation of ``y(x)`` with the input clipped to [x_min, x_max]."""

    x: np.ndarray
    y: np.ndarray
    x_min: float
    x_max: float

    @classmethod
    def from_sklearn(cls, model: Any) -> IsotonicCalibration:
        if type(model).__name__ != "IsotonicRegression":
            raise TypeError(f"expected a fitted IsotonicRegression, got {type(model).__name__}")
        if model.out_of_bounds != "clip":
            raise ValueError("only out_of_bounds='clip' is supported")
        return cls(
            x=np.asarray(model.X_thresholds_, dtype=np.float64),
            y=np.asarray(model.y_thresholds_, dtype=np.float64),
            x_min=float(model.X_min_),
            x_max=float(model.X_max_),
        )

    @classmethod
    def coerce(cls, model: Any) -> Any:
        """Convert a scikit-learn ``IsotonicRegression`` and return any other calibration unchanged."""

        return cls.from_sklearn(model) if type(model).__name__ == "IsotonicRegression" else model

    def predict(self, values: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(values, dtype=np.float64).reshape(-1), self.x_min, self.x_max)
        if len(self.y) == 1:
            return np.repeat(self.y, t.shape)
        from scipy.interpolate import interp1d

        return interp1d(self.x, self.y, kind="linear", bounds_error=False)(t).astype(np.float64)

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {prefix + "x": self.x, prefix + "y": self.y, prefix + "x_min": np.float64(self.x_min),
                prefix + "x_max": np.float64(self.x_max)}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray], prefix: str) -> IsotonicCalibration:
        return cls(
            x=np.asarray(arrays[prefix + "x"], dtype=np.float64),
            y=np.asarray(arrays[prefix + "y"], dtype=np.float64),
            x_min=float(arrays[prefix + "x_min"]),
            x_max=float(arrays[prefix + "x_max"]),
        )


__all__ = ["IsotonicCalibration", "TreeEnsemble"]
