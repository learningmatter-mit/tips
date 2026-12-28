"""The inference interface: load a model, relax structures and predict their thermodynamics.

``load_pretrained()`` returns the default model TIP-eSEN (``"tip-esen"``) and ``load_pretrained("tip-painn")`` the
faster TIP-PaiNN. ``load_model`` loads one model bundle and ``load_ensemble`` several. The predictors have two main
methods, ``relax`` and ``predict``. A prediction is made for one ``statistics`` (see ``STATISTICS``) at one ``level``
of theory (see ``LEVELS``).

Submodules: ``registry`` (the packaged models), ``loading``, ``relaxation``, ``predictor``, ``query`` (arguments of
``predict``), ``evaluation`` (one model on the grid) and ``results`` (the returned records).

``FrozenFoundation``, ``MODEL_DIR`` and ``_encode`` can be replaced on this module: the submodules read them from here.
"""

from __future__ import annotations

from ..calibration import EquilibriumPoint, PhaseCalibration, calibrate_phase_offsets
from ..dimensionality import Dimensionality
from ..features import FeatureBatch, FeatureSpec
from ..foundation import FrozenFoundation
from ..melting import ABOVE_MELTING_FACTOR, MeltingTemperatureModel
from ..package import MODEL_DIR
from ..uncertainty import DSPRiskModel, IntervalCalibrator
from .evaluation import (  # noqa: F401
    FINITE_MEMBER_FRACTION,
    _concatenate_coefficients,
    _encode,
    _model_outputs,
    _validity_flags,
)
from .loading import _load_member, load_ensemble, load_model, load_pretrained, training_config  # noqa: F401
from .predictor import EnsemblePredictor, ThermoPredictor, _StructurePredictor  # noqa: F401
from .query import (
    ALL_PROPERTIES,
    DEFAULT_LEVEL,
    DEFAULT_STATISTICS,
    LEVELS,
    STATISTICS,
    LevelName,
    PropertyName,
    StatisticsName,
)
from .registry import (  # noqa: F401
    DEFAULT_PRETRAINED,
    DEFAULT_PRETRAINED_DIR,
    MODEL_FEATURES,
    MODEL_VERSION,
    PRETRAINED_MODELS,
    ExperimentalLayer,
    PretrainedEnsemble,
    _packaged_model,
    _pretrained_entry,
)
from .relaxation import RelaxationResult
from .results import (  # noqa: F401
    J_PER_MOL_PER_EV,
    VALIDITY_STATE_FIELDS,
    AtomwisePrediction,
    EnsemblePrediction,
    ThermoPrediction,
    ValidityFlags,
)

__all__ = [
    "ABOVE_MELTING_FACTOR",
    "ALL_PROPERTIES",
    "DEFAULT_LEVEL",
    "DEFAULT_PRETRAINED",
    "DEFAULT_PRETRAINED_DIR",
    "DEFAULT_STATISTICS",
    "FINITE_MEMBER_FRACTION",
    "LEVELS",
    "MODEL_DIR",
    "MODEL_VERSION",
    "PRETRAINED_MODELS",
    "STATISTICS",
    "AtomwisePrediction",
    "DSPRiskModel",
    "Dimensionality",
    "EnsemblePrediction",
    "EnsemblePredictor",
    "EquilibriumPoint",
    "ExperimentalLayer",
    "FeatureBatch",
    "FeatureSpec",
    "FrozenFoundation",
    "IntervalCalibrator",
    "LevelName",
    "MeltingTemperatureModel",
    "PhaseCalibration",
    "PretrainedEnsemble",
    "PropertyName",
    "RelaxationResult",
    "StatisticsName",
    "ThermoPrediction",
    "ThermoPredictor",
    "ValidityFlags",
    "calibrate_phase_offsets",
    "load_ensemble",
    "load_model",
    "load_pretrained",
    "training_config",
]
