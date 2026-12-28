"""Loading of model bundles, ensembles and the packaged models."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from tips import api

from ..checkpoint import OVERLAYS, bundle_root, load_model_bundle
from ..features import FeatureSpec
from ..foundation import FrozenFoundation
from ..geometry import compile_kernels
from ..model import BackendName, ThermoModel
from ..package import missing_package_message
from ..uncertainty import DSPRiskModel, IntervalCalibrator, load_calibrators
from .predictor import EnsemblePredictor, ThermoPredictor, _foundation_name
from .registry import _VERSIONED_NAME, DEFAULT_PRETRAINED, _pretrained_entry


def training_config(path: str | Path) -> dict[str, Any] | None:
    """The training configuration stored beside a bundle (in ``best.json`` or ``last.json``), None without one."""

    for name in ("best.json", "last.json"):
        candidate = Path(path) / name
        if candidate.is_file():
            config = json.loads(candidate.read_text(encoding="utf-8")).get("config")
            if isinstance(config, dict):
                return config
    return None


def _load_member(
    path: str | Path, device: str | torch.device, backend: BackendName | None
) -> tuple[ThermoModel, dict, FeatureSpec]:
    """The model, bundle metadata and inputs of a bundle or overlay directory."""

    model, metadata = load_model_bundle(path, device=device, backend=backend)
    # An overlay has the inputs of the base bundle below it.
    return model, metadata, FeatureSpec.for_model(model.config, training_config(bundle_root(path, metadata)))


def _load_foundation(
    names: tuple[str, str],
    device: str | torch.device,
    cache: str | Path | None,
    checkpoint: str | Path | None,
) -> FrozenFoundation:
    """The foundation ``names`` (model, task), without force derivatives in ``encode``."""

    model_name, task_name = names
    return api.FrozenFoundation(
        model_name=model_name,
        task_name=task_name,
        device=device,
        cache_dir=cache,
        checkpoint=checkpoint,
        derivatives=False,
    )


def load_model(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
    backend: BackendName | None = "auto",
    foundation_cache: str | Path | None = None,
    foundation_checkpoint: str | Path | None = None,
) -> ThermoPredictor:
    """Load one model bundle, or one overlay directory (r2SCAN or experimental) with its base model.

    The other arguments are those of :func:`load_pretrained`.
    """

    compile_kernels(background=True)  # the kernels of the input geometry compile while the models load
    model, metadata, feature_spec = _load_member(path, device, backend)
    foundation = _load_foundation(_foundation_name(metadata), device, foundation_cache, foundation_checkpoint)
    return ThermoPredictor(
        model, foundation, device=device, metadata=metadata, feature_spec=feature_spec
    )


def load_ensemble(
    paths: Sequence[str | Path],
    *,
    device: str | torch.device = "cuda",
    backend: BackendName | None = "auto",
    foundation_cache: str | Path | None = None,
    foundation_checkpoint: str | Path | None = None,
    calibrators: str | Path | Mapping[str, IntervalCalibrator] | None = None,
    risk_model: str | Path | DSPRiskModel | None = None,
    feature_spec: FeatureSpec | None = None,
    name: str | None = None,
) -> EnsemblePredictor:
    """Load two or more model bundles (or overlay directories) as one ensemble.

    - ``calibrators``: interval calibrators fitted for these members, loaded or as the path of a ``calibrators.json``
      (written by :mod:`tips.fit.train.uq`);
    - ``risk_model``: the classifier of dynamically stabilized phases, loaded or as the path of a ``risk_model.npz``;
    - ``feature_spec``: the UMA inputs of the members (default: from their configurations);
    - ``name``: stored in ``metadata["name"]``.

    The other arguments are those of :func:`load_pretrained`.
    """

    compile_kernels(background=True)  # the kernels of the input geometry compile while the models load
    loaded = [_load_member(path, device, backend) for path in paths]
    foundations = {_foundation_name(metadata) for _, metadata, _ in loaded}
    if len(foundations) != 1:
        raise ValueError(f"ensemble members use different foundation models: {foundations}")
    if feature_spec is None:
        specs = {spec for _, _, spec in loaded}
        if len(specs) != 1:
            raise ValueError(f"ensemble members consume different inputs: {specs}")
        feature_spec = specs.pop()
    if calibrators is not None and not isinstance(calibrators, Mapping):
        calibrators = load_calibrators(calibrators)
    if risk_model is not None and not isinstance(risk_model, DSPRiskModel):
        risk_model = DSPRiskModel.load(risk_model)
    foundation = _load_foundation(foundations.pop(), device, foundation_cache, foundation_checkpoint)
    metadata = {
        "name": name,
        "members": [str(path) for path in paths],
        "member_metadata": [metadata for _, metadata, _ in loaded],
    }
    return EnsemblePredictor(
        [model for model, _, _ in loaded],
        foundation,
        device=device,
        metadata=metadata,
        feature_spec=feature_spec,
        calibrators=calibrators,
        risk_model=risk_model,
    )


def load_pretrained(
    name: str = DEFAULT_PRETRAINED,
    *,
    device: str | torch.device = "cuda",
    backend: BackendName | None = "auto",
    path: str | Path | None = None,
    foundation_cache: str | Path | None = None,
    foundation_checkpoint: str | Path | None = None,
) -> EnsemblePredictor | ThermoPredictor:
    """Load a packaged TIP ensemble.

    - ``name``: ``"tip-esen"`` (default) or ``"tip-painn"`` (faster) of the installed package, or a release such as
      ``"tip-esen-0p1"``. A release is looked up in the package directory (``TIPS_MODEL_DIR``) and beside it;
    - ``device``: torch device, e.g. ``"cuda"`` or ``"cpu"``;
    - ``backend``: message passing of TIP-PaiNN. ``"auto"`` uses the Triton kernel when it is available (CUDA GPU),
      ``"torch"`` never uses it, ``"triton"`` requires it and None keeps the setting of the bundle;
    - ``path``: load this single model bundle in place of ``name`` (see :func:`load_model`);
    - ``foundation_cache``: download folder of the UMA checkpoint (default: fairchem's cache);
    - ``foundation_checkpoint``: local UMA checkpoint file to use without a download (default: the environment
      variable ``TIPS_FOUNDATION_CHECKPOINT``).

    ``metadata["model_version"]`` of the returned predictor is the loaded release. The members of the level
    "experimental" are loaded on its first use. A missing level, calibrator or risk model in the package gives a
    warning and is skipped.
    """

    if path is not None:
        if _VERSIONED_NAME.fullmatch(name):
            raise ValueError("A versioned model name cannot be combined with a single bundle path.")
        return load_model(
            path,
            device=device,
            backend=backend,
            foundation_cache=foundation_cache,
            foundation_checkpoint=foundation_checkpoint,
        )
    entry = _pretrained_entry(name)
    members = entry.members
    for member in members:
        if not (member / "config.json").is_file():
            if entry.version:
                raise FileNotFoundError(
                    f"{entry.name} is missing {member / 'config.json'}. Check the installation of TIP "
                    f"{entry.version} and TIPS_MODEL_DIR."
                )
            raise FileNotFoundError(missing_package_message(member.parent.parent.parent))
    if entry.overlays:
        if all(any((p / o.config_filename).is_file() for o in OVERLAYS.values()) for p in entry.overlays):
            members = entry.overlays
        else:
            warnings.warn(f"{entry.name}: overlays {entry.overlays[0].parent} not found; skipped", stacklevel=2)
    artifacts: dict[str, Path | None] = {}
    sources = (
        ("calibrators", entry.calibrators),
        ("overlay calibrators", entry.overlay_calibrators if members is entry.overlays else None),
        ("risk_model", entry.risk_model),
    )
    for kind, artifact in sources:
        artifacts[kind] = artifact if artifact is not None and artifact.is_file() else None
        if artifact is not None and artifacts[kind] is None:
            warnings.warn(f"{entry.name}: {kind} {artifact} not found; skipped", stacklevel=2)
    calibrators: dict[str, IntervalCalibrator] = {}
    for kind in ("calibrators", "overlay calibrators"):
        if artifacts[kind] is not None:
            calibrators.update(load_calibrators(artifacts[kind]))
    predictor = load_ensemble(
        members,
        device=device,
        backend=backend,
        foundation_cache=foundation_cache,
        foundation_checkpoint=foundation_checkpoint,
        calibrators=calibrators,
        risk_model=artifacts["risk_model"],
        feature_spec=entry.feature_spec,
        name=entry.name,
    )
    if entry.block_features_dtype is not None:
        predictor.block_features_dtype = getattr(torch, entry.block_features_dtype)
    if entry.package_dir is not None:
        predictor._melting_model_path = entry.package_dir / "melting_model.npz"
        predictor.metadata["model_version"] = entry.version
    if entry.experimental is not None:
        missing = entry.experimental.missing()
        if missing:
            warnings.warn(f"{entry.name}: experimental level {missing[0]} not found; skipped", stacklevel=2)
        else:
            predictor._add_level_layer("experimental", entry.experimental, backend)
    return predictor
