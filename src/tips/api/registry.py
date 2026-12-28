"""The packaged models: TIP-eSEN and TIP-PaiNN of the model package in ``MODEL_DIR``, and versioned model names.

The package holds, per trunk (``esen``, ``painn``)::

    base/m0..m4             the ensemble members (level pbe)
    r2scan/m0..m9           r2SCAN overlays; m<k> loads on base/m<k mod 5>
    experimental/m0..m9     experimental adapters; m<k> loads on r2scan/m<k>
    calibrators/<level>/    interval calibrators
    risk_model.npz          the classifier of dynamically stabilized phases

and at its top ``melting_model.npz`` and ``manifest.json`` (:mod:`tips.package`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tips import api

from ..checkpoint import OVERLAYS, load_model_bundle
from ..features import FeatureSpec
from ..model import BackendName, ThermoModel
from ..package import MODEL_DIR, MODEL_NAME, install, read_manifest


@dataclass(frozen=True, slots=True)
class ExperimentalLayer:
    """The members of the level "experimental": adapter ``adapters[i]`` loads on the r2SCAN overlay ``overlays[i]``.

    ``calibrators`` holds interval calibrators of quantities derived from predictions: S_298, C_P(T), thermal Gibbs
    energies and the formation enthalpy at 298 K. ``predict`` does not apply them. Load them with
    :func:`tips.uncertainty.load_calibrators`.
    """

    adapters: tuple[Path, ...]
    overlays: tuple[Path, ...]
    calibrators: Path | None = None

    def missing(self) -> list[Path]:
        """The adapter and overlay directories without their configuration file."""

        files = [(path, OVERLAYS["experimental"].config_filename) for path in self.adapters]
        files += [(path, OVERLAYS["r2scan"].config_filename) for path in self.overlays]
        return [path for path, name in files if not (path / name).is_file()]

    def load(
        self, device: str | torch.device, backend: BackendName | None
    ) -> tuple[list[ThermoModel], list[dict[str, Any]]]:
        """The members and their bundle metadata."""

        loaded = [
            load_model_bundle(adapter, device=device, backend=backend, base_bundle=overlay)
            for adapter, overlay in zip(self.adapters, self.overlays, strict=True)
        ]
        return [model for model, _ in loaded], [metadata for _, metadata in loaded]


@dataclass(frozen=True, slots=True)
class PretrainedEnsemble:
    """The files and settings of a packaged ensemble (an entry of ``PRETRAINED_MODELS``).

    ``overlays`` holds one r2SCAN overlay directory per member. When present they are loaded in place of ``members``,
    since an overlay includes its base member, and ``overlay_calibrators`` is added to ``calibrators``.
    """

    name: str
    members: tuple[Path, ...]
    feature_spec: FeatureSpec
    calibrators: Path | None = None
    risk_model: Path | None = None
    overlays: tuple[Path, ...] = ()
    overlay_calibrators: Path | None = None
    experimental: ExperimentalLayer | None = None
    # Precision of the UMA block features: "float16", "float32" or None (float16, as in the training caches).
    block_features_dtype: str | None = None
    package_dir: Path | None = None
    version: str | None = None

    def __post_init__(self) -> None:
        if self.block_features_dtype not in (None, "float16", "float32"):
            raise ValueError(f"block_features_dtype must be float16, float32 or None: {self.block_features_dtype!r}")


# Inputs of the packaged models: final-layer UMA embeddings, UMA blocks 0-2, l = 2 channels, Voronoi reference volumes.
MODEL_FEATURES = FeatureSpec(
    cutoff_A=6.0, layer_blocks=(0, 1, 2), l2=True, reference_volumes=True
)
BASE_MEMBERS = 5
EXPERIMENTAL_MEMBERS = 10


def _packaged_model(
    directory: Path, trunk: str, manifest: Mapping[str, Any], *, name: str | None = None
) -> PretrainedEnsemble:
    """The model of ``trunk`` in the package ``directory``."""

    root = directory / trunk
    calibrators = root / "calibrators"
    return PretrainedEnsemble(
        name=name or f"tip-{trunk}",
        package_dir=directory,
        version=manifest.get("version"),
        members=tuple(root / "base" / f"m{b}" for b in range(BASE_MEMBERS)),
        feature_spec=MODEL_FEATURES,
        calibrators=calibrators / "pbe" / "calibrators.json",
        risk_model=root / "risk_model.npz",
        overlays=tuple(root / "r2scan" / f"m{b}" for b in range(BASE_MEMBERS)),
        overlay_calibrators=calibrators / "r2scan" / "calibrators.json",
        experimental=ExperimentalLayer(
            adapters=tuple(root / "experimental" / f"m{k}" for k in range(EXPERIMENTAL_MEMBERS)),
            overlays=tuple(root / "r2scan" / f"m{k}" for k in range(EXPERIMENTAL_MEMBERS)),
            calibrators=calibrators / "experimental" / "calibrators.json",
        ),
        block_features_dtype=(manifest.get("block_features_dtype") or {}).get(trunk, "float32"),
    )


_MANIFEST = read_manifest(MODEL_DIR)
MODEL_VERSION: str = str(_MANIFEST.get("version", "unknown"))
_TRUNKS = {"tip-esen": "esen", "tip-painn": "painn"}
PRETRAINED_MODELS: dict[str, PretrainedEnsemble] = {
    name: _packaged_model(MODEL_DIR, trunk, _MANIFEST) for name, trunk in _TRUNKS.items()
}
DEFAULT_PRETRAINED = "tip-esen"
# One base member of the default model, for load_model.
DEFAULT_PRETRAINED_DIR = PRETRAINED_MODELS[DEFAULT_PRETRAINED].members[0]


_VERSIONED_NAME = re.compile(r"tip-(esen|painn)-([0-9]+(?:p[0-9]+)+)")


def _pretrained_entry(name: str) -> PretrainedEnsemble:
    """The packaged model ``name``. A versioned name ("tip-esen-0p1") is looked up in MODEL_DIR and beside it."""

    match = _VERSIONED_NAME.fullmatch(name)
    release = f"tip-{match.group(2)}" if match else MODEL_NAME
    if (match or name in _TRUNKS) and api.MODEL_DIR == MODEL_DIR and release == MODEL_NAME and install():
        manifest = read_manifest(MODEL_DIR)
        PRETRAINED_MODELS.update({n: _packaged_model(MODEL_DIR, trunk, manifest) for n, trunk in _TRUNKS.items()})
    if not match:
        if name not in PRETRAINED_MODELS:
            raise KeyError(
                f"unknown pretrained model {name!r}. Use one of {sorted(PRETRAINED_MODELS)} "
                "or a versioned name such as 'tip-esen-0p1'."
            )
        return PRETRAINED_MODELS[name]

    trunk, tag = match.groups()
    version = tag.replace("p", ".")
    directory = api.MODEL_DIR
    manifest = read_manifest(directory)
    if manifest.get("version") != version and directory.name != f"tip-{tag}":
        directory = directory.parent / f"tip-{tag}"
        manifest = read_manifest(directory)
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(
            f"{name} requires TIP {version}. Install it at {directory} or set TIPS_MODEL_DIR "
            "to its package directory before importing tips."
        )
    if manifest.get("version") != version:
        raise ValueError(
            f"{name} requires TIP {version}, but {directory / 'manifest.json'} "
            f"declares version {manifest.get('version')!r}."
        )
    return _packaged_model(directory, trunk, manifest, name=name)
