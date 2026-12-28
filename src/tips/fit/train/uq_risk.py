"""The probability p_dsp that a structure is a dynamically stabilized phase, from frozen UMA embeddings.

    python -m tips.fit.train.uq_risk --cache CACHE_ROOT --output TABLE.parquet

Such phases distort in cold MD and return at high temperature.  The spread of an ensemble underestimates their errors,
so tips.fit.train.uq widens the intervals with p_dsp.  A gradient-boosted classifier on pooled embeddings of the input
structure is trained on the cache's training split.  Its scores of training materials are out of fold, grouped by
structural cluster, and an isotonic fit to them turns a score into p_dsp.  The labels are the datasets
tip-0p1/reentrant-materials and tip-0p1/npt-categories.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tips.fit import catalog

POSITIVES = catalog.at("tip-0p1/reentrant-materials")  # ids of the dynamically stabilized materials
LABELED = catalog.at("tip-0p1/npt-categories")  # indexed by the ids of the materials with a label
DEFAULT_TABLE_DIR = catalog.at("tip-0p1/risk-tables")
FOLDS = 5


def pooled_features(cache_root: Path) -> tuple[pd.Index, np.ndarray]:
    """Material ids and features: the invariant embedding, the mean of the l = 0 node channels and the mean norm of the
    l = 1 channels."""

    manifest = json.loads((cache_root / "manifest.json").read_text())
    ids, feats = [], []
    for entry in manifest["chunks"]:
        chunk = cache_root / entry["path"]
        names = np.load(chunk / "material_ids.npy").astype(str)
        invariant = np.load(chunk / "invariant_embedding.npy").astype(np.float32)
        ptr = np.load(chunk / "node_ptr.npy").astype(np.int64)
        node = np.load(chunk / "node_embeddings.npy").astype(np.float32)
        counts = np.diff(ptr).astype(np.float32)[:, None]
        scalar = np.add.reduceat(node[:, 0, :], ptr[:-1], axis=0) / counts
        vector = np.add.reduceat(np.linalg.norm(node[:, 1:, :], axis=1), ptr[:-1], axis=0) / counts
        ids.extend(names)
        feats.append(np.hstack([invariant, scalar, vector]))
    return pd.Index(ids, name="material_id"), np.vstack(feats)


def split_table(cache_root: Path) -> pd.DataFrame:
    manifest = json.loads((cache_root / "manifest.json").read_text())
    table = pq.read_table(
        cache_root / manifest["split_manifest"],
        columns=["material_id", "representative_id", "split", "has_qha"],
    ).to_pandas()
    return table.drop_duplicates("material_id").set_index("material_id")


def _classifier(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=seed
    )


def build_risk_table(cache_root: Path, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Out-of-sample scores and p_dsp of every material of the cache, and a summary of their skill."""

    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold

    mats, x = pooled_features(cache_root)
    splits = split_table(cache_root).reindex(mats)
    positive = set(POSITIVES.read_text().split())
    has_label = mats.isin(pd.read_parquet(LABELED).index) | mats.isin(list(positive))
    y = mats.isin(list(positive)).astype(int)
    split = splits["split"].to_numpy()
    train = (split == "train") & has_label
    score = np.full(len(mats), np.nan)

    groups = splits["representative_id"].to_numpy()
    for fit_idx, oof_idx in GroupKFold(n_splits=FOLDS).split(x[train], y[train], groups[train]):
        rows = np.flatnonzero(train)
        model = _classifier(seed).fit(x[rows[fit_idx]], y[rows[fit_idx]])
        score[rows[oof_idx]] = model.predict_proba(x[rows[oof_idx]])[:, 1]
    model = _classifier(seed).fit(x[train], y[train])
    score[~train] = model.predict_proba(x[~train])[:, 1]

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(score[train], y[train])
    table = pd.DataFrame(
        {
            "material_id": mats,
            "split": split,
            "has_qha": splits["has_qha"].to_numpy(),
            "risk_score": score,
            "p_dsp": iso.predict(score),
            "label_reentrant": np.where(has_label, y, -1),
        }
    )
    summary: dict = {"cache_root": str(cache_root), "folds": FOLDS, "features": int(x.shape[1])}
    for name in ("train", "validation", "test"):
        sel = (split == name) & has_label
        if sel.sum() and 0 < y[sel].sum() < sel.sum():
            summary[name] = {
                "materials": int(sel.sum()),
                "base_rate": float(y[sel].mean()),
                "auc": float(roc_auc_score(y[sel], score[sel])),
                "average_precision": float(average_precision_score(y[sel], score[sel])),
                "scored": "out_of_fold" if name == "train" else "train_model",
            }
    return table, summary


def default_table_path(cache_root: Path) -> Path:
    manifest = json.loads((Path(cache_root) / "manifest.json").read_text())
    digest = str(manifest.get("configuration_digest", "nodigest"))[:12]
    split_name = Path(manifest.get("split_manifest", "split")).stem
    return DEFAULT_TABLE_DIR / f"dsp_risk-{Path(cache_root).name}-{digest}-{split_name}.parquet"


def load_or_build(cache_root: Path) -> pd.DataFrame:
    """The risk table of a cache, built and stored with its summary on first use."""

    path = default_table_path(cache_root)
    if path.exists():
        return pd.read_parquet(path)
    table, summary = build_risk_table(Path(cache_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return table


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: dsp_risk-<cache>-*.parquet in tip-0p1/risk-tables")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    output = args.output or default_table_path(args.cache)
    table, summary = build_risk_table(args.cache, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
