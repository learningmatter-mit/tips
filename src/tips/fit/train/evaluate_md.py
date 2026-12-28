"""Evaluate a checkpoint on the MD pressure pairs and MD states of a split.

    python -m tips.fit.train.evaluate_md --config CONFIG --checkpoint RUN/best --output OUT.parquet

For each pair the pressure response G(T, P) - G(T, 0) is compared with the UMA-corrected Frenkel-Ladd value and the
volumes with the NPT volumes.  For each state the Gibbs residual G - E_reference is compared, written to
OUT_states.parquet.  The MD is classical, so a model with an anharmonic head is queried in the classical mode 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tips.data import CachedQHADataset
from tips.fit import catalog
from tips.fit.train.benchmark_predict import evaluate_item, load_model
from tips.model.constants import QUERY_MODE_CLASSICAL_PHYSICAL, QUERY_MODE_QUANTUM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, help="default: the config's provider.md_pairs_path")
    parser.add_argument("--states", type=Path, help="default: the config's provider.md_states_path")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    config = catalog.experiment_config(args.config)
    for key, name in (("pairs", "md_pairs_path"), ("states", "md_states_path")):
        if getattr(args, key) is None:
            if not config.provider.get(name):
                raise SystemExit(f"--{key}: the config names no provider.{name}")
            setattr(args, key, Path(config.provider[name]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(config, args.checkpoint, device)
    mode = QUERY_MODE_CLASSICAL_PHYSICAL if model.config.anharmonic else QUERY_MODE_QUANTUM

    pairs = pd.read_parquet(args.pairs)
    pairs = pairs[pairs.split == args.split]
    by_material = {m: g for m, g in pairs.groupby("material_id")}
    states = pd.read_parquet(args.states) if args.states.exists() else None
    states_by_material = {}
    if states is not None:
        states_by_material = {m: g for m, g in states[states.split == args.split].groupby("material_id")}
    dataset = CachedQHADataset(
        config.cache_root,
        split=args.split,
        query_grid="raw",
        sidecar_root=config.sidecar_root,
        l2_root=config.l2_root,
        layers_root=config.layers_root,
        as_torch=True,
    )
    rows, state_rows = [], []
    for index, row in enumerate(dataset.rows):
        group = by_material.get(row["material_id"])
        state_group = states_by_material.get(row["material_id"])
        if group is None and state_group is None:
            continue
        item = dataset[index]
        n_pairs = 0 if group is None else len(group)
        t_parts, p_parts = [], []
        if group is not None:
            t_parts.append(np.repeat(group.temperature_K.to_numpy(), 2))
            p_parts.append(
                np.stack((np.zeros(n_pairs), group.pressure_GPa.to_numpy()), axis=1).reshape(-1)
            )
        if state_group is not None:
            t_parts.append(state_group.temperature_K.to_numpy())
            p_parts.append(state_group.pressure_GPa.to_numpy())
        t = torch.tensor(np.concatenate(t_parts), dtype=torch.float32)
        p = torch.tensor(np.concatenate(p_parts), dtype=torch.float32)
        out = evaluate_item(model, item, t, p, mode, device)
        g_all = out.gibbs_residual_eV_per_atom.double().cpu().numpy()
        v_all = out.volume_A3_per_atom.double().cpu().numpy()
        if group is not None:
            g = g_all[: 2 * n_pairs].reshape(-1, 2)
            v = v_all[: 2 * n_pairs].reshape(-1, 2)
            frame = group.copy()
            frame["dg_pred"] = g[:, 1] - g[:, 0]
            frame["v0_pred"] = v[:, 0]
            frame["v_pred"] = v[:, 1]
            rows.append(frame)
        if state_group is not None:
            frame = state_group.copy()
            reference = float(item["qha_reference_energy_eV_per_atom"])
            frame["g_residual"] = frame.g_eV_per_atom - reference
            frame["g_residual_pred"] = g_all[2 * n_pairs :]
            frame["v_state_pred"] = v_all[2 * n_pairs :]
            state_rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output)
    summary = {"mode": mode, **summarize_pairs(result, args.split)}
    if state_rows:
        result = pd.concat(state_rows, ignore_index=True)
        result.to_parquet(args.output.with_name(args.output.stem + "_states.parquet"))
        summary.update(summarize_states(result, args.split, mode))
    print(json.dumps(summary))


def summarize_pairs(result: pd.DataFrame, split: str) -> dict[str, float]:
    """Print the errors of the pairs per pressure bin and return the overall ones."""

    result["dg_err_meV"] = (result.dg_pred - result.dg_eV_per_atom) * 1e3
    result["v0_err_pct"] = (result.v0_pred / result.v0_A3_per_atom - 1) * 100
    result["v_err_pct"] = (result.v_pred / result.v_A3_per_atom - 1) * 100
    clean = result[~result.multi_state]
    bins = pd.cut(clean.pressure_GPa, [0, 10, 20, 30, 40])
    summary = clean.groupby(bins, observed=True).agg(
        pairs=("dg_err_meV", "size"),
        dg_median=("dg_err_meV", "median"),
        dg_mae=("dg_err_meV", lambda s: s.abs().mean()),
        dg_p90=("dg_err_meV", lambda s: s.abs().quantile(0.9)),
        v_median_pct=("v_err_pct", "median"),
        v_mae_pct=("v_err_pct", lambda s: s.abs().mean()),
    )
    print(
        f"{len(result)} pairs ({len(clean)} without multi-state flags) for "
        f"{result.material_id.nunique()} {split} materials"
    )
    print(summary.round(3).to_string())
    return {
        "dg_mae_meV": float(clean.dg_err_meV.abs().mean()),
        "dg_median_meV": float(clean.dg_err_meV.median()),
        "v0_mae_pct": float(clean.v0_err_pct.abs().mean()),
        "v0_median_pct": float(clean.v0_err_pct.median()),
        "v_mae_pct": float(clean.v_err_pct.abs().mean()),
    }


def summarize_states(st: pd.DataFrame, split: str, mode: int) -> dict[str, float]:
    """Print the errors of the states per pressure and temperature bin and return the overall ones."""

    st["g_err_meV"] = (st.g_residual_pred - st.g_residual) * 1e3
    st["v_err_pct"] = (st.v_state_pred / st.v_A3_per_atom - 1) * 100
    st = st[~st.multi_state]
    by = st.groupby(
        [
            pd.cut(st.pressure_GPa, [-0.1, 0.0, 10, 20, 30, 40]),
            pd.cut(st.temperature_K, [0, 500, 1000, 2000, 4000]),
        ],
        observed=True,
    ).agg(
        states=("g_err_meV", "size"),
        g_median=("g_err_meV", "median"),
        g_mae=("g_err_meV", lambda x: x.abs().mean()),
        v_median_pct=("v_err_pct", "median"),
    )
    print(f"absolute G - E_ref at {len(st)} {split} states (mode {mode}), by P and T bin:")
    print(by.round(2).to_string())
    return {
        "state_g_mae_meV": float(st.g_err_meV.abs().mean()),
        "state_g_median_meV": float(st.g_err_meV.median()),
        "state_g_mae_P0_meV": float(st.g_err_meV[st.pressure_GPa == 0].abs().mean()),
        "state_v_mae_pct": float(st.v_err_pct.abs().mean()),
    }


if __name__ == "__main__":
    main()
