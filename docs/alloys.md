# Alloy thermodynamics

`tips.alloys` computes phase diagrams of binary fcc alloys with TIPs in three steps:

1. Relax homogeneous 108-atom fcc cells (random, short-range ordered, and ordered) with UMA and compute their free
   energies with a TIP at $P = 0$, $G(\sigma, T) = E_\mathrm{UMA}(\sigma) + N g(\sigma, T)$, for each configuration
   $\sigma$ of $N$ atoms.
2. Fit a cluster expansion to these free energies at each temperature (pairs on four fcc shells, local Redlich–Kister
   terms, and optional triangle and environment terms).
3. Sample large lattices with Monte Carlo. Flat-histogram walks in composition give the free energy $F(n)$ of a lattice
   with $n$ solute atoms and the two coexisting compositions. The Binder cumulants of the composition for two lattice
   sizes cross at the critical temperature. The order–disorder temperature is the midpoint of heating and cooling scans.

For a dilute alloy, the solubility limit in equilibrium with a competing phase follows from four relaxed cells, without
a cluster expansion.

## The config of an alloy

A YAML file describes an alloy. `configs/alloys/` contains the configs of the alloys in the paper: Au–Pt, Ag–Cu, and
Al–Sc. For another
alloy, write a new file there or anywhere else. The commands below take its name (`au-pt`) or its path as `--system`.
They need only the block `system`:

| Key in `system` | Content |
|---|---|
| `elements` | the two elements. $x$ is the atomic fraction of the second one |
| `lattice_A` | starting fcc lattice parameters of both elements (Å) |
| `features` | optional terms of the cluster expansion, `triangle` (`true` or `false`) and `environment` (0, 2, or 3) |
| `seed` | random seed of the 108-atom cells |
| `coverage` | temperatures `T_K` and numbers `n` of atoms of the second element for the additional cells |
| `phase` | for a dilute alloy: the competing phase, as arguments of `ase.spacegroup.crystal`. In this case, `lattice_A` has only the lattice parameter of the solvent, and the other keys are ignored |

The [fit](#fitting-to-measured-phase-boundaries) needs the other keys of the file.

## Computing a phase diagram

This example computes the Au–Pt miscibility gap and critical temperature. `relax` and `tipeval` need a GPU.

```bash
python -m tips.alloys.calibration.configs design \
    --system au-pt --out aupt_design.npz
python -m tips.alloys.calibration.relax \
    --system au-pt --cells aupt_design.npz --part design --out-dir cells/aupt/design
python -m tips.alloys.calibration.tipeval tables \
    --cells cells/aupt/design --level experimental --out tip-esen/tables/aupt_r1_experimental.npz

ARGS="--system au-pt --level experimental --model-dir tip-esen"
python -m tips.alloys.calibration.baselines fit $ARGS
python -m tips.alloys.calibration.baselines binodals $ARGS --temps 900 1000 1100 1200 1300
python -m tips.alloys.calibration.baselines tc $ARGS --temps 1400 1500 1600 1700 1800
```

- The folder `--model-dir` has the free energies of one model in `tables/`. The commands write `results/ce/` (cluster
  expansion and its cross-validated error), `results/mc/binodals_*.json` (coexisting compositions and free energy
  barriers), and `results/mc/tc_*.json` (cumulants and their crossings).
- `tipeval --model tip-painn` evaluates another model, and `--level pbe` another level.
- `baselines order $ARGS --x 0.25 0.5 0.75 --temps ...` gives order–disorder temperatures.
- `baselines fit --select` selects the terms in `features` by cross-validation.
- `--member k` uses one member in place of the ensemble mean.
- To improve the cluster expansion, sample more cells near the phase boundaries with `baselines coverage $ARGS --out
  aupt_r2.npz`. Relax and evaluate them as above (`--part r2`) and name the table `aupt_r2_experimental.npz`.
  `baselines fit` then uses both tables.

For the solubility limit of a dilute alloy:

```bash
python -m tips.alloys.calibration.dilute relax --system al-sc --out-dir cells/alsc/cells
python -m tips.alloys.calibration.tipeval tables \
    --cells cells/alsc/cells --level experimental --temps 750 800 850 900 \
    --out tip-esen/tables/alsc_experimental.npz
python -m tips.alloys.calibration.dilute score \
    --system al-sc --level experimental --model-dir tip-esen
```

`results/dilute/alsc_experimental.json` has the solubility from supercells of 108, 256, and 500 atoms.

## Monte Carlo with relaxed cells

Every proposed configuration of a 108-atom cell is relaxed and evaluated with the model, without a cluster expansion.

```bash
python -m tips.alloys.montecarlo.run_relaxed plan \
    --out RUN --temperature 1000 --weight tips --steps 2500 \
    --trunk tip-esen --species Au Pt --lattice-guess 4.17 3.97
python -m tips.alloys.montecarlo.run_relaxed walk --lockstep --run RUN
```

The defaults are level `pbe` and `"quantum"` statistics. Use `--level` and `--mode` to change them. To get $F(n)$ and
the coexisting compositions:

```python
from tips.alloys.montecarlo import estimator, relaxed

run = relaxed.load_run("RUN")
result = estimator.estimate(
    run.G("weight"),
    run.flip_records(burn_in=500),
    n_sites=run.n_sites,
    temperature_K=run.temperature_K,
)
```

## Fitting to measured phase boundaries

`tips.fit.alloy` fits a member of the level `experimental` to the measured phase boundaries of one alloy:

```bash
python -m tips.fit.alloy --alloy au-pt --trunk esen --name alloy-fit
```

`--alloy` names a config in `configs/alloys/`. For a file elsewhere, use `--config FILE`. The fit needs:

- **Relaxed cells** of the alloy, made with `relax` or `dilute relax` as above. They do not depend on the level.
- **Measured compositions** of the two phases. They are in the config (`diagrams`) or in a table (`measurements`). The
  config of Au–Pt has its diagrams. The [table](experimental_data.md#the-alloy-fit) for Ag–Cu and Al–Sc is not
  released.
- **The training data of the level `experimental`**, because the fit alternates with training steps on these data. A
  package built by `tips.fit.experimental` records them. The released package needs a [parent
  record](training.md#starting-from-another-model).

| Key | Content |
|---|---|
| `fit.cells` | folders of the relaxed cells |
| `fit.T_K` | temperatures of the fitted compositions (K) |
| `fit.sigma` | uncertainty of $\log_{10} x$ for a table (default 0.05). The uncertainty of `diagrams` is their standard deviation |
| `fit.size` | for a dilute alloy: number of atoms of the supercell, 108, 256, or 500 |
| `diagrams` | digitized phase diagrams, each with `gap` (rows of temperature and the two compositions, also at the temperatures of `heldout`) and optionally `critical` (temperature and composition of the critical point) |
| `measurements` | path of the table |
| `heldout.T_K` | temperatures of the compositions that are not fitted, only compared with the model |
| `boundaries` | the gap (`binodal_T`) and critical temperature (`tc_T`) that are computed before and after the fit, for each random seed in `seeds`. The default is the gap at the fitted and held-out temperatures |
| `loop` | changes to the schedule (`DEFAULT` in `tips.alloys.calibration.options`) |

| Step | What it does |
|---|---|
| `starts`, `select` | compute the loss of each member and select the member with the lowest loss |
| `fit` | alternates Monte Carlo sampling, gradient steps on the phase boundaries, and steps on the training data of the level `experimental` |
| `tables`, `expansion`, `mc`, `solvus` | compute free energies and phase boundaries before and after the fit |
| `report` | compares both models with the measurements in `report/report.md` |

- The results are in `RUNS/NAME/<alloy>/<trunk>/`. `before/` has the model before the fit, and `fitted/` the fitted
  model.
- `--member K` fits this member.
- [Running the jobs](training.md#running-the-jobs) describes the common options.

The released package does not contain the alloy models from the paper. To use your own fit in the commands above, pass
its `model.json` file to `tipeval`:

```bash
python -m tips.alloys.calibration.tipeval tables \
    --model RUNS/alloy-fit/au-pt/esen/fitted/model.json \
    --cells cells/aupt/design --level experimental --out fitted/tables/aupt_r1_experimental.npz
```
