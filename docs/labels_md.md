# Molecular dynamics labels (`tips.labels.md`)

`tips.labels.md` computes the classical anharmonic Gibbs free energies $G^\mathrm{c}(T, P)$ on the potential energy
surface of UMA (`uma-s-1p1`, task `omat`). The dynamics use microUMA, a faster potential distilled from UMA. An
alchemical switching step then corrects each free energy to UMA:

$$G^\mathrm{c} = G^{\mu}_\mathrm{FL} + \Delta G^{\mu \to \mathrm{UMA}},$$

where $\mu$ denotes microUMA and FL the Frenkel–Ladd method.

## Requirements

- One NVIDIA GPU per command (compute capability 7.0, 8.x or 9.0).
- microUMA ([downloads](../README.md#downloads)). Set `TIPS_MICROUMA_DIR` to its folder.
- The microUMA library, the LAMMPS plugin, and LAMMPS. Set `MICROUMA_CORE_LIBRARY`, `MICROUMA_PLUGIN`, and
  `LAMMPS_BIN` to their paths ([native build](native_build.md)).
- NVIDIA MPS, to run several replicas on one GPU.
- Optional: `nvalchemi-toolkit-ops` and `warp-lang` provide a GPU neighbor list, which speeds up the relaxations and
  the alchemical switching.

## Inputs

**QHA dataset.** Create it from the output of the [QHA labels](labels_qha.md):

```bash
python -m tips.labels.qha dataset QHA_OUT QHA_DATASET \
    --melting-model melting_model.npz
```

**States.** A file with one JSON object per line. Give `pressure_GPa` on all lines or on none:

```json
{"mpid": "mp-1039397", "temperature_K": 537.1375}
{"mpid": "mp-104", "temperature_K": 206.0608}
```

Without `--state-list`, `campaign init` draws five temperatures per material. The training labels used
`--melting-point-factor 1.2 --seed-by-formula`: temperatures from 100 K to 1.2 times the melting temperature, and the
same states for all polymorphs of a formula. `--pressure-range-gpa 0 40` also draws a pressure for each state.

## Commands

```bash
# Frenkel-Ladd free energies with microUMA (settings of the training labels)
python -m tips.labels.md campaign init \
    --dataset QHA_DATASET --root RUN --state-list states.jsonl \
    --npt-timestep-fs 2 --timestep-fs 2 --hydrogen-timestep-fs 1 \
    --fl-langevin-gjf \
    --npt-equilibration-ps 10 --endpoint-equilibration-ps 2
python -m tips.labels.md campaign run-shard \
    --root RUN --stage npt [--shard I --shards N]
python -m tips.labels.md campaign collect-npt --root RUN
python -m tips.labels.md mps -- \
    python -m tips.labels.md campaign run-shard \
    --root RUN --stage fl [--shard I --shards N]
python -m tips.labels.md campaign collect-fl --root RUN

# correction from microUMA to UMA
python -m tips.labels.md alchemy-prepare \
    --campaign RUN --alchemy RUN-alchemy \
    --microuma-weights $TIPS_MICROUMA_DIR/omat-uma50.weights-v2.bin \
    --microuma-library $MICROUMA_CORE_LIBRARY \
    --uma-checkpoint uma-s-1p1
python -m tips.labels.md alchemy-run \
    --plan RUN-alchemy/states.json [--lane I --lanes N]

# one record per state, then quality flags
python -m tips.labels.md assemble \
    --campaign RUN --alchemy RUN-alchemy \
    [--campaign RUN2 --alchemy RUN2-alchemy] \
    --output dataset.jsonl
python -m tips.labels.md flag-outliers dataset.jsonl
```

- To use several GPUs, start one command per shard or lane. To resume an interrupted command, run it again.
- `mps` needs exactly one GPU in `CUDA_VISIBLE_DEVICES`.
- `alchemy-run` runs several states at once within the GPU memory given by `--memory-gib`.
- `--uma-checkpoint` takes a model name or a checkpoint file.
- `campaign run-task --index I` runs one task, and `campaign count --stage npt` prints the number of tasks.
- `fl run CONFIG` runs a single Frenkel–Ladd calculation. `switching` runs the ASE switching workflow by itself.

Each record of `dataset.jsonl` has these fields:

| Field | Meaning |
|---|---|
| `mpid`, `temperature_K`, `pressure_GPa` | material and state |
| `leg` | `zero-pressure` or `sampled-pressure` |
| `status`, `reason` | `complete`, or the failed stage and the [reason](#protocol) |
| `g_uma_eV_per_atom` | $G^\mathrm{c}$ |
| `g_microuma_eV_per_atom`, `g_microuma_standard_error_eV_per_atom` | $G^{\mu}_\mathrm{FL}$ and its standard error over three replicas |
| `delta_g_uma_minus_microuma_eV_per_atom` | $\Delta G^{\mu \to \mathrm{UMA}}$ |
| `fl_dissipation_eV_per_atom`, `alchemy_dissipation_eV_per_atom` | mean dissipation of each switching step |
| `atom_count` | atoms in the supercell |
| `npt_volume_A3_per_atom` | volume of the mean cell in the NPT run |
| `multi_state_candidate` | the standard deviation of the Frenkel–Ladd replicas exceeds 0.25 meV/atom, which suggests that they sampled several basins |
| `qc_outlier` | from `flag-outliers`: the correction at $P > 0$ differs by more than 100 meV/atom from the correction at $P = 0$. Give `flag-outliers` the datasets at zero and nonzero pressure together |

## Protocol

For each material and state $(T, P)$:

1. **Relaxation** with microUMA to 0.001 eV/Å at fixed space group. The volume is the QHA volume of the state. Without
   a QHA volume, the cell is relaxed at the pressure of the state.
2. **NPT equilibration** in LAMMPS, in a supercell with face heights of at least 22 Å and at most 2400 atoms. The cell
   keeps its crystal system. 10 ps of equilibration and two blocks of 20 ps of sampling.
3. **Spring calibration** at the mean cell with Grønbech-Jensen–Farago Langevin dynamics, 5 ps of equilibration and
   10 ps of averaging. Each symmetry orbit has the spring constant
   $k_i = 3 k_\mathrm{B} T / \langle \Delta r_i^2 \rangle$.
4. **Frenkel–Ladd switching** to the Einstein crystal and back with fixed center of mass. Three replicas, each with
   2 ps of equilibration and 30 ps of switching per direction on a ninth-order polynomial schedule.
5. **Alchemical switching** from microUMA to UMA in ASE with full-cell Martyna–Tobias–Klein $NPT$. One replica with
   1 ps of equilibration and 2 ps of switching per direction. UMA is evaluated every second step.

The time step is 2 fs, or 1 fs for materials with hydrogen.

A state is rejected if a check fails:

| Check | Limit | `reason` |
|---|---|---|
| Equilibrated volume | mean volumes of the two NPT blocks within 0.5%, strains within $2 \times 10^{-3}$, volume at most twice the initial one | `volume-block-drift`, `strain-block-drift`, `volume-runaway` |
| Atoms on their sites | mean displacement in NPT at most 0.3 Å (in the calibration, two atoms may reach 0.35 Å), and each atom closest to its own site in all steps | `mean-site-shift`, `site-identity`, `calibration-site-instability`, `switching-site-identity-loss` |
| Dissipation | at most 2 meV/atom on average in each switching step | `fl-dissipation`, `alchemy-dissipation` |
| Same structure | cell shear within the tilt limit of LAMMPS, volume in the alchemical step 0.5–2 times the initial one | `npt-cell-shear`, `volume-guard` |

The training tables are filtered further ([data card](data_card.md)).
