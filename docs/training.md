# Training TIPs

Run the commands from the root of a Git checkout after `uv sync` and `source .venv/bin/activate`. The jobs run a
snapshot of the committed code, so commit your changes first.

| Fit | Command |
|---|---|
| Base model (level `pbe`) | `python -m tips.fit.base --config configs/base/tip-0p1.yaml --name base` |
| Level `r2scan` | `python -m tips.fit.r2scan --parent base --recipe configs/r2scan/tip-0p1.yaml --name r2scan` |
| Level `experimental` | `python -m tips.fit.experimental --parent r2scan --recipe configs/experimental/tip-0p1.yaml --name experimental` |
| [Alloy fit](alloys.md#fitting-to-measured-phase-boundaries) | `python -m tips.fit.alloy --alloy au-pt --trunk esen --name alloy-au-pt` |

- The first three fits write a model package to `MODELS/NAME`. The next fit takes this name as `--parent`. To predict
  with a package, set `TIPS_MODEL_DIR` to its folder.
- Names consist of lowercase letters, digits, dots, and hyphens and start with a letter or digit.
- To change a config, write a new file next to it that starts with `include: tip-0p1.yaml` and overrides single keys.
- The first two fits can be run from the data pack. The level `experimental` and the alloy fit also need
  [measured data](experimental_data.md). These data are not released.

## Training inputs from the data pack

`tips.fit.cache.from_pack` converts the data pack into the inputs of the base and r2SCAN fits. `PACK` is the folder of
the data pack ([needed files](data_card.md#which-files-you-need)). `DIR` is the output folder and must be an absolute
path. Keep `PACK` in place, because `DIR` refers to its tables in `data/experimental/`. The stage `labels` also copies
the risk and melting models of [TIP 0.1](../README.md#downloads).

```bash
python -m tips.fit.cache.from_pack --pack "$PACK" --out "$DIR" --stage labels
python -m tips.fit.cache.from_pack --out "$DIR" --stage cache \
    --shard 0 --shards 1  # GPU
python -m tips.fit.cache.from_pack --out "$DIR" --stage finalize
python -m tips.fit.cache.from_pack --out "$DIR" --stage targets
python -m tips.fit.cache.from_pack --out "$DIR" --stage queries \
    --seeds 42,43,44,45,46
python -m tips.fit.cache.from_pack --out "$DIR" --stage r2scan

export TIPS_CATALOG="$DIR/catalog.yaml" TIPS_DATA_ROOT="$DIR"
python -m tips.fit.base --config configs/base/tip-0p1.yaml --name base
python -m tips.fit.r2scan \
    --parent base --recipe configs/r2scan/tip-0p1.yaml --name r2scan
```

| Stage | Cost for all 98,500 structures | Output |
|---|---|---|
| `labels` | 1 min, CPU | splits, volume nodes, MD tables, and other targets from the pack, and `DIR/catalog.yaml` |
| `cache` | 385 chunks of up to 256 structures, GPU | graphs, UMA features, QHA labels, and Voronoi volumes |
| `finalize` | 1 min, CPU | manifests of the cache |
| `targets` | 0.5 core hours, CPU | fixed targets for the evaluation on the validation split. `--splits validation,test` adds the test split (6 core hours). Otherwise, the evaluation computes it |
| `queries` | 100 core hours per seed, CPU | $(T, P)$ states and QHA labels drawn during the training |
| `r2scan` | 1 min, CPU | inputs of the r2SCAN fit. Needs only `labels` |

- `cache` and `targets` can be split across jobs with `--shard I --shards N` (defaults from `SLURM_PROCID` and
  `SLURM_NTASKS`). Rerunning a command skips finished chunks.
- If the GPU runs out of memory, lower `--batch-size` (default 8 structures) and `--max-atoms` (default 4096 atoms,
  for the features of the intermediate blocks).
- For a small test, give a list of materials with `--materials IDS.txt` at the stage `labels`.
- `--stage all` runs all stages.

## Training steps

**Base.** Trains five members per trunk (seeds 42–46), evaluates them on the validation and test splits, and fits the
interval calibrators. To print the config of a member, run
`python -m tips.fit.base render --config configs/base/tip-0p1.yaml --trunk esen --member 0`. The benchmark against
measured phase transitions runs only if the dataset `experimental/transitions` is available.

**Level r2scan.** Fits corrections to static energies, phonon frequencies, volumes, and bulk moduli. It also fits the
interval calibrators. Member $k$ (0–9) has its own static energy networks (seed $42 + k$) on base member $k \bmod 5$.
Members 0–4 form the level `r2scan`. Members 5–9 are used only by the level `experimental`.

**Level experimental.** The first step trains the electronic and magnetic heads on computed data, once per base
member. The second step freezes these heads and fits ten adapters to the measurements, in cross-validation and on all
data. The interval calibrators are fitted to the held-out errors. The package contains the adapters fitted to all data.

- The electronic head is fitted to electronic entropies at 12 temperatures from 100 to 3500 K. The magnetic head is
  fitted to $\ln(1 + \beta)$ of the site moments $\beta$ in $\mu_\mathrm{B}$. Both use the training split without the
  14 materials in `exclusions.parquet`.
- If the electronic head does not apply to an atom outside an ionic environment, the atom gets a Sommerfeld term from
  elemental coefficients. This term is limited to 4 J/(K mol-atom).

The first step can be run without measurements. This example trains the heads for the first eSEN member. It needs the
stages `labels`, `cache`, `finalize`, and `r2scan` from above. For a quick test, append `--steps 3 --batch 64` to the
last command.

```bash
export TIPS_CATALOG="$DIR/catalog.yaml"
BASE=~/.cache/tips/models/tip-0p1/esen/base/m0
python -m tips.fit.level.extract_adapter_inputs \
    --members "$BASE" --out "$DIR/encoded/esen"
python -m tips.fit.adapter.distill_physics \
    --base "$BASE" --inputs "$DIR/encoded/esen/m0" --seed 42 \
    --targets "$DIR/tip-0p1/static-targets" --out "$DIR/physics/esen/m0" \
    --electronic "$PACK/data/experimental/electronic.parquet" \
    --magnetic "$PACK/data/experimental/magnetic_sites.parquet" \
    --exclusions "$PACK/data/experimental/exclusions.parquet"
```

## Running the jobs

A fit writes its plan and job list to `RUNS/NAME` and submits all jobs with their dependencies.

| Option | Effect |
|---|---|
| `--launcher slurm` (default) | submits with `sbatch`. `--profile FILE` or `TIPS_SLURM_PROFILE` names a file with the account, partition, and other settings of your cluster ([example](../launch/slurm.example.yaml)) |
| `--launcher local` | runs the jobs one after another on this machine |
| `--dry-run` | prints the jobs and writes nothing |
| `--smoke` | runs a few steps of each job and writes the package to `RUNS/NAME/package` |
| `--resume` | submits the steps whose outputs are missing |
| `--after JOBS` | waits for other Slurm jobs |
| `--trunks esen`, `--members 0,1` | restricts the fit to these trunks and members (0–4 for the base, 0–9 for the levels). The alloy fit takes `--trunk` and `--member` instead |
| `--code SNAPSHOT` | runs the jobs from an existing snapshot of the code |

`RUNS` and `MODELS` are the folders `runs` and `models` under `TIPS_DATA_ROOT`, or in the current folder if that
variable is not set. To use other folders, set `TIPS_RUNS_ROOT`, `TIPS_MODELS_ROOT`, or `TIPS_SNAPSHOTS_ROOT` (code
snapshots).

## Datasets

Configs refer to data by name. `data:NAME` is a dataset, and `data:NAME/sub/path` is a path in it. `TIPS_CATALOG`
points to a YAML file of `name: path` lines. A name that is not in this file resolves to `TIPS_DATA_ROOT/NAME`. Paths
can contain `{seed}`, `{trunk}`, or `{base_seed}`, which are filled in for each member.

`from_pack` creates all `tip-0p1/` datasets of the base and r2SCAN fits. To train on your own labels, build the
datasets of the base fit with the following modules of `tips.fit.cache` (`--help` lists their options). `CACHE` is the
folder of the training cache, `CONFIG` is a training config, and `ARCHIVE` is a QHA archive written by
`python -m tips.labels.qha dataset` ([QHA labels](labels_qha.md)). `MD` is a folder for the MD tables, and
`dataset.jsonl` is the output of `python -m tips.labels.md assemble` ([MD labels](labels_md.md)).

| Dataset `tip-0p1/...` | Content | Module and arguments |
|---|---|---|
| `training-cache`, `evaluation-cache` | graphs, UMA features, QHA labels, and splits | `prepare_cache extract --output-root CACHE --dataset-root ARCHIVE`, then `prepare_cache finalize --output-root CACHE` |
| `training-cache-sidecar` | Voronoi volumes and static equations of state | `build_sidecar --cache-root CACHE --sidecar-root OUT` |
| `training-cache-layers` | features of UMA blocks 0–2 | `build_layer_sidecar --cache-root CACHE --output-root OUT --dtype float32`, then again with `--finalize` |
| `training-cache-l2` | $l = 2$ channels of the UMA features | `build_l2_sidecar --cache-root CACHE --output-root OUT`, then again with `--finalize` |
| `training-cache-static-nodes` | relaxed volumes and energies under compression | `build_static_nodes --cache-root CACHE --dataset ARCHIVE --output OUT` |
| `training-cache-spectral-nodes` | moments of the phonon spectra | `build_spectral_nodes --cache-root CACHE --dataset ARCHIVE --output OUT` |
| `instability-labels` | lowest phonon frequency of each relaxed structure | `build_instability_labels --cache-root CACHE --records ARCHIVE/records.parquet --output OUT.parquet` |
| `md-tables/md_states.parquet` | MD free energies | `build_md_pairs MD/md_states.parquet --labels dataset.jsonl --cache-root CACHE --states` |
| `md-tables/md_pairs.parquet` | pairs of MD states at zero and nonzero pressure | `build_md_pairs MD/md_pairs.parquet --labels dataset.jsonl --cache-root CACHE` |
| `md-tables/polymorph_pairs.parquet` | MD states shared by two polymorphs | `build_polymorph_pairs MD/polymorph_pairs.parquet --md-states MD/md_states.parquet --cache-root CACHE` |
| `md-tables/qha_pairs.parquet` | polymorphs with QHA labels | `build_polymorph_pairs MD/qha_pairs.parquet --qha --cache-root CACHE --degeneracy-config CONFIG` |
| `md-anharmonic-targets` | MD minus classical harmonic free energies | `build_md_anharmonic_targets build --config CONFIG --output OUT`, then `merge` with the same arguments |
| `training-queries` | $(T, P)$ states and labels for each seed | `precompute_training_queries --config CONFIG --output OUT --max-resample-attempts 20 --fast` |
| `evaluation-cache` | fixed evaluation targets | `cache_fixed_targets --cache-root CACHE --split validation` |

The `evaluation-*` datasets have the same content for the evaluation cache. The released MD tables have a column
`weight` with the weight of each row (0–1). For tables without it, set `md_label_weight_column: null` in the config.
`cap_md_tables` copies MD tables and drops the rows above the maximum pressure of each material. `md-weight-materials`
lists materials whose MD labels get a higher weight. `risk-model` and `melting-model` are files of the model
package. The measured data are listed in [experimental_data.md](experimental_data.md).

## Starting from another model

A package built by `tips.fit.base`, `tips.fit.r2scan`, or `tips.fit.experimental` stores the inputs of the next fit in
`manifest.json`. For any other parent, such as the released package, pass these inputs in a JSON file with
`--parent-record FILE`. Its values are paths or dataset names (`data:NAME`).

Keys for `tips.fit.r2scan`:

| Key | Content |
|---|---|
| `package` | folder of the parent package |
| `runs` | training runs of the base members with their evaluations, as a pattern with `{trunk}` and `{seed}` |
| `inputs` | optional: adapter inputs of the base members (`tips.fit.level.extract_adapter_inputs`) |
| `invariants` | optional: UMA invariants for the overlay (`tips.fit.level.fit_overlay invariants`) |
| `experimental_record` | optional: record for the experimental fit, copied into the new package |

Keys for `tips.fit.experimental` and `tips.fit.alloy`:

| Key | Content |
|---|---|
| `package` | folder of the parent package (default `MODELS/PARENT`) |
| `tables` | scoring tables: `targets`, `cell_volumes`, `formation`, `form_weights`, `eval_transitions`, `relax_flags`, `structures`, `eval_formation`, `eval_gibbs` |
| `trunks.<trunk>.members` | for each member 0–9: `init_adapter`, `teacher_composition`, `distill_inputs` |
| `trunks.<trunk>.runs` | adapter runs (`cv`, `all`), one pattern per step with `{k}` (member) or `{q}` (seed). Used by the alloy fit |

`tips.fit.r2scan` writes `trunks.<trunk>.members`. If you add scoring data later, pass the other keys with
`--parent-record`, and keep the training cache and the adapter inputs. [experimental_data.md](experimental_data.md)
describes the tables.
