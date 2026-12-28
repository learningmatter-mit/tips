# Experimental data for the fits

The experimental level (`python -m tips.fit.experimental`) and the alloy fit (`python -m tips.fit.alloy`) are
fitted to measurements, which are not released, except for the Au-Pt phase diagrams. To run these fits, prepare the
datasets below and add them to your catalog ([training.md](training.md)). The electronic and magnetic heads need only
the computed tables that the data pack contains in `data/experimental/`.

## The experimental level

`experimental/targets` is a folder with the files below. Heat capacities and entropies are in J/(K mol) and enthalpies
and Gibbs free energies in kJ/mol, all per mole of atoms. Volumes are in Å³/atom, temperatures in K and pressures in
GPa. Columns in parentheses are optional, and columns that are not listed are ignored.

| File | Columns | Content |
|---|---|---|
| `polymorphs.parquet`, `structures.parquet` | `polymorph_id`, `chemical_system`, `fold`, `n_elements` (`metallic`, `magnetic`, `tips_split`) | structures with calorimetric data (`polymorphs`) and further structures (`structures`) |
| `calorimetric.parquet` | `polymorph_id`, `chemical_system`, `source`, `entry`, `phase`, `dataset_id`, `T`, `Cp_atom`, `S_atom`, `H_atom`, `H_inc_atom`, `H_ref_T`, `weight`, `poly_label_factor`, `s298_label_factor` (`formation_row`) | values at 1 bar: $C_P$, $S$, $H$ relative to the elements in their standard states, and $H(T) - H(T_\mathrm{ref})$. The row at `H_ref_T` gives a formation target unless `formation_row` is false |
| `volume.parquet` | `polymorph_id`, `chemical_system`, `T`, `P_GPa`, `V_A3_atom` | $V(T, P)$ |
| `cells.parquet` | `polymorph_id`, `T`, `V_A3_atom` (`train`, `score`) | volumes from measured unit cells at 1 bar, with flags for the rows to fit and to score |
| `pairs.parquet` | `source`, `chemical_system`, `polymorph_a`, `polymorph_b`, `kind`, `T_transition`, `T`, `P_GPa`, `dG_atom`, `row_weight` | $G_b - G_a$ of two polymorphs. Transition temperatures are scored where `kind` is `stable_path_transition` |
| `formation.parquet` | `polymorph_id`, `chemical_system`, `T`, `H_atom` (`weight`, `magnetic`) | additional formation enthalpies |
| `form_weights.parquet` | `polymorph_id`, `factor` (`source`) | weight factors for the formation targets from `calorimetric.parquet` (`source` is `tables`) and `formation.parquet` (`source` is `formation`) |
| `tie_metals.parquet` | `Z`, `polymorph_id` | standard-state structure of each element |
| `relax_symmetry.csv` | `polymorph_id`, `relax_group` (`converged`, `volume_ratio`) | outcome of the relaxation, used to group the errors |
| `eval_formation.parquet` | `polymorph_id`, `chemical_system`, `source`, `entry`, `T`, `H_atom`, `weight`, `magnetic`, `compound`, `clean`, `anion_class` | $H$ at 298.15 K relative to the elements, for evaluation only |
| `gibbs.parquet` | `polymorph_id`, `source`, `entry`, `phase`, `T`, `G_atom`, `weight` | $G(T)$ on the same reference, for evaluation only |
| `eval_transitions.parquet` | `source`, `polymorph_a`, `polymorph_b`, `T_transition` | transitions at zero pressure, for evaluation only |
| `rules/exclusions_eval.parquet` | `kind`, `action`, `drop_in`, `row_key`, `polymorph_id`, `dataset_id`, `source`, `entry`, `phase`, `T_lo`, `T_hi` | rows that the interval calibrators leave out |

- `chemical_system` joins the element symbols in alphabetical order with hyphens (`Ag-Cu`). `fold` is 0–4 and is the
  same for all structures of a chemical system. TIP 0.1 uses the SHA-256 hash of `chemical_system` modulo 5. Fold 0 is
  held out, and folds 1–4 are used for cross-validation.
- Exclusions apply where `drop_in` is `clean` and `action` is not `score_in_T`. If `kind` is `cal`, the calorimetric
  data from `T_lo` to `T_hi` are excluded. If `kind` is `formation`, `row_key` names the excluded row of
  `eval_formation.parquet` as `polymorph_id|source|entry|T`, with `T` rounded to two decimals.

The other datasets are:

| Dataset | Content |
|---|---|
| `experimental/features` | UMA features of all structures, in a file written by `torch.save`: a dictionary with the list `polymorph_id` and the fields that `model.features(structures)` returns, on the CPU |
| `experimental/tstar-networks` | networks for the magnetic ordering temperature, `tstar_{fold}.safetensors` for `cv1` to `cv4`, `final` and `all` |
| `experimental/transitions` | optional YAML file with phase transitions for the benchmark of the base model (fields in `tips.fit.train.benchmark_references`) |

The step that fits the interval calibrators reads the files listed under `tables` in the parent record
([training.md](training.md)). These are the files of `experimental/targets`.

## The alloy fit

A [config](alloys.md#fitting-to-measured-phase-boundaries) gives the measured compositions under `diagrams` or a table
under `measurements`. The configs of Ag-Cu and Al-Sc read `experimental/alloys/boundaries/boundaries.csv`, which is not
released. Your own table needs these columns:

| Column | Content |
|---|---|
| `system` | the two elements in the order of the config, such as `Ag-Cu` |
| `kind` | `binodal` or `solvus`. Other rows are ignored |
| `T_K` | temperature |
| `phase_1`, `x_1` | name of a phase and its atomic fraction of the second element |
| `phase_2`, `x_2` | the same for the coexisting phase. Leave `x_2` empty if it was not measured |

- The name of the phase rich in the first element must contain `<element>-rich`, e.g., `Ag-rich`. For a dilute alloy,
  give only the composition of the solid solution.
- The config selects the rows by temperature (`fit.T_K` and `heldout.T_K`). Each composition needs exactly one row at
  its temperature.
