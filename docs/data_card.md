# Data card: TIP 0.1 data pack

The TIP 0.1 data pack contains the training labels, a test set of Alexandria structures, and predictions for 4.1 million
database structures ([downloads](../README.md#downloads)). The measurements used in the fits are not included.
[experimental_data.md](experimental_data.md) describes the tables you need to provide.

## Which files you need

| Goal | Files |
|---|---|
| Train the base model and fit the r2SCAN level | `manifest.json`, `data/training/`, and `data/r2scan/` without `static.parquet` |
| Fit the electronic and magnetic heads | `data/experimental/`, the prepared training cache and a member of the base model |
| Evaluate on the external test set | `data/alexandria/` |
| Analyze the database predictions | the tables you need from `data/database/` |

[training.md](training.md) explains how to build the training inputs from these tables.

## Layout

```
manifest.json           path, SHA-256, size, part and row count of every file
data/
  training/             98,500 Materials Project structures and their labels
    structures.parquet
    qha/                nodes, materials, static_nodes, spectral_nodes,
                        polymorph_pairs
    md/                 states, anharmonic_targets, pressure_pairs,
                        polymorph_pairs, retention
  alexandria/           test set of 1,047 Alexandria structures
    structures.parquet
    qha/                nodes, materials
    md/                 states
  r2scan/               materials, harmonic, eos, static, static_targets,
                        static_baseline
  experimental/         exclusions, electronic, element_gamma, magnetic_sites
  database/             4.1 million structures, six files part-NNN.parquet
                        in each folder
    structures/         relaxed structures
    predictions/        levels pbe and r2scan at zero pressure, 300-2000 K
    experimental/       level experimental at zero pressure, 300-2000 K
    zero_pressure/      0 K values and values at fixed volume
    pressure_grid/      0-40 GPa, 0-2000 K
```

## Conventions

- **Files.** All tables are Parquet files. Their metadata contains the schema version (`tips_pack_schema`, now 1) and
  the temperatures of array columns (`temperatures_K`). Float16 columns need pyarrow 15 or later.
- **Units.** Energies, volumes and entropies are per atom, and J/(K mol) is per mole of atoms.
- **Energy scale.** Energies are on the scale of `uma-s-1p1` unless noted. The r2SCAN teachers and the r2scan level
  each have their own scale, so compare energies only within one level.
- **Arrays.** Arrays are stored as flat lists, row by row. Positions are Cartesian with the shape `[n_atoms × 3]`, and
  cells have the shape `[3 × 3]` with the lattice vectors as rows.
- **Levels.** `pbe` is the base level (`uma-s-1p1`), `r2scan` is fitted to the teachers `pet-omatpes-l` and
  `uma-s-1p2p1-ft-r2scan`, and `experimental` is fitted to measurements.
- **Statistics.** In column names, `qh` is the quantum harmonic free energy, as in the QHA labels, and `q` adds the
  learned anharmonic term.

The tables below omit these common columns:

| Column | Unit | Meaning |
|---|---|---|
| `material_id` | | Materials Project ID (`mp-149`), or in `data/alexandria` the `structure_id` of the database tables |
| `a`, `b` | | `material_id` of the two structures of a pair |
| `split` | | `train` (88,650 structures), `validation` (4,925) or `test` (4,925) |
| `weight` | | training weight |
| `atomic_numbers`, `pbc` | | atomic numbers in site order, and periodic boundary conditions |
| `temperature_K`, `pressure_GPa` | K, GPa | pressure is positive in compression |
| `volume_A3_per_atom` | Å³/atom | |
| `log_phonon_energy` | | $\langle \ln(\hbar\omega / \mathrm{eV}) \rangle$ over the phonon density of states |

## Training data (`data/training`)

### `structures.parquet`

Materials Project structures relaxed with `uma-s-1p1` at fixed space group.

| Column | Unit | Meaning |
|---|---|---|
| `positions_A`, `cell_A` | Å | structure at zero strain, as in the labels and the training cache |
| `relaxed_input_positions_A`, `relaxed_input_cell_A` | Å | input of the QHA label engine, for recomputing labels |
| `cluster_id`, `cluster_size` | | representative and size of the cluster of similar structures. Each cluster is in a single split |
| `distance_to_representative` | | structural distance to the representative |
| `has_qha` | | the structure has QHA labels (68,572 structures) |

The label engine symmetrizes and relaxes its input again, which moved about 3,900 structures by more than 10⁻³ Å. For
420 structures the pack has no QHA, MD, static or spectral data.

### `qha/nodes.parquet`

The quasi-harmonic (QHA) labels. Each row (node) is a structure relaxed with `uma-s-1p1` at fixed volume and space
group, with its harmonic phonons. The free energies are

$$F(V, T) = E_\mathrm{static}(V) + F_\mathrm{vib}(V, T), \qquad G(T, P) = \min_V [F(V, T) + PV],$$

where the minimum must lie within the volumes of the nodes. Each structure in the table has at least four consecutive
stable nodes, and unstable nodes are left out.

| Column | Unit | Meaning |
|---|---|---|
| `node` | | index of the node, 0 for the smallest volume |
| `linear_strain` | | $\epsilon$ in $V / V_0 = (1 + \epsilon)^3$, with $V_0$ the volume at zero strain |
| `static_energy_eV_per_atom`, `static_pressure_GPa` | eV/atom, GPa | |
| `minimum_frequency_THz` | THz | lowest phonon frequency, negative if imaginary. Nodes down to −0.3 THz count as stable |
| `f_vib_eV_per_atom` | eV/atom | $F_\mathrm{vib}$ with the zero-point energy at 0, 5, …, 4000 K |
| `entropy_eV_per_atom_K` | eV/(K atom) | entropy on the same grid |
| `extension_run` | | later run that computed the node (`compression_arm_to_40GPa`, `expansion_arm_to_Veq`, `centre_gated_arms`, `retried_failed_centre`), null for the main run |
| `extension_new_volume` | | true if that run added this volume, false if it only computed the phonons |

### `qha/materials.parquet`

| Column | Unit | Meaning |
|---|---|---|
| `has_qha`, `node_count` | | the structure has QHA labels, and its number of nodes |
| `fit_domain` | | `centre` if the nodes include zero strain, `off-centre` if all are compressed (1,260 structures), null without QHA labels |
| `reference_energy_eV_per_atom` | eV/atom | static energy at zero strain. The training targets are $G$ minus this energy |
| `center_class` | | phonons at zero strain: `stable` or `unresolved` (imaginary modes or a failed check) |
| `lowest_frequency_THz` | THz | lowest phonon frequency at zero strain, null for 232 structures |
| `melting_estimate_K` | K | melting temperature predicted from the chemical formula by the Materials Project melting model |
| `cold_volume_A3_per_atom`, `cold_bulk_modulus_GPa`, `cold_bulk_derivative` | Å³/atom, GPa, 1 | equilibrium volume, bulk modulus and its pressure derivative from a Vinet fit to the static energies |
| `cold_eos_valid` | | the Vinet fit is reliable. Ignore its values where this is false |
| `compression_termination_GPa` | GPa | pressure at which the structure changes phase in the static compression, null if it does not |
| `md_upweighted` | | the MD states of the structure have a higher training weight |

### `qha/compression_floors.parquet`

The lowest strain computed for the 19,570 structures that need more than 12% linear compression to reach a static
pressure of 50 GPa. `python -m tips.labels.qha run --floors` reads this table.

| Column | Unit | Meaning |
|---|---|---|
| `compression_floor` | | linear strain at which the static pressure is about 50 GPa, not below −0.25 |

### `qha/static_nodes.parquet`

Static compression curves up to 40 GPa for 95,538 structures. A curve starts at zero strain, or at the first
compressed node if the pressure at zero strain is negative. `enthalpy_eV_per_atom` is $E + PV$ minus
`reference_energy_eV_per_atom` of `qha/materials.parquet`.

### `qha/spectral_nodes.parquet`

Moments of the phonon spectrum between −5 and 45 GPa for 82,812 structures with stable phonons at zero strain.

| Column | Unit | Meaning |
|---|---|---|
| `center` | | the node is at zero strain |
| `mean_phonon_energy_eV`, `mean_square_phonon_energy_eV2` | eV, eV² | $\langle \hbar\omega \rangle$ and $\langle (\hbar\omega)^2 \rangle$ |
| `entropy_eV_per_atom_K` | eV/(K atom) | harmonic entropy at 50, 100, 200 and 300 K |

### `qha/polymorph_pairs.parquet`

Pairs of structures with the same formula and similar static energies.

| Column | Unit | Meaning |
|---|---|---|
| `near_degeneracy_meV` | meV/atom | smallest $\lvert G_b - G_a \rvert$ over the temperatures of the QHA labels at $P = 0$, or 0 if $G_b - G_a$ changes sign |
| `valid_temperatures` | | number of temperatures at which both labels are valid. If it is 0, `near_degeneracy_meV` is infinite |

### `md/states.parquet`

Classical Gibbs free energies of 84,269 structures from Frenkel–Ladd integration with the microUMA potential, an
alchemical transfer to `uma-s-1p1`, and NPT runs for the volume. The table has no enthalpies.

| Column | Unit | Meaning |
|---|---|---|
| `g_eV_per_atom`, `g_se_eV_per_atom` | eV/atom | $G(T, P)$ and its standard error |
| `v_A3_per_atom` | Å³/atom | mean NPT volume |
| `multi_state` | | the trajectory visited more than one basin (false in every row) |
| `unstable_input` | | the input structure is dynamically unstable at 0 K |
| `distorted` | | `unstable_input` is true and `shift_rms_ratio` is above 0.5, so the run sampled a distorted structure |
| `maximum_mean_site_displacement_A`, `maximum_atom_rms_displacement_A` | Å | largest shift of a mean site position from the input, and largest RMS displacement of an atom |
| `shift_rms_ratio` | | ratio of the two values above, all null if not recorded |
| `duplicate_scatter_meV` | meV/atom | difference in $G$ from another Materials Project entry with the same structure, null if there is none |

### `md/anharmonic_targets.parquet`

The anharmonic targets $G^\mathrm{MD} - G^\mathrm{ch}$, where $G^\mathrm{ch}$ is the classical harmonic Gibbs free
energy from the QHA labels. The rows are in the order of `states.parquet`. The columns `g_eV_per_atom`,
`g_se_eV_per_atom`, `multi_state`, `distorted` and `unstable_input` are copied from that table.

| Column | Unit | Meaning |
|---|---|---|
| `row` | | row number in `states.parquet`, from 0 |
| `t_mK`, `p_mGPa` | mK, mGPa | temperature and pressure as integers |
| `has_qha` | | the structure has a classical harmonic reference |
| `p_term_GPa`, `above_p_term` | GPa | `compression_termination_GPa` (infinite if null), and whether the pressure is above it |
| `clean` | | `has_qha` is true, `multi_state` and `above_p_term` are false, $T \le 4000$ K and $P \le 40$ GPa |
| `fit_valid`, `inside_grid` | | the harmonic free energy could be computed, and its volume is within the volumes of the nodes |
| `g_cqha_eV_per_atom`, `v_cqha_A3_per_atom` | eV/atom, Å³/atom | $G^\mathrm{ch}$ and the volume at its minimum, null if `fit_valid` is false |
| `f_anh_eV_per_atom` | eV/atom | $G^\mathrm{MD} - G^\mathrm{ch}$ |
| `target_eV_per_atom` | eV/atom | `f_anh_eV_per_atom` where `clean`, `fit_valid` and `inside_grid` are true, null elsewhere |

### `md/pressure_pairs.parquet`, `md/polymorph_pairs.parquet`

`pressure_pairs.parquet` compares a structure at $P$ and at zero pressure (`dg_`, `v0_`, `v_`).
`polymorph_pairs.parquet` contains two structures with the same formula at the same $T$ and $P$ (`g_a_`, `g_b_`).

| Column | Unit | Meaning |
|---|---|---|
| `dg_eV_per_atom`, `dg_se_eV_per_atom` | eV/atom | $G(T, P) - G(T, 0)$ and its standard error |
| `v0_A3_per_atom`, `v_A3_per_atom` | Å³/atom | mean volumes at zero pressure and at $P$ |
| `multi_state` | | as in `states.parquet` |
| `g_a_eV_per_atom`, `g_b_eV_per_atom` | eV/atom | $G$ of the structures `a` and `b` |

### `md/retention.parquet`

Whether NPT runs at increasing temperature kept the input structure, for 98,009 materials. `retention` is `always
kept`, `kept, lost hot (melting etc.)`, `re-entrant (lost cold, kept hot)`, `never kept: distorts cold, melts hot`,
`never kept: distorts at all T` or `never kept: melts/other`. The re-entrant structures are dynamically stabilized
phases.

## Alexandria test set (`data/alexandria`)

The test set is a random sample of the Alexandria structures in `data/database/structures`, stratified by the number
of elements. None of them has a duplicate in the Materials Project, and 554 are in chemical systems that the training
set does not contain. All have three-dimensional bonding networks and contain only elements from the training set. The
labels were computed with the methods and settings of the training labels. Structures with unstable phonons at zero
strain are left out.

| Column of `structures.parquet` | Unit | Meaning |
|---|---|---|
| `source_id` | | Alexandria ID |
| `formula`, `chemsys` | | reduced formula and chemical system (`Fe-O`) |
| `nsites`, `n_elements` | | number of atoms in the cell and of elements |
| `new_chemsys` | | no training structure has this chemical system |
| `e_hull_source_eV_per_atom` | eV/atom | energy above the Alexandria convex hull |
| `window` | | range of `e_hull_source_eV_per_atom`, `le0.1` or `0.1-0.2` |
| `space_group` | | space group number of the relaxed structure |
| `positions_A`, `cell_A`, `relaxed_input_positions_A`, `relaxed_input_cell_A` | Å | as in the training table |

- `qha/nodes.parquet` has the columns of the training table except `extension_run` and `extension_new_volume`.
- `qha/materials.parquet` has the columns `has_qha`, `fit_domain`, `node_count`, `reference_energy_eV_per_atom`,
  `center_class`, `lowest_frequency_THz` and `melting_estimate_K` of the training table. Here the melting estimate is
  the value that `predict(melting=True)` reports at $P = 0$.
- `md/states.parquet` has the columns `g_eV_per_atom`, `g_se_eV_per_atom` and `multi_state` (true for 141 of 791
  states). It covers 388 structures at zero pressure, with up to three temperatures between 100 K and 1.2 times the
  melting estimate.

## r2SCAN level (`data/r2scan`)

The r2scan level is fitted to differences between a teacher and `uma-s-1p1` in the same cell. `pet-omatpes-l` covers
all training structures. `uma-s-1p2p1-ft-r2scan` covers nonmagnetic structures without f electrons.

### `materials.parquet`

| Column | Unit | Meaning |
|---|---|---|
| `composition_key` | | composition as `Z:fraction` pairs |
| `chemical_class` | | `oxide`, `halide`, `chalcogenide`, `pnictide`, `intermetallic`, `element` or `other` |
| `group` | | `f-electron`, `magnetic` or the chemical class, whichever applies first |
| `element`, `magnetic`, `f_block` | | the structure is an element, has a magnetic composition, or contains f-block elements |
| `teacher`, `teacher_reason` | | teacher first assigned to the structure, and the reason |
| `routed_teacher`, `routed_reason` | | teacher used in the fit, and the reason. It differs from `teacher` for 862 structures |
| `qha_main_run` | | the structure has QHA labels from the main run |
| `pbe_gruneisen` | | Grüneisen parameter $-\mathrm{d}\langle\ln\hbar\omega\rangle/\mathrm{d}\ln V$ of `uma-s-1p1`, NaN without stable neighboring nodes |

### `harmonic.parquet`

Harmonic phonon results for each `model` at one volume. The `uma-s-1p1` row is the zero-strain node of the QHA labels.
Each teacher uses the same cell and relaxes the positions.

| Column | Unit | Meaning |
|---|---|---|
| `ok` | | the calculation finished. Values are NaN otherwise |
| `teacher_valid` | | the model applies to the structure |
| `stable` | | the lowest frequency is at least −0.02 THz. For `uma-s-1p1`, the stability label of the QHA run |
| `stable_loose` | | at most 0.3% of the modes are below −0.3 THz |
| `pressure_GPa` | GPa | NaN in every row |
| `zero_point_energy_eV_per_atom` | eV/atom | |
| `modes_per_atom` | | modes per atom with positive frequency, 3 if all modes are stable |
| `minimum_frequency_THz` | THz | lowest phonon frequency |
| `omitted_weight_fraction`, `imaginary_weight_fraction` | | fraction of modes left out of the thermal sums and fraction below −0.3 THz, null for `uma-s-1p1` |
| `f_vib_298_eV_per_atom` | eV/atom | $F_\mathrm{vib}$ at 298.15 K |
| `entropy_298_J_per_K_mol`, `heat_capacity_cv_298_J_per_K_mol` | J/(K mol) | $S$ and $C_V$ at 298.15 K |
| `f_vib_eV_per_atom` | eV/atom | $F_\mathrm{vib}$ at 5, 10, …, 4000 K (without 0 K) |
| `entropy_eV_per_atom_K`, `heat_capacity_cv_eV_per_atom_K` | eV/(K atom) | $S$ and $C_V$ on the same grid |

### `eos.parquet`

Vinet fits to static energies for 77,982 structures. The prefix `r2scan_` marks the `teacher` (equal to
`routed_teacher`), and `pbe_` marks `uma-s-1p1`.

| Column | Unit | Meaning |
|---|---|---|
| `r2scan_volume_A3_per_atom`, `pbe_volume_A3_per_atom` | Å³/atom | equilibrium volume $V_0$ |
| `r2scan_bulk_modulus_GPa`, `pbe_bulk_modulus_GPa` | GPa | bulk modulus $B_0$ |
| `r2scan_bulk_derivative`, `pbe_bulk_derivative` | | pressure derivative $B'$ |
| `r2scan_fit_rms_meV`, `pbe_fit_rms_meV` | meV/atom | RMS residual of the fit |
| `r2scan_gruneisen_log`, `pbe_gruneisen_log` | | Grüneisen parameter of `log_phonon_energy` |
| `eos_ok` | | both fits are reliable |
| `dln_volume`, `dln_bulk_modulus`, `d_bulk_derivative`, `d_gruneisen_log` | | teacher minus `uma-s-1p1` for $\ln V_0$, $\ln B_0$, $B'$ and the Grüneisen parameter |

### `static.parquet`, `static_targets.parquet`

`static.parquet` contains the static results of each teacher (`model`) in the `uma-s-1p1` cell.
`static_targets.parquet` contains the targets of the static energy fit. It copies the `pet-omatpes-l` rows of
`static.parquet`, updates `valid` and adds `target_eV_per_atom` and the columns after it.

| Column | Unit | Meaning |
|---|---|---|
| `pbe_energy_eV_per_atom` | eV/atom | energy of `uma-s-1p1` |
| `energy_eV_per_atom` | eV/atom | energy of the teacher minus the reference energies of the atoms |
| `reference_sum_eV` | eV/cell | sum of these reference energies, 0 for `pet-omatpes-l` |
| `pressure_GPa`, `max_force_eV_per_A` | GPa, eV/Å | pressure and largest force of the teacher |
| `relaxation_energy_eV_per_atom` | eV/atom | energy decrease when the teacher relaxes the positions, null if the teacher does not apply |
| `hubbard` | | the PBE energy is a +U energy (O or F with V, Cr, Mn, Fe, Co, Ni, Mo or W) |
| `valid` | | the teacher applies to the structure. In `static_targets.parquet`, the target is valid (97,428 structures) |
| `target_eV_per_atom` | eV/atom | relaxed r2SCAN energy minus PBE energy from `pet-omatpes-l`. Differences between polymorphs are from `uma-s-1p2p1-ft-r2scan` where it applies |
| `baseline_eV_per_atom`, `baseline_elements_eV_per_atom` | eV/atom | baseline from the element constants below, with and without the +U part |
| `target_delta_eV_per_atom` | eV/atom | `target_eV_per_atom` minus `baseline_eV_per_atom` |
| `target_pressure_GPa` | GPa | pressure target, equal to minus `pressure_GPa` |
| `gate_weight`, `gated` | | `gate_weight` is 0 for all-metal compositions and 1 for others. `gated` is false in every row |
| `fit_excluded` | | benchmark polymorph left out of the static energy fit (782 structures) |

### `static_baseline.parquet`

Element constants of the baseline. For atomic fractions $x_i$ the baseline is $\sum_i x_i b_i$, plus $\sum_i x_i u_i$
for structures with `hubbard` true.

| Column | Unit | Meaning |
|---|---|---|
| `atomic_number`, `element` | | |
| `baseline_eV_per_atom`, `hubbard_eV_per_atom` | eV/atom | $b_i$ and $u_i$. `hubbard_eV_per_atom` is null for elements without a +U correction |

## Computed inputs of the experimental level (`data/experimental`)

`exclusions.parquet` lists the `material_id` of 14 structures to leave out of the electronic and magnetic fits.

### `electronic.parquet`, `element_gamma.parquet`

`electronic.parquet` contains electronic entropies of 45,944 structures from GGA and GGA+U densities of states of the
Materials Project (rigid bands, 0.05 eV Gaussian smearing). Use only the rows with `supported` true. The others also
contain values. `element_gamma.parquet` contains Sommerfeld coefficients of 26 elements.

| Column | Unit | Meaning |
|---|---|---|
| `supported` | | the entropy is a valid label (36,252 structures) |
| `unsupported_reason` | | `ok` for supported rows, or `ionic_magnetic_gga_metal`, `f_at_ef`, `nm_dos_magnetic_ground_state`, `spurious_weak_moment` or `afm_computed_fm` |
| `electronic_entropy_J_per_K_mol` | J/(K mol) | entropy at 0, 50, …, 4000 K |
| `element`, `source` | | element, and the structures its coefficient comes from |
| `gamma_mJ_per_K2_mol` | mJ/(K² mol) | Sommerfeld coefficient |

### `magnetic_sites.parquet`

Magnetic moments from CHGNet 0.3.0 for every site of the training structures.

| Column | Unit | Meaning |
|---|---|---|
| `site`, `atomic_number` | | site index from 0 in the order of `training/structures.parquet`, and its atomic number |
| `chgnet_moment_muB` | μ_B | moment predicted by CHGNet |
| `moment_muB` | μ_B | corrected moment $\beta$ for the magnetic entropy $R \ln(1 + \beta)$, equal to $2J$ for lanthanides |
| `oxidation_state` | | oxidation state used in the correction, NaN if none |
| `rule` | | correction applied: `below_threshold`, `chgnet`, `lanthanide_J`, `lanthanide_trivalent`, `eu_divalent`, `ni_cu_2plus`, `ni_metal`, `nonmetal_zero` or `actinide_chgnet` |

## Database (`data/database`)

Parts 000–003 are Alexandria, 004 the Materials Project and 005 OQMD. Join the tables by `structure_id`, because they
do not all cover the same structures. The predictions are ensemble means of TIP-eSEN. In column names, `<level>` is
`pbe` or `r2scan`, `<stat>` is `qh` or `q`, and `<T>` is 300, 400, …, 2000 K.

Columns that start with `flags_` are bitmasks of the values below. A bit is set if any member of the ensemble is
affected. Flagged predictions can be far off, so check the flags before you use a value.

| Value | Meaning |
|---|---|
| 1, 2, 4 | mechanically unstable ($\partial V / \partial P \ge 0$), $V \le 0$, $C_P < 0$ |
| 8 | the free energy has no minimum in volume |
| 16 | $T > 1.5\,T_\mathrm{m}$ |
| 32, 64 | the minimum is at the limit of the volume search, the free energy is not convex at the minimum |
| 128 | $V$, $B$ and $\alpha$ are unreliable, while $G$ and $S$ remain usable |
| 256, 512 | $S < 0$, a value is not finite |

### `structures/part-NNN.parquet`

4,136,679 structures relaxed with `uma-s-1p1` at fixed space group. All but 6,848 were selected within 0.2 eV/atom of
the convex hull of their source database. Relaxation results are null for the 2,314 failed relaxations.

| Column | Unit | Meaning |
|---|---|---|
| `structure_id`, `source`, `source_id` | | ID (`mp-149`, `alexandria-agm002142177`), source (`alexandria`, `mp` or `oqmd`) and ID in the source |
| `formula`, `chemsys`, `nsites` | | reduced formula, chemical system and number of atoms in the cell |
| `fractional_coordinates`, `cell_A` | 1, Å | relaxed structure |
| `e_hull_source_eV_per_atom` | eV/atom | energy above the hull in the source database, null for 17 Materials Project structures |
| `window` | | range of `e_hull_source_eV_per_atom`, from `le0.1` (which includes the 17 null values) to `gt1.0` |
| `theoretical` | | the entry has no ICSD structure. Null outside the Materials Project |
| `status` | | `ok` or `relax_failed` |
| `relax_converged`, `relax_steps`, `relax_max_force_eV_per_A` | eV/Å (force) | convergence, number of steps and largest final force |
| `symmetry_tolerance_A` | Å | tolerance of the space group constraint, null if there was none |
| `space_group_source`, `space_group` | | space group number before and after relaxation |
| `volume_source_A3_per_atom` | Å³/atom | volume before relaxation |
| `relaxation_energy_eV_per_atom` | eV/atom | energy decrease in the relaxation |
| `uma_energy_eV_per_atom` | eV/atom | static energy of the relaxed structure |
| `mp2020_correction_eV_per_atom` | eV/atom | Materials Project 2020 correction. Add it to `uma_energy_eV_per_atom` to get the static hull energy at level pbe |
| `mp2020_run_type` | | run type assumed by the correction, `GGA` or `GGA+U` |
| `duplicate_group`, `duplicate_count` | | ID and size of the group of likely duplicates. Members have the same formula and space group, energies within 2 meV/atom and volumes within 1% |
| `duplicate_representative` | | true for one structure of each group (3,719,786 structures) |
| `known` | | the structure or one of its duplicates is a Materials Project entry with an ICSD structure |
| `hull_selection` | | `hulls` for the 3,637,045 structures used to build the convex hulls of the paper (the hull structures). The others were left out as `duplicate`, `near_identical` (energies within 1 meV/atom of a hull structure), `screened` (outlier in the static energy), `outside_window` or `relax_failed` |
| `near_identical_to` | | for `near_identical`, the hull structure that represents it |
| `passed_static_screen` | | true for `hulls` and `near_identical`, false for all others |
| `dimensionality` | | dimensionalities of the bonded components (`3D`, `2D`, `03D` for 0D and 3D, …) |

### `predictions/part-NNN.parquet`

Predictions at zero pressure for the 4,134,365 relaxed structures. $S$, $C_P$ and $V$ are rounded to a relative
precision of $6 \times 10^{-5}$.

| Column | Unit | Meaning |
|---|---|---|
| `G_<level>_<stat>_<T>` | eV/atom | Gibbs free energy |
| `S_<level>_<stat>_<T>`, `Cp_pbe_<stat>_<T>` | J/(K mol) | entropy and heat capacity at constant pressure |
| `V_pbe_<stat>_<T>` | Å³/atom | volume |
| `B_pbe_<stat>_300`, `alpha_pbe_<stat>_300` | GPa, 10⁻⁵/K | bulk modulus and volumetric thermal expansion |
| `flags_<level>_<stat>_<T>` | | flags 1 to 16 |
| `hw68_G_<level>_qh_<T>`, `hw95_G_<level>_qh_<T>` | eV/atom | half-widths of the calibrated 68% and 95% intervals of $G$ |
| `hw68_G_pbe_q_<T>`, `hw95_G_pbe_q_<T>` | eV/atom | the same for `q`, NaN except for hull structures |
| `dsp_probability`, `dsp_flag` | | probability that the structure is a dynamically stabilized phase, and whether this probability is at least 0.1 |
| `instability_gate` | | probability that the structure is dynamically unstable at 0 K, NaN if it is not in `zero_pressure`. The hulls treat values of 0.5 and above as unstable |
| `low_dimensional` | | layered, chain or molecular structure |
| `melting_estimate_K` | K | estimated melting temperature $T_\mathrm{m}$ |

The hulls do not use the calibration given in the metadata key `instability_gate`.

### `experimental/part-NNN.parquet`

Predictions at the experimental level and zero pressure with `q` statistics, for the same rows as `predictions`.

| Column | Unit | Meaning |
|---|---|---|
| `static_experimental_eV_per_atom` | eV/atom | static energy at this level minus `uma_energy_eV_per_atom` |
| `gth_experimental_<T>` | eV/atom | zero-point and thermal part of $G$, without the static part above |
| `S_experimental_<T>` | J/(K mol) | entropy |
| `flags_experimental_<T>` | | flags 1 to 8 |
| `outside_compound_range`, `element_reference_unsupported` | | the level is less reliable for this structure ([validity flags](model_card.md#validity)) |

The Gibbs free energy is the sum of `uma_energy_eV_per_atom` from `structures`, `static_experimental_eV_per_atom` and
`gth_experimental_<T>`.

### `zero_pressure/part-NNN.parquet`

Predictions at zero pressure for 3,717,591 structures, one from each duplicate group and all hull structures. Here and
in `pressure_grid`, the `gth_` columns contain $G$ minus `uma_energy_eV_per_atom`. At level r2scan they include
`r2scan_static_eV_per_atom`.

| Column | Unit | Meaning |
|---|---|---|
| `r2scan_static_eV_per_atom` | eV/atom | static energy at level r2scan minus `uma_energy_eV_per_atom` |
| `gth_<level>_<stat>_0` | eV/atom | value at 0 K, with the zero-point energy |
| `gth_<level>_qh_fixed_volume_0`, `gth_<level>_qh_fixed_volume_<T>` | eV/atom | value at the static volume, without thermal expansion |
| `flags_<level>_<stat>_0` | | flags at 0 K |
| `hw68_G_<level>_qh_0`, `hw95_G_<level>_qh_0` | eV/atom | half-widths of the 68% and 95% intervals at 0 K |

### `pressure_grid/part-NNN.parquet`

Predictions with `q` statistics for the 814,268 hull structures in the chemical systems of known compounds and their
subsystems. The columns with `<level>` have the shape `[19 temperatures × 24 pressures]`. The temperatures are 0 K and
300–2000 K in steps of 100 K, and the pressures (`pressures_GPa` in the metadata) are 0–5 GPa in steps of 1 GPa and
6–40 GPa in steps of 2 GPa.

| Column | Unit | Meaning |
|---|---|---|
| `known` | | as in `structures` |
| `tm_K` | K | estimated melting temperature at the 24 pressures |
| `gth_<level>_q` | eV/atom | $G$ minus `uma_energy_eV_per_atom` |
| `S_<level>_q` | J/(K mol) | entropy |
| `flags_<level>_q` | | flags, computed with $T_\mathrm{m}$ at the same pressure |
| `hw68_G_pbe_q_P0`, `hw95_G_pbe_q_P0` | eV/atom | half-widths of the 68% and 95% intervals at $P = 0$ and 300–2000 K |

The pack does not contain the spread among ensemble members. At nonzero pressure it has no intervals and no `qh`
results. Use `tips` to compute them.

## Sources and licenses

- Materials Project structures, densities of states, and magnetic data: CC BY 4.0. A. Jain et al., APL Mater. 1, 011002
  (2013).
- Alexandria structures: CC BY 4.0. J. Schmidt et al., Sci. Data 10, 101 (2023).
- OQMD structures: CC BY 4.0. S. Kirklin et al., npj Comput. Mater. 1, 15010 (2015).

The tables in the data pack are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), so cite the
source databases when you use the data.
