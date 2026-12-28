# Quasi-harmonic labels (`tips.labels.qha`)

`tips.labels.qha` uses the potential `uma-s-1p1` to compute quasi-harmonic (QHA) free energies of a crystal structure.
It produced the QHA training labels of TIP 0.1. Install it with `uv sync --extra labels`.

## Running

```bash
# one shard per GPU
python -m tips.labels.qha run structures.parquet --output out --shard 3/16

# out/nodes.parquet, out/materials.parquet, out/materials.jsonl
python -m tips.labels.qha collect out
# out/outputs.parquet
python -m tips.labels.qha outputs out \
    --temperatures 300,1000,2000 --pressures 0,10,20,40
# nodes in the layout of the data pack
python -m tips.labels.qha pack out qha_nodes.parquet
# input of the MD labels and of a training cache
python -m tips.labels.qha dataset out md-input --melting-model melting_model.npz
```

- `structures.parquet` has the columns `material_id`, `numbers`, `positions`, `cell`, and optionally
  `compression_floor`. `run` also reads ASE files with one material per frame, but only Parquet keeps the positions at
  full precision.
- `compression_floor` is the lowest linear strain of a material (see [Protocol](#protocol)). `--floors FILE` reads it
  from a separate Parquet table with `material_id` and `compression_floor`. The floors of the training labels are in
  [`qha/compression_floors.parquet`](data_card.md) of the data pack.
- Finished materials in `out/materials/<id>/` are skipped, so a shard can be restarted.
- `--checkpoint` uses a local copy of the UMA checkpoint. Its sha256 is checked.
- Set `OMP_NUM_THREADS=1`. The Rust backend of Phonopy uses `RAYON_NUM_THREADS` threads.
- To reduce memory use, lower `model.force_batch_atoms` in a copy of `configs/labels/qha.yaml` and pass the copy with
  `--protocol`.
- GPU forces are not bitwise reproducible, so repeated runs differ slightly. The differences are largest at volumes
  with soft modes.
- `dataset` writes the input of the [MD labels](labels_md.md#inputs) and of the [training
  datasets](training.md#datasets). Melting temperatures come from `--melting-points FILE` (material id to K) or from
  `--melting-model`, the `melting_model.npz` of the model package.

In Python:

```python
from tips.labels.qha import load_protocol
from tips.labels.qha.calculator import MaterialModel
from tips.labels.qha.engine import run_material

protocol = load_protocol()
settings = protocol["model"]
model = MaterialModel(
    settings, "cuda", batch_atoms=settings["force_batch_atoms"]
)
result = run_material("mp-149", atoms, protocol, model)
result["nodes"], result["material"]
```

## Protocol

The settings are in `configs/labels/qha.yaml`.

**Model.** `uma-s-1p1` in FP32 with task `omat`, charge 0, and spin 0. The mixture-of-experts weights are merged for
the composition of each material.

**Symmetry.** spglib finds the space group with tolerances of $10^{-4}$, $10^{-3}$, and $10^{-2}$ Å. The tolerance is
$10^{-3}$ Å if all three agree and $10^{-4}$ Å otherwise. The space group is fixed in all relaxations.

**Relaxation at zero pressure.** BFGS with a maximum step of 0.05 Å first relaxes the positions to 0.02 eV/Å (at most
60 steps), then positions and cell to 1 meV/Å (at most 900 steps). Both relaxations are repeated up to four times
until two results agree within 0.1 meV/atom, a volume fraction of $10^{-4}$, 0.01 Å, and a cell shape change of
$10^{-3}$. Stresses must be below 0.05 GPa.

**Volumes.** The relaxed cell (the center) is strained isotropically from −12% to +6% linear strain in steps of 1% (19
volumes, 0.68–1.19 $V_0$). A floor extends the compression of a material to a lower strain, down to −25%. In the
training labels, the floor is the strain at which the static pressure reaches about 50 GPa. At each volume, the cell
shape and atoms are relaxed (at most 600 steps), starting from its neighbor closer to the center.

**Phase check.** If an atom moves by more than 0.01 Å between neighboring volumes or the cell shape changes by more
than 0.01, both volumes are relaxed again in the reverse direction with tighter settings. The branch of connected
volumes continues if only the cell shape changed or if the reverse path returns to the same structures (within
0.1 meV/atom, 0.01 Å, a cell shape change of $10^{-3}$, and a volume fraction of $10^{-4}$). The branch ends at a jump
to another structure or a loss of symmetry. If the check is inconclusive, it ends one volume earlier. Every volume
must keep the space group of the input or a supergroup. A failed relaxation inside the branch makes the material fail.

**Supercell.** The smallest supercell for which all volumes have face heights and lattice translations of at least
22 Å, with at most 2400 atoms. If none fits, the most compressed volumes are left without phonons.

**Phonons.** Phonopy computes the phonons from displacements of ±0.005 Å. If the center has a mode below −0.02 THz,
the other volumes are skipped. The force constants are symmetrized. If they still violate the acoustic sum rule (ASR)
by more than $10^{-12}$ eV/Å$^2$, they are projected onto it.

**Thermal sums.** The sums run over the positive modes of an even Monkhorst–Pack mesh without $\Gamma$. The spacing is
at most 1/120 Å$^{-1}$ (without the factor $2\pi$). The temperatures are 0–4000 K in steps of 5 K:

$$F_\mathrm{vib}(T) = \sum_{q\nu,\ \omega > 0} w_q \left[\frac{\hbar\omega_{q\nu}}{2} + k_\mathrm{B} T \ln\left(1 - e^{-\hbar\omega_{q\nu}/k_\mathrm{B}T}\right)\right] \Big/ \Big(N_\mathrm{at} \sum_q w_q\Big).$$

**Stable volumes.** A volume is stable if the corrections for the ASR are within the bounds `phonons.asr_bounds` and
no mode is below −0.02 THz. The training labels use three looser criteria (column `node_class_relative_asr`):

- The largest correction is at most 0.433 times the RMS force constant. This replaces the absolute bounds on the
  correction.
- The translational sum after symmetrization is at most $10^{-11}$ eV/Å$^2$.
- Modes down to −0.3 THz are accepted if at most 0.3% of the mode weight is not positive.

The free energy fit uses the contiguous stable volumes around the center. At least four are required.

**Gibbs free energy.** At each $(T, P)$ up to 40 GPa, a Vinet equation of state is fitted to
$E(V) + F_\mathrm{vib}(V, T) + PV$ at the nine volumes around the minimum. It gives $G$ (relative to the static energy
of the center), $V$, and $B$.

- $S$ is interpolated in volume, and $\alpha$ and $C_P$ are central differences in temperature.
- The fit uses the convex part of $E(V)$. It excludes volumes where the zero-point energy increases with volume by
  more than 0.5 meV/atom.
- A fit is accepted if the RMS residual is at most $5/\sqrt{9}$ meV/atom, $B \ge 5$ GPa, $V \le 1.25\,V_\mathrm{ref}$,
  $0 < B' \le 20$, and $B$ is 0.5–2 times the curvature of the data. States outside the range of volumes are masked.
- The classical harmonic free energy is $F = 3 k_\mathrm{B} T \ln(\theta_\mathrm{log}(V)/T)$, with
  $\theta_\mathrm{log}$ from the entropy at high temperature.

## Output

`nodes.parquet` has one row per volume. The metadata lists the 801 temperatures.

| Column | Meaning |
|---|---|
| `material_id`, `node_index`, `linear_strain` | sorted by strain |
| `volume_A3_per_atom`, `static_energy_eV_per_atom`, `static_pressure_GPa` | relaxed structure |
| `relaxation_valid`, `relaxation_converged`, `relaxation_chunks` | relaxation checks and number of repetitions |
| `phase_relation`, `phase_preserved`, `in_center_connected_branch` | phase check |
| `phonon_status` | `stable`, `unresolved`, `failed`, `skipped_center_gate`, `static_only`, or `outside_branch` |
| `node_class`, `node_class_relative_asr` | 1 stable, 0 unresolved, −2 skipped, −3 failed, −4 no phonons, null outside the branch |
| `minimum_frequency_THz`, `omitted_weight_fraction`, `negative_mode_count`, `within_frequency_tolerance` | soft modes |
| `strict_asr_passes`, `asr_projection`, `failed_checks`, `qc_*`, `decision_basis` | ASR checks |
| `zero_point_energy_eV_per_atom`, `integrated_mode_count_per_atom`, `log_mode_energy_sum_per_atom`, `mean_square_mode_energy_eV2` | moments of the mode energies |
| `f_vib_eV_per_atom`, `entropy_eV_per_atom_K`, `heat_capacity_cv_eV_per_atom_K` | 801 values each, null without phonons |
| `mesh`, `mesh_symmetry`, `n_ir_qpoints` | q-point mesh |
| `cell`, `positions` | relaxed structure (Å, row-major) |

`materials.parquet` has one row per material with the status, symmetry, supercell, and fitted volumes.
`materials.jsonl` has the full records. `outputs.parquet` has the columns `statistics` (`qh` quantum, `ch` classical),
`temperature_K`, `pressure_GPa`, `gibbs_residual_eV_per_atom`, `volume_A3_per_atom`, `entropy_eV_per_atom_K`,
`heat_capacity_cp_eV_per_atom_K`, `bulk_modulus_GPa`, and `thermal_expansion_1_per_K`. Invalid values are NaN.

`pack` writes the fitted volumes in the layout of [`qha/nodes.parquet`](data_card.md). For a material without a valid
fit range, it writes the longest run of at least four stable compressed volumes. `--center-only` leaves these
materials out. The released table was filtered further. For example, it has no such runs for low-dimensional
structures.
