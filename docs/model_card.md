# Model card: TIP 0.1

TIP 0.1 predicts the Gibbs free energy $G(T, P)$ of a crystal from its relaxed structure. Volume, entropy, heat
capacity, bulk modulus, and thermal expansion are derivatives of $G$. The [paper](https://arxiv.org/abs/2608.14502)
reports the accuracy.

## Intended use

- Free energies and response functions of ordered crystalline solids at 0–40 GPa and up to the melting point, in place
  of quasi-harmonic (QHA) or molecular dynamics (MD) calculations with UMA.
- Screening of many structures for polymorph stability, metastability above the convex hull, and [phase
  boundaries](#correcting-phase-boundaries).
- Do not use TIP 0.1 for liquids, amorphous or molecular solids, surfaces, isolated molecules, or temperatures far above
  the melting point.

## Models and levels

| Model | Trunk | Notes |
|---|---|---|
| `tip-esen` (default) | two eSCN-MD blocks ($l_\max = m_\max = 2$, 256 sphere channels, 6 Å cutoff) | use it for defects and dilute solutes |
| `tip-painn` | PaiNN, 3 layers, width 512, 6 Å cutoff | faster |

Each model is an ensemble of five members trained from different seeds. The prediction is the mean of the members.

| Level | Fitted to | Members |
|---|---|---|
| `pbe` (default) | QHA and MD free energies computed with `uma-s-1p1` (PBE/PBE+U) | 5 |
| `r2scan` | r2SCAN-level potentials (`pet-omatpes-l`, `uma-s-1p2p1-ft-r2scan`), no experimental data | 5, each with a correction to `pbe` |
| `experimental` | measured thermochemistry. Only this level includes the electronic and magnetic entropy of metals | 10, each with a correction to `r2scan`, loaded on first use |

Both trunks use the atom embeddings of `uma-s-1p1`. $G$ is a sum of analytic terms for each atom:

- a Murnaghan equation of state,
- one Debye and two Einstein modes, whose frequencies depend on volume through Grüneisen parameters,
- a volume-dependent anharmonic term fitted to MD,
- an offset for dynamically unstable structures, scaled by the instability probability of the neighborhood of the
  atom.

At each $(T, P)$, $G$ is minimized over one strain that all atoms share.

## Usage

The [README](../README.md#quick-start) has a short example.

- `predict` needs structures relaxed at $P = 0$ with their space group fixed. `model.relax` does this with UMA (forces
  below 0.01 eV/Å, symmetry tolerance 0.01 Å).
- Structures must be periodic in three dimensions and contain only elements 1–99.
- `temperature_K` can be 0–4000 K and `pressure_GPa` can be 0–40 GPa. The outputs have the shape `[structure, T, P]`.
- Pass many structures in one call to `relax` or `predict`. This is much faster than one call per structure.

### Arguments of `predict`

| Argument | Effect |
|---|---|
| `statistics` | treatment of the nuclei, see the next table |
| `level` | `"pbe"` (default), `"r2scan"`, or `"experimental"` |
| `properties` | `"all"` or any of `"gibbs_free_energy"` (always returned), `"volume"`, `"entropy"`, `"heat_capacity_cp"`, `"bulk_modulus"`, `"thermal_expansion"` |
| `atomwise=True` | adds `atomwise`, the contributions of each atom to $G$, $S$, and $V$. The value of the structure is their mean for $G$ and $S$ and their sum for $V$ |
| `level_static=True` | at level `r2scan`, moves the 0 K energy correction from `gibbs_residual_eV_per_atom` to `level_static_energy_eV_per_atom`. The correction is zero at level `pbe`. The option is not available at level `experimental` |
| `melting=True` | adds the melting temperature $T_m(P)$ and the flag `above_melting` to `validity`. $T_m(0)$ is the value for the formula in the Materials Project, or a regression on composition if there is none. Lindemann's law scales it to $P$. `tips.melting.melting_temperature_for_formulas` returns $T_m(0)$ |
| `finite_mean=True` | averages over the members with finite values |
| `validity=False` | skips the [validity flags](#validity) |

| `statistics` | Nuclei | Anharmonic term and instability offset |
|---|---|---|
| `"quantum_harmonic"` (default) | quantum, comparable to QHA | no |
| `"quantum"` | quantum | yes |
| `"classical_harmonic"` | classical | no |
| `"classical"` | classical, comparable to classical MD | yes |

Level `experimental` always uses `"quantum"`.

### Outputs

| Output | Meaning |
|---|---|
| `gibbs_free_energy_eV_per_atom` | $G$, including the static energy of UMA |
| `gibbs_residual_eV_per_atom` | $G$ minus the static energy of UMA |
| `volume_A3_per_atom`, `entropy_J_per_mol_K`, `heat_capacity_cp_J_per_mol_K`, `bulk_modulus_GPa`, `thermal_expansion_1_per_K` | $V$, $S$, $C_P$, $B$, and the volumetric thermal expansion $\alpha$. $S$ and $C_P$ are per mole of atoms |
| `members`, `spread` | values of each member and their standard deviation, by field name |
| `interval(field, 0.95)` | calibrated bounds at 0.68 or 0.95, or `None` if the field has no [calibration](#uncertainty) |
| `risk_flag`, `p_dsp` | `p_dsp` is the estimated probability that the structure is a dynamically stabilized phase. For these phases the member spread is too small. `risk_flag` is set at $p_\mathrm{dsp} \ge 0.1$ |
| `validity` | [validity flags](#validity) |
| `element_reference_eV_per_atom` | at level `experimental`, the reference energy of the elements |

- Compare structures at the same level only.
- For a difference between structures (polymorphs, formation, reactions), take the difference for each member and then
  average, because the errors of a member are correlated between structures.
- At level `experimental`, $G$ minus the element reference is $G - H_\mathrm{SER}$, which is comparable to tabulated
  values. Each member has its own references, so subtract them for each member:

```python
m = pred.members  # pred = model.predict(..., level="experimental")
G = m["gibbs_free_energy_eV_per_atom"]
reference = m["element_reference_eV_per_atom"][:, :, None, None]
mean = (G - reference).mean(axis=0)
spread = (G - reference).std(axis=0, ddof=1)
```

`load_model(path)` loads one member, and `load_ensemble(paths)` loads several members as an ensemble.

## Uncertainty

The member spread underestimates the errors, so use the calibrated intervals. Their widths depend on the spread,
temperature, pressure, and $p_\mathrm{dsp}$ and are fitted on the validation split (split-conformal).

| Level | Calibrated quantities |
|---|---|
| `pbe` | $G$, $V$, $S$, $C_P$, $B$, $\alpha$ (`quantum_harmonic`, against QHA) and $G$ (`classical`, against MD) |
| `r2scan` | $G$, $V$, $S$, $C_P$, $B$, $\alpha$ (`quantum_harmonic`) at $P = 0$ |
| `experimental` | $S_{298}$, $C_P$, the thermal part of $G$, and the formation enthalpy at 298 K. `interval` does not return these bounds. Load the calibrators with `tips.uncertainty.load_calibrators` |

- At pressures beyond the volumes sampled by the labels, the intervals are too narrow. At level `r2scan`, `interval`
  also returns bounds at $P > 0$. These bounds are not calibrated.
- Differences between structures have no calibrated interval. Their member spread is a lower bound of the error.

## Validity

`prediction.validity` marks where a prediction leaves the domain of the model. A flag is set if any member sets it,
and `member_fraction` gives the fraction of members that set it. `state` combines all flags of a $(T, P)$ state except
`volume_runaway`.

| Flag | Scope | Meaning |
|---|---|---|
| `compliance_nonnegative` | state | $\partial V/\partial P \ge 0$, mechanically unstable |
| `volume_nonpositive`, `heat_capacity_negative`, `entropy_negative` | state | $V \le 0$, $C_P < 0$, $S < 0$ (quantum statistics) |
| `no_minimum` | state | $G$ has no minimum in the allowed strain range (beyond the quasi-harmonic spinodal). `minimum_on_bound` and `curvature_nonpositive` give the reason |
| `volume_runaway` | state | $V$, $B$, and $\alpha$ are unreliable, but $G$ and $S$ are usable |
| `nonfinite` | state | a value is NaN or infinite |
| `above_melting` | state | $T > 1.5\,T_m(P)$, beyond the training data (needs `melting=True`) |
| `low_dimensional` | structure | layered, chain, or molecular structure, bound by dispersion that the labels lack |
| `element_reference_unsupported` | structure | level `experimental`: the training data do not determine the reference energy of an element for this bonding class (all-metal or with a nonmetal) |
| `outside_compound_range` | structure | level `experimental`: a metal-rich compound or an interstitial atom, where the fitted offsets fade to zero |

## Limitations

- **Phase boundaries** inherit errors of a few meV/atom in the 0 K energy differences between phases. A [known
  equilibrium point](#correcting-phase-boundaries) per boundary removes most of this error.
- **Similar polymorphs:** an energy error $\delta G$ shifts a transition temperature by $\delta G/\Delta S$, which is
  large when the entropies are similar.
- **Dynamically stabilized phases:** predictions for bcc and similar phases are extrapolations at every level, because
  phonon labels exist only for dynamically stable phases. At level `experimental`, the hcp → bcc transition
  temperatures of Ti, Zr, and Hf are too low. The α–γ transition of Fe and the transitions of the elemental f metals
  are not reproduced.
- **Dispersion:** the labels do not include dispersion, which binds graphite and molecular crystals.
- **Heat capacity** is underestimated above about half the melting temperature. Order–disorder and superionic
  contributions are missing.
- **Magnetism:** the magnetic term does not depend on volume. Ordering temperatures far from the measured compositions
  can be wrong by hundreds of kelvin.
- **Pressure:** errors grow with pressure.
- **Cells:** all atoms of a cell share one strain, so compute each phase in its own cell. At level `experimental`,
  predictions of `tip-painn` for a solute change with the supercell size.
- **Repeated predictions** on a GPU can differ in the last digits, which can switch the risk flag of a structure near
  its threshold.

## Speed

- **UMA layers:** `tips` replaces the mixture-of-experts layers of `fairchem-core` with batched layers
  (`tips.batched_mole`), which are faster for many structures per call. The replacement needs the pinned version of
  `fairchem-core`. With other versions, the original layers are used. `TIPS_BATCHED_MOLE=0` turns the replacement off.
- **PaiNN kernel:** `tip-painn` runs a fused Triton kernel (`tips.kernels`) on CUDA GPUs. `load_pretrained`,
  `load_model`, and `load_ensemble` take `backend="auto"` (default, the kernel if available), `"torch"` (PyTorch
  only), or `"triton"` (kernel required).

## Correcting phase boundaries

`calibrate_phase_offsets` fits one energy constant per phase to known equilibrium points. See
[`correct_phase_boundary.py`](../examples/correct_phase_boundary.py) for a complete script.

```python
import numpy as np
from tips import EquilibriumPoint, calibrate_phase_offsets

# structures: relaxed cells by name
names = ["quartz", "coesite", "stishovite"]
T, P = np.arange(300.0, 2001.0, 50.0), np.arange(0.0, 15.1, 0.25)
prediction = model.predict(
    [structures[name] for name in names],
    temperature_K=T,
    pressure_GPa=P,
    properties="volume",
    statistics="quantum",
)
points = [
    EquilibriumPoint(
        "quartz", "coesite", 1000.0, 2.7, pressure_uncertainty_GPa=0.1
    ),
    EquilibriumPoint(
        "coesite", "stishovite", 1300.0, 8.7, pressure_uncertainty_GPa=0.3
    ),
]
calibration = calibrate_phase_offsets(prediction, names, points)
G = calibration.apply(prediction)
stable = G.argmin(axis=0)  # index of the stable phase, [T, P]
```

- The grid must contain the points. Choose points near the conditions of interest, because the error grows with the
  distance from them.
- If a boundary is known at two or more temperatures, `entropy=True` also corrects its slope.

## Download

On first use, `load_pretrained` downloads [TIP 0.1](https://huggingface.co/recisic/tips) (about 1 GB, [MIT
License](../LICENSE)) to `~/.cache/tips/models/tip-0p1` (`$XDG_CACHE_HOME` replaces `~/.cache` if set). To use another
copy, set `TIPS_MODEL_DIR` to its path before you import `tips`. `tips.package.verify()` checks the files against
`manifest.json` and returns a list of problems.

UMA is downloaded from Hugging Face on first use and cached in `FAIRCHEM_CACHE_DIR` (default `~/.cache/fairchem`).
Afterwards, `HF_HUB_OFFLINE=1` works without network access. To use a local checkpoint, set
`TIPS_FOUNDATION_CHECKPOINT` or pass `foundation_checkpoint=` to `load_pretrained`.

For each trunk (`esen`, `painn`), the package has the base members `base/m0`–`m4`, the r2SCAN overlays
`r2scan/m0`–`m9`, the experimental adapters `experimental/m0`–`m9`, the interval `calibrators/`, and the classifier
`risk_model.npz` for $p_\mathrm{dsp}$. Adapter $k$ belongs to overlay $k$ and base member $k \bmod 5$. Level `r2scan`
uses overlays 0–4. `melting_model.npz` predicts melting temperatures.

## Model versions

| Name | Model |
|---|---|
| `"tip-esen"` (default), `"tip-painn"` | the package at the path above |
| `"tip-esen-0p1"`, `"tip-painn-0p1"` | release 0.1 |

To keep several releases, put their folders side by side. A name with a version uses the package at the path above if
it is this release. Otherwise, it uses the folder of this version next to it, such as `tip-0p1/`. Record
`model.metadata["name"]` and `model.metadata["model_version"]` with your predictions.

## Training data

| Data | Content |
|---|---|
| Structures | Materials Project entries within 0.2 eV/atom of the convex hull, relaxed with UMA at $P = 0$ with fixed space group. The train, validation, and test splits keep similar structures together |
| [QHA labels](labels_qha.md) | quasi-harmonic free energies with `uma-s-1p1` |
| [MD labels](labels_md.md) | classical free energies from the Frenkel–Ladd method with microUMA (a potential distilled from UMA), corrected to UMA |
| r2SCAN level | harmonic phonons at one volume, relaxed cells, static $E(V)$ scans, and energies from the two r2SCAN-level potentials |
| Experimental level | published calorimetry, formation enthalpies, cell volumes, and magnetic ordering temperatures, and electronic densities of states from the Materials Project |

The [data card](data_card.md) describes the released tables.
