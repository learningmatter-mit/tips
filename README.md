# Thermodynamic Interatomic Potentials (TIPs)

[![arXiv](https://img.shields.io/badge/arXiv-2608.14502-5756D8?style=flat-square&labelColor=495567)](https://arxiv.org/abs/2608.14502)
[![Model](https://img.shields.io/badge/model-TIP_0.1-4BA3E3?style=flat-square&labelColor=495567)](https://huggingface.co/recisic/tips)
[![Data](https://img.shields.io/badge/data-tips--data-A0D54E?style=flat-square&labelColor=495567)](https://huggingface.co/datasets/recisic/tips-data)
[![License](https://img.shields.io/badge/license-MIT-DB952A?style=flat-square&labelColor=495567)](LICENSE)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview_dark.svg">
    <img src="assets/overview.svg" width="100%" alt="A TIP takes a structure and predicts its free energy as a function of temperature and pressure in 20 ms, at one of three levels of theory and with one of four statistics. Applications are properties, phase diagrams, disorder sampling, and database screening.">
  </picture>
</p>

TIPs predict the Gibbs free energy *G*(*T*, *P*) of a crystal from its relaxed structure, fast enough to compute phase
diagrams, sample disorder, and screen databases with millions of structures.

## Install

Python 3.12 is required.

```bash
git clone https://github.com/learningmatter-mit/tips.git
cd tips
uv sync                 # or: pip install -e .
uv sync --extra labels  # adds phonopy, for quasi-harmonic labels
```

### Downloads

Accept the license of [UMA](https://huggingface.co/facebook/UMA) on Hugging Face, and log in once:

```bash
hf auth login
```

The UMA checkpoint `uma-s-1p1` and the [TIP 0.1 checkpoints](https://huggingface.co/recisic/tips) (1 GB) are then
downloaded on first use. This is all you need for predictions.

Optionally, download the [data pack](https://huggingface.co/datasets/recisic/tips-data) (13 GB) for training and
analysis:

```bash
hf download recisic/tips-data --repo-type dataset --local-dir tips-data
```

To generate MD labels, download [microUMA](https://huggingface.co/recisic/tips/tree/main/microuma) (63 MB):

```bash
hf download recisic/tips --include "microuma/*" --local-dir models
```

## Quick start

```python
from ase.build import bulk
from tips import load_pretrained

model = load_pretrained("tip-esen", device="cuda")
atoms = bulk("MgO", "rocksalt", a=4.25)  # or ase.io.read("structure.cif")
atoms = model.relax(atoms).atoms  # keeps the space group

T = [300, 1000]
pred = model.predict(atoms, temperature_K=T, pressure_GPa=[0, 10])
G = pred.gibbs_free_energy_eV_per_atom  # [structure, T, P]
```

`predict` expects a relaxed structure. Passing a list of structures is much faster than separate calls.

### Predict properties

```python
pred = model.predict(
    atoms, temperature_K=T, properties="all", level="experimental"
)
pred.entropy_J_per_mol_K
pred.heat_capacity_cp_J_per_mol_K
pred.volume_A3_per_atom
pred.bulk_modulus_GPa
pred.thermal_expansion_1_per_K
```

Predictions cover 0–40 GPa and temperatures up to the melting point. There are
[three levels of theory and four statistics](#models-levels-and-statistics). Use the same level and statistics when you
compare different structures.

Full script: [`predict_properties.py`](examples/predict_properties.py)

### Find a phase transition

The phase with the lowest free energy is stable, so a transition occurs where the free energies of two phases are equal.

<picture>
  <source media="(max-width: 1279px)" srcset="assets/empty.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/phase_transition_dark.svg">
  <img align="right" src="assets/phase_transition.svg" alt="KCl changes from the rocksalt to the CsCl structure at the pressure where the two free energies are equal (schematic)">
</picture>

```python
import numpy as np

phases = [
    bulk("KCl", "rocksalt", a=6.3),
    bulk("KCl", "cesiumchloride", a=3.8),
]
phases = [result.atoms for result in model.relax(phases)]
P = np.arange(0, 6.1, 0.25)
pred = model.predict(
    phases, temperature_K=300, pressure_GPa=P, level="r2scan"
)
G = pred.gibbs_free_energy_eV_per_atom[:, 0]
print(np.interp(0, G[0] - G[1], P))
# 1.97 GPa (measured: about 2 GPa)
```

Full script: [`phase_transition.py`](examples/phase_transition.py)

<div align="center">
  <picture>
    <source media="(min-width: 1280px)" srcset="assets/empty.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/phase_transition_dark.svg">
    <img src="assets/phase_transition.svg" alt="">
  </picture>
</div>

### Correct a phase boundary with a known point

Small errors in the phase energies shift a boundary. If you know one point on the boundary, use it to correct the rest.

<picture>
  <source media="(max-width: 1279px)" srcset="assets/empty.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/phase_boundary_dark.svg">
  <img align="right" src="assets/phase_boundary.svg" alt="A known point shifts the boundary between coesite and stishovite (schematic)">
</picture>

```python
from ase.io import read
from tips import EquilibriumPoint, calibrate_phase_offsets

names = ["coesite", "stishovite"]
phases = [read(f"examples/{name}.cif") for name in names]
phases = [result.atoms for result in model.relax(phases)]
T, P = [1000, 1500, 2000], np.arange(0, 20.1, 0.25)
pred = model.predict(
    phases, temperature_K=T, pressure_GPa=P, statistics="quantum"
)

known = EquilibriumPoint(
    *names, temperature_K=1000, pressure_GPa=7.8
)
calibration = calibrate_phase_offsets(pred, names, [known])
G = calibration.apply(pred)  # [phase, T, P]
print([np.interp(0, dG, P) for dG in G[0] - G[1]])
# corrected: 7.8, 9.0, 10.2 GPa
# uncorrected: 9.2, 10.5, 11.8 GPa
# measured: 7.8, 9.4, 10.9 GPa
```

Full script: [`correct_phase_boundary.py`](examples/correct_phase_boundary.py)

<div align="center">
  <picture>
    <source media="(min-width: 1280px)" srcset="assets/empty.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/phase_boundary_dark.svg">
    <img src="assets/phase_boundary.svg" alt="">
  </picture>
</div>

### Check uncertainty and validity

<picture>
  <source media="(max-width: 1279px)" srcset="assets/empty.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/uncertainty_dark.svg">
  <img align="right" src="assets/uncertainty.svg" alt="The entropy with its prediction interval up to the range far above the melting point, where the prediction is not valid, and the risk flag of a structure that is unstable at 0 K (schematic)">
</picture>

```python
pred = model.predict(
    atoms, temperature_K=T, properties="all", melting=True
)
# calibrated 68% prediction interval
low, high = pred.interval("entropy_J_per_mol_K", 0.68)
# True if the phase is likely dynamically unstable
# at 0 K, so errors are larger
print(pred.risk_flag)
# True where the model should not be used,
# e.g., far above the melting point
print(pred.validity.state)
```

Full script: [`uncertainty_and_validity.py`](examples/uncertainty_and_validity.py)

<div align="center">
  <picture>
    <source media="(min-width: 1280px)" srcset="assets/empty.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/uncertainty_dark.svg">
    <img src="assets/uncertainty.svg" alt="">
  </picture>
</div>

## Models, levels, and statistics

Two models are available: `tip-esen` (default) and `tip-painn` (faster). Both are ensembles of neural networks that use
features from the frozen potential `uma-s-1p1`. They predict free energies at three levels, which differ in the training
data:

| Level | Training data |
|---|---|
| `pbe` (default) | labels from [`uma-s-1p1`](https://huggingface.co/facebook/UMA) |
| `r2scan` | labels from [`pet-omatpes-l`](https://github.com/lab-cosmo/upet) and [`uma-s-1p2p1-ft-r2scan`](https://huggingface.co/facebook/UMA) |
| `experimental` | measured thermochemistry |

The `statistics` option sets how vibrations are treated:

| Statistics | Vibrations | Anharmonic terms |
|---|---|---|
| `quantum_harmonic` (default) | quantum | no |
| `quantum` | quantum | yes |
| `classical_harmonic` | classical | no |
| `classical` | classical | yes |

Use `quantum_harmonic` to compare with quasi-harmonic calculations and `classical` to compare with MD calculations. The
`experimental` level always uses `quantum`.

## Documentation

- [Model card](docs/model_card.md): options, outputs, uncertainty, and limitations
- [Data card](docs/data_card.md): tables in the data pack
- [Training](docs/training.md): training the models and fitting the levels
- [Alloys](docs/alloys.md): alloy phase diagrams
- [Experimental data](docs/experimental_data.md): input tables for the experimental level
- [QHA labels](docs/labels_qha.md) and [MD labels](docs/labels_md.md): computing new training labels
- [Native build](docs/native_build.md): CUDA library and LAMMPS plugin for MD labels

## License

The code, TIP checkpoints, and microUMA (the potential for MD labels) are under the [MIT License](LICENSE), and the
tables of the data pack are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The UMA checkpoint is under
the [FAIR Chemistry License](https://huggingface.co/facebook/UMA/blob/main/LICENSE).

## Citation

```bibtex
@misc{nam2026universal,
  title         = {Universal Thermodynamic Interatomic Potentials for Crystalline Materials},
  author        = {Juno Nam and Bowen Deng and Xiaochen Du and Luis Barroso-Luque and Benjamin Kurt Miller and Rafael G{\'o}mez-Bombarelli},
  year          = {2026},
  eprint        = {2608.14502},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2608.14502}
}
```
