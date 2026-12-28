# Native build: microUMA library and LAMMPS plugin

The [MD labels](labels_md.md) use two compiled components from `csrc/` to run microUMA. No other part of `tips` needs
them. `tips.microuma.MicroUMACalculator` runs the same model in PyTorch. The library reads the released model
`omat-uma50`. The name DPA4C in the code refers to its descriptor, DPA4C-Plus from DeePMD-kit: rotation invariants of
the neighborhood of an atom, without message passing.

| Component | Installed file | Used for |
|---|---|---|
| CUDA library | `lib/libmicrouma_md_native.so` | `tips.microuma.NativeMicroUMACalculator` (relaxation, alchemical switching) and the plugin |
| LAMMPS plugin | `plugin/microuma_plugin.so` | `pair_style microuma/kk` and `fix microuma/frenkel-ladd/kk` (NPT, spring calibration, Frenkel–Ladd switching) |

## Requirements

- CMake 3.22 or newer, a compiler for C++17 (C++20 for the plugin), and the OpenSSL headers.
- The CUDA toolkit and an NVIDIA GPU of compute capability 7.0, 8.x, or 9.0. CUDA 13 does not support 7.0.
- For the plugin, LAMMPS built as a shared library with the packages `KOKKOS` (CUDA) and `PLUGIN` for the same GPU
  architecture. Use the stable version 22 Jul 2025 update 2. The plugin build needs the source tree, build tree, and
  install prefix of LAMMPS. If the build tree was deleted, create it again with `cmake` and the same options. `make`
  is not needed.

## Build

```bash
cmake -S csrc -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
cmake --install build
```

To build the plugin as well, replace the first command with

```bash
cmake -S csrc -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DMICROUMA_BUILD_LAMMPS_PLUGIN=ON \
  -DLAMMPS_SOURCE=/path/to/lammps \
  -DLAMMPS_BUILD=/path/to/lammps/build \
  -DLAMMPS_PREFIX=/path/to/lammps/install \
  -DMICROUMA_PLUGIN_HOST_CXX=mpicxx -DMICROUMA_PLUGIN_CUDA_ARCH=sm_90
```

| Option | Value |
|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | compute capability of the GPU without the dot, e.g., `90`, or a list (default `"70;80;90"`) |
| `CMAKE_CUDA_COMPILER`, `CUDAToolkit_ROOT` | location of the CUDA toolkit if `nvcc` is not on `PATH` |
| `MICROUMA_PLUGIN_CUDA_ARCH` | the architecture that LAMMPS was built for, e.g., `sm_90` (default) |
| `MICROUMA_PLUGIN_HOST_CXX` | host compiler (default `c++`). Use `mpicxx` for LAMMPS with MPI |
| `MICROUMA_LAMMPS_MPI_STUBS` | `ON` for LAMMPS without MPI |

## Environment variables

| Variable | Path |
|---|---|
| `TIPS_MICROUMA_DIR` | folder with `omat-uma50.weights-v2.bin`, `omat-uma50.safetensors`, and `omat-uma50.json` |
| `MICROUMA_CORE_LIBRARY` | `libmicrouma_md_native.so` |
| `MICROUMA_PLUGIN` | `microuma_plugin.so` |
| `LAMMPS_BIN` | the `lmp` executable (default: `lmp` on `PATH`) |

If the CUDA libraries are not found, add the `lib64` folder of the toolkit to `LD_LIBRARY_PATH`. The configuration
file of `fl run` can also set the paths (`core_library`, `plugin_library`, `lammps_executable`).

To test the library, compare it with the PyTorch version on a GPU. Both energies should agree:

```python
from ase.build import bulk
from tips.microuma import (
    MicroUMACalculator,
    NativeMicroUMACalculator,
    native_library_path,
    pretrained_model_path,
)

atoms = bulk("MgO", "rocksalt", a=4.21, cubic=True) * (3, 3, 3)
native = NativeMicroUMACalculator(
    core_path=native_library_path(),
    weights_path=pretrained_model_path("omat-uma50"),
)
for calculator in (MicroUMACalculator(device="cuda"), native):
    atoms.calc = calculator
    print(atoms.get_potential_energy() / len(atoms))
```

## LAMMPS

`tips.labels.md` writes its own LAMMPS inputs. To use microUMA in your own input, list the element of each atom type:

```text
pair_style microuma/kk ${microuma_weights}
pair_coeff * * Si O
```

Set `LAMMPS_PLUGIN_PATH` to the folder of the plugin and `MICROUMA_CORE_LIBRARY` to the library, and run

```bash
lmp -k on g 1 -sf kk -pk kokkos neigh full newton off gpu/aware off \
    -var microuma_weights PATH -in in.lammps
```

The pair style supports several MPI ranks.
