# Optional native components of tips.microuma (docs/native_build.md):
#
#   MICROUMA_BUILD_CORE (ON):           libmicrouma_md_native.so, the CUDA core (CUDA toolkit, OpenSSL)
#   MICROUMA_BUILD_LAMMPS_PLUGIN (OFF): microuma_plugin.so, the LAMMPS/Kokkos pair style microuma/kk and the fix
#                                       microuma/frenkel-ladd/kk, built against an existing CUDA Kokkos LAMMPS
#                                       (LAMMPS_SOURCE, LAMMPS_BUILD, LAMMPS_PREFIX)
#
#   cmake -S csrc -B build -DCMAKE_INSTALL_PREFIX=PREFIX [-DMICROUMA_BUILD_LAMMPS_PLUGIN=ON -DLAMMPS_SOURCE=...]
#   cmake --build build --parallel && cmake --install build
cmake_minimum_required(VERSION 3.22)
project(tips_microuma_native LANGUAGES NONE)

option(MICROUMA_BUILD_CORE "Build the native microUMA CUDA core" ON)
option(MICROUMA_BUILD_LAMMPS_PLUGIN "Build the microUMA LAMMPS/Kokkos plugin" OFF)

if(MICROUMA_BUILD_CORE)
  set(_microuma_cuda_architectures_explicit OFF)
  if(CMAKE_CUDA_ARCHITECTURES OR DEFINED ENV{CUDAARCHS})
    set(_microuma_cuda_architectures_explicit ON)
  endif()
  enable_language(CXX)
  enable_language(CUDA)
  if(NOT _microuma_cuda_architectures_explicit)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      set(CMAKE_CUDA_ARCHITECTURES "70;80;90")
    else()
      # CUDA 13 removed code generation for sm_70.
      set(CMAKE_CUDA_ARCHITECTURES "80;90")
    endif()
  endif()
  message(STATUS "microUMA CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  add_subdirectory(microuma_native)
endif()

if(MICROUMA_BUILD_LAMMPS_PLUGIN)
  foreach(_variable LAMMPS_SOURCE LAMMPS_BUILD LAMMPS_PREFIX)
    if(NOT ${_variable})
      message(FATAL_ERROR
        "MICROUMA_BUILD_LAMMPS_PLUGIN needs ${_variable} (LAMMPS_SOURCE: the LAMMPS source tree; LAMMPS_BUILD: its "
        "configured CUDA Kokkos build tree; LAMMPS_PREFIX: the install prefix with liblammps)")
    endif()
  endforeach()
  set(MICROUMA_PLUGIN_CUDA_ARCH "sm_90" CACHE STRING "CUDA architecture of the plugin and of the LAMMPS build")
  set(MICROUMA_PLUGIN_HOST_CXX "c++" CACHE STRING
    "Host compiler that Kokkos' nvcc_wrapper wraps; use the MPI wrapper (mpicxx) for an MPI-enabled LAMMPS")
  option(MICROUMA_LAMMPS_MPI_STUBS "Build against the serial MPI stubs of a LAMMPS built without MPI" OFF)
  if(DEFINED CUDAToolkit_ROOT)
    set(_microuma_cuda_root "${CUDAToolkit_ROOT}")
  elseif(DEFINED ENV{CUDAToolkit_ROOT})
    set(_microuma_cuda_root "$ENV{CUDAToolkit_ROOT}")
  else()
    find_program(_microuma_nvcc nvcc REQUIRED)
    get_filename_component(_microuma_cuda_root "${_microuma_nvcc}" DIRECTORY)
    get_filename_component(_microuma_cuda_root "${_microuma_cuda_root}" DIRECTORY)
  endif()
  set(_microuma_plugin_environment
    "NVCC_WRAPPER_DEFAULT_COMPILER=${MICROUMA_PLUGIN_HOST_CXX}"
    "CUDA_ROOT=${_microuma_cuda_root}"
    "PATH=${_microuma_cuda_root}/bin:$ENV{PATH}")
  include(ExternalProject)
  ExternalProject_Add(
    microuma_lammps_plugin
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lammps_plugin"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/lammps_plugin"
    CMAKE_COMMAND ${CMAKE_COMMAND} -E env ${_microuma_plugin_environment} ${CMAKE_COMMAND}
    CMAKE_ARGS
      "-DCMAKE_CXX_COMPILER=${LAMMPS_SOURCE}/lib/kokkos/bin/nvcc_wrapper"
      "-DCMAKE_BUILD_TYPE=Release"
      "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}"
      "-DLAMMPS_SOURCE=${LAMMPS_SOURCE}"
      "-DLAMMPS_BUILD=${LAMMPS_BUILD}"
      "-DLAMMPS_PREFIX=${LAMMPS_PREFIX}"
      "-DMICROUMA_CUDA_ROOT=${_microuma_cuda_root}"
      "-DMICROUMA_PLUGIN_CUDA_ARCH=${MICROUMA_PLUGIN_CUDA_ARCH}"
      "-DMICROUMA_LAMMPS_MPI_STUBS=${MICROUMA_LAMMPS_MPI_STUBS}"
    BUILD_COMMAND ${CMAKE_COMMAND} -E env ${_microuma_plugin_environment} ${CMAKE_COMMAND} --build <BINARY_DIR>
    INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR>
    BUILD_ALWAYS ON
  )
endif()
