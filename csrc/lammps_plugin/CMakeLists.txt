# microuma_plugin.so: the LAMMPS/Kokkos pair style microuma/kk and the fix microuma/frenkel-ladd/kk.
#
# Built against an existing CUDA Kokkos LAMMPS: its source tree (LAMMPS_SOURCE), its configured build tree
# (LAMMPS_BUILD, for the Kokkos configuration headers) and its install prefix (LAMMPS_PREFIX, with liblammps).
# The C++ compiler is Kokkos' nvcc_wrapper from LAMMPS_SOURCE/lib/kokkos/bin, with NVCC_WRAPPER_DEFAULT_COMPILER
# set to the host compiler (the MPI wrapper for an MPI-enabled LAMMPS). csrc/CMakeLists.txt sets this up with
# -DMICROUMA_BUILD_LAMMPS_PLUGIN=ON, and this project also builds on its own. At run time the plugin loads the
# native core named by MICROUMA_CORE_LIBRARY.
cmake_minimum_required(VERSION 3.22)
project(microuma_lammps_plugin LANGUAGES CXX)

foreach(_variable LAMMPS_SOURCE LAMMPS_BUILD LAMMPS_PREFIX)
  if(NOT ${_variable})
    message(FATAL_ERROR "set ${_variable}")
  endif()
endforeach()
set(MICROUMA_PLUGIN_CUDA_ARCH "sm_90" CACHE STRING "CUDA architecture (sm_70, sm_8x or sm_90), the LAMMPS build's")
if(NOT MICROUMA_PLUGIN_CUDA_ARCH MATCHES "^sm_(70|8[0-9]|90)$")
  message(FATAL_ERROR "MICROUMA_PLUGIN_CUDA_ARCH must be sm_70, sm_8x or sm_90, got ${MICROUMA_PLUGIN_CUDA_ARCH}")
endif()
option(MICROUMA_LAMMPS_MPI_STUBS "Build against the serial MPI stubs of a LAMMPS built without MPI" OFF)
if(NOT MICROUMA_CUDA_ROOT)
  find_program(_nvcc nvcc REQUIRED)
  get_filename_component(MICROUMA_CUDA_ROOT "${_nvcc}" DIRECTORY)
  get_filename_component(MICROUMA_CUDA_ROOT "${MICROUMA_CUDA_ROOT}" DIRECTORY)
endif()

foreach(_required
    "${LAMMPS_SOURCE}/src/lammpsplugin.h"
    "${LAMMPS_SOURCE}/src/KOKKOS/kokkos_type.h"
    "${LAMMPS_BUILD}/lib/kokkos/KokkosCore_Config_DeclareBackend.hpp")
  if(NOT EXISTS "${_required}")
    message(FATAL_ERROR "missing build input: ${_required}")
  endif()
endforeach()

# LAMMPS_VERSION_NUMBER (YYYYMMDD) from the "#define LAMMPS_VERSION "22 Jul 2025"" line of version.h.
file(STRINGS "${LAMMPS_SOURCE}/src/version.h" _version_line REGEX "^#define LAMMPS_VERSION ")
if(NOT _version_line MATCHES "\"([0-9]+) ([A-Za-z]+) ([0-9]+)\"")
  message(FATAL_ERROR "cannot parse LAMMPS_VERSION in ${LAMMPS_SOURCE}/src/version.h")
endif()
set(_day "${CMAKE_MATCH_1}")
set(_year "${CMAKE_MATCH_3}")
set(_months Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec)
list(FIND _months "${CMAKE_MATCH_2}" _month_index)
if(_month_index LESS 0)
  message(FATAL_ERROR "unknown month in LAMMPS_VERSION: ${CMAKE_MATCH_2}")
endif()
math(EXPR LAMMPS_VERSION_NUMBER "${_year} * 10000 + (${_month_index} + 1) * 100 + ${_day}")
message(STATUS "LAMMPS version number: ${LAMMPS_VERSION_NUMBER}")

add_library(
  microuma_plugin
  MODULE
  fix_microuma_frenkel_ladd_kokkos.cpp
  microuma_lammps_plugin.cpp
  pair_microuma_kokkos.cpp
)
set_target_properties(
  microuma_plugin
  PROPERTIES
    PREFIX ""
    OUTPUT_NAME microuma_plugin
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "${LAMMPS_PREFIX}/lib64;${LAMMPS_PREFIX}/lib"
    INSTALL_RPATH "${LAMMPS_PREFIX}/lib64;${LAMMPS_PREFIX}/lib"
)
set(_includes
  "${CMAKE_CURRENT_SOURCE_DIR}/../microuma_native"
  "${LAMMPS_SOURCE}/src"
  "${LAMMPS_SOURCE}/src/KOKKOS"
  "${LAMMPS_BUILD}"
  "${LAMMPS_BUILD}/styles"
  "${LAMMPS_BUILD}/lib/kokkos"
  "${LAMMPS_BUILD}/lib/kokkos/core/src"
  "${LAMMPS_BUILD}/lib/kokkos/containers/src"
  "${LAMMPS_BUILD}/lib/kokkos/algorithms/src"
  "${LAMMPS_BUILD}/lib/kokkos/simd/src"
  "${LAMMPS_SOURCE}/lib/kokkos/core/src"
  "${LAMMPS_SOURCE}/lib/kokkos/containers/src"
  "${LAMMPS_SOURCE}/lib/kokkos/algorithms/src"
  "${LAMMPS_SOURCE}/lib/kokkos/simd/src"
  "${LAMMPS_SOURCE}/lib/kokkos/tpls/desul/include"
  "${LAMMPS_SOURCE}/lib/kokkos/tpls/mdspan/include"
  "${MICROUMA_CUDA_ROOT}/include"
  "${MICROUMA_CUDA_ROOT}/include/cccl"
)
if(MICROUMA_LAMMPS_MPI_STUBS)
  list(APPEND _includes "${LAMMPS_SOURCE}/src/STUBS")
endif()
target_include_directories(microuma_plugin PRIVATE ${_includes})
target_compile_definitions(
  microuma_plugin
  PRIVATE
    KOKKOS_DEPENDENCE
    LAMMPS_SMALLBIG
    LAMMPS_MEMALIGN=64
    LAMMPS_VERSION_NUMBER=${LAMMPS_VERSION_NUMBER}
    LMP_KOKKOS
    LMP_KOKKOS_DOUBLE_DOUBLE
    LMP_KOKKOS_LAYOUT_LEGACY
)
target_compile_options(
  microuma_plugin
  PRIVATE -extended-lambda -Wext-lambda-captures-this "-arch=${MICROUMA_PLUGIN_CUDA_ARCH}"
)
target_link_options(microuma_plugin PRIVATE "-arch=${MICROUMA_PLUGIN_CUDA_ARCH}")
target_link_directories(microuma_plugin PRIVATE "${LAMMPS_PREFIX}/lib64" "${LAMMPS_PREFIX}/lib")
target_link_libraries(microuma_plugin PRIVATE lammps dl)

# A folder of its own: LAMMPS loads every *plugin.so of the folders in LAMMPS_PLUGIN_PATH.
install(TARGETS microuma_plugin LIBRARY DESTINATION plugin)
