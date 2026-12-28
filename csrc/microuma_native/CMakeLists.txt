include(GNUInstallDirs)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_library(
  microuma_md_native
  SHARED
  c_api.cpp
  forces.cu
  invariants.cu
  model.cu
  moments.cu
  weights.cpp
)
target_compile_features(microuma_md_native PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(microuma_md_native PRIVATE CUDA::cublas CUDA::cudart OpenSSL::Crypto)
set_target_properties(
  microuma_md_native
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
)

install(TARGETS microuma_md_native LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES microuma_c_api.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/microuma")
