#ifndef MICROUMA_NATIVE_WEIGHTS_H_
#define MICROUMA_NATIVE_WEIGHTS_H_

#include <cstdint>

#include "device.h"

namespace microuma::native {

// Device pointers into one allocation. Matrices are row-major and already
// transposed for the GEMMs. Atomic numbers 1..118 are rows 0..117, and row 118
// is padding.
struct Weights {
  // [3000,132,6], stored in rows of [3000,792]: c0,c1,c2,c3 of all channels,
  // then c4,c5 of all channels.
  const float* radial_table = nullptr;
  const float* species_film = nullptr;           // [119,119,128,2] scale,shift
  const float* species_mixing = nullptr;         // [119,119,128,4]
  const float* species_embedding = nullptr;      // [119,128]
  const float* angular_projections = nullptr;    // [8,16,16]
  const int32_t* cubic_blocks = nullptr;         // [2,8]
  const int32_t* cubic_indices = nullptr;        // [98]
  const float* cubic_coefficients = nullptr;     // [98]
  const float* descriptor_mean = nullptr;        // [663]
  const float* descriptor_inverse_std = nullptr;  // [663]
  const float* fitting_weight[5]{};              // [663,384], then 4x[384,384]
  const float* fitting_bias[5]{};                // 5x[384]
  const float* film_scale = nullptr;             // [2,119,384], already 1+gamma
  const float* film_shift = nullptr;             // [2,119,384]
  const float* fitting_head_weight = nullptr;    // [119,384], energy scale folded
  const float* fitting_head_bias = nullptr;      // [1], energy scale folded
  const float* cross_scalar_weight = nullptr;    // [128,64]
  const float* cross_scalar_bias = nullptr;      // [64]
  const float* cross_geometry_weight = nullptr;  // [535,64]
  const float* cross_geometry_bias = nullptr;    // [64]
  const float* cross_output_weight = nullptr;    // [64], energy scale folded
  const float* atomic_references = nullptr;      // [119]
};

// Checks a weight file and copies its tensors to memory on the current device.
Weights load_weights(const char* path, DeviceBuffer& memory);

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_WEIGHTS_H_
