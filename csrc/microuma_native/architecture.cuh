#ifndef MICROUMA_NATIVE_ARCHITECTURE_CUH_
#define MICROUMA_NATIVE_ARCHITECTURE_CUH_

#include <cuda_runtime.h>

#include <cstdint>

namespace microuma::native {

inline constexpr int kTypes = 119;  // Z = 1 to 118 are types 0 to 117, and type 118 is padding

// Channels of the moments of degree L = 0, 1 and 2. L = 3 has one channel.
inline constexpr int kChannels = 128;
inline constexpr int kDegreeOneChannels = 16;
inline constexpr int kDegreeTwoChannels = 8;

// Values per atom
inline constexpr int kMomentWidth = 223;      // 128 + 3 * 16 + 5 * 8 + 7 * 1
inline constexpr int kStateWidth = 225;       // the moments and their two normalization factors
inline constexpr int kInvariantWidth = 533;   // rotation invariants of the moments
inline constexpr int kDescriptorWidth = 535;  // the invariants and the two normalization divisors

inline constexpr int kHiddenWidth = 384;
inline constexpr int kHiddenLayers = 5;
inline constexpr int kCrossRank = 64;

__device__ __forceinline__ int element_type(int32_t z) {
  return z >= 1 && z < kTypes ? z - 1 : kTypes - 1;
}

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_ARCHITECTURE_CUH_
