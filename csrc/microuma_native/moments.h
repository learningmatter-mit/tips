#ifndef MICROUMA_NATIVE_MOMENTS_H_
#define MICROUMA_NATIVE_MOMENTS_H_

#include <cuda_runtime_api.h>

#include <cstdint>

#include "weights.h"

namespace microuma::native {

// The kernels evaluate node_count centers from node_begin on.
struct Graph {
  int32_t node_count;
  int32_t node_begin;
  const int32_t* z;
  const int64_t* row_ptr;
  const int32_t* source;
  const float* edge_vectors;
};

// Writes the normalized L0-L3 moments and the two normalization factors of
// every center.
void launch_moment_forward(
    const Graph& graph, const Weights& weights, float* state, cudaStream_t stream);

// Edge gradients from the gradients with respect to the raw moments and the
// neighborhood masses. The edges are scanned again. The normalization is in the
// reverse kernel of the invariants.
void launch_moment_backward(
    const Graph& graph,
    const Weights& weights,
    const float* grad_moments,
    const float* mass_gradient,
    float* edge_gradient,
    cudaStream_t stream);

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_MOMENTS_H_
