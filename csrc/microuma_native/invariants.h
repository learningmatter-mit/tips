#ifndef MICROUMA_NATIVE_INVARIANTS_H_
#define MICROUMA_NATIVE_INVARIANTS_H_

#include <cuda_runtime_api.h>

#include "weights.h"

namespace microuma::native {

// Writes the descriptor [rows,535]: 533 invariants of the moments and the two
// normalization divisors.
void launch_invariants_forward(
    int rows, const Weights& weights, const float* state, float* descriptor, cudaStream_t stream);

// Gradients with respect to the raw moments and the neighborhood masses, from
// the gradient with respect to the descriptor. state is the output of the
// moment kernel.
void launch_invariants_backward(
    int rows,
    const Weights& weights,
    const float* state,
    const float* grad_descriptor,
    float* grad_moments,
    float* mass_gradient,
    cudaStream_t stream);

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_INVARIANTS_H_
