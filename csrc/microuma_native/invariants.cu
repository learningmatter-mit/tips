#include "invariants.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "angular.cuh"
#include "architecture.cuh"
#include "device.h"

namespace microuma::native {
namespace {

constexpr int kForwardThreads = 128;
constexpr int kBackwardThreads = 32;
constexpr float kCoupling222 = -0.58554004376911988F;

__device__ __forceinline__ float projected_value(
    int degree,
    int component,
    int rank,
    const float* projected_one,
    const float* projected_two,
    const float* degree_three) {
  if (degree == 1) {
    return projected_one[component * 8 + rank];
  }
  if (degree == 2) {
    return projected_two[component * 4 + rank];
  }
  return degree_three[component];
}

__device__ __forceinline__ float sparse_feature(
    const int32_t* meta,
    const int32_t* entry,
    const float* value,
    int probe,
    const float* projected_one,
    const float* projected_two,
    const float* degree_three) {
  const int packed_probe = entry[meta[5] + probe];
  const int rank_one = packed_probe & 0xff;
  const int rank_two = (packed_probe >> 8) & 0xff;
  const int rank_three = (packed_probe >> 16) & 0xff;
  float result = 0.0F;
  for (int index = 0; index < meta[4]; ++index) {
    const int packed = entry[meta[3] + index];
    const int component_one = packed & 0xff;
    const int component_two = (packed >> 8) & 0xff;
    const int component_three = (packed >> 16) & 0xff;
    const float product =
        projected_value(meta[0], component_one, rank_one,
                        projected_one, projected_two, degree_three) *
        projected_value(meta[1], component_two, rank_two,
                        projected_one, projected_two, degree_three) *
        projected_value(meta[2], component_three, rank_three,
                        projected_one, projected_two, degree_three);
    result = fmaf(value[meta[3] + index], product, result);
  }
  return result * value[meta[5] + probe];
}

__global__ __launch_bounds__(kForwardThreads, 6) void invariants_forward_kernel(
    const float* state,
    const float* matrices,
    const int32_t* cubic_blocks,
    const int32_t* cubic_indices,
    const float* cubic_coefficients,
    float* descriptor) {
  const int node = blockIdx.x;
  const int thread = threadIdx.x;
  const float* moments = state + static_cast<std::size_t>(node) * kStateWidth;
  float* output =
      descriptor + static_cast<std::size_t>(node) * kDescriptorWidth;
  __shared__ float aligned_one[3 * 16];
  __shared__ float aligned_two[5 * 8];
  __shared__ float projected_one[3 * 8];
  __shared__ float projected_two[5 * 4];
  __shared__ float quadrupole[4 * 9];

  for (int index = thread; index < 3 * 16; index += kForwardThreads) {
    const int component = index / 16;
    const int output_channel = index % 16;
    float value = 0.0F;
#pragma unroll
    for (int input_channel = 0; input_channel < 16; ++input_channel) {
      value = fmaf(moments[128 + component * 16 + input_channel],
                   matrices[input_channel * 16 + output_channel], value);
    }
    aligned_one[index] = value;
  }
  for (int index = thread; index < 5 * 8; index += kForwardThreads) {
    const int component = index / 8;
    const int output_channel = index % 8;
    float value = 0.0F;
#pragma unroll
    for (int input_channel = 0; input_channel < 8; ++input_channel) {
      value = fmaf(moments[176 + component * 8 + input_channel],
                   matrices[2 * 256 + input_channel * 16 + output_channel],
                   value);
    }
    aligned_two[index] = value;
  }
  __syncthreads();
  for (int index = thread; index < 3 * 8; index += kForwardThreads) {
    const int component = index / 8;
    const int rank = index % 8;
    float value = 0.0F;
#pragma unroll
    for (int channel = 0; channel < 16; ++channel) {
      value = fmaf(aligned_one[component * 16 + channel],
                   matrices[4 * 256 + channel * 16 + rank], value);
    }
    projected_one[index] = value;
  }
  for (int index = thread; index < 5 * 4; index += kForwardThreads) {
    const int component = index / 4;
    const int rank = index % 4;
    float value = 0.0F;
#pragma unroll
    for (int channel = 0; channel < 8; ++channel) {
      value = fmaf(aligned_two[component * 8 + channel],
                   matrices[6 * 256 + channel * 16 + rank], value);
    }
    projected_two[index] = value;
  }
  __syncthreads();
  if (thread < 4) {
    const Matrix3 matrix = channel_matrix<4>(projected_two, thread);
#pragma unroll
    for (int coordinate = 0; coordinate < 9; ++coordinate) {
      quadrupole[thread * 9 + coordinate] = matrix.x[coordinate];
    }
  }
  __syncthreads();

  for (int coordinate = thread; coordinate < 128; coordinate += kForwardThreads) {
    output[coordinate] = moments[coordinate];
  }
  for (int feature = thread; feature < 136; feature += kForwardThreads) {
    const int coordinate = 128 + feature;
    output[coordinate] = gram_feature<3, 16>(aligned_one, feature);
  }
  for (int feature = thread; feature < 36; feature += kForwardThreads) {
    const int coordinate = 264 + feature;
    output[coordinate] = gram_feature<5, 8>(aligned_two, feature);
  }
  if (thread == 0) {
    output[300] = gram_feature<7, 1>(moments + 216, 0);
  }
  for (int feature = thread; feature < 144; feature += kForwardThreads) {
    const int coordinate = 301 + feature;
    output[coordinate] = vector_vector_tensor_feature<8, 4>(projected_one, quadrupole, feature);
  }
  for (int row = 0; row < 2; ++row) {
    const int32_t* meta = cubic_blocks + row * 8;
    for (int probe = thread; probe < meta[6]; probe += kForwardThreads) {
      const int coordinate = meta[7] + probe;
      output[coordinate] = sparse_feature(
          meta, cubic_indices, cubic_coefficients, probe, projected_one, projected_two,
          moments + 216);
    }
  }
  for (int feature = thread; feature < 20; feature += kForwardThreads) {
    int first;
    int second;
    int third;
    upper_triple(feature, 4, first, second, third);
    Matrix3 matrices_three[3];
    const int ranks[3] = {first, second, third};
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
#pragma unroll
      for (int coordinate = 0; coordinate < 9; ++coordinate) {
        matrices_three[slot].x[coordinate] =
            quadrupole[ranks[slot] * 9 + coordinate];
      }
    }
    const int coordinate = 477 + feature;
    output[coordinate] = kCoupling222 * triple_scale(first, second, third) *
        trace_product(matrices_three[0], matrices_three[1], matrices_three[2]);
  }
  for (int feature = thread; feature < 32; feature += kForwardThreads) {
    const int tensor_rank = feature / 8;
    const int vector_rank = feature % 8;
    Matrix3 matrix;
#pragma unroll
    for (int coordinate = 0; coordinate < 9; ++coordinate) {
      matrix.x[coordinate] = quadrupole[tensor_rank * 9 + coordinate];
    }
    float vector[3];
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      vector[component] = projected_one[component * 8 + vector_rank];
    }
    float product[3];
    matrix_vector(matrix, vector, product);
    const int coordinate = 501 + feature;
    output[coordinate] = fmaf(
        product[0], product[0], fmaf(product[1], product[1], product[2] * product[2]));
  }
  for (int index = thread; index < 2; index += kForwardThreads) {
    output[kInvariantWidth + index] = 1.0F / moments[kMomentWidth + index];
  }
}

__global__ void invariants_backward_kernel(
    const float* state,
    const float* matrices,
    const int32_t* cubic_blocks,
    const int32_t* cubic_indices,
    const float* cubic_coefficients,
    const float* grad_descriptor,
    float* grad_moments,
    float* mass_gradient) {
  const int node = blockIdx.x;
  const int thread = threadIdx.x;
  const float* moments = state + static_cast<std::size_t>(node) * kStateWidth;
  const float* input_gradient =
      grad_descriptor + static_cast<std::size_t>(node) * kDescriptorWidth;
  float* output =
      grad_moments + static_cast<std::size_t>(node) * kMomentWidth;
  __shared__ float aligned_one[3 * 16];
  __shared__ float aligned_two[5 * 8];
  __shared__ float projected_one[3 * 8];
  __shared__ float projected_two[5 * 4];
  __shared__ float quadrupole[4 * 9];
  __shared__ float grad_projected_one[3 * 8];
  __shared__ float grad_projected_two[5 * 4];
  __shared__ float grad_degree_three[7];
  __shared__ float grad_aligned_one[3 * 16];
  __shared__ float grad_aligned_two[5 * 8];
  __shared__ float upstream[kDescriptorWidth];
  __shared__ float scalar_dot_shared[kBackwardThreads];
  __shared__ float angular_dot_shared[kBackwardThreads];
  __shared__ float quadrupole_vector[4 * 8 * 3];
  __shared__ float quadrupole_squared_vector[4 * 8 * 3];
  for (int coordinate = thread; coordinate < kDescriptorWidth;
       coordinate += kBackwardThreads) {
    upstream[coordinate] = input_gradient[coordinate];
  }
  __syncthreads();

  for (int index = thread; index < 3 * 16; index += kBackwardThreads) {
    const int component = index / 16;
    const int output_channel = index % 16;
    float value = 0.0F;
#pragma unroll
    for (int input_channel = 0; input_channel < 16; ++input_channel) {
      value = fmaf(moments[128 + component * 16 + input_channel],
                   matrices[input_channel * 16 + output_channel], value);
    }
    aligned_one[index] = value;
  }
  for (int index = thread; index < 5 * 8; index += kBackwardThreads) {
    const int component = index / 8;
    const int output_channel = index % 8;
    float value = 0.0F;
#pragma unroll
    for (int input_channel = 0; input_channel < 8; ++input_channel) {
      value = fmaf(moments[176 + component * 8 + input_channel],
                   matrices[2 * 256 + input_channel * 16 + output_channel],
                   value);
    }
    aligned_two[index] = value;
  }
  __syncthreads();
  for (int index = thread; index < 3 * 8; index += kBackwardThreads) {
    const int component = index / 8;
    const int rank = index % 8;
    float value = 0.0F;
#pragma unroll
    for (int channel = 0; channel < 16; ++channel) {
      value = fmaf(aligned_one[component * 16 + channel],
                   matrices[4 * 256 + channel * 16 + rank], value);
    }
    projected_one[index] = value;
  }
  for (int index = thread; index < 5 * 4; index += kBackwardThreads) {
    const int component = index / 4;
    const int rank = index % 4;
    float value = 0.0F;
#pragma unroll
    for (int channel = 0; channel < 8; ++channel) {
      value = fmaf(aligned_two[component * 8 + channel],
                   matrices[6 * 256 + channel * 16 + rank], value);
    }
    projected_two[index] = value;
  }
  __syncthreads();
  if (thread < 4) {
    const Matrix3 matrix = channel_matrix<4>(projected_two, thread);
#pragma unroll
    for (int coordinate = 0; coordinate < 9; ++coordinate) {
      quadrupole[thread * 9 + coordinate] = matrix.x[coordinate];
    }
  }
  __syncthreads();

  for (int index = thread; index < 4 * 8 * 3; index += kBackwardThreads) {
    const int tensor_rank = index / (8 * 3);
    const int remainder = index % (8 * 3);
    const int vector_rank = remainder / 3;
    const int axis = remainder % 3;
    quadrupole_vector[index] = fmaf(
        quadrupole[tensor_rank * 9 + axis * 3 + 0],
        projected_one[0 * 8 + vector_rank],
        fmaf(
            quadrupole[tensor_rank * 9 + axis * 3 + 1],
            projected_one[1 * 8 + vector_rank],
            quadrupole[tensor_rank * 9 + axis * 3 + 2] *
                projected_one[2 * 8 + vector_rank]));
  }
  __syncthreads();
  for (int index = thread; index < 4 * 8 * 3; index += kBackwardThreads) {
    const int tensor_rank = index / (8 * 3);
    const int remainder = index % (8 * 3);
    const int vector_rank = remainder / 3;
    const int axis = remainder % 3;
    const int vector_offset = (tensor_rank * 8 + vector_rank) * 3;
    quadrupole_squared_vector[index] = fmaf(
        quadrupole[tensor_rank * 9 + axis * 3 + 0],
        quadrupole_vector[vector_offset + 0],
        fmaf(
            quadrupole[tensor_rank * 9 + axis * 3 + 1],
            quadrupole_vector[vector_offset + 1],
            quadrupole[tensor_rank * 9 + axis * 3 + 2] *
                quadrupole_vector[vector_offset + 2]));
  }
  __syncthreads();

  for (int index = thread; index < 3 * 8; index += kBackwardThreads) {
    const int axis = index / 8;
    const int vector_rank = index % 8;
    float gradient = 0.0F;
#pragma unroll
    for (int tensor_rank = 0; tensor_rank < 4; ++tensor_rank) {
#pragma unroll
      for (int partner = 0; partner < 8; ++partner) {
        const int first = min(vector_rank, partner);
        const int second = max(vector_rank, partner);
        const int feature = upper_pair_index(first, second, 8) * 4 + tensor_rank;
        const float scale = -kInvSqrtFive *
            (first == second ? 1.0F : kSqrtTwo) * upstream[301 + feature];
        const float product = quadrupole_vector[
            (tensor_rank * 8 + partner) * 3 + axis];
        gradient += (partner == vector_rank)
            ? 2.0F * scale * product
            : scale * product;
      }
      const float scale =
          2.0F * upstream[501 + tensor_rank * 8 + vector_rank];
      gradient += scale * quadrupole_squared_vector[
          (tensor_rank * 8 + vector_rank) * 3 + axis];
    }
    grad_projected_one[index] = gradient;
  }
  for (int index = thread; index < 5 * 4; index += kBackwardThreads) {
    const int component = index / 4;
    const int tensor_rank = index % 4;
    float gradient = 0.0F;
    for (int pair = 0; pair < 36; ++pair) {
      int first;
      int second;
      upper_pair(pair, 8, first, second);
      float left[3];
      float right[3];
#pragma unroll
      for (int axis = 0; axis < 3; ++axis) {
        left[axis] = projected_one[axis * 8 + first];
        right[axis] = projected_one[axis * 8 + second];
      }
      const int feature = pair * 4 + tensor_rank;
      const float scale = -kInvSqrtFive *
          (first == second ? 1.0F : kSqrtTwo) * upstream[301 + feature];
      gradient += scale * packed_bilinear_component(left, right, component);
    }
#pragma unroll
    for (int vector_rank = 0; vector_rank < 8; ++vector_rank) {
      float product[3];
      float vector[3];
#pragma unroll
      for (int axis = 0; axis < 3; ++axis) {
        product[axis] = quadrupole_vector[
            (tensor_rank * 8 + vector_rank) * 3 + axis];
        vector[axis] = projected_one[axis * 8 + vector_rank];
      }
      const float scale =
          2.0F * upstream[501 + tensor_rank * 8 + vector_rank];
      gradient += scale * packed_bilinear_component(product, vector, component);
    }
    grad_projected_two[index] = gradient;
  }
  for (int component = thread; component < 7; component += kBackwardThreads) {
    grad_degree_three[component] =
        2.0F * upstream[300] * moments[216 + component];
  }
  __syncthreads();

  for (int feature = thread; feature < 20; feature += kBackwardThreads) {
    int first;
    int second;
    int third;
    upper_triple(feature, 4, first, second, third);
    const int ranks[3] = {first, second, third};
    Matrix3 q[3];
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
#pragma unroll
      for (int coordinate = 0; coordinate < 9; ++coordinate) {
        q[slot].x[coordinate] = quadrupole[ranks[slot] * 9 + coordinate];
      }
    }
    const float scale = kCoupling222 * triple_scale(first, second, third) *
        upstream[477 + feature];
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        atomicAdd(grad_projected_two + component * 4 + ranks[slot],
                  scale * basis_trace_product(
                      component, q[(slot + 1) % 3], q[(slot + 2) % 3]));
      }
    }
  }

  for (int row = 0; row < 2; ++row) {
    const int32_t* meta = cubic_blocks + row * 8;
    for (int probe = thread; probe < meta[6]; probe += kBackwardThreads) {
      const int packed_probe = cubic_indices[meta[5] + probe];
      const int ranks[3] = {
          packed_probe & 0xff,
          (packed_probe >> 8) & 0xff,
          (packed_probe >> 16) & 0xff};
      const float feature_gradient = upstream[meta[7] + probe] *
          cubic_coefficients[meta[5] + probe];
      for (int index = 0; index < meta[4]; ++index) {
        const int packed = cubic_indices[meta[3] + index];
        const int components[3] = {
            packed & 0xff,
            (packed >> 8) & 0xff,
            (packed >> 16) & 0xff};
        const float coefficient =
            feature_gradient * cubic_coefficients[meta[3] + index];
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          float contribution = coefficient;
#pragma unroll
          for (int other = 0; other < 3; ++other) {
            if (other != slot) {
              contribution *= projected_value(
                  meta[other], components[other], ranks[other], projected_one,
                  projected_two, moments + 216);
            }
          }
          if (meta[slot] == 1) {
            atomicAdd(grad_projected_one + components[slot] * 8 + ranks[slot],
                      contribution);
          } else if (meta[slot] == 2) {
            atomicAdd(grad_projected_two + components[slot] * 4 + ranks[slot],
                      contribution);
          } else {
            atomicAdd(grad_degree_three + components[slot], contribution);
          }
        }
      }
    }
  }
  __syncthreads();

  for (int index = thread; index < 3 * 16; index += kBackwardThreads) {
    const int component = index / 16;
    const int channel = index % 16;
    float gradient = 0.0F;
    for (int partner = 0; partner < 16; ++partner) {
      const int first = min(channel, partner);
      const int second = max(channel, partner);
      const int feature = upper_pair_index(first, second, 16);
      if (partner == channel) {
        gradient = fmaf(
            upstream[128 + feature],
            aligned_one[component * 16 + channel], gradient);
        gradient = fmaf(
            upstream[128 + feature],
            aligned_one[component * 16 + channel], gradient);
      } else {
        gradient = fmaf(
            upstream[128 + feature] * kSqrtTwo,
            aligned_one[component * 16 + partner], gradient);
      }
    }
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      gradient = fmaf(grad_projected_one[component * 8 + rank],
                      matrices[4 * 256 + channel * 16 + rank], gradient);
    }
    grad_aligned_one[index] = gradient;
  }
  for (int index = thread; index < 5 * 8; index += kBackwardThreads) {
    const int component = index / 8;
    const int channel = index % 8;
    float gradient = 0.0F;
    for (int partner = 0; partner < 8; ++partner) {
      const int first = min(channel, partner);
      const int second = max(channel, partner);
      const int feature = upper_pair_index(first, second, 8);
      if (partner == channel) {
        gradient = fmaf(
            upstream[264 + feature],
            aligned_two[component * 8 + channel], gradient);
        gradient = fmaf(
            upstream[264 + feature],
            aligned_two[component * 8 + channel], gradient);
      } else {
        gradient = fmaf(
            upstream[264 + feature] * kSqrtTwo,
            aligned_two[component * 8 + partner], gradient);
      }
    }
#pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      gradient = fmaf(grad_projected_two[component * 4 + rank],
                      matrices[6 * 256 + channel * 16 + rank], gradient);
    }
    grad_aligned_two[index] = gradient;
  }
  __syncthreads();

  for (int coordinate = thread; coordinate < 128; coordinate += kBackwardThreads) {
    output[coordinate] = upstream[coordinate];
  }
  for (int index = thread; index < 3 * 16; index += kBackwardThreads) {
    const int component = index / 16;
    const int input_channel = index % 16;
    float gradient = 0.0F;
#pragma unroll
    for (int output_channel = 0; output_channel < 16; ++output_channel) {
      gradient = fmaf(grad_aligned_one[component * 16 + output_channel],
                      matrices[input_channel * 16 + output_channel], gradient);
    }
    output[128 + index] = gradient;
  }
  for (int index = thread; index < 5 * 8; index += kBackwardThreads) {
    const int component = index / 8;
    const int input_channel = index % 8;
    float gradient = 0.0F;
#pragma unroll
    for (int output_channel = 0; output_channel < 8; ++output_channel) {
      gradient = fmaf(grad_aligned_two[component * 8 + output_channel],
                      matrices[2 * 256 + input_channel * 16 + output_channel],
                      gradient);
    }
    output[176 + index] = gradient;
  }
  for (int component = thread; component < 7; component += kBackwardThreads) {
    output[216 + component] = grad_degree_three[component];
  }
  __syncthreads();
  float scalar_dot = 0.0F;
  float angular_dot = 0.0F;
  for (int coordinate = thread; coordinate < kMomentWidth; coordinate += kBackwardThreads) {
    float& dot = coordinate < 128 ? scalar_dot : angular_dot;
    dot += output[coordinate] * moments[coordinate];
  }
  scalar_dot_shared[thread] = scalar_dot;
  angular_dot_shared[thread] = angular_dot;
  __syncthreads();
  for (int offset = kBackwardThreads / 2; offset > 0; offset >>= 1) {
    if (thread < offset) {
      scalar_dot_shared[thread] += scalar_dot_shared[thread + offset];
      angular_dot_shared[thread] += angular_dot_shared[thread + offset];
    }
    __syncthreads();
  }
  const float scalar_normalizer = moments[kMomentWidth];
  const float angular_normalizer = moments[kMomentWidth + 1];
  if (thread == 0) {
    mass_gradient[2 * node + 0] = 0.5F * scalar_normalizer *
        (upstream[kInvariantWidth] - scalar_dot_shared[0] * scalar_normalizer);
    mass_gradient[2 * node + 1] = 0.5F * angular_normalizer *
        (upstream[kInvariantWidth + 1] - angular_dot_shared[0] * angular_normalizer);
  }
  for (int coordinate = thread; coordinate < kMomentWidth;
       coordinate += kBackwardThreads) {
    output[coordinate] *=
        coordinate < 128 ? scalar_normalizer : angular_normalizer;
  }
}

}  // namespace

void launch_invariants_forward(
    int rows, const Weights& weights, const float* state, float* descriptor, cudaStream_t stream) {
  invariants_forward_kernel<<<rows, kForwardThreads, 0, stream>>>(
      state, weights.angular_projections, weights.cubic_blocks, weights.cubic_indices,
      weights.cubic_coefficients, descriptor);
  check_cuda(cudaGetLastError(), "launch invariants forward");
}

void launch_invariants_backward(
    int rows,
    const Weights& weights,
    const float* state,
    const float* grad_descriptor,
    float* grad_moments,
    float* mass_gradient,
    cudaStream_t stream) {
  invariants_backward_kernel<<<rows, kBackwardThreads, 0, stream>>>(
      state, weights.angular_projections, weights.cubic_blocks, weights.cubic_indices,
      weights.cubic_coefficients, grad_descriptor, grad_moments, mass_gradient);
  check_cuda(cudaGetLastError(), "launch invariants backward");
}

}  // namespace microuma::native
