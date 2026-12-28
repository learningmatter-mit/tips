#include "forces.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "device.h"

namespace microuma::native {
namespace {

constexpr int kThreads = 128;
constexpr int kReductionValues = 9;

__global__ __launch_bounds__(kThreads) void forces_kernel(
    int32_t nlocal,
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ source,
    const float* __restrict__ edge_vectors,
    const float* __restrict__ edge_gradient,
    float* __restrict__ forces,
    float* __restrict__ virial_partials) {
  const int32_t center = static_cast<int32_t>(blockIdx.x);

  float values[kReductionValues]{};
  for (int64_t edge = row_ptr[center] + static_cast<int64_t>(threadIdx.x);
       edge < row_ptr[center + 1]; edge += static_cast<int64_t>(blockDim.x)) {
    const std::size_t edge3 = static_cast<std::size_t>(edge) * 3;
    const std::size_t source3 = static_cast<std::size_t>(source[edge]) * 3;
    const float rx = edge_vectors[edge3 + 0];
    const float ry = edge_vectors[edge3 + 1];
    const float rz = edge_vectors[edge3 + 2];
    const float gx = edge_gradient[edge3 + 0];
    const float gy = edge_gradient[edge3 + 1];
    const float gz = edge_gradient[edge3 + 2];
    atomicAdd(forces + source3 + 0, -gx);
    atomicAdd(forces + source3 + 1, -gy);
    atomicAdd(forces + source3 + 2, -gz);
    values[0] += gx;
    values[1] += gy;
    values[2] += gz;
    values[3] += gx * rx;
    values[4] += gy * ry;
    values[5] += gz * rz;
    values[6] += 0.5F * (gy * rz + gz * ry);
    values[7] += 0.5F * (gx * rz + gz * rx);
    values[8] += 0.5F * (gx * ry + gy * rx);
  }

  __shared__ float reductions[kReductionValues][kThreads];
#pragma unroll
  for (int value = 0; value < kReductionValues; ++value) {
    reductions[value][threadIdx.x] = values[value];
  }
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int value = 0; value < kReductionValues; ++value) {
        reductions[value][threadIdx.x] += reductions[value][threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const std::size_t center3 = static_cast<std::size_t>(center) * 3;
    atomicAdd(forces + center3 + 0, reductions[0][0]);
    atomicAdd(forces + center3 + 1, reductions[1][0]);
    atomicAdd(forces + center3 + 2, reductions[2][0]);
#pragma unroll
    for (int component = 0; component < 6; ++component) {
      virial_partials[static_cast<std::size_t>(component) * nlocal + center] =
          reductions[component + 3][0];
    }
  }
}

__global__ __launch_bounds__(kThreads) void virial_kernel(
    int32_t nlocal,
    const float* __restrict__ virial_partials,
    float* __restrict__ virial6) {
  const int component = static_cast<int>(blockIdx.x);
  float value = 0.0F;
  const float* partials =
      virial_partials + static_cast<std::size_t>(component) * nlocal;
  for (int32_t center = static_cast<int32_t>(threadIdx.x); center < nlocal;
       center += static_cast<int32_t>(blockDim.x)) {
    value += partials[center];
  }
  __shared__ float reduction[kThreads];
  reduction[threadIdx.x] = value;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) virial6[component] = reduction[0];
}

}  // namespace

void launch_forces_and_virial(
    int32_t nlocal,
    int32_t nall,
    const int64_t* row_ptr,
    const int32_t* source,
    const float* edge_vectors,
    const float* edge_gradient,
    float* forces,
    float* virial6,
    float* virial_partials,
    cudaStream_t stream) {
  check_cuda(
      cudaMemsetAsync(forces, 0, static_cast<std::size_t>(nall) * 3 * sizeof(float), stream),
      "clear the forces");
  check_cuda(cudaMemsetAsync(virial6, 0, 6 * sizeof(float), stream), "clear the virial");
  if (nlocal == 0) return;
  forces_kernel<<<nlocal, kThreads, 0, stream>>>(
      nlocal, row_ptr, source, edge_vectors, edge_gradient, forces, virial_partials);
  virial_kernel<<<6, kThreads, 0, stream>>>(nlocal, virial_partials, virial6);
  check_cuda(cudaGetLastError(), "launch forces and virial");
}

}  // namespace microuma::native
