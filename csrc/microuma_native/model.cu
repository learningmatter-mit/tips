#include "model.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "architecture.cuh"
#include "device.h"
#include "invariants.h"
#include "moments.h"
#include "weights.h"

namespace microuma::native {
namespace {

constexpr int kMaximumRows = 131072;  // atoms per pass
constexpr int kThreads = 256;
constexpr int kGeometryWidth = kDescriptorWidth - kChannels;

void check_cublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        std::string(operation) + ": cuBLAS status " + std::to_string(status));
  }
}

std::size_t elements(int rows, int width) {
  return static_cast<std::size_t>(rows) * width;
}

unsigned blocks_for(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// For the kernels with one warp per atom
unsigned warp_blocks_for(int rows) {
  constexpr unsigned kWarpsPerBlock = kThreads / 32;
  constexpr unsigned kMaximumBlocks = 1024;
  return std::min((rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kMaximumBlocks);
}

__device__ __forceinline__ float sigmoid(float value) {
  return 0.5F * (1.0F + tanhf(0.5F * value));
}

__device__ __forceinline__ float silu(float value) {
  return value * sigmoid(value);
}

__device__ __forceinline__ float silu_derivative(float value) {
  const float probability = sigmoid(value);
  return probability * (1.0F + value * (1.0F - probability));
}

__global__ void fold_scaled_weight_kernel(
    int count,
    int output_width,
    int descriptor_coordinate_begin,
    const float* source_weight,
    const float* descriptor_inverse_std,
    float* folded_weight) {
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += blockDim.x * gridDim.x) {
    const int input = index / output_width;
    folded_weight[index] = source_weight[index] *
        descriptor_inverse_std[descriptor_coordinate_begin + input];
  }
}

__global__ void fold_shared_bias_kernel(
    int output_width,
    int raw_width,
    int descriptor_coordinate_begin,
    const float* source_weight,
    const float* source_bias,
    const float* descriptor_mean,
    const float* descriptor_inverse_std,
    float* folded_bias) {
  for (int channel = blockIdx.x * blockDim.x + threadIdx.x;
       channel < output_width;
       channel += blockDim.x * gridDim.x) {
    float value = source_bias[channel];
    for (int input = 0; input < raw_width; ++input) {
      const int coordinate = descriptor_coordinate_begin + input;
      const float factor =
          -descriptor_mean[coordinate] * descriptor_inverse_std[coordinate];
      value = fmaf(source_weight[input * output_width + channel], factor, value);
    }
    folded_bias[channel] = value;
  }
}

__global__ void fold_species_bias_kernel(
    int output_width,
    int raw_width,
    int descriptor_coordinate_begin,
    const float* source_weight,
    const float* source_bias,
    const float* species_embedding,
    const float* descriptor_mean,
    const float* descriptor_inverse_std,
    float* folded_bias) {
  const int count = kTypes * output_width;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += blockDim.x * gridDim.x) {
    const int type = index / output_width;
    const int channel = index % output_width;
    float value = source_bias[channel];
    for (int input = 0; input < raw_width; ++input) {
      const int coordinate = descriptor_coordinate_begin + input;
      const float factor =
          -descriptor_mean[coordinate] * descriptor_inverse_std[coordinate];
      value = fmaf(source_weight[input * output_width + channel], factor, value);
    }
    for (int embedding = 0; embedding < kChannels; ++embedding) {
      const int coordinate = kDescriptorWidth + embedding;
      const float normalized =
          (species_embedding[static_cast<std::size_t>(type) * kChannels + embedding] -
           descriptor_mean[coordinate]) * descriptor_inverse_std[coordinate];
      value = fmaf(
          source_weight[(raw_width + embedding) * output_width + channel],
          normalized, value);
    }
    folded_bias[index] = value;
  }
}

__global__ void activation_kernel(
    int rows,
    int node_begin,
    const int32_t* z,
    const float* preactivation,
    const float* bias,
    const float* residual,
    const float* film_scale,
    const float* film_shift,
    int bias_stride,
    float* output) {
  constexpr int kVectorWidth = kHiddenWidth / 4;
  const std::size_t count = static_cast<std::size_t>(rows) * kVectorWidth;
  for (std::size_t vector_index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vector_index < count;
       vector_index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(vector_index / kVectorWidth);
    const int channel = 4 * static_cast<int>(vector_index % kVectorWidth);
    const std::size_t offset = 4 * vector_index;
    const int type =
        bias_stride != 0 || film_scale != nullptr
        ? element_type(z[node_begin + row])
        : 0;
    const float4 pre = *reinterpret_cast<const float4*>(preactivation + offset);
    const float4 b = *reinterpret_cast<const float4*>(
        bias + static_cast<std::size_t>(type) * bias_stride + channel);
    float4 value{
        silu(pre.x + b.x), silu(pre.y + b.y),
        silu(pre.z + b.z), silu(pre.w + b.w)};
    if (residual != nullptr) {
      const float4 skip = *reinterpret_cast<const float4*>(residual + offset);
      value.x += skip.x;
      value.y += skip.y;
      value.z += skip.z;
      value.w += skip.w;
    }
    if (film_scale != nullptr) {
      const std::size_t film_offset =
          static_cast<std::size_t>(type) * kHiddenWidth + channel;
      const float4 scale =
          *reinterpret_cast<const float4*>(film_scale + film_offset);
      const float4 shift =
          *reinterpret_cast<const float4*>(film_shift + film_offset);
      value = float4{
          value.x * scale.x + shift.x,
          value.y * scale.y + shift.y,
          value.z * scale.z + shift.z,
          value.w * scale.w + shift.w};
    }
    *reinterpret_cast<float4*>(output + offset) = value;
  }
}

__global__ void energy_head_kernel(
    int rows,
    int node_begin,
    const int32_t* z,
    const float* hidden,
    const float* weight,
    const float* bias,
    const float* atomic_reference,
    float* energy) {
  constexpr int kWarpsPerBlock = kThreads / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock +
      static_cast<int>(threadIdx.x) / 32;
  const int row_stride = static_cast<int>(gridDim.x) * kWarpsPerBlock;
  for (; row < rows; row += row_stride) {
    const int type = element_type(z[node_begin + row]);
    const float* input = hidden +
        static_cast<std::size_t>(row) * kHiddenWidth;
    const float* species_weight =
        weight + static_cast<std::size_t>(type) * kHiddenWidth;
    float value = 0.0F;
    for (int channel = lane; channel < kHiddenWidth;
         channel += 32) {
      value = fmaf(input[channel], species_weight[channel], value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) energy[node_begin + row] = value + bias[0] + atomic_reference[type];
  }
}

__global__ void cross_energy_kernel(
    int rows,
    int node_begin,
    const float* scalar_pre,
    const float* geometry_pre,
    const int32_t* z,
    const float* scalar_bias,
    const float* geometry_bias,
    const float* output_weight,
    float* energy) {
  constexpr int kWarpsPerBlock = kThreads / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock +
      static_cast<int>(threadIdx.x) / 32;
  const int row_stride = static_cast<int>(gridDim.x) * kWarpsPerBlock;
  for (; row < rows; row += row_stride) {
    const int type = element_type(z[node_begin + row]);
    const float* scalar = scalar_pre +
        static_cast<std::size_t>(row) * kCrossRank;
    const float* geometry = geometry_pre +
        static_cast<std::size_t>(row) * kCrossRank;
    float value = 0.0F;
    for (int rank = lane; rank < kCrossRank; rank += 32) {
      value = fmaf(
          silu(scalar[rank] + scalar_bias[rank]) *
              silu(geometry[rank] +
                   geometry_bias[static_cast<std::size_t>(type) * kCrossRank + rank]),
          output_weight[rank], value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) energy[node_begin + row] += value;
  }
}

__global__ void energy_head_backward_kernel(
    int rows,
    int node_begin,
    const int32_t* z,
    const float* head_weight,
    const float* preactivation,
    const float* bias,
    float* gradient,
    float* residual_gradient) {
  constexpr int kVectorWidth = kHiddenWidth / 4;
  const std::size_t count = static_cast<std::size_t>(rows) * kVectorWidth;
  for (std::size_t vector_index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vector_index < count;
       vector_index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(vector_index / kVectorWidth);
    const int channel = 4 * static_cast<int>(vector_index % kVectorWidth);
    const std::size_t offset = 4 * vector_index;
    const int type = element_type(z[node_begin + row]);
    const float4 upstream = *reinterpret_cast<const float4*>(
        head_weight + static_cast<std::size_t>(type) * kHiddenWidth + channel);
    const float4 pre = *reinterpret_cast<const float4*>(preactivation + offset);
    const float4 b = *reinterpret_cast<const float4*>(bias + channel);
    *reinterpret_cast<float4*>(gradient + offset) = float4{
        upstream.x * silu_derivative(pre.x + b.x),
        upstream.y * silu_derivative(pre.y + b.y),
        upstream.z * silu_derivative(pre.z + b.z),
        upstream.w * silu_derivative(pre.w + b.w)};
    *reinterpret_cast<float4*>(residual_gradient + offset) = upstream;
  }
}

__global__ void activation_backward_kernel(
    int rows,
    int node_begin,
    const int32_t* z,
    const float* upstream,
    const float* preactivation,
    const float* bias,
    const float* film_scale,
    int bias_stride,
    float* gradient,
    float* residual_gradient) {
  constexpr int kVectorWidth = kHiddenWidth / 4;
  const std::size_t count = static_cast<std::size_t>(rows) * kVectorWidth;
  for (std::size_t vector_index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vector_index < count;
       vector_index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(vector_index / kVectorWidth);
    const int channel = 4 * static_cast<int>(vector_index % kVectorWidth);
    const std::size_t offset = 4 * vector_index;
    const int type =
        bias_stride != 0 || film_scale != nullptr
        ? element_type(z[node_begin + row])
        : 0;
    float4 value = *reinterpret_cast<const float4*>(upstream + offset);
    if (film_scale != nullptr) {
      const float4 scale = *reinterpret_cast<const float4*>(
          film_scale + static_cast<std::size_t>(type) *
              kHiddenWidth + channel);
      value.x *= scale.x;
      value.y *= scale.y;
      value.z *= scale.z;
      value.w *= scale.w;
    }
    const float4 pre = *reinterpret_cast<const float4*>(preactivation + offset);
    const float4 b = *reinterpret_cast<const float4*>(
        bias + static_cast<std::size_t>(type) * bias_stride + channel);
    *reinterpret_cast<float4*>(gradient + offset) = float4{
        value.x * silu_derivative(pre.x + b.x),
        value.y * silu_derivative(pre.y + b.y),
        value.z * silu_derivative(pre.z + b.z),
        value.w * silu_derivative(pre.w + b.w)};
    if (residual_gradient != nullptr) {
      *reinterpret_cast<float4*>(residual_gradient + offset) = value;
    }
  }
}

__global__ void cross_backward_kernel(
    int rows,
    int node_begin,
    const int32_t* z,
    const float* scalar_pre,
    const float* geometry_pre,
    const float* scalar_bias,
    const float* geometry_bias,
    const float* output_weight,
    float* scalar_gradient,
    float* geometry_gradient) {
  const std::size_t count =
      static_cast<std::size_t>(rows) * kCrossRank;
  for (std::size_t index =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count;
       index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const int rank = static_cast<int>(index % kCrossRank);
    const int row = static_cast<int>(index / kCrossRank);
    const int type = element_type(z[node_begin + row]);
    const float scalar_value = scalar_pre[index] + scalar_bias[rank];
    const float geometry_value = geometry_pre[index] +
        geometry_bias[static_cast<std::size_t>(type) * kCrossRank + rank];
    const float weight = output_weight[rank];
    scalar_gradient[index] = weight * silu(geometry_value) *
        silu_derivative(scalar_value);
    geometry_gradient[index] = weight * silu(scalar_value) *
        silu_derivative(geometry_value);
  }
}

void gemm_forward(
    cublasHandle_t handle,
    int rows,
    int input_width,
    int input_stride,
    int output_width,
    const float* input,
    const float* weight,
    float* output) {
  const float alpha = 1.0F;
  const float beta = 0.0F;
  check_cublas(
      cublasSgemm(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, output_width, rows, input_width, &alpha, weight,
          output_width, input, input_stride, &beta, output, output_width),
      "forward GEMM");
}

void gemm_backward(
    cublasHandle_t handle,
    int rows,
    int input_width,
    int output_width,
    const float* gradient,
    const float* weight,
    float* output,
    int output_stride,
    float beta) {
  const float alpha = 1.0F;
  check_cublas(
      cublasSgemm(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, input_width, rows, output_width, &alpha, weight,
          output_width, gradient, output_width, &beta, output, output_stride),
      "backward GEMM");
}

}  // namespace

struct Model::Impl {
  using Arguments = std::tuple<
      int32_t, const int32_t*, const int64_t*, const int32_t*, const float*, float*, float*>;

  explicit Impl(const char* weights_path) : weights(load_weights(weights_path, weight_memory)) {
    fold_descriptor_scale();
    check_cublas(cublasCreate(&handle), "cublasCreate");
    check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
    check_cuda(
        cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "cudaStreamCreate");
  }

  ~Impl() {
    destroy_graph();
    if (handle != nullptr) (void)cublasDestroy(handle);
    if (capture_stream != nullptr) (void)cudaStreamDestroy(capture_stream);
  }

  // The first layers take (descriptor - mean) * inverse_std and the embedding
  // of the element. Both go into their weights and into one bias per element.
  void fold_descriptor_scale() {
    constexpr int kFittingWeights = kDescriptorWidth * kHiddenWidth;
    constexpr int kFittingBiases = kTypes * kHiddenWidth;
    constexpr int kScalarWeights = kChannels * kCrossRank;
    constexpr int kGeometryWeights = kGeometryWidth * kCrossRank;
    constexpr int kGeometryBiases = kTypes * kCrossRank;
    folded_memory.reserve(
        kFittingWeights + kFittingBiases + kScalarWeights + kCrossRank + kGeometryWeights +
        kGeometryBiases);
    fitting_weight = folded_memory.data();
    fitting_bias = fitting_weight + kFittingWeights;
    cross_scalar_weight = fitting_bias + kFittingBiases;
    cross_scalar_bias = cross_scalar_weight + kScalarWeights;
    cross_geometry_weight = cross_scalar_bias + kCrossRank;
    cross_geometry_bias = cross_geometry_weight + kGeometryWeights;

    const float* mean = weights.descriptor_mean;
    const float* inverse_std = weights.descriptor_inverse_std;
    fold_scaled_weight_kernel<<<blocks_for(kFittingWeights), kThreads>>>(
        kFittingWeights, kHiddenWidth, 0, weights.fitting_weight[0], inverse_std, fitting_weight);
    fold_species_bias_kernel<<<blocks_for(kFittingBiases), kThreads>>>(
        kHiddenWidth, kDescriptorWidth, 0, weights.fitting_weight[0], weights.fitting_bias[0],
        weights.species_embedding, mean, inverse_std, fitting_bias);
    fold_scaled_weight_kernel<<<blocks_for(kScalarWeights), kThreads>>>(
        kScalarWeights, kCrossRank, 0, weights.cross_scalar_weight, inverse_std,
        cross_scalar_weight);
    fold_shared_bias_kernel<<<blocks_for(kCrossRank), kThreads>>>(
        kCrossRank, kChannels, 0, weights.cross_scalar_weight, weights.cross_scalar_bias, mean,
        inverse_std, cross_scalar_bias);
    fold_scaled_weight_kernel<<<blocks_for(kGeometryWeights), kThreads>>>(
        kGeometryWeights, kCrossRank, kChannels, weights.cross_geometry_weight, inverse_std,
        cross_geometry_weight);
    fold_species_bias_kernel<<<blocks_for(kGeometryBiases), kThreads>>>(
        kCrossRank, kGeometryWidth, kChannels, weights.cross_geometry_weight,
        weights.cross_geometry_bias, weights.species_embedding, mean, inverse_std,
        cross_geometry_bias);
    check_cuda(cudaGetLastError(), "launch the folding kernels");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  }

  void destroy_graph() noexcept {
    if (graph_exec != nullptr) (void)cudaGraphExecDestroy(graph_exec);
    if (graph != nullptr) (void)cudaGraphDestroy(graph);
    graph_exec = nullptr;
    graph = nullptr;
  }

  void reserve(int nlocal) {
    const int rows = std::min(nlocal, kMaximumRows);
    if (rows <= capacity) return;
    destroy_graph();
    last_arguments = {};
    descriptor.reserve(elements(rows, kDescriptorWidth));
    state.reserve(elements(rows, kStateWidth));
    grad_moments.reserve(elements(rows, kMomentWidth));
    mass_gradient.reserve(elements(rows, 2));
    preactivation.reserve(elements(rows, kHiddenLayers * kHiddenWidth));
    scratch.reserve(elements(rows, 2 * kHiddenWidth));
    cross_preactivation.reserve(elements(rows, 2 * kCrossRank));
    capacity = rows;
  }

  // FiLM scales and shifts of the first two layers
  const float* film_scale(int layer) const {
    return layer < 2 ? weights.film_scale + layer * kTypes * kHiddenWidth : nullptr;
  }
  const float* film_shift(int layer) const {
    return layer < 2 ? weights.film_shift + layer * kTypes * kHiddenWidth : nullptr;
  }
  // The folded bias of the first layer has one row per element.
  const float* layer_bias(int layer) const {
    return layer == 0 ? fitting_bias : weights.fitting_bias[layer];
  }
  static int layer_bias_stride(int layer) { return layer == 0 ? kHiddenWidth : 0; }

  void energy_forward(
      int rows, int node_begin, const int32_t* z, float* energy, cudaStream_t stream) {
    check_cublas(cublasSetStream(handle, stream), "cublasSetStream");
    const unsigned blocks = blocks_for(elements(rows, kHiddenWidth / 4));
    float* hidden = scratch.data();
    float* next = hidden + elements(rows, kHiddenWidth);
    for (int layer = 0; layer < kHiddenLayers; ++layer) {
      float* pre = preactivation.data() + elements(rows, layer * kHiddenWidth);
      if (layer == 0) {
        gemm_forward(
            handle, rows, kDescriptorWidth, kDescriptorWidth, kHiddenWidth, descriptor.data(),
            fitting_weight, pre);
      } else {
        gemm_forward(
            handle, rows, kHiddenWidth, kHiddenWidth, kHiddenWidth, hidden,
            weights.fitting_weight[layer], pre);
      }
      float* output = layer == 0 ? hidden : next;
      activation_kernel<<<blocks, kThreads, 0, stream>>>(
          rows, node_begin, z, pre, layer_bias(layer), layer == 0 ? nullptr : hidden,
          film_scale(layer), film_shift(layer), layer_bias_stride(layer), output);
      if (layer > 0) std::swap(hidden, next);
    }
    energy_head_kernel<<<warp_blocks_for(rows), kThreads, 0, stream>>>(
        rows, node_begin, z, hidden, weights.fitting_head_weight, weights.fitting_head_bias,
        weights.atomic_references, energy);

    float* scalar_pre = cross_preactivation.data();
    float* geometry_pre = scalar_pre + elements(rows, kCrossRank);
    gemm_forward(
        handle, rows, kChannels, kDescriptorWidth, kCrossRank, descriptor.data(),
        cross_scalar_weight, scalar_pre);
    gemm_forward(
        handle, rows, kGeometryWidth, kDescriptorWidth, kCrossRank,
        descriptor.data() + kChannels, cross_geometry_weight, geometry_pre);
    cross_energy_kernel<<<warp_blocks_for(rows), kThreads, 0, stream>>>(
        rows, node_begin, scalar_pre, geometry_pre, z, cross_scalar_bias, cross_geometry_bias,
        weights.cross_output_weight, energy);
    check_cuda(cudaGetLastError(), "launch the energy kernels");
  }

  // Overwrites the descriptor with its gradient.
  void energy_backward(int rows, int node_begin, const int32_t* z, cudaStream_t stream) {
    const unsigned blocks = blocks_for(elements(rows, kHiddenWidth / 4));
    const auto pre = [&](int layer) {
      return preactivation.data() + elements(rows, layer * kHiddenWidth);
    };
    float* gradient = scratch.data();
    float* residual = gradient + elements(rows, kHiddenWidth);
    energy_head_backward_kernel<<<blocks, kThreads, 0, stream>>>(
        rows, node_begin, z, weights.fitting_head_weight, pre(kHiddenLayers - 1),
        layer_bias(kHiddenLayers - 1), gradient, residual);
    for (int layer = kHiddenLayers - 2; layer >= 0; --layer) {
      gemm_backward(
          handle, rows, kHiddenWidth, kHiddenWidth, gradient, weights.fitting_weight[layer + 1],
          residual, kHiddenWidth, 1.0F);
      activation_backward_kernel<<<blocks, kThreads, 0, stream>>>(
          rows, node_begin, z, residual, pre(layer), layer_bias(layer), film_scale(layer),
          layer_bias_stride(layer), gradient, layer == 0 ? nullptr : residual);
    }
    gemm_backward(
        handle, rows, kDescriptorWidth, kHiddenWidth, gradient, fitting_weight, descriptor.data(),
        kDescriptorWidth, 0.0F);

    const float* scalar_pre = cross_preactivation.data();
    const float* geometry_pre = scalar_pre + elements(rows, kCrossRank);
    float* scalar_gradient = scratch.data();
    float* geometry_gradient = scalar_gradient + elements(rows, kCrossRank);
    cross_backward_kernel<<<blocks_for(elements(rows, kCrossRank)), kThreads, 0, stream>>>(
        rows, node_begin, z, scalar_pre, geometry_pre, cross_scalar_bias, cross_geometry_bias,
        weights.cross_output_weight, scalar_gradient, geometry_gradient);
    gemm_backward(
        handle, rows, kChannels, kCrossRank, scalar_gradient, cross_scalar_weight,
        descriptor.data(), kDescriptorWidth, 1.0F);
    gemm_backward(
        handle, rows, kGeometryWidth, kCrossRank, geometry_gradient, cross_geometry_weight,
        descriptor.data() + kChannels, kDescriptorWidth, 1.0F);
    check_cuda(cudaGetLastError(), "launch the gradient kernels");
  }

  void run(const Arguments& arguments, cudaStream_t stream) {
    const auto& [nlocal, z, row_ptr, source, edge_vectors, atomic_energy, edge_gradient] =
        arguments;
    for (int begin = 0; begin < nlocal; begin += kMaximumRows) {
      const int rows = std::min(kMaximumRows, nlocal - begin);
      const Graph graph{rows, begin, z, row_ptr, source, edge_vectors};
      launch_moment_forward(graph, weights, state.data(), stream);
      launch_invariants_forward(rows, weights, state.data(), descriptor.data(), stream);
      energy_forward(rows, begin, z, atomic_energy, stream);
      energy_backward(rows, begin, z, stream);
      launch_invariants_backward(
          rows, weights, state.data(), descriptor.data(), grad_moments.data(),
          mass_gradient.data(), stream);
      launch_moment_backward(
          graph, weights, grad_moments.data(), mass_gradient.data(), edge_gradient, stream);
    }
  }

  // The second call with the same arguments records the kernels in a CUDA
  // graph, which it and the following calls launch.
  void compute(const Arguments& arguments, cudaStream_t stream) {
    reserve(std::get<0>(arguments));
    if (arguments != last_arguments) {
      destroy_graph();
      run(arguments, stream);
      last_arguments = arguments;
      return;
    }
    if (graph_exec == nullptr) capture_graph(arguments);
    check_cuda(cudaGraphLaunch(graph_exec, stream), "cudaGraphLaunch");
  }

  void capture_graph(const Arguments& arguments) {
    destroy_graph();
    check_cublas(cublasSetStream(handle, capture_stream), "cublasSetStream");
    check_cuda(
        cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal),
        "cudaStreamBeginCapture");
    try {
      run(arguments, capture_stream);
    } catch (...) {
      (void)cudaStreamEndCapture(capture_stream, &graph);
      throw;
    }
    check_cuda(cudaStreamEndCapture(capture_stream, &graph), "cudaStreamEndCapture");
    check_cuda(
        cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
  }

  DeviceBuffer weight_memory;
  Weights weights;
  DeviceBuffer folded_memory;
  float* fitting_weight = nullptr;
  float* fitting_bias = nullptr;
  float* cross_scalar_weight = nullptr;
  float* cross_scalar_bias = nullptr;
  float* cross_geometry_weight = nullptr;
  float* cross_geometry_bias = nullptr;

  cublasHandle_t handle = nullptr;
  cudaStream_t capture_stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  Arguments last_arguments;

  int capacity = 0;
  DeviceBuffer state;
  DeviceBuffer descriptor;
  DeviceBuffer grad_moments;
  DeviceBuffer mass_gradient;
  DeviceBuffer preactivation;
  DeviceBuffer scratch;
  DeviceBuffer cross_preactivation;
};

Model::Model(const char* weights_path) : impl_(std::make_unique<Impl>(weights_path)) {}

Model::~Model() = default;

void Model::compute(
    int32_t nlocal,
    const int32_t* z,
    const int64_t* row_ptr,
    const int32_t* source,
    const float* edge_vectors,
    float* atomic_energy,
    float* edge_gradient,
    cudaStream_t stream) {
  impl_->compute(
      {nlocal, z, row_ptr, source, edge_vectors, atomic_energy, edge_gradient}, stream);
}

}  // namespace microuma::native
