#include "moments.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "device.h"

namespace microuma::native {
namespace {

// One block per center. The edges are processed in batches, and the threads
// change their roles for every batch:
//   1. thread = edge: the elements of the neighbors and the visiting order
//   2. a group of threads = edge: geometry and radial modes
//   3. thread = channel: all threads visit all edges of the batch
//   4. backward only, thread = edge: the gradient of the edge vector
constexpr int kLanes = 32;
constexpr int kBatch = 32;
constexpr int kForwardThreads = 128;
constexpr int kBackwardThreads = 64;
constexpr unsigned kAllLanes = 0xffffffffU;

constexpr int kRadialModes = 4;
constexpr int kIntervals = 3000;
constexpr float kIntervalWidth = 0.002F;
constexpr float kCutoff = 6.0F;

constexpr int kVectorOffset = kChannels;
constexpr int kTensorOffset = kVectorOffset + 3 * kDegreeOneChannels;
constexpr int kOctupoleOffset = kTensorOffset + 5 * kDegreeTwoChannels;

constexpr float kSqrt3 = 1.7320508075688773F;
constexpr float kSqrt15 = 3.8729833462074169F;
constexpr float kSqrt3Over8 = 0.6123724356957945F;
constexpr float kSqrt5Over8 = 0.7905694150420949F;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int distance = kLanes / 2; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(kAllLanes, value, distance);
  }
  return value;
}

// Sums of four values over a warp with 6 shuffles instead of 20. The lanes 8 i
// to 8 i + 7 return the sum of values[i].
__device__ __forceinline__ float warp_sum_of_four(int lane, const float (&values)[4]) {
  const bool upper_half = (lane & 16) != 0;
  const float even = (upper_half ? values[2] : values[0]) +
      __shfl_xor_sync(kAllLanes, upper_half ? values[0] : values[2], 16);
  const float odd = (upper_half ? values[3] : values[1]) +
      __shfl_xor_sync(kAllLanes, upper_half ? values[1] : values[3], 16);
  const bool odd_quarter = (lane & 8) != 0;
  float sum = (odd_quarter ? odd : even) +
      __shfl_xor_sync(kAllLanes, odd_quarter ? even : odd, 8);
#pragma unroll
  for (int distance = 4; distance > 0; distance /= 2) {
    sum += __shfl_xor_sync(kAllLanes, sum, distance);
  }
  return sum;
}

// Visiting order of the edges of a batch. Neighbors of the same element follow
// each other, so that their coefficients are loaded once.
struct VisitingOrder {
  int32_t keys[kBatch];  // element of the neighbor * kBatch + slot
  int32_t slots[kBatch];

  __device__ __forceinline__ void set_element(int slot, int element) {
    keys[slot] = element * kBatch + slot;
  }
  __device__ __forceinline__ int element(int slot) const { return keys[slot] / kBatch; }

  __device__ __forceinline__ void insert(int slot, int count) {
    const int32_t key = keys[slot];
    int position = 0;
    for (int other = 0; other < count; ++other) position += keys[other] < key;
    slots[position] = slot;
  }
};

struct EdgeGeometry {
  float3 direction;
  float inverse_distance;
  float envelope;
  float envelope_slope;
  float offset;  // from the start of the table interval
  int32_t interval;
};

__device__ __forceinline__ EdgeGeometry edge_geometry(const float* vector) {
  const float x = vector[0];
  const float y = vector[1];
  const float z = vector[2];
  const float squared = x * x + (y * y + (z * z + 1.0e-14F));
  EdgeGeometry edge;
  edge.inverse_distance = rsqrtf(squared);
  edge.direction = make_float3(
      x * edge.inverse_distance, y * edge.inverse_distance, z * edge.inverse_distance);
  const float distance = squared * edge.inverse_distance;

  const float t = fminf(distance / kCutoff, 1.0F);
  const float gap = 1.0F - t;
  const float gap3 = gap * gap * gap;
  const float t2 = t * t;
  edge.envelope = gap3 * gap * (1.0F + t * (4.0F + t * (10.0F + t * (20.0F + t * 35.0F))));
  edge.envelope_slope = (-280.0F / kCutoff) * t2 * t2 * gap3;

  edge.interval = min(static_cast<int>(distance / kIntervalWidth), kIntervals - 1);
  edge.offset = distance - static_cast<float>(edge.interval) * kIntervalWidth;
  return edge;
}

struct TableColumn {
  float4 low;   // a_0..a_3
  float2 high;  // a_4, a_5
};

// Coefficients of one channel for an ordered pair of elements.
struct PairCoefficients {
  float4 mixing;
  float2 film;
};

// The value w f_c and its derivative d(w f_c)/dr are linear in the coefficients
// of the table and of the pair, with weights that are the same for all channels.
struct alignas(16) RadialWeights {
  float4 low;                 // of a_0..a_3; low.x is also the weight of the shift
  float modes[kRadialModes];  // w M_q or d(w M_q)/dr
  float2 high;                // of a_4, a_5
  int32_t interval;
  int32_t pair;

  __device__ __forceinline__ float apply(const TableColumn& column) const {
    return low.x * column.low.x + low.y * column.low.y + low.z * column.low.z +
        low.w * column.low.w + high.x * column.high.x + high.y * column.high.y;
  }
  __device__ __forceinline__ float apply(
      const TableColumn& column, const PairCoefficients& coefficients) const {
    const float4& mixing = coefficients.mixing;
    return coefficients.film.x * apply(column) + coefficients.film.y * low.x +
        mixing.x * modes[0] + mixing.y * modes[1] + mixing.z * modes[2] + mixing.w * modes[3];
  }
};

// Weights without the modes: w s^n, and d(w s^n)/dr = s^(n-1) (n w + s dw/dr).
__device__ __forceinline__ RadialWeights value_weights(const EdgeGeometry& edge, int32_t pair) {
  const float s = edge.offset;
  const float s2 = s * s;
  const float w = edge.envelope;
  RadialWeights out;
  out.low = make_float4(w, w * s, w * s2, w * s2 * s);
  out.high = make_float2(out.low.x * (s2 * s2), out.low.y * (s2 * s2));
  out.interval = edge.interval;
  out.pair = pair;
  return out;
}

__device__ __forceinline__ RadialWeights slope_weights(const EdgeGeometry& edge, int32_t pair) {
  const float s = edge.offset;
  const float s2 = s * s;
  const float w = edge.envelope;
  const float step = s * edge.envelope_slope;
  RadialWeights out;
  out.low = make_float4(
      edge.envelope_slope, w + step, s * (2.0F * w + step), s2 * (3.0F * w + step));
  out.high = make_float2(s2 * s * (4.0F * w + step), s2 * s2 * (5.0F * w + step));
  out.interval = edge.interval;
  out.pair = pair;
  return out;
}

// All members but the modes, which other threads of the group write.
__device__ __forceinline__ void store_weights(const RadialWeights& weights, RadialWeights& out) {
  out.low = weights.low;
  out.high = weights.high;
  out.interval = weights.interval;
  out.pair = weights.pair;
}

struct Tables {
  static constexpr int kColumns = kChannels + kRadialModes;

  const float* radial;
  const float* film;
  const float* mixing;

  __device__ __forceinline__ TableColumn column(int32_t interval, int index) const {
    const float* row = radial + static_cast<std::size_t>(interval) * (6 * kColumns);
    return {reinterpret_cast<const float4*>(row)[index],
            reinterpret_cast<const float2*>(row + 4 * kColumns)[index]};
  }

  __device__ __forceinline__ PairCoefficients coefficients(int32_t pair, int channel) const {
    const std::size_t entry = static_cast<std::size_t>(pair) * kChannels + channel;
    return {reinterpret_cast<const float4*>(mixing)[entry],
            reinterpret_cast<const float2*>(film)[entry]};
  }
};

struct ForwardEdge {
  RadialWeights value;
  float harmonics[15];  // w Y1, w Y2, w Y3
};

__device__ __forceinline__ void set_harmonics(const EdgeGeometry& edge, float* out) {
  const float x = edge.direction.x;
  const float y = edge.direction.y;
  const float z = edge.direction.z;
  const float w = edge.envelope;
  const float real2 = x * x - y * y;  // (x + iy)^2
  const float imag2 = 2.0F * x * y;
  const float zz = z * z;
  out[0] = w * x;
  out[1] = w * y;
  out[2] = w * z;
  out[3] = w * (0.5F * kSqrt3) * imag2;
  out[4] = w * kSqrt3 * y * z;
  out[5] = w * (1.5F * zz - 0.5F);
  out[6] = w * kSqrt3 * x * z;
  out[7] = w * (0.5F * kSqrt3) * real2;
  const float zonal = w * kSqrt3Over8 * (5.0F * zz - 1.0F);
  out[8] = w * kSqrt5Over8 * (x * imag2 + y * real2);
  out[9] = w * (0.5F * kSqrt15) * z * imag2;
  out[10] = zonal * y;
  out[11] = w * z * (2.5F * zz - 1.5F);
  out[12] = zonal * x;
  out[13] = w * (0.5F * kSqrt15) * z * real2;
  out[14] = w * kSqrt5Over8 * (x * real2 - y * imag2);
}

// The bound of 10 blocks per SM makes the compiler save registers.
__global__ __launch_bounds__(kForwardThreads, 10) void moment_forward_kernel(
    Graph graph, Tables tables, float* state) {
  constexpr int kGroup = kForwardThreads / kBatch;
  constexpr int kWarps = kForwardThreads / kLanes;
  const int thread = threadIdx.x;
  const int row = blockIdx.x;
  const int node = graph.node_begin + row;
  const int64_t begin = graph.row_ptr[node];
  const int64_t end = graph.row_ptr[node + 1];
  const int first_pair = kTypes * element_type(graph.z[node]);
  __shared__ VisitingOrder order;
  __shared__ ForwardEdge edges[kBatch];

  // The first warp has the 95 angular sums, three per lane. Lanes 0-15: the L1
  // components of channel lane. Lanes 16-23: the first three L2 components of
  // channel lane - 16. Lanes 24-31: the other two, and one L3 component.
  const int section = thread / 8;
  const int angular_channel = section < 2 ? thread : thread % 8;
  const int first_harmonic = section < 2 ? 0 : 3 * (section - 1);
  const int third_harmonic = section == 3 ? 8 + angular_channel : first_harmonic + 2;
  const bool has_third = thread < kLanes - 1;

  float scalar = 0.0F;
  float3 angular = make_float3(0.0F, 0.0F, 0.0F);
  float2 mass = make_float2(0.0F, 0.0F);
  PairCoefficients coefficients;
  int32_t loaded_pair = -1;

  for (int64_t first = begin; first < end; first += kBatch) {
    const int count = static_cast<int>(min(end - first, static_cast<int64_t>(kBatch)));
    if (thread < count) {
      order.set_element(thread, element_type(graph.z[graph.source[first + thread]]));
    }
    __syncthreads();

    if (thread < count) order.insert(thread, count);
    const int slot = thread / kGroup;
    const int member = thread % kGroup;
    if (slot < count) {
      const EdgeGeometry geometry = edge_geometry(graph.edge_vectors + 3 * (first + slot));
      const RadialWeights value = value_weights(geometry, first_pair + order.element(slot));
      ForwardEdge& edge = edges[slot];
      for (int mode = member; mode < kRadialModes; mode += kGroup) {
        edge.value.modes[mode] =
            value.apply(tables.column(value.interval, kChannels + mode));
      }
      if (member == 0) {
        store_weights(value, edge.value);
        set_harmonics(geometry, edge.harmonics);
        const float square = geometry.envelope * geometry.envelope;
        mass.x += square;
        mass.y += square * square;
      }
    }
    __syncthreads();

    for (int index = 0; index < count; ++index) {
      const ForwardEdge& edge = edges[order.slots[index]];
      const RadialWeights value = edge.value;
      if (value.pair != loaded_pair) {
        loaded_pair = value.pair;
        coefficients = tables.coefficients(loaded_pair, thread);
      }
      const float amplitude = value.apply(tables.column(value.interval, thread), coefficients);
      scalar += amplitude;
      if (thread < kLanes) {
        const float own = __shfl_sync(kAllLanes, amplitude, angular_channel);
        const float leading = __shfl_sync(kAllLanes, amplitude, 0);
        angular.x += own * edge.harmonics[first_harmonic];
        angular.y += own * edge.harmonics[first_harmonic + 1];
        if (has_third) {
          angular.z += (section == 3 ? leading : own) * edge.harmonics[third_harmonic];
        }
      }
    }
    __syncthreads();
  }

  __shared__ float2 warp_mass[kWarps];
  mass.x = warp_sum(mass.x);
  mass.y = warp_sum(mass.y);
  if (thread % kLanes == 0) warp_mass[thread / kLanes] = mass;
  __syncthreads();
  mass = make_float2(0.25F, 0.25F);
#pragma unroll
  for (int warp = 0; warp < kWarps; ++warp) {
    mass.x += warp_mass[warp].x;
    mass.y += warp_mass[warp].y;
  }
  const float scalar_normalizer = rsqrtf(mass.x);
  const float angular_normalizer = rsqrtf(mass.y);

  float* output = state + static_cast<std::size_t>(row) * kStateWidth;
  output[thread] = scalar_normalizer * scalar;
  if (thread < kLanes) {
    const int stride = section < 2 ? kDegreeOneChannels : kDegreeTwoChannels;
    float* sums = output + angular_channel +
        (section < 2 ? kVectorOffset : kTensorOffset + (first_harmonic - 3) * stride);
    sums[0] = angular_normalizer * angular.x;
    sums[stride] = angular_normalizer * angular.y;
    if (section < 3) {
      sums[2 * stride] = angular_normalizer * angular.z;
    } else if (has_third) {
      output[kOctupoleOffset + angular_channel] = angular_normalizer * angular.z;
    }
    if (thread == 0) output[kMomentWidth] = scalar_normalizer;
    if (thread == 1) output[kMomentWidth + 1] = angular_normalizer;
  }
}

struct BackwardEdge {
  RadialWeights slope;
  RadialWeights value;
  float3 direction;
  float inverse_distance;
  float4 octupole;      // gradient and value of the L3 form
  float first_warp[4];  // its parts of dF/du and, last, of dF/dr
  float radial[kBackwardThreads / kLanes - 1];  // dF/dr parts of the other warps
};

// Gradient (x, y, z) and value (w) at u of the L3 form sum_m g[m] Y3_m.
__device__ __forceinline__ float4 octupole_form(const float* g, const float3& u) {
  const float real2 = u.x * u.x - u.y * u.y;  // (x + iy)^2
  const float imag2 = 2.0F * u.x * u.y;
  const float zz = u.z * u.z;
  // The parts with |m| = 3, 2 and 1, each without one linear factor.
  const float sectoral_x = 3.0F * kSqrt5Over8 * (g[0] * imag2 + g[6] * real2);
  const float sectoral_y = 3.0F * kSqrt5Over8 * (g[0] * real2 - g[6] * imag2);
  const float tesseral = 0.5F * kSqrt15 * (g[1] * imag2 + g[5] * real2);
  const float zonal = kSqrt3Over8 * (g[4] * u.x + g[2] * u.y);
  const float zonal_factor = 5.0F * zz - 1.0F;
  float4 out;
  out.x = sectoral_x + kSqrt15 * u.z * (g[1] * u.y + g[5] * u.x) +
      kSqrt3Over8 * zonal_factor * g[4];
  out.y = sectoral_y + kSqrt15 * u.z * (g[1] * u.x - g[5] * u.y) +
      kSqrt3Over8 * zonal_factor * g[2];
  out.z = tesseral + 10.0F * u.z * zonal + g[3] * (7.5F * zz - 1.5F);
  out.w = (sectoral_x * u.x + sectoral_y * u.y) * (1.0F / 3.0F) + tesseral * u.z +
      zonal * zonal_factor + g[3] * u.z * (2.5F * zz - 1.5F);
  return out;
}

// The L1 and L2 sums of a channel enter F as vector . u + u^T matrix u / 2.
struct QuadraticForm {
  float3 vector;
  float3 diagonal;
  float3 off_diagonal;  // xy, yz, xz

  __device__ __forceinline__ void load(const float* gradient, int channel) {
    vector = diagonal = off_diagonal = make_float3(0.0F, 0.0F, 0.0F);
    if (channel < kDegreeOneChannels) {
      const float* g = gradient + kVectorOffset + channel;
      vector = make_float3(g[0], g[kDegreeOneChannels], g[2 * kDegreeOneChannels]);
    }
    if (channel < kDegreeTwoChannels) {
      const float* g = gradient + kTensorOffset + channel;
      const float axial = g[2 * kDegreeTwoChannels];
      const float planar = kSqrt3 * g[4 * kDegreeTwoChannels];
      diagonal = make_float3(planar - axial, -planar - axial, 2.0F * axial);
      off_diagonal = make_float3(
          kSqrt3 * g[0], kSqrt3 * g[kDegreeTwoChannels], kSqrt3 * g[3 * kDegreeTwoChannels]);
    }
  }

  // Gradient (x, y, z) and value (w) at u.
  __device__ __forceinline__ float4 evaluate(const float3& u) const {
    const float x = diagonal.x * u.x + off_diagonal.x * u.y + off_diagonal.z * u.z;
    const float y = off_diagonal.x * u.x + diagonal.y * u.y + off_diagonal.y * u.z;
    const float z = off_diagonal.z * u.x + off_diagonal.y * u.y + diagonal.z * u.z;
    return make_float4(
        vector.x + x, vector.y + y, vector.z + z,
        u.x * (vector.x + 0.5F * x) + u.y * (vector.y + 0.5F * y) + u.z * (vector.z + 0.5F * z));
  }
};

__global__ void moment_backward_kernel(
    Graph graph,
    Tables tables,
    const float* grad_moments,
    const float* mass_gradient,
    float* edge_gradient) {
  constexpr int kThreads = kBackwardThreads;
  constexpr int kGroup = kThreads / kBatch;
  constexpr int kSlices = kChannels / kThreads;
  constexpr int kWarps = kThreads / kLanes;
  const int thread = threadIdx.x;
  const int row = blockIdx.x;
  const int node = graph.node_begin + row;
  const int64_t begin = graph.row_ptr[node];
  const int64_t end = graph.row_ptr[node + 1];
  const int first_pair = kTypes * element_type(graph.z[node]);
  __shared__ VisitingOrder order;
  __shared__ BackwardEdge edges[kBatch];

  const float* gradient = grad_moments + static_cast<std::size_t>(row) * kMomentWidth;
  float scalar_gradient[kSlices];
#pragma unroll
  for (int slice = 0; slice < kSlices; ++slice) {
    scalar_gradient[slice] = gradient[slice * kThreads + thread];
  }
  QuadraticForm form;
  form.load(gradient, thread);
  PairCoefficients coefficients[kSlices];
  int32_t loaded_pair = -1;

  for (int64_t first = begin; first < end; first += kBatch) {
    const int count = static_cast<int>(min(end - first, static_cast<int64_t>(kBatch)));
    if (thread < count) {
      order.set_element(thread, element_type(graph.z[graph.source[first + thread]]));
    }
    __syncthreads();

    if (thread < count) order.insert(thread, count);
    const int slot = thread / kGroup;
    const int member = thread % kGroup;
    if (slot < count) {
      const EdgeGeometry geometry = edge_geometry(graph.edge_vectors + 3 * (first + slot));
      const int32_t pair = first_pair + order.element(slot);
      const RadialWeights value = value_weights(geometry, pair);
      const RadialWeights slope = slope_weights(geometry, pair);
      BackwardEdge& edge = edges[slot];
      for (int mode = member; mode < kRadialModes; mode += kGroup) {
        const TableColumn column = tables.column(geometry.interval, kChannels + mode);
        edge.value.modes[mode] = value.apply(column);
        edge.slope.modes[mode] = slope.apply(column);
      }
      if (member == 0) {
        store_weights(value, edge.value);
        store_weights(slope, edge.slope);
        edge.direction = geometry.direction;
        edge.inverse_distance = geometry.inverse_distance;
        edge.octupole = octupole_form(gradient + kOctupoleOffset, geometry.direction);
      }
    }
    __syncthreads();

    for (int index = 0; index < count; ++index) {
      BackwardEdge& edge = edges[order.slots[index]];
      const RadialWeights slope = edge.slope;
      if (slope.pair != loaded_pair) {
        loaded_pair = slope.pair;
#pragma unroll
        for (int slice = 0; slice < kSlices; ++slice) {
          coefficients[slice] = tables.coefficients(loaded_pair, slice * kThreads + thread);
        }
      }
      const TableColumn column = tables.column(slope.interval, thread);
      const float amplitude_slope = slope.apply(column, coefficients[0]);
      float radial = scalar_gradient[0] * amplitude_slope;
#pragma unroll
      for (int slice = 1; slice < kSlices; ++slice) {
        radial += scalar_gradient[slice] *
            slope.apply(tables.column(slope.interval, slice * kThreads + thread),
                        coefficients[slice]);
      }
      if (thread < kLanes) {
        const RadialWeights value = edge.value;
        const float amplitude = value.apply(column, coefficients[0]);
        const float w = value.low.x;
        const float dw = slope.low.x;
        float4 angular = form.evaluate(edge.direction);
        if (thread == 0) {
          const float4 octupole = edge.octupole;
          angular.x += octupole.x;
          angular.y += octupole.y;
          angular.z += octupole.z;
          angular.w += octupole.w;
        }
        radial += (w * amplitude_slope + dw * amplitude) * angular.w;
        const float weight = w * amplitude;
        const float terms[4] = {
            weight * angular.x, weight * angular.y, weight * angular.z, radial};
        const float sum = warp_sum_of_four(thread, terms);
        if (thread % 8 == 0) edge.first_warp[thread / 8] = sum;
      } else {
        radial = warp_sum(radial);
        if (thread % kLanes == 0) edge.radial[thread / kLanes - 1] = radial;
      }
    }
    __syncthreads();

    if (thread < count) {
      const BackwardEdge& edge = edges[thread];
      const float w = edge.value.low.x;
      const float dw = edge.slope.low.x;
      const float3 tangent =
          make_float3(edge.first_warp[0], edge.first_warp[1], edge.first_warp[2]);
      float radial = edge.first_warp[3] +
          2.0F * w * dw * (mass_gradient[2 * row] + 2.0F * w * w * mass_gradient[2 * row + 1]);
#pragma unroll
      for (int warp = 1; warp < kWarps; ++warp) radial += edge.radial[warp - 1];
      const float3 u = edge.direction;
      const float along = tangent.x * u.x + tangent.y * u.y + tangent.z * u.z;
      const float axial = radial - along * edge.inverse_distance;
      float* output = edge_gradient + 3 * (first + thread);
      output[0] = axial * u.x + tangent.x * edge.inverse_distance;
      output[1] = axial * u.y + tangent.y * edge.inverse_distance;
      output[2] = axial * u.z + tangent.z * edge.inverse_distance;
    }
    __syncthreads();
  }
}

Tables make_tables(const Weights& weights) {
  return {weights.radial_table, weights.species_film, weights.species_mixing};
}

}  // namespace

void launch_moment_forward(
    const Graph& graph, const Weights& weights, float* state, cudaStream_t stream) {
  moment_forward_kernel<<<graph.node_count, kForwardThreads, 0, stream>>>(
      graph, make_tables(weights), state);
  check_cuda(cudaGetLastError(), "launch moment forward");
}

void launch_moment_backward(
    const Graph& graph,
    const Weights& weights,
    const float* grad_moments,
    const float* mass_gradient,
    float* edge_gradient,
    cudaStream_t stream) {
  moment_backward_kernel<<<graph.node_count, kBackwardThreads, 0, stream>>>(
      graph, make_tables(weights), grad_moments, mass_gradient, edge_gradient);
  check_cuda(cudaGetLastError(), "launch moment backward");
}

}  // namespace microuma::native
