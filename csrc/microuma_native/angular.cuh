#ifndef MICROUMA_NATIVE_ANGULAR_CUH_
#define MICROUMA_NATIVE_ANGULAR_CUH_

#include <cuda_runtime.h>

namespace microuma::native {

struct Matrix3 {
  float x[9];  // row-major
};

inline constexpr float kSqrtTwo = 1.4142135623730950488F;
inline constexpr float kInvSqrtTwo = 0.7071067811865475244F;
inline constexpr float kSqrtThree = 1.7320508075688772935F;
inline constexpr float kInvSqrtFive = 0.4472135954999579393F;
inline constexpr float kSqrtSix = 2.4494897427831780982F;
inline constexpr float kInvSqrtSix = 0.4082482904638630164F;

// An L2 vector q in the order xy, yz, z^2, xz, x^2 - y^2 is the traceless
// symmetric matrix sum_m q[m] B_m. The B_m are orthonormal in tr(A B), and
// v^T B_m v is sqrt(2/3) times the harmonic m of a unit vector v.
__device__ __forceinline__ Matrix3 packed_to_matrix(const float* q) {
  const float xy = kInvSqrtTwo * q[0];
  const float yz = kInvSqrtTwo * q[1];
  const float xz = kInvSqrtTwo * q[3];
  const float axial = kInvSqrtSix * q[2];
  const float planar = kInvSqrtTwo * q[4];
  return {{planar - axial, xy, xz,
           xy, -planar - axial, yz,
           xz, yz, 2.0F * axial}};
}

// tr(B_m M) from a function that returns the element (i, j) of M.
template <typename Element>
__device__ __forceinline__ float basis_component(int m, const Element& element) {
  switch (m) {
    case 0:
      return kInvSqrtTwo * (element(0, 1) + element(1, 0));
    case 1:
      return kInvSqrtTwo * (element(1, 2) + element(2, 1));
    case 2:
      return kInvSqrtSix * (2.0F * element(2, 2) - element(0, 0) - element(1, 1));
    case 3:
      return kInvSqrtTwo * (element(0, 2) + element(2, 0));
    default:
      return kInvSqrtTwo * (element(0, 0) - element(1, 1));
  }
}

__device__ __forceinline__ void matrix_vector(const Matrix3& matrix, const float* v, float* out) {
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    const float* entry = matrix.x + 3 * row;
    out[row] = entry[0] * v[0] + entry[1] * v[1] + entry[2] * v[2];
  }
}

__device__ __forceinline__ float vector_matrix_vector(
    const float* left, const Matrix3& matrix, const float* right) {
  float product[3];
  matrix_vector(matrix, right, product);
  return left[0] * product[0] + left[1] * product[1] + left[2] * product[2];
}

// left^T B_m right
__device__ __forceinline__ float packed_bilinear_component(
    const float* left, const float* right, int m) {
  return basis_component(m, [&](int i, int j) { return left[i] * right[j]; });
}

// tr(A B C)
__device__ __forceinline__ float trace_product(
    const Matrix3& a, const Matrix3& b, const Matrix3& c) {
  float trace = 0.0F;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float column[3] = {c.x[i], c.x[3 + i], c.x[6 + i]};
    trace += vector_matrix_vector(a.x + 3 * i, b, column);
  }
  return trace;
}

// tr(B_m B C), the derivative of tr(A B C) with respect to component m of A
__device__ __forceinline__ float basis_trace_product(int m, const Matrix3& b, const Matrix3& c) {
  return basis_component(m, [&](int i, int j) {
    return b.x[3 * i] * c.x[j] + b.x[3 * i + 1] * c.x[3 + j] + b.x[3 * i + 2] * c.x[6 + j];
  });
}

__device__ __forceinline__ int triangle(int width) {
  return width * (width + 1) / 2;
}

// The pair first <= second < width at a position of the upper triangle in
// row-major order. Counted from the end, the rows have 1, 2, 3, ... pairs.
__device__ __forceinline__ void upper_pair(int index, int width, int& first, int& second) {
  const int from_end = triangle(width) - 1 - index;
  const int rows_below =
      static_cast<int>(0.5F * (sqrtf(static_cast<float>(8 * from_end + 1)) - 1.0F));
  first = width - 1 - rows_below;
  second = width - 1 - (from_end - triangle(rows_below));
}

__device__ __forceinline__ int upper_pair_index(int first, int second, int width) {
  return first * (2 * width - first - 1) / 2 + second;
}

// The triple first <= second <= third < width at a position of the
// lexicographic order.
__device__ __forceinline__ void upper_triple(
    int index, int width, int& first, int& second, int& third) {
  first = 0;
  while (index >= triangle(width - first)) {
    index -= triangle(width - first);
    ++first;
  }
  upper_pair(index, width - first, second, third);
  second += first;
  third += first;
}

// Weight of a pair or a sorted triple of channels: the square root of the
// number of its distinct orderings.
__device__ __forceinline__ float pair_scale(int first, int second) {
  return first == second ? 1.0F : kSqrtTwo;
}

__device__ __forceinline__ float triple_scale(int first, int second, int third) {
  if (first == third) return 1.0F;
  return first == second || second == third ? kSqrtThree : kSqrtSix;
}

// Scaled scalar product of two channels of moments[components][channels], for
// the channel pair at a position of the upper triangle.
template <int kComponents, int kChannels>
__device__ __forceinline__ float gram_feature(const float* moments, int position) {
  int first;
  int second;
  upper_pair(position, kChannels, first, second);
  float sum = 0.0F;
#pragma unroll
  for (int row = 0; row < kComponents * kChannels; row += kChannels) {
    sum += moments[row + first] * moments[row + second];
  }
  return pair_scale(first, second) * sum;
}

// Matrix of one channel of the projected L2 moments [5][ranks].
template <int kRanks>
__device__ __forceinline__ Matrix3 channel_matrix(const float* projected_two, int rank) {
  float packed[5];
#pragma unroll
  for (int m = 0; m < 5; ++m) packed[m] = projected_two[m * kRanks + rank];
  return packed_to_matrix(packed);
}

// Cubic invariant (1,1,2) of two L1 channels and one L2 channel. The features
// have the L1 channel pair as the major and the L2 channel as the minor index.
template <int kVectors, int kRanks>
__device__ __forceinline__ float vector_vector_tensor_feature(
    const float* projected_one, const float* quadrupole, int feature) {
  int first;
  int second;
  upper_pair(feature / kRanks, kVectors, first, second);
  Matrix3 matrix;
#pragma unroll
  for (int entry = 0; entry < 9; ++entry) {
    matrix.x[entry] = quadrupole[feature % kRanks * 9 + entry];
  }
  float left[3];
  float right[3];
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    left[axis] = projected_one[axis * kVectors + first];
    right[axis] = projected_one[axis * kVectors + second];
  }
  return -kInvSqrtFive * pair_scale(first, second) * vector_matrix_vector(left, matrix, right);
}

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_ANGULAR_CUH_
