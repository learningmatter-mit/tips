#ifndef MICROUMA_NATIVE_FORCES_H_
#define MICROUMA_NATIVE_FORCES_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace microuma::native {

// Cartesian forces and +dE/d(engineering strain) from dE/d(edge_vector).
// row_ptr is a CSR over the local centers, and edge_vectors[e] is
// x[source[e]] - x[center] with the periodic shift included. The forces cover
// the local and ghost nodes. The outputs are overwritten.
//
// The forces are summed with atomics, and the order of the FP32 additions is
// not deterministic. The virial is deterministic. The caller provides the
// workspace virial_partials of 6*nlocal floats.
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
    cudaStream_t stream);

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_FORCES_H_
