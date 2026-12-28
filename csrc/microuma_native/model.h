#ifndef MICROUMA_NATIVE_MODEL_H_
#define MICROUMA_NATIVE_MODEL_H_

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

namespace microuma::native {

// The model on the current device. DPA4C-Plus is its descriptor: rotation
// invariants of the moments L = 0 to 3 of the neighbors within 6 A. A residual
// network and a product term (cross term) turn it into the energy of an atom.
class Model {
 public:
  explicit Model(const char* weights_path);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Atomic energies [nlocal] and dE/d(edge_vector) [nedges,3]. nlocal is
  // positive.
  void compute(
      int32_t nlocal,
      const int32_t* z,
      const int64_t* row_ptr,
      const int32_t* source,
      const float* edge_vectors,
      float* atomic_energy,
      float* edge_gradient,
      cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_MODEL_H_
