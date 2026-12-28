#ifndef LMP_PAIR_MICROUMA_KOKKOS_H
#define LMP_PAIR_MICROUMA_KOKKOS_H

#include <cstdint>
#include <string>
#include <vector>

#include "atom_kokkos.h"
#include "kokkos_base.h"
#include "kokkos_type.h"
#include "memory_kokkos.h"
#include "microuma_c_api.h"
#include "pair.h"

namespace LAMMPS_NS {

template <class DeviceType>
class PairMicroUMAKokkos final : public Pair, public KokkosBase {
 public:
  using AT = ArrayTypes<DeviceType>;

  explicit PairMicroUMAKokkos(class LAMMPS *);
  ~PairMicroUMAKokkos() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;
  int pack_reverse_comm_kokkos(int, int, DAT::tdual_xfloat_1d &) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d,
                                  DAT::tdual_xfloat_1d &) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  // The sum of the atomic energies for fix microuma/frenkel-ladd/kk.
  bool activate_frenkel_ladd();
  void deactivate_frenkel_ladd();
  double frenkel_ladd_local_energy(bigint) const;

  // CUDA extended lambdas require their enclosing member to be public.
  int build_graph(Kokkos::Cuda &);

 private:
  using abi_version_fn = uint32_t (*)(void);
  using create_fn = int (*)(const char *, int, microuma_context **);
  using destroy_fn = void (*)(microuma_context *);
  using model_info_fn = int (*)(const microuma_context *, microuma_model_info *);
  using compute_fn = int (*)(microuma_context *, int32_t, int32_t, int32_t,
                             const int32_t *, const int64_t *, const int32_t *,
                             const float *, float *, float *, float *,
                             cudaStream_t);
  using last_error_fn = const char *(*)(const microuma_context *);

  void allocate_coefficients();
  void close_runtime() noexcept;
  void load_runtime();
  [[noreturn]] void core_error(const char *, int) const;
  static int atomic_number(const char *);

  AtomKokkos *atomKK;
  void *runtime_handle;
  microuma_context *context;
  abi_version_fn abi_version;
  create_fn create_context;
  destroy_fn destroy_context;
  model_info_fn get_model_info;
  compute_fn compute_model;
  last_error_fn last_error;

  std::string model_path;
  std::string runtime_path;
  microuma_model_info model_info;
  std::vector<int> host_type_to_z;
  double cutoff;
  int atom_capacity;
  int edge_capacity;
  bool frenkel_ladd_active;
  double frenkel_ladd_energy;
  bigint frenkel_ladd_energy_timestep;

  Kokkos::View<int32_t *, DeviceType> d_type_to_z;
  Kokkos::View<int64_t *, DeviceType> d_row_ptr;
  Kokkos::View<int32_t *, DeviceType> d_z;
  Kokkos::View<int32_t *, DeviceType> d_source;
  Kokkos::View<float *, DeviceType> d_edge_vectors;
  Kokkos::View<float *, DeviceType> d_eatom;
  Kokkos::DualView<float *, DeviceType> k_forces;
  Kokkos::View<float *, DeviceType> d_virial6;
};

}  // namespace LAMMPS_NS

#endif  // LMP_PAIR_MICROUMA_KOKKOS_H
