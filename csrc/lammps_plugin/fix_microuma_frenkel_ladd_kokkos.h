#ifndef LMP_FIX_MICROUMA_FRENKEL_LADD_KOKKOS_H
#define LMP_FIX_MICROUMA_FRENKEL_LADD_KOKKOS_H

#include <cstdint>
#include <string>
#include <vector>

#include "fix.h"
#include "kokkos_base.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

template <class DeviceType>
class PairMicroUMAKokkos;

template <class DeviceType>
class FixMicroUMAFrenkelLaddKokkos final : public Fix, public KokkosBase {
 public:
  using AT = ArrayTypes<DeviceType>;

  FixMicroUMAFrenkelLaddKokkos(class LAMMPS *, int, char **);
  ~FixMicroUMAFrenkelLaddKokkos() override;

  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;

  double compute_scalar() override;
  double compute_vector(int) override;
  double memory_usage() override;

  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_exchange_kokkos(const int &, DAT::tdual_xfloat_2d &,
                           DAT::tdual_int_1d, DAT::tdual_int_1d,
                           ExecutionSpace) override;
  void unpack_exchange_kokkos(DAT::tdual_xfloat_2d &, DAT::tdual_int_1d &,
                              int, int, int, ExecutionSpace) override;
  void sort_kokkos(
      Kokkos::BinSort<KokkosBase::KeyViewType, KokkosBase::BinOp> &) override;

  int pack_restart(int, double *) override;
  void unpack_restart(int, int) override;
  int size_restart(int) override;
  int maxsize_restart() override;
  void write_restart(FILE *) override;
  void restart(char *) override;

 private:
  enum class Schedule : int32_t { POLYNOMIAL = 0, LINEAR = 1, FILE = 2 };

  void read_schedule_file(const std::string &);
  double schedule_value(bigint) const;
  double lambda_at(bigint) const;
  uint64_t configuration_signature() const;
  void validate_environment();
  void update_output_vector();

  PairMicroUMAKokkos<DeviceType> *microuma_pair;
  bool pair_registered;

  bigint switch_steps;
  bigint equil_steps;
  bigint total_steps;
  bigint start_timestep;
  bigint last_processed_timestep;
  bigint initial_atom_count;
  Schedule schedule;
  std::vector<double> spring_constants;
  std::vector<double> schedule_table;

  double lambda;
  double delta_lambda;
  double physical_energy;
  double spring_energy;
  double forward_work;
  double backward_work;
  double previous_lambda;
  double previous_integrand;
  bool previous_valid;
  double output_vector[7];

  double **xoriginal;
  DAT::tdual_x_array k_xoriginal;
  typename AT::t_x_array d_xoriginal;
  Kokkos::View<double *, DeviceType> d_spring_constants;

  typename AT::t_xfloat_1d_um d_exchange_buffer;
  typename AT::t_int_1d d_exchange_sendlist;
  typename AT::t_int_1d d_copylist;
  typename AT::t_int_1d d_indices;
  typename AT::t_int_scalar d_exchange_count;
  HAT::t_int_scalar h_exchange_count;
};

}  // namespace LAMMPS_NS

#endif  // LMP_FIX_MICROUMA_FRENKEL_LADD_KOKKOS_H
