#include "fix_microuma_frenkel_ladd_kokkos.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "domain_kokkos.h"
#include "error.h"
#include "force.h"
#include "kokkos_few.h"
#include "memory_kokkos.h"
#include "pair_microuma_kokkos.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using namespace FixConst;

namespace {

constexpr uint64_t kRestartMagic = UINT64_C(0x4d554d41464c4b4b);
constexpr uint32_t kRestartVersion = 1;
constexpr uint64_t kHashOffset = UINT64_C(1469598103934665603);
constexpr uint64_t kHashPrime = UINT64_C(1099511628211);

struct FrenkelLaddRestartState {
  uint64_t magic;
  uint64_t configuration;
  uint32_t version;
  uint32_t previous_valid;
  int64_t switch_steps;
  int64_t equil_steps;
  int64_t start_timestep;
  int64_t last_processed_timestep;
  int64_t atom_count;
  double lambda;
  double delta_lambda;
  double physical_energy;
  double spring_energy;
  double forward_work;
  double backward_work;
  double previous_lambda;
  double previous_integrand;
};

static_assert(std::is_trivially_copyable_v<FrenkelLaddRestartState>);

uint64_t hash_bytes(uint64_t hash, const void *data, size_t length)
{
  const auto *bytes = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < length; ++i) {
    hash ^= static_cast<uint64_t>(bytes[i]);
    hash *= kHashPrime;
  }
  return hash;
}

template <typename Value>
uint64_t hash_value(uint64_t hash, const Value &value)
{
  return hash_bytes(hash, &value, sizeof(Value));
}

bool finite_state(const FrenkelLaddRestartState &state)
{
  return std::isfinite(state.lambda) && std::isfinite(state.delta_lambda) &&
      std::isfinite(state.physical_energy) &&
      std::isfinite(state.spring_energy) &&
      std::isfinite(state.forward_work) &&
      std::isfinite(state.backward_work) &&
      std::isfinite(state.previous_lambda) &&
      std::isfinite(state.previous_integrand);
}

}  // namespace

template <class DeviceType>
FixMicroUMAFrenkelLaddKokkos<DeviceType>::FixMicroUMAFrenkelLaddKokkos(
    LAMMPS *lmp, int narg, char **arg)
    : Fix(lmp, narg, arg),
      microuma_pair(nullptr),
      pair_registered(false),
      switch_steps(0),
      equil_steps(0),
      total_steps(0),
      start_timestep(update->ntimestep),
      last_processed_timestep(-1),
      initial_atom_count(atom->natoms),
      schedule(Schedule::POLYNOMIAL),
      lambda(0.0),
      delta_lambda(0.0),
      physical_energy(0.0),
      spring_energy(0.0),
      forward_work(0.0),
      backward_work(0.0),
      previous_lambda(0.0),
      previous_integrand(0.0),
      previous_valid(false),
      output_vector{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      xoriginal(nullptr)
{
  if (igroup != 0) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk must use the group all");
  }
  if (narg < 9) {
    error->all(FLERR, "Illegal fix microuma/frenkel-ladd/kk command");
  }

  switch_steps = utils::bnumeric(FLERR, arg[3], false, lmp);
  equil_steps = utils::bnumeric(FLERR, arg[4], false, lmp);
  if (switch_steps <= 0 || equil_steps < 0 ||
      switch_steps > std::numeric_limits<bigint>::max() / 2 - equil_steps) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires positive switching "
               "steps and non-negative equilibration steps");
  }
  total_steps = 2 * (switch_steps + equil_steps);

  bool have_springs = false;
  bool have_schedule = false;
  std::string schedule_path;
  int index = 5;
  while (index < narg) {
    if (std::strcmp(arg[index], "spring") == 0) {
      if (have_springs || index + atom->ntypes >= narg) {
        error->all(FLERR, "Illegal spring list for fix microuma/frenkel-ladd/kk");
      }
      spring_constants.assign(static_cast<size_t>(atom->ntypes) + 1, 0.0);
      for (int type = 1; type <= atom->ntypes; ++type) {
        const double value = utils::numeric(FLERR, arg[index + type], false, lmp);
        if (!(value > 0.0) || !std::isfinite(value)) {
          error->all(FLERR,
                     "Fix microuma/frenkel-ladd/kk spring constants must be "
                     "positive and finite");
        }
        spring_constants[type] = value;
      }
      index += atom->ntypes + 1;
      have_springs = true;
    } else if (std::strcmp(arg[index], "schedule") == 0) {
      if (have_schedule || index + 1 >= narg) {
        error->all(FLERR, "Illegal schedule for fix microuma/frenkel-ladd/kk");
      }
      if (std::strcmp(arg[index + 1], "polynomial") == 0) {
        schedule = Schedule::POLYNOMIAL;
        index += 2;
      } else if (std::strcmp(arg[index + 1], "linear") == 0) {
        schedule = Schedule::LINEAR;
        index += 2;
      } else if (std::strcmp(arg[index + 1], "file") == 0) {
        if (index + 2 >= narg) {
          error->all(FLERR,
                     "Fix microuma/frenkel-ladd/kk schedule file needs a path");
        }
        schedule = Schedule::FILE;
        schedule_path = arg[index + 2];
        index += 3;
      } else {
        error->all(FLERR,
                   "Fix microuma/frenkel-ladd/kk schedule must be polynomial, "
                   "linear, or file PATH");
      }
      have_schedule = true;
    } else {
      error->all(FLERR, "Unknown fix microuma/frenkel-ladd/kk keyword {}",
                 arg[index]);
    }
  }
  if (!have_springs || !have_schedule) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires spring and schedule "
               "keywords");
  }
  if (schedule == Schedule::FILE) read_schedule_file(schedule_path);

  restart_global = 1;
  restart_peratom = 1;
  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 7;
  global_freq = 1;
  extscalar = 1;
  extvector = -1;
  extlist = new int[7]{0, 0, 1, 1, 1, 1, 1};
  time_depend = 1;

  kokkosable = 1;
  exchange_comm_device = 1;
  sort_device = 1;
  maxexchange = 4;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | IMAGE_MASK | TYPE_MASK;
  datamask_modify = F_MASK;

  grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::RESTART);

  atomKK->sync(Host, X_MASK | IMAGE_MASK);
  for (int i = 0; i < atom->nlocal; ++i) {
    domain->unmap(atom->x[i], atom->image[i], xoriginal[i]);
  }
  k_xoriginal.modify_host();

  d_spring_constants = Kokkos::View<double *, DeviceType>(
      "microuma/frenkel-ladd:spring_constants", atom->ntypes + 1);
  auto host_springs = Kokkos::create_mirror_view(d_spring_constants);
  for (int type = 0; type <= atom->ntypes; ++type) {
    host_springs(type) = spring_constants[type];
  }
  Kokkos::deep_copy(d_spring_constants, host_springs);

  d_exchange_count =
      typename AT::t_int_scalar("microuma/frenkel-ladd:exchange_count");
  h_exchange_count = Kokkos::create_mirror_view(d_exchange_count);
}

template <class DeviceType>
FixMicroUMAFrenkelLaddKokkos<DeviceType>::~FixMicroUMAFrenkelLaddKokkos()
{
  if (copymode) return;
  if (pair_registered && force != nullptr && force->pair == microuma_pair) {
    microuma_pair->deactivate_frenkel_ladd();
  }
  atom->delete_callback(id, Atom::GROW);
  atom->delete_callback(id, Atom::RESTART);
  memoryKK->destroy_kokkos(k_xoriginal, xoriginal);
  delete[] extlist;
  extlist = nullptr;
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::setmask()
{
  return POST_FORCE;
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::validate_environment()
{
  if (std::strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires units metal");
  }
  if (!utils::strmatch(update->integrate_style, "^verlet")) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires Verlet integration");
  }
  if (force->bond != nullptr || force->angle != nullptr ||
      force->dihedral != nullptr || force->improper != nullptr ||
      force->kspace != nullptr) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk does not support bonded or "
               "long-range force terms");
  }

  auto *candidate =
      dynamic_cast<PairMicroUMAKokkos<DeviceType> *>(force->pair);
  if (candidate == nullptr) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires direct pair_style "
               "microuma/kk");
  }
  if (static_cast<int>(spring_constants.size()) != atom->ntypes + 1) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk atom types changed after the "
               "fix was defined");
  }
  if (pair_registered && candidate != microuma_pair) {
    error->all(FLERR,
               "Pair style changed while fix microuma/frenkel-ladd/kk was "
               "active");
  }
  if (!pair_registered) {
    if (!candidate->activate_frenkel_ladd()) {
      error->all(FLERR,
                 "Only one fix microuma/frenkel-ladd/kk may be active");
    }
    microuma_pair = candidate;
    pair_registered = true;
  }
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::init()
{
  validate_environment();
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::setup(int vflag)
{
  post_force(vflag);
}

template <class DeviceType>
double FixMicroUMAFrenkelLaddKokkos<DeviceType>::schedule_value(
    bigint progress) const
{
  if (progress <= 0) return 0.0;
  if (progress >= switch_steps) return 1.0;
  if (schedule == Schedule::FILE) {
    return schedule_table[static_cast<size_t>(progress)];
  }
  const double x = static_cast<double>(progress) /
      static_cast<double>(switch_steps);
  if (schedule == Schedule::LINEAR) return x;
  const double x2 = x * x;
  const double x5 = x2 * x2 * x;
  return (70.0 * x2 * x2 - 315.0 * x2 * x + 540.0 * x2 -
          420.0 * x + 126.0) * x5;
}

template <class DeviceType>
double FixMicroUMAFrenkelLaddKokkos<DeviceType>::lambda_at(
    bigint elapsed) const
{
  if (elapsed <= equil_steps) return 0.0;
  if (elapsed <= equil_steps + switch_steps) {
    return schedule_value(elapsed - equil_steps);
  }
  if (elapsed <= 2 * equil_steps + switch_steps) return 1.0;
  return schedule_value(total_steps - elapsed);
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::post_force(int /*vflag*/)
{
  if (!pair_registered) validate_environment();
  if (atom->natoms != initial_atom_count) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk requires a fixed atom count");
  }

  const bigint timestep = update->ntimestep;
  const bigint elapsed = timestep - start_timestep;
  if (elapsed < 0 || elapsed > total_steps) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk must run for exactly {} steps "
               "from its starting timestep",
               total_steps);
  }
  const double current_lambda = lambda_at(elapsed);

  atomKK->sync(execution_space, X_MASK | F_MASK | IMAGE_MASK | TYPE_MASK);
  k_xoriginal.template sync<DeviceType>();
  auto x = atomKK->k_x.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  auto image = atomKK->k_image.template view<DeviceType>();
  auto type = atomKK->k_type.template view<DeviceType>();
  auto anchors = d_xoriginal;
  auto springs = d_spring_constants;
  const int nlocal = atom->nlocal;
  const auto prd = Few<double, 3>(domain->prd);
  const auto h = Few<double, 6>(domain->h);
  const int triclinic = domain->triclinic;
  double twice_local_spring_energy = 0.0;

  Kokkos::parallel_reduce(
      "microuma/frenkel-ladd:mix_forces",
      Kokkos::RangePolicy<DeviceType>(0, nlocal),
      KOKKOS_LAMBDA(const int i, double &energy) {
        Few<double, 3> wrapped;
        wrapped[0] = x(i, 0);
        wrapped[1] = x(i, 1);
        wrapped[2] = x(i, 2);
        const auto unwrapped =
            DomainKokkos::unmap(prd, h, triclinic, wrapped, image(i));
        const double dx = unwrapped[0] - anchors(i, 0);
        const double dy = unwrapped[1] - anchors(i, 1);
        const double dz = unwrapped[2] - anchors(i, 2);
        const double spring = springs(type(i));
        const double physical_scale = 1.0 - current_lambda;
        f(i, 0) = physical_scale * f(i, 0) - current_lambda * spring * dx;
        f(i, 1) = physical_scale * f(i, 1) - current_lambda * spring * dy;
        f(i, 2) = physical_scale * f(i, 2) - current_lambda * spring * dz;
        energy += spring * (dx * dx + dy * dy + dz * dz);
      },
      twice_local_spring_energy);
  atomKK->modified(execution_space, F_MASK);

  double local_energy[2] = {
      0.5 * twice_local_spring_energy,
      microuma_pair->frenkel_ladd_local_energy(timestep)};
  double global_energy[2] = {0.0, 0.0};
  MPI_Allreduce(local_energy, global_energy, 2, MPI_DOUBLE, MPI_SUM, world);
  spring_energy = global_energy[0];
  physical_energy = global_energy[1];
  if (!std::isfinite(spring_energy) || !std::isfinite(physical_energy)) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk encountered a non-finite energy");
  }

  const double integrand = spring_energy - physical_energy;
  if (last_processed_timestep != timestep) {
    if (previous_valid && last_processed_timestep + 1 != timestep) {
      error->all(FLERR,
                 "Fix microuma/frenkel-ladd/kk encountered a discontinuous "
                 "timestep sequence");
    }
    delta_lambda = previous_valid ? current_lambda - previous_lambda : 0.0;
    if (previous_valid) {
      const double increment =
          0.5 * (previous_integrand + integrand) * delta_lambda;
      const bool forward =
          elapsed > equil_steps && elapsed <= equil_steps + switch_steps;
      const bool backward = elapsed > 2 * equil_steps + switch_steps &&
          elapsed <= total_steps;
      if (forward) forward_work += increment;
      if (backward) backward_work += increment;
      if (!std::isfinite(forward_work) || !std::isfinite(backward_work)) {
        error->all(FLERR,
                   "Fix microuma/frenkel-ladd/kk work accumulation became "
                   "non-finite");
      }
    }
    previous_lambda = current_lambda;
    previous_integrand = integrand;
    previous_valid = true;
    last_processed_timestep = timestep;
  } else {
    // setup() runs again between two run commands. This step is already in the
    // work.
    delta_lambda = 0.0;
    previous_lambda = current_lambda;
    previous_integrand = integrand;
  }
  lambda = current_lambda;
  update_output_vector();
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::update_output_vector()
{
  output_vector[0] = lambda;
  output_vector[1] = delta_lambda;
  output_vector[2] = physical_energy;
  output_vector[3] = forward_work;
  output_vector[4] = backward_work;
  output_vector[5] = 0.5 * (forward_work - backward_work);
  output_vector[6] = 0.5 * (forward_work + backward_work);
}

template <class DeviceType>
double FixMicroUMAFrenkelLaddKokkos<DeviceType>::compute_scalar()
{
  return spring_energy;
}

template <class DeviceType>
double FixMicroUMAFrenkelLaddKokkos<DeviceType>::compute_vector(int index)
{
  return output_vector[index];
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::read_schedule_file(
    const std::string &path)
{
  if (switch_steps > std::numeric_limits<int>::max() - 1) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk file schedule is too large");
  }

  int status = 0;
  std::vector<double> values;
  if (comm->me == 0) {
    std::ifstream input(path);
    if (!input) {
      status = 1;
    } else {
      double value = 0.0;
      while (input >> value) values.push_back(value);
      if (!input.eof()) status = 2;
    }
    if (status == 0 &&
        values.size() != static_cast<size_t>(switch_steps) + 1) {
      status = 3;
    }
    if (status == 0) {
      for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]) || values[i] < 0.0 || values[i] > 1.0 ||
            (i > 0 && values[i] < values[i - 1])) {
          status = 4;
          break;
        }
      }
    }
    if (status == 0 &&
        (std::abs(values.front()) > 1.0e-12 ||
         std::abs(values.back() - 1.0) > 1.0e-12)) {
      status = 5;
    }
  }
  MPI_Bcast(&status, 1, MPI_INT, 0, world);
  if (status != 0) {
    error->all(FLERR,
               "Invalid fix microuma/frenkel-ladd/kk schedule file {} "
               "(status {})",
               path, status);
  }

  const int count = static_cast<int>(switch_steps + 1);
  if (comm->me != 0) values.resize(static_cast<size_t>(count));
  MPI_Bcast(values.data(), count, MPI_DOUBLE, 0, world);
  values.front() = 0.0;
  values.back() = 1.0;
  schedule_table = std::move(values);
}

template <class DeviceType>
uint64_t FixMicroUMAFrenkelLaddKokkos<DeviceType>::configuration_signature()
    const
{
  uint64_t hash = kHashOffset;
  const int32_t schedule_id = static_cast<int32_t>(schedule);
  const int32_t ntypes = static_cast<int32_t>(spring_constants.size() - 1);
  const int64_t switching = static_cast<int64_t>(switch_steps);
  const int64_t equilibration = static_cast<int64_t>(equil_steps);
  hash = hash_value(hash, schedule_id);
  hash = hash_value(hash, ntypes);
  hash = hash_value(hash, switching);
  hash = hash_value(hash, equilibration);
  for (size_t i = 1; i < spring_constants.size(); ++i) {
    hash = hash_value(hash, spring_constants[i]);
  }
  for (const double value : schedule_table) hash = hash_value(hash, value);
  return hash;
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::grow_arrays(int nmax)
{
  memoryKK->grow_kokkos(k_xoriginal, xoriginal, nmax, 3,
                        "microuma/frenkel-ladd:xoriginal");
  d_xoriginal = k_xoriginal.template view<DeviceType>();
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::copy_arrays(
    int source, int destination, int /*delflag*/)
{
  k_xoriginal.sync_host();
  for (int dimension = 0; dimension < 3; ++dimension) {
    xoriginal[destination][dimension] = xoriginal[source][dimension];
  }
  k_xoriginal.modify_host();
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::pack_exchange_kokkos(
    const int &nsend, DAT::tdual_xfloat_2d &buffer,
    DAT::tdual_int_1d sendlist, DAT::tdual_int_1d copylist,
    ExecutionSpace space)
{
  buffer.template sync<DeviceType>();
  sendlist.template sync<DeviceType>();
  copylist.template sync<DeviceType>();
  k_xoriginal.template sync<DeviceType>();

  d_exchange_buffer = typename AT::t_xfloat_1d_um(
      buffer.template view<DeviceType>().data(),
      buffer.extent(0) * buffer.extent(1));
  d_exchange_sendlist = sendlist.template view<DeviceType>();
  d_copylist = copylist.template view<DeviceType>();
  auto packed = d_exchange_buffer;
  auto exchange_sendlist = d_exchange_sendlist;
  auto copies = d_copylist;
  auto anchors = d_xoriginal;
  auto count = d_exchange_count;
  const int send_count = nsend;

  Kokkos::deep_copy(count, 0);
  if (send_count > 0) {
    Kokkos::parallel_scan(
        "microuma/frenkel-ladd:pack_exchange",
        Kokkos::RangePolicy<DeviceType>(0, send_count),
        KOKKOS_LAMBDA(const int mysend, int &offset, const bool final) {
          const int i = exchange_sendlist(mysend);
          int position = send_count + offset;
          if (final) {
            packed(mysend) = position;
            packed(position++) = anchors(i, 0);
            packed(position++) = anchors(i, 1);
            packed(position++) = anchors(i, 2);
            if (mysend == send_count - 1) count() = position;
            const int replacement = copies(mysend);
            if (replacement > -1) {
              anchors(i, 0) = anchors(replacement, 0);
              anchors(i, 1) = anchors(replacement, 1);
              anchors(i, 2) = anchors(replacement, 2);
            }
          }
          offset += 3;
        });
  }

  buffer.template modify<DeviceType>();
  if (space == Host) {
    buffer.template sync<LMPHostType>();
  } else {
    buffer.template sync<LMPDeviceType>();
  }
  k_xoriginal.template modify<DeviceType>();
  Kokkos::deep_copy(h_exchange_count, d_exchange_count);
  return h_exchange_count();
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::unpack_exchange_kokkos(
    DAT::tdual_xfloat_2d &buffer, DAT::tdual_int_1d &indices, int nrecv,
    int nrecv1, int nrecv1extra, ExecutionSpace /*space*/)
{
  buffer.template sync<DeviceType>();
  indices.template sync<DeviceType>();
  k_xoriginal.template sync<DeviceType>();
  d_exchange_buffer = typename AT::t_xfloat_1d_um(
      buffer.template view<DeviceType>().data(),
      buffer.extent(0) * buffer.extent(1));
  d_indices = indices.template view<DeviceType>();
  auto packed = d_exchange_buffer;
  auto destinations = d_indices;
  auto anchors = d_xoriginal;

  Kokkos::parallel_for(
      "microuma/frenkel-ladd:unpack_exchange",
      Kokkos::RangePolicy<DeviceType>(0, nrecv),
      KOKKOS_LAMBDA(const int i) {
        const int destination = destinations(i);
        if (destination < 0) return;
        int position = static_cast<int>(packed(i));
        if (i >= nrecv1) {
          position = nrecv1extra +
              static_cast<int>(packed(nrecv1extra + i - nrecv1));
        }
        anchors(destination, 0) = packed(position++);
        anchors(destination, 1) = packed(position++);
        anchors(destination, 2) = packed(position++);
      });
  k_xoriginal.template modify<DeviceType>();
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::sort_kokkos(
    Kokkos::BinSort<KokkosBase::KeyViewType, KokkosBase::BinOp> &sorter)
{
  k_xoriginal.template sync<DeviceType>();
  sorter.sort(DeviceType(), d_xoriginal);
  k_xoriginal.template modify<DeviceType>();
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::pack_exchange(
    int index, double *buffer)
{
  k_xoriginal.sync_host();
  buffer[0] = xoriginal[index][0];
  buffer[1] = xoriginal[index][1];
  buffer[2] = xoriginal[index][2];
  return 3;
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::unpack_exchange(
    int nlocal, double *buffer)
{
  k_xoriginal.sync_host();
  xoriginal[nlocal][0] = buffer[0];
  xoriginal[nlocal][1] = buffer[1];
  xoriginal[nlocal][2] = buffer[2];
  k_xoriginal.modify_host();
  return 3;
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::pack_restart(
    int index, double *buffer)
{
  k_xoriginal.sync_host();
  buffer[0] = 4.0;
  buffer[1] = xoriginal[index][0];
  buffer[2] = xoriginal[index][1];
  buffer[3] = xoriginal[index][2];
  return 4;
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::unpack_restart(
    int nlocal, int nth)
{
  double **extra = atom->extra;
  int position = 0;
  for (int i = 0; i < nth; ++i) {
    position += static_cast<int>(extra[nlocal][position]);
  }
  ++position;
  k_xoriginal.sync_host();
  xoriginal[nlocal][0] = extra[nlocal][position++];
  xoriginal[nlocal][1] = extra[nlocal][position++];
  xoriginal[nlocal][2] = extra[nlocal][position++];
  k_xoriginal.modify_host();
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::size_restart(int /*nlocal*/)
{
  return 4;
}

template <class DeviceType>
int FixMicroUMAFrenkelLaddKokkos<DeviceType>::maxsize_restart()
{
  return 4;
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::write_restart(FILE *file)
{
  FrenkelLaddRestartState state{};
  state.magic = kRestartMagic;
  state.configuration = configuration_signature();
  state.version = kRestartVersion;
  state.previous_valid = previous_valid ? 1U : 0U;
  state.switch_steps = static_cast<int64_t>(switch_steps);
  state.equil_steps = static_cast<int64_t>(equil_steps);
  state.start_timestep = static_cast<int64_t>(start_timestep);
  state.last_processed_timestep =
      static_cast<int64_t>(last_processed_timestep);
  state.atom_count = static_cast<int64_t>(initial_atom_count);
  state.lambda = lambda;
  state.delta_lambda = delta_lambda;
  state.physical_energy = physical_energy;
  state.spring_energy = spring_energy;
  state.forward_work = forward_work;
  state.backward_work = backward_work;
  state.previous_lambda = previous_lambda;
  state.previous_integrand = previous_integrand;

  if (comm->me == 0) {
    const int size = sizeof(state);
    fwrite(&size, sizeof(int), 1, file);
    fwrite(&state, sizeof(state), 1, file);
  }
}

template <class DeviceType>
void FixMicroUMAFrenkelLaddKokkos<DeviceType>::restart(char *buffer)
{
  FrenkelLaddRestartState state{};
  std::memcpy(&state, buffer, sizeof(state));
  if (state.magic != kRestartMagic || state.version != kRestartVersion ||
      state.configuration != configuration_signature() ||
      state.switch_steps != static_cast<int64_t>(switch_steps) ||
      state.equil_steps != static_cast<int64_t>(equil_steps) ||
      state.atom_count != static_cast<int64_t>(atom->natoms) ||
      state.previous_valid > 1U || !finite_state(state)) {
    error->all(FLERR,
               "Restart state does not match fix "
               "microuma/frenkel-ladd/kk parameters");
  }
  const bool invalid_empty_timeline =
      state.previous_valid == 0 && state.last_processed_timestep != -1;
  const bool invalid_active_timeline =
      state.previous_valid != 0 &&
      (state.start_timestep > state.last_processed_timestep ||
       state.last_processed_timestep >
           static_cast<int64_t>(update->ntimestep) ||
       state.last_processed_timestep - state.start_timestep >
           static_cast<int64_t>(total_steps));
  const bool invalid_lambda = state.lambda < 0.0 || state.lambda > 1.0 ||
      state.previous_lambda < 0.0 || state.previous_lambda > 1.0 ||
      std::abs(state.delta_lambda) > 1.0 ||
      (state.previous_valid != 0 &&
       std::abs(state.lambda - state.previous_lambda) > 1.0e-12);
  if (invalid_empty_timeline || invalid_active_timeline || invalid_lambda) {
    error->all(FLERR,
               "Invalid fix microuma/frenkel-ladd/kk restart timeline");
  }

  if (state.previous_valid != 0) {
    const bigint elapsed = static_cast<bigint>(
        state.last_processed_timestep - state.start_timestep);
    if (std::abs(state.lambda - lambda_at(elapsed)) > 1.0e-12) {
      error->all(FLERR,
                 "Restart lambda does not match fix "
                 "microuma/frenkel-ladd/kk schedule");
    }
  }

  start_timestep = static_cast<bigint>(state.start_timestep);
  last_processed_timestep =
      static_cast<bigint>(state.last_processed_timestep);
  initial_atom_count = static_cast<bigint>(state.atom_count);
  lambda = state.lambda;
  delta_lambda = state.delta_lambda;
  physical_energy = state.physical_energy;
  spring_energy = state.spring_energy;
  forward_work = state.forward_work;
  backward_work = state.backward_work;
  previous_lambda = state.previous_lambda;
  previous_integrand = state.previous_integrand;
  previous_valid = state.previous_valid != 0;
  update_output_vector();
}

template <class DeviceType>
double FixMicroUMAFrenkelLaddKokkos<DeviceType>::memory_usage()
{
  return static_cast<double>(atom->nmax) * 3.0 * sizeof(double) +
      static_cast<double>(spring_constants.size() + schedule_table.size()) *
          sizeof(double);
}

namespace LAMMPS_NS {
template class FixMicroUMAFrenkelLaddKokkos<LMPDeviceType>;
}  // namespace LAMMPS_NS
