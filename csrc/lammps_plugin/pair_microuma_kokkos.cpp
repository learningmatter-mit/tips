#include "pair_microuma_kokkos.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>

#include "atom.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

namespace {

template <typename Function>
Function load_symbol(void *handle, const char *name)
{
  dlerror();
  void *symbol = dlsym(handle, name);
  const char *message = dlerror();
  if (message != nullptr || symbol == nullptr) return nullptr;
  return reinterpret_cast<Function>(symbol);
}

}  // namespace

template <class DeviceType>
PairMicroUMAKokkos<DeviceType>::PairMicroUMAKokkos(LAMMPS *lmp)
    : Pair(lmp),
      atomKK(static_cast<AtomKokkos *>(atom)),
      runtime_handle(nullptr),
      context(nullptr),
      abi_version(nullptr),
      create_context(nullptr),
      destroy_context(nullptr),
      get_model_info(nullptr),
      compute_model(nullptr),
      last_error(nullptr),
      model_info{},
      cutoff(0.0),
      atom_capacity(0),
      edge_capacity(0),
      frenkel_ladd_active(false),
      frenkel_ladd_energy(0.0),
      frenkel_ladd_energy_timestep(-1)
{
  single_enable = 0;
  restartinfo = 0;
  respa_enable = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  kokkosable = 1;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | TYPE_MASK;
  datamask_modify = F_MASK;
  comm_reverse = 3;
  comm_reverse_off = 3;
  reverse_comm_device = 1;
}

template <class DeviceType>
bool PairMicroUMAKokkos<DeviceType>::activate_frenkel_ladd()
{
  if (frenkel_ladd_active) return false;
  frenkel_ladd_active = true;
  frenkel_ladd_energy_timestep = -1;
  return true;
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::deactivate_frenkel_ladd()
{
  frenkel_ladd_active = false;
  frenkel_ladd_energy_timestep = -1;
}

template <class DeviceType>
double PairMicroUMAKokkos<DeviceType>::frenkel_ladd_local_energy(
    bigint timestep) const
{
  if (!frenkel_ladd_active || frenkel_ladd_energy_timestep != timestep) {
    error->all(FLERR,
               "Fix microuma/frenkel-ladd/kk could not read a current "
               "microuma/kk energy");
  }
  return frenkel_ladd_energy;
}

template <class DeviceType>
PairMicroUMAKokkos<DeviceType>::~PairMicroUMAKokkos()
{
  if (copymode) return;
  close_runtime();
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::close_runtime() noexcept
{
  if (context != nullptr && destroy_context != nullptr) destroy_context(context);
  context = nullptr;
  if (runtime_handle != nullptr) dlclose(runtime_handle);
  runtime_handle = nullptr;
  abi_version = nullptr;
  create_context = nullptr;
  destroy_context = nullptr;
  get_model_info = nullptr;
  compute_model = nullptr;
  last_error = nullptr;
}

template <class DeviceType>
[[noreturn]] void PairMicroUMAKokkos<DeviceType>::core_error(const char *where,
                                                              int status) const
{
  const char *detail = last_error != nullptr ? last_error(context) : nullptr;
  error->one(FLERR, "microUMA CUDA runtime failed in {} (status {}): {}", where,
             status, detail != nullptr ? detail : "no diagnostic");
  std::abort();
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::load_runtime()
{
  close_runtime();
  runtime_handle = dlopen(runtime_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (runtime_handle == nullptr) {
    error->all(FLERR, "Cannot load microUMA CUDA runtime {}: {}", runtime_path,
               dlerror());
  }
  abi_version = load_symbol<abi_version_fn>(runtime_handle, "microuma_abi_version");
  create_context = load_symbol<create_fn>(runtime_handle, "microuma_create");
  destroy_context = load_symbol<destroy_fn>(runtime_handle, "microuma_destroy");
  get_model_info =
      load_symbol<model_info_fn>(runtime_handle, "microuma_get_model_info");
  compute_model = load_symbol<compute_fn>(runtime_handle, "microuma_compute");
  last_error = load_symbol<last_error_fn>(runtime_handle, "microuma_last_error");
  if (abi_version == nullptr || create_context == nullptr || destroy_context == nullptr ||
      get_model_info == nullptr || compute_model == nullptr ||
      last_error == nullptr) {
    error->all(FLERR, "microUMA CUDA runtime {} lacks functions of ABI {}",
               runtime_path, MICROUMA_ABI_VERSION);
  }
  if (abi_version() != MICROUMA_ABI_VERSION) {
    error->all(FLERR, "microUMA CUDA runtime ABI {} differs from required ABI {}",
               abi_version(), MICROUMA_ABI_VERSION);
  }
  int device = -1;
  const cudaError_t cuda_status = cudaGetDevice(&device);
  if (cuda_status != cudaSuccess) {
    error->all(FLERR, "Cannot query the active CUDA device: {}",
               cudaGetErrorString(cuda_status));
  }
  const int status = create_context(model_path.c_str(), device, &context);
  if (status != MICROUMA_STATUS_SUCCESS || context == nullptr) {
    core_error("microuma_create", status);
  }
  const int info_status = get_model_info(context, &model_info);
  if (info_status != MICROUMA_STATUS_SUCCESS) {
    core_error("microuma_get_model_info", info_status);
  }
  cutoff = static_cast<double>(model_info.cutoff_angstrom);
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::settings(int narg, char **arg)
{
  if (narg != 1 && narg != 3) {
    error->all(FLERR,
               "Illegal pair_style microuma/kk command; expected MODEL "
               "[core RUNTIME_LIBRARY]");
  }
  model_path = arg[0];
  if (narg == 3) {
    if (std::strcmp(arg[1], "core") != 0) {
      error->all(FLERR, "Unknown pair_style microuma/kk option {}", arg[1]);
    }
    runtime_path = arg[2];
  } else {
    const char *environment = std::getenv("MICROUMA_CORE_LIBRARY");
    if (environment == nullptr || environment[0] == '\0') {
      error->all(FLERR,
                 "pair_style microuma/kk needs 'core RUNTIME_LIBRARY' or "
                 "MICROUMA_CORE_LIBRARY");
    }
    runtime_path = environment;
  }
  load_runtime();
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::allocate_coefficients()
{
  allocated = 1;
  const int n = atom->ntypes + 1;
  memory->create(setflag, n, n, "microuma/kk:setflag");
  memory->create(cutsq, n, n, "microuma/kk:cutsq");
  for (int i = 1; i < n; ++i) {
    for (int j = 1; j < n; ++j) {
      setflag[i][j] = 0;
      cutsq[i][j] = 0.0;
    }
  }
}

template <class DeviceType>
int PairMicroUMAKokkos<DeviceType>::atomic_number(const char *name)
{
  static constexpr const char *symbols[] = {
      "",   "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
      "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc",
      "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
      "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc",
      "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe",
      "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
      "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os",
      "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
      "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf",
      "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
      "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};
  char *end = nullptr;
  const long parsed = std::strtol(name, &end, 10);
  if (end != name && *end == '\0') {
    return parsed >= 1 && parsed <= 118 ? static_cast<int>(parsed) : -1;
  }
  for (int z = 1; z <= 118; ++z) {
    if (std::strcmp(name, symbols[z]) == 0) return z;
  }
  return -1;
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::coeff(int narg, char **arg)
{
  if (context == nullptr) {
    error->all(FLERR, "pair_style microuma/kk must be configured before pair_coeff");
  }
  if (narg != atom->ntypes + 2 || std::strcmp(arg[0], "*") != 0 ||
      std::strcmp(arg[1], "*") != 0) {
    error->all(FLERR,
               "pair_coeff for microuma/kk must be '* *' followed by one "
               "element symbol or atomic number per atom type");
  }
  if (!allocated) allocate_coefficients();
  host_type_to_z.assign(atom->ntypes + 1, 0);
  for (int type = 1; type <= atom->ntypes; ++type) {
    const int z = atomic_number(arg[type + 1]);
    if (z < 1 || z > model_info.max_atomic_number) {
      error->all(FLERR, "Invalid or unsupported element mapping {} for atom type {}",
                 arg[type + 1], type);
    }
    host_type_to_z[type] = z;
  }
  for (int i = 1; i <= atom->ntypes; ++i) {
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 1;
  }
  d_type_to_z = Kokkos::View<int32_t *, DeviceType>("microuma/kk:type_to_z",
                                                     atom->ntypes + 1);
  auto host = Kokkos::create_mirror_view(d_type_to_z);
  for (int type = 0; type <= atom->ntypes; ++type) {
    host(type) = static_cast<int32_t>(host_type_to_z[type]);
  }
  Kokkos::deep_copy(d_type_to_z, host);
}

template <class DeviceType>
double PairMicroUMAKokkos<DeviceType>::init_one(int i, int j)
{
  if (!setflag[i][j]) {
    error->all(FLERR, "All pair coefficients are not set for microuma/kk");
  }
  return cutoff;
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::init_style()
{
  if (context == nullptr) error->all(FLERR, "microUMA CUDA runtime is not loaded");
  if (std::strcmp(update->unit_style, "metal") != 0) {
    error->all(FLERR, "pair_style microuma/kk currently requires 'units metal'");
  }
  auto *request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_host(false);
  request->set_kokkos_device(true);
  request->enable_full();
}

template <class DeviceType>
int PairMicroUMAKokkos<DeviceType>::build_graph(Kokkos::Cuda &exec)
{
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  const int required_atoms = std::max(nall, 1);
  if (atom_capacity < required_atoms) {
    const int64_t grown =
        static_cast<int64_t>(required_atoms) + required_atoms / 8 + 64;
    if (grown > std::numeric_limits<int32_t>::max()) {
      error->one(FLERR, "microUMA atom allocation exceeds the int32 ABI limit");
    }
    atom_capacity = static_cast<int>(grown);
    d_row_ptr = Kokkos::View<int64_t *, DeviceType>(
        "microuma/kk:row_ptr", static_cast<size_t>(atom_capacity) + 1);
    d_z = Kokkos::View<int32_t *, DeviceType>("microuma/kk:z", atom_capacity);
    d_eatom =
        Kokkos::View<float *, DeviceType>("microuma/kk:eatom", atom_capacity);
    k_forces = Kokkos::DualView<float *, DeviceType>(
        "microuma/kk:forces", 3ull * atom_capacity);
  }
  if (d_virial6.extent(0) != 6) {
    d_virial6 = Kokkos::View<float *, DeviceType>("microuma/kk:virial6", 6);
  }

  atomKK->sync(execution_space, X_MASK | TYPE_MASK);
  auto x = atomKK->k_x.template view<DeviceType>();
  auto type = atomKK->k_type.template view<DeviceType>();
  auto type_to_z = d_type_to_z;
  auto z = d_z;
  Kokkos::parallel_for(
      "microuma/kk:pack_atoms", Kokkos::RangePolicy<DeviceType>(exec, 0, nall),
      KOKKOS_LAMBDA(const int i) {
        z(i) = type_to_z(type(i));
      });

  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  const int inum = k_list->inum;
  const int64_t maximum_candidates =
      static_cast<int64_t>(inum) * static_cast<int64_t>(k_list->maxneighs);
  if (maximum_candidates > std::numeric_limits<int32_t>::max()) {
    error->one(FLERR,
               "microUMA candidate neighbor graph exceeds the int32 CSR limit");
  }
  auto ilist = k_list->d_ilist;
  auto numneigh = k_list->d_numneigh;
  auto neighbors = k_list->d_neighbors;
  auto offsets = d_row_ptr;
  Kokkos::deep_copy(exec, offsets, int64_t{0});
  const double cutoff_sq = cutoff * cutoff;
  using TeamPolicy = Kokkos::TeamPolicy<DeviceType>;
  using TeamMember = typename TeamPolicy::member_type;
  Kokkos::parallel_for(
      "microuma/kk:count_edges", TeamPolicy(exec, inum, 32),
      KOKKOS_LAMBDA(const TeamMember &team) {
        const int ii = team.league_rank();
        const int i = ilist(ii);
        if (i < 0 || i >= nlocal) return;
        const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
        int64_t count = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, numneigh(i)),
            [&](const int jj, int64_t &sum) {
              const int j = neighbors(i, jj) & NEIGHMASK;
              if (j < 0 || j >= nall) return;
              const double dx = x(j, 0) - xi;
              const double dy = x(j, 1) - yi;
              const double dz = x(j, 2) - zi;
              const double rsq = dx * dx + dy * dy + dz * dz;
              if (rsq > 0.0 && rsq <= cutoff_sq) ++sum;
            },
            count);
        Kokkos::single(Kokkos::PerTeam(team), [&]() { offsets(i) = count; });
      });
  Kokkos::parallel_scan(
      "microuma/kk:scan_edges", Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
      KOKKOS_LAMBDA(const int i, int64_t &update, const bool final) {
        const int64_t count = offsets(i);
        if (final) offsets(i) = update;
        update += count;
        if (final && i == nlocal - 1) offsets(nlocal) = update;
      });

  int64_t edge_count_64 = 0;
  Kokkos::deep_copy(edge_count_64, Kokkos::subview(offsets, nlocal));
  if (edge_count_64 < 0 ||
      edge_count_64 > std::numeric_limits<int32_t>::max()) {
    error->one(FLERR, "microUMA CSR edge count exceeds the int32 ABI limit");
  }
  const int edge_count = static_cast<int>(edge_count_64);
  const int required = std::max(edge_count, 1);
  if (edge_capacity < required) {
    const int64_t grown = static_cast<int64_t>(required) + required / 8 + 64;
    if (grown > std::numeric_limits<int32_t>::max()) {
      error->one(FLERR, "microUMA edge allocation exceeds the int32 ABI limit");
    }
    edge_capacity = static_cast<int>(grown);
    d_source = Kokkos::View<int32_t *, DeviceType>("microuma/kk:source",
                                                   edge_capacity);
    d_edge_vectors = Kokkos::View<float *, DeviceType>(
        "microuma/kk:edge_vectors", 3ull * edge_capacity);
  }

  auto source = d_source;
  auto edge_vectors = d_edge_vectors;
  Kokkos::parallel_for(
      "microuma/kk:fill_edges", TeamPolicy(exec, inum, 32),
      KOKKOS_LAMBDA(const TeamMember &team) {
        const int ii = team.league_rank();
        const int i = ilist(ii);
        if (i < 0 || i >= nlocal) return;
        const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
        const int64_t edge_begin = offsets(i);
        Kokkos::parallel_scan(
            Kokkos::TeamThreadRange(team, numneigh(i)),
            [&](const int jj, int64_t &update, const bool final) {
              const int j = neighbors(i, jj) & NEIGHMASK;
              double dx = 0.0, dy = 0.0, dz = 0.0;
              bool accepted = false;
              if (j >= 0 && j < nall) {
                dx = x(j, 0) - xi;
                dy = x(j, 1) - yi;
                dz = x(j, 2) - zi;
                const double rsq = dx * dx + dy * dy + dz * dz;
                accepted = rsq > 0.0 && rsq <= cutoff_sq;
              }
              if (final && accepted) {
                const int64_t edge = edge_begin + update;
                source(edge) = j;
                const size_t edge3 = static_cast<size_t>(edge) * 3;
                edge_vectors(edge3 + 0) = static_cast<float>(dx);
                edge_vectors(edge3 + 1) = static_cast<float>(dy);
                edge_vectors(edge3 + 2) = static_cast<float>(dz);
              }
              if (accepted) ++update;
            });
      });
  return edge_count;
}

template <class DeviceType>
int PairMicroUMAKokkos<DeviceType>::pack_reverse_comm_kokkos(
    int count, int first, DAT::tdual_xfloat_1d &buffer)
{
  k_forces.sync_device();
  auto force = k_forces.template view<DeviceType>();
  auto packed = buffer.template view<DeviceType>();
  Kokkos::parallel_for(
      "microuma/kk:pack_reverse_force",
      Kokkos::RangePolicy<DeviceType>(0, count),
      KOKKOS_LAMBDA(const int i) {
        const size_t source3 = static_cast<size_t>(first + i) * 3;
        const size_t packed3 = static_cast<size_t>(i) * 3;
        packed(packed3 + 0) = static_cast<double>(force(source3 + 0));
        packed(packed3 + 1) = static_cast<double>(force(source3 + 1));
        packed(packed3 + 2) = static_cast<double>(force(source3 + 2));
      });
  return 3 * count;
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::unpack_reverse_comm_kokkos(
    int count, DAT::tdual_int_1d indices, DAT::tdual_xfloat_1d &buffer)
{
  k_forces.sync_device();
  auto force = k_forces.template view<DeviceType>();
  auto index = indices.template view<DeviceType>();
  auto packed = buffer.template view<DeviceType>();
  Kokkos::parallel_for(
      "microuma/kk:unpack_reverse_force",
      Kokkos::RangePolicy<DeviceType>(0, count),
      KOKKOS_LAMBDA(const int i) {
        const size_t destination3 = static_cast<size_t>(index(i)) * 3;
        const size_t packed3 = static_cast<size_t>(i) * 3;
        force(destination3 + 0) += static_cast<float>(packed(packed3 + 0));
        force(destination3 + 1) += static_cast<float>(packed(packed3 + 1));
        force(destination3 + 2) += static_cast<float>(packed(packed3 + 2));
      });
  k_forces.modify_device();
}

template <class DeviceType>
int PairMicroUMAKokkos<DeviceType>::pack_reverse_comm(
    int count, int first, double *buffer)
{
  k_forces.sync_host();
  auto force = k_forces.template view<Kokkos::HostSpace>();
  for (int i = 0; i < count; ++i) {
    const size_t source3 = static_cast<size_t>(first + i) * 3;
    const size_t packed3 = static_cast<size_t>(i) * 3;
    buffer[packed3 + 0] = static_cast<double>(force(source3 + 0));
    buffer[packed3 + 1] = static_cast<double>(force(source3 + 1));
    buffer[packed3 + 2] = static_cast<double>(force(source3 + 2));
  }
  return 3 * count;
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::unpack_reverse_comm(
    int count, int *indices, double *buffer)
{
  k_forces.sync_host();
  auto force = k_forces.template view<Kokkos::HostSpace>();
  for (int i = 0; i < count; ++i) {
    const size_t destination3 = static_cast<size_t>(indices[i]) * 3;
    const size_t packed3 = static_cast<size_t>(i) * 3;
    force(destination3 + 0) += static_cast<float>(buffer[packed3 + 0]);
    force(destination3 + 1) += static_cast<float>(buffer[packed3 + 1]);
    force(destination3 + 2) += static_cast<float>(buffer[packed3 + 2]);
  }
  k_forces.modify_host();
}

template <class DeviceType>
void PairMicroUMAKokkos<DeviceType>::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom || cvflag_atom) {
    error->all(FLERR,
               "pair_style microuma/kk does not expose per-atom virial; use global stress");
  }
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  Kokkos::Cuda exec;
  const int edge_count = build_graph(exec);
  const int status = compute_model(
      context, nlocal, nall, edge_count, d_z.data(), d_row_ptr.data(),
      d_source.data(), d_edge_vectors.data(), d_eatom.data(),
      k_forces.template view<DeviceType>().data(), d_virial6.data(),
      exec.cuda_stream());
  if (status != MICROUMA_STATUS_SUCCESS) core_error("microuma_compute", status);
  k_forces.modify_device();
  exec.fence("microUMA force ready for reverse communication");
  if (comm->nprocs == 1 && atom->map_style != Atom::MAP_NONE) {
    atomKK->k_sametag.template sync<DeviceType>();
    auto force = k_forces.template view<DeviceType>();
    auto sametag = atomKK->k_sametag.template view<DeviceType>();
    Kokkos::parallel_for(
        "microuma/kk:single_rank_reverse_force",
        Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
        KOKKOS_LAMBDA(const int i) {
          const size_t local3 = static_cast<size_t>(i) * 3;
          float fx = force(local3 + 0);
          float fy = force(local3 + 1);
          float fz = force(local3 + 2);
          for (int ghost = sametag(i); ghost >= 0; ghost = sametag(ghost)) {
            const size_t ghost3 = static_cast<size_t>(ghost) * 3;
            fx += force(ghost3 + 0);
            fy += force(ghost3 + 1);
            fz += force(ghost3 + 2);
          }
          force(local3 + 0) = fx;
          force(local3 + 1) = fy;
          force(local3 + 2) = fz;
        });
    k_forces.modify_device();
  } else {
    comm->reverse_comm(this);
    k_forces.sync_device();
  }

  atomKK->sync(execution_space, F_MASK);
  auto f = atomKK->k_f.template view<DeviceType>();
  auto model_force = k_forces.template view<DeviceType>();
  Kokkos::parallel_for(
      "microuma/kk:scatter_forces", Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
      KOKKOS_LAMBDA(const int i) {
        const size_t i3 = static_cast<size_t>(i) * 3;
        f(i, 0) += static_cast<double>(model_force(i3 + 0));
        f(i, 1) += static_cast<double>(model_force(i3 + 1));
        f(i, 2) += static_cast<double>(model_force(i3 + 2));
      });
  atomKK->modified(execution_space, F_MASK);

  if (eflag_global || frenkel_ladd_active) {
    auto atom_energy = d_eatom;
    double total = 0.0;
    Kokkos::parallel_reduce(
        "microuma/kk:sum_energy",
        Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
        KOKKOS_LAMBDA(const int i, double &sum) {
          sum += static_cast<double>(atom_energy(i));
        },
        total);
    if (eflag_global) eng_vdwl += total;
    if (frenkel_ladd_active) {
      frenkel_ladd_energy = total;
      frenkel_ladd_energy_timestep = update->ntimestep;
    }
  }
  if (eflag_atom) {
    auto host = Kokkos::create_mirror_view(d_eatom);
    Kokkos::deep_copy(exec, host, d_eatom);
    exec.fence("microuma/kk per-atom energy");
    for (int i = 0; i < nlocal; ++i) eatom[i] += static_cast<double>(host(i));
  }
  if (vflag_global) {
    auto host = Kokkos::create_mirror_view(d_virial6);
    Kokkos::deep_copy(exec, host, d_virial6);
    exec.fence("microuma/kk global virial");
    virial[0] -= static_cast<double>(host(0));
    virial[1] -= static_cast<double>(host(1));
    virial[2] -= static_cast<double>(host(2));
    virial[3] -= static_cast<double>(host(5));
    virial[4] -= static_cast<double>(host(4));
    virial[5] -= static_cast<double>(host(3));
  }
  exec.fence("microuma/kk force completion");
}

template <class DeviceType>
double PairMicroUMAKokkos<DeviceType>::memory_usage()
{
  return Pair::memory_usage() +
         static_cast<double>(atom_capacity) *
             (sizeof(int32_t) + sizeof(int64_t) + 7.0 * sizeof(float)) +
         static_cast<double>(edge_capacity) *
             (sizeof(int32_t) + 3.0 * sizeof(float));
}

namespace LAMMPS_NS {
template class PairMicroUMAKokkos<LMPDeviceType>;
}  // namespace LAMMPS_NS
