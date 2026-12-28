#include "lammpsplugin.h"

#include "fix_microuma_frenkel_ladd_kokkos.h"
#include "kokkos_type.h"
#include "pair_microuma_kokkos.h"
#include "version.h"

using namespace LAMMPS_NS;

static Pair *microuma_kokkos_creator(LAMMPS *lmp)
{
  return new PairMicroUMAKokkos<LMPDeviceType>(lmp);
}

static Fix *microuma_frenkel_ladd_kokkos_creator(LAMMPS *lmp, int narg,
                                                  char **arg)
{
  return new FixMicroUMAFrenkelLaddKokkos<LMPDeviceType>(lmp, narg, arg);
}

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  lammpsplugin_t plugin{};
  auto register_plugin = reinterpret_cast<lammpsplugin_regfunc>(regfunc);
  plugin.version = LAMMPS_VERSION;
  plugin.style = "pair";
  plugin.name = "microuma/kk";
  plugin.info = "microUMA CUDA/Kokkos pair style";
  plugin.author = "microUMA contributors";
  plugin.creator.v1 =
      reinterpret_cast<lammpsplugin_factory1 *>(&microuma_kokkos_creator);
  plugin.handle = handle;
  (*register_plugin)(&plugin, lmp);

  lammpsplugin_t fix_plugin{};
  fix_plugin.version = LAMMPS_VERSION;
  fix_plugin.style = "fix";
  fix_plugin.name = "microuma/frenkel-ladd/kk";
  fix_plugin.info = "microUMA Frenkel-Ladd switching fix";
  fix_plugin.author = "microUMA contributors";
  fix_plugin.creator.v2 = reinterpret_cast<lammpsplugin_factory2 *>(
      &microuma_frenkel_ladd_kokkos_creator);
  fix_plugin.handle = handle;
  (*register_plugin)(&fix_plugin, lmp);
}
