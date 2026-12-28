#ifndef MICROUMA_C_API_H_
#define MICROUMA_C_API_H_

#include <stdint.h>

#define MICROUMA_API __attribute__((visibility("default")))

#ifdef __cplusplus
#include <cuda_runtime_api.h>
extern "C" {
#else
typedef struct CUstream_st *cudaStream_t;
#endif

/* Increment for every incompatible change of this interface. */
#define MICROUMA_ABI_VERSION 2u

typedef struct microuma_context microuma_context;

enum microuma_status {
  MICROUMA_STATUS_SUCCESS = 0,
  MICROUMA_STATUS_INVALID_ARGUMENT = 1,
  MICROUMA_STATUS_MODEL_ERROR = 2,
  MICROUMA_STATUS_CUDA_ERROR = 3,
  MICROUMA_STATUS_UNSUPPORTED = 4
};

typedef struct microuma_model_info {
  float cutoff_angstrom;
  int32_t max_atomic_number;
} microuma_model_info;

MICROUMA_API uint32_t microuma_abi_version(void);

/* Create a context on one device from a native weights file. */
MICROUMA_API int microuma_create(const char *weights_path,
                                 int device,
                                 microuma_context **context);

MICROUMA_API void microuma_destroy(microuma_context *context);

MICROUMA_API int microuma_get_model_info(const microuma_context *context,
                                         microuma_model_info *info);

/*
 * Evaluate one graph in device memory. The local atoms are the centers of the
 * edges, and ghost atoms follow them in z and forces.
 *
 * Input:
 *   - z, int32 [nall], are atomic numbers;
 *   - row_ptr, int64 [nlocal+1], groups the edges by center. It starts at zero,
 *     ends at nedges and does not decrease;
 *   - source, int32 [nedges], are the neighbors, in [0,nall);
 *   - edge_vectors, float [nedges,3], are x[source[e]] - x[center(e)] in
 *     Angstrom with the periodic shift included. Every pair inside the cutoff
 *     has one edge per direction.
 *
 * Output (overwritten):
 *   - eatom, float [nlocal], are the energies of the local atoms in eV;
 *   - forces, float [nall,3], are -dE/dx in eV/Angstrom. The caller adds the
 *     forces on ghost atoms to their owners;
 *   - virial6, float [6], is +dE/d(engineering strain) in eV, summed over the
 *     edges, in the order [xx,yy,zz,yz,xz,xy]. The virial of LAMMPS has the
 *     opposite sign.
 *
 * A successful call is asynchronous on stream: keep all buffers and the
 * context until the stream completes. A failed call may synchronize, and
 * microuma_last_error(context) describes the error.
 */
MICROUMA_API int microuma_compute(
    microuma_context *context,
    int32_t nlocal,
    int32_t nall,
    int32_t nedges,
    const int32_t *z,
    const int64_t *row_ptr,
    const int32_t *source,
    const float *edge_vectors,
    float *eatom,
    float *forces,
    float *virial6,
    cudaStream_t stream);

/*
 * The pointer is valid until the next call on this context. A null context
 * gives the last create error of the calling thread.
 */
MICROUMA_API const char *microuma_last_error(const microuma_context *context);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* MICROUMA_C_API_H_ */
