#include "microuma_c_api.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#include "device.h"
#include "forces.h"
#include "model.h"

using microuma::native::check_cuda;
using microuma::native::DeviceBuffer;
using microuma::native::Model;

struct microuma_context {
  microuma_context(const char* weights_path, int device) : device(device), model(weights_path) {}

  int device;
  Model model;
  DeviceBuffer edge_gradient;
  DeviceBuffer virial_partials;
  std::string last_error;
};

namespace {

thread_local std::string create_error;

int fail(std::string& error, int status, const std::string& message) {
  error = message;
  return status;
}

// sm_80 code runs on every 8.x device.
bool supported_compute_capability(int major, int minor) {
  return major == 8 || ((major == 7 || major == 9) && minor == 0);
}

}  // namespace

extern "C" {

uint32_t microuma_abi_version(void) {
  return MICROUMA_ABI_VERSION;
}

int microuma_create(const char* weights_path, int device, microuma_context** context) {
  create_error.clear();
  if (context == nullptr || weights_path == nullptr) {
    return fail(create_error, MICROUMA_STATUS_INVALID_ARGUMENT, "null argument");
  }
  *context = nullptr;
  try {
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (!supported_compute_capability(properties.major, properties.minor)) {
      return fail(
          create_error, MICROUMA_STATUS_UNSUPPORTED,
          "microUMA supports the compute capabilities 7.0, 8.x and 9.0, got " +
              std::to_string(properties.major) + "." + std::to_string(properties.minor));
    }
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    *context = new microuma_context(weights_path, device);
    return MICROUMA_STATUS_SUCCESS;
  } catch (const std::exception& error) {
    return fail(create_error, MICROUMA_STATUS_MODEL_ERROR, error.what());
  }
}

void microuma_destroy(microuma_context* context) {
  if (context != nullptr) (void)cudaSetDevice(context->device);
  delete context;
}

int microuma_get_model_info(const microuma_context* context, microuma_model_info* info) {
  if (context == nullptr || info == nullptr) return MICROUMA_STATUS_INVALID_ARGUMENT;
  *info = {6.0F, 118};
  return MICROUMA_STATUS_SUCCESS;
}

int microuma_compute(
    microuma_context* context,
    int32_t nlocal,
    int32_t nall,
    int32_t nedges,
    const int32_t* z,
    const int64_t* row_ptr,
    const int32_t* source,
    const float* edge_vectors,
    float* eatom,
    float* forces,
    float* virial6,
    cudaStream_t stream) {
  if (context == nullptr) return MICROUMA_STATUS_INVALID_ARGUMENT;
  context->last_error.clear();
  if (nlocal < 0 || nall < nlocal || nedges < 0 || (nlocal == 0 && nedges > 0) ||
      (nall > 0 && (z == nullptr || forces == nullptr)) || virial6 == nullptr ||
      (nlocal > 0 && (row_ptr == nullptr || eatom == nullptr)) ||
      (nedges > 0 && (source == nullptr || edge_vectors == nullptr))) {
    return fail(context->last_error, MICROUMA_STATUS_INVALID_ARGUMENT, "invalid graph");
  }
  try {
    check_cuda(cudaSetDevice(context->device), "cudaSetDevice");
    if (nlocal > 0) {
      context->edge_gradient.reserve(3 * static_cast<std::size_t>(nedges));
      context->virial_partials.reserve(6 * static_cast<std::size_t>(nlocal));
      context->model.compute(
          nlocal, z, row_ptr, source, edge_vectors, eatom, context->edge_gradient.data(), stream);
    }
    microuma::native::launch_forces_and_virial(
        nlocal, nall, row_ptr, source, edge_vectors, context->edge_gradient.data(), forces,
        virial6, context->virial_partials.data(), stream);
    return MICROUMA_STATUS_SUCCESS;
  } catch (const std::exception& error) {
    return fail(context->last_error, MICROUMA_STATUS_CUDA_ERROR, error.what());
  }
}

const char* microuma_last_error(const microuma_context* context) {
  return context != nullptr ? context->last_error.c_str() : create_error.c_str();
}

}  // extern "C"
