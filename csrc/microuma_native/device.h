#ifndef MICROUMA_NATIVE_DEVICE_H_
#define MICROUMA_NATIVE_DEVICE_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace microuma::native {

inline void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

// Device memory for floats. It only grows, and growing discards the contents.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { (void)cudaFree(data_); }

  void reserve(std::size_t count) {
    if (count <= count_) return;
    check_cuda(cudaFree(data_), "cudaFree");
    data_ = nullptr;
    count_ = 0;
    check_cuda(cudaMalloc(&data_, count * sizeof(float)), "cudaMalloc");
    count_ = count;
  }
  float* data() const noexcept { return static_cast<float*>(data_); }

 private:
  void* data_ = nullptr;
  std::size_t count_ = 0;
};

}  // namespace microuma::native

#endif  // MICROUMA_NATIVE_DEVICE_H_
