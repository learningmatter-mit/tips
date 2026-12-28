#include "weights.h"

#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace microuma::native {
namespace {

// The file is a header, the metadata, and the payload with the tensors. The
// metadata are the SHA-256 of the training checkpoint, the SHA-256 of the
// architecture settings, and one record per tensor: 36 bytes and the name.
// The payload and its tensors start at multiples of 64 bytes.
constexpr std::array<char, 8> kMagic{'M', 'U', 'M', 'A', 'K', '2', 'X', '\0'};
constexpr uint32_t kFormatVersion = 2;
constexpr uint32_t kEndianMarker = 0x01020304U;
constexpr uint32_t kMixedTypes = 0;
constexpr std::size_t kHeaderBytes = 64;
constexpr std::size_t kRecordBytes = 36;
constexpr std::size_t kAlignment = 64;
constexpr std::array<unsigned char, SHA256_DIGEST_LENGTH> kArchitectureSha256{
    0x11, 0x5c, 0xa8, 0x5e, 0x1c, 0x1d, 0x89, 0x05,
    0xc9, 0x99, 0x7f, 0x3e, 0x25, 0x12, 0x1e, 0xbe,
    0x3f, 0x68, 0x7c, 0x72, 0x6d, 0x50, 0xe3, 0x00,
    0xf0, 0x44, 0x95, 0x15, 0x05, 0xce, 0x46, 0x90,
};

struct FileHeader {
  char magic[8];
  uint32_t version;
  uint32_t endian;
  uint32_t dtype;
  uint32_t tensor_count;
  uint32_t metadata_bytes;
  uint32_t payload_bytes;
  unsigned char payload_sha256[SHA256_DIGEST_LENGTH];
};
static_assert(sizeof(FileHeader) == kHeaderBytes);

constexpr uint8_t kFloat32 = 0;
constexpr uint8_t kInt32 = 1;

struct TensorSpec {
  std::string_view name;
  uint8_t ndim;
  uint8_t dtype;
  std::array<uint32_t, 4> dims;
};

constexpr std::array<TensorSpec, 30> kTensorSpecs{{
    {"radial_table", 3, kFloat32, {3000, 132, 6, 0}},
    {"pair_film", 4, kFloat32, {119, 119, 128, 2}},
    {"pair_mixing", 4, kFloat32, {119, 119, 128, 4}},
    {"type_embedding", 2, kFloat32, {119, 128, 0, 0}},
    {"readout_matrices", 3, kFloat32, {8, 16, 16, 0}},
    {"coupling_meta", 2, kInt32, {2, 8, 0, 0}},
    {"coupling_entry", 1, kInt32, {98, 0, 0, 0}},
    {"coupling_value", 1, kFloat32, {98, 0, 0, 0}},
    {"output_mean", 1, kFloat32, {663, 0, 0, 0}},
    {"output_inv_std", 1, kFloat32, {663, 0, 0, 0}},
    {"fitting.0.weight", 2, kFloat32, {663, 384, 0, 0}},
    {"fitting.0.bias", 1, kFloat32, {384, 0, 0, 0}},
    {"fitting.1.weight", 2, kFloat32, {384, 384, 0, 0}},
    {"fitting.1.bias", 1, kFloat32, {384, 0, 0, 0}},
    {"fitting.2.weight", 2, kFloat32, {384, 384, 0, 0}},
    {"fitting.2.bias", 1, kFloat32, {384, 0, 0, 0}},
    {"fitting.3.weight", 2, kFloat32, {384, 384, 0, 0}},
    {"fitting.3.bias", 1, kFloat32, {384, 0, 0, 0}},
    {"fitting.4.weight", 2, kFloat32, {384, 384, 0, 0}},
    {"fitting.4.bias", 1, kFloat32, {384, 0, 0, 0}},
    {"film_scale", 3, kFloat32, {2, 119, 384, 0}},
    {"film_shift", 3, kFloat32, {2, 119, 384, 0}},
    {"fitting.head.weight", 2, kFloat32, {119, 384, 0, 0}},
    {"fitting.head.bias", 1, kFloat32, {1, 0, 0, 0}},
    {"cross_scalar.weight", 2, kFloat32, {128, 64, 0, 0}},
    {"cross_scalar.bias", 1, kFloat32, {64, 0, 0, 0}},
    {"cross_geometry.weight", 2, kFloat32, {535, 64, 0, 0}},
    {"cross_geometry.bias", 1, kFloat32, {64, 0, 0, 0}},
    {"cross_output.weight", 1, kFloat32, {64, 0, 0, 0}},
    {"atomic_references", 1, kFloat32, {119, 0, 0, 0}},
}};

using TensorOffsets = std::array<uint64_t, kTensorSpecs.size()>;

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("microUMA weight file: " + message);
}

std::size_t align_up(std::size_t value) {
  return (value + kAlignment - 1) / kAlignment * kAlignment;
}

template <typename Value>
Value read(const unsigned char* data) {
  Value value;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

uint64_t element_count(const TensorSpec& spec) {
  uint64_t count = 1;
  for (uint8_t axis = 0; axis < spec.ndim; ++axis) count *= spec.dims[axis];
  return count;
}

std::vector<unsigned char> read_file(const char* path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) fail(std::string("cannot open ") + path);
  const std::streamoff size = input.tellg();
  if (size < static_cast<std::streamoff>(kHeaderBytes) ||
      size > static_cast<std::streamoff>(std::numeric_limits<uint32_t>::max())) {
    fail("invalid size");
  }
  std::vector<unsigned char> file(static_cast<std::size_t>(size));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(file.data()), size);
  if (!input) fail(std::string("cannot read ") + path);
  return file;
}

// Offsets of the tensors in the payload, after every record matches its entry
// of kTensorSpecs.
TensorOffsets read_records(
    const unsigned char* record, const unsigned char* end, uint64_t payload_bytes) {
  TensorOffsets offsets{};
  uint64_t payload_end = 0;
  for (std::size_t index = 0; index < kTensorSpecs.size(); ++index) {
    const TensorSpec& expected = kTensorSpecs[index];
    const std::string tensor = "tensor " + std::string(expected.name);
    if (static_cast<std::size_t>(end - record) < kRecordBytes + expected.name.size()) {
      fail("the metadata end before " + tensor);
    }
    const auto name_length = read<uint16_t>(record);
    const auto dims = read<std::array<uint32_t, 4>>(record + 4);
    const auto offset = read<uint64_t>(record + 20);
    const auto count = read<uint64_t>(record + 28);
    if (name_length != expected.name.size() || record[2] != expected.ndim ||
        record[3] != expected.dtype || dims != expected.dims ||
        count != element_count(expected) ||
        std::memcmp(record + kRecordBytes, expected.name.data(), name_length) != 0) {
      fail(tensor + " has another name, shape or type");
    }
    if (offset != align_up(payload_end)) fail(tensor + " has a wrong offset");
    offsets[index] = offset;
    payload_end = offset + count * sizeof(uint32_t);
    record += kRecordBytes + name_length;
  }
  if (record != end || payload_end != payload_bytes) fail("wrong section sizes");
  return offsets;
}

Weights bind_weights(const void* allocation, const TensorOffsets& offsets) {
  const auto* base = static_cast<const unsigned char*>(allocation);
  auto float_at = [&](std::size_t index) {
    return reinterpret_cast<const float*>(base + offsets[index]);
  };
  auto int_at = [&](std::size_t index) {
    return reinterpret_cast<const int32_t*>(base + offsets[index]);
  };
  Weights weights{};
  weights.radial_table = float_at(0);
  weights.species_film = float_at(1);
  weights.species_mixing = float_at(2);
  weights.species_embedding = float_at(3);
  weights.angular_projections = float_at(4);
  weights.cubic_blocks = int_at(5);
  weights.cubic_indices = int_at(6);
  weights.cubic_coefficients = float_at(7);
  weights.descriptor_mean = float_at(8);
  weights.descriptor_inverse_std = float_at(9);
  for (std::size_t layer = 0; layer < 5; ++layer) {
    weights.fitting_weight[layer] = float_at(10 + 2 * layer);
    weights.fitting_bias[layer] = float_at(11 + 2 * layer);
  }
  weights.film_scale = float_at(20);
  weights.film_shift = float_at(21);
  weights.fitting_head_weight = float_at(22);
  weights.fitting_head_bias = float_at(23);
  weights.cross_scalar_weight = float_at(24);
  weights.cross_scalar_bias = float_at(25);
  weights.cross_geometry_weight = float_at(26);
  weights.cross_geometry_bias = float_at(27);
  weights.cross_output_weight = float_at(28);
  weights.atomic_references = float_at(29);
  return weights;
}

}  // namespace

Weights load_weights(const char* path, DeviceBuffer& memory) {
  const std::vector<unsigned char> file = read_file(path);
  const auto header = read<FileHeader>(file.data());
  if (!std::equal(kMagic.begin(), kMagic.end(), header.magic) ||
      header.version != kFormatVersion || header.endian != kEndianMarker ||
      header.dtype != kMixedTypes || header.tensor_count != kTensorSpecs.size()) {
    fail("this library cannot read its format");
  }
  const unsigned char* metadata = file.data() + kHeaderBytes;
  const std::size_t metadata_end = kHeaderBytes + header.metadata_bytes;
  const std::size_t payload_begin = align_up(metadata_end);
  if (header.metadata_bytes < 2 * SHA256_DIGEST_LENGTH ||
      payload_begin + header.payload_bytes != file.size()) {
    fail("wrong section sizes");
  }
  if (!std::equal(kArchitectureSha256.begin(), kArchitectureSha256.end(),
                  metadata + SHA256_DIGEST_LENGTH)) {
    fail("the model has other architecture settings");
  }
  const TensorOffsets offsets = read_records(
      metadata + 2 * SHA256_DIGEST_LENGTH, metadata + header.metadata_bytes,
      header.payload_bytes);
  const unsigned char* payload = file.data() + payload_begin;
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  if (SHA256(payload, header.payload_bytes, digest.data()) == nullptr ||
      !std::equal(digest.begin(), digest.end(), header.payload_sha256)) {
    fail("the SHA-256 of the payload differs");
  }
  memory.reserve(header.payload_bytes / sizeof(float));
  check_cuda(
      cudaMemcpy(memory.data(), payload, header.payload_bytes, cudaMemcpyHostToDevice),
      "copy the weights");
  return bind_weights(memory.data(), offsets);
}

}  // namespace microuma::native
