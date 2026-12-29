// Plain-data stand-ins for the objects the Triton server hands a backend, shared between the stub
// (triton_stub.cc) and the output-responder harness.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

namespace mayhem {

constexpr const char* kOutputName = "OUTPUT0";

constexpr const char* kInputName = "INPUT0";

struct FakeInput {
  int64_t shape[2];  // [batch, inner]
  uint64_t byte_size = 0;
  std::vector<char> data;                              // backing store of the chunks below
  std::vector<std::pair<const char*, uint64_t>> chunks;  // the input's non-contiguous buffers
};
struct FakeRequest {
  FakeInput input;
};
struct FakeResponse {
  std::vector<char> data;
  bool sent = false;
  bool failed = false;
};

}  // namespace mayhem
