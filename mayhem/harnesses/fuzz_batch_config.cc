// Model-config "batch_input" / "batch_output" parsing (BatchInput/BatchOutput::ParseFromModelConfig).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "triton/backend/backend_common.h"
#include "triton/core/tritonserver.h"

namespace tb = triton::backend;
using triton::common::TritonJson;

static void
Drop(TRITONSERVER_Error* e)
{
  if (e != nullptr) {
    TRITONSERVER_ErrorDelete(e);
  }
}

extern "C" int
LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  TritonJson::Value config;
  TRITONSERVER_Error* err =
      config.Parse(reinterpret_cast<const char*>(data), size);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return -1;  // not JSON
  }
  std::vector<tb::BatchInput> inputs;
  Drop(tb::BatchInput::ParseFromModelConfig(config, &inputs));
  std::vector<tb::BatchOutput> outputs;
  Drop(tb::BatchOutput::ParseFromModelConfig(config, &outputs));
  return 0;
}
