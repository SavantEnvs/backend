// Sequence-batcher control tensor parsing from the model config. Byte 0 picks the control kind and
// whether it is required; the rest is the "sequence_batching" JSON object.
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
  if (size < 1) {
    return -1;
  }
  static const char* kKinds[] = {
      "CONTROL_SEQUENCE_START", "CONTROL_SEQUENCE_END", "CONTROL_SEQUENCE_READY",
      "CONTROL_SEQUENCE_CORRID"};
  const uint8_t sel = data[0];
  const std::string kind = kKinds[sel & 3];
  const bool required = (sel & 4) != 0;

  TritonJson::Value batcher;
  TRITONSERVER_Error* err =
      batcher.Parse(reinterpret_cast<const char*>(data + 1), size - 1);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return -1;  // not JSON
  }

  std::string tensor_name, tensor_datatype;
  if ((sel & 3) == 3) {
    Drop(tb::GetTypedSequenceControlProperties(
        batcher, "model", kind, required, &tensor_name, &tensor_datatype));
  } else {
    float f0, f1;
    int32_t i0, i1;
    bool b0, b1;
    Drop(tb::GetBooleanSequenceControlProperties(
        batcher, "model", kind, required, &tensor_name, &tensor_datatype, &f0,
        &f1, &i0, &i1, &b0, &b1));
  }
  return 0;
}
