// BYTES (length-prefixed string) tensor buffer validation and conversion. Bytes 0-1 give the expected
// element count, byte 2 picks the target datatype; the rest is the tensor buffer.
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
  if (size < 3) {
    return -1;
  }
  const size_t expected = data[0] | (size_t(data[1]) << 8);
  static const TRITONSERVER_DataType kTypes[] = {
      TRITONSERVER_TYPE_BOOL,  TRITONSERVER_TYPE_UINT8, TRITONSERVER_TYPE_UINT16,
      TRITONSERVER_TYPE_UINT32, TRITONSERVER_TYPE_UINT64, TRITONSERVER_TYPE_INT8,
      TRITONSERVER_TYPE_INT16, TRITONSERVER_TYPE_INT32, TRITONSERVER_TYPE_INT64,
      TRITONSERVER_TYPE_FP16,  TRITONSERVER_TYPE_FP32,  TRITONSERVER_TYPE_FP64,
      TRITONSERVER_TYPE_BYTES, TRITONSERVER_TYPE_BF16};
  const auto dtype = kTypes[data[2] % (sizeof(kTypes) / sizeof(kTypes[0]))];
  const char* buf = reinterpret_cast<const char*>(data + 3);
  const size_t buf_size = size - 3;

  std::vector<std::pair<const char*, const uint32_t>> str_list;
  Drop(tb::ValidateStringBuffer(buf, buf_size, expected, "INPUT0", &str_list));
  std::string out;
  Drop(tb::BufferAsTypedString(out, buf, buf_size, dtype));
  return 0;
}
