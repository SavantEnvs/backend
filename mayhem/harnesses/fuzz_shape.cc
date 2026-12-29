// Shape / size arithmetic and shape parsing from JSON. Byte 0 picks the datatype, byte 1 the mode:
// even = the rest is a raw int64 dims array; odd = the rest is a JSON object whose "shape" member is
// parsed with ParseShape.
#include <cstddef>
#include <cstdint>
#include <cstring>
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
  if (size < 2) {
    return -1;
  }
  const auto dtype = static_cast<TRITONSERVER_DataType>(data[0] % 15);
  const bool json = (data[1] & 1) != 0;
  const uint8_t* rest = data + 2;
  const size_t rest_size = size - 2;

  std::vector<int64_t> shape;
  if (json) {
    TritonJson::Value io;
    TRITONSERVER_Error* err =
        io.Parse(reinterpret_cast<const char*>(rest), rest_size);
    if (err != nullptr) {
      TRITONSERVER_ErrorDelete(err);
      return -1;  // not JSON
    }
    if (tb::ParseShape(io, "shape", &shape) != nullptr) {
      return 0;
    }
  } else {
    shape.resize(rest_size / sizeof(int64_t));
    if (!shape.empty()) {
      memcpy(shape.data(), rest, shape.size() * sizeof(int64_t));
    }
  }

  (void)tb::ShapeToString(shape);
  (void)tb::GetElementCount(shape);
  (void)tb::GetByteSize(dtype, shape);
  int64_t cnt = 0, bytes = 0;
  Drop(tb::GetElementCount(shape, &cnt));
  Drop(tb::GetByteSize(dtype, shape, &bytes));
  return 0;
}
