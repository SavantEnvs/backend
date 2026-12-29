// Model "parameters" extraction and string -> number/bool conversion. Byte 0 chooses the mode:
// even = run the string parsers on the rest of the input; odd = parse the rest as the "parameters"
// JSON object and look up every key it contains (as well as an absent one).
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
  const char* rest = reinterpret_cast<const char*>(data + 1);
  const size_t rest_size = size - 1;

  if ((data[0] & 1) == 0) {
    const std::string s(rest, rest_size);
    int64_t ll;
    uint64_t ull;
    bool b;
    int i;
    double d;
    Drop(tb::ParseLongLongValue(s, &ll));
    Drop(tb::ParseUnsignedLongLongValue(s, &ull));
    Drop(tb::ParseBoolValue(s, &b));
    Drop(tb::ParseIntValue(s, &i));
    Drop(tb::ParseDoubleValue(s, &d));
    (void)tb::ModelConfigDataTypeToTritonServerDataType(s);
    return 0;
  }

  TritonJson::Value params;
  TRITONSERVER_Error* err = params.Parse(rest, rest_size);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return -1;  // not JSON
  }
  std::vector<std::string> keys;
  Drop(params.Members(&keys));
  keys.push_back("absent_key");
  for (const auto& key : keys) {
    std::string sv;
    Drop(tb::GetParameterValue(params, key, &sv));
    std::string s;
    int i;
    bool b;
    uint64_t u;
    Drop(tb::TryParseModelStringParameter(params, key, &s, "default"));
    Drop(tb::TryParseModelStringParameter(params, key, &i, 7));
    Drop(tb::TryParseModelStringParameter(params, key, &b, true));
    Drop(tb::TryParseModelStringParameter(params, key, &u, uint64_t(9)));
  }
  return 0;
}
