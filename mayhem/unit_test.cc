// Functional known-answer tests for libtritonbackend's helpers and the output responder, run against
// the in-process Triton API stub. Built with the project's normal flags (no sanitizers) by build.sh;
// mayhem/test.sh runs it and reports the counts.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mayhem/stub/fake_triton.h"
#include "triton/backend/backend_common.h"
#include "triton/backend/backend_input_collector.h"
#include "triton/backend/backend_output_responder.h"
#include "triton/core/tritonserver.h"

namespace tb = triton::backend;
using triton::common::TritonJson;

static int g_pass = 0, g_fail = 0;

static void
Check(bool ok, const char* name)
{
  printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  (ok ? g_pass : g_fail)++;
}

// true iff 'e' is an error; frees it
static bool
IsErr(TRITONSERVER_Error* e)
{
  if (e == nullptr) return false;
  TRITONSERVER_ErrorDelete(e);
  return true;
}

struct J : public TritonJson::Value {
  explicit J(const std::string& s)
  {
    TRITONSERVER_Error* e = Parse(s);
    if (e) TRITONSERVER_ErrorDelete(e);
  }
};

struct SplitResult {
  std::vector<mayhem::FakeResponse> resp;
};

// Run the responder over requests with the given batch sizes and a model output of 'out_batch' rows
// (one INT32 column) holding 10, 20, 30, ...
static SplitResult
Split(const std::vector<int64_t>& req_batches, int64_t out_batch)
{
  const size_t n = req_batches.size();
  std::vector<mayhem::FakeRequest> reqs(n);
  SplitResult r;
  r.resp.resize(n);
  std::vector<TRITONBACKEND_Request*> rp;
  std::vector<TRITONBACKEND_Response*> sp;
  for (size_t i = 0; i < n; i++) {
    reqs[i].input.shape[0] = req_batches[i];
    reqs[i].input.shape[1] = 1;
    rp.push_back(reinterpret_cast<TRITONBACKEND_Request*>(&reqs[i]));
    sp.push_back(reinterpret_cast<TRITONBACKEND_Response*>(&r.resp[i]));
  }
  std::vector<int32_t> tensor;
  for (int64_t i = 0; i < out_batch; i++) tensor.push_back(10 * (i + 1));
  std::vector<int64_t> shape = {out_batch, 1};
  tb::BackendOutputResponder responder(
      rp.data(), n, &sp, nullptr, true, false, nullptr);
  responder.ProcessTensor(
      mayhem::kOutputName, TRITONSERVER_TYPE_INT32, shape,
      reinterpret_cast<const char*>(tensor.data()), TRITONSERVER_MEMORY_CPU, 0);
  responder.Finalize();
  return r;
}

static int32_t
At(const mayhem::FakeResponse& r, size_t i)
{
  int32_t v = -1;
  if (r.data.size() >= (i + 1) * 4) memcpy(&v, r.data.data() + 4 * i, 4);
  return v;
}

int
main()
{
  // --- shapes and sizes
  {
    std::vector<int64_t> s = {2, 3, 4};
    Check(tb::GetElementCount(s) == 24, "GetElementCount {2,3,4} == 24");
    Check(tb::ShapeToString(s) == "[2,3,4]", "ShapeToString {2,3,4} == [2,3,4]");
    Check(tb::GetByteSize(TRITONSERVER_TYPE_INT32, {2, 3}) == 24, "GetByteSize INT32 {2,3} == 24");
    Check(tb::GetByteSize(TRITONSERVER_TYPE_FP64, {5}) == 40, "GetByteSize FP64 {5} == 40");
    int64_t cnt = 0;
    Check(!IsErr(tb::GetElementCount(s, &cnt)) && cnt == 24, "GetElementCount checked == 24");
    Check(IsErr(tb::GetElementCount({INT64_MAX, 2}, &cnt)), "GetElementCount overflow is an error");
    int64_t bytes = 0;
    Check(IsErr(tb::GetByteSize(TRITONSERVER_TYPE_INT64, {INT64_MAX / 4, 2}, &bytes)),
          "GetByteSize overflow is an error");
  }
  {
    J io("{\"shape\":[1,-1,7]}");
    std::vector<int64_t> shape;
    Check(!IsErr(tb::ParseShape(io, "shape", &shape)) && shape == std::vector<int64_t>({1, -1, 7}),
          "ParseShape reads [1,-1,7]");
    J bad("{\"shape\":[1,\"x\"]}");
    Check(IsErr(tb::ParseShape(bad, "shape", &shape)), "ParseShape rejects a string dim");
  }
  // --- value parsers
  {
    int64_t ll = 0;
    uint64_t ull = 0;
    bool b = false;
    int i = 0;
    double d = 0;
    Check(!IsErr(tb::ParseLongLongValue("-123", &ll)) && ll == -123, "ParseLongLongValue -123");
    Check(IsErr(tb::ParseLongLongValue("x12", &ll)), "ParseLongLongValue rejects x12");
    Check(!IsErr(tb::ParseUnsignedLongLongValue("18446744073709551615", &ull)) && ull == UINT64_MAX,
          "ParseUnsignedLongLongValue max");
    Check(!IsErr(tb::ParseBoolValue("true", &b)) && b, "ParseBoolValue true");
    Check(!IsErr(tb::ParseBoolValue("false", &b)) && !b, "ParseBoolValue false");
    Check(IsErr(tb::ParseBoolValue("maybe", &b)), "ParseBoolValue rejects maybe");
    Check(!IsErr(tb::ParseIntValue("42", &i)) && i == 42, "ParseIntValue 42");
    Check(IsErr(tb::ParseIntValue("abc", &i)), "ParseIntValue rejects abc");
    Check(!IsErr(tb::ParseDoubleValue("2.5", &d)) && d == 2.5, "ParseDoubleValue 2.5");
    Check(tb::ModelConfigDataTypeToTritonServerDataType("TYPE_FP32") == TRITONSERVER_TYPE_FP32,
          "TYPE_FP32 maps to FP32");
    Check(tb::ModelConfigDataTypeToTritonServerDataType("TYPE_STRING") == TRITONSERVER_TYPE_BYTES,
          "TYPE_STRING maps to BYTES");
  }
  {
    J params(
        "{\"n\":{\"string_value\":\"17\"},\"flag\":{\"string_value\":\"true\"},"
        "\"name\":{\"string_value\":\"abc\"}}");
    std::string sv;
    Check(!IsErr(tb::GetParameterValue(params, "name", &sv)) && sv == "abc", "GetParameterValue name");
    Check(IsErr(tb::GetParameterValue(params, "missing", &sv)), "GetParameterValue missing is an error");
    int n = 0;
    Check(!IsErr(tb::TryParseModelStringParameter(params, "n", &n, 1)) && n == 17, "int parameter n == 17");
    Check(!IsErr(tb::TryParseModelStringParameter(params, "other", &n, 5)) && n == 5, "absent parameter -> default");
    bool f = false;
    Check(!IsErr(tb::TryParseModelStringParameter(params, "flag", &f, false)) && f, "bool parameter flag");
  }
  Check(tb::JoinPath({"a", "b", "c"}) == "a/b/c", "JoinPath a/b/c");
  // --- batch input / output config
  {
    J cfg(
        "{\"batch_input\":[{\"kind\":\"BATCH_ELEMENT_COUNT\",\"target_name\":[\"cnt\"],"
        "\"data_type\":\"TYPE_INT32\",\"source_input\":[\"IN\"]}],"
        "\"batch_output\":[{\"kind\":\"BATCH_SCATTER_WITH_INPUT_SHAPE\",\"target_name\":[\"o\"],"
        "\"source_input\":[\"IN\"]}],"
        "\"max_batch_size\":8,\"output\":[{\"name\":\"o\",\"data_type\":\"TYPE_FP32\",\"dims\":[4]}]}");
    std::vector<tb::BatchInput> bi;
    Check(!IsErr(tb::BatchInput::ParseFromModelConfig(cfg, &bi)) && bi.size() == 1 &&
              bi[0].TargetNames()[0] == "cnt" && bi[0].DataType() == TRITONSERVER_TYPE_INT32 &&
              bi[0].BatchInputKind() == tb::BatchInput::Kind::BATCH_ELEMENT_COUNT,
          "BatchInput parses kind/target/type");
    std::vector<tb::BatchOutput> bo;
    Check(!IsErr(tb::BatchOutput::ParseFromModelConfig(cfg, &bo)) && bo.size() == 1 &&
              bo[0].TargetNames()[0] == "o" && bo[0].DataType() == TRITONSERVER_TYPE_FP32 &&
              bo[0].OutputShape() == std::vector<int64_t>({-1, 4}),
          "BatchOutput parses target, FP32, shape [-1,4]");
    J badcfg("{\"batch_input\":[{\"kind\":\"NOPE\"}]}");
    Check(IsErr(tb::BatchInput::ParseFromModelConfig(badcfg, &bi)), "BatchInput rejects an unknown kind");
  }
  // --- sequence control
  {
    J sb(
        "{\"control_input\":[{\"name\":\"START\",\"control\":[{\"kind\":\"CONTROL_SEQUENCE_START\","
        "\"int32_false_true\":[0,1]}]}]}");
    std::string name, dt;
    float f0 = 0, f1 = 0;
    int32_t i0 = -1, i1 = -1;
    bool b0 = false, b1 = false;
    Check(!IsErr(tb::GetBooleanSequenceControlProperties(
              sb, "m", "CONTROL_SEQUENCE_START", true, &name, &dt, &f0, &f1, &i0, &i1, &b0, &b1)) &&
              name == "START" && i0 == 0 && i1 == 1,
          "sequence START control: tensor START, int32 {0,1}");
    Check(IsErr(tb::GetBooleanSequenceControlProperties(
              sb, "m", "CONTROL_SEQUENCE_END", true, &name, &dt, &f0, &f1, &i0, &i1, &b0, &b1)),
          "required but absent control is an error");
  }
  // --- string tensors: two elements, "ab" and "c"
  {
    const char buf[] = {2, 0, 0, 0, 'a', 'b', 1, 0, 0, 0, 'c'};
    std::vector<std::pair<const char*, const uint32_t>> l;
    Check(!IsErr(tb::ValidateStringBuffer(buf, sizeof(buf), 2, "IN", &l)) && l.size() == 2 &&
              l[0].second == 2 && l[1].second == 1 && l[1].first[0] == 'c',
          "ValidateStringBuffer finds elements ab, c");
    Check(IsErr(tb::ValidateStringBuffer(buf, sizeof(buf), 3, "IN", &l)),
          "ValidateStringBuffer wrong element count is an error");
    Check(IsErr(tb::ValidateStringBuffer(buf, sizeof(buf) - 1, 2, "IN", &l)),
          "ValidateStringBuffer truncated buffer is an error");
  }
  // --- output responder: split a batched tensor
  {
    SplitResult r = Split({1, 2}, 3);
    Check(r.resp[0].sent == false && At(r.resp[0], 0) == 10 && r.resp[0].data.size() == 4,
          "responder: request 0 gets row [10]");
    Check(At(r.resp[1], 0) == 20 && At(r.resp[1], 1) == 30 && r.resp[1].data.size() == 8,
          "responder: request 1 gets rows [20,30]");
    // upstream 0d7a4c5f3e: the model output has fewer rows than the requests need -> error response
    SplitResult s = Split({2, 2}, 3);
    Check(At(s.resp[0], 0) == 10 && At(s.resp[0], 1) == 20 && !s.resp[0].failed,
          "responder: short output, request 0 still served");
    Check(s.resp[1].failed && s.resp[1].data.empty(),
          "responder: short output, request 1 gets an error and no data");
  }

  // --- input collector: gather INPUT0 of two requests (1 row and 2 rows of one INT32) into one buffer
  {
    mayhem::FakeRequest reqs[2];
    int32_t vals[2][2] = {{7, 0}, {8, 9}};
    const int64_t rows[2] = {1, 2};
    for (int i = 0; i < 2; i++) {
      reqs[i].input.shape[0] = rows[i];
      reqs[i].input.shape[1] = 1;
      reqs[i].input.byte_size = rows[i] * 4;
      reqs[i].input.data.assign(reinterpret_cast<char*>(vals[i]), reinterpret_cast<char*>(vals[i]) + rows[i] * 4);
      reqs[i].input.chunks.emplace_back(reqs[i].input.data.data(), rows[i] * 4);
    }
    std::vector<TRITONBACKEND_Request*> rp = {reinterpret_cast<TRITONBACKEND_Request*>(&reqs[0]),
                                              reinterpret_cast<TRITONBACKEND_Request*>(&reqs[1])};
    mayhem::FakeResponse resp[2];
    std::vector<TRITONBACKEND_Response*> sp = {reinterpret_cast<TRITONBACKEND_Response*>(&resp[0]),
                                               reinterpret_cast<TRITONBACKEND_Response*>(&resp[1])};
    tb::BackendInputCollector col(rp.data(), 2, &sp, nullptr, false, nullptr);
    int32_t out[3] = {0, 0, 0};
    col.ProcessTensor(mayhem::kInputName, reinterpret_cast<char*>(out), sizeof(out), TRITONSERVER_MEMORY_CPU, 0);
    col.Finalize();
    Check(out[0] == 7 && out[1] == 8 && out[2] == 9 && !resp[0].failed && !resp[1].failed,
          "collector concatenates requests: [7],[8,9] -> 7,8,9");
    int32_t small[2] = {0, 0};
    mayhem::FakeResponse r2[2];
    std::vector<TRITONBACKEND_Response*> sp2 = {reinterpret_cast<TRITONBACKEND_Response*>(&r2[0]),
                                                reinterpret_cast<TRITONBACKEND_Response*>(&r2[1])};
    tb::BackendInputCollector col2(rp.data(), 2, &sp2, nullptr, false, nullptr);
    col2.ProcessTensor(mayhem::kInputName, reinterpret_cast<char*>(small), sizeof(small), TRITONSERVER_MEMORY_CPU, 0);
    col2.Finalize();
    Check(small[0] == 7 && r2[1].failed, "collector: a too-small buffer fails the request that does not fit");
  }

  printf("TOTAL %d PASSED %d FAILED %d\n", g_pass + g_fail, g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
