// BackendInputCollector: gathering one input tensor from several requests into a single buffer, and
// deriving batch inputs (BatchInputShape / ProcessBatchInput) from the requests' shapes. The Triton
// server API underneath is the in-process stub in mayhem/stub.
//
// Input: byte 0 = mode (0: ProcessTensor into a caller buffer; 1..6: batch input of kind 0..5);
// byte 1 = request count (1..6); byte 2 = inner dim (0..7); byte 3 = int8 delta added to the exact
// output buffer size (negative = a buffer that is too small); then per request: batch size (1..4) and
// a buffer-chunking selector; the remainder is the tensor payload.
#include <algorithm>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mayhem/stub/fake_triton.h"
#include "triton/backend/backend_common.h"
#include "triton/backend/backend_input_collector.h"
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
  if (size < 4) {
    return -1;
  }
  const unsigned mode = data[0] % 7;
  const size_t nreq = 1 + (data[1] % 6);
  const int64_t inner = data[2] & 7;
  const int delta = static_cast<int8_t>(data[3]);
  size_t pos = 4;
  if (size < pos + 2 * nreq) {
    return -1;
  }
  const size_t payload_pos = pos + 2 * nreq;

  // Requests: INT32 [batch, inner]; the server guarantees the input's buffers add up to its byte size,
  // so the (fuzzed) chunking only decides how that fixed amount is split across buffers.
  std::vector<mayhem::FakeRequest> reqs(nreq);
  size_t total = 0, payload_off = payload_pos;
  for (size_t i = 0; i < nreq; i++) {
    auto& in = reqs[i].input;
    // The server rejects requests with a batch size below 1 before a backend sees them.
    const int64_t bs = 1 + data[pos] % 4;
    const unsigned sel = data[pos + 1];
    pos += 2;
    in.shape[0] = bs;
    in.shape[1] = inner;
    in.byte_size = size_t(bs) * inner * sizeof(int32_t);
    in.data.assign(std::max<uint64_t>(in.byte_size, 1), 0);
    for (size_t b = 0; b < in.byte_size; b++, payload_off++) {
      in.data[b] = payload_off < size ? data[payload_off] : 0;
    }
    const size_t nchunks = 1 + (sel % 3);
    size_t done = 0;
    for (size_t c = 0; c < nchunks && done < in.byte_size; c++) {
      size_t len = (c + 1 == nchunks) ? in.byte_size - done : in.byte_size / nchunks;
      if (len == 0) {
        continue;
      }
      in.chunks.emplace_back(in.data.data() + done, len);
      done += len;
    }
    total += in.byte_size;
  }

  std::vector<TRITONBACKEND_Request*> request_ptrs;
  std::vector<mayhem::FakeResponse> resp_store(nreq);
  std::vector<TRITONBACKEND_Response*> responses;
  for (size_t i = 0; i < nreq; i++) {
    request_ptrs.push_back(reinterpret_cast<TRITONBACKEND_Request*>(&reqs[i]));
    responses.push_back(reinterpret_cast<TRITONBACKEND_Response*>(&resp_store[i]));
  }

  tb::BackendInputCollector collector(
      request_ptrs.data(), nreq, &responses, nullptr /* memory_manager */,
      false /* pinned_enabled */, nullptr /* stream */);

  if (mode == 0) {
    const size_t buf_size = std::max<int64_t>(0, int64_t(total) + delta);
    std::vector<char> buffer(std::max<size_t>(buf_size, 1));
    collector.ProcessTensor(
        mayhem::kInputName, buffer.data(), buf_size, TRITONSERVER_MEMORY_CPU, 0);
  } else {
    static const char* kKinds[] = {
        "BATCH_ELEMENT_COUNT", "BATCH_ACCUMULATED_ELEMENT_COUNT",
        "BATCH_ACCUMULATED_ELEMENT_COUNT_WITH_ZERO", "BATCH_MAX_ELEMENT_COUNT_AS_SHAPE",
        "BATCH_ITEM_SHAPE", "BATCH_ITEM_SHAPE_FLATTEN"};
    const std::string cfg_text =
        std::string("{\"batch_input\":[{\"kind\":\"") + kKinds[mode - 1] +
        "\",\"target_name\":[\"batch\"],\"data_type\":\"TYPE_INT32\",\"source_input\":[\"" +
        mayhem::kInputName + "\"]}]}";
    TritonJson::Value cfg;
    Drop(cfg.Parse(cfg_text));
    std::vector<tb::BatchInput> batch_inputs;
    Drop(tb::BatchInput::ParseFromModelConfig(cfg, &batch_inputs));
    if (batch_inputs.size() != 1) {
      return 0;
    }
    std::vector<int64_t> shape;
    TRITONSERVER_Error* err = collector.BatchInputShape(batch_inputs[0], &shape);
    if (err != nullptr) {
      // The header: an error means the batch input cannot be formed and the caller aborts the batch.
      TRITONSERVER_ErrorDelete(err);
      return 0;
    }
    // The caller sizes the buffer from the shape (this is how backends use ProcessBatchInput), so it is
    // never smaller than the shape needs; the fuzzed delta can only make it larger.
    int64_t need = 0;
    err = tb::GetByteSize(TRITONSERVER_TYPE_INT32, shape, &need);
    if (err != nullptr) {
      TRITONSERVER_ErrorDelete(err);
      return 0;
    }
    const size_t buf_size = need + std::max(delta, 0);
    std::vector<char> buffer(std::max<size_t>(buf_size, 1));
    const char* dst = nullptr;
    size_t dst_size = 0;
    TRITONSERVER_MemoryType dst_type;
    int64_t dst_type_id;
    Drop(collector.ProcessBatchInput(
        batch_inputs[0], buffer.data(), buf_size, {{TRITONSERVER_MEMORY_CPU, 0}}, &dst,
        &dst_size, &dst_type, &dst_type_id));
  }
  collector.Finalize();
  return 0;
}
