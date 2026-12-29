// BackendOutputResponder::ProcessTensor: splitting one batched output tensor into per-request responses.
// This is the code upstream commit 0d7a4c5f3e ("Validate the batch size before trying to override it")
// changed. The Triton server API underneath is the in-process stub in mayhem/stub.
//
// Input: byte 0 = first_dim_batching (bit 0) + datatype select (bits 1..); byte 1 = request count
// (1..8); byte 2 = inner dim of the output tensor (0..15); bytes 3.. = int16 per request: its batch
// size; then one int16: the batch size the model output claims; the remainder fills the tensor.
#include <algorithm>
#include <cstring>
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

#include "mayhem/stub/fake_triton.h"
#include "triton/backend/backend_output_responder.h"

extern "C" int
LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
  if (size < 3) {
    return -1;
  }
  const bool first_dim_batching = (data[0] & 1) != 0;
  static const TRITONSERVER_DataType kTypes[] = {
      TRITONSERVER_TYPE_UINT8, TRITONSERVER_TYPE_INT32, TRITONSERVER_TYPE_FP32,
      TRITONSERVER_TYPE_INT64};
  const auto dtype = kTypes[(data[0] >> 1) & 3];
  // Without first-dimension batching the model output is the response of a single request, so only
  // batching models are given several requests.
  const size_t nreq = first_dim_batching ? 1 + (data[1] % 8) : 1;
  const int64_t inner = data[2] & 15;
  size_t pos = 3;
  if (size < pos + 2 * (nreq + 1)) {
    return -1;
  }

  std::vector<mayhem::FakeRequest> reqs(nreq);
  for (size_t i = 0; i < nreq; i++) {
    int16_t bs;
    memcpy(&bs, data + pos, 2);
    pos += 2;
    reqs[i].input.shape[0] = bs < 0 ? -bs : bs;  // request batch sizes are non-negative
    reqs[i].input.shape[1] = inner;
  }
  int16_t out_bs;
  memcpy(&out_bs, data + pos, 2);
  pos += 2;

  // The model output buffer holds exactly batchn_shape's worth of data (the backend's contract with
  // ProcessTensor); the fuzz bytes fill it.
  if (out_bs < 0) {
    return -1;  // a model output always has a concrete batch size
  }
  std::vector<int64_t> batchn_shape = {int64_t(out_bs), inner};
  const int64_t elems = int64_t(out_bs) * inner;
  const size_t buf_size = size_t(elems) * TRITONSERVER_DataTypeByteSize(dtype);
  std::vector<char> tensor(std::max<size_t>(buf_size, 1));  // a real buffer is never null
  if (size > pos && buf_size > 0) {
    memcpy(tensor.data(), data + pos, std::min(size - pos, buf_size));
  }

  std::vector<TRITONBACKEND_Request*> request_ptrs;
  std::vector<mayhem::FakeResponse> resp_store(nreq);
  std::vector<TRITONBACKEND_Response*> responses;
  for (size_t i = 0; i < nreq; i++) {
    request_ptrs.push_back(reinterpret_cast<TRITONBACKEND_Request*>(&reqs[i]));
    responses.push_back(reinterpret_cast<TRITONBACKEND_Response*>(&resp_store[i]));
  }

  tb::BackendOutputResponder responder(
      request_ptrs.data(), nreq, &responses, nullptr /* memory_manager */,
      first_dim_batching, false /* pinned_enabled */, nullptr /* stream */);
  responder.ProcessTensor(
      mayhem::kOutputName, dtype, batchn_shape, tensor.data(),
      TRITONSERVER_MEMORY_CPU, 0);
  responder.Finalize();
  return 0;
}
