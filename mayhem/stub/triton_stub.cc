// A minimal in-process stand-in for the Triton core C API (libtritonserver / the backend API that the
// server provides to a backend). libtritonbackend is a library that links against that API; it is not
// built in this repo, so the harnesses supply just enough of it. Error objects, data type tables and the
// request/response/output objects used by BackendOutputResponder are real (they behave as the server's
// do); every other entry point is unreachable from the harnesses and reports an error.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "mayhem/stub/fake_triton.h"
#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"

struct TRITONSERVER_Error {
  TRITONSERVER_Error_Code code;
  std::string msg;
};

extern "C" {

TRITONSERVER_Error*
TRITONSERVER_ErrorNew(TRITONSERVER_Error_Code code, const char* msg)
{
  return new TRITONSERVER_Error{code, msg ? msg : ""};
}
void
TRITONSERVER_ErrorDelete(TRITONSERVER_Error* e)
{
  delete e;
}
TRITONSERVER_Error_Code
TRITONSERVER_ErrorCode(TRITONSERVER_Error* e)
{
  return e->code;
}
const char*
TRITONSERVER_ErrorMessage(TRITONSERVER_Error* e)
{
  return e->msg.c_str();
}
const char*
TRITONSERVER_ErrorCodeString(TRITONSERVER_Error* e)
{
  switch (e->code) {
    case TRITONSERVER_ERROR_UNKNOWN: return "Unknown";
    case TRITONSERVER_ERROR_INTERNAL: return "Internal";
    case TRITONSERVER_ERROR_NOT_FOUND: return "Not found";
    case TRITONSERVER_ERROR_INVALID_ARG: return "Invalid argument";
    case TRITONSERVER_ERROR_UNAVAILABLE: return "Unavailable";
    case TRITONSERVER_ERROR_UNSUPPORTED: return "Unsupported";
    case TRITONSERVER_ERROR_ALREADY_EXISTS: return "Already exists";
    default: return "<invalid code>";
  }
}

const char*
TRITONSERVER_DataTypeString(TRITONSERVER_DataType t)
{
  switch (t) {
    case TRITONSERVER_TYPE_BOOL: return "BOOL";
    case TRITONSERVER_TYPE_UINT8: return "UINT8";
    case TRITONSERVER_TYPE_UINT16: return "UINT16";
    case TRITONSERVER_TYPE_UINT32: return "UINT32";
    case TRITONSERVER_TYPE_UINT64: return "UINT64";
    case TRITONSERVER_TYPE_INT8: return "INT8";
    case TRITONSERVER_TYPE_INT16: return "INT16";
    case TRITONSERVER_TYPE_INT32: return "INT32";
    case TRITONSERVER_TYPE_INT64: return "INT64";
    case TRITONSERVER_TYPE_FP16: return "FP16";
    case TRITONSERVER_TYPE_FP32: return "FP32";
    case TRITONSERVER_TYPE_FP64: return "FP64";
    case TRITONSERVER_TYPE_BYTES: return "BYTES";
    case TRITONSERVER_TYPE_BF16: return "BF16";
    default: return "<invalid>";
  }
}

uint32_t
TRITONSERVER_DataTypeByteSize(TRITONSERVER_DataType t)
{
  switch (t) {
    case TRITONSERVER_TYPE_BOOL:
    case TRITONSERVER_TYPE_UINT8:
    case TRITONSERVER_TYPE_INT8: return 1;
    case TRITONSERVER_TYPE_UINT16:
    case TRITONSERVER_TYPE_INT16:
    case TRITONSERVER_TYPE_FP16:
    case TRITONSERVER_TYPE_BF16: return 2;
    case TRITONSERVER_TYPE_UINT32:
    case TRITONSERVER_TYPE_INT32:
    case TRITONSERVER_TYPE_FP32: return 4;
    case TRITONSERVER_TYPE_UINT64:
    case TRITONSERVER_TYPE_INT64:
    case TRITONSERVER_TYPE_FP64: return 8;
    default: return 0;  // BYTES and INVALID have no fixed size
  }
}

const char*
TRITONSERVER_MemoryTypeString(TRITONSERVER_MemoryType m)
{
  switch (m) {
    case TRITONSERVER_MEMORY_CPU: return "CPU";
    case TRITONSERVER_MEMORY_CPU_PINNED: return "CPU_PINNED";
    case TRITONSERVER_MEMORY_GPU: return "GPU";
    default: return "<invalid>";
  }
}

TRITONSERVER_Error*
TRITONSERVER_LogMessage(TRITONSERVER_LogLevel, const char*, const int, const char*)
{
  return nullptr;
}

static TRITONSERVER_Error*
Unreachable(const char* what)
{
  return TRITONSERVER_ErrorNew(
      TRITONSERVER_ERROR_UNSUPPORTED,
      (std::string(what) + " is not provided by the harness stub").c_str());
}

TRITONSERVER_Error*
TRITONSERVER_MessageDelete(TRITONSERVER_Message*)
{
  return nullptr;
}
TRITONSERVER_Error*
TRITONSERVER_MessageNewFromSerializedJson(TRITONSERVER_Message**, const char*, size_t)
{
  return Unreachable("TRITONSERVER_MessageNewFromSerializedJson");
}
TRITONSERVER_Error*
TRITONSERVER_MessageSerializeToJson(TRITONSERVER_Message*, const char**, size_t*)
{
  return Unreachable("TRITONSERVER_MessageSerializeToJson");
}

// ---- Request / response / output, backed by the fake_triton.h structures ----

TRITONSERVER_Error*
TRITONBACKEND_RequestInputByIndex(
    TRITONBACKEND_Request* request, const uint32_t index, TRITONBACKEND_Input** input)
{
  auto r = reinterpret_cast<mayhem::FakeRequest*>(request);
  if (index != 0) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_NOT_FOUND, "no such input");
  }
  *input = reinterpret_cast<TRITONBACKEND_Input*>(&r->input);
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_InputProperties(
    TRITONBACKEND_Input* input, const char** name, TRITONSERVER_DataType* datatype,
    const int64_t** shape, uint32_t* dims_count, uint64_t* byte_size,
    uint32_t* buffer_count)
{
  auto i = reinterpret_cast<mayhem::FakeInput*>(input);
  if (name) *name = "INPUT0";
  if (datatype) *datatype = TRITONSERVER_TYPE_INT32;
  if (shape) *shape = i->shape;
  if (dims_count) *dims_count = 2;
  if (byte_size) *byte_size = i->byte_size;
  if (buffer_count) *buffer_count = i->chunks.size();
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_RequestId(TRITONBACKEND_Request*, const char** id)
{
  *id = "";
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_RequestOutputCount(TRITONBACKEND_Request*, uint32_t* count)
{
  *count = 1;
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_RequestOutputName(TRITONBACKEND_Request*, const uint32_t, const char** name)
{
  *name = mayhem::kOutputName;
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_ResponseOutput(
    TRITONBACKEND_Response* response, TRITONBACKEND_Output** output, const char*,
    const TRITONSERVER_DataType, const int64_t*, const uint32_t)
{
  auto r = reinterpret_cast<mayhem::FakeResponse*>(response);
  *output = reinterpret_cast<TRITONBACKEND_Output*>(r);
  return nullptr;
}

// Like the server, hand out a buffer of exactly the requested size, in CPU memory.
TRITONSERVER_Error*
TRITONBACKEND_OutputBuffer(
    TRITONBACKEND_Output* output, void** buffer, const uint64_t buffer_byte_size,
    TRITONSERVER_MemoryType* memory_type, int64_t* memory_type_id)
{
  auto r = reinterpret_cast<mayhem::FakeResponse*>(output);
  r->data.assign(buffer_byte_size ? buffer_byte_size : 1, 0);  // never a null buffer
  *buffer = r->data.data();
  *memory_type = TRITONSERVER_MEMORY_CPU;
  *memory_type_id = 0;
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_ResponseSend(
    TRITONBACKEND_Response* response, const uint32_t, TRITONSERVER_Error* error)
{
  auto r = reinterpret_cast<mayhem::FakeResponse*>(response);
  r->sent = true;
  // The caller keeps ownership of 'error' (RESPOND_AND_SET_NULL_IF_ERROR deletes it afterwards).
  r->failed = (error != nullptr);
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_RequestInput(
    TRITONBACKEND_Request* request, const char* name, TRITONBACKEND_Input** input)
{
  auto r = reinterpret_cast<mayhem::FakeRequest*>(request);
  if (strcmp(name, mayhem::kInputName) != 0) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_NOT_FOUND, "no such input");
  }
  *input = reinterpret_cast<TRITONBACKEND_Input*>(&r->input);
  return nullptr;
}

TRITONSERVER_Error*
TRITONBACKEND_InputPropertiesForHostPolicy(
    TRITONBACKEND_Input* input, const char*, const char** name,
    TRITONSERVER_DataType* datatype, const int64_t** shape, uint32_t* dims_count,
    uint64_t* byte_size, uint32_t* buffer_count)
{
  return TRITONBACKEND_InputProperties(
      input, name, datatype, shape, dims_count, byte_size, buffer_count);
}

TRITONSERVER_Error*
TRITONBACKEND_InputBufferForHostPolicy(
    TRITONBACKEND_Input* input, const char*, const uint32_t index, const void** buffer,
    uint64_t* buffer_byte_size, TRITONSERVER_MemoryType* memory_type,
    int64_t* memory_type_id)
{
  auto i = reinterpret_cast<mayhem::FakeInput*>(input);
  if (index >= i->chunks.size()) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, "buffer index out of range");
  }
  *buffer = i->chunks[index].first;
  *buffer_byte_size = i->chunks[index].second;
  *memory_type = TRITONSERVER_MEMORY_CPU;
  *memory_type_id = 0;
  return nullptr;
}

// ---- Not reachable from the harnesses ----

TRITONSERVER_Error*
TRITONBACKEND_BackendMemoryManager(TRITONBACKEND_Backend*, TRITONBACKEND_MemoryManager**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_MemoryManagerAllocate(
    TRITONBACKEND_MemoryManager*, void**, const TRITONSERVER_MemoryType, const int64_t,
    const uint64_t)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_MemoryManagerFree(
    TRITONBACKEND_MemoryManager*, void*, const TRITONSERVER_MemoryType, const int64_t)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelBackend(TRITONBACKEND_Model*, TRITONBACKEND_Backend**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelConfig(TRITONBACKEND_Model*, const uint32_t, TRITONSERVER_Message**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceDeviceId(TRITONBACKEND_ModelInstance*, int32_t*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceHostPolicy(TRITONBACKEND_ModelInstance*, TRITONSERVER_Message**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceKind(TRITONBACKEND_ModelInstance*, TRITONSERVER_InstanceGroupKind*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelInstanceName(TRITONBACKEND_ModelInstance*, const char**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelName(TRITONBACKEND_Model*, const char**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelRepository(TRITONBACKEND_Model*, TRITONBACKEND_ArtifactType*, const char**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelServer(TRITONBACKEND_Model*, TRITONSERVER_Server**)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelSetConfig(TRITONBACKEND_Model*, const uint32_t, TRITONSERVER_Message*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ModelVersion(TRITONBACKEND_Model*, uint64_t*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_RequestRelease(TRITONBACKEND_Request*, uint32_t)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_ResponseNew(TRITONBACKEND_Response**, TRITONBACKEND_Request*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_StateBuffer(
    TRITONBACKEND_State*, void**, const uint64_t, TRITONSERVER_MemoryType*, int64_t*)
{
  return Unreachable(__func__);
}
TRITONSERVER_Error*
TRITONBACKEND_StateNew(
    TRITONBACKEND_State**, TRITONBACKEND_Request*, const char*, const TRITONSERVER_DataType,
    const int64_t*, const uint32_t)
{
  return Unreachable(__func__);
}

}  // extern "C"
