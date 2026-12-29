#!/usr/bin/env bash
#
# mayhem/build.sh — builds libtritonbackend's helper sources (no CMake: upstream's CMake fetches
# triton common/core at configure time and needs the real server for the core API) together with the
# in-process Triton API stub, then the libFuzzer harnesses (+ standalone reproducers) and the
# functional unit test.
#
# Dependencies (offline; installed by mayhem/Dockerfile):
#   /opt/toolchains/deps/triton-common-*/src   triton-inference-server/common (TritonJson, AsyncWorkQueue)
#   /opt/toolchains/deps/triton-core-*/src     triton-inference-server/core   (API headers only)
#   rapidjson-dev (apt)                        header-only JSON used by TritonJson
set -euo pipefail

[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
: "${SRC:=/mayhem}"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS

cd "$SRC"
COMMON=/opt/toolchains/deps/triton-common/src
CORE=/opt/toolchains/deps/triton-core/src
for d in "$COMMON/include/triton/common/triton_json.h" "$CORE/include/triton/core/tritonbackend.h"; do
  [ -f "$d" ] || { echo "missing dependency $d" >&2; exit 1; }
done

OUT="$SRC/build/mayhem"
mkdir -p "$OUT/fuzz" "$OUT/normal"

INCS=(-I"$SRC" -I"$SRC/include" -I"$SRC/src" -I"$COMMON/include" -I"$CORE/include")
DEFS=(-DTRITON_ENABLE_STATS=1)
LIB_SRCS=("$SRC/src/backend_common.cc" "$SRC/src/backend_output_responder.cc"
          "$SRC/src/backend_input_collector.cc" "$SRC/src/backend_memory.cc"
          "$COMMON/src/async_work_queue.cc" "$COMMON/src/thread_pool.cc" "$COMMON/src/error.cc"
          "$SRC/mayhem/stub/triton_stub.cc")
HARNESSES=(fuzz_batch_config fuzz_sequence_control fuzz_model_params fuzz_string_tensor fuzz_shape fuzz_output_responder fuzz_input_collector)

compile() {  # compile <flags...> -- <src> <obj>
  local flags=() ; while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  local obj="$2"
  [ -f "$obj" ] && [ "$obj" -nt "$1" ] && [ -z "${FORCE_REBUILD:-}" ] && return 0
  $CXX -std=c++20 "${flags[@]}" "${DEFS[@]}" "${INCS[@]}" -c "$1" -o "$obj"
}
# UBSan checks relaxed for two benign patterns that would otherwise fire on nearly every input
# (everything else, and all of ASan, stays on and halting):
#  * pointer-overflow: rapidjson 1.1.0's internal::Stack does `stackTop_ += n` on a null stack_ before
#    its first allocation (rapidjson/internal/stack.h:117), reached by every TritonJson::Parse.
#  * alignment, on backend_common.cc only: ValidateStringBuffer/BufferAsTypedString read the uint32
#    length prefix of each BYTES element in place (backend_common.cc:1474), and those prefixes are
#    not 4-aligned after an odd-length element — benign on every supported CPU, and valid inputs hit it.
FUZZ_FLAGS=($SANITIZER_FLAGS $DEBUG_FLAGS -O1 -fno-sanitize=pointer-overflow -fsanitize=fuzzer-no-link)
# 1) sanitized project objects
pids=()
for s in "${LIB_SRCS[@]}"; do
  extra=(); [ "$(basename "$s")" = backend_common.cc ] && extra=(-fno-sanitize=alignment)
  ( compile "${FUZZ_FLAGS[@]}" "${extra[@]}" -- "$s" "$OUT/fuzz/$(basename "${s%.cc}").o" ) &
  pids+=($!)
  while [ "$(jobs -r | wc -l)" -ge "$MAYHEM_JOBS" ]; do sleep 0.2; done
done
( compile "${FUZZ_FLAGS[@]}" -- "$SRC/mayhem/lsan_off.cc" "$OUT/fuzz/lsan_off.o" ) &
pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

# 2) harnesses: libFuzzer binary + standalone run-once reproducer
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$OUT/fuzz/standalone_main.o"
PROJ_OBJS=()
for s in "${LIB_SRCS[@]}"; do PROJ_OBJS+=("$OUT/fuzz/$(basename "${s%.cc}").o"); done
PROJ_OBJS+=("$OUT/fuzz/lsan_off.o")
for h in "${HARNESSES[@]}"; do
  $CXX -std=c++20 "${FUZZ_FLAGS[@]}" "${DEFS[@]}" "${INCS[@]}" -c "$SRC/mayhem/harnesses/$h.cc" -o "$OUT/fuzz/$h.o"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS $LIB_FUZZING_ENGINE "$OUT/fuzz/$h.o" "${PROJ_OBJS[@]}" -lpthread -o "$SRC/$h"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS "$OUT/fuzz/$h.o" "$OUT/fuzz/standalone_main.o" "${PROJ_OBJS[@]}" -lpthread -o "$SRC/$h-standalone"
done

# 3) the functional test, with the project's NORMAL flags (no sanitizers)
NORMAL_FLAGS=(-O1 $COVERAGE_FLAGS)
NORM_OBJS=()
for s in "${LIB_SRCS[@]}"; do
  o="$OUT/normal/$(basename "${s%.cc}").o"
  ( compile "${NORMAL_FLAGS[@]}" -- "$s" "$o" ) &
  NORM_OBJS+=("$o")
  while [ "$(jobs -r | wc -l)" -ge "$MAYHEM_JOBS" ]; do sleep 0.2; done
done
wait
$CXX -std=c++20 "${NORMAL_FLAGS[@]}" "${DEFS[@]}" "${INCS[@]}" "$SRC/mayhem/unit_test.cc" "${NORM_OBJS[@]}" \
  $COVERAGE_FLAGS -lpthread -o "$OUT/unit_test"
