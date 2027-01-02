cmake_minimum_required(VERSION 3.28)
project(qwen38_engine LANGUAGES CXX CUDA)

# sm_120a: arch-specific features (block-scaled FP4 MMA) are only available on the "a" target. "-real": machine code
# only. The PTX would be of no use, as code for an "a" target runs on no other architecture.
set(CMAKE_CUDA_ARCHITECTURES 120a-real)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# The strongest compression of the device code. With no PTX and no line table it takes about a sixth of the space.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --compress-mode=size")
option(QJET_LINEINFO "Source lines in the device code, for profilers and cuobjdump (the machine code is the same)" OFF)
if(QJET_LINEINFO)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()
if(MSVC)
  # CCCL needs the conforming preprocessor; the CUDA headers are UTF-8 (cl defaults to the ANSI code page).
  set(Q27_MSVC_FLAGS /utf-8 /Zc:preprocessor /Zc:__cplusplus /D_CRT_SECURE_NO_WARNINGS)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${Q27_MSVC_FLAGS}>")
  string(REPLACE ";" "," Q27_MSVC_FLAGS_CSV "${Q27_MSVC_FLAGS}")
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${Q27_MSVC_FLAGS_CSV}>")
  # The C ABI in capi.cc carries no export annotations; export every function.
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
  # Hybrid CRT: the C++ runtime (vcruntime, msvcp) linked statically and the Universal CRT from the system's
  # ucrtbase.dll, so the libraries need no VC++ redistributable and share the heap and the environment with Python and
  # each other (a static UCRT would keep its own copy of the environment, blind to os.environ set after the load).
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  set(Q27_UCRT "ucrt$<$<CONFIG:Debug>:d>.lib")
endif()

find_package(CUDAToolkit REQUIRED)

set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)  # (libqjet_common.so is found beside the model's library, wherever they are copied)

# Phase M: the code shared by every model (src/common) is a library of its own, libqjet_common.so / qjet_common.dll;
# each model (architecture) is a shared library with a C ABI (src/models/<model>) that loads it from its own directory.
# The Python frontend picks the model's library by the checkpoint's config.json model_type (engine/python/q27lib.py),
# and the kernel tests load it too (ctypes). The shared kernels that take a model type as a template argument are
# headers (src/common/*.cuh), instantiated by each model's library. Include paths keep the layers apart: common sees
# only common; a model sees common and itself.
# Only functions may cross the boundary: MSVC does not export variables without annotations, so the state of the C ABI
# (the last error) is in capi.cc, which each model's library compiles.
function(qjet_link_options target)
  # Undefined symbols fail the link (as with MSVC): common/capi.cc refers to every required function of engine_api.h.
  if(NOT MSVC)
    target_link_options(${target} PRIVATE "LINKER:--no-undefined")
  else()
    target_link_options(${target} PRIVATE "/NODEFAULTLIB:lib${Q27_UCRT}" "/DEFAULTLIB:${Q27_UCRT}")
  endif()
endfunction()

add_library(qjet_common SHARED
  src/common/common.cc
  src/common/json.cc
  src/common/file_io.cc
  src/common/safetensors.cc
  src/common/gguf_file.cc
  src/common/basalt.cc
  src/common/prefetch.cc
  src/common/row_reader.cc
  src/common/disk_cache.cc
  src/common/memory.cc
  src/common/kernels.cu
  src/common/gemm_mma.cu
  src/common/skinny.cu
  src/common/skinny_a4x2.cu
  src/common/gguf.cu
  src/common/gguf_skinny.cu
  src/common/gguf_stream_a.cu
  src/common/gguf_stream_b.cu
  src/common/gguf_moe.cu
  src/common/gguf_fp4.cu
  src/common/gguf_tile.cu
  src/common/head_screen.cu
  src/common/gguf_i8b.cu
  src/common/lora.cc
  src/common/lora.cu
  src/common/sampling.cu
  src/common/video_mp4.cc
  src/common/video_mkv.cc
  src/third_party/libwebm/mkvparser/mkvparser.cc
  src/common/video_nvdec.cu
  src/common/vision.cu
  src/common/mmproj.cc
)
target_include_directories(qjet_common PRIVATE src/common src/third_party src/third_party/libwebm)
target_link_libraries(qjet_common PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
qjet_link_options(qjet_common)

# qjet_add_model(<target> <output name> <model directory> <sources...>): a model's library.
function(qjet_add_model target output dir)
  add_library(${target} SHARED ${ARGN} src/common/capi.cc)
  set_target_properties(${target} PROPERTIES OUTPUT_NAME ${output})
  target_include_directories(${target} PRIVATE src/models/${dir} src/common src/drafter)
  target_include_directories(${target} PRIVATE src/third_party)
  target_link_libraries(${target} PRIVATE qjet_common CUDA::cudart ${CMAKE_DL_LIBS})
  qjet_link_options(${target})
endfunction()

# Qwen3.8-27B (config.json model_type qwen3_5): libq27.so / q27.dll.
qjet_add_model(q27 q27 qwen38_27b
  src/models/qwen38_27b/weights.cc
  src/models/qwen38_27b/norm.cu
  src/models/qwen38_27b/gdn.cu
  src/models/qwen38_27b/attention.cu
  src/drafter/draft.cu  # (with the dimensions of the model's draft_dims.h)
  src/drafter/draft_head.cu
  src/drafter/draft.cc
  src/models/qwen38_27b/model.cc
  src/models/qwen38_27b/capi.cc
)

# Muse Glimmer 1.5 30B (config.json model_type muse_glimmer): libglimmer.so / glimmer.dll.
# (Before the other two, so that its drafter, one of the longest files, does not compile alone at the end of the build.)
qjet_add_model(glimmer glimmer glimmer
  src/models/glimmer/ops.cu
  src/models/glimmer/norm.cu
  src/models/glimmer/weights.cc
  src/models/glimmer/gguf.cc
  src/models/glimmer/model.cc
  src/models/glimmer/seqs.cc
  src/models/glimmer/spec.cc
  src/models/glimmer/lanes.cc
  src/models/glimmer/capi.cc
  src/models/glimmer/vision.cu
  src/models/glimmer/vision.cc
  src/drafter/draft.cu  # (with the dimensions of the model's draft_dims.h)
  src/drafter/draft_head.cu
  src/drafter/draft.cc
)

# Qwen4 (GGUF architecture qwen4exp; config.json model_type qwen4_moe): libqwen4.so / qwen4.dll.
qjet_add_model(qwen4 qwen4 qwen4
  src/models/qwen4/ops.cu
  src/models/qwen4/hc.cu
  src/models/qwen4/bulk.cu
  src/models/qwen4/gdn.cu
  src/models/qwen4/model.cc
  src/models/qwen4/weights.cc
  src/models/qwen4/experts.cc
  src/models/qwen4/memory.cc
  src/models/qwen4/kv.cc
  src/models/qwen4/forward.cc
  src/models/qwen4/verify.cc
  src/models/qwen4/mtp.cc
  src/models/qwen4/dflash.cc
  src/models/qwen4/spec.cc
  src/models/qwen4/seqs.cc
  src/models/qwen4/lanes.cc
  src/models/qwen4/vision.cc
  src/models/qwen4/ple_io.cc
  src/models/qwen4/basalt.cc
  src/models/qwen4/release.cc
  src/models/qwen4/capi.cc
  src/drafter/draft.cu  # (with the dimensions of the model's draft_dims.h)
  src/drafter/draft_head.cu
  src/drafter/draft.cc
)

# NemoChonk Nano 95B A7B (GGUF architecture nemochonk; Mistral's params.json): libnemochonk.so / nemochonk.dll.
qjet_add_model(nemochonk nemochonk nemochonk
  src/models/nemochonk/mx.cu
  src/models/nemochonk/sift.cu
  src/models/nemochonk/ops.cu
  src/models/nemochonk/step.cu
  src/models/nemochonk/step_gg.cu
  src/models/nemochonk/gdn.cu
  src/models/nemochonk/vision.cu
  src/models/nemochonk/vision.cc
  src/models/nemochonk/weights.cc
  src/models/nemochonk/lookup.cc
  src/models/nemochonk/model.cc
  src/models/nemochonk/experts.cc
  src/models/nemochonk/cpu_experts.cc
  src/models/nemochonk/cpu_gguf.cc src/models/nemochonk/column_copies.cc
  src/models/nemochonk/expert_tier.cc
  src/models/nemochonk/seqs.cc
  src/models/nemochonk/spec.cc
  src/models/nemochonk/dflash.cc
  src/drafter/draft.cu  # (with the dimensions of the model's draft_dims.h)
  src/drafter/draft_head.cu
  src/drafter/draft.cc
  src/models/nemochonk/capi.cc
)
