cmake_minimum_required(VERSION 3.16)
project(llm_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LLM_NATIVE        "Compile with -march=native (AVX2/FMA/F16C paths are picked up from the compiler macros)" ON)
option(LLM_FORCE_SCALAR  "Disable all SIMD code paths (portable scalar build)" OFF)
option(LLM_SANITIZE      "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(LLM_BUILD_TESTS   "Build unit tests" ON)

find_package(Threads REQUIRED)

set(LLM_WARN_FLAGS -Wall -Wextra -Wno-unused-parameter)
set(LLM_OPT_FLAGS "")
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
  list(APPEND LLM_OPT_FLAGS -O3)
endif()
# Keep floating point strictly IEEE (no -ffast-math, no implicit FMA contraction) so that the
# scalar reference kernels and the SIMD kernels are comparable and results are reproducible.
list(APPEND LLM_OPT_FLAGS -ffp-contract=off -fno-math-errno)
if(LLM_NATIVE AND NOT LLM_FORCE_SCALAR)
  list(APPEND LLM_OPT_FLAGS -march=native)
endif()

set(LLM_SOURCES
  src/gguf.cpp
  src/unicode.cpp
  src/tokenizer.cpp
  src/quant.cpp
  src/kernels.cpp
  src/threadpool.cpp
  src/model.cpp
  src/engine.cpp
  src/sampler.cpp
  src/chat.cpp
)

add_library(llmcore STATIC ${LLM_SOURCES})
target_include_directories(llmcore PUBLIC include PRIVATE src)
target_compile_options(llmcore PRIVATE ${LLM_WARN_FLAGS} ${LLM_OPT_FLAGS})
target_link_libraries(llmcore PUBLIC Threads::Threads)
if(LLM_FORCE_SCALAR)
  target_compile_definitions(llmcore PUBLIC LLM_FORCE_SCALAR=1)
endif()
if(LLM_SANITIZE)
  target_compile_options(llmcore PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  target_link_options(llmcore PUBLIC -fsanitize=address,undefined)
endif()

add_executable(llm
  apps/llm.cpp
  apps/cmd_tokenize.cpp
  apps/cmd_generate.cpp
  apps/cmd_logits.cpp
  apps/cmd_info.cpp
  apps/cmd_bench.cpp
  apps/cmd_perplexity.cpp
)
target_link_libraries(llm PRIVATE llmcore)
target_include_directories(llm PRIVATE apps)
target_compile_options(llm PRIVATE ${LLM_WARN_FLAGS} ${LLM_OPT_FLAGS})

if(LLM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
