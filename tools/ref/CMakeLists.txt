# Standalone build of the llama.cpp reference harness (not part of the engine's top-level build).
#   cmake -S tools/ref -B tools/ref/build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C tools/ref/build
# Links the llama.cpp build produced by scripts/setup_assets.sh (shared libllama/libggml in build/bin).
cmake_minimum_required(VERSION 3.16)
project(llama_ref CXX)

if(DEFINED ENV{LLM_ASSETS})
  set(_assets "$ENV{LLM_ASSETS}")
else()
  set(_assets "/tmp/llm-assets")
endif()
set(LLAMA_CPP_DIR "${_assets}/llama.cpp" CACHE PATH "llama.cpp checkout (v1.1.1) that has been built into build/")
set(LLAMA_CPP_BUILD "${LLAMA_CPP_DIR}/build" CACHE PATH "llama.cpp build directory")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_library(LLAMA_LIB NAMES llama PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB NAMES ggml PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB NAMES ggml-base PATHS "${LLAMA_CPP_BUILD}/bin" NO_DEFAULT_PATH REQUIRED)

add_executable(llama_ref llama_ref.cpp)
target_include_directories(llama_ref PRIVATE "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include")
target_link_libraries(llama_ref PRIVATE ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
set_target_properties(llama_ref PROPERTIES BUILD_RPATH "${LLAMA_CPP_BUILD}/bin" INSTALL_RPATH "${LLAMA_CPP_BUILD}/bin")
target_compile_options(llama_ref PRIVATE -O2 -Wall -Wextra)
