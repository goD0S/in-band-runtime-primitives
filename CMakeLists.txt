cmake_minimum_required(VERSION 3.20)
project(runtime_primitives_poc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LLAMA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/vendor/llama.cpp-b9460" CACHE PATH "llama.cpp b9460 source tree (headers only)")
set(LLAMA_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build/importlibs" CACHE PATH "directory with generated import libs")

if(NOT EXISTS "${LLAMA_SRC}/include/llama.h")
    message(FATAL_ERROR "llama headers not found at ${LLAMA_SRC}/include/llama.h")
endif()
foreach(lib llama ggml ggml-base)
    if(NOT EXISTS "${LLAMA_LIB_DIR}/${lib}.lib")
        message(FATAL_ERROR "missing ${LLAMA_LIB_DIR}/${lib}.lib - run scripts/build.ps1")
    endif()
endforeach()

add_library(rtp_core STATIC src/rtp_core.cpp)
target_include_directories(rtp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(MSVC)
    target_compile_options(rtp_core PRIVATE /utf-8 /W3)
endif()

add_executable(rtp_tests tests/test_core.cpp)
target_link_libraries(rtp_tests PRIVATE rtp_core)

add_executable(rtp_cli src/main.cpp src/model_runner.cpp)
target_include_directories(rtp_cli PRIVATE
    "${LLAMA_SRC}/include"
    "${LLAMA_SRC}/ggml/include")
target_link_libraries(rtp_cli PRIVATE
    rtp_core
    "${LLAMA_LIB_DIR}/llama.lib"
    "${LLAMA_LIB_DIR}/ggml.lib"
    "${LLAMA_LIB_DIR}/ggml-base.lib")
if(MSVC)
    target_compile_options(rtp_cli PRIVATE /utf-8 /W3 /EHsc)
    target_compile_definitions(rtp_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

add_executable(rtp_policy_pilot tests/policy_pilot.cpp src/model_runner.cpp)
target_include_directories(rtp_policy_pilot PRIVATE
    "${LLAMA_SRC}/include"
    "${LLAMA_SRC}/ggml/include")
target_link_libraries(rtp_policy_pilot PRIVATE
    rtp_core
    "${LLAMA_LIB_DIR}/llama.lib"
    "${LLAMA_LIB_DIR}/ggml.lib"
    "${LLAMA_LIB_DIR}/ggml-base.lib")
if(MSVC)
    target_compile_options(rtp_policy_pilot PRIVATE /utf-8 /W3 /EHsc)
    target_compile_definitions(rtp_policy_pilot PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

foreach(target IN ITEMS rtp_transport rtp_timing)
    string(REPLACE "rtp_" "research_" source "${target}")
    add_executable(${target} tests/${source}.cpp src/model_runner.cpp)
    target_include_directories(${target} PRIVATE "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include")
    target_link_libraries(${target} PRIVATE rtp_core
        "${LLAMA_LIB_DIR}/llama.lib" "${LLAMA_LIB_DIR}/ggml.lib" "${LLAMA_LIB_DIR}/ggml-base.lib")
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8 /W3 /EHsc)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
endforeach()
