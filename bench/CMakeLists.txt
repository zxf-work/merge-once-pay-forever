cmake_minimum_required(VERSION 3.18)
project(mergebench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(MB_NATIVE "compile with -march=native (Linux/x86 only by default)" ON)
# Diagnosis family D: phase timers compiled in (bench/cpp/phase.h). OFF = the default code path (no timer code at all).
option(MB_PHASES "compile the per-phase timers in (enable at run time with mergebench.phases_enable())" OFF)
# where the .so is installed (default bench/python/mergebench); e.g. -DMB_INSTALL_DIR=$PWD/bench/python_off/mergebench
set(MB_INSTALL_DIR "${CMAKE_SOURCE_DIR}/python/mergebench" CACHE PATH "install directory of _core*.so")

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core
  cpp/flatgraph.cpp
  cpp/ops.cpp
  cpp/hnsw_wrap.cpp
  cpp/bindings.cpp)
target_include_directories(_core PRIVATE cpp third_party)
target_compile_options(_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
if(MB_PHASES)
  target_compile_definitions(_core PRIVATE MB_PHASES=1)
  message(STATUS "mergebench: phase timers compiled in (MB_PHASES=ON)")
endif()

if(MB_NATIVE AND NOT APPLE)
  target_compile_options(_core PRIVATE -march=native)
endif()

# OpenMP is optional: without it everything runs single-threaded and omp_* calls are shims.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "mergebench: OpenMP found (${OpenMP_CXX_FLAGS})")
else()
  # still vectorise `#pragma omp simd` loops without a runtime
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-fopenmp-simd MB_HAS_OPENMP_SIMD)
  if(MB_HAS_OPENMP_SIMD)
    target_compile_options(_core PRIVATE -fopenmp-simd)
  endif()
  message(STATUS "mergebench: OpenMP NOT found; building single-threaded")
endif()

# Install the extension next to the Python package: bench/python/mergebench/_core*.so
install(TARGETS _core LIBRARY DESTINATION "${MB_INSTALL_DIR}")
