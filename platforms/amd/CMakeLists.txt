cmake_minimum_required(VERSION 3.24)
project(tenon_amd_platform LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

if(NOT DEFINED pybind11_DIR)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE _pybind11_cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pybind11_res
  )
  if(_pybind11_res EQUAL 0 AND EXISTS "${_pybind11_cmake_dir}")
    set(pybind11_DIR "${_pybind11_cmake_dir}" CACHE PATH "pybind11 CMake config directory")
  endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

set(_rocm_default "/opt/rocm")
if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
  set(_rocm_default "$ENV{ROCM_PATH}")
endif()
set(ROCM_PATH "${_rocm_default}" CACHE PATH "ROCm root directory")
find_program(TENON_HIPCC NAMES hipcc HINTS "${ROCM_PATH}/bin" REQUIRED)
find_path(HIP_INCLUDE_DIR hip/hip_runtime.h
  HINTS "${ROCM_PATH}/include" /opt/rocm/include
  REQUIRED
)
find_library(AMDHIP64_LIB
  NAMES amdhip64
  HINTS "${ROCM_PATH}/lib" /opt/rocm/lib
  REQUIRED
)

add_subdirectory(compiler)

add_library(tenon_amd_runtime STATIC
  runtime/hip_runtime.cpp
)
target_include_directories(tenon_amd_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${HIP_INCLUDE_DIR}
)
target_compile_definitions(tenon_amd_runtime PRIVATE
  __HIP_PLATFORM_AMD__=1 "TENON_HIPCC=\"${TENON_HIPCC}\""
)
target_compile_options(tenon_amd_runtime PRIVATE -O3 -Wall -Wextra)
target_link_libraries(tenon_amd_runtime PUBLIC
  ${AMDHIP64_LIB}
  Threads::Threads
)

pybind11_add_module(_C MODULE runtime/bindings/tenon_amd_module.cpp)
target_include_directories(_C PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/compiler/include
  ${HIP_INCLUDE_DIR}
)
target_compile_definitions(_C PRIVATE __HIP_PLATFORM_AMD__=1)
target_compile_options(_C PRIVATE -O3 -Wall -Wextra)
target_link_libraries(_C PRIVATE
  tenon_amd_runtime
  TenonAmdPipeline
  ${AMDHIP64_LIB}
  Threads::Threads
)

set(_TENON_C_BUILD_RPATH "${CMAKE_BINARY_DIR};${ROCM_PATH}/lib")
set(_TENON_C_INSTALL_RPATH "$ORIGIN;${ROCM_PATH}/lib")
if(TENON_AMD_HAS_MLIR AND TENON_AMD_LLVM_LIBRARY_DIR)
  set(_TENON_C_BUILD_RPATH "${_TENON_C_BUILD_RPATH};${TENON_AMD_LLVM_LIBRARY_DIR}")
  set(_TENON_C_INSTALL_RPATH "${_TENON_C_INSTALL_RPATH};${TENON_AMD_LLVM_LIBRARY_DIR}")
endif()
set_target_properties(_C PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/amd_triton"
  BUILD_RPATH "${_TENON_C_BUILD_RPATH}"
  INSTALL_RPATH "${_TENON_C_INSTALL_RPATH}"
)
