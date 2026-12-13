cmake_minimum_required(VERSION 3.24)
project(tenon_m1_mlir LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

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

get_filename_component(TENON_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TENON_M1_COMPILER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/compiler" CACHE PATH "Path to platforms/m1/compiler")
set(TENON_COMPILER_BUILD_DIR "${TENON_ROOT_DIR}/build" CACHE PATH "Path to tenon top-level MLIR build directory")
# Root builds use LLVM_DIR=<prefix>/lib/cmake/llvm. The pipeline also
# carries its LLVM build RPATH when the packages were auto-discovered.
set(_llvm_lib_dir "")
if(DEFINED ENV{LLVM_DIR} AND NOT "$ENV{LLVM_DIR}" STREQUAL "")
  get_filename_component(_llvm_lib_dir "$ENV{LLVM_DIR}/../.." ABSOLUTE)
endif()
set(TENON_LLVM_LIB_DIR "${_llvm_lib_dir}" CACHE PATH "Optional LLVM library directory")

set(_default_pipeline_lib "${TENON_COMPILER_BUILD_DIR}/libTenonM1Pipeline.dylib")
if(NOT EXISTS "${_default_pipeline_lib}" AND EXISTS "${TENON_COMPILER_BUILD_DIR}/platforms/m1/compiler/lib/Target/Metal/libTenonM1Pipeline.dylib")
  set(_default_pipeline_lib "${TENON_COMPILER_BUILD_DIR}/platforms/m1/compiler/lib/Target/Metal/libTenonM1Pipeline.dylib")
endif()
set(TENON_M1_PIPELINE_LIB "${_default_pipeline_lib}" CACHE FILEPATH "Path to libTenonM1Pipeline.dylib")

add_library(TenonM1Pipeline SHARED IMPORTED GLOBAL)
set_target_properties(TenonM1Pipeline PROPERTIES
  IMPORTED_LOCATION "${TENON_M1_PIPELINE_LIB}"
  INTERFACE_INCLUDE_DIRECTORIES "${TENON_M1_COMPILER_DIR}/include"
)

add_library(tenon_m1_runtime STATIC
  runtime/runtime/metal_runtime.mm
)
target_include_directories(tenon_m1_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime)
target_compile_options(tenon_m1_runtime PRIVATE -fobjc-arc -Wall -Wextra -Werror)
target_link_libraries(tenon_m1_runtime PUBLIC
  "-framework Metal"
  "-framework Foundation"
)
set_target_properties(tenon_m1_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

pybind11_add_module(_C MODULE runtime/bindings/tenon_m1_module.cpp)
target_include_directories(_C PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  ${TENON_M1_COMPILER_DIR}/include
)
target_compile_options(_C PRIVATE -Wall -Wextra -Werror)
target_link_libraries(_C PRIVATE
  tenon_m1_runtime
  TenonM1Pipeline
  "-framework Metal"
  "-framework Foundation"
)

get_filename_component(_pipeline_lib_dir "${TENON_M1_PIPELINE_LIB}" DIRECTORY)
set(_c_rpaths
  "${_pipeline_lib_dir}"
  "${TENON_COMPILER_BUILD_DIR}"
  "${TENON_COMPILER_BUILD_DIR}/platforms/m1/compiler/lib/Target/Metal"
  "${TENON_LLVM_LIB_DIR}"
)
list(REMOVE_DUPLICATES _c_rpaths)

set_target_properties(_C PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/m1triton"
  BUILD_RPATH "${_c_rpaths}"
  INSTALL_RPATH "${_c_rpaths}"
)
