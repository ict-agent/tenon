cmake_minimum_required(VERSION 3.24)
project(Tenon LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(TENON_BUILD_PLATFORM_M1 "Build the M1 MLIR-to-Metal pipeline" ${APPLE})

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()
list(APPEND CMAKE_BUILD_RPATH "${LLVM_LIBRARY_DIR}")
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(
  "${CMAKE_CURRENT_SOURCE_DIR}/template/compiler/include"
  "${CMAKE_CURRENT_BINARY_DIR}/template/compiler/include"
)
add_subdirectory(template/compiler)

# On Linux use the MLIR package's imported targets consistently. This keeps
# LLVM's shared library and its individual static archives out of the same link.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_imports MLIRIR MLIRParser MLIRPass MLIRTransforms MLIRTransformUtils
      MLIRFuncDialect MLIRArithDialect MLIRMathDialect MLIRSCFDialect
      MLIRMemRefDialect MLIRTensorDialect MLIRSideEffectInterfaces MLIRSupport)
  foreach(_dialect TenonHLDialect KAlgebraDialect)
    set_property(TARGET ${_dialect} PROPERTY INTERFACE_LINK_LIBRARIES "${_imports}")
    set_property(TARGET ${_dialect} PROPERTY LINK_LIBRARIES "${_imports}")
  endforeach()
  set_property(TARGET TenonPasses PROPERTY INTERFACE_LINK_LIBRARIES
               "TenonHLDialect;KAlgebraDialect;${_imports}")
  set_property(TARGET TenonPasses PROPERTY LINK_LIBRARIES
               "TenonHLDialect;KAlgebraDialect;${_imports}")
  target_link_libraries(tenon-opt PRIVATE MLIRTransforms)
endif()

if(TENON_BUILD_PLATFORM_M1)
  if(NOT APPLE)
    message(FATAL_ERROR "The Metal backend requires macOS. Use -DTENON_BUILD_PLATFORM_M1=OFF for the shared optimizer.")
  endif()
  add_subdirectory(platforms/m1/compiler)
endif()

include(CTest)
if(BUILD_TESTING)
  add_test(NAME shared-ir COMMAND ${CMAKE_COMMAND}
           "-DOPT=$<TARGET_FILE:tenon-opt>"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/template/compiler/test/check.cmake")
endif()
