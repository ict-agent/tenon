cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(TenonMLIRCompiler LANGUAGES CXX C)

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  find_package(MLIR REQUIRED CONFIG HINTS "/opt/homebrew/opt/llvm/lib/cmake/mlir")
  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)

  separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
  add_definitions(${LLVM_DEFINITIONS_LIST})

  if(NOT LLVM_ENABLE_RTTI)
    add_compile_options(-fno-rtti)
  endif()

  list(APPEND CMAKE_BUILD_RPATH "${LLVM_LIBRARY_DIR}")
  list(APPEND CMAKE_INSTALL_RPATH "${LLVM_LIBRARY_DIR}")

  include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
endif()

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_BINARY_DIR}/include
)

function(tenon_resolve_mlir_static_libs out_var)
  set(_queue ${ARGN})
  set(_visited "")
  set(_libs "")
  while(_queue)
    list(POP_FRONT _queue _item)
    if(_item STREQUAL "LLVM" OR _item STREQUAL "MLIR")
      continue()
    endif()
    if(_item IN_LIST _visited)
      continue()
    endif()
    list(APPEND _visited "${_item}")
    if(TARGET "${_item}")
      get_target_property(_type "${_item}" TYPE)
      if(_type STREQUAL "STATIC_LIBRARY")
        get_target_property(_loc "${_item}" IMPORTED_LOCATION)
        if(NOT _loc)
          get_target_property(_loc "${_item}" IMPORTED_LOCATION_RELEASE)
        endif()
        if(_loc)
          list(APPEND _libs "${_loc}")
        endif()
      endif()
      get_target_property(_deps "${_item}" INTERFACE_LINK_LIBRARIES)
      if(_deps)
        list(APPEND _queue ${_deps})
      endif()
    endif()
  endwhile()
  set(${out_var} "${_libs}" PARENT_SCOPE)
endfunction()

tenon_resolve_mlir_static_libs(TENON_MLIR_STATIC_LIBS
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  MLIRFuncDialect
  MLIRArithDialect
  MLIRMathDialect
  MLIRSCFDialect
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRSideEffectInterfaces
  MLIRSupport
)
if(UNIX AND NOT APPLE)
  set(TENON_MLIR_LINK_LIBS
    -Wl,--start-group
    ${TENON_MLIR_STATIC_LIBS}
    -Wl,--end-group
    LLVMCore
    LLVMBinaryFormat
    LLVMRemarks
    LLVMBitstreamReader
    LLVMTargetParser
    LLVMSupport
    LLVMDemangle
  )
else()
  set(TENON_MLIR_LINK_LIBS
    ${TENON_MLIR_STATIC_LIBS}
    LLVMCore
    LLVMBinaryFormat
    LLVMRemarks
    LLVMBitstreamReader
    LLVMTargetParser
    LLVMSupport
    LLVMDemangle
  )
endif()

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
