cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(TenonAscend950Compiler LANGUAGES CXX C)

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  find_package(MLIR REQUIRED CONFIG)
  message(STATUS "TenonAscend950Compiler: MLIRConfig.cmake = ${MLIR_DIR}")
  message(STATUS "TenonAscend950Compiler: LLVMConfig.cmake = ${LLVM_DIR}")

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

  include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

  get_filename_component(TENON_TEMPLATE_COMPILER_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../template/compiler" ABSOLUTE
  )
  include_directories(
    "${TENON_TEMPLATE_COMPILER_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/template_compiler_build/include"
  )
  if(NOT TARGET TenonPasses)
    add_subdirectory("${TENON_TEMPLATE_COMPILER_DIR}" template_compiler_build EXCLUDE_FROM_ALL)
  endif()
endif()

if(NOT DEFINED TENON_MLIR_LINK_LIBS)
  function(tenon_ascend950_resolve_mlir_static_libs out_var)
    set(_queue ${ARGN})
    set(_visited "")
    set(_libs "")
    while(_queue)
      list(POP_FRONT _queue _item)
      if(_item STREQUAL "LLVM" OR _item STREQUAL "MLIR" OR _item IN_LIST _visited)
        continue()
      endif()
      list(APPEND _visited "${_item}")
      if(TARGET "${_item}")
        get_target_property(_type "${_item}" TYPE)
        if(_type STREQUAL "STATIC_LIBRARY")
          set(_loc "")
          foreach(_prop IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_NONE)
            get_target_property(_cand "${_item}" "${_prop}")
            if(_cand)
              set(_loc "${_cand}")
              break()
            endif()
          endforeach()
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

  tenon_ascend950_resolve_mlir_static_libs(TENON_ASCEND950_MLIR_STATIC_LIBS
    MLIRIR MLIRParser MLIRPass MLIRTransforms MLIRTransformUtils
    MLIRFuncDialect MLIRArithDialect MLIRMathDialect MLIRSCFDialect
    MLIRMemRefDialect MLIRTensorDialect MLIRSideEffectInterfaces MLIRSupport
  )
  if(UNIX AND NOT APPLE)
    set(TENON_MLIR_LINK_LIBS
      -Wl,--start-group ${TENON_ASCEND950_MLIR_STATIC_LIBS} -Wl,--end-group
      LLVMCore LLVMBinaryFormat LLVMRemarks LLVMBitstreamReader
      LLVMTargetParser LLVMSupport LLVMDemangle
    )
  else()
    set(TENON_MLIR_LINK_LIBS
      ${TENON_ASCEND950_MLIR_STATIC_LIBS}
      LLVMCore LLVMBinaryFormat LLVMRemarks LLVMBitstreamReader
      LLVMTargetParser LLVMSupport LLVMDemangle
    )
  endif()
endif()

add_library(TenonAscend950Passes STATIC
  lib/Passes/PassTelemetry.cpp
  lib/Passes/Ascend950UbCapacityPass.cpp
  lib/Passes/Ascend950GeneralVectorLowerPass.cpp
  lib/Passes/Ascend950SemanticLiftPass.cpp
  lib/Passes/Ascend950RegionPartitionPass.cpp
  lib/Passes/Ascend950L2TileAndSchedulePass.cpp
  lib/Passes/Ascend950GeneralCubeLowerPass.cpp
  lib/Passes/Ascend950LayoutLatticePass.cpp
  lib/Passes/Ascend950ScheduleVerifierPass.cpp
)
set_target_properties(TenonAscend950Passes PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(TenonAscend950Passes PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(TenonAscend950Passes PRIVATE -O3 -Wall -Wextra -fno-gnu-unique)
target_link_libraries(TenonAscend950Passes PUBLIC
  TenonPasses TenonHLDialect KAlgebraDialect
)

add_library(TenonAscend950Pipeline SHARED
  lib/Target/Ascend950/AscVectorEmitter.cpp
  lib/Target/Ascend950/AscSinkhornEmitter.cpp
  lib/Target/Ascend950/AscCubeAndMixEmitter.cpp
  lib/Target/Ascend950/AscConvEmitter.cpp
  lib/Target/Ascend950/AscAttentionRingEmitter.cpp
  lib/Target/Ascend950/TenonAscend950Pipeline.cpp
)
set_target_properties(TenonAscend950Pipeline PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "$ORIGIN;${LLVM_LIBRARY_DIR}"
  INSTALL_RPATH "$ORIGIN;${LLVM_LIBRARY_DIR}"
)
target_include_directories(TenonAscend950Pipeline PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(TenonAscend950Pipeline PRIVATE -O3 -Wall -Wextra -fno-gnu-unique)
if(UNIX AND NOT APPLE)
  target_link_options(TenonAscend950Pipeline PRIVATE -Wl,--exclude-libs,ALL -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib/Target/Ascend950/TenonAscend950Pipeline.map)
endif()
target_link_libraries(TenonAscend950Pipeline PRIVATE
  TenonAscend950Passes TenonPasses TenonHLDialect KAlgebraDialect
  ${TENON_MLIR_LINK_LIBS}
)

option(TENON_ASCEND950_BUILD_CLI "Build ascend950-tenon-opt CLI tool" ON)
if(TENON_ASCEND950_BUILD_CLI)
  add_executable(ascend950-tenon-opt
    tools/ascend950-tenon-opt.cpp
  )
  target_include_directories(ascend950-tenon-opt PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_compile_options(ascend950-tenon-opt PRIVATE -O3 -Wall -Wextra)
  target_link_libraries(ascend950-tenon-opt PRIVATE
    TenonAscend950Pipeline
  )
  set_target_properties(ascend950-tenon-opt PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${CMAKE_BINARY_DIR};$ORIGIN;${LLVM_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN;${LLVM_LIBRARY_DIR}"
  )
endif()
