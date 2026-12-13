cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(TenonAmdCompiler LANGUAGES CXX C)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

option(TENON_AMD_BUILD_CLI "Build amd-tenon-opt CLI tool" ON)

# The MLIR bridge is required for all public AMD JIT paths.
option(TENON_AMD_ENABLE_MLIR "Use the required AMD MLIR pipeline" ON)
if(NOT TENON_AMD_ENABLE_MLIR)
  message(FATAL_ERROR "Tenon on MI300X requires MLIR")
endif()
find_package(MLIR REQUIRED CONFIG)
set(TENON_AMD_HAS_MLIR ON)
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(TENON_AMD_LLVM_LIBRARY_DIR "${LLVM_LIBRARY_DIR}" PARENT_SCOPE)
  set(TENON_AMD_HAS_MLIR ON PARENT_SCOPE)
endif()
message(STATUS "TenonAmdCompiler: found MLIRConfig.cmake at ${MLIR_DIR}; enabling MLIR bridge")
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
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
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
# template/compiler checks only IMPORTED_LOCATION and IMPORTED_LOCATION_RELEASE,
# missing distro packages built as RelWithDebInfo or None (e.g., Ubuntu libmlir-18-dev).
set(_tenon_q
  MLIRIR MLIRParser MLIRPass MLIRTransforms MLIRTransformUtils
  MLIRFuncDialect MLIRArithDialect MLIRMathDialect MLIRSCFDialect
  MLIRMemRefDialect MLIRTensorDialect MLIRSideEffectInterfaces MLIRSupport
)
set(_tenon_vis "")
set(_tenon_amd_mlir_libs "")
while(_tenon_q)
  list(POP_FRONT _tenon_q _titem)
  if(_titem STREQUAL "LLVM" OR _titem STREQUAL "MLIR" OR _titem IN_LIST _tenon_vis)
    continue()
  endif()
  list(APPEND _tenon_vis "${_titem}")
  if(TARGET "${_titem}")
    get_target_property(_ttype "${_titem}" TYPE)
    if(_ttype STREQUAL "STATIC_LIBRARY")
      set(_tloc "")
      foreach(_prop IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_NONE)
        get_target_property(_cand "${_titem}" "${_prop}")
        if(_cand)
          set(_tloc "${_cand}")
          break()
        endif()
      endforeach()
      if(_tloc)
        list(APPEND _tenon_amd_mlir_libs "${_tloc}")
      endif()
    endif()
    get_target_property(_tdeps "${_titem}" INTERFACE_LINK_LIBRARIES)
    if(_tdeps)
      list(APPEND _tenon_q ${_tdeps})
    endif()
  endif()
endwhile()
if(UNIX AND NOT APPLE AND _tenon_amd_mlir_libs)
  set(TENON_AMD_EXTRA_MLIR_LIBS
    -Wl,--start-group ${_tenon_amd_mlir_libs} -Wl,--end-group
    LLVMCore LLVMBinaryFormat LLVMRemarks LLVMBitstreamReader LLVMTargetParser LLVMSupport LLVMDemangle
  )
else()
  set(TENON_AMD_EXTRA_MLIR_LIBS ${_tenon_amd_mlir_libs})
endif()

add_library(TenonAmdPasses STATIC
  lib/Passes/AmdTargetSpec.cpp
  lib/Passes/AmdMlirBridge.cpp
  lib/Passes/AmdKbSchedulePass.cpp
  lib/Passes/AmdGemmCodegenPasses.cpp
  lib/Passes/AmdAttnCodegenPasses.cpp
  lib/Passes/AmdMoECodegenPasses.cpp
  lib/Passes/AmdConvMhcCodegenPasses.cpp
)
set_target_properties(TenonAmdPasses PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(TenonAmdPasses PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(TenonAmdPasses PRIVATE -O3 -Wall -Wextra)
if(TENON_AMD_HAS_MLIR)
  target_compile_definitions(TenonAmdPasses PRIVATE TENON_AMD_HAS_MLIR=1)
  target_link_libraries(TenonAmdPasses PUBLIC TenonPasses TenonHLDialect KAlgebraDialect ${TENON_AMD_EXTRA_MLIR_LIBS})
endif()

add_library(TenonAmdPipeline SHARED
  lib/Target/HIP/HipBuilder.cpp
  lib/Target/HIP/HipMlirScalarTranslator.cpp
  lib/Target/HIP/HipReduceNormTranslator.cpp
  lib/Target/HIP/HipKbGemmConvTranslator.cpp
  lib/Target/HIP/HipTileGemmKLoopEmitter.cpp
  lib/Target/HIP/HipTileAttnLoopEmitter.cpp
  lib/Target/HIP/HipTileMoELoopEmitter.cpp
  lib/Target/HIP/HipTileConvMhcEmitter.cpp
  lib/Target/HIP/HipTilePipelineTranslator.cpp
  lib/Target/HIP/TenonAmdPipeline.cpp
)
set_target_properties(TenonAmdPipeline PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(TenonAmdPipeline PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(TenonAmdPipeline PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
target_link_libraries(TenonAmdPipeline PRIVATE TenonAmdPasses)
if(TENON_AMD_HAS_MLIR)
  target_compile_definitions(TenonAmdPipeline PRIVATE TENON_AMD_HAS_MLIR=1)
  target_link_libraries(TenonAmdPipeline PRIVATE TenonPasses TenonHLDialect KAlgebraDialect ${TENON_AMD_EXTRA_MLIR_LIBS})
endif()
if(UNIX AND NOT APPLE)
  set(_TENON_PIPELINE_RPATH "$ORIGIN")
  if(TENON_AMD_HAS_MLIR AND LLVM_LIBRARY_DIR)
    set(_TENON_PIPELINE_RPATH "$ORIGIN;${LLVM_LIBRARY_DIR}")
  endif()
  set_target_properties(TenonAmdPipeline PROPERTIES
    BUILD_RPATH "${_TENON_PIPELINE_RPATH}"
    INSTALL_RPATH "${_TENON_PIPELINE_RPATH}"
  )
else()
  set_target_properties(TenonAmdPipeline PROPERTIES
    MACOSX_RPATH ON
    INSTALL_NAME_DIR "@rpath"
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path"
  )
endif()

if(TENON_AMD_BUILD_CLI)
  add_executable(amd-tenon-opt tools/amd-tenon-opt.cpp)
  target_include_directories(amd-tenon-opt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(amd-tenon-opt PRIVATE TenonAmdPipeline)
  set(_TENON_OPT_BUILD_RPATH "${CMAKE_BINARY_DIR}")
  set(_TENON_OPT_INSTALL_RPATH "$ORIGIN")
  if(TENON_AMD_HAS_MLIR AND LLVM_LIBRARY_DIR)
    set(_TENON_OPT_BUILD_RPATH "${CMAKE_BINARY_DIR};${LLVM_LIBRARY_DIR}")
    set(_TENON_OPT_INSTALL_RPATH "$ORIGIN;${LLVM_LIBRARY_DIR}")
  endif()
  set_target_properties(amd-tenon-opt PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${_TENON_OPT_BUILD_RPATH}"
    INSTALL_RPATH "${_TENON_OPT_INSTALL_RPATH}"
  )
endif()
