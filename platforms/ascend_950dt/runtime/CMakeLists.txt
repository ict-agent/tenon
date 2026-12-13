cmake_minimum_required(VERSION 3.18)
project(phylon_ascend950_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
  set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
else()
  set(ASCEND_HOME "/usr/local/Ascend/cann-9.3.0")
endif()

find_path(ACL_INCLUDE_DIR
  NAMES acl/acl.h
  HINTS
    "${ASCEND_HOME}/include"
    "${ASCEND_HOME}/aarch64-linux/include"
  REQUIRED
)

find_library(ASCENDCL_LIBRARY
  NAMES ascendcl
  HINTS
    "${ASCEND_HOME}/aarch64-linux/lib64"
    "${ASCEND_HOME}/lib64"
  REQUIRED
)

get_filename_component(ASCENDCL_LIB_DIR "${ASCENDCL_LIBRARY}" DIRECTORY)

add_library(phylon_ascend950_runtime SHARED
  acl_runtime.cpp
)

target_include_directories(phylon_ascend950_runtime
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE
    "${ACL_INCLUDE_DIR}"
)

target_link_libraries(phylon_ascend950_runtime
  PRIVATE
    "${ASCENDCL_LIBRARY}"
    pthread
    ${CMAKE_DL_LIBS}
)

target_compile_options(phylon_ascend950_runtime
  PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
)

set_target_properties(phylon_ascend950_runtime PROPERTIES
  BUILD_RPATH "${ASCENDCL_LIB_DIR}"
  INSTALL_RPATH "${ASCENDCL_LIB_DIR}"
  CXX_VISIBILITY_PRESET default
)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch, torch_npu, pathlib; print(pathlib.Path(torch.__file__).parent); print(pathlib.Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE _TORCH_DIRS
    RESULT_VARIABLE _TORCH_RC
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_TORCH_RC EQUAL 0)
    string(REPLACE "
" ";" _TORCH_DIR_LIST "${_TORCH_DIRS}")
    list(GET _TORCH_DIR_LIST 0 _TORCH_ROOT)
    list(GET _TORCH_DIR_LIST 1 _TORCH_NPU_ROOT)
    if(EXISTS "${_TORCH_NPU_ROOT}/include/torch_npu/csrc/framework/OpCommand.h")
      add_library(phylon_torch_npu_bridge SHARED torch_npu_bridge.cpp)
      target_include_directories(phylon_torch_npu_bridge PRIVATE
        "${_TORCH_ROOT}/include"
        "${_TORCH_ROOT}/include/torch/csrc/api/include"
        "${_TORCH_NPU_ROOT}/include"
        "${ACL_INCLUDE_DIR}"
      )
      target_link_libraries(phylon_torch_npu_bridge PRIVATE
        "${_TORCH_NPU_ROOT}/lib/libtorch_npu.so"
        "${_TORCH_ROOT}/lib/libc10.so"
      )
      target_compile_options(phylon_torch_npu_bridge PRIVATE -O3 -Wno-unused-parameter)
      set_target_properties(phylon_torch_npu_bridge PROPERTIES
        BUILD_RPATH "${_TORCH_NPU_ROOT}/lib;${_TORCH_ROOT}/lib;${ASCENDCL_LIB_DIR}"
        INSTALL_RPATH "${_TORCH_NPU_ROOT}/lib;${_TORCH_ROOT}/lib;${ASCENDCL_LIB_DIR}"
        CXX_VISIBILITY_PRESET default
      )
    endif()
  endif()
endif()
