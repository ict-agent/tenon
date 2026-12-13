add_executable(tenon-opt
  tenon-opt.cpp
)
set_target_properties(tenon-opt PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_link_libraries(tenon-opt PRIVATE
  TenonPasses
  MLIROptLib
  MLIRLinalgDialect
  MLIRGPUDialect
  MLIRAMDGPUDialect
  MLIRVectorDialect
  MLIRIndexDialect
)
