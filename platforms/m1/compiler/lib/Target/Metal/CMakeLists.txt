add_library(TenonM1Pipeline SHARED
  MslBuilder.cpp
  MslExprEmitter.cpp
  MslKAlgebraAttnTranslator.cpp
  MslKAlgebraConvTranslator.cpp
  MslKAlgebraGemmTranslator.cpp
  MslLockstep2DTranslator.cpp
  MslOnlineAttnLifter.cpp
  MslReduceNormTranslator.cpp
  MslScalarTranslator.cpp
  MslTilePipelineAnalysis.cpp
  MslTilePipelineDotEmitter.cpp
  MslTilePipelineTranslator.cpp
  TenonM1Pipeline.cpp
)

target_include_directories(TenonM1Pipeline PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../include"
)

target_link_libraries(TenonM1Pipeline PRIVATE
  TenonM1Passes
  TenonPasses
)

if(APPLE)
  target_link_options(TenonM1Pipeline PRIVATE
    "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/TenonM1Pipeline.exports"
  )
endif()

set_target_properties(TenonM1Pipeline PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  MACOSX_RPATH ON
  INSTALL_NAME_DIR "@rpath"
  BUILD_RPATH "@loader_path"
  INSTALL_RPATH "@loader_path"
)
