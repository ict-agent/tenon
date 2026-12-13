add_library(TenonHLDialect STATIC
  TenonHLDialect.cpp
  TenonHLOps.cpp
)
add_dependencies(TenonHLDialect TenonHLIncGen)
target_link_libraries(TenonHLDialect PUBLIC ${TENON_MLIR_LINK_LIBS})
