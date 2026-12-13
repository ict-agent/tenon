add_library(KAlgebraDialect STATIC
  KAlgebraDialect.cpp
  KAlgebraOps.cpp
)
add_dependencies(KAlgebraDialect KAlgebraIncGen)
target_link_libraries(KAlgebraDialect PUBLIC ${TENON_MLIR_LINK_LIBS})
