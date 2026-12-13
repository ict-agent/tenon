add_library(TenonPasses STATIC
  StructurePruningPass.cpp
  EpilogueCostFusionPass.cpp
  LowerToKAlgebraPass.cpp
  KAlgebraPipelinePass.cpp
  ContiguityVec4Pass.cpp
  OccupancyCliffCostPass.cpp
  AlgebraicNormFoldPass.cpp
  RegisterPasses.cpp
)
target_link_libraries(TenonPasses PUBLIC
  TenonHLDialect
  KAlgebraDialect
  ${TENON_MLIR_LINK_LIBS}
)
