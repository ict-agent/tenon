#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

using namespace mlir;
using namespace mlir::tenon::hl;

#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.cpp.inc"

void TenonHLDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.cpp.inc"
      >();
}
