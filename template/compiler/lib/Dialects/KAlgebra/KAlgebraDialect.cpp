#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"

using namespace mlir;
using namespace mlir::tenon::kalgebra;

#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.cpp.inc"

void KAlgebraDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.cpp.inc"
      >();
}
