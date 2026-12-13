#ifndef TENON_MLIR_DIALECTS_KALGEBRA_KALGEBRAOPS_H
#define TENON_MLIR_DIALECTS_KALGEBRA_KALGEBRAOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"

#define GET_OP_CLASSES
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h.inc"

#endif // TENON_MLIR_DIALECTS_KALGEBRA_KALGEBRAOPS_H
