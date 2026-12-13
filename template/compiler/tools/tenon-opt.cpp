#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Passes/Passes.h"

#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  mlir::registerLoopInvariantCodeMotionPass();
  mlir::registerSymbolDCEPass();
  mlir::tenon::registerTenonPasses();

  mlir::DialectRegistry registry;
  registry.insert<
      mlir::func::FuncDialect,
      mlir::arith::ArithDialect,
      mlir::math::MathDialect,
      mlir::scf::SCFDialect,
      mlir::tensor::TensorDialect,
      mlir::memref::MemRefDialect,
      mlir::linalg::LinalgDialect,
      mlir::gpu::GPUDialect,
      mlir::amdgpu::AMDGPUDialect,
      mlir::vector::VectorDialect,
      mlir::index::IndexDialect,
      mlir::tenon::hl::TenonHLDialect,
      mlir::tenon::kalgebra::KAlgebraDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Tenon MLIR optimizer driver\n", registry));
}
