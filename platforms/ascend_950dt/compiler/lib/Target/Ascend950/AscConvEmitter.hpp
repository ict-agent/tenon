#pragma once

#include "AscEmitterBase.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"

namespace tenon::ascend950 {

// Dedicated Ascend 950DT (dav-3510) Convolution Emitter covering:
//   - direct_1x1_gemm (BF16/FP16/FP32-HF32, Law #24 unaligned M/N/K, optional Bias+Act)
//   - winograd_f2x2_3x3 (persistent single-dispatch __mix__(1,2) F(2x2,3x3) w/ fused Bias+ReLU)
//   - pre_dot_ub_7x7_s2 (Law #18 7x7 s=2 C3->64 H224, single-dcci SIMD-masked LUT)
//   - pre_dot_ub_3x3_bn224 / pre_dot_ub_3x3_k144 (no-workspace 3x3 fallback)
//   - universal_conv_nd_pre_dot (Conv1D/2D/3D, FP32-HF32 & BF16/FP16, horizontal-span & multirow,
//                                groups, asymmetric left-padding for phase-split ConvTranspose,
//                                fused L0C->UB Bias + 1-2 chained pointwise activations)
EmitterResult emitAscConvKernel(mlir::func::FuncOp fn, mlir::DictionaryAttr rplan,
                                mlir::DictionaryAttr cplan, mlir::DictionaryAttr convPlan);

} // namespace tenon::ascend950
