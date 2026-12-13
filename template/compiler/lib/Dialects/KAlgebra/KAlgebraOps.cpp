#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include <cmath>

using namespace mlir;
using namespace mlir::tenon::kalgebra;

#define GET_OP_CLASSES
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.cpp.inc"

LogicalResult LayoutMapOp::verify() {
  if (getShape().empty())
    return emitOpError("requires non-empty 'shape'");
  if (getShape().size() != getStride().size())
    return emitOpError("requires 'shape' and 'stride' to have matching rank (got ")
           << getShape().size() << " vs " << getStride().size() << ")";
  if (getSwizzleBits() < 0)
    return emitOpError("requires non-negative 'swizzle_bits' (got ")
           << getSwizzleBits() << ")";
  return success();
}

LogicalResult SwizzleOp::verify() {
  StringRef mode = getMode();
  if (mode != "none" && mode != "pad4" && mode != "pad8" && mode != "xor8")
    return emitOpError("unsupported swizzle mode '")
           << mode << "'; expected none, pad4, pad8, or xor8";
  if (getBanks() < 1 || getLdElems() < 1 || getElemBytes() < 1)
    return emitOpError("requires positive banks, ld_elems, and elem_bytes");
  int64_t ld = getLdElems();
  if (mode == "xor8" && (ld & (ld - 1)) != 0)
    return emitOpError(
               "xor8 GF(2) swizzle requires 'ld_elems' to be a positive power "
               "of 2 to avoid integer carry breaking GF(2) linearity (got "
               "ld_elems=")
           << ld << ")";
  return success();
}

LogicalResult MmaAtomOp::verify() {
  if (getTileM() <= 0 || getTileN() <= 0 || getTileK() <= 0)
    return emitOpError("requires positive tile_m, tile_n, and tile_k");
  if (getStage() < 0)
    return emitOpError("requires non-negative stage (got ") << getStage() << ")";
  return success();
}

LogicalResult AsyncCopyAtomOp::verify() {
  if (getSlotMod() < 1)
    return emitOpError("requires slot_mod >= 1 (got ") << getSlotMod() << ")";
  if (getBytes() < 0)
    return emitOpError("requires non-negative bytes (got ") << getBytes() << ")";
  return success();
}

LogicalResult PipeSyncOp::verify() {
  StringRef kind = getSyncKind();
  // The 950DT target descriptor uses intra-core synchronization.
  const bool intraLock = getArch() == "ascend_950dt" && kind == "asc_sync_intra_lock";
  if (!intraLock && kind != "s_waitcnt_barrier" && kind != "tg_barrier" &&
      kind != "set_wait_flag_ffts" && kind != "pipe_drain_mmac" &&
      kind != "wave_barrier" && kind != "cp_async_syncthreads" &&
      kind != "tma_mbarrier_syncthreads")
    return emitOpError("unsupported sync_kind '")
           << kind
           << "'; expected s_waitcnt_barrier, tg_barrier, set_wait_flag_ffts, "
              "asc_sync_intra_lock (ascend_950dt only), pipe_drain_mmac, "
              "wave_barrier, cp_async_syncthreads, or "
              "tma_mbarrier_syncthreads";
  if (getEventId() < 0)
    return emitOpError("requires non-negative event_id (got ")
           << getEventId() << ")";
  return success();
}

LogicalResult RegReduceOp::verify() {
  if (getLanes() < 1)
    return emitOpError("requires lanes >= 1 (got ") << getLanes() << ")";
  double eps = getEpsClamp().convertToDouble();
  if (std::isnan(eps) || std::isinf(eps) || !(eps > 0.0))
    return emitOpError("requires 'eps_clamp' > 0.0 (got ") << eps << ")";
  if (getNumIters() < 1)
    return emitOpError("requires 'num_iters' >= 1 (got ")
           << getNumIters() << ")";
  return success();
}
