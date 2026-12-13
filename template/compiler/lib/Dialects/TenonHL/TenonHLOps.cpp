#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::tenon::hl;

#define GET_OP_CLASSES
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.cpp.inc"

LogicalResult GatherOp::verify() {
  auto input = dyn_cast<RankedTensorType>(getInput().getType());
  auto indices = dyn_cast<RankedTensorType>(getIndices().getType());
  auto result = dyn_cast<RankedTensorType>(getResult().getType());
  if (!input || !indices || !result || !input.hasStaticShape() || !indices.hasStaticShape() || !result.hasStaticShape())
    return emitOpError("requires static ranked input, indices and result tensors");
  if (getAxis() < 0 || getAxis() >= input.getRank())
    return emitOpError("axis is outside input tensor rank");
  if (!indices.getElementType().isInteger(32))
    return emitOpError("requires i32 register indices");
  if (indices.getRank() != input.getRank() || result.getShape() != indices.getShape() || result.getElementType() != input.getElementType())
    return emitOpError("result must have index shape and input element type with equal operand ranks");
  for (int64_t axis = 0; axis < input.getRank(); ++axis)
    if (axis != getAxis() && input.getDimSize(axis) != indices.getDimSize(axis))
      return emitOpError("non-gather dimensions must match");
  return success();
}

LogicalResult ConcatOp::verify() {
  auto lhs = dyn_cast<RankedTensorType>(getLhs().getType());
  auto rhs = dyn_cast<RankedTensorType>(getRhs().getType());
  auto res = dyn_cast<RankedTensorType>(getResult().getType());
  if (!lhs || !rhs || !res || !lhs.hasStaticShape() || !rhs.hasStaticShape() || !res.hasStaticShape())
    return emitOpError("requires static ranked lhs, rhs, and result tensors");
  if (lhs.getRank() == 0 || lhs.getRank() != rhs.getRank() || lhs.getRank() != res.getRank())
    return emitOpError("requires equal non-zero operand and result ranks");
  if (lhs.getElementType() != rhs.getElementType() || lhs.getElementType() != res.getElementType())
    return emitOpError("requires equal element types");
  int64_t ax = getAxis();
  if (ax < 0 || ax >= lhs.getRank())
    return emitOpError("axis out of bounds for rank");
  for (int64_t d = 0; d < lhs.getRank(); ++d) {
    if (d == ax) {
      if (res.getDimSize(d) != lhs.getDimSize(d) + rhs.getDimSize(d))
        return emitOpError("concat axis dimension must equal lhs + rhs");
    } else if (lhs.getDimSize(d) != rhs.getDimSize(d) || res.getDimSize(d) != lhs.getDimSize(d)) {
      return emitOpError("non-concat dimensions must match");
    }
  }
  return success();
}

LogicalResult TileMatmulOp::verify() {
  if (getM() <= 0 || getN() <= 0 || getK() <= 0)
    return emitOpError("requires positive tile dimensions m, n, k (got m=")
           << getM() << ", n=" << getN() << ", k=" << getK() << ")";

  StringRef dtype = getDtype();
  if (dtype != "f16_f32" && dtype != "bf16_f32" && dtype != "f32_f32" &&
      dtype != "i8_i32")
    return emitOpError("unsupported dtype '")
           << dtype
           << "'; expected one of f16_f32, bf16_f32, f32_f32, i8_i32";

  StringRef structure = getStructure();
  if (structure != "dense" && structure != "causal" &&
      structure != "triangular_lower" && structure != "triangular_upper" &&
      structure != "block_sparse")
    return emitOpError("unsupported structure '")
           << structure
           << "'; expected dense, causal, triangular_lower, triangular_upper, "
              "or block_sparse";

  return success();
}

LogicalResult RecurrenceStepOp::verify() {
  double eps = getEpsClamp().convertToDouble();
  if (std::isnan(eps) || std::isinf(eps) || !(eps > 0.0))
    return emitOpError("requires 'eps_clamp' > 0.0 (got ")
           << eps << ") to prevent division-by-zero in recurrence";

  if (getNumIters() < 1)
    return emitOpError("requires 'num_iters' >= 1 (got ")
           << getNumIters() << ")";

  StringRef kind = getKind();
  if (kind != "online_softmax" && kind != "sinkhorn_birkhoff" &&
      kind != "prefix_scan")
    return emitOpError("unsupported recurrence kind '")
           << kind
           << "'; expected online_softmax, sinkhorn_birkhoff, or prefix_scan";

  return success();
}

LogicalResult GroupedOffsetsGuardOp::verify() {
  if (getNumExperts() < 1)
    return emitOpError("requires 'num_experts' >= 1 (got ")
           << getNumExperts() << ")";
  if (getAlignment() < 1)
    return emitOpError("requires 'alignment' >= 1 (got ")
           << getAlignment() << ")";
  return success();
}

LogicalResult EpilogueFuseOp::verify() {
  if (getRequiredSramBytes() < 0)
    return emitOpError("requires non-negative 'required_sram_bytes' (got ")
           << getRequiredSramBytes() << ")";
  return success();
}

LogicalResult ImplicitConvMapOp::verify() {
  if (getH() <= 0 || getW() <= 0 || getC() <= 0 || getKh() <= 0 ||
      getKw() <= 0 || getStrideH() <= 0 || getStrideW() <= 0)
    return emitOpError(
        "requires positive h, w, c, kh, kw, stride_h, and stride_w");
  if (getPadH() < 0 || getPadW() < 0)
    return emitOpError("requires non-negative pad_h and pad_w");
  return success();
}

LogicalResult ProgramIdOp::verify() {
  int32_t axis = getAxis();
  if (axis < 0 || axis > 2)
    return emitOpError("requires axis in [0, 2] (got ") << axis << ")";
  return success();
}

LogicalResult NumProgramsOp::verify() {
  int32_t axis = getAxis();
  if (axis < 0 || axis > 2)
    return emitOpError("requires axis in [0, 2] (got ") << axis << ")";
  return success();
}

LogicalResult ArangeOp::verify() {
  if (getEnd() <= getStart())
    return emitOpError("requires end > start (got start=")
           << getStart() << ", end=" << getEnd() << ")";
  if (auto rtt = mlir::dyn_cast<RankedTensorType>(getResult().getType())) {
    if (rtt.getRank() != 1)
      return emitOpError("requires rank-1 result tensor (got rank ")
             << rtt.getRank() << ")";
    if (!rtt.isDynamicDim(0) && rtt.getDimSize(0) != (getEnd() - getStart()))
      return emitOpError("result dimension ")
             << rtt.getDimSize(0) << " does not match end - start ("
             << (getEnd() - getStart()) << ")";
  }
  return success();
}

LogicalResult ExpandDimsOp::verify() {
  if (auto inTy = mlir::dyn_cast<RankedTensorType>(getInput().getType())) {
    int64_t axis = getAxis();
    if (axis < 0 || axis > inTy.getRank())
      return emitOpError("axis ")
             << axis << " out of bounds for input rank " << inTy.getRank();
  }
  return success();
}

LogicalResult LoadOp::verify() {
  int64_t vw = getVecWidth();
  if (vw != 1 && vw != 2 && vw != 4)
    return emitOpError("requires vec_width in {1, 2, 4} (got ") << vw << ")";
  return success();
}

LogicalResult StoreOp::verify() {
  int64_t vw = getVecWidth();
  if (vw != 1 && vw != 2 && vw != 4)
    return emitOpError("requires vec_width in {1, 2, 4} (got ") << vw << ")";
  return success();
}

LogicalResult ReduceOp::verify() {
  StringRef kind = getKind();
  if (kind != "sum" && kind != "max" && kind != "min" && kind != "prod" &&
      kind != "any" && kind != "all" && kind != "argmax" && kind != "argmin")
    return emitOpError("unsupported reduce kind '")
           << kind
           << "'; expected sum, max, min, prod, any, all, argmax, or argmin";
  if (getAxis() < 0)
    return emitOpError("requires non-negative axis (got ") << getAxis() << ")";
  return success();
}

LogicalResult WelfordNormOp::verify() {
  StringRef kind = getKind();
  if (kind != "rms_norm" && kind != "instance_norm" && kind != "l1_norm" &&
      kind != "l2_norm" && kind != "frobenius_norm" && kind != "batch_norm" &&
      kind != "group_norm" && kind != "layer_norm")
    return emitOpError("unsupported welford_norm kind '") << kind << "'";
  if (kind == "group_norm" && getNumGroups() <= 0)
    return emitOpError("group_norm requires num_groups > 0");
  return success();
}

LogicalResult PoolOp::verify() {
  StringRef kind = getKind();
  if (kind != "max" && kind != "avg")
    return emitOpError("unsupported pool kind '") << kind << "'";
  int64_t ndim = getNdim();
  if (ndim < 1 || ndim > 3)
    return emitOpError("requires ndim in [1, 3] (got ") << ndim << ")";
  if (static_cast<int64_t>(getKernelSize().size()) != ndim ||
      static_cast<int64_t>(getStride().size()) != ndim ||
      static_cast<int64_t>(getPadding().size()) != ndim ||
      static_cast<int64_t>(getDilation().size()) != ndim)
    return emitOpError("kernel_size, stride, padding, and dilation must match ndim");
  return success();
}

LogicalResult RowScanOp::verify() {
  StringRef op = getOp();
  if (op != "add" && op != "sum" && op != "cumsum" && op != "mul" &&
      op != "prod" && op != "cumprod")
    return emitOpError("unsupported row_scan op '") << op << "'";
  return success();
}

LogicalResult FusedLossOp::verify() {
  StringRef kind = getKind();
  if (kind != "mse" && kind != "huber" && kind != "kl_div" && kind != "hinge" &&
      kind != "cross_entropy" && kind != "triplet_margin" && kind != "triplet")
    return emitOpError("unsupported fused_loss kind '") << kind << "'";
  int64_t stage = getStage();
  if (stage != 1 && stage != 2)
    return emitOpError("requires stage 1 or 2 (got ") << stage << ")";
  return success();
}

LogicalResult PermuteOp::verify() {
  auto from=dyn_cast<RankedTensorType>(getInput().getType());
  auto to=dyn_cast<RankedTensorType>(getResult().getType());
  auto dims=(*this)->getAttrOfType<DenseI64ArrayAttr>("dims");
  if(!from||!to||!from.hasStaticShape()||!to.hasStaticShape()||!dims)
    return emitOpError("requires static ranked permutation tensors and dimensions");
  if(from.getElementType()!=to.getElementType()||from.getRank()!=to.getRank()||dims.size()!=from.getRank())
    return emitOpError("permutation must preserve rank and element type");
  SmallVector<bool> seen(from.getRank(),false);int64_t i=0;
  for(auto d:dims.asArrayRef()) {
    if(d<0||d>=from.getRank()||seen[d])return emitOpError("permutation dimensions must be unique valid axes");
    seen[d]=true;
    if(to.getDimSize(i++)!=from.getDimSize(d))return emitOpError("permutation result shape mismatch");
  }
  return success();
}
LogicalResult ReshapeOp::verify() {
  auto from=dyn_cast<RankedTensorType>(getInput().getType());
  auto to=dyn_cast<RankedTensorType>(getResult().getType());
  if(!from||!to||!from.hasStaticShape()||!to.hasStaticShape()||from.getElementType()!=to.getElementType())
    return emitOpError("reshape requires static ranked tensors with equal element type");
  auto count=[](RankedTensorType type,int64_t &n) {
    n=1;
    for(auto dim:type.getShape()) {
      if(dim<0||(dim&&n>std::numeric_limits<int64_t>::max()/dim))return false;
      n*=dim;
    }
    return true;
  };
  int64_t a,b;
  if(!count(from,a)||!count(to,b)||a!=b)return emitOpError("reshape must preserve representable static element count");
  return success();
}
LogicalResult AtomicAddOp::verify() {
  auto base=cast<MemRefType>(getBase().getType());Type offset=getOffset().getType(),value=getValue().getType();
  Type offsetElem=offset,valueElem=value;ArrayRef<int64_t> offsetShape,valueShape;
  if(auto t=dyn_cast<RankedTensorType>(offset)) {
    if(!t.hasStaticShape())return emitOpError("atomic offset tensor must have static shape");
    offsetElem=t.getElementType();offsetShape=t.getShape();
  }
  if(auto t=dyn_cast<RankedTensorType>(value)) {
    if(!t.hasStaticShape())return emitOpError("atomic value tensor must have static shape");
    valueElem=t.getElementType();valueShape=t.getShape();
  }
  if(!offsetElem.isInteger(32)&&!offsetElem.isInteger(64)&&!offsetElem.isIndex())return emitOpError("atomic offsets require i32/i64/index elements");
  if(offsetShape!=valueShape||getOldVal().getType()!=value||valueElem!=base.getElementType()||!isa<IntegerType,FloatType>(valueElem))
    return emitOpError("atomic value/result/base element types and offset shapes must agree");
  if(getMask()) {
    Type mask=getMask().getType();
    if(auto t=dyn_cast<RankedTensorType>(mask)) {
      if(!t.hasStaticShape()||t.getShape()!=valueShape||!t.getElementType().isInteger(1))return emitOpError("atomic mask shape/type mismatch");
    } else if(!mask.isInteger(1))return emitOpError("atomic mask requires i1 elements");
  }
  for(auto name:{"sem","scope"})if(auto attr=(*this)->getAttr(name)) {
    auto text=dyn_cast<StringAttr>(attr);if(!text)return emitOpError("atomic ordering/scope attributes must be strings");
    StringRef v=text.getValue();
    if(StringRef(name)=="sem"&&v!="relaxed"&&v!="acquire"&&v!="release"&&v!="acq_rel")return emitOpError("invalid atomic ordering");
    if(StringRef(name)=="scope"&&v!="gpu"&&v!="cta"&&v!="sys")return emitOpError("invalid atomic scope");
  }
  return success();
}
