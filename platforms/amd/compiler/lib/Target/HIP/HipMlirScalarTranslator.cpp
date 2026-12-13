#include "HipMlirScalarTranslator.hpp"

#ifdef TENON_AMD_HAS_MLIR

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

int32_t sdt_bytes(ScalarDType dt) {
  return (dt == ScalarDType::I64) ? 8 : ((dt == ScalarDType::F32 || dt == ScalarDType::I32 || dt == ScalarDType::U32) ? 4 : ((dt == ScalarDType::F16 || dt == ScalarDType::BF16 || dt == ScalarDType::I16) ? 2 : 1));
}

struct HipExpr {
  std::string ctype, name;
  bool is_vec = false, is_bf16 = false, is_f16 = false, is_bool = false;
  int64_t num_elems = 1;
  llvm::SmallVector<int64_t, 4> shape;
};

ScalarDType to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  if (ty.isF32()) return ScalarDType::F32; if (ty.isF16()) return ScalarDType::F16; if (ty.isBF16()) return ScalarDType::BF16;
  if (mlir::isa<FloatType>(ty) && ty.getIntOrFloatBitWidth() == 8) return ScalarDType::FP8E4M3;
  if (ty.isInteger(64)) return ScalarDType::I64; if (ty.isInteger(32)) return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16)) return ScalarDType::I16; if (ty.isInteger(8)) return ScalarDType::I8; if (ty.isInteger(1)) return ScalarDType::Bool;
  return mlir::isa<FloatType>(ty) ? ScalarDType::F32 : ScalarDType::I32;
}

std::string mlir_elem_ctype(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  else if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  if (ty.isF64()) return "double"; if (ty.isF32()) return "float"; if (ty.isF16()) return "_Float16"; if (ty.isBF16()) return "uint16_t";
  if (mlir::isa<FloatType>(ty) && ty.getIntOrFloatBitWidth() == 8) return "uint8_t";
  if (ty.isInteger(64) || ty.isIndex()) return "int64_t"; if (ty.isInteger(32)) return ty.isUnsignedInteger() ? "uint32_t" : "int32_t";
  if (ty.isInteger(16)) return "int16_t"; if (ty.isInteger(8)) return "int8_t"; if (ty.isInteger(1)) return "bool";
  return "float";
}

std::string ptr_ctype(ScalarDType dt) { return (dt == ScalarDType::Bool) ? "uint8_t" : hip_scalar_ctype(dt); }

std::string scalar_arg_ctype(ScalarDType dt, Type ty) {
  if (ty.isF64()) return "double"; if (dt == ScalarDType::F32) return "float";
  if (dt == ScalarDType::I64) return "int64_t"; if (dt == ScalarDType::U32) return "uint32_t";
  return "int32_t"; // Matches jit.py _SCALAR_TAG_MAP (I32/I16/I8/Bool via i32).
}

bool is_arg_writable(BlockArgument arg) {
  SmallVector<Value, 8> wl{arg}; llvm::DenseMap<Value, bool> seen;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val(); if (!seen.try_emplace(cur, true).second) continue;
    for (OpOperand &u : cur.getUses()) {
      Operation *ow = u.getOwner();
      if (auto st = mlir::dyn_cast<thl::StoreOp>(ow)) { if (st.getBase() == cur) return true; }
      else if (auto at = mlir::dyn_cast<thl::AtomicAddOp>(ow)) { if (at.getBase() == cur) return true; }
      else if (auto ms = mlir::dyn_cast<memref::StoreOp>(ow)) { if (ms.getMemref() == cur) return true; }
      else if (auto mc = mlir::dyn_cast<memref::CastOp>(ow)) { wl.push_back(mc.getResult()); }
    }
  }
  return false;
}

std::string zero_lit(const std::string &ct, bool bf16) {
  if (bf16) return "uint16_t(0)"; if (ct == "float") return "0.0f"; if (ct == "double") return "0.0";
  if (ct == "_Float16") return "static_cast<_Float16>(0.0f)"; return ct == "bool" ? "false" : ("static_cast<" + ct + ">(0)");
}

std::string float_lit(double v, const std::string &ct, bool bf16) {
  if (bf16) return "f32_to_bf16(" + hip_float_lit(v) + ")";
  if (ct == "uint8_t") return "static_cast<uint8_t>(0)";
  if (ct == "_Float16") return "static_cast<_Float16>(" + hip_float_lit(v) + ")";
  if (ct == "double") {
    if (std::isnan(v)) return "static_cast<double>(NAN)";
    if (std::isinf(v)) return v > 0 ? "static_cast<double>(INFINITY)" : "static_cast<double>(-INFINITY)";
    std::ostringstream o; o << std::scientific << v; return o.str();
  }
  return hip_float_lit(v);
}

std::string uct_of(const std::string &ct) {
  return (ct == "int64_t") ? "uint64_t" : ((ct == "int16_t") ? "uint16_t" : ((ct == "int8_t") ? "uint8_t" : "uint32_t"));
}
std::string to_f32_expr(const std::string &e, const HipExpr &h) {
  return h.is_bf16 ? ("bf16_to_f32(" + e + ")") : (h.is_f16 ? ("static_cast<float>(" + e + ")") : e);
}
std::string from_f32_expr(const std::string &e, const HipExpr &h) {
  return h.is_bf16 ? ("f32_to_bf16(" + e + ")") : (h.is_f16 ? ("static_cast<_Float16>(" + e + ")") : e);
}
std::string ld_expr(const std::string &ptr, const std::string &idx, Type res_ty, Type ptr_ty) {
  ScalarDType pdt = to_scalar_dtype(ptr_ty); std::string raw = ptr + "[" + idx + "]"; Type et = res_ty;
  if (auto rt = mlir::dyn_cast<RankedTensorType>(res_ty)) et = rt.getElementType();
  if (pdt == ScalarDType::Bool) return "(" + raw + " != 0)";
  if (et.isF32() && pdt == ScalarDType::BF16) return "bf16_to_f32(" + raw + ")";
  if (et.isF32() && pdt == ScalarDType::F16) return "static_cast<float>(" + raw + ")";
  return (et.isBF16() && pdt == ScalarDType::BF16) ? raw : ("static_cast<" + mlir_elem_ctype(et) + ">(" + raw + ")");
}
std::string st_cast(const std::string &val, const HipExpr &vi, Type ptr_ty) {
  ScalarDType pdt = to_scalar_dtype(ptr_ty);
  if (pdt == ScalarDType::Bool) return "static_cast<uint8_t>(" + val + " ? 1 : 0)";
  if (pdt == ScalarDType::BF16 && !vi.is_bf16) return "f32_to_bf16(static_cast<float>(" + val + "))";
  if (pdt == ScalarDType::F16 && !vi.is_f16) return "static_cast<_Float16>(" + val + ")";
  return "static_cast<" + ptr_ctype(pdt) + ">(" + val + ")";
}

std::string red_id(llvm::StringRef k, const std::string &ct, bool bf16, bool f16) {
  bool flt = bf16 || f16 || ct == "float" || ct == "double";
  if (k == "max") return flt ? "-INFINITY" : (ct == "int64_t" ? "INT64_MIN" : "INT32_MIN");
  if (k == "min") return flt ? "INFINITY" : (ct == "int64_t" ? "INT64_MAX" : "INT32_MAX");
  if (k == "prod" || k == "all" || k == "and")
    return ct == "bool" ? "true" : ((ct == "float" || bf16 || f16) ? "1.0f" : (ct == "double" ? "1.0" : "1"));
  return ct == "bool" ? "false" : ((ct == "float" || bf16 || f16) ? "0.0f" : (ct == "double" ? "0.0" : "0"));
}

struct ScalarTranslator {
  func::FuncOp entry;
  const AmdTargetSpec &spec;
  int64_t block_x = 256, vec_width = 1, max_tile_elems = 1, tpt = 1, max_stage_bytes = 0;
  bool fast_math = true, needs_lds_reduce = false, needs_nd_stage = false;
  std::string indent = "  ";
  std::ostringstream body;
  int next_id = 0;
  llvm::DenseMap<Value, HipExpr> env;
  llvm::DenseMap<Value, std::string> arg_ptrs;
  llvm::DenseMap<Value, Type> arg_ptr_tys;

  ScalarTranslator(func::FuncOp fn, const AmdTargetSpec &sp, const CompileOptions &opts)
      : entry(fn), spec(sp), fast_math(opts.fast_math) {
    if (auto plan = entry->getAttrOfType<DictionaryAttr>("amd.kb_scalar_plan")) {
      if (auto bx = plan.getAs<IntegerAttr>("block_x"))
        block_x = std::max<int64_t>(64, std::min<int64_t>(1024, bx.getInt()));
      if (auto vw = plan.getAs<IntegerAttr>("vec_width")) vec_width = vw.getInt();
      if (auto fm = plan.getAs<BoolAttr>("fast_math")) fast_math = fm.getValue();
    }
    entry.walk([&](Operation *op) {
      if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op))
        max_tile_elems = std::max<int64_t>(max_tile_elems, ar.getEnd() - ar.getStart());
      for (Type t : op->getResultTypes()) {
        if (auto rt = mlir::dyn_cast<RankedTensorType>(t)) {
          int64_t n = 1;
          for (int64_t d : rt.getShape()) if (d > 0) n *= d;
          max_tile_elems = std::max(max_tile_elems, n);
        }
      }
      if (auto red = mlir::dyn_cast<thl::ReduceOp>(op)) {
        needs_lds_reduce = true;
        if (auto rt = mlir::dyn_cast<RankedTensorType>(red.getInput().getType()))
          if (rt.getRank() >= 2) {
            needs_nd_stage = true; max_stage_bytes = std::max<int64_t>(max_stage_bytes, rt.getNumElements() * 4);
          }
      }
      if (mlir::isa<thl::BroadcastOp, thl::PermuteOp>(op) && op->getNumResults() > 0)
        if (auto rt = mlir::dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
          needs_nd_stage = true; max_stage_bytes = std::max<int64_t>(max_stage_bytes, rt.getNumElements() * 4);
        }
    });
    max_stage_bytes = std::min<int64_t>(max_stage_bytes, spec.occupancy_cliff_bytes);
    tpt = std::max<int64_t>(1, (max_tile_elems + block_x - 1) / block_x);
  }

  std::string fresh(const char *p = "v") { return std::string(p) + std::to_string(next_id++); }
  std::string lane_ref(const HipExpr &v, const char *ti = "_ti") const {
    return (!v.is_vec || tpt == 1) ? v.name : (v.name + "[" + ti + "]");
  }
  std::string decl_lhs(const HipExpr &v, const std::string &n) const {
    return (!v.is_vec || tpt == 1) ? (v.ctype + " " + n) : (v.ctype + " " + n + "[" + std::to_string(tpt) + "]");
  }
  void emit_copy(const HipExpr &dst, const HipExpr &src) {
    if (!dst.is_vec || tpt == 1) body << indent << dst.name << " = " << lane_ref(src, "0") << ";\n";
    else body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) " << dst.name << "[_ti] = " << lane_ref(src) << ";\n";
  }

  HipExpr make_desc(Type ty, bool is_vec, std::string n) {
    HipExpr d; Type et = ty;
    if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) {
      d.shape.assign(rt.getShape().begin(), rt.getShape().end());
      int64_t tot = 1; for (int64_t dim : d.shape) if (dim > 0) tot *= dim;
      d.num_elems = tot; et = rt.getElementType(); d.is_vec = is_vec || (rt.getRank() > 0);
    } else d.is_vec = is_vec;
    d.ctype = mlir_elem_ctype(et); d.is_bf16 = et.isBF16(); d.is_f16 = et.isF16(); d.is_bool = et.isInteger(1);
    d.name = std::move(n); return d;
  }

  std::string resolve_ptr(Value v, Type *out_ty = nullptr) {
    while (v) {
      if (auto it = arg_ptrs.find(v); it != arg_ptrs.end()) {
        if (out_ty) *out_ty = arg_ptr_tys[v];
        return it->second;
      }
      if (auto mc = v.getDefiningOp<memref::CastOp>()) v = mc.getSource(); else break;
    }
    return "nullptr";
  }

  std::string render_const(arith::ConstantOp cst) {
    Attribute a = cst.getValue(); Type ty = cst.getType();
    if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
    std::string ct = mlir_elem_ctype(ty);
    if (auto ia = mlir::dyn_cast<IntegerAttr>(a)) return ty.isInteger(1) ? (ia.getInt() ? "true" : "false") : std::to_string(ia.getInt());
    if (auto fa = mlir::dyn_cast<FloatAttr>(a)) return float_lit(fa.getValue().convertToDouble(), ct, ty.isBF16());
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(a); da && da.isSplat()) {
      if (mlir::isa<FloatType>(ty)) return float_lit(da.getSplatValue<APFloat>().convertToDouble(), ct, ty.isBF16());
      if (ty.isInteger(1)) return da.getSplatValue<bool>() ? "true" : "false";
      return std::to_string(da.getSplatValue<APInt>().getSExtValue());
    }
    return zero_lit(ct, ty.isBF16());
  }

  std::string render_alu_math(Operation *op, const SmallVector<std::string, 4> &a) {
    Type rty = op->getNumResults() > 0 ? op->getResult(0).getType() : Type();
    Type ret = rty; if (auto rt = mlir::dyn_cast_or_null<RankedTensorType>(rty)) ret = rt.getElementType();
    std::string rct = ret ? mlir_elem_ctype(ret) : "float";
    bool r_bf16 = ret && ret.isBF16(), r_f16 = ret && ret.isF16(), f64 = (rct == "double");
    auto wrap = [&](const std::string &e) { return r_bf16 ? ("f32_to_bf16(" + e + ")") : (r_f16 ? ("static_cast<_Float16>(" + e + ")") : e); };
    auto opf = [&](unsigned i) -> std::string {
      Type ot = op->getOperand(i).getType(); if (auto rt = mlir::dyn_cast<RankedTensorType>(ot)) ot = rt.getElementType();
      return ot.isBF16() ? ("bf16_to_f32(" + a[i] + ")") : (ot.isF16() ? ("static_cast<float>(" + a[i] + ")") : a[i]);
    };
    auto fn1 = [&](const char *dfn, const char *ffn) { return wrap(std::string(f64 ? dfn : ffn) + "(" + opf(0) + ")"); };
    auto fn2 = [&](const char *dfn, const char *ffn) { return wrap(std::string(f64 ? dfn : ffn) + "(" + opf(0) + ", " + opf(1) + ")"); };
    auto ubin = [&](const char *sym) {
      std::string u = uct_of(rct);
      return "static_cast<" + rct + ">(static_cast<" + u + ">(" + a[0] + ") " + sym + " static_cast<" + u + ">(" + a[1] + "))";
    };

#define FB_OP(OP, SYM) if (mlir::isa<OP>(op)) return wrap("(" + opf(0) + " " SYM " " + opf(1) + ")");
#define IB_OP(OP, SYM) if (mlir::isa<OP>(op)) return "static_cast<" + rct + ">(" + a[0] + " " SYM " " + a[1] + ")";
#define M1_OP(OP, DF, FF) if (mlir::isa<OP>(op)) return fn1(DF, FF);
#define M2_OP(OP, DF, FF) if (mlir::isa<OP>(op)) return fn2(DF, FF);
    FB_OP(arith::AddFOp, "+") FB_OP(arith::SubFOp, "-") FB_OP(arith::MulFOp, "*") FB_OP(arith::DivFOp, "/")
    M2_OP(arith::RemFOp, "fmod", "fmodf") M2_OP(arith::MaximumFOp, "fmax", "fmaxf") M2_OP(arith::MaxNumFOp, "fmax", "fmaxf")
    M2_OP(arith::MinimumFOp, "fmin", "fminf") M2_OP(arith::MinNumFOp, "fmin", "fminf")
    if (mlir::isa<arith::NegFOp>(op)) return wrap("(-" + opf(0) + ")");
    IB_OP(arith::AddIOp, "+") IB_OP(arith::SubIOp, "-") IB_OP(arith::MulIOp, "*")
    IB_OP(arith::DivSIOp, "/") IB_OP(arith::RemSIOp, "%") IB_OP(arith::ShLIOp, "<<") IB_OP(arith::ShRSIOp, ">>")
    if (mlir::isa<arith::DivUIOp>(op)) return ubin("/");
    if (mlir::isa<arith::RemUIOp>(op)) return ubin("%");
    if (mlir::isa<arith::ShRUIOp>(op)) return "static_cast<" + rct + ">(static_cast<" + uct_of(rct) + ">(" + a[0] + ") >> " + a[1] + ")";
    if (mlir::isa<arith::MinSIOp>(op)) return "((" + a[0] + " < " + a[1] + ") ? " + a[0] + " : " + a[1] + ")";
    if (mlir::isa<arith::MaxSIOp>(op)) return "((" + a[0] + " > " + a[1] + ") ? " + a[0] + " : " + a[1] + ")";
    if (mlir::isa<arith::MinUIOp, arith::MaxUIOp>(op)) {
      std::string u = uct_of(rct), c = mlir::isa<arith::MinUIOp>(op) ? " < " : " > ";
      return "((static_cast<" + u + ">(" + a[0] + ")" + c + "static_cast<" + u + ">(" + a[1] + ")) ? " + a[0] + " : " + a[1] + ")";
    }
    if (mlir::isa<arith::AndIOp>(op)) return rct == "bool" ? ("(" + a[0] + " && " + a[1] + ")") : ("(" + a[0] + " & " + a[1] + ")");
    if (mlir::isa<arith::OrIOp>(op)) return rct == "bool" ? ("(" + a[0] + " || " + a[1] + ")") : ("(" + a[0] + " | " + a[1] + ")");
    if (mlir::isa<arith::XOrIOp>(op)) return rct == "bool" ? ("(static_cast<bool>(" + a[0] + ") != static_cast<bool>(" + a[1] + "))") : ("(" + a[0] + " ^ " + a[1] + ")");
    if (auto ci = mlir::dyn_cast<arith::CmpIOp>(op)) {
      std::string u = uct_of(mlir_elem_ctype(ci.getLhs().getType())); using P = arith::CmpIPredicate;
      auto sc = [&](const char *s) { return "(" + a[0] + s + a[1] + ")"; };
      auto uc = [&](const char *s) { return "(static_cast<" + u + ">(" + a[0] + ")" + s + "static_cast<" + u + ">(" + a[1] + "))"; };
      switch (ci.getPredicate()) {
      case P::eq: return sc(" == "); case P::ne: return sc(" != "); case P::slt: return sc(" < "); case P::sle: return sc(" <= ");
      case P::sgt: return sc(" > "); case P::sge: return sc(" >= "); case P::ult: return uc(" < "); case P::ule: return uc(" <= ");
      case P::ugt: return uc(" > "); case P::uge: return uc(" >= ");
      }
    }
    if (auto cf = mlir::dyn_cast<arith::CmpFOp>(op)) {
      std::string l = opf(0), r = opf(1); using P = arith::CmpFPredicate;
      switch (cf.getPredicate()) {
      case P::OEQ: case P::UEQ: return "(" + l + " == " + r + ")"; case P::OGT: case P::UGT: return "(" + l + " > " + r + ")";
      case P::OGE: case P::UGE: return "(" + l + " >= " + r + ")"; case P::OLT: case P::ULT: return "(" + l + " < " + r + ")";
      case P::OLE: case P::ULE: return "(" + l + " <= " + r + ")"; case P::ONE: case P::UNE: return "(" + l + " != " + r + ")";
      case P::ORD: return "(!isnan(" + l + ") && !isnan(" + r + "))"; case P::UNO: return "(isnan(" + l + ") || isnan(" + r + "))";
      case P::AlwaysTrue: return "true"; case P::AlwaysFalse: return "false";
      }
    }
    if (mlir::isa<arith::SelectOp>(op)) return "(" + a[0] + " ? static_cast<" + rct + ">(" + a[1] + ") : static_cast<" + rct + ">(" + a[2] + "))";
    if (mlir::isa<arith::ExtFOp>(op)) return "static_cast<" + rct + ">(" + opf(0) + ")";
    if (mlir::isa<arith::TruncFOp>(op)) return wrap(opf(0));
    if (mlir::isa<arith::ExtSIOp, arith::IndexCastOp, arith::SIToFPOp, arith::FPToSIOp>(op)) return "static_cast<" + rct + ">(" + a[0] + ")";
    if (mlir::isa<arith::ExtUIOp, arith::IndexCastUIOp, arith::UIToFPOp>(op)) {
      std::string ict = mlir_elem_ctype(op->getOperand(0).getType());
      return ict == "bool" ? ("static_cast<" + rct + ">(" + a[0] + " ? 1 : 0)") : ("static_cast<" + rct + ">(static_cast<" + uct_of(ict) + ">(" + a[0] + "))");
    }
    if (mlir::isa<arith::FPToUIOp>(op)) return "static_cast<" + rct + ">(static_cast<uint64_t>(" + opf(0) + "))";
    if (mlir::isa<arith::TruncIOp>(op)) return rct == "bool" ? ("((" + a[0] + " & 1) != 0)") : ("static_cast<" + rct + ">(" + a[0] + ")");
    if (mlir::isa<arith::BitcastOp>(op))
      return rct == "float" ? ("__int_as_float(static_cast<int32_t>(" + a[0] + "))") : (rct == "int32_t" ? ("__float_as_int(static_cast<float>(" + a[0] + "))") : ("static_cast<" + rct + ">(" + a[0] + ")"));
    M1_OP(math::ExpOp, "exp", fast_math ? "__expf" : "expf") M1_OP(math::Exp2Op, "exp2", "exp2f") M1_OP(math::ExpM1Op, "expm1", "expm1f")
    M1_OP(math::LogOp, "log", fast_math ? "__logf" : "logf") M1_OP(math::Log2Op, "log2", "log2f") M1_OP(math::Log10Op, "log10", "log10f")
    M1_OP(math::Log1pOp, "log1p", "log1pf") M1_OP(math::SqrtOp, "sqrt", "sqrtf") M1_OP(math::RsqrtOp, "rsqrt", "rsqrtf")
    M1_OP(math::TanhOp, "tanh", fast_math ? "_tenon_fast_tanhf" : "tanhf") M1_OP(math::ErfOp, "erf", fast_math ? "_tenon_fast_erff" : "erff") M1_OP(math::SinOp, "sin", "sinf") M1_OP(math::CosOp, "cos", "cosf")
    M1_OP(math::TanOp, "tan", "tanf") M1_OP(math::AtanOp, "atan", "atanf") M1_OP(math::FloorOp, "floor", "floorf")
    M1_OP(math::CeilOp, "ceil", "ceilf") M1_OP(math::RoundOp, "round", "roundf") M1_OP(math::TruncOp, "trunc", "truncf") M1_OP(math::AbsFOp, "fabs", "fabsf")
    M2_OP(math::PowFOp, "pow", "powf") M2_OP(math::CopySignOp, "copysign", "copysignf") M2_OP(math::Atan2Op, "atan2", "atan2f")
    if (mlir::isa<math::AbsIOp>(op)) return "((" + a[0] + " < 0) ? -" + a[0] + " : " + a[0] + ")";
    if (mlir::isa<math::FmaOp>(op)) return wrap(std::string(f64 ? "fma(" : "fmaf(") + opf(0) + ", " + opf(1) + ", " + opf(2) + ")");
#undef FB_OP
#undef IB_OP
#undef M1_OP
#undef M2_OP
    return "";
  }

  static Value unwrap_splat(Value v) {
    while (auto sp = v ? v.getDefiningOp<thl::SplatOp>() : thl::SplatOp()) v = sp.getInput();
    return v;
  }
  static bool collect_scalar_sum(Value v, SmallVectorImpl<Value> &terms) {
    v = unwrap_splat(v); if (!v) return false;
    if (!mlir::isa<RankedTensorType>(v.getType())) { terms.push_back(v); return true; }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      size_t sz = terms.size();
      if (collect_scalar_sum(add.getLhs(), terms) && collect_scalar_sum(add.getRhs(), terms)) return true;
      terms.resize(sz);
    }
    return false;
  }
  bool split_ar(Value off, SmallVectorImpl<Value> &bases, int64_t &ars) const {
    if (auto ar = off.getDefiningOp<thl::ArangeOp>()) {
      ars = static_cast<int64_t>(ar.getStart()); return static_cast<int64_t>(ar.getEnd() - ar.getStart()) == max_tile_elems;
    }
    if (auto add = off.getDefiningOp<arith::AddIOp>()) {
      size_t sz = bases.size(); int64_t sa = ars;
      if (split_ar(add.getRhs(), bases, ars) && collect_scalar_sum(add.getLhs(), bases)) return true;
      bases.resize(sz); ars = sa;
      if (split_ar(add.getLhs(), bases, ars) && collect_scalar_sum(add.getRhs(), bases)) return true;
      bases.resize(sz); ars = sa;
    }
    return false;
  }
  bool parse_lt_mask(Value mask, SmallVectorImpl<Value> &mb, int64_t &mars, Value &lim) const {
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::slt && cmp.getPredicate() != arith::CmpIPredicate::ult) ||
        !split_ar(cmp.getLhs(), mb, mars)) return false;
    lim = unwrap_splat(cmp.getRhs()); return lim && !mlir::isa<RankedTensorType>(lim.getType());
  }
  std::string fmt_off(const SmallVector<Value, 4> &bases, int64_t ars, Value skip = Value()) const {
    std::string out;
    for (Value b : bases) {
      if (b == skip || !env.count(b)) continue;
      if (!out.empty()) out += " + "; out += "static_cast<int64_t>(" + env.lookup(b).name + ")";
    }
    if (ars != 0) { if (!out.empty()) out += " + "; out += std::to_string(ars) + "LL"; }
    return out.empty() ? "0LL" : ("(" + out + ")");
  }

  bool use_packed_layout() const {
    return !needs_nd_stage && tpt >= 4 && tpt <= 32 && (tpt % 4) == 0 &&
           max_tile_elems == block_x * tpt;
  }
  std::string ln_expr() const {
    return use_packed_layout()
               ? ("(static_cast<int32_t>(threadIdx.x) * " + std::to_string(tpt) + " + _ti)")
               : ("(_ti * " + std::to_string(block_x) + " + static_cast<int32_t>(threadIdx.x))");
  }
  static bool is_vec4_dtype_pair(ScalarDType pdt, Type et) {
    return (pdt == ScalarDType::F32 && et.isF32()) ||
           (pdt == ScalarDType::F16 && (et.isF16() || et.isF32())) ||
           (pdt == ScalarDType::BF16 && (et.isBF16() || et.isF32()));
  }
  static int64_t vec4_align_mask(ScalarDType pdt) {
    return (pdt == ScalarDType::F32) ? 15 : 7;
  }

  bool emit_vec4_fast_path(Region &reg) {
    if (vec_width < 4 || max_tile_elems < 4 || (max_tile_elems % 4) != 0) return false;
    SmallVector<thl::LoadOp, 8> loads; SmallVector<thl::StoreOp, 4> stores; bool bad = false;
    entry.walk([&](Operation *op) {
      if (mlir::isa<scf::ForOp, scf::IfOp, thl::ReduceOp, thl::AtomicAddOp, thl::BroadcastOp, thl::PermuteOp>(op)) bad = true;
      for (Type t : op->getResultTypes()) if (auto rt = mlir::dyn_cast<RankedTensorType>(t); rt && rt.getRank() >= 2) bad = true;
      if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op)) {
        if (static_cast<int64_t>(ar.getEnd() - ar.getStart()) != max_tile_elems) bad = true;
      } else if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
        auto rt = mlir::dyn_cast<RankedTensorType>(ld.getResult().getType()); Type pty; resolve_ptr(ld.getBase(), &pty);
        if (!rt) {
          if (llvm::any_of(ld->getOperands(), [](Value o) { return mlir::isa<RankedTensorType>(o.getType()); }))
            bad = true;
        } else if (!is_vec4_dtype_pair(to_scalar_dtype(pty), rt.getElementType())) {
          bad = true;
        } else {
          loads.push_back(ld);
        }
      } else if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) {
        auto rt = mlir::dyn_cast<RankedTensorType>(st.getValue().getType()); Type pty; resolve_ptr(st.getBase(), &pty);
        if (!rt || !is_vec4_dtype_pair(to_scalar_dtype(pty), rt.getElementType())) bad = true; else stores.push_back(st);
      }
    });
    if (bad || (loads.empty() && stores.empty())) return false;

    struct Vec4Guard { SmallVector<Value, 4> ptr_bases, mask_bases; int64_t ptr_ars = 0, mask_ars = 0; Value lim; ScalarDType pdt = ScalarDType::F32; };
    SmallVector<Vec4Guard, 8> guards;
    auto chk = [&](Value base, Value off, Value mask) -> bool {
      Vec4Guard g;
      Type pty; resolve_ptr(base, &pty); g.pdt = to_scalar_dtype(pty);
      if (!split_ar(off, g.ptr_bases, g.ptr_ars)) return false;
      if (mask && !parse_lt_mask(mask, g.mask_bases, g.mask_ars, g.lim)) return false;
      guards.push_back(std::move(g)); return true;
    };
    for (auto ld : loads) if (!chk(ld.getBase(), ld.getOffset(), ld.getMask())) return false;
    for (auto st : stores) if (!chk(st.getBase(), st.getOffset(), st.getMask())) return false;

    auto saved_env = env; int saved_next = next_id; std::string saved_body = body.str();
    auto rollback = [&]() { body.str(saved_body); body.clear(); body.seekp(0, std::ios::end); env = std::move(saved_env); next_id = saved_next; indent = "  "; return false; };
    Block &blk = reg.front();
    for (Operation &op : blk.without_terminator()) {
      bool vec = llvm::any_of(op.getOperands(), [](Value v) { return mlir::isa<RankedTensorType>(v.getType()); }) ||
                 llvm::any_of(op.getResultTypes(), [](Type t) { return mlir::isa<RankedTensorType>(t); });
      if (!vec && !mlir::isa<thl::StoreOp, thl::AtomicAddOp>(op) && !emit_op(&op)) return rollback();
    }

    body << indent << "bool _vec4_ok = true;\n";
    auto emit_g = [&](Value p, const Vec4Guard &g) {
      std::string pn = resolve_ptr(p), u_ptr = fmt_off(g.ptr_bases, g.ptr_ars);
      body << indent << "_vec4_ok = _vec4_ok && ((reinterpret_cast<uintptr_t>(" << pn << " + " << u_ptr << ") & " << vec4_align_mask(g.pdt) << ") == 0);\n";
      if (g.lim) {
        std::string u_mask = fmt_off(g.mask_bases, g.mask_ars);
        body << indent << "_vec4_ok = _vec4_ok && ((" << u_mask << ") >= 0) && ((" << u_mask
             << " + " << max_tile_elems << ") <= static_cast<int64_t>(" << env[g.lim].name << "));\n";
      }
    };
    for (size_t i = 0; i < loads.size(); ++i) emit_g(loads[i].getBase(), guards[i]);
    for (size_t i = 0; i < stores.size(); ++i) emit_g(stores[i].getBase(), guards[loads.size() + i]);

    const int64_t vec4_iters = max_tile_elems / 4;
    const bool allow_unroll = (spec.arch == AmdArch::Gfx942 || spec.arch == AmdArch::Gfx90a);
    const int64_t unroll =
        (allow_unroll && vec4_iters >= 4 * block_x &&
         (vec4_iters % (4 * block_x)) == 0)
            ? 4
            : ((allow_unroll && vec4_iters >= 2 * block_x &&
                (vec4_iters % (2 * block_x)) == 0)
                   ? 2
                   : 1);
    auto ptr_aliases_any_load = [&](Value st_base) -> bool {
      std::string sn = resolve_ptr(st_base);
      for (auto ld : loads) {
        if (resolve_ptr(ld.getBase()) == sn) return true;
      }
      return false;
    };
    bool any_store_aliases_load = false;
    for (auto st : stores) {
      if (ptr_aliases_any_load(st.getBase())) { any_store_aliases_load = true; break; }
    }

    auto scalar_env = env;
    body << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(_vec4_ok))) {\n";
    if (unroll > 1) {
      auto emit_unrolled_vec4 = [&](bool use_nt_rw) -> bool {
        const bool single_step = (vec4_iters == unroll * block_x);
        if (!single_step) {
          body << indent << "  for (int32_t _vb = 0; _vb < " << vec4_iters << "; _vb += " << (unroll * block_x) << ") {\n";
          indent += "    ";
        } else {
          body << indent << "  {\n";
          indent += "    ";
        }
        SmallVector<std::string, 4> vc_names;
        for (int64_t u = 0; u < unroll; ++u) {
          std::string vc = "_vc_" + std::to_string(u);
          body << indent << "const int32_t " << vc << " = " << (single_step ? "" : "_vb + ")
               << "static_cast<int32_t>(threadIdx.x)" << (u > 0 ? (" + " + std::to_string(u * block_x)) : "") << ";\n";
          vc_names.push_back(vc);
        }
        SmallVector<llvm::DenseMap<Value, std::array<std::string, 4>>, 4> v4s(unroll);
        auto l4_u = [&](int64_t u, Value v, int k) {
          auto it = v4s[u].find(v);
          return it != v4s[u].end() ? it->second[k] : (env.count(v) ? env[v].name : "0.0f");
        };
        for (Operation &op : blk.without_terminator()) {
          if (op.getNumResults() > 0 && env.count(op.getResult(0))) continue;
          if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op)) {
            for (int64_t u = 0; u < unroll; ++u) {
              std::array<std::string, 4> ls;
              for (int k = 0; k < 4; ++k) {
                ls[k] = fresh("a4_");
                body << indent << "const int32_t " << ls[k] << " = (" << vc_names[u] << " * 4 + " << k << ") + " << ar.getStart() << ";\n";
              }
              v4s[u][ar.getResult()] = ls;
            }
          } else if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
            SmallVector<Value, 4> bases; int64_t ars = 0; split_ar(ld.getOffset(), bases, ars);
            Type pty; std::string pn = resolve_ptr(ld.getBase(), &pty);
            ScalarDType pdt = to_scalar_dtype(pty);
            Type et = mlir::cast<RankedTensorType>(ld.getResult().getType()).getElementType();
            std::string off_str = fmt_off(bases, ars);
            if (pdt == ScalarDType::F32) {
              for (int64_t u = 0; u < unroll; ++u) {
                std::string f4 = fresh("f4_");
                if (use_nt_rw) {
                  body << indent << "const tenon_f4_t " << f4 << " = __builtin_nontemporal_load(reinterpret_cast<const tenon_f4_t*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4));\n";
                  v4s[u][ld.getResult()] = {f4 + "[0]", f4 + "[1]", f4 + "[2]", f4 + "[3]"};
                } else {
                  body << indent << "const float4 " << f4 << " = *reinterpret_cast<const float4*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4);\n";
                  v4s[u][ld.getResult()] = {f4 + ".x", f4 + ".y", f4 + ".z", f4 + ".w"};
                }
              }
            } else {
              const bool is_bf16_ptr = (pdt == ScalarDType::BF16);
              const char *mem_t = is_bf16_ptr ? "uint16_t" : "_Float16";
              for (int64_t u = 0; u < unroll; ++u) {
                std::string un = fresh("u2_");
                if (use_nt_rw) {
                  body << indent << "union { tenon_u2_t v; uint2 u; " << mem_t << " h[4]; } " << un << "; " << un << ".v = __builtin_nontemporal_load(reinterpret_cast<const tenon_u2_t*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4));\n";
                } else {
                  body << indent << "union { uint2 u; " << mem_t << " h[4]; } " << un << "; " << un << ".u = *reinterpret_cast<const uint2*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4);\n";
                }
                if (et.isF32()) {
                  std::array<std::string, 4> ls;
                  for (int k = 0; k < 4; ++k) {
                    ls[k] = fresh("h4_");
                    body << indent << "const float " << ls[k] << " = " << (is_bf16_ptr ? "bf16_to_f32(" : "static_cast<float>(") << un << ".h[" << k << "]);\n";
                  }
                  v4s[u][ld.getResult()] = ls;
                } else {
                  v4s[u][ld.getResult()] = {un + ".h[0]", un + ".h[1]", un + ".h[2]", un + ".h[3]"};
                }
              }
            }
          }
        }
        for (Operation &op : blk.without_terminator()) {
          if (op.getNumResults() > 0 && env.count(op.getResult(0))) continue;
          if (mlir::isa<thl::ArangeOp, thl::LoadOp>(op)) continue;
          if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) {
            SmallVector<Value, 4> bases; int64_t ars = 0; split_ar(st.getOffset(), bases, ars);
            Type pty; std::string pn = resolve_ptr(st.getBase(), &pty);
            ScalarDType pdt = to_scalar_dtype(pty);
            HipExpr vdesc = make_desc(st.getValue().getType(), true, "");
            std::string off_str = fmt_off(bases, ars);
            for (int64_t u = 0; u < unroll; ++u) {
              if (pdt == ScalarDType::F32) {
                if (use_nt_rw) {
                  std::string ntv = fresh("nt4_");
                  body << indent << "const tenon_f4_t " << ntv << " = {" << l4_u(u, st.getValue(), 0) << ", " << l4_u(u, st.getValue(), 1)
                       << ", " << l4_u(u, st.getValue(), 2) << ", " << l4_u(u, st.getValue(), 3) << "};\n"
                       << indent << "__builtin_nontemporal_store(" << ntv << ", reinterpret_cast<tenon_f4_t*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4));\n";
                } else {
                  body << indent << "*reinterpret_cast<float4*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4) = make_float4("
                       << l4_u(u, st.getValue(), 0) << ", " << l4_u(u, st.getValue(), 1) << ", " << l4_u(u, st.getValue(), 2) << ", " << l4_u(u, st.getValue(), 3) << ");\n";
                }
              } else {
                std::string un = fresh("su2_");
                const char *mem_t = (pdt == ScalarDType::BF16) ? "uint16_t" : "_Float16";
                body << indent << "union { uint2 u; tenon_u2_t v; " << mem_t << " h[4]; } " << un << ";\n";
                for (int k = 0; k < 4; ++k) {
                  body << indent << un << ".h[" << k << "] = " << st_cast(l4_u(u, st.getValue(), k), vdesc, pty) << ";\n";
                }
                if (use_nt_rw) {
                  body << indent << "__builtin_nontemporal_store(" << un << ".v, reinterpret_cast<tenon_u2_t*>("
                       << pn << " + " << off_str << " + " << vc_names[u] << " * 4));\n";
                } else {
                  body << indent << "*reinterpret_cast<uint2*>(" << pn << " + " << off_str << " + " << vc_names[u] << " * 4) = " << un << ".u;\n";
                }
              }
            }
          } else if (auto sp = mlir::dyn_cast<thl::SplatOp>(op)) {
            for (int64_t u = 0; u < unroll; ++u) { std::string s = l4_u(u, sp.getInput(), 0); v4s[u][sp.getResult()] = {s, s, s, s}; }
          } else if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op)) {
            std::string s = render_const(cst);
            for (int64_t u = 0; u < unroll; ++u) v4s[u][cst.getResult()] = {s, s, s, s};
          } else if (op.getNumResults() == 1) {
            std::string ct = mlir_elem_ctype(op.getResult(0).getType());
            for (int64_t u = 0; u < unroll; ++u) {
              std::array<std::string, 4> ls;
              for (int k = 0; k < 4; ++k) {
                SmallVector<std::string, 4> opnds; for (Value v : op.getOperands()) opnds.push_back(l4_u(u, v, k));
                std::string e = render_alu_math(&op, opnds); if (e.empty()) return false;
                ls[k] = fresh("s4_"); body << indent << "const " << ct << " " << ls[k] << " = " << e << ";\n";
              }
              v4s[u][op.getResult(0)] = ls;
            }
          } else return false;
        }
        indent.resize(indent.size() - 4); body << indent << "}\n";
        return true;
      };
      if (spec.arch == AmdArch::Gfx942 && !any_store_aliases_load) {
        body << indent << "  if (__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<int64_t>(gridDim.x) * " << max_tile_elems << "LL >= (32LL << 20)))) {\n";
        indent += "  ";
        if (!emit_unrolled_vec4(true)) return rollback();
        indent.resize(indent.size() - 2);
        body << indent << "  } else {\n";
        indent += "  ";
        if (!emit_unrolled_vec4(false)) return rollback();
        indent.resize(indent.size() - 2);
        body << indent << "  }\n";
      } else {
        if (!emit_unrolled_vec4(false)) return rollback();
      }
    } else {
      body << indent << "  for (int32_t _vc = static_cast<int32_t>(threadIdx.x); _vc < " << vec4_iters << "; _vc += " << block_x << ") {\n";
      indent += "    ";
      llvm::DenseMap<Value, std::array<std::string, 4>> v4;
      auto l4 = [&](Value v, int k) { auto it = v4.find(v); return it != v4.end() ? it->second[k] : (env.count(v) ? env[v].name : "0.0f"); };
      for (Operation &op : blk.without_terminator()) {
        if (op.getNumResults() > 0 && env.count(op.getResult(0))) continue;
        if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op)) {
          std::array<std::string, 4> ls;
          for (int k = 0; k < 4; ++k) { ls[k] = fresh("a4_"); body << indent << "const int32_t " << ls[k] << " = (_vc * 4 + " << k << ") + " << ar.getStart() << ";\n"; }
          v4[ar.getResult()] = ls;
        } else if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
          SmallVector<Value, 4> bases; int64_t ars = 0; split_ar(ld.getOffset(), bases, ars);
          Type pty; std::string pn = resolve_ptr(ld.getBase(), &pty);
          ScalarDType pdt = to_scalar_dtype(pty);
          Type et = mlir::cast<RankedTensorType>(ld.getResult().getType()).getElementType();
          if (pdt == ScalarDType::F32) {
            std::string f4 = fresh("f4_");
            body << indent << "const float4 " << f4 << " = *reinterpret_cast<const float4*>(" << pn << " + " << fmt_off(bases, ars) << " + _vc * 4);\n";
            v4[ld.getResult()] = {f4 + ".x", f4 + ".y", f4 + ".z", f4 + ".w"};
          } else {
            std::string un = fresh("u2_");
            const bool is_bf16_ptr = (pdt == ScalarDType::BF16);
            const char *mem_t = is_bf16_ptr ? "uint16_t" : "_Float16";
            body << indent << "union { uint2 u; " << mem_t << " h[4]; } " << un << "; " << un << ".u = *reinterpret_cast<const uint2*>(" << pn << " + " << fmt_off(bases, ars) << " + _vc * 4);\n";
            if (et.isF32()) {
              std::array<std::string, 4> ls;
              for (int k = 0; k < 4; ++k) {
                ls[k] = fresh("h4_");
                body << indent << "const float " << ls[k] << " = " << (is_bf16_ptr ? "bf16_to_f32(" : "static_cast<float>(") << un << ".h[" << k << "]);\n";
              }
              v4[ld.getResult()] = ls;
            } else {
              v4[ld.getResult()] = {un + ".h[0]", un + ".h[1]", un + ".h[2]", un + ".h[3]"};
            }
          }
        } else if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) {
          const bool use_nt_store = false;
          SmallVector<Value, 4> bases; int64_t ars = 0; split_ar(st.getOffset(), bases, ars);
          Type pty; std::string pn = resolve_ptr(st.getBase(), &pty);
          ScalarDType pdt = to_scalar_dtype(pty);
          HipExpr vdesc = make_desc(st.getValue().getType(), true, "");
          if (pdt == ScalarDType::F32) {
            if (use_nt_store) {
              std::string ntv = fresh("nt4_");
              body << indent << "const tenon_f4_t " << ntv << " = {" << l4(st.getValue(), 0) << ", " << l4(st.getValue(), 1)
                   << ", " << l4(st.getValue(), 2) << ", " << l4(st.getValue(), 3) << "};\n"
                   << indent << "__builtin_nontemporal_store(" << ntv << ", reinterpret_cast<tenon_f4_t*>(" << pn << " + " << fmt_off(bases, ars) << " + _vc * 4));\n";
            } else {
              body << indent << "*reinterpret_cast<float4*>(" << pn << " + " << fmt_off(bases, ars) << " + _vc * 4) = make_float4("
                   << l4(st.getValue(), 0) << ", " << l4(st.getValue(), 1) << ", " << l4(st.getValue(), 2) << ", " << l4(st.getValue(), 3) << ");\n";
            }
          } else {
            std::string un = fresh("su2_");
            const char *mem_t = (pdt == ScalarDType::BF16) ? "uint16_t" : "_Float16";
            body << indent << "union { uint2 u; " << mem_t << " h[4]; } " << un << ";\n";
            for (int k = 0; k < 4; ++k) {
              body << indent << un << ".h[" << k << "] = " << st_cast(l4(st.getValue(), k), vdesc, pty) << ";\n";
            }
            if (use_nt_store) {
              body << indent << "__builtin_nontemporal_store(__builtin_bit_cast(tenon_u2_t, " << un << ".u), reinterpret_cast<tenon_u2_t*>("
                   << pn << " + " << fmt_off(bases, ars) << " + _vc * 4));\n";
            } else {
              body << indent << "*reinterpret_cast<uint2*>(" << pn << " + " << fmt_off(bases, ars) << " + _vc * 4) = " << un << ".u;\n";
            }
          }
        } else if (auto sp = mlir::dyn_cast<thl::SplatOp>(op)) { std::string s = l4(sp.getInput(), 0); v4[sp.getResult()] = {s, s, s, s}; }
        else if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op)) { std::string s = render_const(cst); v4[cst.getResult()] = {s, s, s, s}; }
        else if (op.getNumResults() == 1) {
          std::string ct = mlir_elem_ctype(op.getResult(0).getType()); std::array<std::string, 4> ls;
          for (int k = 0; k < 4; ++k) {
            SmallVector<std::string, 4> opnds; for (Value v : op.getOperands()) opnds.push_back(l4(v, k));
            std::string e = render_alu_math(&op, opnds); if (e.empty()) return rollback();
            ls[k] = fresh("s4_"); body << indent << "const " << ct << " " << ls[k] << " = " << e << ";\n";
          }
          v4[op.getResult(0)] = ls;
        } else return rollback();
      }
      indent.resize(indent.size() - 2); body << indent << "}\n";
    }
    indent.resize(indent.size() - 2); body << indent << "} else {\n";
    indent += "  "; env = std::move(scalar_env);
    for (Operation &op : blk.without_terminator()) if (!(op.getNumResults() > 0 && env.count(op.getResult(0))) && !emit_op(&op)) return rollback();
    indent.resize(indent.size() - 2); body << indent << "}\n";
    return true;
  }

  template <typename CombFn>
  void emit_blk_red_final(const std::string &kind, const std::string &red_t, const std::string &acc, const std::string &ai,
                          const HipExpr &out, const std::string &rname, bool is_idx, bool is_bool, CombFn &&comb) {
    const int64_t waves = std::max<int64_t>(1, block_x / 64);
    body << indent << "for (int _off = 32; _off >= 1; _off >>= 1) {\n";
    if (red_t == "int64_t") {
      body << indent << "  uint32_t _lo = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(" << acc << ") & 0xffffffffu), _off, 64), "
           << "_hi = __shfl_xor(static_cast<uint32_t>(static_cast<uint64_t>(" << acc << ") >> 32), _off, 64);\n"
           << indent << "  int64_t _ov = static_cast<int64_t>(static_cast<uint64_t>(_lo) | (static_cast<uint64_t>(_hi) << 32));\n";
    } else body << indent << "  " << red_t << " _ov = __shfl_xor(" << acc << ", _off, 64);\n";
    if (is_idx) {
      std::string cmp = (kind == "argmax") ? ("(_ov > " + acc + " || (_ov == " + acc + " && _oi < " + ai + "))")
                                           : ("(_ov < " + acc + " || (_ov == " + acc + " && _oi < " + ai + "))");
      body << indent << "  int32_t _oi = __shfl_xor(" << ai << ", _off, 64); bool _tk = " << cmp << "; " << acc << " = _tk ? _ov : " << acc << "; " << ai << " = _tk ? _oi : " << ai << ";\n";
    } else body << indent << "  " << acc << " = " << comb("_ov") << ";\n";
    body << indent << "}\n";
    if (waves > 1) {
      std::string arr = (red_t == "int64_t") ? "_s_red_i64"
                      : ((is_bool || red_t == "int32_t") ? "_s_red_i"
                      : ((red_t == "double") ? "_s_red_d" : "_s_red_f"));
      body << indent << "if ((threadIdx.x & 63) == 0) { " << arr << "[threadIdx.x >> 6] = "
           << acc << "; " << (is_idx ? ("_s_red_i[threadIdx.x >> 6] = " + ai + "; ") : "") << "}\n"
           << indent << "__syncthreads();\n"
           << indent << acc << " = static_cast<" << red_t << ">(" << arr << "[0]);\n";
      if (is_idx) body << indent << ai << " = _s_red_i[0];\n";
      body << indent << "#pragma unroll\n"
           << indent << "for (int32_t _w = 1; _w < " << waves << "; ++_w) {\n";
      if (is_idx) {
        std::string cmp = (kind == "argmax") ? ("(_wv > " + acc + " || (_wv == " + acc + " && _wi < " + ai + "))")
                                             : ("(_wv < " + acc + " || (_wv == " + acc + " && _wi < " + ai + "))");
        body << indent << "  " << red_t << " _wv = static_cast<" << red_t << ">(" << arr << "[_w]); int32_t _wi = _s_red_i[_w]; bool _tk = " << cmp
             << "; " << acc << " = _tk ? _wv : " << acc << "; " << ai << " = _tk ? _wi : " << ai << ";\n";
      } else body << indent << "  " << acc << " = " << comb("static_cast<" + red_t + ">(" + arr + "[_w])") << ";\n";
      body << indent << "}\n"
           << indent << "const " << out.ctype << " " << rname << " = "
           << (is_idx ? ("static_cast<" + out.ctype + ">(" + ai + ")") : (is_bool ? ("(" + acc + " != 0)") : from_f32_expr(acc, out))) << ";\n"
           << indent << "__syncthreads();\n";
    } else {
      body << indent << "const " << out.ctype << " " << rname << " = "
           << (is_idx ? ("static_cast<" + out.ctype + ">(" + ai + ")") : (is_bool ? ("(" + acc + " != 0)") : from_f32_expr(acc, out))) << ";\n";
    }
  }

  bool emit_reduce_vec4_fast_path(Region &reg) {
    if (!needs_lds_reduce || max_tile_elems < 4 || (max_tile_elems % 4) != 0) return false;
    SmallVector<scf::ForOp, 2> fors; SmallVector<thl::ReduceOp, 2> reds; SmallVector<thl::StoreOp, 2> stores; bool bad = false;
    entry.walk([&](Operation *op) {
      if (mlir::isa<scf::IfOp, thl::AtomicAddOp, thl::BroadcastOp, thl::PermuteOp>(op)) bad = true;
      for (Type t : op->getResultTypes()) if (auto rt = mlir::dyn_cast<RankedTensorType>(t); rt && rt.getRank() >= 2) bad = true;
      if (auto f = mlir::dyn_cast<scf::ForOp>(op)) fors.push_back(f);
      else if (auto r = mlir::dyn_cast<thl::ReduceOp>(op)) reds.push_back(r);
      else if (auto s = mlir::dyn_cast<thl::StoreOp>(op)) stores.push_back(s);
    });
    if (bad || fors.size() > 1 || reds.size() != 1 || stores.size() != 1) return false;
    thl::ReduceOp red = reds[0]; std::string kind = red.getKind().str(); bool is_idx = (kind == "argmax" || kind == "argmin");
    if ((is_idx && !fors.empty()) || (kind != "sum" && kind != "max" && kind != "min" && kind != "prod" && !is_idx)) return false;

    Block &blk = reg.front(); Block *red_blk = fors.empty() ? &blk : &fors[0].getRegion().front();
    SmallVector<thl::LoadOp, 4> r_loads; SmallVector<Operation *, 8> alu_ops; Operation *comb_op = nullptr;
    for (Operation &op : red_blk->without_terminator()) {
      if (mlir::isa<thl::ArangeOp, thl::SplatOp, arith::ConstantOp>(op)) continue;
      if (auto l = mlir::dyn_cast<thl::LoadOp>(op)) {
        if (mlir::isa<RankedTensorType>(l.getResult().getType())) r_loads.push_back(l);
        else if (!fors.empty()) return false;
      }
      else if (!fors.empty() && (&op == fors[0].getRegion().front().getTerminator()->getOperand(0).getDefiningOp())) comb_op = &op;
      else if (!mlir::isa<thl::ReduceOp>(op) && op.getNumResults() == 1 && mlir::isa<RankedTensorType>(op.getResult(0).getType())) alu_ops.push_back(&op);
    }
    if (r_loads.empty() || r_loads.size() > 4 || alu_ops.size() > 24) return false;
    SmallVector<ScalarDType, 4> r_pdts; SmallVector<Type, 4> r_ets;
    for (auto l : r_loads) {
      Type pty; resolve_ptr(l.getBase(), &pty);
      auto rt = mlir::dyn_cast<RankedTensorType>(l.getResult().getType());
      ScalarDType pdt = to_scalar_dtype(pty);
      if (!rt || !is_vec4_dtype_pair(pdt, rt.getElementType())) return false;
      r_pdts.push_back(pdt);
      r_ets.push_back(rt.getElementType());
    }
    for (Operation *a : alu_ops)
      if (!mlir::isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::NegFOp,
                     arith::MaximumFOp, arith::MinimumFOp, arith::ExtFOp, arith::TruncFOp,
                     arith::CmpFOp, arith::SelectOp,
                     math::AbsFOp, math::ExpOp, math::ExpM1Op, math::LogOp, math::Log1pOp,
                     math::SqrtOp, math::RsqrtOp, math::TanhOp>(a)) return false;

    auto const_f64 = [](Value v) -> std::optional<double> {
      if ((v = unwrap_splat(v))) if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto fa = mlir::dyn_cast<FloatAttr>(c.getValue())) return fa.getValue().convertToDouble();
        if (auto da = mlir::dyn_cast<DenseElementsAttr>(c.getValue()); da && da.isSplat()) return da.getSplatValue<APFloat>().convertToDouble();
      }
      return std::nullopt;
    };
    auto id_ok = [&](Value v) { auto d = const_f64(v); return d && ((kind == "sum" && *d == 0.0) || (kind == "prod" && *d == 1.0) || ((kind == "max" || kind == "argmax") && *d <= -1e30) || ((kind == "min" || kind == "argmin") && *d >= 1e30)); };
    SmallVector<SmallVector<Value, 4>, 4> p_bases_list(r_loads.size());
    Value shared_lim; bool first_has_mask = false;
    for (size_t li = 0; li < r_loads.size(); ++li) {
      auto l = r_loads[li];
      int64_t p_ars = 0, m_ars = 0; SmallVector<Value, 4> m_bases; Value l_lim;
      if (!split_ar(l.getOffset(), p_bases_list[li], p_ars) || p_ars != 0) return false;
      if (l.getMask()) {
        if (!parse_lt_mask(l.getMask(), m_bases, m_ars, l_lim) || m_ars != 0) return false;
        if (l.getOther() && !id_ok(l.getOther()) && r_loads.size() == 1) return false;
        if (l.getOther() && r_loads.size() > 1) {
          auto od = const_f64(l.getOther());
          if (!od || *od != 0.0) return false;
        }
      }
      if (li == 0) { shared_lim = l_lim; first_has_mask = static_cast<bool>(l.getMask()); }
      else if (static_cast<bool>(l.getMask()) != first_has_mask || l_lim != shared_lim) return false;
    }
    Value lim = shared_lim;
    Value iv = fors.empty() ? Value() : fors[0].getInductionVar();
    if (!fors.empty()) {
      if (fors[0].getInitArgs().size() != 1 || red.getInput() != fors[0].getResult(0) || !comb_op || !id_ok(fors[0].getInitArgs()[0])) return false;
      bool comb_ok = (kind == "sum" && mlir::isa<arith::AddFOp>(comb_op)) || (kind == "max" && mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(comb_op)) ||
                     (kind == "min" && mlir::isa<arith::MinimumFOp, arith::MinNumFOp>(comb_op)) || (kind == "prod" && mlir::isa<arith::MulFOp>(comb_op));
      if (!comb_ok || lim != fors[0].getUpperBound()) return false;
      for (size_t li = 0; li < r_loads.size(); ++li)
        if (!llvm::any_of(p_bases_list[li], [&](Value v) { return v == iv; })) return false;
    }
    std::string saved_body = body.str(); auto saved_env = env; int saved_next = next_id;
    auto rollback = [&]() { body.str(saved_body); body.clear(); body.seekp(0, std::ios::end); env = std::move(saved_env); next_id = saved_next; indent = "  "; return false; };
    bool hit_red = false;
    for (Operation &op : blk.without_terminator()) {
      if (&op == red.getOperation()) { hit_red = true; break; }
      if (!fors.empty() && &op == fors[0].getOperation()) continue;
      bool is_vec = llvm::any_of(op.getOperands(), [](Value v) { return mlir::isa<RankedTensorType>(v.getType()); }) ||
                    llvm::any_of(op.getResultTypes(), [](Type t) { return mlir::isa<RankedTensorType>(t); });
      if (!is_vec && !mlir::isa<thl::StoreOp, thl::AtomicAddOp>(op) && !emit_op(&op)) return rollback();
    }
    if (!hit_red) return rollback();
    Value fin_v = alu_ops.empty() ? r_loads[0].getResult() : alu_ops.back()->getResult(0);
    HipExpr fin_desc = make_desc(fin_v.getType(), false, "");
    auto eval_lane = [&](const SmallVector<std::string, 4> &x_es) -> std::string {
      llvm::DenseMap<Value, std::string> lm;
      for (size_t li = 0; li < r_loads.size(); ++li) lm[r_loads[li].getResult()] = x_es[li];
      for (Operation *a : alu_ops) {
        SmallVector<std::string, 4> opnds;
        for (Value ov : a->getOperands()) {
          Value u = unwrap_splat(ov);
          if (lm.count(ov)) opnds.push_back(lm[ov]); else if (env.count(u)) opnds.push_back(env[u].name);
          else if (auto c = u ? u.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp()) opnds.push_back(render_const(c));
          else return "";
        }
        std::string e = render_alu_math(a, opnds); if (e.empty()) return ""; lm[a->getResult(0)] = e;
      }
      return to_f32_expr(alu_ops.empty() ? x_es[0] : lm[alu_ops.back()->getResult(0)], fin_desc);
    };
    SmallVector<std::string, 4> dummy_xs;
    for (size_t li = 0; li < r_loads.size(); ++li) dummy_xs.push_back("_x" + std::to_string(li));
    if (eval_lane(dummy_xs).empty()) return rollback();

    std::string lim_e = lim ? ("static_cast<int64_t>(" + env[lim].name + ")") : std::to_string(max_tile_elems);
    std::string g_cond = "(" + lim_e + " > 0)" + (!fors.empty() ? (" && (" + env[fors[0].getLowerBound()].name + " == 0)") : "");
    SmallVector<std::string, 4> ptrs, base_es;
    for (size_t li = 0; li < r_loads.size(); ++li) {
      std::string pn = resolve_ptr(r_loads[li].getBase()), be = fmt_off(p_bases_list[li], 0, iv);
      ptrs.push_back(pn); base_es.push_back(be);
      g_cond += " && ((reinterpret_cast<uintptr_t>(" + pn + " + " + be + ") & " + std::to_string(vec4_align_mask(r_pdts[li])) + ") == 0)";
    }
    auto scalar_env = env;
    body << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << g_cond << "))) {\n"; indent += "  ";
    std::string r_acc = fresh("rf_"), r_idx = fresh("ri_");
    auto comb_f = [&](const std::string &a, const std::string &v) {
      return (kind == "max" || kind == "argmax") ? ("fmaxf(" + a + ", " + v + ")")
           : ((kind == "min" || kind == "argmin") ? ("fminf(" + a + ", " + v + ")")
           : ((kind == "prod") ? ("(" + a + " * " + v + ")") : ("(" + a + " + " + v + ")")));
    };
    auto emit_step = [&](const SmallVector<std::string, 4> &vs, const std::string &ix) {
      if (is_idx) body << indent << "  { float _ev = " << eval_lane(vs) << "; bool _tk = (_ev " << (kind == "argmax" ? ">" : "<") << " " << r_acc
                       << "); " << r_acc << " = _tk ? _ev : " << r_acc << "; " << r_idx << " = _tk ? static_cast<int32_t>(" << ix << ") : " << r_idx << "; }\n";
      else body << indent << "  " << r_acc << " = " << comb_f(r_acc, eval_lane(vs)) << ";\n";
    };
    body << indent << "float " << r_acc << " = " << red_id(is_idx ? (kind == "argmax" ? "max" : "min") : kind, "float", false, false) << ";\n";
    if (is_idx) body << indent << "int32_t " << r_idx << " = 0;\n";
    std::string lim_cap = fors.empty() ? ("(((" + lim_e + ") < " + std::to_string(max_tile_elems) + ") ? (" + lim_e + ") : " + std::to_string(max_tile_elems) + "LL)") : lim_e;
    body << indent << "const int64_t _nlim = " << lim_cap << ", _n4 = _nlim / 4;\n";
    for (size_t li = 0; li < r_loads.size(); ++li) {
      body << indent << "const " << ptr_ctype(r_pdts[li]) << "* __restrict__ _rp" << li << " = " << ptrs[li] << " + " << base_es[li] << ";\n";
    }
    body << indent << "for (int64_t _vc = static_cast<int64_t>(threadIdx.x); _vc < _n4; _vc += " << block_x << ") {\n";
    SmallVector<std::array<std::string, 4>, 4> vec_comps(r_loads.size());
    for (size_t li = 0; li < r_loads.size(); ++li) {
      if (r_pdts[li] == ScalarDType::F32) {
        std::string vn = "_v4_" + std::to_string(li);
        body << indent << "  const float4 " << vn << " = *reinterpret_cast<const float4*>(_rp" << li << " + _vc * 4);\n";
        vec_comps[li] = {vn + ".x", vn + ".y", vn + ".z", vn + ".w"};
      } else {
        const bool is_bf16_ptr = (r_pdts[li] == ScalarDType::BF16);
        const char *mem_t = is_bf16_ptr ? "uint16_t" : "_Float16";
        std::string un = "_u2_" + std::to_string(li);
        body << indent << "  union { uint2 u; " << mem_t << " h[4]; } " << un << "; " << un << ".u = *reinterpret_cast<const uint2*>(_rp" << li << " + _vc * 4);\n";
        for (int k = 0; k < 4; ++k) {
          std::string raw = un + ".h[" + std::to_string(k) + "]";
          vec_comps[li][k] = r_ets[li].isF32() ? ((is_bf16_ptr ? "bf16_to_f32(" : "static_cast<float>(") + raw + ")") : raw;
        }
      }
    }
    for (int k = 0; k < 4; ++k) {
      SmallVector<std::string, 4> ks;
      for (size_t li = 0; li < r_loads.size(); ++li) ks.push_back(vec_comps[li][k]);
      emit_step(ks, "_vc * 4 + " + std::to_string(k));
    }
    body << indent << "}\n" << indent << "for (int64_t _tc = _n4 * 4 + static_cast<int64_t>(threadIdx.x); _tc < _nlim; _tc += " << block_x << ") {\n";
    SmallVector<std::string, 4> tail_xs;
    for (size_t li = 0; li < r_loads.size(); ++li) {
      std::string tr = "_rp" + std::to_string(li) + "[_tc]";
      tail_xs.push_back((r_pdts[li] == ScalarDType::F32) ? tr
                        : (r_ets[li].isF32() ? ((r_pdts[li] == ScalarDType::BF16 ? "bf16_to_f32(" : "static_cast<float>(") + tr + ")") : tr));
    }
    emit_step(tail_xs, "_tc"); body << indent << "}\n";
    HipExpr out = make_desc(red.getResult().getType(), false, fresh("red4_"));
    emit_blk_red_final(kind, "float", r_acc, r_idx, out, out.name, is_idx, false, [&](const std::string &r) { return comb_f(r_acc, r); });
    env[red.getResult()] = out; bool past_red = false;
    for (Operation &op : blk.without_terminator()) { if (&op == red.getOperation()) { past_red = true; continue; } if (past_red && !emit_op(&op)) return rollback(); }
    indent.resize(indent.size() - 2); body << indent << "} else {\n"; indent += "  "; env = std::move(scalar_env);
    for (Operation &op : blk.without_terminator()) if (!(op.getNumResults() > 0 && env.count(op.getResult(0))) && !emit_op(&op)) return rollback();
    indent.resize(indent.size() - 2); body << indent << "}\n"; return true;
  }

  bool emit_wave64_reduce(thl::ReduceOp red) {
    HipExpr in = env[red.getInput()]; Type rty = red.getResult().getType();
    std::string kind = red.getKind().str(), rname = fresh("red_");
    HipExpr out = make_desc(rty, mlir::isa<RankedTensorType>(rty), rname);
    const bool is_idx = (kind == "argmax" || kind == "argmin");

    if (auto rt = mlir::dyn_cast<RankedTensorType>(red.getInput().getType());
        rt && rt.getRank() >= 2 && mlir::isa<RankedTensorType>(rty)) {
      int64_t ax = red.getAxis(), outer = 1, rdim = rt.getDimSize(ax), inner = 1;
      for (int64_t d = 0; d < ax; ++d) outer *= rt.getDimSize(d);
      for (int64_t d = ax + 1; d < rt.getRank(); ++d) inner *= rt.getDimSize(d);
      std::string sname = fresh("_s_st_");
      body << indent << "float *" << sname << " = reinterpret_cast<float*>(_s_nd_stage);\n"
           << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
           << indent << "  int32_t _ln = _ti * " << block_x << " + static_cast<int32_t>(threadIdx.x);\n"
           << indent << "  if (_ln < " << in.num_elems << ") " << sname << "[_ln] = " << to_f32_expr(lane_ref(in), in) << ";\n}\n"
           << indent << "__syncthreads();\n" << indent << decl_lhs(out, rname) << ";\n"
           << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
           << indent << "  int32_t _ln = _ti * " << block_x << " + static_cast<int32_t>(threadIdx.x);\n"
           << indent << "  if (_ln < " << (outer * inner) << ") {\n"
           << indent << "    int32_t _o = _ln / " << inner << ", _i = _ln % " << inner << ";\n"
           << indent << "    float _ac = " << red_id(is_idx ? (kind == "argmax" ? "max" : "min") : kind, "float", false, false) << "; int64_t _bi = 0;\n"
           << indent << "    for (int32_t _k = 0; _k < " << rdim << "; ++_k) {\n"
           << indent << "      float _vv = " << sname << "[(_o * " << rdim << " + _k) * " << inner << " + _i];\n";
      if (is_idx) body << indent << "      bool _tk = (_vv " << (kind == "argmax" ? ">" : "<") << " _ac); _ac = _tk ? _vv : _ac; _bi = _tk ? _k : _bi;\n";
      else if (kind == "max") body << indent << "      _ac = fmaxf(_ac, _vv);\n";
      else if (kind == "min") body << indent << "      _ac = fminf(_ac, _vv);\n";
      else if (kind == "prod") body << indent << "      _ac *= _vv;\n";
      else body << indent << "      _ac += _vv;\n";
      body << indent << "    }\n" << indent << "    " << (tpt == 1 ? rname : rname + "[_ti]") << " = "
           << (is_idx ? ("static_cast<" + out.ctype + ">(_bi)") : from_f32_expr("_ac", out)) << ";\n  }\n}\n" << indent << "__syncthreads();\n";
      env[red.getResult()] = out; return true;
    }

    const bool is_bool = !is_idx && (out.ctype == "bool" || kind == "any" || kind == "all");
    std::string red_t = is_idx ? ((in.ctype == "double") ? "double" : "float")
                               : (is_bool ? "int32_t" : ((out.is_bf16 || out.is_f16) ? "float" : out.ctype));
    std::string acc = fresh("ra_"), ai = fresh("ri_");
    auto comb = [&](const std::string &r) -> std::string {
      std::string k = is_idx ? (kind == "argmax" ? "max" : "min") : kind;
      if (k == "max") return red_t == "float" ? ("fmaxf(" + acc + ", " + r + ")") : (red_t == "double" ? ("fmax(" + acc + ", " + r + ")") : ("((" + acc + " > " + r + ") ? " + acc + " : " + r + ")"));
      if (k == "min") return red_t == "float" ? ("fminf(" + acc + ", " + r + ")") : (red_t == "double" ? ("fmin(" + acc + ", " + r + ")") : ("((" + acc + " < " + r + ") ? " + acc + " : " + r + ")"));
      if (k == "prod") return "(" + acc + " * " + r + ")";
      if (k == "any" || k == "or") return "(" + acc + " | " + r + ")";
      if (k == "all" || k == "and") return "(" + acc + " & " + r + ")";
      return (k == "xor") ? ("(" + acc + " ^ " + r + ")") : ("(" + acc + " + " + r + ")");
    };
    body << indent << red_t << " " << acc << " = "
         << (is_bool ? (kind == "all" ? "1" : "0") : red_id(is_idx ? (kind == "argmax" ? "max" : "min") : kind, red_t, false, false)) << ";\n";
    if (is_idx) body << indent << "int32_t " << ai << " = 0;\n";
    body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
         << indent << "  int32_t _ln = " << ln_expr() << ";\n"
         << indent << "  if (_ln < " << in.num_elems << ") {\n";
    std::string ev = is_bool ? ("(" + lane_ref(in) + " ? 1 : 0)") : to_f32_expr(lane_ref(in), in);
    if (is_idx) {
      body << indent << "    " << red_t << " _vv = " << ev << "; bool _tk = "
           << (kind == "argmax" ? "(_vv > " + acc + " || (_vv == " + acc + " && _ln < " + ai + "))" : "(_vv < " + acc + " || (_vv == " + acc + " && _ln < " + ai + "))")
           << "; " << acc << " = _tk ? _vv : " << acc << "; " << ai << " = _tk ? _ln : " << ai << ";\n";
    } else body << indent << "    " << acc << " = " << comb(ev) << ";\n";
    body << indent << "  }\n}\n";
    emit_blk_red_final(kind, red_t, acc, ai, out, rname, is_idx, is_bool, comb);
    out.is_vec = false; env[red.getResult()] = out; return true;
  }

  bool emit_nd_reorder(Value input, Type res_ty, Value result, llvm::ArrayRef<int64_t> perm, bool is_bc) {
    HipExpr in = env[input], out = make_desc(res_ty, true, fresh(is_bc ? "bc_" : "pm_"));
    if (is_bc && in.num_elems == 1) {
      body << indent << decl_lhs(out, out.name) << ";\n"; emit_copy(out, in); env[result] = out; return true;
    }
    std::string sname = fresh("_s_nd_");
    body << indent << out.ctype << " *" << sname << " = reinterpret_cast<" << out.ctype << "*>(_s_nd_stage);\n"
         << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
         << indent << "  int32_t _ln = _ti * " << block_x << " + static_cast<int32_t>(threadIdx.x);\n"
         << indent << "  if (_ln < " << in.num_elems << ") " << sname << "[_ln] = static_cast<" << out.ctype << ">(" << lane_ref(in) << ");\n"
         << indent << "}\n" << indent << "__syncthreads();\n" << indent << decl_lhs(out, out.name) << ";\n"
         << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
         << indent << "  int32_t _ln = _ti * " << block_x << " + static_cast<int32_t>(threadIdx.x);\n"
         << indent << "  if (_ln < " << out.num_elems << ") {\n"
         << indent << "    int32_t _rem = _ln, _src = 0" << (is_bc ? ", _str = 1" : "") << ";\n";
    SmallVector<int64_t, 4> in_str(in.shape.size(), 1);
    for (int64_t ax = static_cast<int64_t>(in.shape.size()) - 2; ax >= 0; --ax)
      in_str[ax] = in_str[ax + 1] * std::max<int64_t>(1, in.shape[ax + 1]);
    for (int64_t ax = static_cast<int64_t>(out.shape.size()) - 1; ax >= 0; --ax) {
      int64_t od = std::max<int64_t>(1, out.shape[ax]);
      if (is_bc) {
        int64_t id = (ax < static_cast<int64_t>(in.shape.size())) ? std::max<int64_t>(1, in.shape[ax]) : 1;
        body << indent << "    { int32_t _c = _rem % " << od << "; _rem /= " << od << "; "
             << (id == 1 ? "" : "_src += _c * _str; ") << "_str *= " << id << "; }\n";
      } else {
        int64_t sax = (ax < static_cast<int64_t>(perm.size())) ? perm[ax] : ax;
        int64_t st = (sax < static_cast<int64_t>(in_str.size())) ? in_str[sax] : 1;
        body << indent << "    { int32_t _c = _rem % " << od << "; _rem /= " << od << "; _src += _c * " << st << "; }\n";
      }
    }
    body << indent << "    " << (tpt == 1 ? out.name : out.name + "[_ti]") << " = " << sname << "[_src];\n"
         << indent << "  }\n" << indent << "}\n" << indent << "__syncthreads();\n";
    env[result] = out; return true;
  }

  bool emit_block(Block &blk) { for (Operation &op : blk.without_terminator()) if (!emit_op(&op)) return false; return true; }

  bool emit_op(Operation *op) {
    if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op)) {
      HipExpr d = make_desc(pid.getResult().getType(), false, fresh("pid_"));
      body << indent << "const " << d.ctype << " " << d.name << " = static_cast<" << d.ctype << ">(blockIdx." << (pid.getAxis() == 0 ? "x" : (pid.getAxis() == 1 ? "y" : "z")) << ");\n";
      env[pid.getResult()] = d; return true;
    }
    if (auto np = mlir::dyn_cast<thl::NumProgramsOp>(op)) {
      HipExpr d = make_desc(np.getResult().getType(), false, fresh("np_"));
      body << indent << "const " << d.ctype << " " << d.name << " = static_cast<" << d.ctype << ">(gridDim." << (np.getAxis() == 0 ? "x" : (np.getAxis() == 1 ? "y" : "z")) << ");\n";
      env[np.getResult()] = d; return true;
    }
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op)) {
      HipExpr d = make_desc(cst.getType(), mlir::isa<RankedTensorType>(cst.getType()), fresh("c_")); std::string lit = render_const(cst);
      if (!d.is_vec || tpt == 1) body << indent << "const " << d.ctype << " " << d.name << " = " << lit << ";\n";
      else { body << indent << decl_lhs(d, d.name) << ";\n" << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) " << d.name << "[_ti] = " << lit << ";\n"; }
      env[cst.getResult()] = d; return true;
    }
    if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op)) {
      HipExpr d = make_desc(ar.getResult().getType(), true, fresh("ar_")); body << indent << decl_lhs(d, d.name) << ";\n";
      if (tpt == 1) body << indent << d.name << " = static_cast<" << d.ctype << ">(static_cast<int32_t>(threadIdx.x) + " << ar.getStart() << ");\n";
      else body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) " << d.name << "[_ti] = static_cast<" << d.ctype << ">(" << ln_expr() << " + " << ar.getStart() << ");\n";
      env[ar.getResult()] = d; return true;
    }
    if (auto sp = mlir::dyn_cast<thl::SplatOp>(op)) {
      HipExpr d = make_desc(sp.getResult().getType(), true, fresh("sp_")); body << indent << decl_lhs(d, d.name) << ";\n"; emit_copy(d, env[sp.getInput()]); env[sp.getResult()] = d; return true;
    }
    if (auto ed = mlir::dyn_cast<thl::ExpandDimsOp>(op)) { env[ed.getResult()] = make_desc(ed.getResult().getType(), true, env[ed.getInput()].name); return true; }
    if (auto rs = mlir::dyn_cast<thl::ReshapeOp>(op)) { env[rs.getResult()] = make_desc(rs.getResult().getType(), true, env[rs.getInput()].name); return true; }
    if (auto bc = mlir::dyn_cast<thl::BroadcastOp>(op)) return emit_nd_reorder(bc.getInput(), bc.getResult().getType(), bc.getResult(), {}, true);
    if (auto pm = mlir::dyn_cast<thl::PermuteOp>(op)) return emit_nd_reorder(pm.getInput(), pm.getResult().getType(), pm.getResult(), pm.getDims(), false);
    if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
      Type pty; std::string ptr = resolve_ptr(ld.getBase(), &pty); HipExpr off = env[ld.getOffset()], d = make_desc(ld.getResult().getType(), off.is_vec, fresh("ld_"));
      std::string zr = zero_lit(d.ctype, d.is_bf16);
      if (!d.is_vec) {
        std::string m = ld.getMask() ? env[ld.getMask()].name : "true", o = ld.getOther() ? ("static_cast<" + d.ctype + ">(" + env[ld.getOther()].name + ")") : zr;
        body << indent << "const " << d.ctype << " " << d.name << " = (" << m << ") ? " << ld_expr(ptr, off.name, ld.getResult().getType(), pty) << " : " << o << ";\n";
      } else {
        SmallVector<Value, 4> p_bases, m_bases; int64_t p_ars = 0, m_ars = 0; Value lim;
        ScalarDType pdt = to_scalar_dtype(pty);
        auto rt = mlir::dyn_cast<RankedTensorType>(ld.getResult().getType());
        auto bases_ok = [&](const SmallVector<Value, 4> &bs) { return llvm::all_of(bs, [&](Value b) { return env.count(b) > 0; }); };
        bool can_v4 = rt && use_packed_layout() && tpt >= 4 && tpt <= 32 && (tpt % 4) == 0 &&
                      d.num_elems == max_tile_elems && d.num_elems == block_x * tpt &&
                      is_vec4_dtype_pair(pdt, rt.getElementType()) &&
                      split_ar(ld.getOffset(), p_bases, p_ars) && bases_ok(p_bases) &&
                      (!ld.getMask() || (parse_lt_mask(ld.getMask(), m_bases, m_ars, lim) && env.count(lim) && bases_ok(m_bases)));
        body << indent << decl_lhs(d, d.name) << ";\n";
        auto emit_scalar_ld = [&]() {
          std::string m = ld.getMask() ? lane_ref(env[ld.getMask()]) : "true", o = ld.getOther() ? ("static_cast<" + d.ctype + ">(" + lane_ref(env[ld.getOther()]) + ")") : zr;
          body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
               << indent << "  int32_t _ln = " << ln_expr() << ";\n"
               << indent << "  " << (tpt == 1 ? d.name : d.name + "[_ti]") << " = (_ln < " << d.num_elems << " && (" << m << ")) ? "
               << ld_expr(ptr, lane_ref(off), ld.getResult().getType(), pty) << " : " << o << ";\n" << indent << "}\n";
        };
        if (can_v4) {
          const bool use_u4 = (pdt != ScalarDType::F32) && ((tpt % 8) == 0);
          const int64_t align_mask = (pdt == ScalarDType::F32 || use_u4) ? 15 : 7;
          std::string u_ptr = fmt_off(p_bases, p_ars);
          std::string cond = "((reinterpret_cast<uintptr_t>(" + ptr + " + " + u_ptr + ") & " + std::to_string(align_mask) + ") == 0)";
          if (lim) {
            std::string u_mask = fmt_off(m_bases, m_ars);
            cond += " && ((" + u_mask + ") >= 0) && ((" + u_mask + " + " + std::to_string(d.num_elems) + ") <= static_cast<int64_t>(" + env[lim].name + "))";
          }
          body << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << cond << "))) {\n";
          if (pdt == ScalarDType::F32) {
            for (int64_t vc = 0; vc < tpt / 4; ++vc) {
              const int64_t base_k = vc * 4;
              std::string f4 = fresh("lv4_");
              body << indent << "  const float4 " << f4 << " = *reinterpret_cast<const float4*>(" << ptr << " + " << u_ptr
                   << " + static_cast<int32_t>(threadIdx.x) * " << tpt << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ");\n"
                   << indent << "  " << d.name << "[" << base_k << "] = " << f4 << ".x; "
                   << d.name << "[" << (base_k + 1) << "] = " << f4 << ".y; "
                   << d.name << "[" << (base_k + 2) << "] = " << f4 << ".z; "
                   << d.name << "[" << (base_k + 3) << "] = " << f4 << ".w;\n";
            }
          } else if (use_u4) {
            const bool is_bf16_ptr = (pdt == ScalarDType::BF16);
            const char *mem_t = is_bf16_ptr ? "uint16_t" : "_Float16";
            for (int64_t vc = 0; vc < tpt / 8; ++vc) {
              const int64_t base_k = vc * 8;
              std::string un = fresh("lu4_");
              body << indent << "  union { uint4 u; " << mem_t << " h[8]; } " << un << "; " << un << ".u = *reinterpret_cast<const uint4*>("
                   << ptr << " + " << u_ptr << " + static_cast<int32_t>(threadIdx.x) * " << tpt
                   << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ");\n";
              for (int k = 0; k < 8; ++k) {
                std::string ex = rt.getElementType().isF32() ? ((is_bf16_ptr ? "bf16_to_f32(" : "static_cast<float>(") + un + ".h[" + std::to_string(k) + "])") : (un + ".h[" + std::to_string(k) + "]");
                body << indent << "  " << d.name << "[" << (base_k + k) << "] = " << ex << ";\n";
              }
            }
          } else {
            const bool is_bf16_ptr = (pdt == ScalarDType::BF16);
            const char *mem_t = is_bf16_ptr ? "uint16_t" : "_Float16";
            for (int64_t vc = 0; vc < tpt / 4; ++vc) {
              const int64_t base_k = vc * 4;
              std::string un = fresh("lu2_");
              body << indent << "  union { uint2 u; " << mem_t << " h[4]; } " << un << "; " << un << ".u = *reinterpret_cast<const uint2*>("
                   << ptr << " + " << u_ptr << " + static_cast<int32_t>(threadIdx.x) * " << tpt
                   << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ");\n";
              for (int k = 0; k < 4; ++k) {
                std::string ex = rt.getElementType().isF32() ? ((is_bf16_ptr ? "bf16_to_f32(" : "static_cast<float>(") + un + ".h[" + std::to_string(k) + "])") : (un + ".h[" + std::to_string(k) + "]");
                body << indent << "  " << d.name << "[" << (base_k + k) << "] = " << ex << ";\n";
              }
            }
          }
          body << indent << "} else {\n"; indent += "  ";
          emit_scalar_ld();
          indent.resize(indent.size() - 2); body << indent << "}\n";
        } else {
          emit_scalar_ld();
        }
      }
      env[ld.getResult()] = d; return true;
    }
    if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) {
      Type pty; std::string ptr = resolve_ptr(st.getBase(), &pty); HipExpr off = env[st.getOffset()], val = env[st.getValue()];
      if (!off.is_vec && !val.is_vec) {
        body << indent << "if (threadIdx.x == 0 && (" << (st.getMask() ? env[st.getMask()].name : "true") << ")) " << ptr << "[" << off.name << "] = " << st_cast(val.name, val, pty) << ";\n";
      } else {
        SmallVector<Value, 4> p_bases, m_bases; int64_t p_ars = 0, m_ars = 0; Value lim;
        ScalarDType pdt = to_scalar_dtype(pty);
        auto vrt = mlir::dyn_cast<RankedTensorType>(st.getValue().getType());
        auto bases_ok = [&](const SmallVector<Value, 4> &bs) { return llvm::all_of(bs, [&](Value b) { return env.count(b) > 0; }); };
        int64_t n_st = std::max(off.num_elems, val.num_elems);
        bool can_v4 = vrt && off.is_vec && val.is_vec && use_packed_layout() && tpt >= 4 && tpt <= 32 && (tpt % 4) == 0 &&
                      n_st == max_tile_elems && n_st == block_x * tpt &&
                      is_vec4_dtype_pair(pdt, vrt.getElementType()) &&
                      split_ar(st.getOffset(), p_bases, p_ars) && bases_ok(p_bases) &&
                      (!st.getMask() || (parse_lt_mask(st.getMask(), m_bases, m_ars, lim) && env.count(lim) && bases_ok(m_bases)));
        auto emit_scalar_st = [&]() {
          body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
               << indent << "  int32_t _ln = " << ln_expr() << ";\n"
               << indent << "  if (_ln < " << n_st << " && (" << (st.getMask() ? lane_ref(env[st.getMask()]) : "true")
               << ")) " << ptr << "[" << lane_ref(off) << "] = " << st_cast(lane_ref(val), val, pty) << ";\n" << indent << "}\n";
        };
        if (can_v4) {
          const bool use_u4 = (pdt != ScalarDType::F32) && ((tpt % 8) == 0);
          const int64_t align_mask = (pdt == ScalarDType::F32 || use_u4) ? 15 : 7;
          std::string u_ptr = fmt_off(p_bases, p_ars);
          std::string cond = "((reinterpret_cast<uintptr_t>(" + ptr + " + " + u_ptr + ") & " + std::to_string(align_mask) + ") == 0)";
          if (lim) {
            std::string u_mask = fmt_off(m_bases, m_ars);
            cond += " && ((" + u_mask + ") >= 0) && ((" + u_mask + " + " + std::to_string(n_st) + ") <= static_cast<int64_t>(" + env[lim].name + "))";
          }
          body << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << cond << "))) {\n";
          if (pdt == ScalarDType::F32) {
            for (int64_t vc = 0; vc < tpt / 4; ++vc) {
              const int64_t base_k = vc * 4;
              body << indent << "  *reinterpret_cast<float4*>(" << ptr << " + " << u_ptr << " + static_cast<int32_t>(threadIdx.x) * " << tpt
                   << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ") = make_float4("
                   << val.name << "[" << base_k << "], " << val.name << "[" << (base_k + 1) << "], "
                   << val.name << "[" << (base_k + 2) << "], " << val.name << "[" << (base_k + 3) << "]);\n";
            }
          } else if (use_u4) {
            const char *mem_t = (pdt == ScalarDType::BF16) ? "uint16_t" : "_Float16";
            for (int64_t vc = 0; vc < tpt / 8; ++vc) {
              const int64_t base_k = vc * 8;
              std::string un = fresh("su4_");
              body << indent << "  union { uint4 u; " << mem_t << " h[8]; } " << un << ";\n";
              for (int k = 0; k < 8; ++k) body << indent << "  " << un << ".h[" << k << "] = " << st_cast(val.name + "[" + std::to_string(base_k + k) + "]", val, pty) << ";\n";
              body << indent << "  *reinterpret_cast<uint4*>(" << ptr << " + " << u_ptr << " + static_cast<int32_t>(threadIdx.x) * " << tpt
                   << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ") = " << un << ".u;\n";
            }
          } else {
            const char *mem_t = (pdt == ScalarDType::BF16) ? "uint16_t" : "_Float16";
            for (int64_t vc = 0; vc < tpt / 4; ++vc) {
              const int64_t base_k = vc * 4;
              std::string un = fresh("su2_");
              body << indent << "  union { uint2 u; " << mem_t << " h[4]; } " << un << ";\n";
              for (int k = 0; k < 4; ++k) body << indent << "  " << un << ".h[" << k << "] = " << st_cast(val.name + "[" + std::to_string(base_k + k) + "]", val, pty) << ";\n";
              body << indent << "  *reinterpret_cast<uint2*>(" << ptr << " + " << u_ptr << " + static_cast<int32_t>(threadIdx.x) * " << tpt
                   << (base_k > 0 ? (" + " + std::to_string(base_k)) : "") << ") = " << un << ".u;\n";
            }
          }
          body << indent << "} else {\n"; indent += "  ";
          emit_scalar_st();
          indent.resize(indent.size() - 2); body << indent << "}\n";
        } else {
          emit_scalar_st();
        }
      }
      return true;
    }
    if (auto at = mlir::dyn_cast<thl::AtomicAddOp>(op)) {
      Type pty; std::string ptr = resolve_ptr(at.getBase(), &pty); HipExpr off = env[at.getOffset()], val = env[at.getValue()], old = make_desc(at.getOldVal().getType(), off.is_vec, fresh("old_"));
      ScalarDType pdt = to_scalar_dtype(pty);
      auto acall = [&](const std::string &idx, const std::string &v) {
        std::string cv = st_cast(v, val, pty);
        if (pdt == ScalarDType::I32 || pdt == ScalarDType::F32 || pdt == ScalarDType::U32) return "atomicAdd(&" + ptr + "[" + idx + "], " + cv + ")";
        return "atomicAdd(reinterpret_cast<float*>(&" + ptr + "[" + idx + "]), static_cast<float>(" + cv + "))";
      };
      if (!off.is_vec && !val.is_vec) {
        body << indent << old.ctype << " " << old.name << " = " << zero_lit(old.ctype, old.is_bf16) << ";\n"
             << indent << "if (threadIdx.x == 0 && (" << (at.getMask() ? env[at.getMask()].name : "true") << ")) " << old.name << " = static_cast<" << old.ctype << ">(" << acall(off.name, val.name) << ");\n";
      } else {
        body << indent << decl_lhs(old, old.name) << ";\n" << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) {\n"
             << indent << "  int32_t _ln = " << ln_expr() << ";\n"
             << indent << "  if (_ln < " << std::max(off.num_elems, val.num_elems) << " && (" << (at.getMask() ? lane_ref(env[at.getMask()]) : "true")
             << ")) " << (tpt == 1 ? old.name : old.name + "[_ti]") << " = static_cast<" << old.ctype << ">(" << acall(lane_ref(off), lane_ref(val)) << ");\n" << indent << "}\n";
      }
      env[at.getOldVal()] = old; return true;
    }
    if (auto red = mlir::dyn_cast<thl::ReduceOp>(op)) return emit_wave64_reduce(red);
    if (auto fop = mlir::dyn_cast<scf::ForOp>(op)) {
      HipExpr iv = make_desc(fop.getInductionVar().getType(), false, fresh("iv_")); env[fop.getInductionVar()] = iv; SmallVector<HipExpr, 4> accs;
      for (unsigned i = 0; i < fop.getInitArgs().size(); ++i) {
        HipExpr ini = env[fop.getInitArgs()[i]], acc = make_desc(fop.getRegionIterArgs()[i].getType(), ini.is_vec, fresh("acc_"));
        body << indent << decl_lhs(acc, acc.name) << ";\n"; emit_copy(acc, ini); env[fop.getRegionIterArgs()[i]] = acc; accs.push_back(acc);
      }
      auto wrap_rfl = [&](const std::string &expr) {
        return iv.ctype == "int64_t"
                   ? ("_tenon_rfl_i64(static_cast<int64_t>(" + expr + "))")
                   : ("static_cast<" + iv.ctype + ">(__builtin_amdgcn_readfirstlane(static_cast<int>(" + expr + ")))");
      };
      body << indent << "for (" << iv.ctype << " " << iv.name << " = " << wrap_rfl(env[fop.getLowerBound()].name)
           << "; " << iv.name << " < " << wrap_rfl(env[fop.getUpperBound()].name)
           << "; " << iv.name << " += " << wrap_rfl(env[fop.getStep()].name) << ") {\n";
      indent += "  "; if (!emit_block(fop.getRegion().front())) return false;
      if (auto yld = mlir::dyn_cast<scf::YieldOp>(fop.getRegion().front().getTerminator())) for (unsigned i = 0; i < yld.getResults().size(); ++i) emit_copy(accs[i], env[yld.getResults()[i]]);
      indent.resize(indent.size() - 2); body << indent << "}\n";
      for (unsigned i = 0; i < fop.getResults().size(); ++i) env[fop.getResult(i)] = accs[i];
      return true;
    }
    if (auto ifop = mlir::dyn_cast<scf::IfOp>(op)) {
      SmallVector<HipExpr, 4> resv;
      for (unsigned i = 0; i < ifop.getNumResults(); ++i) { HipExpr rd = make_desc(ifop.getResult(i).getType(), mlir::isa<RankedTensorType>(ifop.getResult(i).getType()), fresh("ifr_")); body << indent << decl_lhs(rd, rd.name) << ";\n"; resv.push_back(rd); }
      auto run_br = [&](Region &r) -> bool {
        if (!emit_block(r.front())) return false;
        if (auto y = mlir::dyn_cast<scf::YieldOp>(r.front().getTerminator())) for (unsigned i = 0; i < y.getResults().size(); ++i) emit_copy(resv[i], env[y.getResults()[i]]);
        return true;
      };
      body << indent << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << env[ifop.getCondition()].name << "))) {\n"; indent += "  "; if (!run_br(ifop.getThenRegion())) return false; indent.resize(indent.size() - 2);
      if (!ifop.getElseRegion().empty()) { body << indent << "} else {\n"; indent += "  "; if (!run_br(ifop.getElseRegion())) return false; indent.resize(indent.size() - 2); }
      body << indent << "}\n"; for (unsigned i = 0; i < ifop.getNumResults(); ++i) env[ifop.getResult(i)] = resv[i];
      return true;
    }
    if (auto ml = mlir::dyn_cast<memref::LoadOp>(op)) {
      HipExpr d = make_desc(ml.getResult().getType(), false, fresh("ml_"));
      body << indent << "const " << d.ctype << " " << d.name << " = " << resolve_ptr(ml.getMemref()) << "[" << (ml.getIndices().empty() ? "0" : env[ml.getIndices()[0]].name) << "];\n";
      env[ml.getResult()] = d; return true;
    }
    if (auto ms = mlir::dyn_cast<memref::StoreOp>(op)) {
      body << indent << "if (threadIdx.x == 0) " << resolve_ptr(ms.getMemref()) << "[" << (ms.getIndices().empty() ? "0" : env[ms.getIndices()[0]].name) << "] = " << env[ms.getValue()].name << ";\n"; return true;
    }
    if (op->getNumResults() == 1) {
      bool any_vec = llvm::any_of(op->getOperands(), [&](Value v) { return env.count(v) && env[v].is_vec; }) || mlir::isa<RankedTensorType>(op->getResult(0).getType());
      HipExpr d = make_desc(op->getResult(0).getType(), any_vec, fresh("v_")); SmallVector<std::string, 4> opnds;
      for (Value v : op->getOperands()) opnds.push_back(any_vec ? lane_ref(env[v]) : env[v].name);
      std::string expr = render_alu_math(op, opnds); if (expr.empty()) return false;
      if (!any_vec) body << indent << "const " << d.ctype << " " << d.name << " = " << expr << ";\n";
      else {
        body << indent << decl_lhs(d, d.name) << ";\n";
        if (tpt == 1) body << indent << d.name << " = " << expr << ";\n";
        else body << indent << "for (int32_t _ti = 0; _ti < " << tpt << "; ++_ti) " << d.name << "[_ti] = " << expr << ";\n";
      }
      env[op->getResult(0)] = d; return true;
    }
    return false;
  }

  bool run(TranslateResult &res) {
    res.launch_spec.kernel_name = entry.getName().str(); res.launch_spec.mlir_bridge_active = true;
    res.launch_spec.target_arch = std::string(spec.arch_name); res.launch_spec.block_x = static_cast<int32_t>(block_x);
    res.launch_spec.block_y = 1; res.launch_spec.block_z = 1; res.launch_spec.vec_width = static_cast<int32_t>(vec_width);
    res.launch_spec.elems_per_wg = static_cast<int32_t>(max_tile_elems);
    res.launch_spec.backend_path = "hip_mlir_scalar"; res.backend_path = "hip_mlir_scalar";

    std::ostringstream sig;
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      BlockArgument arg = entry.getArgument(i); std::string name = "arg" + std::to_string(i);
      if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name")) name = nm.getValue().str();
      ParamSlot slot; slot.name = name; slot.dtype = to_scalar_dtype(arg.getType());
      if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.alignment")) slot.align_bytes = static_cast<int32_t>(al.getInt());
      else if (auto dv = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.divisibility")) slot.align_bytes = static_cast<int32_t>(dv.getInt());
      else slot.align_bytes = static_cast<int32_t>(sdt_bytes(slot.dtype));
      if (i > 0) sig << ", ";
      if (mlir::isa<MemRefType>(arg.getType())) {
        slot.is_pointer = true; slot.is_writable = is_arg_writable(arg);
        if (!slot.is_writable) sig << "const ";
        sig << ptr_ctype(slot.dtype) << "* __restrict__ " << name; arg_ptrs[arg] = name; arg_ptr_tys[arg] = arg.getType();
      } else {
        std::string pty = scalar_arg_ctype(slot.dtype, arg.getType()); sig << pty << " " << name;
        HipExpr sc; sc.ctype = mlir_elem_ctype(arg.getType()); sc.is_bool = arg.getType().isInteger(1); sc.is_bf16 = arg.getType().isBF16(); sc.is_f16 = arg.getType().isF16();
        if (sc.is_bool) { sc.name = fresh("ba_"); body << indent << "const bool " << sc.name << " = (" << name << " != 0);\n"; }
        else if (sc.ctype != pty) { sc.name = fresh("sa_"); body << indent << "const " << sc.ctype << " " << sc.name << " = static_cast<" << sc.ctype << ">(" << name << ");\n"; }
        else sc.name = name;
        env[arg] = sc;
      }
      res.launch_spec.params.push_back(std::move(slot));
    }
    int64_t static_lds = 0; const int64_t waves = std::max<int64_t>(1, block_x / 64);
    if (needs_lds_reduce && waves > 1) {
      body << indent << "__shared__ float _s_red_f[" << waves << "];\n"
           << indent << "__shared__ double _s_red_d[" << waves << "];\n"
           << indent << "__shared__ int32_t _s_red_i[" << waves << "];\n"
           << indent << "__shared__ int64_t _s_red_i64[" << waves << "];\n";
      static_lds += waves * 24;
    }
    if (needs_nd_stage && max_stage_bytes > 0) {
      int64_t words = std::max<int64_t>(1, (max_stage_bytes + 7) / 8);
      body << indent << "__shared__ uint64_t _s_nd_stage[" << words << "];\n"; static_lds += words * 8;
    }
    res.launch_spec.static_lds_bytes = static_cast<int32_t>(static_lds);
    Region &fn_reg = entry.getBody();
    if (fn_reg.empty()) { res.error = "Empty func.func body"; return false; }
    if (!emit_vec4_fast_path(fn_reg) && !emit_reduce_vec4_fast_path(fn_reg) && !emit_block(fn_reg.front())) { res.error = "Unsupported op in HipMlirScalarTranslator"; return false; }
    std::ostringstream src;
    src << hip_kernel_preamble(AmdModuleIR{}, spec)
        << "using tenon_f4_t = float __attribute__((ext_vector_type(4)));\n"
        << "using tenon_u2_t = uint32_t __attribute__((ext_vector_type(2)));\n"
        << "__device__ __forceinline__ int64_t _tenon_rfl_i64(int64_t x) {\n"
        << "  uint64_t u = static_cast<uint64_t>(x);\n"
        << "  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));\n"
        << "  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));\n"
        << "  return static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));\n"
        << "}\n"
        << "__device__ __forceinline__ float _tenon_fast_tanhf(float x) {\n"
        << "  float ax = fabsf(x);\n"
        << "  float x2 = x * x;\n"
        << "  float p = x * (1.0f + x2 * (-0.33333334f + x2 * (0.13333334f - x2 * 0.053968254f)));\n"
        << "  float ex = __expf(-2.0f * ax);\n"
        << "  float q = copysignf((1.0f - ex) / (1.0f + ex), x);\n"
        << "  return (ax < 0.125f) ? p : q;\n"
        << "}\n"
        << "__device__ __forceinline__ float _tenon_fast_erff(float x) {\n"
        << "  float ax = fabsf(x);\n"
        << "  float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
        << "  float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;\n"
        << "  float y = 1.0f - p * __expf(-ax * ax);\n"
        << "  return copysignf(y, x);\n"
        << "}\n"
        << "\nextern \"C\" __global__ __launch_bounds__(" << block_x << ") void "
        << res.launch_spec.kernel_name << "(" << sig.str() << ") {\n" << body.str() << "}\n";
    res.hip_source = src.str(); res.ok = true; return true;
  }
};
} // namespace
TranslateResult translate_mlir_scalar_func(mlir::func::FuncOp entry, const AmdTargetSpec &spec, const CompileOptions &opts) {
  TranslateResult res; ScalarTranslator tr(entry, spec, opts); tr.run(res); return res;
}
} // namespace tenon::amd::detail
#endif
