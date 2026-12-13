#include "MslBuilder.hpp"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/ScheduleUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

namespace tenon::m1::detail {

std::string MslBuilder::finish() const {
  std::ostringstream out;
  out << "#include <metal_stdlib>\n";
  if (needSimdgroupMatrix_)
    out << "#include <metal_simdgroup_matrix>\n";
  out << "using namespace metal;\n\n";

  if (needAtomicF32_) {
    out << "inline float tenon_atomic_add_f32(device float* addr, float val) {\n"
        << "#if __METAL_VERSION__ >= 300\n"
        << "  return atomic_fetch_add_explicit(\n"
        << "      reinterpret_cast<device atomic_float*>(addr), val,\n"
        << "      memory_order_relaxed);\n"
        << "#else\n"
        << "  device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);\n"
        << "  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);\n"
        << "  while (true) {\n"
        << "    float cur = as_type<float>(expected);\n"
        << "    uint desired = as_type<uint>(cur + val);\n"
        << "    if (atomic_compare_exchange_weak_explicit(\n"
        << "            uaddr, &expected, desired,\n"
        << "            memory_order_relaxed, memory_order_relaxed)) {\n"
        << "      return cur;\n"
        << "    }\n"
        << "  }\n"
        << "#endif\n"
        << "}\n\n";
  }

  if (needErf_) {
    out << "inline float tenon_erf(float x) {\n"
        << "  float sign = (x < 0.0f) ? -1.0f : 1.0f;\n"
        << "  float ax = fabs(x);\n"
        << "  float t = 1.0f / (1.0f + 0.3275911f * ax);\n"
        << "  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);\n"
        << "  return sign * y;\n"
        << "}\n"
        << "inline float2 tenon_erf(float2 x) {\n"
        << "  return float2(tenon_erf(x.x), tenon_erf(x.y));\n"
        << "}\n"
        << "inline float4 tenon_erf(float4 x) {\n"
        << "  return float4(tenon_erf(x.x), tenon_erf(x.y), tenon_erf(x.z), tenon_erf(x.w));\n"
        << "}\n"
        << "inline half tenon_erf(half x) { return half(tenon_erf(float(x))); }\n"
        << "inline half2 tenon_erf(half2 x) { return half2(tenon_erf(float2(x))); }\n"
        << "inline half4 tenon_erf(half4 x) { return half4(tenon_erf(float4(x))); }\n\n";
  }

  if (needTanh_) {
    out << "inline float tenon_tanh(float x) {\n"
        << "  float c = (fabs(x) > 10.0f) ? copysign(10.0f, x) : x;\n"
        << "  return tanh(c);\n"
        << "}\n"
        << "inline float2 tenon_tanh(float2 x) {\n"
        << "  float2 c = select(x, copysign(float2(10.0f), x), fabs(x) > 10.0f);\n"
        << "  return tanh(c);\n"
        << "}\n"
        << "inline float4 tenon_tanh(float4 x) {\n"
        << "  float4 c = select(x, copysign(float4(10.0f), x), fabs(x) > 10.0f);\n"
        << "  return tanh(c);\n"
        << "}\n"
        << "inline half tenon_tanh(half x) {\n"
        << "  half c = (fabs(x) > half(5.0f)) ? copysign(half(5.0f), x) : x;\n"
        << "  return tanh(c);\n"
        << "}\n"
        << "inline half2 tenon_tanh(half2 x) {\n"
        << "  half2 c = select(x, copysign(half2(5.0f), x), fabs(x) > half(5.0f));\n"
        << "  return tanh(c);\n"
        << "}\n"
        << "inline half4 tenon_tanh(half4 x) {\n"
        << "  half4 c = select(x, copysign(half4(5.0f), x), fabs(x) > half(5.0f));\n"
        << "  return tanh(c);\n"
        << "}\n\n";
  }

  if (needNanMinMax_) {
    out << "inline float tenon_nanmax(float a, float b) {\n"
        << "  return isnan(a) ? a : (isnan(b) ? b : ((a > b) ? a : b));\n"
        << "}\n"
        << "inline float tenon_nanmin(float a, float b) {\n"
        << "  return isnan(a) ? a : (isnan(b) ? b : ((a < b) ? a : b));\n"
        << "}\n\n";
  }

  if (needSimdNanMax_) {
    out << "inline float tenon_simd_nanmax(float v) {\n"
        << "  v = tenon_nanmax(v, simd_shuffle_xor(v, 16));\n"
        << "  v = tenon_nanmax(v, simd_shuffle_xor(v, 8));\n"
        << "  v = tenon_nanmax(v, simd_shuffle_xor(v, 4));\n"
        << "  v = tenon_nanmax(v, simd_shuffle_xor(v, 2));\n"
        << "  v = tenon_nanmax(v, simd_shuffle_xor(v, 1));\n"
        << "  return v;\n"
        << "}\n\n";
  }

  if (needLseMerge_) {
    out << "inline float2 tenon_lse_merge(float2 a, float2 b) {\n"
        << "  if (b.y == 0.0f) return a;\n"
        << "  if (a.y == 0.0f) return b;\n"
        << "  float m = tenon_nanmax(a.x, b.x);\n"
        << "  return float2(m, a.y * exp(a.x - m) + b.y * exp(b.x - m));\n"
        << "}\n\n";
  }

  if (needMma2F32_) {
    out << "static inline float2 tenon_mma2_f32(float2 a, float2 b, float2 c) {\n"
        << "  simdgroup_float8x8 am, bm, cm;\n"
        << "  reinterpret_cast<thread float2&>(am.thread_elements()) = a;\n"
        << "  reinterpret_cast<thread float2&>(bm.thread_elements()) = b;\n"
        << "  reinterpret_cast<thread float2&>(cm.thread_elements()) = c;\n"
        << "  simdgroup_multiply_accumulate(cm, am, bm, cm);\n"
        << "  return reinterpret_cast<thread float2&>(cm.thread_elements());\n"
        << "}\n\n";
  }

  if (needMma2F16_) {
    out << "static inline float2 tenon_mma2_f16(half2 a, half2 b, float2 c) {\n"
        << "  simdgroup_half8x8 am, bm;\n"
        << "  simdgroup_float8x8 cm;\n"
        << "  reinterpret_cast<thread half2&>(am.thread_elements()) = a;\n"
        << "  reinterpret_cast<thread half2&>(bm.thread_elements()) = b;\n"
        << "  reinterpret_cast<thread float2&>(cm.thread_elements()) = c;\n"
        << "  simdgroup_multiply_accumulate(cm, am, bm, cm);\n"
        << "  return reinterpret_cast<thread float2&>(cm.thread_elements());\n"
        << "}\n\n";
  }

  if (needWelford_) {
    out << "struct tenon_wf { float n; float mean; float m2; };\n"
        << "inline tenon_wf tenon_wf_merge(tenon_wf a, tenon_wf b) {\n"
        << "  if (b.n <= 0.0f) return a;\n"
        << "  if (a.n <= 0.0f) return b;\n"
        << "  const float n = a.n + b.n;\n"
        << "  const float d = b.mean - a.mean;\n"
        << "  const float rb = b.n / n;\n"
        << "  return tenon_wf{n, a.mean + d * rb, a.m2 + b.m2 + d * d * a.n * rb};\n"
        << "}\n"
        << "inline tenon_wf tenon_wf_shifted(uint cnt, float s, float ss, float k) {\n"
        << "  if (cnt == 0u) return tenon_wf{0.0f, 0.0f, 0.0f};\n"
        << "  const float n = float(cnt);\n"
        << "  const float mu = s / n;\n"
        << "  return tenon_wf{n, k + mu, max(ss - s * mu, 0.0f)};\n"
        << "}\n"
        << "inline tenon_wf tenon_wf_simd(tenon_wf w) {\n"
        << "  for (ushort o = 16; o > 0; o >>= 1) {\n"
        << "    const tenon_wf t = tenon_wf{simd_shuffle_xor(w.n, o), simd_shuffle_xor(w.mean, o), simd_shuffle_xor(w.m2, o)};\n"
        << "    w = tenon_wf_merge(w, t);\n"
        << "  }\n"
        << "  return tenon_wf{simd_broadcast(w.n, 0), simd_broadcast(w.mean, 0), simd_broadcast(w.m2, 0)};\n"
        << "}\n"
        << "inline tenon_wf tenon_wf_tg(tenon_wf w, threadgroup tenon_wf* sh, uint lane, uint sg, uint nsg) {\n"
        << "  w = tenon_wf_simd(w);\n"
        << "  if (lane == 0u) sh[sg] = w;\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  tenon_wf r = sh[0];\n"
        << "  for (uint i = 1u; i < nsg; ++i) r = tenon_wf_merge(r, sh[i]);\n"
        << "  return r;\n"
        << "}\n"
        << "inline tenon_wf tenon_wf_partials(device const float* p, uint first, uint count, uint lane) {\n"
        << "  tenon_wf w = tenon_wf{0.0f, 0.0f, 0.0f};\n"
        << "  for (uint i = lane; i < count; i += 32u) {\n"
        << "    device const float* q = p + 3ul * ulong(first + i);\n"
        << "    w = tenon_wf_merge(w, tenon_wf{q[0], q[1], q[2]});\n"
        << "  }\n"
        << "  return tenon_wf_simd(w);\n"
        << "}\n\n";
  }

  if (needSumTg_) {
    out << "inline float tenon_sum_tg(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {\n"
        << "  v = simd_sum(v);\n"
        << "  if (lane == 0u) sh[sg] = v;\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  float r = 0.0f;\n"
        << "  for (uint i = 0u; i < nsg; ++i) r += sh[i];\n"
        << "  return r;\n"
        << "}\n\n";
  }

  if (needMaxTg_) {
    out << "inline float tenon_max_tg(float v, threadgroup float* sh, uint lane, uint sg, uint nsg) {\n"
        << "  v = simd_max(v);\n"
        << "  if (lane == 0u) sh[sg] = v;\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  float r = sh[0];\n"
        << "  for (uint i = 1u; i < nsg; ++i) r = max(r, sh[i]);\n"
        << "  return r;\n"
        << "}\n\n";
  }

  out << body_.str();
  return out.str();
}

ScalarDType mlirTypeToScalarDType(mlir::Type ty) {
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(ty))
    ty = st.getElementType();
  if (ty.isF32())
    return ScalarDType::F32;
  if (ty.isF16())
    return ScalarDType::F16;
  if (ty.isInteger(1))
    return ScalarDType::Bool;
  if (ty.isUnsignedInteger(32))
    return ScalarDType::U32;
  if (ty.isInteger(32))
    return ScalarDType::I32;
  if (ty.isInteger(64) || ty.isIndex())
    return ScalarDType::I64;
  return ScalarDType::F32;
}

std::string scalarDTypeToMsl(ScalarDType dt) {
  switch (dt) {
  case ScalarDType::F32:
    return "float";
  case ScalarDType::F16:
    return "half";
  case ScalarDType::I32:
    return "int";
  case ScalarDType::U32:
    return "uint";
  case ScalarDType::I64:
    return "long";
  case ScalarDType::Bool:
    return "bool";
  }
  return "float";
}

std::string mlirElemTypeToMsl(mlir::Type ty) {
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(ty))
    ty = st.getElementType();
  if (ty.isF32())
    return "float";
  if (ty.isF16())
    return "half";
  if (ty.isInteger(1))
    return "bool";
  if (ty.isUnsignedInteger(32))
    return "uint";
  if (ty.isInteger(32))
    return "int";
  if (ty.isUnsignedInteger(64))
    return "ulong";
  if (ty.isInteger(64) || ty.isIndex())
    return "long";
  if (ty.isUnsignedInteger(16))
    return "ushort";
  if (ty.isInteger(16))
    return "short";
  if (ty.isUnsignedInteger(8))
    return "uchar";
  if (ty.isInteger(8))
    return "char";
  return "float";
}

std::string mlirVecTypeToMsl(mlir::Type elemTy, int64_t vecWidth) {
  std::string base = mlirElemTypeToMsl(elemTy);
  if (vecWidth <= 1)
    return base;
  return base + std::to_string(vecWidth);
}

std::string mlirUnsignedTypeToMsl(mlir::Type elemTy, int64_t vecWidth) {
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(elemTy))
    elemTy = st.getElementType();
  std::string base = "uint";
  if (elemTy.isInteger(64) || elemTy.isIndex())
    base = "ulong";
  else if (elemTy.isInteger(16))
    base = "ushort";
  else if (elemTy.isInteger(8))
    base = "uchar";
  if (vecWidth <= 1)
    return base;
  return base + std::to_string(vecWidth);
}

std::string formatFloatLiteral(double value, bool isF16) {
  if (std::isnan(value))
    return isF16 ? "half(NAN)" : "NAN";
  if (std::isinf(value)) {
    if (value < 0.0)
      return isF16 ? "half(-INFINITY)" : "(-INFINITY)";
    return isF16 ? "half(INFINITY)" : "INFINITY";
  }
  std::ostringstream ss;
  ss << std::setprecision(9) << value;
  std::string s = ss.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += "f";
  if (isF16)
    return "half(" + s + ")";
  return s;
}

std::string formatExactFloatLiteral(double value) {
  float f = static_cast<float>(value);
  if (std::isnan(f))
    return "NAN";
  if (std::isinf(f))
    return (f < 0.0f) ? "(-INFINITY)" : "INFINITY";
  char buf[64];
  for (int prec = 6; prec <= 9; ++prec) {
    std::snprintf(buf, sizeof(buf), "%.*e", prec, static_cast<double>(f));
    if (std::strtof(buf, nullptr) == f)
      break;
  }
  return std::string(buf) + "f";
}

std::string formatIntLiteral(int64_t value, mlir::Type ty) {
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(ty))
    ty = st.getElementType();
  if (ty.isInteger(1))
    return value ? "true" : "false";
  if (ty.isInteger(64) || ty.isIndex()) {
    if (value == std::numeric_limits<int64_t>::min())
      return "(-9223372036854775807L - 1L)";
    return std::to_string(value) + "L";
  }
  if (ty.isUnsignedInteger(32))
    return std::to_string(static_cast<uint32_t>(value)) + "u";
  if (value == std::numeric_limits<int32_t>::min())
    return "(-2147483647 - 1)";
  return std::to_string(static_cast<int32_t>(value));
}

std::string formatConstantAttr(mlir::Attribute attr, mlir::Type ty,
                               int64_t vecWidth) {
  mlir::Type elemTy = ty;
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(ty))
    elemTy = st.getElementType();

  std::string scalarLit;
  if (auto floatAttr = mlir::dyn_cast<mlir::FloatAttr>(attr)) {
    scalarLit =
        formatFloatLiteral(floatAttr.getValueAsDouble(), elemTy.isF16());
  } else if (auto boolAttr = mlir::dyn_cast<mlir::BoolAttr>(attr)) {
    scalarLit = boolAttr.getValue() ? "true" : "false";
  } else if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr)) {
    scalarLit = formatIntLiteral(intAttr.getInt(), elemTy);
  } else if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(attr)) {
    if (dense.isSplat()) {
      if (mlir::isa<mlir::FloatType>(elemTy)) {
        double v = dense.getSplatValue<llvm::APFloat>().convertToDouble();
        scalarLit = formatFloatLiteral(v, elemTy.isF16());
      } else if (elemTy.isInteger(1)) {
        bool v = dense.getSplatValue<bool>();
        scalarLit = v ? "true" : "false";
      } else {
        int64_t v = dense.getSplatValue<llvm::APInt>().getSExtValue();
        scalarLit = formatIntLiteral(v, elemTy);
      }
    } else {
      scalarLit = mlirElemTypeToMsl(elemTy) + "(0)";
    }
  } else {
    scalarLit = mlirElemTypeToMsl(elemTy) + "(0)";
  }

  if (vecWidth > 1)
    return mlirVecTypeToMsl(elemTy, vecWidth) + "(" + scalarLit + ")";
  return scalarLit;
}

bool isMemRefArgWritable(mlir::BlockArgument arg) {
  llvm::SmallVector<mlir::Value, 8> worklist;
  worklist.push_back(arg);
  while (!worklist.empty()) {
    mlir::Value cur = worklist.pop_back_val();
    for (mlir::OpOperand &use : cur.getUses()) {
      mlir::Operation *owner = use.getOwner();
      if (auto storeOp = mlir::dyn_cast<mlir::tenon::hl::StoreOp>(owner)) {
        if (storeOp.getBase() == cur)
          return true;
      } else if (auto atomicOp =
                     mlir::dyn_cast<mlir::tenon::hl::AtomicAddOp>(owner)) {
        if (atomicOp.getBase() == cur)
          return true;
      } else if (auto memStore = mlir::dyn_cast<mlir::memref::StoreOp>(owner)) {
        if (memStore.getMemRef() == cur)
          return true;
      } else if (auto convOp =
                     mlir::dyn_cast<mlir::tenon::hl::ImplicitGemmConvOp>(owner)) {
        if (convOp.getInputs().size() > 2 && convOp.getInputs()[2] == cur)
          return true;
      } else if (auto ggOp =
                     mlir::dyn_cast<mlir::tenon::hl::GroupedGemmOp>(owner)) {
        if (ggOp.getInputs().size() > 3 && ggOp.getInputs()[3] == cur)
          return true;
      } else if (auto qdOp =
                     mlir::dyn_cast<mlir::tenon::hl::QuantDotOp>(owner)) {
        if (qdOp.getInputs().size() > 4 && qdOp.getInputs()[4] == cur)
          return true;
      } else if (auto faOp =
                     mlir::dyn_cast<mlir::tenon::hl::FlashAttentionOp>(owner)) {
        auto ins = faOp.getInputs();
        llvm::StringRef mode = faOp.getMode();
        if (mode == "fwd") {
          if (ins.size() > 3 && ins[3] == cur)
            return true;
          if (faOp.getReturnLse() && ins.size() > 8 && ins[8] == cur)
            return true;
        } else if (mode == "bwd_dkdv") {
          if ((ins.size() > 6 && ins[6] == cur) ||
              (ins.size() > 7 && ins[7] == cur))
            return true;
        } else if (mode == "bwd_dq") {
          if (ins.size() > 6 && ins[6] == cur)
            return true;
        } else if (mode == "paged_decode") {
          if ((ins.size() > 5 && ins[5] == cur) ||
              (ins.size() > 6 && ins[6] == cur))
            return true;
        }
      } else if (auto castOp = mlir::dyn_cast<mlir::memref::CastOp>(owner)) {
        worklist.push_back(castOp.getResult());
      } else if (auto recast =
                     mlir::dyn_cast<mlir::memref::ReinterpretCastOp>(owner)) {
        worklist.push_back(recast.getResult());
      }
    }
  }
  return false;
}

static std::string sanitizeName(const std::string &raw, uint32_t idx) {
  if (raw.empty())
    return "arg" + std::to_string(idx);
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty() || (out[0] >= '0' && out[0] <= '9') || out == "tenon_spack")
    out = "arg_" + out;
  return out;
}

int64_t getArgAlignment(mlir::func::FuncOp funcOp, unsigned argIdx) {
  if (auto a = funcOp.getArgAttrOfType<mlir::IntegerAttr>(argIdx, "tenon.align"))
    return a.getInt();
  return 0;
}

int64_t getArgDivisibility(mlir::func::FuncOp funcOp, unsigned argIdx) {
  if (auto a = funcOp.getArgAttrOfType<mlir::IntegerAttr>(argIdx, "tenon.divisible"))
    return a.getInt();
  return 1;
}

bool isArgIdx32Safe(mlir::func::FuncOp funcOp, unsigned argIdx) {
  if (auto a = funcOp.getArgAttrOfType<mlir::BoolAttr>(argIdx, "tenon.idx32"))
    return a.getValue();
  return false;
}

std::optional<int64_t> getArgConstVal(mlir::func::FuncOp funcOp,
                                      unsigned argIdx) {
  if (auto a = funcOp.getArgAttrOfType<mlir::IntegerAttr>(argIdx, "tenon.const_val"))
    return a.getInt();
  return std::nullopt;
}

std::optional<int64_t> lookupConstexprInt(mlir::func::FuncOp funcOp,
                                          llvm::StringRef name) {
  return mlir::tenon::lookupConstexprInt(funcOp, name);
}

uint32_t resolvePosConstexpr(mlir::func::FuncOp funcOp,
                             std::initializer_list<llvm::StringRef> names,
                             uint32_t fallback) {
  return static_cast<uint32_t>(
      mlir::tenon::resolvePosConstexpr(funcOp, names, fallback));
}

std::optional<unsigned> resolvePtrArg(mlir::Value v) {
  for (int d = 0; d < 8 && v; ++d) {
    if (auto a = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      auto fn = mlir::dyn_cast_or_null<mlir::func::FuncOp>(
          a.getOwner()->getParentOp());
      return (fn && a.getOwner() == &fn.front() &&
              mlir::isa<mlir::MemRefType>(a.getType()))
                 ? std::optional<unsigned>(a.getArgNumber())
                 : std::nullopt;
    }
    mlir::Operation *op = v.getDefiningOp();
    if (!op || !mlir::isa<mlir::memref::CastOp, mlir::memref::ReinterpretCastOp>(op))
      return std::nullopt;
    v = op->getOperand(0);
  }
  return std::nullopt;
}

std::optional<std::string>
resolveScalarLong(mlir::Value v, const std::vector<ParamSlot> &slots,
                  std::optional<int64_t> *constOut) {
  if (constOut)
    *constOut = mlir::tenon::resolveConstInt(v);
  for (int d = 0; d < 8 && v; ++d) {
    if (auto a = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      auto fn = mlir::dyn_cast_or_null<mlir::func::FuncOp>(
          a.getOwner()->getParentOp());
      unsigned i = a.getArgNumber();
      if (fn && a.getOwner() == &fn.front() && i < slots.size() &&
          !slots[i].is_pointer)
        return std::string("long(" + slots[i].name + ")");
      return std::nullopt;
    }
    mlir::Operation *op = v.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(op)) {
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
        return std::to_string(ia.getInt()) + "L";
      if (auto ba = mlir::dyn_cast<mlir::BoolAttr>(cst.getValue()))
        return ba.getValue() ? "1L" : "0L";
      return std::nullopt;
    }
    if (!mlir::isa<mlir::arith::ExtSIOp, mlir::arith::ExtUIOp,
                   mlir::arith::TruncIOp, mlir::arith::IndexCastOp>(op))
      return std::nullopt;
    v = op->getOperand(0);
  }
  return std::nullopt;
}

std::vector<ParamSlot> buildParamSlots(mlir::func::FuncOp funcOp) {
  std::vector<ParamSlot> slots;
  slots.reserve(funcOp.getNumArguments());
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    mlir::BlockArgument arg = funcOp.getArgument(i);
    ParamSlot slot;
    slot.param_index = i;
    slot.buffer_index = i;

    std::string argName;
    if (auto nameAttr =
            funcOp.getArgAttrOfType<mlir::StringAttr>(i, "tenon.name")) {
      argName = nameAttr.getValue().str();
    }
    slot.name = sanitizeName(argName, i);

    auto unsignAttr =
        funcOp.getArgAttrOfType<mlir::BoolAttr>(i, "tenon.unsigned");
    bool isUnsigned = unsignAttr && unsignAttr.getValue();

    if (auto memrefTy = mlir::dyn_cast<mlir::MemRefType>(arg.getType())) {
      slot.is_pointer = true;
      auto writAttr =
          funcOp.getArgAttrOfType<mlir::BoolAttr>(i, "tenon.writable");
      slot.writable =
          (writAttr && writAttr.getValue()) || isMemRefArgWritable(arg);
      slot.dtype = mlirTypeToScalarDType(memrefTy.getElementType());
    } else {
      slot.is_pointer = false;
      slot.writable = false;
      slot.dtype = mlirTypeToScalarDType(arg.getType());
    }
    if (isUnsigned && slot.dtype == ScalarDType::I32)
      slot.dtype = ScalarDType::U32;
    slots.push_back(std::move(slot));
  }

  // Metal limits [[buffer(idx)]] bindings to indices [0, 30] (31 total slots).
  // When a kernel exceeds 31 runtime arguments, pack live scalar parameters
  // into a single constant ulong* buffer slot while keeping pointer buffers
  // direct and omitting dead scalars (marked with bit 30 = 0x40000000).
  if (slots.size() > 31) {
    uint32_t numPtrs = 0;
    for (const ParamSlot &s : slots)
      if (s.is_pointer)
        ++numPtrs;
    if (numPtrs <= 30) {
      bool allowDeadScalar = !funcOp->hasAttr("tenon.epilogue");
      uint32_t ptrIdx = 0;
      uint32_t packBufIdx = numPtrs;
      uint32_t scalarOrd = 0;
      for (ParamSlot &s : slots) {
        if (s.is_pointer) {
          s.buffer_index = ptrIdx++;
        } else if (allowDeadScalar &&
                   funcOp.getArgument(s.param_index).use_empty()) {
          s.buffer_index = 0xC0000000u;
        } else {
          s.buffer_index = 0x80000000u | (packBufIdx << 16) | scalarOrd++;
        }
      }
    }
  }
  return slots;
}

void emitKernelSignature(MslBuilder &b, const std::string &entryName,
                         const std::vector<ParamSlot> &slots,
                         const BuiltinUsage &builtins,
                         uint32_t maxThreadsPerTg) {
  std::vector<std::string> params;
  params.reserve(slots.size() + 6);
  std::optional<uint32_t> spackBufIdx;
  for (const ParamSlot &slot : slots) {
    if (!slot.is_pointer && (slot.buffer_index & 0x80000000u) != 0u) {
      if ((slot.buffer_index & 0x40000000u) == 0u)
        spackBufIdx = (slot.buffer_index >> 16) & 0x3FFFu;
      continue;
    }
    std::string tyStr = scalarDTypeToMsl(slot.dtype);
    std::string decl;
    if (slot.is_pointer) {
      decl = std::string(slot.writable ? "device " : "device const ") + tyStr +
             "* " + slot.name + " [[buffer(" +
             std::to_string(slot.buffer_index) + ")]]";
    } else {
      decl = "constant " + tyStr + "& " + slot.name + " [[buffer(" +
             std::to_string(slot.buffer_index) + ")]]";
    }
    params.push_back(std::move(decl));
  }
  if (spackBufIdx.has_value()) {
    params.push_back("constant ulong* tenon_spack [[buffer(" +
                     std::to_string(*spackBufIdx) + ")]]");
  }
  if (builtins.gid)
    params.push_back("uint3 tenon_gid [[threadgroup_position_in_grid]]");
  if (builtins.npg)
    params.push_back("uint3 tenon_npg [[threadgroups_per_grid]]");
  if (builtins.tid)
    params.push_back("uint tenon_tid [[thread_index_in_threadgroup]]");
  if (builtins.tid3)
    params.push_back("uint3 tenon_tid3 [[thread_position_in_threadgroup]]");
  if (builtins.lane)
    params.push_back("uint tenon_lane [[thread_index_in_simdgroup]]");
  if (builtins.sgid)
    params.push_back("uint tenon_sgid [[simdgroup_index_in_threadgroup]]");

  if (maxThreadsPerTg > 0)
    b.line("[[max_total_threads_per_threadgroup(" +
           std::to_string(maxThreadsPerTg) + ")]]");
  b.line("kernel void " + entryName + "(");
  b.indent();
  b.indent();
  for (size_t i = 0; i < params.size(); ++i) {
    std::string suffix = (i + 1 < params.size()) ? "," : ") {";
    b.line(params[i] + suffix);
  }
  if (params.empty())
    b.line(") {");
  b.dedent();

  if (spackBufIdx.has_value()) {
    for (const ParamSlot &slot : slots) {
      if (slot.is_pointer || (slot.buffer_index & 0x80000000u) == 0u ||
          (slot.buffer_index & 0x40000000u) != 0u)
        continue;
      std::string elem =
          "tenon_spack[" + std::to_string(slot.buffer_index & 0xFFFFu) + "u]";
      switch (slot.dtype) {
      case ScalarDType::I32:
        b.line("const int " + slot.name + " = as_type<int>(uint(" + elem +
               "));");
        break;
      case ScalarDType::U32:
        b.line("const uint " + slot.name + " = uint(" + elem + ");");
        break;
      case ScalarDType::I64:
        b.line("const long " + slot.name + " = as_type<long>(" + elem + ");");
        break;
      case ScalarDType::F32:
        b.line("const float " + slot.name + " = as_type<float>(uint(" + elem +
               "));");
        break;
      case ScalarDType::F16:
        b.line("const half " + slot.name + " = as_type<half>(ushort(" + elem +
               "));");
        break;
      case ScalarDType::Bool:
        b.line("const bool " + slot.name + " = (" + elem + " != 0ul);");
        break;
      }
    }
  }
}

std::string reduceIdentityExpr(llvm::StringRef kind, mlir::Type elemTy) {
  if (auto st = mlir::dyn_cast<mlir::ShapedType>(elemTy))
    elemTy = st.getElementType();
  bool isFloat = elemTy.isF32() || elemTy.isF16();
  bool isF16 = elemTy.isF16();
  if (kind == "sum")
    return isFloat ? formatFloatLiteral(0.0, isF16)
                   : formatIntLiteral(0, elemTy);
  if (kind == "prod")
    return isFloat ? formatFloatLiteral(1.0, isF16)
                   : formatIntLiteral(1, elemTy);
  if (kind == "max" || kind == "argmax") {
    if (isFloat)
      return isF16 ? "half(-INFINITY)" : "(-INFINITY)";
    if (elemTy.isUnsignedInteger(32))
      return "0u";
    if (elemTy.isInteger(64) || elemTy.isIndex())
      return "(-9223372036854775807L - 1L)";
    return "(-2147483647 - 1)";
  }
  if (kind == "min" || kind == "argmin") {
    if (isFloat)
      return isF16 ? "half(INFINITY)" : "INFINITY";
    if (elemTy.isUnsignedInteger(32))
      return "0xffffffffu";
    if (elemTy.isInteger(64) || elemTy.isIndex())
      return "9223372036854775807L";
    return "2147483647";
  }
  if (kind == "any")
    return "false";
  if (kind == "all")
    return "true";
  return "0";
}

std::string reduceCombineExpr(llvm::StringRef kind, const std::string &lhs,
                              const std::string &rhs) {
  if (kind == "sum")
    return "(" + lhs + " + " + rhs + ")";
  if (kind == "prod")
    return "(" + lhs + " * " + rhs + ")";
  if (kind == "max")
    return "max(" + lhs + ", " + rhs + ")";
  if (kind == "min")
    return "min(" + lhs + ", " + rhs + ")";
  if (kind == "any")
    return "(" + lhs + " || " + rhs + ")";
  if (kind == "all")
    return "(" + lhs + " && " + rhs + ")";
  return "(" + lhs + " + " + rhs + ")";
}

std::string simdReduceCall(llvm::StringRef kind, const std::string &expr) {
  if (kind == "sum")
    return "simd_sum(" + expr + ")";
  if (kind == "prod")
    return "simd_product(" + expr + ")";
  if (kind == "max")
    return "simd_max(" + expr + ")";
  if (kind == "min")
    return "simd_min(" + expr + ")";
  if (kind == "any")
    return "simd_any(" + expr + ")";
  if (kind == "all")
    return "simd_all(" + expr + ")";
  return "simd_sum(" + expr + ")";
}

static std::optional<std::string>
formatCommonUnaryActivation(llvm::StringRef op, const std::string &expr,
                            const std::string &fTy, const std::string &hTy,
                            MslBuilder &b, bool vectorMode) {
  if (op == "relu")
    return vectorMode ? ("max(" + expr + ", " + fTy + "(0.0f))")
                      : ("((" + expr + " < 0.0f) ? 0.0f : " + expr + ")");
  if (op == "sigmoid")
    return "(" + fTy + "(1.0f) / (" + fTy + "(1.0f) + exp(-(" + expr + "))))";
  if (op == "silu" || op == "swish")
    return "((" + expr + ") / (" + fTy + "(1.0f) + exp(-(" + expr + "))))";
  if (op == "gelu") {
    b.requireErf();
    return "((" + expr + ") * " + fTy + "(0.5f) * (" + fTy +
           "(1.0f) + tenon_erf((" + expr + ") * " + fTy + "(0.70710678f))))";
  }
  if (op == "tanh") {
    b.requireTanh();
    return "tenon_tanh(" + expr + ")";
  }
  if (op == "exp")
    return "exp(" + expr + ")";
  if (op == "log")
    return "log(" + expr + ")";
  if (op == "abs")
    return "fabs(" + expr + ")";
  if (op == "neg")
    return "-(" + expr + ")";
  if (op == "sqrt")
    return "sqrt(" + expr + ")";
  if (op == "cast_f16")
    return hTy + "(" + expr + ")";
  if (op == "cast_f32")
    return fTy + "(" + expr + ")";
  return std::nullopt;
}

std::string emitEpilogueDag(const std::vector<std::string> &dagOps,
                            const std::string &inputExpr, MslBuilder &b,
                            int64_t vecWidth) {
  std::string cur = inputExpr;
  std::string fTy = (vecWidth > 1) ? ("float" + std::to_string(vecWidth))
                                   : std::string("float");
  std::string hTy = (vecWidth > 1) ? ("half" + std::to_string(vecWidth))
                                   : std::string("half");
  for (const std::string &op : dagOps) {
    if (auto next = formatCommonUnaryActivation(op, cur, fTy, hTy, b, true))
      cur = std::move(*next);
  }
  return cur;
}

bool computeSgmmTileConfig(uint32_t bm, uint32_t bn, uint32_t bk,
                           uint32_t numSg, bool isF16, bool bNativeT,
                           uint32_t extraSramBytes, uint32_t maxSramBytes,
                           SgmmTileConfig &out, std::string &err,
                           uint32_t padOverride) {
  if (bm < 8u || (bm % 8u) != 0u || bn < 8u || (bn % 8u) != 0u || bk < 8u ||
      (bk % 8u) != 0u) {
    err = "SGMM tile dimensions (BM, BN, BK) must be positive multiples of 8";
    return false;
  }
  if (numSg == 0u || numSg * 32u > 1024u) {
    err = "SGMM num_simdgroups out of M1 range [1, 32]";
    return false;
  }
  int64_t bestM64 = 0, bestN64 = 0, tm64 = 0, tn64 = 0;
  if (!mlir::tenon::factorSgGrid(bm, bn, numSg, 1024, bestM64, bestN64, tm64,
                                 tn64)) {
    err = "SGMM cannot factor num_simdgroups across (BM/8, BN/8) tile";
    return false;
  }
  uint32_t bestM = static_cast<uint32_t>(bestM64),
           bestN = static_cast<uint32_t>(bestN64);
  uint32_t eb = isF16 ? 2u : 4u;
  uint32_t pad = (padOverride != UINT32_MAX) ? padOverride : (isF16 ? 8u : 4u);
  auto calc = [&](uint32_t p) -> uint32_t {
    uint32_t aLd = bk + p;
    uint32_t bLd = bNativeT ? (bk + p) : (bn + p);
    uint32_t sbE = bNativeT ? (bn * bLd) : (bk * bLd);
    return (bm * aLd + sbE) * eb + extraSramBytes;
  };
  uint32_t smem = calc(pad);
  if (smem > maxSramBytes && pad > 0u) {
    pad = 0u;
    smem = calc(0u);
  }
  if (smem > maxSramBytes) {
    err = "SGMM tile exceeds target 32 KB threadgroup SRAM limit";
    return false;
  }
  out.bm = bm;
  out.bn = bn;
  out.bk = bk;
  out.numSg = numSg;
  out.tgThreads = numSg * 32u;
  out.sgM = bestM;
  out.sgN = bestN;
  out.tm = static_cast<uint32_t>(tm64);
  out.tn = static_cast<uint32_t>(tn64);
  out.padA = pad;
  out.padB = pad;
  out.aLd = bk + pad;
  out.bLd = bNativeT ? (bk + pad) : (bn + pad);
  out.sbElems = bNativeT ? (bn * out.bLd) : (bk * out.bLd);
  out.smemBytes = smem;
  out.bNativeT = bNativeT;
  out.isF16 = isF16;
  return true;
}

void emitSgmmLaneCoords(MslBuilder &b, const SgmmTileConfig &c) {
  b.line("uint t_sg_row = (tenon_sgid / " + std::to_string(c.sgN) + "u) * " +
         std::to_string(c.tm * 8u) + "u;");
  b.line("uint t_sg_col = (tenon_sgid % " + std::to_string(c.sgN) + "u) * " +
         std::to_string(c.tn * 8u) + "u;");
  b.line("uint t_qid = tenon_lane >> 2u;");
  b.line("uint t_fr = (t_qid & 4u) + ((tenon_lane >> 1u) & 3u);");
  b.line("uint t_fc = ((t_qid & 2u) << 1u) + ((tenon_lane & 1u) << 1u);");
}

void emitSgmmMma2Compute(MslBuilder &b, const SgmmTileConfig &c,
                         const std::string &saName, const std::string &sbName,
                         bool pipeKs) {
  if (c.isF16) b.requireMma2F16();
  else b.requireMma2F32();
  std::string v2 = c.isF16 ? "half2" : "float2";
  std::string fn = c.isF16 ? "tenon_mma2_f16" : "tenon_mma2_f32";
  auto addConst = [](const std::string &base, uint32_t off) -> std::string {
    return (off == 0u) ? base : (base + " + " + std::to_string(off) + "u");
  };
  auto loadBExpr = [&](uint32_t j, uint32_t ks) -> std::string {
    if (c.bNativeT) {
      std::string col0 = "(t_sg_col + " + std::to_string(j * 8u) + "u + t_fc)";
      std::string k0 = "(" + std::to_string(ks) + "u + t_fr)";
      return v2 + "(" + sbName + "[" + col0 + " * " + std::to_string(c.bLd) +
             "u + " + k0 + "], " + sbName + "[(" + col0 + " + 1u) * " +
             std::to_string(c.bLd) + "u + " + k0 + "])";
    }
    return "*(threadgroup const " + v2 + "*)(" + sbName + " + " +
           addConst("t_sb_rd", ks * c.bLd + j * 8u) + ")";
  };
  auto loadAExpr = [&](uint32_t i, uint32_t ks) -> std::string {
    return "*(threadgroup const " + v2 + "*)(" + saName + " + " +
           addConst("t_sa_rd", i * 8u * c.aLd + ks) + ")";
  };
  b.line("{");
  b.indent();
  b.line("uint t_sa_rd = (t_sg_row + t_fr) * " + std::to_string(c.aLd) + "u + t_fc;");
  if (!c.bNativeT)
    b.line("uint t_sb_rd = t_fr * " + std::to_string(c.bLd) + "u + t_sg_col + t_fc;");
  // Software-pipeline threadgroup fragment loads across ks steps with double B regs
  // when accumulator footprint is small (<= 8 frags), staying well below M1's reg cliff.
  if (pipeKs && c.bk >= 16u && (c.tm * c.tn <= 8u)) {
    for (uint32_t j = 0u; j < c.tn; ++j)
      b.line(v2 + " t_fb_" + std::to_string(j) + " = " + loadBExpr(j, 0u) + ";");
    for (uint32_t i = 0u; i < c.tm; ++i)
      b.line(v2 + " t_fa_" + std::to_string(i) + " = " + loadAExpr(i, 0u) + ";");
    for (uint32_t j = 0u; j < c.tn; ++j)
      b.line(v2 + " t_nb_" + std::to_string(j) + ";");
    for (uint32_t ks = 0u; ks < c.bk; ks += 8u) {
      bool hasNext = (ks + 8u < c.bk);
      if (hasNext) {
        for (uint32_t j = 0u; j < c.tn; ++j)
          b.line("t_nb_" + std::to_string(j) + " = " + loadBExpr(j, ks + 8u) + ";");
      }
      for (uint32_t i = 0u; i < c.tm; ++i) {
        for (uint32_t j = 0u; j < c.tn; ++j) {
          std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
          b.line(cij + " = " + fn + "(t_fa_" + std::to_string(i) + ", t_fb_" +
                 std::to_string(j) + ", " + cij + ");");
        }
        if (hasNext)
          b.line("t_fa_" + std::to_string(i) + " = " + loadAExpr(i, ks + 8u) + ";");
      }
      if (hasNext) {
        for (uint32_t j = 0u; j < c.tn; ++j)
          b.line("t_fb_" + std::to_string(j) + " = t_nb_" + std::to_string(j) + ";");
      }
    }
    b.dedent();
    b.line("}");
    return;
  }
  // Zero-extra-register in-place ks pipelining: at the final M-row of each ks step,
  // reuse t_fa_n for next ks's A[0] and overwrite each t_fb_j immediately after its last MMA.
  for (uint32_t j = 0u; j < c.tn; ++j)
    b.line(v2 + " t_fb_" + std::to_string(j) + " = " + loadBExpr(j, 0u) + ";");
  b.line(v2 + " t_fa_c = " + loadAExpr(0u, 0u) + ", t_fa_n;");
  for (uint32_t ks = 0u; ks < c.bk; ks += 8u) {
    bool hasNextK = (ks + 8u < c.bk);
    for (uint32_t i = 0u; i < c.tm; ++i) {
      bool hasNextI = (i + 1u < c.tm);
      if (hasNextI)
        b.line("t_fa_n = " + loadAExpr(i + 1u, ks) + ";");
      else if (hasNextK)
        b.line("t_fa_n = " + loadAExpr(0u, ks + 8u) + ";");
      for (uint32_t j = 0u; j < c.tn; ++j) {
        std::string cij = "t_c_" + std::to_string(i) + "_" + std::to_string(j);
        b.line(cij + " = " + fn + "(t_fa_c, t_fb_" + std::to_string(j) + ", " + cij + ");");
        if (!hasNextI && hasNextK)
          b.line("t_fb_" + std::to_string(j) + " = " + loadBExpr(j, ks + 8u) + ";");
      }
      if (hasNextI || hasNextK) b.line("t_fa_c = t_fa_n;");
    }
  }
  b.dedent();
  b.line("}");
}

std::string toLowerSnake(llvm::StringRef raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw)
    out.push_back(c == '-' ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}

bool parseEpilogueAttr(mlir::func::FuncOp funcOp, std::vector<EpilogueStep> &out) {
  out.clear();
  auto arr = funcOp->getAttrOfType<mlir::ArrayAttr>("tenon.epilogue");
  if (!arr || arr.empty()) return false;
  for (mlir::Attribute attr : arr) {
    auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
    if (!dict) continue;
    auto opAttr = dict.getAs<mlir::StringAttr>("op");
    if (!opAttr) continue;
    EpilogueStep st;
    st.op = toLowerSnake(opAttr.getValue());
    if (auto p0 = dict.getAs<mlir::FloatAttr>("param0")) st.param0 = p0.getValueAsDouble();
    if (auto p1 = dict.getAs<mlir::FloatAttr>("param1")) st.param1 = p1.getValueAsDouble();
    if (auto ai = dict.getAs<mlir::IntegerAttr>("arg_idx")) st.argIdx = ai.getInt();
    out.push_back(std::move(st));
  }
  return !out.empty();
}

void emitEpilogueDag(MslBuilder &b, const std::vector<EpilogueStep> &steps,
                     const std::string &v, const std::string &colExpr,
                     const std::string &elemIdxExpr,
                     const std::vector<ParamSlot> &slots) {
  auto slot = [&](int64_t idx) -> std::string {
    return (idx >= 0 && static_cast<size_t>(idx) < slots.size())
               ? slots[static_cast<size_t>(idx)].name
               : ("arg" + std::to_string(std::max<int64_t>(0, idx)));
  };
  bool declReg[8] = {};
  for (const EpilogueStep &st : steps) {
    const std::string &op = st.op;
    const std::string p0 = formatExactFloatLiteral(st.param0);
    const std::string p1 = formatExactFloatLiteral(st.param1);
    if (op == "add_const") b.line(v + " = " + v + " + " + p0 + ";");
    else if (op == "sub_const") b.line(v + " = " + v + " - " + p0 + ";");
    else if (op == "rsub_const") b.line(v + " = " + p0 + " - " + v + ";");
    else if (op == "mul_const") b.line(v + " = " + v + " * " + p0 + ";");
    else if (op == "div_const") b.line(v + " = " + v + " / " + p0 + ";");
    else if (op == "min_const")
      b.line(std::isnan(st.param0) ? (v + " = NAN;") : (v + " = (" + v + " > " + p0 + ") ? " + p0 + " : " + v + ";"));
    else if (op == "max_const")
      b.line(std::isnan(st.param0) ? (v + " = NAN;") : (v + " = (" + v + " < " + p0 + ") ? " + p0 + " : " + v + ";"));
    else if (op == "clamp" || op == "hardtanh")
      b.line((std::isnan(st.param0) || std::isnan(st.param1))
                 ? (v + " = NAN;")
                 : (v + " = (" + v + " < " + p0 + ") ? " + p0 + " : ((" + v + " > " + p1 + ") ? " + p1 + " : " + v + ");"));
    else if (op == "add_bias") b.line(v + " = " + v + " + float(" + slot(st.argIdx) + "[" + colExpr + "]);");
    else if (op == "sub_bias") b.line(v + " = " + v + " - float(" + slot(st.argIdx) + "[" + colExpr + "]);");
    else if (op == "mul_bias") b.line(v + " = " + v + " * float(" + slot(st.argIdx) + "[" + colExpr + "]);");
    else if (op == "div_bias") b.line(v + " = " + v + " / float(" + slot(st.argIdx) + "[" + colExpr + "]);");
    else if (op == "min_bias") { b.requireNanMinMax(); b.line(v + " = tenon_nanmin(" + v + ", float(" + slot(st.argIdx) + "[" + colExpr + "]));"); }
    else if (op == "max_bias") { b.requireNanMinMax(); b.line(v + " = tenon_nanmax(" + v + ", float(" + slot(st.argIdx) + "[" + colExpr + "]));"); }
    else if (op == "add_scalar") b.line(v + " = " + v + " + float(" + slot(st.argIdx) + ");");
    else if (op == "sub_scalar") b.line(v + " = " + v + " - float(" + slot(st.argIdx) + ");");
    else if (op == "mul_scalar") b.line(v + " = " + v + " * float(" + slot(st.argIdx) + ");");
    else if (op == "div_scalar") b.line(v + " = " + v + " / float(" + slot(st.argIdx) + ");");
    else if (op == "add_residual") b.line(v + " = " + v + " + float(" + slot(st.argIdx) + "[" + elemIdxExpr + "]);");
    else if (op == "sub_residual") b.line(v + " = " + v + " - float(" + slot(st.argIdx) + "[" + elemIdxExpr + "]);");
    else if (op == "mul_residual") b.line(v + " = " + v + " * float(" + slot(st.argIdx) + "[" + elemIdxExpr + "]);");
    else if (op == "save_reg") {
      int s = static_cast<int>(std::clamp<int64_t>(st.argIdx, 0, 7));
      b.line((declReg[s] ? "" : "float ") + std::string("t_esav") + std::to_string(s) + " = " + v + ";");
      declReg[s] = true;
    } else if (op == "add_saved") b.line(v + " = " + v + " + t_esav" + std::to_string(std::clamp<int64_t>(st.argIdx, 0, 7)) + ";");
    else if (op == "sub_saved") b.line(v + " = " + v + " - t_esav" + std::to_string(std::clamp<int64_t>(st.argIdx, 0, 7)) + ";");
    else if (op == "mul_saved") b.line(v + " = " + v + " * t_esav" + std::to_string(std::clamp<int64_t>(st.argIdx, 0, 7)) + ";");
    else if (op == "leaky_relu") b.line(v + " = (" + v + " > 0.0f) ? " + v + " : (" + v + " * " + p0 + ");");
    else if (op == "gelu_tanh") { b.requireTanh(); b.line(v + " = 0.5f * " + v + " * (1.0f + tenon_tanh(0.7978845608028654f * (" + v + " + 0.044715f * " + v + " * " + v + " * " + v + ")));"); }
    else if (op == "mish") { b.requireTanh(); b.line("{ float t_sp = (" + v + " > 20.0f) ? " + v + " : log(1.0f + exp(" + v + ")); " + v + " = " + v + " * tenon_tanh(t_sp); }"); }
    else if (op == "hardswish") b.line(v + " = (" + v + " <= -3.0f) ? 0.0f : ((" + v + " >= 3.0f) ? " + v + " : (" + v + " * (" + v + " + 3.0f) * 0.1666666716337204f));");
    else if (op == "hardsigmoid") b.line(v + " = (" + v + " <= -3.0f) ? 0.0f : ((" + v + " >= 3.0f) ? 1.0f : ((" + v + " + 3.0f) * 0.1666666716337204f));");
    else if (op == "elu") b.line(v + " = (" + v + " > 0.0f) ? " + v + " : (" + p0 + " * (exp((" + v + " > 0.0f) ? 0.0f : " + v + ") - 1.0f));");
    else if (op == "selu") b.line(v + " = (" + v + " > 0.0f) ? (1.0507009873554805f * " + v + ") : (1.7580993408473768f * (exp((" + v + " > 0.0f) ? 0.0f : " + v + ") - 1.0f));");
    else if (op == "softplus") {
      double beta = (st.param0 == 0.0) ? 1.0 : st.param0;
      double thr = (st.param0 == 0.0 && st.param1 == 0.0) ? 20.0 : st.param1;
      std::string bs = formatExactFloatLiteral(beta), ts = formatExactFloatLiteral(thr);
      b.line(v + " = (" + v + " * " + bs + " > " + ts + ") ? " + v + " : (log(1.0f + exp(" + v + " * " + bs + ")) / " + bs + ");");
    } else if (op == "softsign") b.line(v + " = " + v + " / (1.0f + fabs(" + v + "));");
    else if (auto unary = formatCommonUnaryActivation(op, v, "float", "half", b, false))
      b.line(v + " = " + *unary + ";");
  }
}

std::string deviceVec4LoadExpr(const std::string &vecTy,
                               const std::string &packedVecTy,
                               const std::string &addrExpr, bool aligned16,
                               bool constFirst) {
  const char *qual = constFirst ? "const device " : "device const ";
  if (aligned16)
    return "(*(" + std::string(qual) + vecTy + "*)(" + addrExpr + "))";
  return vecTy + "(*(" + std::string(qual) + packedVecTy + "*)(" + addrExpr + "))";
}

std::string deviceVec4LoadExpr(mlir::Type elemTy, const std::string &ptrExpr,
                               const std::string &idxExpr, bool aligned16,
                               bool constFirst) {
  std::string vTy = mlirVecTypeToMsl(elemTy, 4);
  return deviceVec4LoadExpr(vTy, "packed_" + vTy, ptrExpr + " + " + idxExpr,
                            aligned16, constFirst);
}

std::string deviceVec4StoreExpr(mlir::Type elemTy, const std::string &ptrExpr,
                                const std::string &idxExpr,
                                const std::string &valExpr, bool aligned16) {
  std::string vTy = mlirVecTypeToMsl(elemTy, 4);
  std::string addr = ptrExpr + " + " + idxExpr;
  if (aligned16)
    return "*(device " + vTy + "*)(" + addr + ") = " + valExpr;
  return "*(device packed_" + vTy + "*)(" + addr + ") = packed_" + vTy + "(" +
         valExpr + ")";
}

} // namespace tenon::m1::detail
