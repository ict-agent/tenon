#include "HipTilePipelineTranslator.hpp"
#include "HipTilePipelineInternal.hpp"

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
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

constexpr int64_t kWaveSize = 64;
constexpr uint32_t kLdsPrefCap = 32768u;
constexpr uint32_t kLdsCacheBudget = 16384u;
constexpr uint32_t kLdsHardCap = 65536u;

uint32_t align16(uint32_t v) { return (v + 15u) & ~15u; }
int64_t align16_i64(int64_t v) { return ((v + 15) / 16) * 16; }
int64_t align4_i64(int64_t v) { return ((v + 3) / 4) * 4; }

ScalarDType to_scalar_dtype(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  if (ty.isF32()) return ScalarDType::F32;
  if (ty.isF16()) return ScalarDType::F16;
  if (ty.isBF16()) return ScalarDType::BF16;
  if (ty.isInteger(64)) return ScalarDType::I64;
  if (ty.isInteger(32)) return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16)) return ScalarDType::I16;
  if (ty.isInteger(8)) return ScalarDType::I8;
  if (ty.isInteger(1)) return ScalarDType::Bool;
  return mlir::isa<FloatType>(ty) ? ScalarDType::F32 : ScalarDType::I32;
}

int32_t elem_bytes_of(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  else if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  if (ty.isInteger(64) || ty.isIndex() || ty.isF64()) return 8;
  if (ty.isF32() || ty.isInteger(32)) return 4;
  if (ty.isF16() || ty.isBF16() || ty.isInteger(16)) return 2;
  return 1;
}

std::string mlir_elem_ctype(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  else if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  if (ty.isF64()) return "double";
  if (ty.isF32()) return "float";
  if (ty.isF16()) return "_Float16";
  if (ty.isBF16()) return "uint16_t";
  if (ty.isInteger(64) || ty.isIndex()) return "int64_t";
  if (ty.isInteger(32)) return ty.isUnsignedInteger() ? "uint32_t" : "int32_t";
  if (ty.isInteger(16)) return "int16_t";
  if (ty.isInteger(8)) return "int8_t";
  if (ty.isInteger(1)) return "bool";
  return "float";
}

std::string lds_storage_ctype(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  return ty.isInteger(1) ? "uint8_t" : mlir_elem_ctype(ty);
}

std::string ptr_ctype(ScalarDType dt) {
  return (dt == ScalarDType::Bool) ? "uint8_t" : hip_scalar_ctype(dt);
}

std::string scalar_arg_ctype(ScalarDType dt, Type ty) {
  if (ty.isF64()) return "double";
  if (dt == ScalarDType::F32) return "float";
  if (dt == ScalarDType::I64) return "int64_t";
  if (dt == ScalarDType::U32) return "uint32_t";
  return "int32_t";
}

bool is_arg_writable(BlockArgument arg) {
  SmallVector<Value, 8> wl{arg};
  llvm::DenseSet<Value> seen;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!seen.insert(cur).second) continue;
    for (OpOperand &u : cur.getUses()) {
      Operation *ow = u.getOwner();
      if (auto st = mlir::dyn_cast<thl::StoreOp>(ow)) {
        if (st.getBase() == cur) return true;
      } else if (auto at = mlir::dyn_cast<thl::AtomicAddOp>(ow)) {
        if (at.getBase() == cur) return true;
      } else if (auto ms = mlir::dyn_cast<memref::StoreOp>(ow)) {
        if (ms.getMemref() == cur) return true;
      } else if (auto mc = mlir::dyn_cast<memref::CastOp>(ow)) {
        wl.push_back(mc.getResult());
      }
    }
  }
  return false;
}

std::string zero_lit(Type elem_ty) {
  std::string ct = mlir_elem_ctype(elem_ty);
  if (elem_ty.isBF16()) return "uint16_t(0)";
  if (ct == "float") return "0.0f";
  if (ct == "double") return "0.0";
  if (ct == "_Float16") return "static_cast<_Float16>(0.0f)";
  return (ct == "bool") ? "false" : ("static_cast<" + ct + ">(0)");
}

std::string float_lit(double v, Type elem_ty) {
  std::string ct = mlir_elem_ctype(elem_ty);
  if (elem_ty.isBF16()) return "f32_to_bf16(" + hip_float_lit(v) + ")";
  if (ct == "_Float16") return "static_cast<_Float16>(" + hip_float_lit(v) + ")";
  if (ct == "double") {
    if (std::isnan(v)) return "static_cast<double>(NAN)";
    if (std::isinf(v)) return v > 0 ? "static_cast<double>(INFINITY)" : "static_cast<double>(-INFINITY)";
    std::ostringstream o;
    o << std::scientific << v;
    return o.str();
  }
  if (std::isnan(v)) return "NAN";
  if (std::isinf(v)) return v > 0 ? "INFINITY" : "-INFINITY";
  return hip_float_lit(v);
}

std::string uct_of(const std::string &ct) {
  if (ct == "int64_t") return "uint64_t";
  if (ct == "int16_t") return "uint16_t";
  if (ct == "int8_t") return "uint8_t";
  return "uint32_t";
}

std::string render_const_val(arith::ConstantOp cst) {
  Attribute a = cst.getValue();
  Type ty = cst.getType();
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  if (auto ia = mlir::dyn_cast<IntegerAttr>(a))
    return ty.isInteger(1) ? (ia.getInt() ? "true" : "false") : (std::to_string(ia.getInt()) + (ty.isInteger(64) || ty.isIndex() ? "LL" : ""));
  if (auto fa = mlir::dyn_cast<FloatAttr>(a))
    return float_lit(fa.getValue().convertToDouble(), ty);
  if (auto da = mlir::dyn_cast<DenseElementsAttr>(a); da && da.isSplat()) {
    if (mlir::isa<FloatType>(ty))
      return float_lit(da.getSplatValue<APFloat>().convertToDouble(), ty);
    if (ty.isInteger(1)) return da.getSplatValue<bool>() ? "true" : "false";
    return std::to_string(da.getSplatValue<APInt>().getSExtValue()) + (ty.isInteger(64) || ty.isIndex() ? "LL" : "");
  }
  return zero_lit(ty);
}

bool is_zero_const_tensor(Value v) {
  while (v) {
    if (auto sp = v.getDefiningOp<thl::SplatOp>()) { v = sp.getInput(); continue; }
    if (auto bc = v.getDefiningOp<thl::BroadcastOp>()) { v = bc.getInput(); continue; }
    break;
  }
  auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
  if (!cst) return false;
  if (auto fa = mlir::dyn_cast<FloatAttr>(cst.getValue())) return fa.getValue().convertToDouble() == 0.0;
  if (auto da = mlir::dyn_cast<DenseElementsAttr>(cst.getValue()); da && da.isSplat()) {
    if (mlir::isa<FloatType>(da.getElementType()))
      return da.getSplatValue<APFloat>().convertToDouble() == 0.0;
    if (mlir::isa<IntegerType>(da.getElementType()))
      return da.getSplatValue<APInt>().isZero();
  }
  return false;
}

enum class FragLayout { RowMajor, ColContig };

struct WaveGrid {
  int64_t wm_cnt = 1, wn_cnt = 1;
  int64_t tm_w = 1, tn_w = 1;
  int64_t mp = 16, np = 16;
  FragLayout layout = FragLayout::RowMajor;
};

WaveGrid choose_wave_grid(int64_t m, int64_t n, bool col_contig = false,
                          int64_t max_waves = 4) {
  WaveGrid g;
  g.mp = align16_i64(std::max<int64_t>(1, m));
  g.np = align16_i64(std::max<int64_t>(1, n));
  g.layout = col_contig ? FragLayout::ColContig : FragLayout::RowMajor;
  int64_t tm = g.mp / 16;
  int64_t tn = g.np / 16;
  if (col_contig) {
    g.wm_cnt = 1;
    for (int64_t w = std::min(max_waves, tm); w >= 1; --w) {
      if ((tm % w) == 0) {
        g.wm_cnt = w;
        break;
      }
    }
    g.wn_cnt = 1;
  } else if (max_waves >= 4) {
    if ((tm % 2 == 0) && (tn % 2 == 0)) { g.wm_cnt = 2; g.wn_cnt = 2; }
    else if (tn % 4 == 0) { g.wm_cnt = 1; g.wn_cnt = 4; }
    else if (tm % 4 == 0) { g.wm_cnt = 4; g.wn_cnt = 1; }
    else if (tn % 2 == 0) { g.wm_cnt = 1; g.wn_cnt = 2; }
    else if (tm % 2 == 0) { g.wm_cnt = 2; g.wn_cnt = 1; }
    else { g.wm_cnt = 1; g.wn_cnt = 1; }
  } else if (max_waves >= 2) {
    if (tm % 2 == 0) { g.wm_cnt = 2; g.wn_cnt = 1; }
    else if (tn % 2 == 0) { g.wm_cnt = 1; g.wn_cnt = 2; }
    else { g.wm_cnt = 1; g.wn_cnt = 1; }
  } else {
    g.wm_cnt = 1;
    g.wn_cnt = 1;
  }
  g.tm_w = tm / g.wm_cnt;
  g.tn_w = tn / g.wn_cnt;
  return g;
}

struct FragDesc {
  std::string var;
  WaveGrid grid;
  int64_t rows = 0, cols = 0;
  bool is_loop_acc = false;
  FragLayout layout = FragLayout::RowMajor;
};

struct RowFragDesc {
  std::string var;
  WaveGrid grid;
  int64_t rows = 0;
};

struct LdsSlot {
  uint32_t offset = 0;
  uint32_t size = 0;
  SmallVector<int64_t, 4> shape;
  Type elem_ty;
  bool dirty = false;
};

struct LazyLoad2DDesc {
  thl::LoadOp op;
  SmallVector<int64_t, 4> shape;
  Type elem_ty;
};

struct ValRepr {
  enum Kind { None, Scalar, Inline, Lds, Frag, RowFrag, Permute, LazyLoad } kind = None;
  std::string scalar_expr;
  Type elem_ty;
  SmallVector<int64_t, 4> shape;
  LdsSlot lds;
  FragDesc frag;
  RowFragDesc row_frag;
  Value base_val;
  thl::LoadOp lazy_load;
};

class TilePipelineTranslator {
 public:
  TilePipelineTranslator(func::FuncOp entry, const AmdTargetSpec &spec,
                         const CompileOptions &opts)
      : entry_(entry), spec_(spec), opts_(opts) {}

  TranslateResult run() {
    TranslateResult res;
    res.launch_spec.kernel_name = entry_.getName().str();
    res.launch_spec.mlir_bridge_active = true;
    res.launch_spec.target_arch = std::string(spec_.arch_name);
    res.launch_spec.block_y = 1;
    res.launch_spec.block_z = 1;
    res.launch_spec.vec_width = 4;
    res.launch_spec.backend_path = "hip_mlir_tile_pipeline_mfma";
    res.backend_path = "hip_mlir_tile_pipeline_mfma";

    if (auto fm = entry_->getAttrOfType<BoolAttr>("tenon.fast_math"))
      fast_math_ = fm.getValue();

    Region &fn_reg = entry_.getBody();
    if (fn_reg.empty()) {
      res.error = "Empty func.func body";
      return res;
    }

    analyze_row_frag_pipeline();
    analyze_inline_candidates();
    res.launch_spec.block_x = static_cast<int32_t>(block_threads_);

    std::ostringstream sig;
    for (unsigned i = 0; i < entry_.getNumArguments(); ++i) {
      BlockArgument arg = entry_.getArgument(i);
      std::string name = "arg" + std::to_string(i);
      if (auto nm = entry_.getArgAttrOfType<StringAttr>(i, "tenon.name"))
        name = nm.getValue().str();
      ParamSlot slot;
      slot.name = name;
      slot.dtype = to_scalar_dtype(arg.getType());
      if (auto al = entry_.getArgAttrOfType<IntegerAttr>(i, "tenon.alignment"))
        slot.align_bytes = static_cast<int32_t>(al.getInt());
      else if (auto dv = entry_.getArgAttrOfType<IntegerAttr>(i, "tenon.divisibility"))
        slot.align_bytes = static_cast<int32_t>(dv.getInt());
      else
        slot.align_bytes = elem_bytes_of(arg.getType());

      if (i > 0) sig << ", ";
      if (mlir::isa<MemRefType>(arg.getType())) {
        slot.is_pointer = true;
        slot.is_writable = is_arg_writable(arg);
        if (!slot.is_writable) sig << "const ";
        sig << ptr_ctype(slot.dtype) << "* __restrict__ " << name;
        arg_ptrs_[arg] = name;
        arg_ptr_tys_[arg] = arg.getType();
      } else {
        std::string pty = scalar_arg_ctype(slot.dtype, arg.getType());
        sig << pty << " " << name;
        ValRepr vr;
        vr.kind = ValRepr::Scalar;
        vr.elem_ty = arg.getType();
        if (vr.elem_ty.isInteger(1)) {
          vr.scalar_expr = fresh("ba_");
          body_ << indent_ << "const bool " << vr.scalar_expr << " = (" << name << " != 0);\n";
        } else if (mlir_elem_ctype(vr.elem_ty) != pty) {
          vr.scalar_expr = fresh("sa_");
          body_ << indent_ << "const " << mlir_elem_ctype(vr.elem_ty) << " " << vr.scalar_expr
                << " = static_cast<" << mlir_elem_ctype(vr.elem_ty) << ">(" << name << ");\n";
        } else {
          vr.scalar_expr = name;
        }
        val_map_[arg] = std::move(vr);
      }
      res.launch_spec.params.push_back(std::move(slot));
    }

    body_ << indent_ << "const int32_t _tid = static_cast<int32_t>(threadIdx.x);\n"
          << indent_ << "if (_tid < 0 || _tid >= " << block_threads_ << ") __builtin_unreachable();\n"
          << indent_ << "const int32_t _w = __builtin_amdgcn_readfirstlane(_tid >> 6);\n"
          << indent_ << "const int32_t _lane = _tid & 63;\n"
          << indent_ << "const int32_t _lrc = _lane & 15;\n"
          << indent_ << "const int32_t _lgrp = _lane >> 4;\n";

    if (!emit_block(fn_reg.front())) {
      res.error = error_.empty() ? "Unsupported op in HipTilePipelineTranslator" : error_;
      return res;
    }

    uint32_t final_lds = align16(std::max<uint32_t>(16u, max_lds_bytes_));
    if (final_lds > kLdsHardCap) {
      res.error = "HipTilePipelineTranslator exceeded 64 KiB LDS hard limit: " +
                  std::to_string(final_lds);
      return res;
    }
    res.launch_spec.static_lds_bytes = static_cast<int32_t>(final_lds);
    res.launch_spec.num_stages = 1;

    int64_t max_dot_mn = 0;
    bool has_reduce_op = false;
    entry_.walk([&](Operation *op) {
      if (mlir::isa<thl::ReduceOp>(op)) has_reduce_op = true;
      if (auto dop = mlir::dyn_cast<thl::DotOp>(op)) {
        if (auto drt = mlir::dyn_cast<RankedTensorType>(dop.getResult().getType()); drt && drt.getRank() == 2) {
          max_dot_mn = std::max(max_dot_mn, drt.getDimSize(0) * drt.getDimSize(1));
        }
      }
    });
    const bool use_2wave_cap = (!has_reduce_op && max_dot_mn >= 8192);

    std::ostringstream src;
    src << hip_kernel_preamble(AmdModuleIR{}, spec_)
        << "template <typename T>\n"
        << "__device__ __forceinline__ T _tenon_sel(bool c, T a, T b) { return c ? a : b; }\n"
        << "__device__ __forceinline__ float _tenon_fast_exp2(float x) {\n"
        << "  float r; asm(\"v_exp_f32 %0, %1\" : \"=v\"(r) : \"v\"(x)); return r;\n"
        << "}\n"
        << "__device__ __forceinline__ uint2 _tenon_dpp_transpose_4x4(uint32_t p0, uint32_t p1, int lane) {\n"
        << "  int k = lane & 3;\n"
        << "  uint32_t s1 = (k & 2) ? p0 : p1, m1 = (k & 2) ? p1 : p0;\n"
        << "  uint32_t r1 = uint32_t(__builtin_amdgcn_mov_dpp(int(s1), 0x04e, 0xf, 0xf, true));\n"
        << "  uint32_t ev = (k & 2) ? r1 : m1, od = (k & 2) ? m1 : r1;\n"
        << "  uint32_t rlo = (ev & 0xffffu) | ((od & 0xffffu) << 16);\n"
        << "  uint32_t rhi = (ev >> 16) | (od & 0xffff0000u);\n"
        << "  uint32_t s2 = (k & 1) ? rlo : rhi, m2 = (k & 1) ? rhi : rlo;\n"
        << "  uint32_t r2 = uint32_t(__builtin_amdgcn_mov_dpp(int(s2), 0x0b1, 0xf, 0xf, true));\n"
        << "  uint32_t c02 = (k & 1) ? r2 : m2, c13 = (k & 1) ? m2 : r2;\n"
        << "  return uint2{(c02 & 0xffffu) | ((c13 & 0xffffu) << 16), (c02 >> 16) | (c13 & 0xffff0000u)};\n"
        << "}\n"
        << "__device__ __forceinline__ float _tenon_fast_tanhf(float x) {\n"
        << "  float ax = fabsf(x);\n"
        << "  float x2 = x * x;\n"
        << "  float p = x * (1.0f + x2 * (-0.33333334f + x2 * (0.13333334f - x2 * 0.053968254f)));\n"
        << "  float ex = __expf(-2.0f * ax);\n"
        << "  float q = copysignf((1.0f - ex) / (1.0f + ex), x);\n"
        << "  return (ax < 0.125f) ? p : q;\n"
        << "}\n"
        << "__device__ __forceinline__ int64_t _tenon_rfl_i64(int64_t x) {\n"
        << "  uint64_t u = static_cast<uint64_t>(x);\n"
        << "  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));\n"
        << "  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));\n"
        << "  return static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));\n"
        << "}\n"
        << "\nextern \"C\" __global__ __launch_bounds__(" << block_threads_
        << (use_2wave_cap ? ", 2" : "") << ") void "
        << res.launch_spec.kernel_name << "(" << sig.str() << ") {\n"
        << "  __shared__ alignas(16) uint8_t _lds_pool[" << final_lds << "];\n"
        << body_.str() << "}\n";
    res.hip_source = src.str();
    res.ok = true;
    return res;
  }

 private:
  func::FuncOp entry_;
  const AmdTargetSpec &spec_;
  const CompileOptions &opts_;
  bool fast_math_ = false;
  int64_t block_threads_ = 256;
  int64_t num_waves_ = 4;
  int next_id_ = 0;
  int32_t loop_depth_ = 0;
  std::string indent_ = "  ";
  std::ostringstream body_;
  mutable std::string error_;

  uint32_t pool_top_ = 0;
  uint32_t max_lds_bytes_ = 0;
  struct FreeSlot { uint32_t off; uint32_t size; };
  std::vector<FreeSlot> free_slots_;
  bool sync_pending_ = false;
  bool just_synced_ = false;

  llvm::DenseMap<Value, std::string> arg_ptrs_;
  llvm::DenseMap<Value, Type> arg_ptr_tys_;
  llvm::DenseMap<Value, ValRepr> val_map_;
  llvm::DenseSet<Value> inline_vals_;
  llvm::DenseSet<Value> col_contig_vals_;
  llvm::DenseSet<Value> frag_pointwise_vals_;
  llvm::DenseSet<Value> row_frag_vals_;
  llvm::DenseMap<Value, Value> loop_acc_in_place_add_dot_;

  std::string fresh(const char *p = "v_") { return std::string(p) + std::to_string(next_id_++); }

  void emit_barrier() {
    if (just_synced_) {
      sync_pending_ = false;
      return;
    }
    body_ << indent_ << "__syncthreads();\n";
    sync_pending_ = false;
    just_synced_ = true;
  }

  LdsSlot alloc_lds(ArrayRef<int64_t> shape, Type elem_ty) {
    int64_t elems = 1;
    for (int64_t d : shape) elems *= std::max<int64_t>(1, d);
    uint32_t eb = static_cast<uint32_t>(elem_bytes_of(elem_ty));
    if (elem_ty.isInteger(1)) eb = 1u;
    uint32_t need = align16(static_cast<uint32_t>(elems) * eb);
    // Reuse a free slot (best-fit, splitting excess) if it fits and won't race on pending reads.
    if (!free_slots_.empty()) {
      size_t best_i = free_slots_.size();
      uint32_t best_sz = UINT32_MAX;
      for (size_t i = 0; i < free_slots_.size(); ++i) {
        if (free_slots_[i].size >= need && free_slots_[i].size < best_sz) {
          best_sz = free_slots_[i].size;
          best_i = i;
        }
      }
      if (best_i < free_slots_.size()) {
        if (sync_pending_) emit_barrier();
        uint32_t off = free_slots_[best_i].off;
        uint32_t rem = free_slots_[best_i].size - need;
        if (rem >= 16u) {
          free_slots_[best_i].off = off + need;
          free_slots_[best_i].size = rem;
        } else {
          need = free_slots_[best_i].size;
          free_slots_[best_i] = free_slots_.back();
          free_slots_.pop_back();
        }
        LdsSlot s;
        s.offset = off;
        s.size = need;
        s.shape.assign(shape.begin(), shape.end());
        s.elem_ty = elem_ty;
        return s;
      }
    }
    uint32_t off = pool_top_;
    pool_top_ += need;
    max_lds_bytes_ = std::max(max_lds_bytes_, pool_top_);
    LdsSlot s;
    s.offset = off;
    s.size = need;
    s.shape.assign(shape.begin(), shape.end());
    s.elem_ty = elem_ty;
    return s;
  }

  void compact_free_slots() {
    if (free_slots_.size() > 1) {
      std::sort(free_slots_.begin(), free_slots_.end(),
                [](const FreeSlot &a, const FreeSlot &b) { return a.off < b.off; });
      size_t w = 0;
      for (size_t r = 0; r < free_slots_.size(); ++r) {
        if (w > 0 && free_slots_[w - 1].off + free_slots_[w - 1].size >= free_slots_[r].off) {
          uint32_t end = std::max(free_slots_[w - 1].off + free_slots_[w - 1].size,
                                  free_slots_[r].off + free_slots_[r].size);
          free_slots_[w - 1].size = end - free_slots_[w - 1].off;
        } else {
          free_slots_[w++] = free_slots_[r];
        }
      }
      free_slots_.resize(w);
    }
    while (!free_slots_.empty() && free_slots_.back().off + free_slots_.back().size == pool_top_) {
      pool_top_ = free_slots_.back().off;
      free_slots_.pop_back();
    }
  }

  void free_lds(const LdsSlot &s) {
    if (s.size == 0) return;
    free_slots_.push_back(FreeSlot{s.offset, s.size});
    compact_free_slots();
    sync_pending_ = true;
  }

  std::string resolve_ptr(Value v, Type *out_ty = nullptr) const {
    while (v) {
      if (auto it = arg_ptrs_.find(v); it != arg_ptrs_.end()) {
        if (out_ty) *out_ty = arg_ptr_tys_.lookup(v);
        return it->second;
      }
      if (auto mc = v.getDefiningOp<memref::CastOp>()) v = mc.getSource();
      else break;
    }
    return "nullptr";
  }

  std::string lds_read_elem(const LdsSlot &s, const std::string &r_e,
                            const std::string &c_e) const {
    std::string ct = lds_storage_ctype(s.elem_ty);
    std::string ptr = "reinterpret_cast<const " + ct + "*>(_lds_pool + " + std::to_string(s.offset) + ")";
    std::string idx;
    if (s.shape.size() == 2) {
      int64_t cols = std::max<int64_t>(1, s.shape[1]);
      std::string ri = (s.shape[0] <= 1) ? "0" : r_e;
      std::string ci = (cols <= 1) ? "0" : c_e;
      idx = "(" + ri + ") * " + std::to_string(cols) + " + (" + ci + ")";
    } else if (s.shape.size() == 1) {
      idx = (s.shape[0] <= 1) ? "0" : r_e;
    } else {
      idx = "0";
    }
    std::string raw = ptr + "[" + idx + "]";
    return s.elem_ty.isInteger(1) ? ("(" + raw + " != 0)") : raw;
  }

  std::string lds_write_lhs(const LdsSlot &s, const std::string &r_e,
                            const std::string &c_e) const {
    std::string ct = lds_storage_ctype(s.elem_ty);
    std::string ptr = "reinterpret_cast<" + ct + "*>(_lds_pool + " + std::to_string(s.offset) + ")";
    std::string idx;
    if (s.shape.size() == 2) {
      int64_t cols = std::max<int64_t>(1, s.shape[1]);
      std::string ri = (s.shape[0] <= 1) ? "0" : r_e;
      std::string ci = (cols <= 1) ? "0" : c_e;
      idx = "(" + ri + ") * " + std::to_string(cols) + " + (" + ci + ")";
    } else if (s.shape.size() == 1) {
      idx = (s.shape[0] <= 1) ? "0" : r_e;
    } else {
      idx = "0";
    }
    return ptr + "[" + idx + "]";
  }

  static bool is_index_or_alu_op(Operation *op) {
    return mlir::isa<
        thl::ArangeOp, thl::SplatOp, thl::ExpandDimsOp, thl::BroadcastOp,
        thl::ReshapeOp, thl::PermuteOp, arith::ConstantOp, arith::AddIOp,
        arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::FloorDivSIOp,
        arith::RemSIOp, arith::DivUIOp, arith::RemUIOp, arith::MinSIOp,
        arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp, arith::ShLIOp,
        arith::ShRSIOp, arith::ShRUIOp, arith::AndIOp, arith::OrIOp,
        arith::XOrIOp, arith::CmpIOp, arith::ExtSIOp,
        arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
        arith::IndexCastUIOp, arith::SIToFPOp, arith::UIToFPOp>(op);
  }

  static bool is_pure_float_pointwise(Operation *op) {
    return mlir::isa<
        arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
        arith::NegFOp, arith::MaximumFOp, arith::MaxNumFOp,
        arith::MinimumFOp, arith::MinNumFOp, arith::CmpFOp, arith::SelectOp,
        arith::TruncFOp, arith::ExtFOp, math::ExpOp, math::Exp2Op,
        math::ExpM1Op, math::LogOp, math::Log2Op, math::Log1pOp, math::SqrtOp,
        math::RsqrtOp, math::AbsFOp, math::TanhOp, math::ErfOp, math::FloorOp,
        math::CeilOp, math::FmaOp>(op);
  }

  static bool is_dead_after(Value v, Operation *cur_op) {
    Operation *def = v.getDefiningOp();
    Block *cur_blk = cur_op->getBlock();
    if (!def || def->getBlock() != cur_blk) return false;
    for (Operation *user : v.getUsers()) {
      if (user == cur_op) continue;
      Operation *anc = cur_blk->findAncestorOpInBlock(*user);
      if (!anc || !anc->isBeforeInBlock(cur_op)) return false;
    }
    return true;
  }

  static std::string frag_row_expr(const FragDesc &f, const std::string &wm_var,
                                   const std::string &ti_var) {
    if (f.layout == FragLayout::ColContig)
      return "((" + wm_var + " * " + std::to_string(f.grid.tm_w) + " + " + ti_var + ") * 16 + _lrc)";
    return "((" + wm_var + " * " + std::to_string(f.grid.tm_w) + " + " + ti_var + ") * 16 + _lgrp * 4 + _k)";
  }

  static std::string frag_col_expr(const FragDesc &f, const std::string &wn_var,
                                   const std::string &tj_var) {
    if (f.layout == FragLayout::ColContig)
      return "((" + wn_var + " * " + std::to_string(f.grid.tn_w) + " + " + tj_var + ") * 16 + _lgrp * 4 + _k)";
    return "((" + wn_var + " * " + std::to_string(f.grid.tn_w) + " + " + tj_var + ") * 16 + _lrc)";
  }

  void analyze_row_frag_pipeline() {
    SmallVector<thl::ReduceOp, 4> axis1_reds;
    entry_.walk([&](thl::ReduceOp red) {
      auto rt = mlir::dyn_cast<RankedTensorType>(red.getInput().getType());
      if (!rt || rt.getRank() != 2 || red.getAxis() != 1) return;
      int64_t m = rt.getDimSize(0), n = rt.getDimSize(1);
      if (m < 16 || (m % 16) != 0 || n < 16 || (n % 16) != 0) return;
      if (!mlir::isa<RankedTensorType>(red.getResult().getType())) return;
      axis1_reds.push_back(red);
    });
    if (axis1_reds.empty()) return;

    // Trace backward from axis=1 reductions through 2D pointwise/select ops to DotOp producers.
    SmallVector<thl::DotOp, 4> seed_dots;
    llvm::DenseSet<Value> seed_dot_vals;
    for (thl::ReduceOp red : axis1_reds) {
      SmallVector<Value, 16> wl{red.getInput()};
      llvm::DenseSet<Value> vis;
      while (!wl.empty()) {
        Value cur = wl.pop_back_val();
        if (!cur || !vis.insert(cur).second) continue;
        Operation *def = cur.getDefiningOp();
        if (!def) continue;
        if (auto dop = mlir::dyn_cast<thl::DotOp>(def)) {
          auto lrt = mlir::dyn_cast<RankedTensorType>(dop.getLhs().getType());
          auto rrt = mlir::dyn_cast<RankedTensorType>(dop.getRhs().getType());
          auto drt = mlir::dyn_cast<RankedTensorType>(dop.getResult().getType());
          if (!lrt || !rrt || !drt) continue;
          Type let = lrt.getElementType();
          if (let != rrt.getElementType() || (!let.isF16() && !let.isBF16())) continue;
          if (drt.getDimSize(0) < 16 || (drt.getDimSize(0) % 16) != 0 ||
              drt.getDimSize(1) < 16 || (drt.getDimSize(1) % 16) != 0)
            continue;
          if (seed_dot_vals.insert(dop.getResult()).second)
            seed_dots.push_back(dop);
          continue;
        }
        if (is_pure_float_pointwise(def)) {
          for (Value ov : def->getOperands()) {
            if (auto ort = mlir::dyn_cast<RankedTensorType>(ov.getType()); ort && ort.getRank() == 2)
              wl.push_back(ov);
          }
        }
      }
    }
    if (seed_dots.empty()) return;

    // Choose adaptive wave count: use 2 waves (128 threads) when all M == 32 and
    // there is no large standalone GEMM DotOp needing 4 waves.
    int64_t min_seed_m = INT64_MAX;
    bool has_large_non_seed_dot = false;
    for (thl::DotOp dop : seed_dots) {
      auto drt = mlir::cast<RankedTensorType>(dop.getResult().getType());
      min_seed_m = std::min(min_seed_m, drt.getDimSize(0));
    }
    entry_.walk([&](thl::DotOp dop) {
      auto drt = mlir::dyn_cast<RankedTensorType>(dop.getResult().getType());
      if (!drt || drt.getRank() != 2) return;
      if (!seed_dot_vals.contains(dop.getResult()) && drt.getDimSize(0) >= 64)
        has_large_non_seed_dot = true;
    });
    int64_t cand_waves = (min_seed_m == 32 && !has_large_non_seed_dot) ? 2 : 4;
    for (thl::DotOp dop : seed_dots) {
      auto drt = mlir::cast<RankedTensorType>(dop.getResult().getType());
      if ((drt.getDimSize(0) % (16 * cand_waves)) != 0) return;
    }

    num_waves_ = cand_waves;
    block_threads_ = cand_waves * kWaveSize;
    for (Value v : seed_dot_vals) col_contig_vals_.insert(v);

    auto peel_cast_perm = [](Value v) -> Value {
      while (v) {
        if (auto tr = v.getDefiningOp<arith::TruncFOp>()) v = tr.getOperand();
        else if (auto ex = v.getDefiningOp<arith::ExtFOp>()) v = ex.getOperand();
        else break;
      }
      return v;
    };

    // Fixed-point closure over ColContig 2D fragments, pointwise ops, 1D RowFrags, and downstream DotOps/ForOps.
    bool changed = true;
    while (changed) {
      changed = false;
      entry_.walk([&](Operation *op) {
        if (auto red = mlir::dyn_cast<thl::ReduceOp>(op)) {
          if (red.getAxis() == 1 && col_contig_vals_.contains(red.getInput())) {
            if (row_frag_vals_.insert(red.getResult()).second) changed = true;
          }
          return;
        }
        if (auto dop = mlir::dyn_cast<thl::DotOp>(op)) {
          Value lhs_base = peel_cast_perm(dop.getLhs());
          auto a_rt = mlir::dyn_cast<RankedTensorType>(dop.getLhs().getType());
          auto b_rt = mlir::dyn_cast<RankedTensorType>(dop.getRhs().getType());
          auto d_rt = mlir::dyn_cast<RankedTensorType>(dop.getResult().getType());
          if (a_rt && b_rt && d_rt && col_contig_vals_.contains(lhs_base) &&
              (a_rt.getElementType().isF16() || a_rt.getElementType().isBF16()) &&
              (a_rt.getDimSize(1) % 16 == 0) && (d_rt.getDimSize(1) % 16 == 0) &&
              (d_rt.getDimSize(0) % (16 * num_waves_) == 0)) {
            if (col_contig_vals_.insert(dop.getResult()).second) changed = true;
            if (dop.getAcc()) {
              Value acc_v = dop.getAcc();
              if (col_contig_vals_.insert(acc_v).second) changed = true;
              if (Operation *adef = acc_v.getDefiningOp();
                  adef && is_pure_float_pointwise(adef)) {
                if (frag_pointwise_vals_.insert(acc_v).second) changed = true;
                for (Value ov : adef->getOperands()) {
                  if (Operation *odev = ov.getDefiningOp(); odev && is_index_or_alu_op(odev))
                    continue;
                  if (auto ort = mlir::dyn_cast<RankedTensorType>(ov.getType());
                      ort && ort.getRank() == 2 && ort.getShape() == d_rt.getShape()) {
                    if (col_contig_vals_.insert(ov).second) changed = true;
                  }
                }
              }
            }
          }
          return;
        }
        if (auto fop = mlir::dyn_cast<scf::ForOp>(op)) {
          auto yld = mlir::dyn_cast<scf::YieldOp>(fop.getRegion().front().getTerminator());
          if (!yld) return;
          for (unsigned i = 0; i < fop.getNumResults(); ++i) {
            Value rarg = fop.getRegionIterArgs()[i];
            Value yv = yld.getOperand(i);
            Value fres = fop.getResult(i);
            if (auto rt = mlir::dyn_cast<RankedTensorType>(rarg.getType())) {
              if (rt.getRank() == 1 && (row_frag_vals_.contains(yv) || row_frag_vals_.contains(rarg))) {
                if (row_frag_vals_.insert(rarg).second) changed = true;
                if (row_frag_vals_.insert(fres).second) changed = true;
              } else if (rt.getRank() == 2 && (col_contig_vals_.contains(yv) || col_contig_vals_.contains(rarg))) {
                if (col_contig_vals_.insert(rarg).second) changed = true;
                if (col_contig_vals_.insert(fres).second) changed = true;
              }
            }
          }
          return;
        }
        if (op->getNumResults() == 1 && is_pure_float_pointwise(op)) {
          Value res = op->getResult(0);
          auto rt = mlir::dyn_cast<RankedTensorType>(res.getType());
          if (!rt) return;
          if (rt.getRank() == 1) {
            if ((rt.getDimSize(0) % (16 * num_waves_)) != 0) return;
            bool uses_rf = false;
            bool all_ok = true;
            for (Value ov : op->getOperands()) {
              if (auto ort = mlir::dyn_cast<RankedTensorType>(ov.getType())) {
                if (ort.getRank() != 1 || ort.getDimSize(0) != rt.getDimSize(0)) all_ok = false;
                if (row_frag_vals_.contains(ov)) uses_rf = true;
              }
            }
            if (uses_rf && all_ok && row_frag_vals_.insert(res).second) changed = true;
          } else if (rt.getRank() == 2) {
            bool uses_cc = false;
            bool has_mismatched_2d = false;
            for (Value ov : op->getOperands()) {
              if (col_contig_vals_.contains(ov)) uses_cc = true;
              else if (auto ort = mlir::dyn_cast<RankedTensorType>(ov.getType());
                       ort && ort.getRank() == 2 && ort.getShape() != rt.getShape()) {
                has_mismatched_2d = true;
              }
            }
            if (!uses_cc || has_mismatched_2d) return;
            // Trailing TruncF/ExtF feeding only DotOp/StoreOp stays deferred for direct cast.
            if (mlir::isa<arith::TruncFOp, arith::ExtFOp>(op)) {
              bool defer_only = true;
              for (Operation *u : res.getUsers()) {
                if (!mlir::isa<thl::DotOp, thl::StoreOp>(u)) defer_only = false;
              }
              if (defer_only) return;
            }
            if (frag_pointwise_vals_.insert(res).second) changed = true;
            if (col_contig_vals_.insert(res).second) changed = true;
          }
        }
      });
    }
  }

  void analyze_inline_candidates() {
    // 1. All pure structural/index tensor ops are inline.
    entry_.walk([&](Operation *op) {
      if (op->getNumResults() != 1) return;
      Value res = op->getResult(0);
      if (col_contig_vals_.contains(res) || frag_pointwise_vals_.contains(res) ||
          row_frag_vals_.contains(res))
        return;
      auto rt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rt) return;
      if (is_index_or_alu_op(op) ||
          (mlir::isa<arith::SelectOp>(op) && !mlir::isa<FloatType>(rt.getElementType()))) {
        inline_vals_.insert(res);
        return;
      }
    });
    // 2. Single-use pointwise 1D/2D float ops feeding directly into another
    //    pointwise op / StoreOp / DotOp / ReduceOp avoid redundant LDS round-trips.
    entry_.walk([&](Operation *op) {
      if (op->getNumResults() != 1) return;
      Value res = op->getResult(0);
      if (col_contig_vals_.contains(res) || frag_pointwise_vals_.contains(res) ||
          row_frag_vals_.contains(res))
        return;
      auto rt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rt || (rt.getRank() != 1 && rt.getRank() != 2) || !res.hasOneUse()) return;
      if (!is_pure_float_pointwise(op)) return;
      Operation *user = *res.user_begin();
      if (user->getBlock() != op->getBlock()) return;
      if (mlir::isa<scf::YieldOp>(user)) return;
      if (auto dop = mlir::dyn_cast<thl::DotOp>(user)) {
        if (dop.getAcc() && dop.getAcc() == res) return;
      }
      bool bad_opnd = false;
      for (Value ov : op->getOperands()) {
        if (mlir::isa_and_nonnull<thl::DotOp>(ov.getDefiningOp()) ||
            col_contig_vals_.contains(ov) || frag_pointwise_vals_.contains(ov) ||
            row_frag_vals_.contains(ov)) {
          // Do not inline CastOp unless it is consumed purely by DotOp/StoreOp.
          if (mlir::isa<arith::TruncFOp, arith::ExtFOp>(op) &&
              mlir::isa<thl::DotOp, thl::StoreOp>(user))
            continue;
          bad_opnd = true;
        }
      }
      if (!bad_opnd) inline_vals_.insert(res);
    });
  }

  std::string render_alu_math(Operation *op, const SmallVector<std::string, 4> &a) const {
    Type rty = op->getNumResults() > 0 ? op->getResult(0).getType() : Type();
    Type ret = rty;
    if (auto rt = mlir::dyn_cast_or_null<RankedTensorType>(rty)) ret = rt.getElementType();
    std::string rct = ret ? mlir_elem_ctype(ret) : "float";
    bool r_bf16 = ret && ret.isBF16(), r_f16 = ret && ret.isF16(), f64 = (rct == "double");
    auto wrap = [&](const std::string &e) {
      return r_bf16 ? ("f32_to_bf16(" + e + ")") : (r_f16 ? ("static_cast<_Float16>(" + e + ")") : e);
    };
    auto opf = [&](unsigned i) -> std::string {
      Type ot = op->getOperand(i).getType();
      if (auto rt = mlir::dyn_cast<RankedTensorType>(ot)) ot = rt.getElementType();
      if (ot.isBF16()) return "bf16_to_f32(" + a[i] + ")";
      if (ot.isF16()) return "static_cast<float>(" + a[i] + ")";
      return a[i];
    };
    auto fn1 = [&](const char *dfn, const char *ffn) { return wrap(std::string(f64 ? dfn : ffn) + "(" + opf(0) + ")"); };
    auto fn2 = [&](const char *dfn, const char *ffn) { return wrap(std::string(f64 ? dfn : ffn) + "(" + opf(0) + ", " + opf(1) + ")"); };
    auto ubin = [&](const char *sym) {
      std::string u = uct_of(rct);
      return "static_cast<" + rct + ">(static_cast<" + u + ">(" + a[0] + ") " + sym + " static_cast<" + u + ">(" + a[1] + "))";
    };

#define FB_OP(OP, SYM) if (mlir::isa<OP>(op)) return wrap("(" + opf(0) + " " SYM " " + opf(1) + ")");
#define IB_OP(OP, SYM) if (mlir::isa<OP>(op)) return "static_cast<" + rct + ">((static_cast<" + rct + ">(" + a[0] + ")) " SYM " (static_cast<" + rct + ">(" + a[1] + ")))";
#define M1_OP(OP, DF, FF) if (mlir::isa<OP>(op)) return fn1(DF, FF);
#define M2_OP(OP, DF, FF) if (mlir::isa<OP>(op)) return fn2(DF, FF);
    FB_OP(arith::AddFOp, "+") FB_OP(arith::SubFOp, "-") FB_OP(arith::MulFOp, "*") FB_OP(arith::DivFOp, "/")
    M2_OP(arith::RemFOp, "fmod", "fmodf")
    M2_OP(arith::MaximumFOp, "fmax", "fmaxf") M2_OP(arith::MaxNumFOp, "fmax", "fmaxf")
    M2_OP(arith::MinimumFOp, "fmin", "fminf") M2_OP(arith::MinNumFOp, "fmin", "fminf")
    if (mlir::isa<arith::NegFOp>(op)) return wrap("(-" + opf(0) + ")");
    IB_OP(arith::AddIOp, "+") IB_OP(arith::SubIOp, "-") IB_OP(arith::MulIOp, "*")
    IB_OP(arith::DivSIOp, "/") IB_OP(arith::RemSIOp, "%")
    if (mlir::isa<arith::FloorDivSIOp>(op)) {
      return "((" + a[0] + " >= 0 && " + a[1] + " > 0) ? (" + a[0] + " / " + a[1] + ") : "
             "(((" + a[0] + " ^ " + a[1] + ") < 0 && (" + a[0] + " % " + a[1] + ") != 0) ? (" + a[0] + " / " + a[1] + " - 1) : (" + a[0] + " / " + a[1] + ")))";
    }
    IB_OP(arith::ShLIOp, "<<") IB_OP(arith::ShRSIOp, ">>")
    if (mlir::isa<arith::DivUIOp>(op)) return ubin("/");
    if (mlir::isa<arith::RemUIOp>(op)) return ubin("%");
    if (mlir::isa<arith::ShRUIOp>(op)) return "static_cast<" + rct + ">(static_cast<" + uct_of(rct) + ">(" + a[0] + ") >> " + a[1] + ")";
    if (mlir::isa<arith::MinSIOp>(op)) return "((" + a[0] + " < " + a[1] + ") ? " + a[0] + " : " + a[1] + ")";
    if (mlir::isa<arith::MaxSIOp>(op)) return "((" + a[0] + " > " + a[1] + ") ? " + a[0] + " : " + a[1] + ")";
    if (mlir::isa<arith::MinUIOp, arith::MaxUIOp>(op)) {
      std::string u = uct_of(rct), c = mlir::isa<arith::MinUIOp>(op) ? " < " : " > ";
      return "((static_cast<" + u + ">(" + a[0] + ")" + c + "static_cast<" + u + ">(" + a[1] + ")) ? " + a[0] + " : " + a[1] + ")";
    }
    if (mlir::isa<arith::AndIOp>(op)) {
      if (rct == "bool") {
        // Non-short-circuit bitwise & on booleans prevents LLVM from generating
        // nested s_and_saveexec / s_andn2_saveexec control-flow diamonds when safe.
        bool rhs_safe = true;
        Operation *rdef = op->getOperand(1).getDefiningOp();
        if (rdef && mlir::isa<thl::LoadOp>(rdef)) rhs_safe = false;
        return rhs_safe ? ("((static_cast<uint32_t>(static_cast<bool>(" + a[0] + ")) & static_cast<uint32_t>(static_cast<bool>(" + a[1] + "))) != 0)")
                        : ("(" + a[0] + " && " + a[1] + ")");
      }
      return "(" + a[0] + " & " + a[1] + ")";
    }
    if (mlir::isa<arith::OrIOp>(op)) {
      if (rct == "bool") {
        bool rhs_safe = true;
        Operation *rdef = op->getOperand(1).getDefiningOp();
        if (rdef && mlir::isa<thl::LoadOp>(rdef)) rhs_safe = false;
        return rhs_safe ? ("((static_cast<uint32_t>(static_cast<bool>(" + a[0] + ")) | static_cast<uint32_t>(static_cast<bool>(" + a[1] + "))) != 0)")
                        : ("(" + a[0] + " || " + a[1] + ")");
      }
      return "(" + a[0] + " | " + a[1] + ")";
    }
    if (mlir::isa<arith::XOrIOp>(op)) return rct == "bool" ? ("(static_cast<bool>(" + a[0] + ") != static_cast<bool>(" + a[1] + "))") : ("(" + a[0] + " ^ " + a[1] + ")");
    if (auto ci = mlir::dyn_cast<arith::CmpIOp>(op)) {
      std::string sc_t = mlir_elem_ctype(ci.getLhs().getType());
      std::string u = uct_of(sc_t);
      using P = arith::CmpIPredicate;
      auto sc = [&](const char *s) { return "(static_cast<" + sc_t + ">(" + a[0] + ")" + s + "static_cast<" + sc_t + ">(" + a[1] + "))"; };
      auto uc = [&](const char *s) { return "(static_cast<" + u + ">(" + a[0] + ")" + s + "static_cast<" + u + ">(" + a[1] + "))"; };
      switch (ci.getPredicate()) {
      case P::eq: return sc(" == "); case P::ne: return sc(" != "); case P::slt: return sc(" < "); case P::sle: return sc(" <= ");
      case P::sgt: return sc(" > "); case P::sge: return sc(" >= "); case P::ult: return uc(" < "); case P::ule: return uc(" <= ");
      case P::ugt: return uc(" > "); case P::uge: return uc(" >= ");
      }
    }
    if (auto cf = mlir::dyn_cast<arith::CmpFOp>(op)) {
      std::string l = opf(0), r = opf(1);
      using P = arith::CmpFPredicate;
      switch (cf.getPredicate()) {
      case P::OEQ: case P::UEQ: return "(" + l + " == " + r + ")"; case P::OGT: case P::UGT: return "(" + l + " > " + r + ")";
      case P::OGE: case P::UGE: return "(" + l + " >= " + r + ")"; case P::OLT: case P::ULT: return "(" + l + " < " + r + ")";
      case P::OLE: case P::ULE: return "(" + l + " <= " + r + ")"; case P::ONE: case P::UNE: return "(" + l + " != " + r + ")";
      case P::ORD: return "(!isnan(" + l + ") && !isnan(" + r + "))"; case P::UNO: return "(isnan(" + l + ") || isnan(" + r + "))";
      case P::AlwaysTrue: return "true"; case P::AlwaysFalse: return "false";
      }
    }
    if (mlir::isa<arith::SelectOp>(op)) {
      auto is_eager_safe = [&](auto &&self, Value v, int depth) -> bool {
        if (depth > 8 || !v) return false;
        auto it = val_map_.find(v);
        if (it != val_map_.end()) {
          if (it->second.kind == ValRepr::LazyLoad || it->second.kind == ValRepr::Frag) return false;
          if (it->second.kind == ValRepr::Permute) return self(self, it->second.base_val, depth + 1);
          return true; // Scalar or Lds (always in-bounds in _lds_pool).
        }
        Operation *def = v.getDefiningOp();
        if (!def) return true;
        if (mlir::isa<thl::LoadOp, arith::DivSIOp, arith::RemSIOp, arith::FloorDivSIOp, arith::DivUIOp, arith::RemUIOp>(def))
          return false;
        for (Value ov : def->getOperands())
          if (!self(self, ov, depth + 1)) return false;
        return true;
      };
      if (is_eager_safe(is_eager_safe, op->getOperand(1), 0) &&
          is_eager_safe(is_eager_safe, op->getOperand(2), 0)) {
        return "_tenon_sel<" + rct + ">(" + a[0] + ", static_cast<" + rct + ">(" + a[1] + "), static_cast<" + rct + ">(" + a[2] + "))";
      }
      return "(" + a[0] + " ? static_cast<" + rct + ">(" + a[1] + ") : static_cast<" + rct + ">(" + a[2] + "))";
    }
    if (mlir::isa<arith::ExtFOp>(op)) return "static_cast<" + rct + ">(" + opf(0) + ")";
    if (mlir::isa<arith::TruncFOp>(op)) return wrap(opf(0));
    if (mlir::isa<arith::ExtSIOp, arith::IndexCastOp, arith::SIToFPOp, arith::FPToSIOp>(op))
      return "static_cast<" + rct + ">(" + a[0] + ")";
    if (mlir::isa<arith::ExtUIOp, arith::IndexCastUIOp, arith::UIToFPOp>(op)) {
      std::string ict = mlir_elem_ctype(op->getOperand(0).getType());
      return ict == "bool" ? ("static_cast<" + rct + ">(" + a[0] + " ? 1 : 0)")
                           : ("static_cast<" + rct + ">(static_cast<" + uct_of(ict) + ">(" + a[0] + "))");
    }
    if (mlir::isa<arith::FPToUIOp>(op)) return "static_cast<" + rct + ">(static_cast<uint64_t>(" + opf(0) + "))";
    if (mlir::isa<arith::TruncIOp>(op)) return rct == "bool" ? ("((" + a[0] + " & 1) != 0)") : ("static_cast<" + rct + ">(" + a[0] + ")");
    if (mlir::isa<arith::BitcastOp>(op))
      return rct == "float" ? ("__int_as_float(static_cast<int32_t>(" + a[0] + "))")
                            : (rct == "int32_t" ? ("__float_as_int(static_cast<float>(" + a[0] + "))")
                                                : ("static_cast<" + rct + ">(" + a[0] + ")"));
    if (mlir::isa<math::ExpOp>(op)) {
      if (fast_math_ && !f64) return wrap("_tenon_fast_exp2((" + opf(0) + ") * 1.4426950408889634f)");
      return fn1("exp", "expf");
    }
    M1_OP(math::Exp2Op, "exp2", "exp2f")
    M1_OP(math::ExpM1Op, "expm1", "expm1f")
    M1_OP(math::LogOp, "log", fast_math_ ? "__logf" : "logf")
    M1_OP(math::Log2Op, "log2", "log2f")
    M1_OP(math::Log10Op, "log10", "log10f")
    M1_OP(math::Log1pOp, "log1p", "log1pf")
    M1_OP(math::SqrtOp, "sqrt", "sqrtf")
    M1_OP(math::RsqrtOp, "rsqrt", "rsqrtf")
    M1_OP(math::TanhOp, "tanh", fast_math_ ? "_tenon_fast_tanhf" : "tanhf")
    M1_OP(math::ErfOp, "erf", "erff")
    M1_OP(math::AbsFOp, "fabs", "fabsf")
    M1_OP(math::FloorOp, "floor", "floorf")
    M1_OP(math::CeilOp, "ceil", "ceilf")
    M1_OP(math::SinOp, "sin", "sinf")
    M1_OP(math::CosOp, "cos", "cosf")
    M2_OP(math::PowFOp, "pow", "powf")
    if (mlir::isa<math::AbsIOp>(op)) return "((" + a[0] + " < 0) ? -" + a[0] + " : " + a[0] + ")";
    if (mlir::isa<math::FmaOp>(op)) return wrap(std::string(f64 ? "fma(" : "fmaf(") + opf(0) + ", " + opf(1) + ", " + opf(2) + ")");
#undef FB_OP
#undef IB_OP
#undef M1_OP
#undef M2_OP
    return "";
  }

  std::string ld_expr(const std::string &ptr, const std::string &idx,
                      Type res_ty, Type ptr_ty) const {
    ScalarDType pdt = to_scalar_dtype(ptr_ty);
    std::string raw = ptr + "[" + idx + "]";
    Type et = res_ty;
    if (auto rt = mlir::dyn_cast<RankedTensorType>(res_ty)) et = rt.getElementType();
    if (pdt == ScalarDType::Bool) return "(" + raw + " != 0)";
    if (et.isF32() && pdt == ScalarDType::BF16) return "bf16_to_f32(" + raw + ")";
    if (et.isF32() && pdt == ScalarDType::F16) return "static_cast<float>(" + raw + ")";
    return (et.isBF16() && pdt == ScalarDType::BF16)
               ? raw
               : ("static_cast<" + mlir_elem_ctype(et) + ">(" + raw + ")");
  }

  std::string st_cast(const std::string &val, Type val_elem_ty, Type ptr_ty) const {
    ScalarDType pdt = to_scalar_dtype(ptr_ty);
    if (pdt == ScalarDType::Bool) return "static_cast<uint8_t>(" + val + " ? 1 : 0)";
    if (pdt == ScalarDType::BF16) {
      if (val_elem_ty.isBF16()) return val;
      std::string fv = val_elem_ty.isF16() ? ("static_cast<float>(" + val + ")") : val;
      return "f32_to_bf16(" + fv + ")";
    }
    if (pdt == ScalarDType::F16) {
      if (val_elem_ty.isF16()) return val;
      std::string fv = val_elem_ty.isBF16() ? ("bf16_to_f32(" + val + ")") : val;
      return "static_cast<_Float16>(" + fv + ")";
    }
    std::string fv = val_elem_ty.isBF16() ? ("bf16_to_f32(" + val + ")")
                                           : (val_elem_ty.isF16() ? ("static_cast<float>(" + val + ")") : val);
    return "static_cast<" + hip_scalar_ctype(pdt) + ">(" + fv + ")";
  }

  // Evaluate any tensor/scalar SSA value at explicit logical coordinates.
  std::string eval_elem(Value v, const std::string &r_e, const std::string &c_e, bool &ok,
                        const std::string *frag_ti = nullptr,
                        const std::string *frag_tj = nullptr,
                        const std::string *frag_k = nullptr) const {
    auto it = val_map_.find(v);
    if (it != val_map_.end()) {
      const ValRepr &vr = it->second;
      if (vr.kind == ValRepr::Scalar) return vr.scalar_expr;
      if (vr.kind == ValRepr::Lds) return lds_read_elem(vr.lds, r_e, c_e);
      if (vr.kind == ValRepr::Permute) return eval_elem(vr.base_val, c_e, r_e, ok);
      if (vr.kind == ValRepr::RowFrag) {
        if (frag_ti) return vr.row_frag.var + "[" + *frag_ti + "]";
        if (error_.empty()) error_ = "eval_elem encountered unmaterialized RowFrag";
        ok = false;
        return "0";
      }
      if (vr.kind == ValRepr::Frag) {
        if (frag_ti && frag_tj && frag_k && vr.frag.layout == FragLayout::ColContig)
          return vr.frag.var + "[" + *frag_ti + "][" + *frag_tj + "][" + *frag_k + "]";
        if (error_.empty()) error_ = "eval_elem encountered unmaterialized FragTile";
        ok = false;
        return "0";
      }
      if (vr.kind == ValRepr::LazyLoad) {
        thl::LoadOp ld = vr.lazy_load;
        Type pty;
        std::string ptr = resolve_ptr(ld.getBase(), &pty);
        std::string off = eval_elem(ld.getOffset(), r_e, c_e, ok);
        if (!ok) return "0";
        std::string load_v = ld_expr(ptr, "static_cast<int64_t>(" + off + ")", ld.getResult().getType(), pty);
        if (ld.getMask()) {
          std::string m = eval_elem(ld.getMask(), r_e, c_e, ok);
          std::string oth = ld.getOther() ? ("static_cast<" + mlir_elem_ctype(vr.elem_ty) + ">(" + eval_elem(ld.getOther(), r_e, c_e, ok) + ")") : zero_lit(vr.elem_ty);
          if (!ok) return "0";
          return "((" + m + ") ? " + load_v + " : " + oth + ")";
        }
        return load_v;
      }
    }

    Operation *op = v.getDefiningOp();
    if (!op) {
      if (error_.empty()) error_ = "eval_elem encountered block argument / null defining op";
      ok = false;
      return "0";
    }

    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op))
      return render_const_val(cst);
    if (auto sp = mlir::dyn_cast<thl::SplatOp>(op))
      return eval_elem(sp.getInput(), r_e, c_e, ok, frag_ti, frag_tj, frag_k);
    if (auto ar = mlir::dyn_cast<thl::ArangeOp>(op)) {
      std::string ct = mlir_elem_ctype(ar.getResult().getType());
      return (ar.getStart() == 0)
                 ? ("static_cast<" + ct + ">(" + r_e + ")")
                 : ("static_cast<" + ct + ">(" + r_e + " + " + std::to_string(ar.getStart()) + ")");
    }
    if (auto ed = mlir::dyn_cast<thl::ExpandDimsOp>(op)) {
      auto dst_rt = mlir::dyn_cast<RankedTensorType>(ed.getResult().getType());
      if (dst_rt && dst_rt.getRank() == 2) {
        std::string coord = (ed.getAxis() == 0) ? c_e : r_e;
        return eval_elem(ed.getInput(), coord, "0", ok,
                         (ed.getAxis() == 1) ? frag_ti : nullptr, nullptr, nullptr);
      }
      return eval_elem(ed.getInput(), r_e, c_e, ok, frag_ti, nullptr, nullptr);
    }
    if (auto bc = mlir::dyn_cast<thl::BroadcastOp>(op)) {
      auto src_rt = mlir::dyn_cast<RankedTensorType>(bc.getInput().getType());
      if (src_rt && src_rt.getRank() == 2) {
        std::string nr = (src_rt.getDimSize(0) == 1) ? "0" : r_e;
        std::string nc = (src_rt.getDimSize(1) == 1) ? "0" : c_e;
        return eval_elem(bc.getInput(), nr, nc, ok,
                         (src_rt.getDimSize(0) == 1) ? nullptr : frag_ti,
                         (src_rt.getDimSize(1) == 1) ? nullptr : frag_tj,
                         frag_k);
      }
      if (src_rt && src_rt.getRank() == 1) {
        std::string nr = (src_rt.getDimSize(0) == 1) ? "0" : c_e;
        return eval_elem(bc.getInput(), nr, "0", ok);
      }
      return eval_elem(bc.getInput(), r_e, c_e, ok, frag_ti, frag_tj, frag_k);
    }
    if (auto rs = mlir::dyn_cast<thl::ReshapeOp>(op)) {
      auto src_rt = mlir::dyn_cast<RankedTensorType>(rs.getInput().getType());
      auto dst_rt = mlir::dyn_cast<RankedTensorType>(rs.getResult().getType());
      if (src_rt && dst_rt) {
        int64_t dc = (dst_rt.getRank() >= 2) ? std::max<int64_t>(1, dst_rt.getDimSize(1)) : 1;
        std::string flat = (dst_rt.getRank() >= 2)
                               ? ("((" + r_e + ") * " + std::to_string(dc) + " + (" + c_e + "))")
                               : r_e;
        if (src_rt.getRank() == 1) return eval_elem(rs.getInput(), flat, "0", ok);
        if (src_rt.getRank() == 2) {
          int64_t sc = std::max<int64_t>(1, src_rt.getDimSize(1));
          return eval_elem(rs.getInput(), "((" + flat + ") / " + std::to_string(sc) + ")",
                           "((" + flat + ") % " + std::to_string(sc) + ")", ok);
        }
      }
      ok = false;
      return "0";
    }
    if (auto pm = mlir::dyn_cast<thl::PermuteOp>(op)) {
      auto dims = pm.getDims();
      if (dims.size() == 2 && dims[0] == 1 && dims[1] == 0)
        return eval_elem(pm.getInput(), c_e, r_e, ok);
      ok = false;
      return "0";
    }

    if (op->getNumResults() == 1) {
      SmallVector<std::string, 4> opnds;
      for (Value ov : op->getOperands()) {
        opnds.push_back(eval_elem(ov, r_e, c_e, ok, frag_ti, frag_tj, frag_k));
        if (!ok) return "0";
      }
      std::string expr = render_alu_math(op, opnds);
      if (!expr.empty()) return expr;
    }

    if (error_.empty())
      error_ = std::string("eval_elem unsupported op: ") + op->getName().getStringRef().str();
    ok = false;
    return "0";
  }

  // Try extracting `MulF(FragTile, row_bcast_1d)` (or swapped operands) -> (frag_val, vec1d_val).
  bool match_frag_row_scale(Value v, Value &frag_val, Value &vec1d_val) const {
    auto mf = v ? v.getDefiningOp<arith::MulFOp>() : arith::MulFOp();
    if (!mf) return false;
    auto is_frag = [&](Value fv) {
      auto it = val_map_.find(fv);
      return it != val_map_.end() && it->second.kind == ValRepr::Frag;
    };
    auto extract_row1d = [&](Value rv) -> Value {
      Value cur = rv;
      while (cur) {
        if (auto bc = cur.getDefiningOp<thl::BroadcastOp>()) cur = bc.getInput();
        else if (auto ed = cur.getDefiningOp<thl::ExpandDimsOp>()) {
          if (ed.getAxis() == 1) return ed.getInput();
          return Value();
        } else break;
      }
      return Value();
    };
    if (is_frag(mf.getLhs())) {
      if (Value r1 = extract_row1d(mf.getRhs())) { frag_val = mf.getLhs(); vec1d_val = r1; return true; }
    }
    if (is_frag(mf.getRhs())) {
      if (Value r1 = extract_row1d(mf.getLhs())) { frag_val = mf.getRhs(); vec1d_val = r1; return true; }
    }
    return false;
  }

  // Try extracting `AddF(FragTile, row_bcast_1d)` (or swapped operands) -> (frag_val, vec1d_val).
  bool match_frag_row_bias(Value v, Value &frag_val, Value &vec1d_val) const {
    auto af = v ? v.getDefiningOp<arith::AddFOp>() : arith::AddFOp();
    if (!af) return false;
    auto is_frag = [&](Value fv) {
      auto it = val_map_.find(fv);
      return it != val_map_.end() && it->second.kind == ValRepr::Frag;
    };
    auto extract_row1d = [&](Value rv) -> Value {
      Value cur = rv;
      while (cur) {
        if (auto bc = cur.getDefiningOp<thl::BroadcastOp>()) cur = bc.getInput();
        else if (auto ed = cur.getDefiningOp<thl::ExpandDimsOp>()) {
          if (ed.getAxis() == 1) return ed.getInput();
          return Value();
        } else break;
      }
      return Value();
    };
    if (is_frag(af.getLhs())) {
      if (Value r1 = extract_row1d(af.getRhs())) { frag_val = af.getLhs(); vec1d_val = r1; return true; }
    }
    if (is_frag(af.getRhs())) {
      if (Value r1 = extract_row1d(af.getLhs())) { frag_val = af.getRhs(); vec1d_val = r1; return true; }
    }
    return false;
  }

  bool flush_frag_deps(Value v) {
    llvm::DenseSet<Value> vis;
    SmallVector<Value, 16> wl{v};
    while (!wl.empty()) {
      Value cur = wl.pop_back_val();
      if (!cur || !vis.insert(cur).second) continue;
      auto it = val_map_.find(cur);
      if (it != val_map_.end()) {
        if (it->second.kind == ValRepr::Frag) {
          LdsSlot tmp;
          if (!materialize_to_lds(cur, tmp)) return false;
          continue;
        }
        if (it->second.kind == ValRepr::RowFrag) {
          bool ok = true;
          materialize_1d_to_lds(cur, it->second.row_frag.rows, ok);
          if (!ok) return false;
          continue;
        }
        if (it->second.kind == ValRepr::Permute) { wl.push_back(it->second.base_val); continue; }
        if (it->second.kind == ValRepr::LazyLoad) {
          thl::LoadOp ld = it->second.lazy_load;
          wl.push_back(ld.getOffset());
          if (ld.getMask()) wl.push_back(ld.getMask());
          if (ld.getOther()) wl.push_back(ld.getOther());
          continue;
        }
        continue;
      }
      if (Operation *op = cur.getDefiningOp()) {
        for (Value ov : op->getOperands()) wl.push_back(ov);
      }
    }
    return true;
  }

  LdsSlot materialize_1d_to_lds(Value v, int64_t len, bool &ok) {
    auto it = val_map_.find(v);
    if (it != val_map_.end() && it->second.kind == ValRepr::Lds)
      return it->second.lds;
    auto rt = mlir::cast<RankedTensorType>(v.getType());
    LdsSlot slot = alloc_lds(rt.getShape(), rt.getElementType());
    std::string ct = lds_storage_ctype(rt.getElementType());
    if (it != val_map_.end() && it->second.kind == ValRepr::RowFrag) {
      const RowFragDesc &rf = it->second.row_frag;
      just_synced_ = false;
      body_ << indent_ << "if (_w < " << rf.grid.wm_cnt << " && _lgrp == 0) {\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _ti = 0; _ti < " << rf.grid.tm_w << "; ++_ti) {\n"
            << indent_ << "    const int32_t _row = (_w * " << rf.grid.tm_w << " + _ti) * 16 + _lrc;\n"
            << indent_ << "    if (_row < " << rf.rows << ") " << lds_write_lhs(slot, "_row", "0") << " = "
            << st_cast(rf.var + "[_ti]", Float32Type::get(entry_.getContext()), MemRefType::get({1}, rt.getElementType())) << ";\n"
            << indent_ << "  }\n"
            << indent_ << "}\n";
      emit_barrier();
      ValRepr vr;
      vr.kind = ValRepr::Lds;
      vr.lds = slot;
      vr.elem_ty = rt.getElementType();
      vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
      val_map_[v] = vr;
      return slot;
    }
    if (len <= block_threads_) {
      just_synced_ = false;
      body_ << indent_ << "if (_tid < " << len << ") {\n";
      std::string expr = eval_elem(v, "_tid", "0", ok);
      if (!ok) return slot;
      body_ << indent_ << "  " << lds_write_lhs(slot, "_tid", "0") << " = "
            << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + expr + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + expr + ")")) << ";\n"
            << indent_ << "}\n";
    } else {
      just_synced_ = false;
      const int64_t iters = (len + block_threads_ - 1) / block_threads_;
      const bool need_tail = (len % block_threads_ != 0);
      std::string tv = fresh("_t1d_");
      body_ << indent_ << ct << " " << tv << "[" << iters << "];\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _i = _u * " << block_threads_ << " + _tid;\n";
      if (need_tail) body_ << indent_ << "  if (_i < " << len << ") {\n";
      std::string expr = eval_elem(v, "_i", "0", ok);
      if (!ok) return slot;
      body_ << indent_ << (need_tail ? "    " : "  ") << tv << "[_u] = "
            << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + expr + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + expr + ")")) << ";\n";
      if (need_tail) body_ << indent_ << "  }\n";
      body_ << indent_ << "}\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _i = _u * " << block_threads_ << " + _tid;\n"
            << indent_ << (need_tail ? ("  if (_i < " + std::to_string(len) + ") ") : "  ")
            << lds_write_lhs(slot, "_i", "0") << " = " << tv << "[_u];\n"
            << indent_ << "}\n";
    }
    emit_barrier();
    ValRepr vr;
    vr.kind = ValRepr::Lds;
    vr.lds = slot;
    vr.elem_ty = rt.getElementType();
    vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
    val_map_[v] = vr;
    return slot;
  }

  bool flush_frag_to_lds(const FragDesc &f, LdsSlot &out_slot, Type dst_elem_ty) {
    out_slot = alloc_lds({f.rows, f.cols}, dst_elem_ty);
    just_synced_ = false;
    std::string ct = lds_storage_ctype(dst_elem_ty);
    std::string ptr = "reinterpret_cast<" + ct + "*>(_lds_pool + " + std::to_string(out_slot.offset) + ")";
    const int64_t active_w = f.grid.wm_cnt * f.grid.wn_cnt;
    body_ << indent_ << "if (_w < " << active_w << ") {\n"
          << indent_ << "  const int32_t _wm = _w / " << f.grid.wn_cnt << ", _wn = _w % " << f.grid.wn_cnt << ";\n"
          << indent_ << "  #pragma unroll\n"
          << indent_ << "  for (int _ti = 0; _ti < " << f.grid.tm_w << "; ++_ti) {\n"
          << indent_ << "    #pragma unroll\n"
          << indent_ << "    for (int _tj = 0; _tj < " << f.grid.tn_w << "; ++_tj) {\n"
          << indent_ << "      #pragma unroll\n"
          << indent_ << "      for (int _k = 0; _k < 4; ++_k) {\n"
          << indent_ << "        const int32_t _row = " << frag_row_expr(f, "_wm", "_ti") << ";\n"
          << indent_ << "        const int32_t _col = " << frag_col_expr(f, "_wn", "_tj") << ";\n"
          << indent_ << "        if (_row < " << f.rows << " && _col < " << f.cols << ") " << ptr << "[_row * " << f.cols << " + _col] = "
          << st_cast(f.var + "[_ti][_tj][_k]", Float32Type::get(entry_.getContext()), MemRefType::get({1}, dst_elem_ty)) << ";\n"
          << indent_ << "      }\n"
          << indent_ << "    }\n"
          << indent_ << "  }\n"
          << indent_ << "}\n";
    emit_barrier();
    return true;
  }

  bool materialize_to_lds(Value v, LdsSlot &out_slot) {
    auto it = val_map_.find(v);
    if (it != val_map_.end()) {
      if (it->second.kind == ValRepr::Lds) {
        out_slot = it->second.lds;
        return true;
      }
      if (it->second.kind == ValRepr::Frag) {
        auto rt = mlir::cast<RankedTensorType>(v.getType());
        if (!flush_frag_to_lds(it->second.frag, out_slot, rt.getElementType())) return false;
        ValRepr nvr;
        nvr.kind = ValRepr::Lds;
        nvr.lds = out_slot;
        nvr.elem_ty = rt.getElementType();
        nvr.shape.assign(rt.getShape().begin(), rt.getShape().end());
        val_map_[v] = nvr;
        return true;
      }
      if (it->second.kind == ValRepr::RowFrag) {
        bool ok = true;
        out_slot = materialize_1d_to_lds(v, it->second.row_frag.rows, ok);
        return ok;
      }
    }
    auto rt = mlir::dyn_cast<RankedTensorType>(v.getType());
    if (!rt) return false;
    bool ok = true;
    if (rt.getRank() == 1) {
      out_slot = materialize_1d_to_lds(v, rt.getDimSize(0), ok);
      return ok;
    }
    if (rt.getRank() == 2) {
      if (!flush_frag_deps(v)) return false;
      int64_t rows = rt.getDimSize(0), cols = rt.getDimSize(1);
      int64_t total = rows * cols;
      int64_t iters = (total + block_threads_ - 1) / block_threads_;
      const bool need_tail = (total % block_threads_ != 0);
      out_slot = alloc_lds(rt.getShape(), rt.getElementType());
      just_synced_ = false;
      std::string ct = lds_storage_ctype(rt.getElementType());
      std::string ptr = "reinterpret_cast<" + ct + "*>(_lds_pool + " + std::to_string(out_slot.offset) + ")";
      std::string tv = fresh("_t2d_");
      body_ << indent_ << ct << " " << tv << "[" << iters << "];\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n";
      if (need_tail) body_ << indent_ << "  if (_idx < " << total << ") {\n";
      std::string ind2 = need_tail ? (indent_ + "    ") : (indent_ + "  ");
      body_ << ind2 << "const int32_t _r = _idx / " << cols << ", _c = _idx % " << cols << ";\n";
      std::string expr = eval_elem(v, "_r", "_c", ok);
      if (!ok) return false;
      body_ << ind2 << tv << "[_u] = "
            << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + expr + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + expr + ")")) << ";\n";
      if (need_tail) body_ << indent_ << "  }\n";
      body_ << indent_ << "}\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n"
            << indent_ << (need_tail ? ("  if (_idx < " + std::to_string(total) + ") ") : "  ")
            << ptr << "[_idx] = " << tv << "[_u];\n"
            << indent_ << "}\n";
      emit_barrier();
      ValRepr nvr;
      nvr.kind = ValRepr::Lds;
      nvr.lds = out_slot;
      nvr.elem_ty = rt.getElementType();
      nvr.shape.assign(rt.getShape().begin(), rt.getShape().end());
      val_map_[v] = nvr;
      return true;
    }
    return false;
  }

  // Trace whether a 2D tensor value is invariant (does not depend on varying coordinate `target_axis`).
  static bool is_2d_axis_indep(Value v, int target_axis, int depth = 0) {
    if (!v || depth > 16) return false;
    Operation *op = v.getDefiningOp();
    if (!op) return true;
    if (mlir::isa<arith::ConstantOp, thl::ProgramIdOp, thl::NumProgramsOp>(op)) return true;
    if (mlir::isa<thl::LoadOp>(op)) return false;
    if (auto sp = mlir::dyn_cast<thl::SplatOp>(op)) return is_2d_axis_indep(sp.getInput(), target_axis, depth + 1);
    if (auto bc = mlir::dyn_cast<thl::BroadcastOp>(op)) return is_2d_axis_indep(bc.getInput(), target_axis, depth + 1);
    if (auto ed = mlir::dyn_cast<thl::ExpandDimsOp>(op)) {
      int varying_dim = (ed.getAxis() == 0) ? 1 : 0;
      return (varying_dim != target_axis);
    }
    if (mlir::isa<thl::ArangeOp>(op)) return false;
    for (Value ov : op->getOperands())
      if (!is_2d_axis_indep(ov, target_axis, depth + 1)) return false;
    return true;
  }

  // Trace whether a value is strictly 2D-invariant (rank-0 / splat / broadcast of scalar).
  static bool is_2d_scalar_invariant(Value v, int depth = 0) {
    if (!v || depth > 16) return false;
    if (!mlir::isa<RankedTensorType>(v.getType())) return true;
    Operation *op = v.getDefiningOp();
    if (!op) return true;
    if (mlir::isa<arith::ConstantOp>(op)) return true;
    if (auto sp = mlir::dyn_cast<thl::SplatOp>(op)) return is_2d_scalar_invariant(sp.getInput(), depth + 1);
    if (auto bc = mlir::dyn_cast<thl::BroadcastOp>(op)) return is_2d_scalar_invariant(bc.getInput(), depth + 1);
    if (mlir::isa<thl::ExpandDimsOp, thl::ArangeOp, thl::LoadOp>(op)) return false;
    for (Value ov : op->getOperands())
      if (!is_2d_scalar_invariant(ov, depth + 1)) return false;
    return true;
  }

  // Trace whether a 2D tensor value has affine-linear stride indexing along `target_axis` (0 or 1).
  // `require_unit_stride = false` also matches `coord * runtime_stride` (checked at runtime via readfirstlane).
  static bool is_2d_axis_stride_internal(Value v, int target_axis, bool require_unit, int depth = 0) {
    if (!v || depth > 20) return false;
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      return (is_2d_axis_stride_internal(add.getLhs(), target_axis, require_unit, depth + 1) &&
              is_2d_axis_indep(add.getRhs(), target_axis)) ||
             (is_2d_axis_stride_internal(add.getRhs(), target_axis, require_unit, depth + 1) &&
              is_2d_axis_indep(add.getLhs(), target_axis));
    }
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
      return is_2d_axis_stride_internal(sub.getLhs(), target_axis, require_unit, depth + 1) &&
             is_2d_axis_indep(sub.getRhs(), target_axis);
    }
    if (!require_unit) {
      if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
        return (is_2d_axis_stride_internal(mul.getLhs(), target_axis, false, depth + 1) &&
                is_2d_scalar_invariant(mul.getRhs())) ||
               (is_2d_axis_stride_internal(mul.getRhs(), target_axis, false, depth + 1) &&
                is_2d_scalar_invariant(mul.getLhs()));
      }
    }
    if (auto c = v.getDefiningOp<arith::ExtSIOp>())
      return is_2d_axis_stride_internal(c.getIn(), target_axis, require_unit, depth + 1);
    if (auto c = v.getDefiningOp<arith::IndexCastOp>())
      return is_2d_axis_stride_internal(c.getIn(), target_axis, require_unit, depth + 1);
    if (auto c = v.getDefiningOp<arith::ExtUIOp>())
      return is_2d_axis_stride_internal(c.getIn(), target_axis, require_unit, depth + 1);
    if (auto bc = v.getDefiningOp<thl::BroadcastOp>())
      return is_2d_axis_stride_internal(bc.getInput(), target_axis, require_unit, depth + 1);
    if (auto ed = v.getDefiningOp<thl::ExpandDimsOp>()) {
      int varying_dim = (ed.getAxis() == 0) ? 1 : 0;
      if (varying_dim != target_axis) return false;
      std::function<bool(Value)> is_linear_arange = [&](Value cur) -> bool {
        if (mlir::isa_and_nonnull<thl::ArangeOp>(cur.getDefiningOp())) return true;
        if (auto a = cur.getDefiningOp<arith::AddIOp>())
          return is_linear_arange(a.getLhs()) || is_linear_arange(a.getRhs());
        if (auto s = cur.getDefiningOp<arith::SubIOp>())
          return is_linear_arange(s.getLhs());
        if (!require_unit) {
          if (auto m = cur.getDefiningOp<arith::MulIOp>())
            return is_linear_arange(m.getLhs()) || is_linear_arange(m.getRhs());
        }
        if (auto c = cur.getDefiningOp<arith::ExtSIOp>())
          return is_linear_arange(c.getIn());
        if (auto c = cur.getDefiningOp<arith::IndexCastOp>())
          return is_linear_arange(c.getIn());
        return false;
      };
      return is_linear_arange(ed.getInput());
    }
    return false;
  }

  static bool is_2d_axis_unit_stride(Value v, int target_axis) {
    return is_2d_axis_stride_internal(v, target_axis, /*require_unit=*/true);
  }
  static bool is_2d_axis_linear_stride(Value v, int target_axis) {
    return is_2d_axis_stride_internal(v, target_axis, /*require_unit=*/false);
  }

  // Helper: check if `v` (DotOp Rhs `[K, N]`) is K-contiguous in global memory, either via
  // `PermuteOp([1,0])` on `[N, K]` or directly `offs_n * stride_bn + offs_k`.
  bool is_transposed_2d_src(Value v) const {
    int swaps = 0;
    while (v) {
      if (auto pm = v.getDefiningOp<thl::PermuteOp>()) {
        auto dims = pm.getDims();
        if (dims.size() == 2 && dims[0] == 1 && dims[1] == 0) swaps ^= 1;
        v = pm.getInput();
        continue;
      }
      if (auto tr = v.getDefiningOp<arith::TruncFOp>()) { v = tr.getOperand(); continue; }
      if (auto ex = v.getDefiningOp<arith::ExtFOp>()) { v = ex.getOperand(); continue; }
      break;
    }
    if (swaps == 1) return true;
    auto it = val_map_.find(v);
    if (it != val_map_.end() && it->second.kind == ValRepr::LazyLoad) {
      thl::LoadOp ld = it->second.lazy_load;
      return is_2d_axis_unit_stride(ld.getOffset(), 0);
    }
    if (auto ld = v ? v.getDefiningOp<thl::LoadOp>() : thl::LoadOp()) {
      return is_2d_axis_unit_stride(ld.getOffset(), 0);
    }
    return false;
  }

  bool emit_dot_op(thl::DotOp dotOp, Value in_place_target = Value()) {
    auto a_rt = mlir::cast<RankedTensorType>(dotOp.getLhs().getType());
    auto b_rt = mlir::cast<RankedTensorType>(dotOp.getRhs().getType());
    auto d_rt = mlir::cast<RankedTensorType>(dotOp.getResult().getType());
    const int64_t M = a_rt.getDimSize(0), K = a_rt.getDimSize(1), N = b_rt.getDimSize(1);
    const Type a_et = a_rt.getElementType();
    const bool is_f32 = a_et.isF32();
    const bool is_bf16 = a_et.isBF16();
    const int64_t ebytes = is_f32 ? 4 : 2;
    const bool use_col_contig = col_contig_vals_.contains(dotOp.getResult());
    const WaveGrid wg = choose_wave_grid(M, N, use_col_contig, num_waves_);
    const int64_t active_w = wg.wm_cnt * wg.wn_cnt;

    const int64_t mfma_k = is_f32 ? 4 : 16;
    const int64_t k_pad = is_f32 ? 4 : 8;
    bool reg_lhs = false;
    FragDesc lhs_reg_frag;
    Value lhs_peeled = dotOp.getLhs();
    while (lhs_peeled) {
      if (auto tr = lhs_peeled.getDefiningOp<arith::TruncFOp>()) lhs_peeled = tr.getOperand();
      else if (auto ex = lhs_peeled.getDefiningOp<arith::ExtFOp>()) lhs_peeled = ex.getOperand();
      else break;
    }
    if (!is_f32 && (K % 16 == 0)) {
      if (auto lit = val_map_.find(lhs_peeled); lit != val_map_.end() && lit->second.kind == ValRepr::Frag) {
        const FragDesc &lf = lit->second.frag;
        if (lf.layout == FragLayout::ColContig && lf.grid.wn_cnt == 1 &&
            lf.grid.wm_cnt == wg.wm_cnt && lf.grid.tm_w == wg.tm_w && lf.cols == K) {
          reg_lhs = true;
          lhs_reg_frag = lf;
        }
      }
    }

    bool direct_lhs = false;
    LdsSlot lhs_lds_slot;
    if (!reg_lhs) {
      if (auto lit = val_map_.find(dotOp.getLhs()); lit != val_map_.end() && lit->second.kind == ValRepr::Lds) {
        const LdsSlot &ls = lit->second.lds;
        if (ls.elem_ty == a_et && ls.shape.size() == 2 && ls.shape[0] == wg.mp && ls.shape[1] == K &&
            (K % mfma_k == 0)) {
          direct_lhs = true;
          lhs_lds_slot = ls;
        }
      }
    }
    int64_t max_kc = (direct_lhs || reg_lhs) ? 128 : 64;
    int64_t k_chunk = is_f32 ? std::min<int64_t>(16, align4_i64(K))
                             : std::min<int64_t>(max_kc, align16_i64(K));
    k_chunk = std::max(mfma_k, k_chunk);
    auto calc_stage_bytes = [&](int64_t kc) -> uint32_t {
      uint32_t sa = (direct_lhs || reg_lhs) ? 0u : align16(static_cast<uint32_t>(wg.mp * (kc + k_pad) * ebytes));
      uint32_t sb = align16(static_cast<uint32_t>(wg.np * (kc + k_pad) * ebytes));
      return sa + sb;
    };
    while (k_chunk > mfma_k && pool_top_ + calc_stage_bytes(k_chunk) > kLdsPrefCap) {
      k_chunk = is_f32 ? std::max<int64_t>(4, k_chunk / 2)
                       : std::max<int64_t>(16, k_chunk - 16);
    }
    if (sync_pending_) emit_barrier();
    const uint32_t stage_a_off = pool_top_;
    const uint32_t stage_a_bytes = (direct_lhs || reg_lhs) ? 0u : align16(static_cast<uint32_t>(wg.mp * (k_chunk + k_pad) * ebytes));
    const uint32_t stage_b_off = stage_a_off + stage_a_bytes;
    const uint32_t stage_b_bytes = align16(static_cast<uint32_t>(wg.np * (k_chunk + k_pad) * ebytes));
    max_lds_bytes_ = std::max(max_lds_bytes_, stage_b_off + stage_b_bytes);

    // Prepare destination FragDesc (in-place when updating a matching loop accumulator or Dot chain).
    FragDesc dst_frag;
    dst_frag.layout = wg.layout;
    bool reused_existing_var = false;
    Value c_val = dotOp.getAcc() ? dotOp.getAcc() : in_place_target;
    Value scaled_frag_v, scale_vec1d_v;
    const bool c_is_already_frag = c_val && val_map_.count(c_val) && val_map_[c_val].kind == ValRepr::Frag;
    bool has_row_scale = c_val && !c_is_already_frag && match_frag_row_scale(c_val, scaled_frag_v, scale_vec1d_v);

    auto can_reuse_frag = [&](Value fv) -> bool {
      auto it = val_map_.find(fv);
      if (it == val_map_.end() || it->second.kind != ValRepr::Frag) return false;
      const FragDesc &cf = it->second.frag;
      if (cf.layout != wg.layout || cf.grid.wm_cnt != wg.wm_cnt ||
          cf.grid.wn_cnt != wg.wn_cnt || cf.grid.tm_w != wg.tm_w || cf.grid.tn_w != wg.tn_w)
        return false;
      // Only mutate in-place if `fv` has a single live user path or is explicitly yielded.
      return fv.hasOneUse() || (has_row_scale && scaled_frag_v.hasOneUse());
    };

    if (has_row_scale) {
      auto rfit = val_map_.find(scale_vec1d_v);
      const bool row_in_reg = (rfit != val_map_.end() && rfit->second.kind == ValRepr::RowFrag &&
                               wg.layout == FragLayout::ColContig && wg.wn_cnt == 1 &&
                               rfit->second.row_frag.grid.wm_cnt == wg.wm_cnt &&
                               rfit->second.row_frag.grid.tm_w == wg.tm_w);
      LdsSlot alpha_slot;
      if (!row_in_reg) {
        bool ok = true;
        alpha_slot = materialize_1d_to_lds(scale_vec1d_v, M, ok);
        if (!ok) return false;
      }
      if (can_reuse_frag(scaled_frag_v)) {
        dst_frag = val_map_[scaled_frag_v].frag;
        reused_existing_var = true;
      } else {
        dst_frag.var = fresh("frag_");
        dst_frag.grid = wg;
        dst_frag.rows = M;
        dst_frag.cols = N;
        dst_frag.layout = wg.layout;
        const FragDesc &src_f = val_map_[scaled_frag_v].frag;
        body_ << indent_ << "f32x4 " << dst_frag.var << "[" << wg.tm_w << "][" << wg.tn_w << "];\n"
              << indent_ << "#pragma unroll\n"
              << indent_ << "for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) "
              << dst_frag.var << "[_ti][_tj] = " << src_f.var << "[_ti][_tj];\n";
      }
      if (row_in_reg) {
        const RowFragDesc &rf = rfit->second.row_frag;
        body_ << indent_ << "if (_w < " << active_w << ") {\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "    const float _sc = " << rf.var << "[_ti];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "      " << dst_frag.var << "[_ti][_tj] *= _sc;\n"
              << indent_ << "  }\n"
              << indent_ << "}\n";
      } else {
        body_ << indent_ << "if (_w < " << active_w << ") {\n"
              << indent_ << "  const int32_t _wm = _w / " << wg.wn_cnt << ";\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n";
        if (wg.layout == FragLayout::ColContig) {
          body_ << indent_ << "    const int32_t _row = " << frag_row_expr(dst_frag, "_wm", "_ti") << ";\n"
                << indent_ << "    const float _sc = (_row < " << M << ") ? " << lds_read_elem(alpha_slot, "_row", "0") << " : 1.0f;\n"
                << indent_ << "    #pragma unroll\n"
                << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) " << dst_frag.var << "[_ti][_tj] *= _sc;\n";
        } else {
          body_ << indent_ << "    #pragma unroll\n"
                << indent_ << "    for (int _k = 0; _k < 4; ++_k) {\n"
                << indent_ << "      const int32_t _row = " << frag_row_expr(dst_frag, "_wm", "_ti") << ";\n"
                << indent_ << "      const float _sc = (_row < " << M << ") ? " << lds_read_elem(alpha_slot, "_row", "0") << " : 1.0f;\n"
                << indent_ << "      #pragma unroll\n"
                << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) " << dst_frag.var << "[_ti][_tj][_k] *= _sc;\n"
                << indent_ << "    }\n";
        }
        body_ << indent_ << "  }\n"
              << indent_ << "}\n";
      }
    } else if (c_val && can_reuse_frag(c_val)) {
      dst_frag = val_map_[c_val].frag;
      reused_existing_var = true;
    } else {
      dst_frag.var = fresh("frag_");
      dst_frag.grid = wg;
      dst_frag.rows = M;
      dst_frag.cols = N;
      dst_frag.layout = wg.layout;
      body_ << indent_ << "f32x4 " << dst_frag.var << "[" << wg.tm_w << "][" << wg.tn_w << "];\n";
      if (!c_val || is_zero_const_tensor(c_val)) {
        body_ << indent_ << "#pragma unroll\n"
              << indent_ << "for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) "
              << dst_frag.var << "[_ti][_tj] = {0.0f, 0.0f, 0.0f, 0.0f};\n";
      } else if (val_map_.count(c_val) && val_map_[c_val].kind == ValRepr::Frag &&
                 val_map_[c_val].frag.layout == wg.layout) {
        const FragDesc &src_f = val_map_[c_val].frag;
        body_ << indent_ << "#pragma unroll\n"
              << indent_ << "for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) "
              << dst_frag.var << "[_ti][_tj] = " << src_f.var << "[_ti][_tj];\n";
      } else {
        bool ok = true;
        body_ << indent_ << "if (_w < " << active_w << ") {\n"
              << indent_ << "  const int32_t _wm = _w / " << wg.wn_cnt << ", _wn = _w % " << wg.wn_cnt << ";\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) {\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _k = 0; _k < 4; ++_k) {\n"
              << indent_ << "        const int32_t _row = " << frag_row_expr(dst_frag, "_wm", "_ti") << ";\n"
              << indent_ << "        const int32_t _col = " << frag_col_expr(dst_frag, "_wn", "_tj") << ";\n";
        std::string ce = eval_elem(c_val, "_row", "_col", ok);
        if (!ok) return false;
        body_ << indent_ << "        " << dst_frag.var << "[_ti][_tj][_k] = (_row < " << M << " && _col < " << N << ") ? static_cast<float>(" << ce << ") : 0.0f;\n"
              << indent_ << "      }\n"
              << indent_ << "    }\n"
              << indent_ << "}\n";
      }
    }
    (void)reused_existing_var;

    std::string st_ct = lds_storage_ctype(a_et);
    const int64_t k_ld = k_chunk + k_pad;
    const bool b_trans = is_transposed_2d_src(dotOp.getRhs());
    const bool need_k_loop = (K > k_chunk);
    const int64_t k_align = align16_i64(K);
    const int64_t eff_k_end = is_f32 ? align4_i64(K) : k_align;

    if (need_k_loop) {
      body_ << indent_ << "for (int32_t _kc = 0; _kc < " << K << "; _kc += " << k_chunk << ") {\n";
      indent_ += "  ";
    } else {
      body_ << indent_ << "{\n";
      indent_ += "  ";
      body_ << indent_ << "constexpr int32_t _kc = 0;\n";
    }

    if (direct_lhs) {
      body_ << indent_ << "const " << st_ct << "* _sa = reinterpret_cast<const " << st_ct << "*>(_lds_pool + " << lhs_lds_slot.offset << ");\n"
            << indent_ << st_ct << "* _sb = reinterpret_cast<" << st_ct << "*>(_lds_pool + " << stage_b_off << ");\n";
    } else if (reg_lhs) {
      body_ << indent_ << st_ct << "* _sb = reinterpret_cast<" << st_ct << "*>(_lds_pool + " << stage_b_off << ");\n";
    } else {
      body_ << indent_ << st_ct << "* _sa = reinterpret_cast<" << st_ct << "*>(_lds_pool + " << stage_a_off << ");\n"
            << indent_ << st_ct << "* _sb = reinterpret_cast<" << st_ct << "*>(_lds_pool + " << stage_b_off << ");\n";
    }

    just_synced_ = false;
    bool ok = true;
    const int64_t a_tot = wg.mp * k_chunk;
    const int64_t a_iters = (a_tot + block_threads_ - 1) / block_threads_;
    const int64_t b_tot = wg.np * k_chunk;
    const int64_t b_iters = (b_tot + block_threads_ - 1) / block_threads_;
    std::string az = zero_lit(a_et);

    auto check_lazy_vec8 = [&](Value v, int64_t expect_rows, int64_t expect_cols, bool &out_swaps, thl::LoadOp &out_ld) -> bool {
      if (is_f32 || (expect_cols % 8) != 0 || ((expect_rows * expect_cols) % (block_threads_ * 8)) != 0)
        return false;
      int swaps = 0;
      Value cur = v;
      while (cur) {
        if (auto pm = cur.getDefiningOp<thl::PermuteOp>()) {
          auto dims = pm.getDims();
          if (dims.size() != 2 || dims[0] != 1 || dims[1] != 0) return false;
          swaps ^= 1;
          cur = pm.getInput();
          continue;
        }
        break;
      }
      auto it = val_map_.find(cur);
      if (it == val_map_.end() || it->second.kind != ValRepr::LazyLoad) return false;
      thl::LoadOp ld = it->second.lazy_load;
      if (to_scalar_dtype(ld.getResult().getType()) != to_scalar_dtype(a_et)) return false;
      if (ld.getOther() && !is_zero_const_tensor(ld.getOther())) return false;
      if (ld.getMask() && !is_2d_axis_indep(ld.getMask(), 1)) return false;
      if (!is_2d_axis_linear_stride(ld.getOffset(), 1) || !is_2d_axis_linear_stride(ld.getOffset(), 0))
        return false;
      out_swaps = (swaps == 1);
      out_ld = ld;
      return true;
    };

    bool b_swaps_lazy = false;
    thl::LoadOp ld_b_lazy;
    const bool can_b_vec8 = (spec_.arch == AmdArch::Gfx942) &&
                            check_lazy_vec8(dotOp.getRhs(), b_trans ? wg.np : k_chunk, b_trans ? k_chunk : wg.np, b_swaps_lazy, ld_b_lazy) &&
                            (b_swaps_lazy == b_trans) &&
                            (b_trans ? ((K % k_chunk == 0) && (wg.np <= N)) : ((N % wg.np == 0) && (K % k_chunk == 0)));

    std::string be = eval_elem(dotOp.getRhs(), "_gk", "_n", ok);
    if (!ok) return false;
    if (!direct_lhs && !reg_lhs) {
      std::string ae = eval_elem(dotOp.getLhs(), "_r", "_gk", ok);
      if (!ok) return false;
      body_ << indent_ << st_ct << " _ra[" << a_iters << "];\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << a_iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n"
            << indent_ << "  const int32_t _r = _idx / " << k_chunk << ", _k = _idx % " << k_chunk << ", _gk = _kc + _k;\n"
            << indent_ << "  _ra[_u] = (" << ((a_tot % block_threads_ != 0) ? ("_idx < " + std::to_string(a_tot) + " && ") : "")
            << "_r < " << M << " && _gk < " << K << ") ? static_cast<" << st_ct << ">(" << ae << ") : " << az << ";\n"
            << indent_ << "}\n";
    }
    if (can_b_vec8) {
      const int64_t b_rows_l = b_trans ? wg.np : k_chunk;
      const int64_t b_cols_l = b_trans ? k_chunk : wg.np;
      const bool use_dpp_vt = (!b_trans) && ((k_chunk % 4) == 0) && ((wg.np % 8) == 0);
      const int64_t bv_iters = (b_rows_l * b_cols_l) / (block_threads_ * 8);
      const int64_t bv_cols = b_cols_l / 8;
      Type b_pty;
      std::string b_ptr = resolve_ptr(ld_b_lazy.getBase(), &b_pty);
      std::string b_o0 = eval_elem(ld_b_lazy.getOffset(), "0", "0", ok);
      std::string b_or = eval_elem(ld_b_lazy.getOffset(), "1", "0", ok);
      std::string b_oc = eval_elem(ld_b_lazy.getOffset(), "0", "1", ok);
      if (!ok) return false;
      std::string bo0_v = fresh("bo0_"), brst_v = fresh("brst_"), bkst_v = fresh("bkst_"), bvok_v = fresh("bvok_"), rbv_v = fresh("rbv_");
      std::string r_arg = b_trans ? "_r" : (use_dpp_vt ? "(_kc + _k4 + _tsub)" : "(_kc + _r)");
      std::string m_arg = ld_b_lazy.getMask() ? eval_elem(ld_b_lazy.getMask(), r_arg, "0", ok) : "true";
      std::string row_base_e = eval_elem(ld_b_lazy.getOffset(), r_arg, b_trans ? "_kc" : "0", ok);
      if (!ok) return false;
      body_ << indent_ << "const int64_t " << bo0_v << " = static_cast<int64_t>(" << b_o0 << ");\n"
            << indent_ << "const int64_t " << brst_v << " = static_cast<int64_t>(" << b_or << ") - " << bo0_v << ";\n"
            << indent_ << "const int64_t " << bkst_v << " = static_cast<int64_t>(" << b_oc << ") - " << bo0_v << ";\n"
            << indent_ << "const bool " << bvok_v << " = __builtin_amdgcn_readfirstlane(static_cast<int>((" << bkst_v << " == 1) && ((" << brst_v << " & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << b_ptr << " + " << bo0_v << ") & 15) == 0)));\n";
      if (!direct_lhs && !reg_lhs) {
        body_ << indent_ << "#pragma unroll\n"
              << indent_ << "for (int32_t _u = 0; _u < " << a_iters << "; ++_u) {\n"
              << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n"
              << indent_ << "  const int32_t _r = _idx / " << k_chunk << ", _k = _idx % " << k_chunk << ";\n"
              << indent_ << "  " << ((a_tot % block_threads_ != 0) ? ("if (_idx < " + std::to_string(a_tot) + ") ") : "")
              << "_sa[_r * " << k_ld << " + _k] = _ra[_u];\n"
              << indent_ << "}\n";
      }
      if (use_dpp_vt) {
        body_ << indent_ << "const int32_t _g4_id = _tid >> 2, _tsub = _tid & 3;\n";
      }
      const int64_t bv_chunk = 4;
      body_ << indent_ << "if (" << bvok_v << ") {\n";
      for (int64_t _cbase = 0; _cbase < bv_iters; _cbase += bv_chunk) {
        const int64_t _ccnt = std::min<int64_t>(bv_chunk, bv_iters - _cbase);
        body_ << indent_ << "  {\n"
              << indent_ << "    uint4 " << rbv_v << "[" << _ccnt << "];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int32_t _ui = 0; _ui < " << _ccnt << "; ++_ui) {\n"
              << indent_ << "      const int32_t _u = " << _cbase << " + _ui;\n";
        if (use_dpp_vt) {
          const int64_t num_g4 = block_threads_ / 4;
          const int64_t g4_cols = wg.np / 8;
          body_ << indent_ << "      const int32_t _pidx = _g4_id + _u * " << num_g4 << ", _k4 = (_pidx / " << g4_cols << ") * 4, _c = (_pidx % " << g4_cols << ") * 8;\n";
        } else {
          body_ << indent_ << "      const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << bv_cols << ", _c = (_vg % " << bv_cols << ") * 8;\n";
        }
        body_ << indent_ << "      " << rbv_v << "[_ui] = (" << m_arg << ") ? *reinterpret_cast<const uint4*>(reinterpret_cast<const " << st_ct << "*>(" << b_ptr << ") + static_cast<int64_t>(" << row_base_e << ") + _c) : make_uint4(0u, 0u, 0u, 0u);\n"
              << indent_ << "    }\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int32_t _ui = 0; _ui < " << _ccnt << "; ++_ui) {\n"
              << indent_ << "      const int32_t _u = " << _cbase << " + _ui;\n";
        if (b_trans) {
          body_ << indent_ << "      const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << bv_cols << ", _c = (_vg % " << bv_cols << ") * 8;\n"
                << indent_ << "      *reinterpret_cast<uint4*>(&_sb[_r * " << k_ld << " + _c]) = " << rbv_v << "[_ui];\n";
        } else if (use_dpp_vt) {
          const int64_t num_g4 = block_threads_ / 4;
          const int64_t g4_cols = wg.np / 8;
          body_ << indent_ << "      const int32_t _pidx = _g4_id + _u * " << num_g4 << ", _k4 = (_pidx / " << g4_cols << ") * 4, _c = (_pidx % " << g4_cols << ") * 8;\n"
                << indent_ << "      uint2 _vt0 = _tenon_dpp_transpose_4x4(" << rbv_v << "[_ui].x, " << rbv_v << "[_ui].y, _lane);\n"
                << indent_ << "      uint2 _vt1 = _tenon_dpp_transpose_4x4(" << rbv_v << "[_ui].z, " << rbv_v << "[_ui].w, _lane);\n"
                << indent_ << "      *reinterpret_cast<uint2*>(&_sb[(_c + _tsub) * " << k_ld << " + _k4]) = _vt0;\n"
                << indent_ << "      *reinterpret_cast<uint2*>(&_sb[(_c + 4 + _tsub) * " << k_ld << " + _k4]) = _vt1;\n";
        } else {
          body_ << indent_ << "      const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << bv_cols << ", _c = (_vg % " << bv_cols << ") * 8;\n"
                << indent_ << "      union { uint4 v; " << st_ct << " e[8]; } _un; _un.v = " << rbv_v << "[_ui];\n"
                << indent_ << "      #pragma unroll\n"
                << indent_ << "      for (int32_t _j = 0; _j < 8; ++_j) _sb[(_c + _j) * " << k_ld << " + _r] = _un.e[_j];\n";
        }
        body_ << indent_ << "    }\n"
              << indent_ << "  }\n";
      }
      body_ << indent_ << "} else {\n"
            << indent_ << "  #pragma nounroll\n"
            << indent_ << "  for (int32_t _u = 0; _u < " << bv_iters << "; ++_u) {\n";
      if (use_dpp_vt) {
        const int64_t num_g4 = block_threads_ / 4;
        const int64_t g4_cols = wg.np / 8;
        body_ << indent_ << "    const int32_t _pidx = _g4_id + _u * " << num_g4 << ", _k4 = (_pidx / " << g4_cols << ") * 4, _c = (_pidx % " << g4_cols << ") * 8;\n";
      } else {
        body_ << indent_ << "    const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << bv_cols << ", _c = (_vg % " << bv_cols << ") * 8;\n";
      }
      body_ << indent_ << "    const bool _rmk = (" << m_arg << ");\n"
            << indent_ << "    const int64_t _rb_e = static_cast<int64_t>(" << row_base_e << ");\n"
            << indent_ << "    #pragma nounroll\n"
            << indent_ << "    for (int32_t _j = 0; _j < 8; ++_j) {\n"
            << indent_ << "      const " << st_ct << " _sv = _rmk ? *reinterpret_cast<const " << st_ct << "*>(" << b_ptr << " + _rb_e + static_cast<int64_t>(_c + _j) * " << bkst_v << ") : " << az << ";\n";
      if (b_trans) {
        body_ << indent_ << "      _sb[_r * " << k_ld << " + _c + _j] = _sv;\n";
      } else if (use_dpp_vt) {
        body_ << indent_ << "      _sb[(_c + _j) * " << k_ld << " + (_k4 + _tsub)] = _sv;\n";
      } else {
        body_ << indent_ << "      _sb[(_c + _j) * " << k_ld << " + _r] = _sv;\n";
      }
      body_ << indent_ << "    }\n"
            << indent_ << "  }\n"
            << indent_ << "}\n";
    } else {
      body_ << indent_ << st_ct << " _rb[" << b_iters << "];\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << b_iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n";
      if (b_trans) {
        body_ << indent_ << "  const int32_t _n = _idx / " << k_chunk << ", _k = _idx % " << k_chunk << ", _gk = _kc + _k;\n";
      } else {
        body_ << indent_ << "  const int32_t _k = _idx / " << wg.np << ", _n = _idx % " << wg.np << ", _gk = _kc + _k;\n";
      }
      body_ << indent_ << "  _rb[_u] = (" << ((b_tot % block_threads_ != 0) ? ("_idx < " + std::to_string(b_tot) + " && ") : "")
            << "_n < " << N << " && _gk < " << K << ") ? static_cast<" << st_ct << ">(" << be << ") : " << az << ";\n"
            << indent_ << "}\n";
      if (!direct_lhs && !reg_lhs) {
        body_ << indent_ << "#pragma unroll\n"
              << indent_ << "for (int32_t _u = 0; _u < " << a_iters << "; ++_u) {\n"
              << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n"
              << indent_ << "  const int32_t _r = _idx / " << k_chunk << ", _k = _idx % " << k_chunk << ";\n"
              << indent_ << "  " << ((a_tot % block_threads_ != 0) ? ("if (_idx < " + std::to_string(a_tot) + ") ") : "")
              << "_sa[_r * " << k_ld << " + _k] = _ra[_u];\n"
              << indent_ << "}\n";
      }
      body_ << indent_ << "#pragma unroll\n"
            << indent_ << "for (int32_t _u = 0; _u < " << b_iters << "; ++_u) {\n"
            << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n";
      if (b_trans) {
        body_ << indent_ << "  const int32_t _n = _idx / " << k_chunk << ", _k = _idx % " << k_chunk << ";\n";
      } else {
        body_ << indent_ << "  const int32_t _k = _idx / " << wg.np << ", _n = _idx % " << wg.np << ";\n";
      }
      body_ << indent_ << "  " << ((b_tot % block_threads_ != 0) ? ("if (_idx < " + std::to_string(b_tot) + ") ") : "")
            << "_sb[_n * " << k_ld << " + _k] = _rb[_u];\n"
            << indent_ << "}\n";
    }

    emit_barrier();

    const int64_t kk_steps = k_chunk / mfma_k;
    const char *mfma_fn = is_f32 ? "__builtin_amdgcn_mfma_f32_16x16x4f32"
                                 : (is_bf16 ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
                                            : "__builtin_amdgcn_mfma_f32_16x16x16f16");
    std::string vec_t = is_f32 ? "float" : (is_bf16 ? "i16x4" : "f16x4");
    const int64_t a_lds_ld = direct_lhs ? K : k_ld;
    std::string a_k_expr = direct_lhs ? "(_kc + _ko)" : "_ko";
    if (active_w < num_waves_)
      body_ << indent_ << "if (_w < " << active_w << ") {\n";
    else
      body_ << indent_ << "{\n";
    body_ << indent_ << "  const int32_t _wm = _w / " << wg.wn_cnt << ", _wn = _w % " << wg.wn_cnt << ";\n";
    if (is_f32) {
      body_ << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int32_t _kk = 0; _kk < " << kk_steps << "; ++_kk) {\n"
            << indent_ << "    const int32_t _ko = _kk * 4 + _lgrp;\n";
      if (need_k_loop && (K % k_chunk != 0)) {
        body_ << indent_ << "    if (_kc + _kk * 4 < " << eff_k_end << ") {\n";
      }
      body_ << indent_ << "    float _fa[" << wg.tm_w << "], _fb[" << wg.tn_w << "];\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
            << indent_ << "      _fa[_ti] = _sa[((_wm * " << wg.tm_w << " + _ti) * 16 + _lrc) * " << a_lds_ld << " + " << a_k_expr << "];\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "      _fb[_tj] = _sb[((_wn * " << wg.tn_w << " + _tj) * 16 + _lrc) * " << k_ld << " + _ko];\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
            << indent_ << "      #pragma unroll\n"
            << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "        " << dst_frag.var << "[_ti][_tj] = " << mfma_fn << "("
            << (use_col_contig ? "_fb[_tj], _fa[_ti]" : "_fa[_ti], _fb[_tj]")
            << ", " << dst_frag.var << "[_ti][_tj], 0, 0, 0);\n";
      if (need_k_loop && (K % k_chunk != 0)) body_ << indent_ << "    }\n";
      body_ << indent_ << "  }\n";
    } else if (!need_k_loop || (K % k_chunk == 0)) {
      std::string a0_k = direct_lhs ? "(_kc + _lgrp * 4)" : "(_lgrp * 4)";
      std::string an_k = direct_lhs ? "(_kc + (_kk + 1) * 16 + _lgrp * 4)" : "((_kk + 1) * 16 + _lgrp * 4)";
      body_ << indent_ << "  " << vec_t << " _fb[2][" << wg.tn_w << "];\n";
      if (!reg_lhs) {
        body_ << indent_ << "  " << vec_t << " _fa[2][" << wg.tm_w << "];\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "    _fa[0][_ti] = *reinterpret_cast<const " << vec_t << "*>(&_sa[((_wm * " << wg.tm_w << " + _ti) * 16 + _lrc) * " << a_lds_ld << " + " << a0_k << "]);\n";
      }
      body_ << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "    _fb[0][_tj] = *reinterpret_cast<const " << vec_t << "*>(&_sb[((_wn * " << wg.tn_w << " + _tj) * 16 + _lrc) * " << k_ld << " + _lgrp * 4]);\n"
            << indent_ << "  " << (kk_steps >= 4 ? "#pragma unroll 2" : "#pragma unroll") << "\n"
            << indent_ << "  for (int32_t _kk = 0; _kk < " << kk_steps << "; ++_kk) {\n"
            << indent_ << "    const int _p = _kk & 1, _np = _p ^ 1;\n"
            << indent_ << "    if (_kk + 1 < " << kk_steps << ") {\n"
            << indent_ << "      const int32_t _ko_n = (_kk + 1) * 16 + _lgrp * 4;\n";
      if (!reg_lhs) {
        body_ << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "        _fa[_np][_ti] = *reinterpret_cast<const " << vec_t << "*>(&_sa[((_wm * " << wg.tm_w << " + _ti) * 16 + _lrc) * " << a_lds_ld << " + " << an_k << "]);\n";
      }
      body_ << indent_ << "      #pragma unroll\n"
            << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "        _fb[_np][_tj] = *reinterpret_cast<const " << vec_t << "*>(&_sb[((_wn * " << wg.tn_w << " + _tj) * 16 + _lrc) * " << k_ld << " + _ko_n]);\n"
            << indent_ << "    }\n";
      if (reg_lhs) {
        std::string kt_e = need_k_loop ? "(_kc / 16 + _kk)" : "_kk";
        body_ << indent_ << "    " << vec_t << " _fa_cur[" << wg.tm_w << "];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "      const f32x4 _s = " << lhs_reg_frag.var << "[_ti][" << kt_e << "];\n";
        if (is_bf16) {
          body_ << indent_ << "      _fa_cur[_ti] = {static_cast<short>(f32_to_bf16(_s[0])), static_cast<short>(f32_to_bf16(_s[1])), static_cast<short>(f32_to_bf16(_s[2])), static_cast<short>(f32_to_bf16(_s[3]))};\n";
        } else {
          body_ << indent_ << "      _fa_cur[_ti] = {_Float16(_s[0]), _Float16(_s[1]), _Float16(_s[2]), _Float16(_s[3])};\n";
        }
        body_ << indent_ << "    }\n";
      }
      std::string fa_e = reg_lhs ? "_fa_cur[_ti]" : "_fa[_p][_ti]";
      body_ << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
            << indent_ << "      #pragma unroll\n"
            << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "        " << dst_frag.var << "[_ti][_tj] = " << mfma_fn << "("
            << (use_col_contig ? ("_fb[_p][_tj], " + fa_e) : (fa_e + ", _fb[_p][_tj]"))
            << ", " << dst_frag.var << "[_ti][_tj], 0, 0, 0);\n";
      if (spec_.arch == AmdArch::Gfx942 && wg.tn_w >= 2) {
        int64_t n_ds = reg_lhs ? wg.tn_w : (wg.tm_w + wg.tn_w);
        body_ << indent_ << "    if (_kk + 1 < " << kk_steps << ") __builtin_amdgcn_sched_group_barrier(0x100, " << n_ds << ", 0);\n"
              << indent_ << "    __builtin_amdgcn_sched_group_barrier(0x008, " << (wg.tm_w * wg.tn_w) << ", 0);\n";
      }
      body_ << indent_ << "  }\n";
    } else {
      body_ << indent_ << "  " << (kk_steps >= 4 ? "#pragma unroll 2" : "#pragma unroll") << "\n"
            << indent_ << "  for (int32_t _kk = 0; _kk < " << kk_steps << "; ++_kk) {\n"
            << indent_ << "    const int32_t _ko = _kk * 16 + _lgrp * 4;\n"
            << indent_ << "    if (_kc + _kk * 16 < " << eff_k_end << ") {\n"
            << indent_ << "    " << vec_t << " _fa[" << wg.tm_w << "], _fb[" << wg.tn_w << "];\n";
      if (reg_lhs) {
        std::string kt_e = need_k_loop ? "(_kc / 16 + _kk)" : "_kk";
        body_ << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "      const f32x4 _s = " << lhs_reg_frag.var << "[_ti][" << kt_e << "];\n";
        if (is_bf16) {
          body_ << indent_ << "      _fa[_ti] = {static_cast<short>(f32_to_bf16(_s[0])), static_cast<short>(f32_to_bf16(_s[1])), static_cast<short>(f32_to_bf16(_s[2])), static_cast<short>(f32_to_bf16(_s[3]))};\n";
        } else {
          body_ << indent_ << "      _fa[_ti] = {_Float16(_s[0]), _Float16(_s[1]), _Float16(_s[2]), _Float16(_s[3])};\n";
        }
        body_ << indent_ << "    }\n";
      } else {
        body_ << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "      _fa[_ti] = *reinterpret_cast<const " << vec_t << "*>(&_sa[((_wm * " << wg.tm_w << " + _ti) * 16 + _lrc) * " << a_lds_ld << " + " << a_k_expr << "]);\n";
      }
      body_ << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "      _fb[_tj] = *reinterpret_cast<const " << vec_t << "*>(&_sb[((_wn * " << wg.tn_w << " + _tj) * 16 + _lrc) * " << k_ld << " + _ko]);\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
            << indent_ << "      #pragma unroll\n"
            << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
            << indent_ << "        " << dst_frag.var << "[_ti][_tj] = " << mfma_fn << "("
            << (use_col_contig ? "_fb[_tj], _fa[_ti]" : "_fa[_ti], _fb[_tj]")
            << ", " << dst_frag.var << "[_ti][_tj], 0, 0, 0);\n"
            << indent_ << "    }\n"
            << indent_ << "  }\n";
    }
    body_ << indent_ << "}\n";
    just_synced_ = false;
    emit_barrier();
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";

    ValRepr res_vr;
    res_vr.kind = ValRepr::Frag;
    res_vr.frag = dst_frag;
    res_vr.elem_ty = d_rt.getElementType();
    res_vr.shape.assign(d_rt.getShape().begin(), d_rt.getShape().end());
    val_map_[dotOp.getResult()] = res_vr;
    return true;
  }

  bool emit_reduce_op(thl::ReduceOp red) {
    auto in_rt = mlir::dyn_cast<RankedTensorType>(red.getInput().getType());
    if (!in_rt) return false;
    std::string kind = red.getKind().str();
    Type rty = red.getResult().getType();
    auto comb = [&](const std::string &a, const std::string &b) -> std::string {
      if (kind == "max") return "fmaxf(" + a + ", " + b + ")";
      if (kind == "min") return "fminf(" + a + ", " + b + ")";
      if (kind == "prod") return "(" + a + " * " + b + ")";
      return "(" + a + " + " + b + ")";
    };
    std::string init_v = (kind == "max") ? "-3.402823466e+38f"
                       : ((kind == "min") ? "3.402823466e+38f"
                       : ((kind == "prod") ? "1.0f" : "0.0f"));

    auto in_it = val_map_.find(red.getInput());
    if (in_rt.getRank() == 2 && mlir::isa<RankedTensorType>(rty) && red.getAxis() == 1 &&
        in_it != val_map_.end() && in_it->second.kind == ValRepr::Frag &&
        in_it->second.frag.layout == FragLayout::ColContig &&
        in_it->second.frag.grid.wn_cnt == 1 &&
        row_frag_vals_.contains(red.getResult())) {
      const FragDesc &f = in_it->second.frag;
      const int64_t C = in_rt.getDimSize(1);
      auto out_rt = mlir::cast<RankedTensorType>(rty);
      RowFragDesc rf;
      rf.var = fresh("rfrag_");
      rf.grid = f.grid;
      rf.rows = f.rows;
      body_ << indent_ << "float " << rf.var << "[" << f.grid.tm_w << "];\n"
            << indent_ << "#pragma unroll\n"
            << indent_ << "for (int _ti = 0; _ti < " << f.grid.tm_w << "; ++_ti) {\n"
            << indent_ << "  float _racc = " << init_v << ";\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _tj = 0; _tj < " << f.grid.tn_w << "; ++_tj) {\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _k = 0; _k < 4; ++_k) {\n";
      if ((C % 16) != 0) {
        body_ << indent_ << "      const int32_t _c = _tj * 16 + _lgrp * 4 + _k;\n"
              << indent_ << "      if (_c < " << C << ") _racc = " << comb("_racc", f.var + "[_ti][_tj][_k]") << ";\n";
      } else {
        body_ << indent_ << "      _racc = " << comb("_racc", f.var + "[_ti][_tj][_k]") << ";\n";
      }
      body_ << indent_ << "    }\n"
            << indent_ << "  }\n"
            << indent_ << "  { float _ov1 = __shfl_xor(_racc, 16, 64); _racc = " << comb("_racc", "_ov1") << "; }\n"
            << indent_ << "  { float _ov2 = __shfl_xor(_racc, 32, 64); _racc = " << comb("_racc", "_ov2") << "; }\n"
            << indent_ << "  " << rf.var << "[_ti] = _racc;\n"
            << indent_ << "}\n";
      ValRepr vr;
      vr.kind = ValRepr::RowFrag;
      vr.row_frag = rf;
      vr.elem_ty = out_rt.getElementType();
      vr.shape.assign(out_rt.getShape().begin(), out_rt.getShape().end());
      val_map_[red.getResult()] = vr;
      return true;
    }

    LdsSlot in_slot;
    bool use_inline_eval = false;
    if (in_it != val_map_.end() && in_it->second.kind == ValRepr::Lds) {
      in_slot = in_it->second.lds;
    } else if (inline_vals_.contains(red.getInput()) && flush_frag_deps(red.getInput())) {
      auto in_it2 = val_map_.find(red.getInput());
      if (in_it2 != val_map_.end() && in_it2->second.kind == ValRepr::Lds) {
        in_slot = in_it2->second.lds;
      } else {
        use_inline_eval = true;
      }
    } else if (!materialize_to_lds(red.getInput(), in_slot)) {
      error_ = "Failed to materialize ReduceOp input";
      return false;
    }

    if (in_rt.getRank() == 2 && mlir::isa<RankedTensorType>(rty) && red.getAxis() == 1) {
      const int64_t R = in_rt.getDimSize(0), C = in_rt.getDimSize(1);
      auto out_rt = mlir::cast<RankedTensorType>(rty);
      LdsSlot out_slot = alloc_lds(out_rt.getShape(), out_rt.getElementType());
      just_synced_ = false;
      int64_t sub_w = 8;
      while (sub_w < C && sub_w < kWaveSize) sub_w *= 2;
      sub_w = std::min(sub_w, kWaveSize);
      const int64_t n_sub = block_threads_ / sub_w;
      const int64_t r_iters = (R + n_sub - 1) / n_sub;
      std::string out_ct = lds_storage_ctype(out_rt.getElementType());
      std::string optr = "reinterpret_cast<" + out_ct + "*>(_lds_pool + " + std::to_string(out_slot.offset) + ")";
      std::string elem_expr;
      if (use_inline_eval) {
        bool ok = true;
        elem_expr = eval_elem(red.getInput(), "_r", "_c", ok);
        if (!ok) return false;
      } else {
        elem_expr = lds_read_elem(in_slot, "_r", "_c");
      }
      body_ << indent_ << "{\n"
            << indent_ << "  const int32_t _sw_id = _tid / " << sub_w << ", _sw_lane = _tid & " << (sub_w - 1) << ";\n"
            << indent_ << "  float _red_out[" << r_iters << "];\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int32_t _u = 0; _u < " << r_iters << "; ++_u) {\n"
            << indent_ << "    const int32_t _r = _u * " << n_sub << " + _sw_id;\n"
            << indent_ << "    float _acc = " << init_v << ";\n"
            << indent_ << "    if (_r < " << R << ") {\n"
            << indent_ << "      for (int32_t _c = _sw_lane; _c < " << C << "; _c += " << sub_w << ") {\n"
            << indent_ << "        float _v = static_cast<float>(" << elem_expr << ");\n"
            << indent_ << "        _acc = " << comb("_acc", "_v") << ";\n"
            << indent_ << "      }\n"
            << indent_ << "    }\n"
            << indent_ << "    for (int32_t _off = " << (sub_w / 2) << "; _off >= 1; _off >>= 1) {\n"
            << indent_ << "      float _ov = __shfl_xor(_acc, _off, " << sub_w << ");\n"
            << indent_ << "      _acc = " << comb("_acc", "_ov") << ";\n"
            << indent_ << "    }\n"
            << indent_ << "    _red_out[_u] = _acc;\n"
            << indent_ << "  }\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int32_t _u = 0; _u < " << r_iters << "; ++_u) {\n"
            << indent_ << "    const int32_t _r = _u * " << n_sub << " + _sw_id;\n"
            << indent_ << "    if (_sw_lane == 0 && _r < " << R << ") " << optr << "[_r] = "
            << st_cast("_red_out[_u]", Float32Type::get(entry_.getContext()), MemRefType::get({1}, out_rt.getElementType())) << ";\n"
            << indent_ << "  }\n"
            << indent_ << "}\n";
      emit_barrier();
      ValRepr vr;
      vr.kind = ValRepr::Lds;
      vr.lds = out_slot;
      vr.elem_ty = out_rt.getElementType();
      vr.shape.assign(out_rt.getShape().begin(), out_rt.getShape().end());
      val_map_[red.getResult()] = vr;
      return true;
    }

    error_ = "Unsupported ReduceOp rank/axis in HipTilePipelineTranslator";
    return false;
  }

  bool emit_store_op(thl::StoreOp st) {
    Type pty;
    std::string ptr = resolve_ptr(st.getBase(), &pty);
    Value v = st.getValue();
    Value off = st.getOffset();
    Value mask = st.getMask();

    // Scalar store.
    auto vrt = mlir::dyn_cast<RankedTensorType>(v.getType());
    if (!vrt) {
      bool ok = true;
      std::string o_e = eval_elem(off, "0", "0", ok);
      std::string v_e = eval_elem(v, "0", "0", ok);
      std::string m_e = mask ? eval_elem(mask, "0", "0", ok) : "true";
      if (!ok) return false;
      body_ << indent_ << "if (_tid == 0 && (" << m_e << ")) " << ptr << "[static_cast<int64_t>(" << o_e << ")] = "
            << st_cast(v_e, v.getType(), pty) << ";\n";
      return true;
    }

    // 1D cooperative store.
    if (vrt.getRank() == 1) {
      int64_t len = vrt.getDimSize(0);
      bool ok = true;
      if (auto vit = val_map_.find(v); vit != val_map_.end() && vit->second.kind == ValRepr::RowFrag) {
        const RowFragDesc &rf = vit->second.row_frag;
        body_ << indent_ << "if (_w < " << rf.grid.wm_cnt << " && _lgrp == 0) {\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << rf.grid.tm_w << "; ++_ti) {\n"
              << indent_ << "    const int32_t _r = (_w * " << rf.grid.tm_w << " + _ti) * 16 + _lrc;\n";
        std::string m_e = mask ? eval_elem(mask, "_r", "0", ok) : "true";
        std::string o_e = eval_elem(off, "_r", "0", ok);
        if (!ok) return false;
        body_ << indent_ << "    if (_r < " << len << " && (" << m_e << ")) " << ptr << "[static_cast<int64_t>(" << o_e << ")] = "
              << st_cast(rf.var + "[_ti]", Float32Type::get(entry_.getContext()), pty) << ";\n"
              << indent_ << "  }\n"
              << indent_ << "}\n";
        return true;
      }
      body_ << indent_ << "for (int32_t _r = _tid; _r < " << len << "; _r += " << block_threads_ << ") {\n";
      std::string m_e = mask ? eval_elem(mask, "_r", "0", ok) : "true";
      std::string o_e = eval_elem(off, "_r", "0", ok);
      std::string v_e = eval_elem(v, "_r", "0", ok);
      if (!ok) return false;
      body_ << indent_ << "  if (" << m_e << ") " << ptr << "[static_cast<int64_t>(" << o_e << ")] = "
            << st_cast(v_e, vrt.getElementType(), pty) << ";\n"
            << indent_ << "}\n";
      return true;
    }

    // Check if `v` (peeling TruncF / ExtF / MulF(Frag, row_bcast)) is a FragTile.
    Value frag_cand = v;
    while (frag_cand) {
      if (auto tr = frag_cand.getDefiningOp<arith::TruncFOp>()) frag_cand = tr.getOperand();
      else if (auto ex = frag_cand.getDefiningOp<arith::ExtFOp>()) frag_cand = ex.getOperand();
      else break;
    }
    const bool cand_is_frag = frag_cand && val_map_.count(frag_cand) && val_map_[frag_cand].kind == ValRepr::Frag;
    Value scaled_fv, scale_1d;
    bool has_row_scale = !cand_is_frag && match_frag_row_scale(frag_cand, scaled_fv, scale_1d);
    Value bias_fv, bias_1d;
    bool has_row_bias = !cand_is_frag && !has_row_scale && match_frag_row_bias(frag_cand, bias_fv, bias_1d);
    Value final_fv = has_row_scale ? scaled_fv : (has_row_bias ? bias_fv : frag_cand);
    auto fit = val_map_.find(final_fv);
    if (fit != val_map_.end() && fit->second.kind == ValRepr::Frag) {
      const FragDesc &f = fit->second.frag;
      bool row1d_in_reg = false;
      RowFragDesc row1d_rf;
      LdsSlot alpha_slot;
      bool ok = true;
      if (has_row_scale || has_row_bias) {
        Value vec1d = has_row_scale ? scale_1d : bias_1d;
        auto rfit = val_map_.find(vec1d);
        if (rfit != val_map_.end() && rfit->second.kind == ValRepr::RowFrag &&
            f.layout == FragLayout::ColContig && f.grid.wn_cnt == 1 &&
            rfit->second.row_frag.grid.wm_cnt == f.grid.wm_cnt &&
            rfit->second.row_frag.grid.tm_w == f.grid.tm_w) {
          row1d_in_reg = true;
          row1d_rf = rfit->second.row_frag;
        } else {
          alpha_slot = materialize_1d_to_lds(vec1d, f.rows, ok);
          if (!ok) return false;
        }
      }
      ScalarDType pdt = to_scalar_dtype(pty);
      const bool row_mask_only = (!mask || is_2d_axis_indep(mask, 1));
      const bool can_vec8_epi =
          (spec_.arch == AmdArch::Gfx942) && !has_row_scale && !has_row_bias && row_mask_only &&
          (pdt == ScalarDType::F16 || pdt == ScalarDType::BF16) &&
          f.rows == f.grid.mp && f.cols == f.grid.np &&
          (f.cols % 8 == 0) && (((f.rows * f.cols) % (block_threads_ * 8)) == 0) &&
          (pool_top_ + static_cast<uint32_t>(f.rows * f.cols * 2) <= kLdsPrefCap) &&
          is_2d_axis_linear_stride(off, 1) && is_2d_axis_linear_stride(off, 0);
      if (can_vec8_epi) {
        std::string c_off0 = eval_elem(off, "0", "0", ok);
        std::string c_roff1 = eval_elem(off, "1", "0", ok);
        std::string c_koff1 = eval_elem(off, "0", "1", ok);
        std::string c_rmask = mask ? eval_elem(mask, "_r", "0", ok) : "true";
        if (!ok) return false;
        const uint32_t epi_off = pool_top_;
        const uint32_t epi_bytes = static_cast<uint32_t>(f.rows * f.cols * 2);
        max_lds_bytes_ = std::max(max_lds_bytes_, epi_off + epi_bytes);
        const int64_t n_vec = (f.rows * f.cols) / (block_threads_ * 8);
        const int64_t vcols = f.cols / 8;
        const int64_t active_w = f.grid.wm_cnt * f.grid.wn_cnt;
        const std::string ect = (pdt == ScalarDType::BF16) ? "uint16_t" : "_Float16";
        std::string co0_v = fresh("co0_"), crst_v = fresh("crst_"), ckst_v = fresh("ckst_"), cvok_v = fresh("cvok_");
        body_ << indent_ << "const int64_t " << co0_v << " = static_cast<int64_t>(" << c_off0 << ");\n"
              << indent_ << "const int64_t " << crst_v << " = static_cast<int64_t>(" << c_roff1 << ") - " << co0_v << ";\n"
              << indent_ << "const int64_t " << ckst_v << " = static_cast<int64_t>(" << c_koff1 << ") - " << co0_v << ";\n"
              << indent_ << "const bool " << cvok_v << " = __builtin_amdgcn_readfirstlane(static_cast<int>("
              << "(" << ckst_v << " == 1) && ((" << crst_v << " & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << ptr << " + " << co0_v << ") & 15) == 0)));\n"
              << indent_ << "if (" << cvok_v << ") {\n";
        if (!just_synced_ || sync_pending_) {
          indent_ += "  ";
          emit_barrier();
          indent_.resize(indent_.size() - 2);
        }
        just_synced_ = false;
        body_ << indent_ << "  " << ect << "* const _cepi = reinterpret_cast<" << ect << "*>(_lds_pool + " << epi_off << "u);\n"
              << indent_ << "  if (_w < " << active_w << ") {\n"
              << indent_ << "    const int32_t _wm = _w / " << f.grid.wn_cnt << ", _wn = _w % " << f.grid.wn_cnt << ";\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << f.grid.tm_w << "; ++_ti)\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << f.grid.tn_w << "; ++_tj) {\n"
              << indent_ << "        #pragma unroll\n"
              << indent_ << "        for (int _k = 0; _k < 4; ++_k) {\n"
              << indent_ << "          const int32_t _row = " << frag_row_expr(f, "_wm", "_ti") << ";\n"
              << indent_ << "          const int32_t _col = " << frag_col_expr(f, "_wn", "_tj") << ";\n"
              << indent_ << "          _cepi[_row * " << f.cols << " + _col] = "
              << st_cast(f.var + "[_ti][_tj][_k]", Float32Type::get(entry_.getContext()), pty) << ";\n"
              << indent_ << "        }\n"
              << indent_ << "      }\n"
              << indent_ << "  }\n"
              << indent_ << "  __syncthreads();\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _u = 0; _u < " << n_vec << "; ++_u) {\n"
              << indent_ << "    const int32_t _vg = " << (block_threads_) << " * _u + _tid;\n"
              << indent_ << "    const int32_t _r = _vg / " << vcols << ", _c = (_vg % " << vcols << ") * 8;\n";
        if (mask) body_ << indent_ << "    if (" << c_rmask << ") {\n  ";
        body_ << indent_ << "    *reinterpret_cast<uint4*>(reinterpret_cast<" << ect << "*>(" << ptr << ") + " << co0_v
              << " + static_cast<int64_t>(_r) * " << crst_v << " + _c) = *reinterpret_cast<const uint4*>(&_cepi[_r * " << f.cols << " + _c]);\n";
        if (mask) body_ << indent_ << "    }\n";
        body_ << indent_ << "  }\n"
              << indent_ << "} else {\n";
        indent_ += "  ";
      }
      const int64_t active_w = f.grid.wm_cnt * f.grid.wn_cnt;
      body_ << indent_ << "if (_w < " << active_w << ") {\n"
            << indent_ << "  const int32_t _wm = _w / " << f.grid.wn_cnt << ", _wn = _w % " << f.grid.wn_cnt << ";\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _ti = 0; _ti < " << f.grid.tm_w << "; ++_ti) {\n"
            << indent_ << "    #pragma unroll\n"
            << indent_ << "    for (int _tj = 0; _tj < " << f.grid.tn_w << "; ++_tj) {\n"
            << indent_ << "      #pragma unroll\n"
            << indent_ << "      for (int _k = 0; _k < 4; ++_k) {\n"
            << indent_ << "        const int32_t _row = " << frag_row_expr(f, "_wm", "_ti") << ";\n"
            << indent_ << "        const int32_t _col = " << frag_col_expr(f, "_wn", "_tj") << ";\n";
      std::string m_e = mask ? eval_elem(mask, "_row", "_col", ok) : "true";
      std::string o_e = eval_elem(off, "_row", "_col", ok);
      if (!ok) return false;
      std::string r_val = f.var + "[_ti][_tj][_k]";
      if (has_row_scale) {
        r_val = row1d_in_reg ? ("(" + r_val + " * " + row1d_rf.var + "[_ti])")
                             : ("(" + r_val + " * static_cast<float>(" + lds_read_elem(alpha_slot, "_row", "0") + "))");
      } else if (has_row_bias) {
        r_val = row1d_in_reg ? ("(" + r_val + " + " + row1d_rf.var + "[_ti])")
                             : ("(" + r_val + " + static_cast<float>(" + lds_read_elem(alpha_slot, "_row", "0") + "))");
      }
      body_ << indent_ << "        if (_row < " << f.rows << " && _col < " << f.cols << " && (" << m_e << ")) "
            << ptr << "[static_cast<int64_t>(" << o_e << ")] = "
            << st_cast(r_val, Float32Type::get(entry_.getContext()), pty) << ";\n"
            << indent_ << "      }\n"
            << indent_ << "    }\n"
            << indent_ << "  }\n"
            << indent_ << "}\n";
      if (can_vec8_epi) {
        indent_.resize(indent_.size() - 2);
        body_ << indent_ << "}\n";
      }
      return true;
    }

    // General 2D cooperative store (constant / inline / LDS).
    if (!flush_frag_deps(v)) return false;
    int64_t R = vrt.getDimSize(0), C = vrt.getDimSize(1);
    bool ok = true;
    body_ << indent_ << "for (int32_t _idx = _tid; _idx < " << (R * C) << "; _idx += " << block_threads_ << ") {\n"
          << indent_ << "  const int32_t _r = _idx / " << C << ", _c = _idx % " << C << ";\n";
    std::string m_e = mask ? eval_elem(mask, "_r", "_c", ok) : "true";
    std::string o_e = eval_elem(off, "_r", "_c", ok);
    std::string v_e = eval_elem(v, "_r", "_c", ok);
    if (!ok) return false;
    body_ << indent_ << "  if (" << m_e << ") " << ptr << "[static_cast<int64_t>(" << o_e << ")] = "
          << st_cast(v_e, vrt.getElementType(), pty) << ";\n"
          << indent_ << "}\n";
    return true;
  }

  // Decide whether a 2D LoadOp should be kept lazy (`0 B` persistent LDS) or cached in LDS.
  bool should_keep_load_lazy(thl::LoadOp ld) const {
    auto rt = mlir::dyn_cast<RankedTensorType>(ld.getResult().getType());
    if (!rt || rt.getRank() != 2) return false;
    // Check if ALL free tensor inputs in offset/mask/other are either inline or already in LDS.
    // Even if offset depends on an LdsSlot (like 1D phys_page), that LdsSlot stays alive for
    // the enclosing loop iteration when we avoid freeing 1D slots referenced by LazyLoad2D.
    if (loop_depth_ > 0) return true;
    int64_t elems = rt.getDimSize(0) * rt.getDimSize(1);
    uint32_t need = align16(static_cast<uint32_t>(elems) * static_cast<uint32_t>(elem_bytes_of(rt.getElementType())));
    // Keep pre-loop `Q` cached in LDS if it fits comfortably inside kLdsCacheBudget; otherwise stream cleanly from L2.
    return (pool_top_ + need > kLdsCacheBudget);
  }

  bool try_emit_gemm_kloop_fast(scf::ForOp fop) {
    if (fop.getInitArgs().size() != 1 || fop.getNumResults() != 1) return false;
    Value init_v = fop.getInitArgs()[0];
    Value acc_arg = fop.getRegionIterArgs()[0];
    auto acc_rt = mlir::dyn_cast<RankedTensorType>(acc_arg.getType());
    if (!acc_rt || acc_rt.getRank() != 2 || !is_zero_const_tensor(init_v)) return false;

    const int64_t BM = acc_rt.getDimSize(0), BN = acc_rt.getDimSize(1);
    if (BM < 16 || BN < 16 || (BM % 16) != 0 || (BN % 16) != 0) return false;

    Block &fblk = fop.getRegion().front();
    auto yld = mlir::dyn_cast<scf::YieldOp>(fblk.getTerminator());
    if (!yld || yld.getNumOperands() != 1) return false;

    thl::DotOp dop;
    for (Operation &op : fblk.without_terminator()) {
      if (mlir::isa<scf::ForOp, scf::IfOp, thl::ReduceOp, thl::StoreOp, thl::AtomicAddOp>(op))
        return false;
      if (auto d = mlir::dyn_cast<thl::DotOp>(op)) {
        if (dop) return false;
        dop = d;
      }
    }
    if (!dop) return false;

    Value yv = yld.getOperand(0);
    bool yld_ok = (dop.getAcc() == acc_arg && yv == dop.getResult());
    if (!yld_ok && !dop.getAcc()) {
      if (auto addf = yv.getDefiningOp<arith::AddFOp>()) {
        yld_ok = ((addf.getLhs() == acc_arg && addf.getRhs() == dop.getResult()) ||
                  (addf.getRhs() == acc_arg && addf.getLhs() == dop.getResult()));
      }
    }
    if (!yld_ok) return false;

    auto a_rt = mlir::dyn_cast<RankedTensorType>(dop.getLhs().getType());
    auto b_rt = mlir::dyn_cast<RankedTensorType>(dop.getRhs().getType());
    if (!a_rt || !b_rt || a_rt.getRank() != 2 || b_rt.getRank() != 2) return false;
    Type et = a_rt.getElementType();
    if (b_rt.getElementType() != et) return false;
    if (!et.isF16() && !et.isBF16() && !et.isF32()) return false;

    const int64_t BK = a_rt.getDimSize(1);
    const bool is_f32 = et.isF32();
    const bool is_bf16 = et.isBF16();
    const int64_t ebytes = is_f32 ? 4 : 2;
    const int64_t mfma_k = is_f32 ? 4 : 16;
    if (a_rt.getDimSize(0) != BM || b_rt.getDimSize(0) != BK || b_rt.getDimSize(1) != BN) return false;
    if (BK < mfma_k || (BK % mfma_k) != 0 || (BK % 4) != 0) return false;
    if (((BM * BK) % (block_threads_ * 4)) != 0 || ((BN * BK) % (block_threads_ * 4)) != 0) return false;

    auto peel_src = [](Value v, int &swaps) -> thl::LoadOp {
      swaps = 0;
      while (v) {
        if (auto pm = v.getDefiningOp<thl::PermuteOp>()) {
          auto dims = pm.getDims();
          if (dims.size() != 2 || dims[0] != 1 || dims[1] != 0) return thl::LoadOp();
          swaps ^= 1;
          v = pm.getInput();
          continue;
        }
        if (auto tr = v.getDefiningOp<arith::TruncFOp>()) { v = tr.getOperand(); continue; }
        if (auto ex = v.getDefiningOp<arith::ExtFOp>()) { v = ex.getOperand(); continue; }
        break;
      }
      return v ? v.getDefiningOp<thl::LoadOp>() : thl::LoadOp();
    };
    int a_swaps = 0, b_swaps = 0;
    thl::LoadOp ld_a = peel_src(dop.getLhs(), a_swaps);
    thl::LoadOp ld_b = peel_src(dop.getRhs(), b_swaps);
    if (!ld_a || !ld_b || a_swaps != 0) return false;

    Type a_pty, b_pty;
    std::string a_ptr = resolve_ptr(ld_a.getBase(), &a_pty);
    std::string b_ptr = resolve_ptr(ld_b.getBase(), &b_pty);
    if (to_scalar_dtype(a_pty) != to_scalar_dtype(et) || to_scalar_dtype(b_pty) != to_scalar_dtype(et))
      return false;

    const int a_k_axis = 1;
    const int b_k_axis = (b_swaps == 1) ? 1 : 0;
    if (!is_2d_axis_linear_stride(ld_a.getOffset(), a_k_axis)) return false;
    if (!is_2d_axis_linear_stride(ld_b.getOffset(), b_k_axis)) return false;
    if (ld_a.getOther() && !is_zero_const_tensor(ld_a.getOther())) return false;
    if (ld_b.getOther() && !is_zero_const_tensor(ld_b.getOther())) return false;

    llvm::DenseSet<Value> iv_dep;
    iv_dep.insert(fop.getInductionVar());
    for (Operation &op : fblk.without_terminator()) {
      if (mlir::isa<thl::DotOp, arith::AddFOp>(op)) continue;
      bool dep = false;
      for (Value ov : op.getOperands()) if (iv_dep.count(ov)) { dep = true; break; }
      if (dep) for (Value rv : op.getResults()) iv_dep.insert(rv);
    }

    auto parse_mask = [&](thl::LoadOp ld, int k_axis, SmallVectorImpl<Value> &row_preds, Value &k_lim) -> bool {
      if (!ld.getMask()) return true;
      SmallVector<Value, 4> wl{ld.getMask()};
      while (!wl.empty()) {
        Value cur = wl.pop_back_val();
        if (auto andi = cur.getDefiningOp<arith::AndIOp>()) {
          wl.push_back(andi.getLhs());
          wl.push_back(andi.getRhs());
          continue;
        }
        if (auto bc = cur.getDefiningOp<thl::BroadcastOp>()) {
          wl.push_back(bc.getInput());
          continue;
        }
        if (!iv_dep.count(cur)) {
          if (auto cmp = cur.getDefiningOp<arith::CmpIOp>()) {
            if (auto ed = cmp.getLhs().getDefiningOp<thl::ExpandDimsOp>()) {
              int varying = (ed.getAxis() == 0) ? 1 : 0;
              if (varying == k_axis) return false;
            }
          }
          row_preds.push_back(cur);
          continue;
        }
        auto cmp = cur.getDefiningOp<arith::CmpIOp>();
        if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt) return false;
        if (!is_2d_axis_unit_stride(cmp.getLhs(), k_axis)) {
          if (auto ed = cmp.getLhs().getDefiningOp<thl::ExpandDimsOp>()) {
            int varying = (ed.getAxis() == 0) ? 1 : 0;
            if (varying != k_axis) return false;
          } else return false;
        }
        Value rhs = cmp.getRhs();
        if (auto sp = rhs.getDefiningOp<thl::SplatOp>()) rhs = sp.getInput();
        if (iv_dep.count(rhs)) return false;
        if (k_lim && k_lim != rhs) return false;
        k_lim = rhs;
      }
      return true;
    };

    SmallVector<Value, 4> a_row_preds, b_row_preds;
    Value a_klim, b_klim;
    if (!parse_mask(ld_a, a_k_axis, a_row_preds, a_klim)) return false;
    if (!parse_mask(ld_b, b_k_axis, b_row_preds, b_klim)) return false;

    auto extract_const_i64 = [](Value v) -> std::optional<int64_t> {
      if (auto c = v.getDefiningOp<arith::ConstantIndexOp>()) return c.value();
      if (auto ic = v.getDefiningOp<arith::IndexCastOp>()) v = ic.getIn();
      if (auto ex = v.getDefiningOp<arith::ExtSIOp>()) v = ex.getIn();
      if (auto ac = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto ia = mlir::dyn_cast<IntegerAttr>(ac.getValue())) return ia.getInt();
      }
      return std::nullopt;
    };
    auto stp_val = extract_const_i64(fop.getStep());
    if (!stp_val || *stp_val != BK) return false;

    const bool use_vec8 = (spec_.arch == AmdArch::Gfx942) && !is_f32 && ((BK % 8) == 0) &&
                          (((BM * BK) % (block_threads_ * 8)) == 0) &&
                          (((BN * BK) % (block_threads_ * 8)) == 0);
    const int64_t vec_e = use_vec8 ? 8 : 4;
    const bool use_xor_swz = use_vec8 && (BK == 32 || BK == 64);
    const int64_t swz_mask = (BK == 64) ? 7 : 3;
    const int64_t k_pad = use_xor_swz ? 0 : (use_vec8 ? 8 : 4);
    const int64_t k_ld = BK + k_pad;
    const uint32_t stage_a_bytes = align16(static_cast<uint32_t>(BM * k_ld * ebytes));
    const uint32_t stage_b_bytes = align16(static_cast<uint32_t>(BN * k_ld * ebytes));
    const uint32_t single_bytes = stage_a_bytes + stage_b_bytes;
    const uint32_t stage_cap = (spec_.arch == AmdArch::Gfx942) ? kLdsHardCap : kLdsPrefCap;
    const bool two_stage = (pool_top_ + 2u * single_bytes <= stage_cap);
    const bool one_stage_vgpr_pp = !two_stage && use_vec8 && (pool_top_ + single_bytes <= stage_cap);
    if (!two_stage && !one_stage_vgpr_pp) return false;

    auto saved_env = val_map_;
    auto rollback_env = [&]() { val_map_ = std::move(saved_env); return false; };
    {
      ValRepr zv;
      zv.kind = ValRepr::Scalar;
      zv.elem_ty = fop.getInductionVar().getType();
      zv.scalar_expr = "0";
      val_map_[fop.getInductionVar()] = zv;
      for (Operation &op : fblk.without_terminator()) {
        if (op.getNumResults() == 1 && !mlir::isa<RankedTensorType>(op.getResult(0).getType()) &&
            iv_dep.count(op.getResult(0))) {
          ValRepr sv;
          sv.kind = ValRepr::Scalar;
          sv.elem_ty = op.getResult(0).getType();
          sv.scalar_expr = "0";
          val_map_[op.getResult(0)] = sv;
        }
      }
    }

    bool ok = true;
    std::string lb_e = eval_elem(fop.getLowerBound(), "0", "0", ok);
    std::string ub_e = eval_elem(fop.getUpperBound(), "0", "0", ok);
    if (!ok) return rollback_env();

    std::string a_off0 = eval_elem(ld_a.getOffset(), "0", "0", ok);
    std::string a_off1 = eval_elem(ld_a.getOffset(), "1", "0", ok);
    std::string a_koff1 = eval_elem(ld_a.getOffset(), "0", "1", ok);
    std::string b_off0 = eval_elem(ld_b.getOffset(), "0", "0", ok);
    std::string b_off1 = eval_elem(ld_b.getOffset(), (b_swaps == 1 ? "1" : "0"), (b_swaps == 1 ? "0" : "1"), ok);
    std::string b_koff1 = eval_elem(ld_b.getOffset(), (b_swaps == 1 ? "0" : "1"), (b_swaps == 1 ? "1" : "0"), ok);
    if (!ok) return rollback_env();

    const int64_t n_a_vec = (BM * BK) / (block_threads_ * vec_e);
    const int64_t n_b_vec = (BN * BK) / (block_threads_ * vec_e);
    const int64_t a_vcols = BK / vec_e;
    const int64_t b_vcols = BK / vec_e;
    const int64_t a_rstep = block_threads_ / a_vcols;
    const int64_t b_rstep = block_threads_ / b_vcols;
    const bool uni_a = ((block_threads_ % a_vcols) == 0) && (!use_xor_swz || ((a_rstep & swz_mask) == 0));
    const bool uni_b = ((block_threads_ % b_vcols) == 0) && (!use_xor_swz || ((b_rstep & swz_mask) == 0));

    auto eval_preds = [&](const SmallVector<Value, 4> &preds, const std::string &r_sym, bool is_b) -> std::string {
      if (preds.empty()) return "true";
      std::string out = "true";
      for (Value pv : preds) {
        std::string pe = eval_elem(pv, (!is_b || b_swaps == 1) ? r_sym : "0", (!is_b || b_swaps == 1) ? "0" : r_sym, ok);
        if (!ok) return "";
        out += " && (" + pe + ")";
      }
      return out;
    };

    std::string ak_lim_e = a_klim ? ("static_cast<int32_t>(" + eval_elem(a_klim, "0", "0", ok) + ")") : ("static_cast<int32_t>(" + ub_e + ")");
    std::string bk_lim_e = b_klim ? ("static_cast<int32_t>(" + eval_elem(b_klim, "0", "0", ok) + ")") : ("static_cast<int32_t>(" + ub_e + ")");
    if (!ok) return rollback_env();

    std::string lb_v = fresh("klb_"), ub_v = fresh("kub_");
    std::string a_off0_v = fresh("ao0_"), a_st_v = fresh("ast_"), a_kst_v = fresh("akst_");
    std::string b_off0_v = fresh("bo0_"), b_st_v = fresh("bst_"), b_kst_v = fresh("bkst_");
    std::string a_vok_v = fresh("avok_"), b_vok_v = fresh("bvok_");
    std::string a_rok_v = fresh("arok_"), a_roff_v = fresh("aroff_"), a_lco_v = fresh("alc_"), a_kco_v = fresh("akc_");
    std::string b_rok_v = fresh("brok_"), b_roff_v = fresh("broff_"), b_lco_v = fresh("blc_"), b_kco_v = fresh("bkc_");

    std::ostringstream pre_ss;
    if (uni_a) {
      std::string a_sc0 = use_xor_swz
          ? ("(((_ac_0 >> 3) ^ (_ar_0 & " + std::to_string(swz_mask) + ")) << 3)")
          : "_ac_0";
      pre_ss << indent_ << "const int32_t _ar_0 = _tid / " << a_vcols << ", _ac_0 = (_tid % " << a_vcols << ") * " << vec_e << ";\n"
             << indent_ << "const int64_t " << a_roff_v << "0 = " << a_off0_v << " + static_cast<int64_t>(_ar_0) * " << a_st_v << ";\n"
             << indent_ << "const int64_t _a_rst = static_cast<int64_t>(" << a_rstep << ") * " << a_st_v << ";\n"
             << indent_ << "const int32_t " << a_lco_v << "0 = _ar_0 * " << k_ld << " + " << a_sc0 << ";\n"
             << indent_ << "const int32_t " << a_kco_v << "0 = _ac_0;\n";
      for (int64_t u = 0; u < n_a_vec; ++u) {
        std::string r_sym = "_ar_" + std::to_string(u);
        if (u > 0) pre_ss << indent_ << "const int32_t " << r_sym << " = _ar_0 + " << (u * a_rstep) << ";\n";
        std::string apred = eval_preds(a_row_preds, r_sym, false);
        if (!ok) return rollback_env();
        pre_ss << indent_ << a_rok_v << "[" << u << "] = (" << apred << ");\n";
      }
    } else {
      for (int64_t u = 0; u < n_a_vec; ++u) {
        std::string r_sym = "_ar_" + std::to_string(u), c_sym = "_ac_" + std::to_string(u);
        std::string apred = eval_preds(a_row_preds, r_sym, false);
        if (!ok) return rollback_env();
        std::string a_sc = use_xor_swz
            ? ("(((" + c_sym + " >> 3) ^ (" + r_sym + " & " + std::to_string(swz_mask) + ")) << 3)")
            : c_sym;
        pre_ss << indent_ << "const int32_t _ag_" << u << " = " << (u * block_threads_) << " + _tid;\n"
               << indent_ << "const int32_t " << r_sym << " = _ag_" << u << " / " << a_vcols << ";\n"
               << indent_ << "const int32_t " << c_sym << " = (_ag_" << u << " % " << a_vcols << ") * " << vec_e << ";\n"
               << indent_ << a_rok_v << "[" << u << "] = (" << apred << ");\n"
               << indent_ << a_roff_v << "[" << u << "] = " << a_off0_v << " + static_cast<int64_t>(" << r_sym << ") * " << a_st_v << ";\n"
               << indent_ << a_lco_v << "[" << u << "] = " << r_sym << " * " << k_ld << " + " << a_sc << ";\n"
               << indent_ << a_kco_v << "[" << u << "] = " << c_sym << ";\n";
      }
    }
    if (uni_b) {
      std::string b_sc0 = use_xor_swz
          ? ("(((_bc_0 >> 3) ^ (_br_0 & " + std::to_string(swz_mask) + ")) << 3)")
          : "_bc_0";
      pre_ss << indent_ << "const int32_t _br_0 = _tid / " << b_vcols << ", _bc_0 = (_tid % " << b_vcols << ") * " << vec_e << ";\n"
             << indent_ << "const int64_t " << b_roff_v << "0 = " << b_off0_v << " + static_cast<int64_t>(_br_0) * " << b_st_v << ";\n"
             << indent_ << "const int64_t _b_rst = static_cast<int64_t>(" << b_rstep << ") * " << b_st_v << ";\n"
             << indent_ << "const int32_t " << b_lco_v << "0 = _br_0 * " << k_ld << " + " << b_sc0 << ";\n"
             << indent_ << "const int32_t " << b_kco_v << "0 = _bc_0;\n";
      for (int64_t u = 0; u < n_b_vec; ++u) {
        std::string r_sym = "_br_" + std::to_string(u);
        if (u > 0) pre_ss << indent_ << "const int32_t " << r_sym << " = _br_0 + " << (u * b_rstep) << ";\n";
        std::string bpred = eval_preds(b_row_preds, r_sym, true);
        if (!ok) return rollback_env();
        pre_ss << indent_ << b_rok_v << "[" << u << "] = (" << bpred << ");\n";
      }
    } else {
      for (int64_t u = 0; u < n_b_vec; ++u) {
        std::string r_sym = "_br_" + std::to_string(u), c_sym = "_bc_" + std::to_string(u);
        std::string bpred = eval_preds(b_row_preds, r_sym, true);
        if (!ok) return rollback_env();
        std::string b_sc = use_xor_swz
            ? ("(((" + c_sym + " >> 3) ^ (" + r_sym + " & " + std::to_string(swz_mask) + ")) << 3)")
            : c_sym;
        pre_ss << indent_ << "const int32_t _bg_" << u << " = " << (u * block_threads_) << " + _tid;\n"
               << indent_ << "const int32_t " << r_sym << " = _bg_" << u << " / " << b_vcols << ";\n"
               << indent_ << "const int32_t " << c_sym << " = (_bg_" << u << " % " << b_vcols << ") * " << vec_e << ";\n"
               << indent_ << b_rok_v << "[" << u << "] = (" << bpred << ");\n"
               << indent_ << b_roff_v << "[" << u << "] = " << b_off0_v << " + static_cast<int64_t>(" << r_sym << ") * " << b_st_v << ";\n"
               << indent_ << b_lco_v << "[" << u << "] = " << r_sym << " * " << k_ld << " + " << b_sc << ";\n"
               << indent_ << b_kco_v << "[" << u << "] = " << c_sym << ";\n";
      }
    }

    // All checks succeeded! Commit LDS and code emission.
    val_map_ = std::move(saved_env);
    if (sync_pending_) emit_barrier();
    just_synced_ = false;

    std::string st_ct = lds_storage_ctype(et);
    std::string v_t = is_f32 ? "float4" : (use_vec8 ? "uint4" : "uint2");
    std::string v_zero = is_f32 ? "make_float4(0.0f, 0.0f, 0.0f, 0.0f)"
                                : (use_vec8 ? "make_uint4(0u, 0u, 0u, 0u)" : "make_uint2(0u, 0u)");
    const int64_t align_mask = (is_f32 || use_vec8) ? 15 : 7;
    const int64_t k_align_mask = vec_e - 1;

    const uint32_t s0_a = pool_top_;
    const uint32_t s0_b = s0_a + stage_a_bytes;
    const uint32_t s1_a = s0_b + stage_b_bytes;
    const uint32_t s1_b = s1_a + stage_a_bytes;
    max_lds_bytes_ = std::max(max_lds_bytes_, two_stage ? (s1_b + stage_b_bytes) : (s0_b + stage_b_bytes));

    const WaveGrid wg = choose_wave_grid(BM, BN, false, num_waves_);
    const int64_t active_w = wg.wm_cnt * wg.wn_cnt;
    FragDesc frag;
    frag.var = fresh("lfrag_");
    frag.grid = wg;
    frag.rows = BM;
    frag.cols = BN;
    frag.is_loop_acc = true;

    body_ << indent_ << "f32x4 " << frag.var << "[" << wg.tm_w << "][" << wg.tn_w << "];\n"
          << indent_ << "#pragma unroll\n"
          << indent_ << "for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
          << indent_ << "  #pragma unroll\n"
          << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) " << frag.var << "[_ti][_tj] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
          << indent_ << "const int32_t " << lb_v << " = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(" << lb_e << ")));\n"
          << indent_ << "const int32_t " << ub_v << " = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(" << ub_e << ")));\n"
          << indent_ << "const int64_t " << a_off0_v << " = static_cast<int64_t>(" << a_off0 << ");\n"
          << indent_ << "const int64_t " << a_st_v << " = static_cast<int64_t>(" << a_off1 << ") - " << a_off0_v << ";\n"
          << indent_ << "const int64_t " << a_kst_v << " = static_cast<int64_t>(" << a_koff1 << ") - " << a_off0_v << ";\n"
          << indent_ << "const int64_t " << b_off0_v << " = static_cast<int64_t>(" << b_off0 << ");\n"
          << indent_ << "const int64_t " << b_st_v << " = static_cast<int64_t>(" << b_off1 << ") - " << b_off0_v << ";\n"
          << indent_ << "const int64_t " << b_kst_v << " = static_cast<int64_t>(" << b_koff1 << ") - " << b_off0_v << ";\n"
          << indent_ << "const bool " << a_vok_v << " = ((reinterpret_cast<uintptr_t>(" << a_ptr << " + " << a_off0_v << ") & " << align_mask << ") == 0) && ((" << a_st_v << " & " << k_align_mask << ") == 0) && ((" << a_kst_v << " == 1)) && ((" << lb_v << " & " << k_align_mask << ") == 0);\n"
          << indent_ << "const bool " << b_vok_v << " = ((reinterpret_cast<uintptr_t>(" << b_ptr << " + " << b_off0_v << ") & " << align_mask << ") == 0) && ((" << b_st_v << " & " << k_align_mask << ") == 0) && ((" << b_kst_v << " == 1)) && ((" << lb_v << " & " << k_align_mask << ") == 0);\n"
          << indent_ << "const int32_t _ak_lim = " << ak_lim_e << ", _bk_lim = " << bk_lim_e << ";\n"
          << indent_ << "bool " << a_rok_v << "[" << n_a_vec << "]; "
          << (uni_a ? "" : ("int64_t " + a_roff_v + "[" + std::to_string(n_a_vec) + "]; int32_t " + a_lco_v + "[" + std::to_string(n_a_vec) + "]; int32_t " + a_kco_v + "[" + std::to_string(n_a_vec) + "];")) << "\n"
          << indent_ << "bool " << b_rok_v << "[" << n_b_vec << "]; "
          << (uni_b ? "" : ("int64_t " + b_roff_v + "[" + std::to_string(n_b_vec) + "]; int32_t " + b_lco_v + "[" + std::to_string(n_b_vec) + "]; int32_t " + b_kco_v + "[" + std::to_string(n_b_vec) + "];")) << "\n"
          << pre_ss.str();

    auto roff_e = [&](bool is_b, const std::string &u_e) -> std::string {
      bool uni = is_b ? uni_b : uni_a;
      const std::string &rv = is_b ? b_roff_v : a_roff_v;
      const char *rst = is_b ? "_b_rst" : "_a_rst";
      return uni ? ("(" + rv + "0 + (" + u_e + ") * " + rst + ")") : (rv + "[" + u_e + "]");
    };
    auto kco_e = [&](bool is_b, const std::string &u_e) -> std::string {
      bool uni = is_b ? uni_b : uni_a;
      const std::string &kv = is_b ? b_kco_v : a_kco_v;
      return uni ? (kv + "0") : (kv + "[" + u_e + "]");
    };
    auto lco_e = [&](bool is_b, const std::string &u_e) -> std::string {
      bool uni = is_b ? uni_b : uni_a;
      const std::string &lv = is_b ? b_lco_v : a_lco_v;
      int64_t rst = is_b ? b_rstep : a_rstep;
      return uni ? ("(" + lv + "0 + (" + u_e + ") * " + std::to_string(rst * k_ld) + ")") : (lv + "[" + u_e + "]");
    };

    const bool can_buf_load = (spec_.arch == AmdArch::Gfx942) && (is_f32 || use_vec8);
    std::string ra_reg = fresh("rav_"), rb_reg = fresh("rbv_");
    body_ << indent_ << "if (" << lb_v << " < " << ub_v << ") {\n";
    indent_ += "  ";
    std::string fast_loop_v = fresh("kfast_");
    std::string buf_ok_v = fresh("kbufok_");
    body_ << indent_ << "const bool " << fast_loop_v << " = __builtin_amdgcn_readfirstlane(static_cast<int>("
          << a_vok_v << " && " << b_vok_v << " && (" << lb_v << " >= 0) && (" << ub_v << " <= _ak_lim) && (" << ub_v << " <= _bk_lim) && (((" << ub_v << " - " << lb_v << ") % " << BK << ") == 0)));\n";
    if (can_buf_load) {
      body_ << indent_ << "const u32x4 _rsrc_a = tenon_make_rsrc(" << a_ptr << ", 0x7FFFFFF0u);\n"
            << indent_ << "const u32x4 _rsrc_b = tenon_make_rsrc(" << b_ptr << ", 0x7FFFFFF0u);\n"
            << indent_ << "const bool " << buf_ok_v << " = __builtin_amdgcn_readfirstlane(static_cast<int>("
            << a_off0_v << " >= 0 && " << a_st_v << " >= 0 && " << b_off0_v << " >= 0 && " << b_st_v << " >= 0 && "
            << "((" << a_off0_v << " + " << BM << " * " << a_st_v << " + " << ub_v << ") * " << ebytes << " < 0x7FFF0000LL) && "
            << "((" << b_off0_v << " + " << BN << " * " << b_st_v << " + " << ub_v << ") * " << ebytes << " < 0x7FFF0000LL)));\n";
    }
    body_ << indent_ << v_t << " " << ra_reg << "[" << n_a_vec << "], " << rb_reg << "[" << n_b_vec << "];\n";

    auto emit_prefetch_pair_fast = [&](const std::string &kbase_e) {
      auto emit_one_fast = [&](bool is_b, const std::string &ptr_s, const std::string &rsrc_s,
                               const std::string &rok_v, const std::string &reg_v, int64_t n_vec) {
        if (can_buf_load) {
          body_ << indent_ << "#pragma unroll\n"
                << indent_ << "for (int _u = 0; _u < " << n_vec << "; ++_u) {\n"
                << indent_ << "  const int32_t _voff = " << rok_v << "[_u] ? static_cast<int32_t>((" << roff_e(is_b, "_u") << " + " << kco_e(is_b, "_u") << ") * " << ebytes << ") : int32_t(0x80000000);\n"
                << indent_ << "  " << reg_v << "[_u] = __builtin_bit_cast(" << v_t << ", tenon_raw_buf_load(" << rsrc_s << ", _voff, static_cast<int32_t>((" << kbase_e << ") * " << ebytes << "), 1));\n"
                << indent_ << "}\n";
        } else {
          body_ << indent_ << "#pragma unroll\n"
                << indent_ << "for (int _u = 0; _u < " << n_vec << "; ++_u) " << reg_v << "[_u] = " << rok_v << "[_u] ? *reinterpret_cast<const " << v_t << "*>(" << ptr_s << " + " << roff_e(is_b, "_u") << " + " << kbase_e << " + " << kco_e(is_b, "_u") << ") : " << v_zero << ";\n";
        }
      };
      if (can_buf_load) {
        body_ << indent_ << "if (" << buf_ok_v << ") {\n";
        indent_ += "  ";
        emit_one_fast(false, a_ptr, "_rsrc_a", a_rok_v, ra_reg, n_a_vec);
        emit_one_fast(true, b_ptr, "_rsrc_b", b_rok_v, rb_reg, n_b_vec);
        indent_.resize(indent_.size() - 2);
        body_ << indent_ << "} else {\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _u = 0; _u < " << n_a_vec << "; ++_u) " << ra_reg << "[_u] = " << a_rok_v << "[_u] ? *reinterpret_cast<const " << v_t << "*>(" << a_ptr << " + " << roff_e(false, "_u") << " + " << kbase_e << " + " << kco_e(false, "_u") << ") : " << v_zero << ";\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _u = 0; _u < " << n_b_vec << "; ++_u) " << rb_reg << "[_u] = " << b_rok_v << "[_u] ? *reinterpret_cast<const " << v_t << "*>(" << b_ptr << " + " << roff_e(true, "_u") << " + " << kbase_e << " + " << kco_e(true, "_u") << ") : " << v_zero << ";\n"
              << indent_ << "}\n";
      } else {
        emit_one_fast(false, a_ptr, "_rsrc_a", a_rok_v, ra_reg, n_a_vec);
        emit_one_fast(true, b_ptr, "_rsrc_b", b_rok_v, rb_reg, n_b_vec);
      }
    };

    auto emit_prefetch_pair_safe = [&](const std::string &kbase_e) {
      auto emit_one = [&](bool is_b, const std::string &vok_v, const std::string &lim_v, const std::string &ptr_s,
                          const std::string &rok_v, const std::string &kst_v, const std::string &reg_v, int64_t n_vec) {
        body_ << indent_ << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << vok_v << " && (" << kbase_e << " >= 0) && (" << kbase_e << " + " << BK << " <= " << lim_v << ")))) {\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _u = 0; _u < " << n_vec << "; ++_u) " << reg_v << "[_u] = " << rok_v << "[_u] ? *reinterpret_cast<const " << v_t << "*>(" << ptr_s << " + " << roff_e(is_b, "_u") << " + " << kbase_e << " + " << kco_e(is_b, "_u") << ") : " << v_zero << ";\n"
              << indent_ << "} else {\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _u = 0; _u < " << n_vec << "; ++_u) {\n"
              << indent_ << "    union { " << v_t << " v; " << st_ct << " e[" << vec_e << "]; } _un;\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _j = 0; _j < " << vec_e << "; ++_j) _un.e[_j] = (" << rok_v << "[_u] && (" << kbase_e << " + " << kco_e(is_b, "_u") << " + _j < " << lim_v << ")) ? static_cast<" << st_ct << ">(" << ptr_s << "[" << roff_e(is_b, "_u") << " + static_cast<int64_t>(" << kbase_e << " + " << kco_e(is_b, "_u") << " + _j) * " << kst_v << "]) : " << zero_lit(et) << ";\n"
              << indent_ << "    " << reg_v << "[_u] = _un.v;\n"
              << indent_ << "  }\n"
              << indent_ << "}\n";
      };
      emit_one(false, a_vok_v, "_ak_lim", a_ptr, a_rok_v, a_kst_v, ra_reg, n_a_vec);
      emit_one(true, b_vok_v, "_bk_lim", b_ptr, b_rok_v, b_kst_v, rb_reg, n_b_vec);
    };

    auto emit_prefetch_pair = [&](const std::string &kbase_e, bool fast_only) {
      if (fast_only) emit_prefetch_pair_fast(kbase_e);
      else emit_prefetch_pair_safe(kbase_e);
    };

    auto emit_lds_store_pair = [&](const std::string &buf_e) {
      std::string sa_p = two_stage
          ? ("reinterpret_cast<" + st_ct + "*>(_lds_pool + ((" + buf_e + ") ? " + std::to_string(s1_a) + "u : " + std::to_string(s0_a) + "u))")
          : ("reinterpret_cast<" + st_ct + "*>(_lds_pool + " + std::to_string(s0_a) + "u)");
      std::string sb_p = two_stage
          ? ("reinterpret_cast<" + st_ct + "*>(_lds_pool + ((" + buf_e + ") ? " + std::to_string(s1_b) + "u : " + std::to_string(s0_b) + "u))")
          : ("reinterpret_cast<" + st_ct + "*>(_lds_pool + " + std::to_string(s0_b) + "u)");
      body_ << indent_ << "{\n"
            << indent_ << "  " << st_ct << "* const _sa_w = " << sa_p << ";\n"
            << indent_ << "  " << st_ct << "* const _sb_w = " << sb_p << ";\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _u = 0; _u < " << n_a_vec << "; ++_u) *reinterpret_cast<" << v_t << "*>(&_sa_w[" << lco_e(false, "_u") << "]) = " << ra_reg << "[_u];\n"
            << indent_ << "  #pragma unroll\n"
            << indent_ << "  for (int _u = 0; _u < " << n_b_vec << "; ++_u) *reinterpret_cast<" << v_t << "*>(&_sb_w[" << lco_e(true, "_u") << "]) = " << rb_reg << "[_u];\n"
            << indent_ << "}\n";
    };

    const int64_t kk_steps = BK / mfma_k;
    const char *mfma_fn = is_f32 ? "__builtin_amdgcn_mfma_f32_16x16x4f32"
                                 : (is_bf16 ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
                                            : "__builtin_amdgcn_mfma_f32_16x16x16f16");
    std::string vec_t = is_f32 ? "float" : (is_bf16 ? "i16x4" : "f16x4");
    const bool use_cdna3_sched = (spec_.arch == AmdArch::Gfx942) && (wg.tm_w * wg.tn_w >= 8);
    auto lds_rd_idx = [&](const std::string &r_e, const std::string &ko_e) {
      if (use_xor_swz) {
        return "((" + r_e + ") * " + std::to_string(k_ld) + " + ((((" + ko_e + ") >> 3) ^ ((" + r_e + ") & " + std::to_string(swz_mask) + ")) << 3) + ((" + ko_e + ") & 4))";
      }
      return "((" + r_e + ") * " + std::to_string(k_ld) + " + (" + ko_e + "))";
    };
    auto emit_compute = [&](const std::string &cur_buf_e, bool emit_sched_gmem) {
      std::string sa_c_expr = two_stage
          ? ("reinterpret_cast<const " + st_ct + "*>(_lds_pool + ((" + cur_buf_e + ") ? " + std::to_string(s1_a) + "u : " + std::to_string(s0_a) + "u))")
          : ("reinterpret_cast<const " + st_ct + "*>(_lds_pool + " + std::to_string(s0_a) + "u)");
      std::string sb_c_expr = two_stage
          ? ("reinterpret_cast<const " + st_ct + "*>(_lds_pool + ((" + cur_buf_e + ") ? " + std::to_string(s1_b) + "u : " + std::to_string(s0_b) + "u))")
          : ("reinterpret_cast<const " + st_ct + "*>(_lds_pool + " + std::to_string(s0_b) + "u)");
      body_ << indent_ << "if (_w < " << active_w << ") {\n"
            << indent_ << "  const int32_t _wm = _w / " << wg.wn_cnt << ", _wn = _w % " << wg.wn_cnt << ";\n"
            << indent_ << "  const " << st_ct << "* _sa_c = " << sa_c_expr << ";\n"
            << indent_ << "  const " << st_ct << "* _sb_c = " << sb_c_expr << ";\n";
      if (is_f32) {
        body_ << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int32_t _kk = 0; _kk < " << kk_steps << "; ++_kk) {\n"
              << indent_ << "    const int32_t _ko = _kk * 4 + _lgrp;\n"
              << indent_ << "    float _fa[" << wg.tm_w << "], _fb[" << wg.tn_w << "];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "      _fa[_ti] = _sa_c[((_wm * " << wg.tm_w << " + _ti) * 16 + _lrc) * " << k_ld << " + _ko];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "      _fb[_tj] = _sb_c[((_wn * " << wg.tn_w << " + _tj) * 16 + _lrc) * " << k_ld << " + _ko];\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "        " << frag.var << "[_ti][_tj] = " << mfma_fn << "(_fa[_ti], _fb[_tj], " << frag.var << "[_ti][_tj], 0, 0, 0);\n"
              << indent_ << "  }\n";
      } else if (!is_f32 && use_vec8 && ((BK % 32) == 0)) {
        const int64_t half_steps = BK / 32;
        std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
        auto lds_rd128_idx = [&](const std::string &r_e, const std::string &cg_e) {
          if (use_xor_swz) {
            return "((" + r_e + ") * " + std::to_string(k_ld) + " + ((((" + cg_e + ") ^ ((" + r_e + ") & " + std::to_string(swz_mask) + ")) << 3)))";
          }
          return "((" + r_e + ") * " + std::to_string(k_ld) + " + ((" + cg_e + ") * 8))";
        };
        body_ << indent_ << "  i32x4 _da[" << wg.tm_w << "], _db[" << wg.tn_w << "];\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int32_t _h = 0; _h < " << half_steps << "; ++_h) {\n"
              << indent_ << "    const int32_t _cg_h = _h * 4 + _lgrp;\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "      _da[_ti] = *reinterpret_cast<const i32x4*>(&_sa_c[" << lds_rd128_idx("(_wm * " + std::to_string(wg.tm_w) + " + _ti) * 16 + _lrc", "_cg_h") << "]);\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "      _db[_tj] = *reinterpret_cast<const i32x4*>(&_sb_c[" << lds_rd128_idx("(_wn * " + std::to_string(wg.tn_w) + " + _tj) * 16 + _lrc", "_cg_h") << "]);\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "      " << v8_t << " _av = __builtin_bit_cast(" << v8_t << ", _da[_ti]);\n"
              << indent_ << "      " << vec_t << " _a0 = {_av[0], _av[1], _av[2], _av[3]};\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) {\n"
              << indent_ << "        " << v8_t << " _bv = __builtin_bit_cast(" << v8_t << ", _db[_tj]);\n"
              << indent_ << "        " << vec_t << " _b0 = {_bv[0], _bv[1], _bv[2], _bv[3]};\n"
              << indent_ << "        " << frag.var << "[_ti][_tj] = " << mfma_fn << "(_a0, _b0, " << frag.var << "[_ti][_tj], 0, 0, 0);\n"
              << indent_ << "      }\n"
              << indent_ << "    }\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "      " << v8_t << " _av = __builtin_bit_cast(" << v8_t << ", _da[_ti]);\n"
              << indent_ << "      " << vec_t << " _a1 = {_av[4], _av[5], _av[6], _av[7]};\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) {\n"
              << indent_ << "        " << v8_t << " _bv = __builtin_bit_cast(" << v8_t << ", _db[_tj]);\n"
              << indent_ << "        " << vec_t << " _b1 = {_bv[4], _bv[5], _bv[6], _bv[7]};\n"
              << indent_ << "        " << frag.var << "[_ti][_tj] = " << mfma_fn << "(_a1, _b1, " << frag.var << "[_ti][_tj], 0, 0, 0);\n"
              << indent_ << "      }\n"
              << indent_ << "    }\n";
        if (use_cdna3_sched) {
          const int64_t n_ds = wg.tm_w + wg.tn_w;
          const int64_t n_m = 2 * wg.tm_w * wg.tn_w;
          const int64_t n_vm = emit_sched_gmem ? (n_a_vec + n_b_vec) : 0;
          const int64_t m_per_ds = std::max<int64_t>(1, (n_m / 2) / std::max<int64_t>(1, n_ds));
          const int64_t rem_m = std::max<int64_t>(1, n_m - n_ds * m_per_ds);
          const int64_t m_per_vm = std::max<int64_t>(1, rem_m / std::max<int64_t>(1, n_vm));
          body_ << indent_ << "    for (int _si = 0; _si < " << n_ds << "; ++_si) {\n"
                << indent_ << "      __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);\n"
                << indent_ << "      __builtin_amdgcn_sched_group_barrier(0x008, " << m_per_ds << ", 0);\n"
                << indent_ << "    }\n";
          if (n_vm > 0) {
            body_ << indent_ << "    if (_has_nxt && _h == 0) {\n"
                  << indent_ << "      for (int _vi = 0; _vi < " << n_vm << "; ++_vi) {\n"
                  << indent_ << "        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);\n"
                  << indent_ << "        __builtin_amdgcn_sched_group_barrier(0x008, " << m_per_vm << ", 0);\n"
                  << indent_ << "      }\n"
                  << indent_ << "    }\n";
          }
        }
        body_ << indent_ << "  }\n";
      } else {
        body_ << indent_ << "  " << vec_t << " _fa[2][" << wg.tm_w << "], _fb[2][" << wg.tn_w << "];\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "    _fa[0][_ti] = *reinterpret_cast<const " << vec_t << "*>(&_sa_c[" << lds_rd_idx("(_wm * " + std::to_string(wg.tm_w) + " + _ti) * 16 + _lrc", "_lgrp * 4") << "]);\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "    _fb[0][_tj] = *reinterpret_cast<const " << vec_t << "*>(&_sb_c[" << lds_rd_idx("(_wn * " + std::to_string(wg.tn_w) + " + _tj) * 16 + _lrc", "_lgrp * 4") << "]);\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int32_t _kk = 0; _kk < " << kk_steps << "; ++_kk) {\n"
              << indent_ << "    const int _p = _kk & 1, _np = _p ^ 1;\n"
              << indent_ << "    if (_kk + 1 < " << kk_steps << ") {\n"
              << indent_ << "      const int32_t _ko_n = (_kk + 1) * 16 + _lgrp * 4;\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "        _fa[_np][_ti] = *reinterpret_cast<const " << vec_t << "*>(&_sa_c[" << lds_rd_idx("(_wm * " + std::to_string(wg.tm_w) + " + _ti) * 16 + _lrc", "_ko_n") << "]);\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "        _fb[_np][_tj] = *reinterpret_cast<const " << vec_t << "*>(&_sb_c[" << lds_rd_idx("(_wn * " + std::to_string(wg.tn_w) + " + _tj) * 16 + _lrc", "_ko_n") << "]);\n"
              << indent_ << "    }\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti)\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj)\n"
              << indent_ << "        " << frag.var << "[_ti][_tj] = " << mfma_fn << "(_fa[_p][_ti], _fb[_p][_tj], " << frag.var << "[_ti][_tj], 0, 0, 0);\n";
        if (use_cdna3_sched) {
          if (emit_sched_gmem)
            body_ << indent_ << "    if (_has_nxt) __builtin_amdgcn_sched_group_barrier(0x020, " << ((n_a_vec + n_b_vec + kk_steps - 1) / kk_steps) << ", 0);\n";
          body_ << indent_ << "    __builtin_amdgcn_sched_group_barrier(0x100, " << (wg.tm_w + wg.tn_w) << ", 0);\n"
                << indent_ << "    __builtin_amdgcn_sched_group_barrier(0x008, " << (wg.tm_w * wg.tn_w) << ", 0);\n";
        }
        body_ << indent_ << "  }\n";
      }
      body_ << indent_ << "}\n";
    };

    std::string cur_v = fresh("kbuf_"), iv_v = fresh("kiv_");
    emit_prefetch_pair(lb_v, false);
    emit_lds_store_pair("0");
    body_ << indent_ << "__syncthreads();\n"
          << indent_ << "int32_t " << cur_v << " = 0;\n"
          << indent_ << "for (int32_t " << iv_v << " = " << lb_v << "; " << iv_v << " < " << ub_v << "; " << iv_v << " += " << BK << ", " << cur_v << " ^= 1) {\n";
    indent_ += "  ";
    body_ << indent_ << "const int32_t _knxt = " << iv_v << " + " << BK << ";\n"
          << indent_ << "const bool _has_nxt = (_knxt < " << ub_v << ");\n"
          << indent_ << "if (_has_nxt) {\n";
    indent_ += "  ";
    body_ << indent_ << "if (" << fast_loop_v << ") {\n";
    indent_ += "  ";
    emit_prefetch_pair("_knxt", true);
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "} else {\n";
    indent_ += "  ";
    emit_prefetch_pair("_knxt", false);
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";
    emit_compute(cur_v, true);
    body_ << indent_ << "if (_has_nxt) {\n";
    indent_ += "  ";
    if (!two_stage) body_ << indent_ << "__syncthreads();\n";
    emit_lds_store_pair(cur_v + " ^ 1");
    body_ << indent_ << "__syncthreads();\n";
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";
    indent_.resize(indent_.size() - 2);
    body_ << indent_ << "}\n";
    just_synced_ = false;

    ValRepr res_vr;
    res_vr.kind = ValRepr::Frag;
    res_vr.frag = frag;
    res_vr.elem_ty = acc_rt.getElementType();
    res_vr.shape.assign(acc_rt.getShape().begin(), acc_rt.getShape().end());
    val_map_[fop.getResult(0)] = res_vr;
    return true;
  }

  bool emit_block(Block &blk) {
    uint32_t saved_top = pool_top_;
    auto saved_free = free_slots_;
    // Map loop_acc AddF(acc_iter, DotOp) when DotOp outputs straight to loop yield.
    for (Operation &op : blk.without_terminator()) {
      if (auto addf = mlir::dyn_cast<arith::AddFOp>(op)) {
        auto check_pair = [&](Value maybe_acc, Value maybe_dot) {
          if (val_map_.count(maybe_acc) && val_map_[maybe_acc].kind == ValRepr::Frag &&
              maybe_dot.hasOneUse()) {
            if (auto dop = maybe_dot.getDefiningOp<thl::DotOp>(); dop && !dop.getAcc()) {
              loop_acc_in_place_add_dot_[dop.getResult()] = maybe_acc;
            }
          }
        };
        check_pair(addf.getLhs(), addf.getRhs());
        check_pair(addf.getRhs(), addf.getLhs());
      }
    }

    // Track transitive last-use op in `blk` for block-local 2D LdsTiles so temporaries
    // like softmax `s`/`p` reuse the same LDS bytes immediately after consumption.
    llvm::DenseMap<Operation *, int> op_idx;
    SmallVector<Operation *, 64> blk_ops;
    for (Operation &op : blk.without_terminator()) {
      op_idx[&op] = static_cast<int>(blk_ops.size());
      blk_ops.push_back(&op);
    }
    auto last_use_in_blk = [&](Value v) -> int {
      int last = -1;
      SmallVector<Value, 8> wl{v};
      llvm::DenseSet<Value> vis;
      while (!wl.empty()) {
        Value cur = wl.pop_back_val();
        if (!vis.insert(cur).second) continue;
        for (Operation *u : cur.getUsers()) {
          Operation *anc = u;
          while (anc && anc->getBlock() != &blk) anc = anc->getParentOp();
          if (!anc) return 999999;
          if (anc == blk.getTerminator()) return 999999;
          auto it = op_idx.find(anc);
          if (it != op_idx.end()) last = std::max(last, it->second);
          else last = 999999;
          if (anc->getBlock() == &blk && u->getNumResults() == 1 &&
              (inline_vals_.contains(u->getResult(0)) ||
               mlir::isa<thl::PermuteOp, thl::LoadOp>(u))) {
            wl.push_back(u->getResult(0));
          }
        }
      }
      return last;
    };
    std::vector<SmallVector<Value, 4>> retire_after(blk_ops.size());

    for (size_t bi = 0; bi < blk_ops.size(); ++bi) {
      Operation *op = blk_ops[bi];
      if (!emit_op(op)) return false;
      if (op->getNumResults() == 1) {
        Value rv = op->getResult(0);
        if (auto rrt = mlir::dyn_cast<RankedTensorType>(rv.getType());
            rrt && (rrt.getRank() == 2 || rrt.getRank() == 1)) {
          int lu = last_use_in_blk(rv);
          if (lu >= static_cast<int>(bi) && lu < static_cast<int>(blk_ops.size())) {
            retire_after[lu].push_back(rv);
          }
        }
      }
      for (Value dead_v : retire_after[bi]) {
        auto dit = val_map_.find(dead_v);
        if (dit != val_map_.end() && dit->second.kind == ValRepr::Lds && dit->second.lds.size > 0) {
          free_lds(dit->second.lds);
          dit->second.lds.size = 0;
        }
      }
    }
    (void)saved_top;
    (void)saved_free;
    return true;
  }

  bool emit_op(Operation *op) {
    if (op->getNumResults() == 1 && inline_vals_.contains(op->getResult(0))) {
      if (auto pm = mlir::dyn_cast<thl::PermuteOp>(op)) {
        auto dims = pm.getDims();
        if (dims.size() == 2 && dims[0] == 1 && dims[1] == 0) {
          ValRepr vr;
          vr.kind = ValRepr::Permute;
          vr.base_val = pm.getInput();
          auto rt = mlir::cast<RankedTensorType>(pm.getResult().getType());
          vr.elem_ty = rt.getElementType();
          vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
          val_map_[pm.getResult()] = vr;
          return true;
        }
      }
      // Inline tensor expression needs no code emission here unless materialized later.
      return true;
    }

    if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op)) {
      ValRepr vr;
      vr.kind = ValRepr::Scalar;
      vr.elem_ty = pid.getResult().getType();
      vr.scalar_expr = fresh("pid_");
      std::string ct = mlir_elem_ctype(vr.elem_ty);
      body_ << indent_ << "const " << ct << " " << vr.scalar_expr << " = static_cast<" << ct << ">(blockIdx."
            << (pid.getAxis() == 0 ? "x" : (pid.getAxis() == 1 ? "y" : "z")) << ");\n";
      val_map_[pid.getResult()] = vr;
      return true;
    }
    if (auto np = mlir::dyn_cast<thl::NumProgramsOp>(op)) {
      ValRepr vr;
      vr.kind = ValRepr::Scalar;
      vr.elem_ty = np.getResult().getType();
      vr.scalar_expr = fresh("np_");
      std::string ct = mlir_elem_ctype(vr.elem_ty);
      body_ << indent_ << "const " << ct << " " << vr.scalar_expr << " = static_cast<" << ct << ">(gridDim."
            << (np.getAxis() == 0 ? "x" : (np.getAxis() == 1 ? "y" : "z")) << ");\n";
      val_map_[np.getResult()] = vr;
      return true;
    }
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op)) {
      ValRepr vr;
      vr.kind = ValRepr::Scalar;
      vr.elem_ty = cst.getType();
      vr.scalar_expr = render_const_val(cst);
      val_map_[cst.getResult()] = vr;
      return true;
    }
    if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
      auto rt = mlir::dyn_cast<RankedTensorType>(ld.getResult().getType());
      if (!rt) {
        Type pty;
        std::string ptr = resolve_ptr(ld.getBase(), &pty);
        bool ok = true;
        std::string off_e = eval_elem(ld.getOffset(), "0", "0", ok);
        std::string m_e = ld.getMask() ? eval_elem(ld.getMask(), "0", "0", ok) : "true";
        std::string o_e = ld.getOther() ? eval_elem(ld.getOther(), "0", "0", ok) : zero_lit(ld.getResult().getType());
        if (!ok) return false;
        ValRepr vr;
        vr.kind = ValRepr::Scalar;
        vr.elem_ty = ld.getResult().getType();
        vr.scalar_expr = fresh("sl_");
        std::string ct = mlir_elem_ctype(vr.elem_ty);
        body_ << indent_ << "const " << ct << " " << vr.scalar_expr << " = (" << m_e << ") ? "
              << ld_expr(ptr, "static_cast<int64_t>(" + off_e + ")", vr.elem_ty, pty) << " : static_cast<" << ct << ">(" << o_e << ");\n";
        val_map_[ld.getResult()] = vr;
        return true;
      }
      if (rt.getRank() == 1) {
        LdsSlot slot = alloc_lds(rt.getShape(), rt.getElementType());
        Type pty;
        std::string ptr = resolve_ptr(ld.getBase(), &pty);
        std::string ct = lds_storage_ctype(rt.getElementType());
        int64_t len = rt.getDimSize(0);
        bool ok = true;
        auto emit_ld_body = [&](const char *idx_var) -> bool {
          std::string off_e = eval_elem(ld.getOffset(), idx_var, "0", ok);
          std::string m_e = ld.getMask() ? eval_elem(ld.getMask(), idx_var, "0", ok) : "true";
          std::string o_e = ld.getOther() ? eval_elem(ld.getOther(), idx_var, "0", ok) : zero_lit(rt.getElementType());
          if (!ok) return false;
          std::string ect = mlir_elem_ctype(rt.getElementType());
          if (ld.getMask()) {
            std::string ldv = fresh("_ldv1_");
            body_ << indent_ << "  " << ect << " " << ldv << " = static_cast<" << ect << ">(" << o_e << ");\n"
                  << indent_ << "  if (" << m_e << ") { " << ldv << " = " << ld_expr(ptr, "static_cast<int64_t>(" + off_e + ")", rt.getElementType(), pty) << "; }\n"
                  << indent_ << "  " << lds_write_lhs(slot, idx_var, "0") << " = "
                  << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + ldv + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + ldv + ")")) << ";\n";
          } else {
            std::string val_e = ld_expr(ptr, "static_cast<int64_t>(" + off_e + ")", rt.getElementType(), pty);
            body_ << indent_ << "  " << lds_write_lhs(slot, idx_var, "0") << " = "
                  << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + val_e + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + val_e + ")")) << ";\n";
          }
          return true;
        };
        if (len <= block_threads_) {
          just_synced_ = false;
          std::string ctid = fresh("_ctid_");
          std::string ldv = fresh("_ldv1_");
          std::string ect = mlir_elem_ctype(rt.getElementType());
          std::string off_e = eval_elem(ld.getOffset(), ctid, "0", ok);
          std::string m_e = ld.getMask() ? eval_elem(ld.getMask(), ctid, "0", ok) : "true";
          std::string o_e = ld.getOther() ? eval_elem(ld.getOther(), ctid, "0", ok) : zero_lit(rt.getElementType());
          if (!ok) return false;
          body_ << indent_ << "const int32_t " << ctid << " = (_tid < " << len << ") ? _tid : 0;\n"
                << indent_ << ect << " " << ldv << " = static_cast<" << ect << ">(" << o_e << ");\n"
                << indent_ << "if ((static_cast<uint32_t>(_tid < " << len << ") & static_cast<uint32_t>(static_cast<bool>(" << m_e << "))) != 0) {\n"
                << indent_ << "  " << ldv << " = " << ld_expr(ptr, "static_cast<int64_t>(" + off_e + ")", rt.getElementType(), pty) << ";\n"
                << indent_ << "}\n"
                << indent_ << "if (_tid < " << len << ") { "
                << lds_write_lhs(slot, "_tid", "0") << " = "
                << (rt.getElementType().isInteger(1) ? ("static_cast<uint8_t>((" + ldv + ") ? 1 : 0)") : ("static_cast<" + ct + ">(" + ldv + ")"))
                << "; }\n";
        } else {
          just_synced_ = false;
          body_ << indent_ << "for (int32_t _i = _tid; _i < " << len << "; _i += " << block_threads_ << ") {\n";
          if (!emit_ld_body("_i")) return false;
          body_ << indent_ << "}\n";
        }
        emit_barrier();
        ValRepr vr;
        vr.kind = ValRepr::Lds;
        vr.lds = slot;
        vr.elem_ty = rt.getElementType();
        vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
        val_map_[ld.getResult()] = vr;
        return true;
      }
      if (rt.getRank() == 2) {
        if (should_keep_load_lazy(ld)) {
          ValRepr vr;
          vr.kind = ValRepr::LazyLoad;
          vr.lazy_load = ld;
          vr.elem_ty = rt.getElementType();
          vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
          val_map_[ld.getResult()] = vr;
          return true;
        }
        LdsSlot slot = alloc_lds(rt.getShape(), rt.getElementType());
        just_synced_ = false;
        Type pty;
        std::string ptr = resolve_ptr(ld.getBase(), &pty);
        std::string ct = lds_storage_ctype(rt.getElementType());
        std::string lptr = "reinterpret_cast<" + ct + "*>(_lds_pool + " + std::to_string(slot.offset) + ")";
        int64_t R = rt.getDimSize(0), C = rt.getDimSize(1);
        int64_t total = R * C;
        int64_t iters = (total + block_threads_ - 1) / block_threads_;
        bool ok = true;
        const bool can_ld2_vec8 =
            (spec_.arch == AmdArch::Gfx942) &&
            (rt.getElementType().isF16() || rt.getElementType().isBF16()) &&
            (to_scalar_dtype(pty) == to_scalar_dtype(rt.getElementType())) &&
            ((C % 8) == 0) && ((total % (block_threads_ * 8)) == 0) &&
            (!ld.getMask() || is_2d_axis_indep(ld.getMask(), 1)) &&
            (!ld.getOther() || is_zero_const_tensor(ld.getOther())) &&
            is_2d_axis_linear_stride(ld.getOffset(), 1) &&
            is_2d_axis_linear_stride(ld.getOffset(), 0);
        if (can_ld2_vec8) {
          const int64_t v_iters = total / (block_threads_ * 8);
          const int64_t v_cols = C / 8;
          std::string lo0 = eval_elem(ld.getOffset(), "0", "0", ok);
          std::string lor = eval_elem(ld.getOffset(), "1", "0", ok);
          std::string loc = eval_elem(ld.getOffset(), "0", "1", ok);
          std::string rbase = eval_elem(ld.getOffset(), "_r", "0", ok);
          std::string rmask = ld.getMask() ? eval_elem(ld.getMask(), "_r", "0", ok) : "true";
          if (!ok) return false;
          std::string lo0_v = fresh("lo0_"), lrst_v = fresh("lrst_"), lkst_v = fresh("lkst_"), lvok_v = fresh("lvok_"), tv = fresh("_tldv2_");
          body_ << indent_ << "const int64_t " << lo0_v << " = static_cast<int64_t>(" << lo0 << ");\n"
                << indent_ << "const int64_t " << lrst_v << " = static_cast<int64_t>(" << lor << ") - " << lo0_v << ";\n"
                << indent_ << "const int64_t " << lkst_v << " = static_cast<int64_t>(" << loc << ") - " << lo0_v << ";\n"
                << indent_ << "const bool " << lvok_v << " = __builtin_amdgcn_readfirstlane(static_cast<int>((" << lkst_v << " == 1) && ((" << lrst_v << " & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << ptr << " + " << lo0_v << ") & 15) == 0)));\n"
                << indent_ << "if (" << lvok_v << ") {\n"
                << indent_ << "  uint4 " << tv << "[" << v_iters << "];\n"
                << indent_ << "  #pragma unroll\n"
                << indent_ << "  for (int32_t _u = 0; _u < " << v_iters << "; ++_u) {\n"
                << indent_ << "    const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << v_cols << ", _c = (_vg % " << v_cols << ") * 8;\n"
                << indent_ << "    " << tv << "[_u] = (" << rmask << ") ? *reinterpret_cast<const uint4*>(reinterpret_cast<const " << ct << "*>(" << ptr << ") + static_cast<int64_t>(" << rbase << ") + _c) : make_uint4(0u, 0u, 0u, 0u);\n"
                << indent_ << "  }\n"
                << indent_ << "  #pragma unroll\n"
                << indent_ << "  for (int32_t _u = 0; _u < " << v_iters << "; ++_u) {\n"
                << indent_ << "    const int32_t _vg = _u * " << block_threads_ << " + _tid;\n"
                << indent_ << "    reinterpret_cast<uint4*>(_lds_pool + " << slot.offset << "u)[_vg] = " << tv << "[_u];\n"
                << indent_ << "  }\n"
                << indent_ << "} else {\n"
                << indent_ << "  #pragma nounroll\n"
                << indent_ << "  for (int32_t _u = 0; _u < " << v_iters << "; ++_u) {\n"
                << indent_ << "    const int32_t _vg = _u * " << block_threads_ << " + _tid, _r = _vg / " << v_cols << ", _c = (_vg % " << v_cols << ") * 8;\n"
                << indent_ << "    const bool _rmk = (" << rmask << ");\n"
                << indent_ << "    const int64_t _rbe = static_cast<int64_t>(" << rbase << ");\n"
                << indent_ << "    #pragma nounroll\n"
                << indent_ << "    for (int32_t _j = 0; _j < 8; ++_j) " << lptr << "[_r * " << C << " + _c + _j] = _rmk ? *reinterpret_cast<const " << ct << "*>(" << ptr << " + _rbe + static_cast<int64_t>(_c + _j) * " << lkst_v << ") : " << zero_lit(rt.getElementType()) << ";\n"
                << indent_ << "  }\n"
                << indent_ << "}\n";
          emit_barrier();
          ValRepr vr;
          vr.kind = ValRepr::Lds;
          vr.lds = slot;
          vr.elem_ty = rt.getElementType();
          vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
          val_map_[ld.getResult()] = vr;
          return true;
        }
        std::string off_e = eval_elem(ld.getOffset(), "_r", "_c", ok);
        std::string m_e = ld.getMask() ? eval_elem(ld.getMask(), "_r", "_c", ok) : "true";
        std::string o_e = ld.getOther() ? eval_elem(ld.getOther(), "_r", "_c", ok) : zero_lit(rt.getElementType());
        if (!ok) return false;
        const bool need_tail = (total % block_threads_ != 0);
        std::string tv = fresh("_tld2_");
        body_ << indent_ << ct << " " << tv << "[" << iters << "];\n"
              << indent_ << "#pragma unroll\n"
              << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
              << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n";
        if (need_tail) body_ << indent_ << "  if (_idx < " << total << ") {\n";
        std::string ind2 = need_tail ? (indent_ + "    ") : (indent_ + "  ");
        body_ << ind2 << "const int32_t _r = _idx / " << C << ", _c = _idx % " << C << ";\n"
              << ind2 << tv << "[_u] = (" << m_e << ") ? "
              << ld_expr(ptr, "static_cast<int64_t>(" + off_e + ")", rt.getElementType(), pty)
              << " : static_cast<" << ct << ">(" << o_e << ");\n";
        if (need_tail) body_ << indent_ << "  }\n";
        body_ << indent_ << "}\n"
              << indent_ << "#pragma unroll\n"
              << indent_ << "for (int32_t _u = 0; _u < " << iters << "; ++_u) {\n"
              << indent_ << "  const int32_t _idx = _u * " << block_threads_ << " + _tid;\n"
              << indent_ << (need_tail ? ("  if (_idx < " + std::to_string(total) + ") ") : "  ")
              << lptr << "[_idx] = " << tv << "[_u];\n"
              << indent_ << "}\n";
        emit_barrier();
        ValRepr vr;
        vr.kind = ValRepr::Lds;
        vr.lds = slot;
        vr.elem_ty = rt.getElementType();
        vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
        val_map_[ld.getResult()] = vr;
        return true;
      }
      return false;
    }
    if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) return emit_store_op(st);
    if (auto dop = mlir::dyn_cast<thl::DotOp>(op)) {
      Value in_pl = loop_acc_in_place_add_dot_.lookup(dop.getResult());
      return emit_dot_op(dop, in_pl);
    }
    if (auto red = mlir::dyn_cast<thl::ReduceOp>(op)) return emit_reduce_op(red);

    if (auto fop = mlir::dyn_cast<scf::ForOp>(op)) {
      if (try_emit_gemm_kloop_fast(fop)) return true;
      uint32_t outer_top = pool_top_;
      auto outer_free = free_slots_;
      ValRepr iv;
      iv.kind = ValRepr::Scalar;
      iv.elem_ty = fop.getInductionVar().getType();
      iv.scalar_expr = fresh("iv_");
      val_map_[fop.getInductionVar()] = iv;
      std::string iv_ct = mlir_elem_ctype(iv.elem_ty);

      struct LoopIterBinding {
        enum Kind { Scalar, Lds1D, Frag, RowFrag } kind = Scalar;
        std::string scalar_var;
        LdsSlot lds;
        FragDesc frag;
        RowFragDesc row_frag;
      };
      SmallVector<LoopIterBinding, 6> bindings;
      for (unsigned i = 0; i < fop.getInitArgs().size(); ++i) {
        Value init_v = fop.getInitArgs()[i];
        Value region_arg = fop.getRegionIterArgs()[i];
        LoopIterBinding b;
        if (auto rt = mlir::dyn_cast<RankedTensorType>(region_arg.getType())) {
          if (rt.getRank() == 2) {
            b.kind = LoopIterBinding::Frag;
            b.frag.var = fresh("lfrag_");
            b.frag.rows = rt.getDimSize(0);
            b.frag.cols = rt.getDimSize(1);
            const bool use_cc = col_contig_vals_.contains(region_arg);
            b.frag.grid = choose_wave_grid(b.frag.rows, b.frag.cols, use_cc, num_waves_);
            b.frag.layout = b.frag.grid.layout;
            b.frag.is_loop_acc = true;
            body_ << indent_ << "f32x4 " << b.frag.var << "[" << b.frag.grid.tm_w << "][" << b.frag.grid.tn_w << "];\n";
            if (is_zero_const_tensor(init_v)) {
              body_ << indent_ << "#pragma unroll\n"
                    << indent_ << "for (int _ti = 0; _ti < " << b.frag.grid.tm_w << "; ++_ti)\n"
                    << indent_ << "  #pragma unroll\n"
                    << indent_ << "  for (int _tj = 0; _tj < " << b.frag.grid.tn_w << "; ++_tj) "
                    << b.frag.var << "[_ti][_tj] = {0.0f, 0.0f, 0.0f, 0.0f};\n";
            } else {
              bool ok = true;
              body_ << indent_ << "if (_w < " << (b.frag.grid.wm_cnt * b.frag.grid.wn_cnt) << ") {\n"
                    << indent_ << "  const int32_t _wm = _w / " << b.frag.grid.wn_cnt << ", _wn = _w % " << b.frag.grid.wn_cnt << ";\n"
                    << indent_ << "  for (int _ti = 0; _ti < " << b.frag.grid.tm_w << "; ++_ti)\n"
                    << indent_ << "    for (int _tj = 0; _tj < " << b.frag.grid.tn_w << "; ++_tj) {\n"
                    << indent_ << "      for (int _k = 0; _k < 4; ++_k) {\n"
                    << indent_ << "        const int32_t _row = " << frag_row_expr(b.frag, "_wm", "_ti") << ";\n"
                    << indent_ << "        const int32_t _col = " << frag_col_expr(b.frag, "_wn", "_tj") << ";\n";
              std::string ie = eval_elem(init_v, "_row", "_col", ok);
              if (!ok) return false;
              body_ << indent_ << "        " << b.frag.var << "[_ti][_tj][_k] = (_row < " << b.frag.rows << " && _col < " << b.frag.cols << ") ? static_cast<float>(" << ie << ") : 0.0f;\n"
                    << indent_ << "      }\n    }\n}\n";
            }
            ValRepr rvr;
            rvr.kind = ValRepr::Frag;
            rvr.frag = b.frag;
            rvr.elem_ty = rt.getElementType();
            rvr.shape.assign(rt.getShape().begin(), rt.getShape().end());
            val_map_[region_arg] = rvr;
          } else if (rt.getRank() == 1 && row_frag_vals_.contains(region_arg)) {
            b.kind = LoopIterBinding::RowFrag;
            b.row_frag.var = fresh("lrfrag_");
            b.row_frag.rows = rt.getDimSize(0);
            b.row_frag.grid = choose_wave_grid(b.row_frag.rows, 16, true, num_waves_);
            bool ok = true;
            body_ << indent_ << "float " << b.row_frag.var << "[" << b.row_frag.grid.tm_w << "];\n"
                  << indent_ << "if (_w < " << b.row_frag.grid.wm_cnt << ") {\n"
                  << indent_ << "  #pragma unroll\n"
                  << indent_ << "  for (int _ti = 0; _ti < " << b.row_frag.grid.tm_w << "; ++_ti) {\n"
                  << indent_ << "    const int32_t _row = (_w * " << b.row_frag.grid.tm_w << " + _ti) * 16 + _lrc;\n";
            std::string ie = eval_elem(init_v, "_row", "0", ok);
            if (!ok) return false;
            body_ << indent_ << "    " << b.row_frag.var << "[_ti] = (_row < " << b.row_frag.rows << ") ? static_cast<float>(" << ie << ") : 0.0f;\n"
                  << indent_ << "  }\n"
                  << indent_ << "}\n";
            ValRepr rvr;
            rvr.kind = ValRepr::RowFrag;
            rvr.row_frag = b.row_frag;
            rvr.elem_ty = rt.getElementType();
            rvr.shape.assign(rt.getShape().begin(), rt.getShape().end());
            val_map_[region_arg] = rvr;
          } else {
            b.kind = LoopIterBinding::Lds1D;
            bool ok = true;
            const bool init_was_unmaterialized = (val_map_.find(init_v) == val_map_.end());
            LdsSlot init_s = materialize_1d_to_lds(init_v, rt.getDimSize(0), ok);
            if (!ok) return false;
            b.lds = alloc_lds(rt.getShape(), rt.getElementType());
            int64_t len = rt.getDimSize(0);
            std::string ct = lds_storage_ctype(rt.getElementType());
            body_ << indent_ << "if (_tid < " << len << ") " << lds_write_lhs(b.lds, "_tid", "0")
                  << " = " << lds_read_elem(init_s, "_tid", "0") << ";\n";
            just_synced_ = false;
            emit_barrier();
            if (init_was_unmaterialized) {
              free_lds(init_s);
              val_map_.erase(init_v);
            }
            ValRepr rvr;
            rvr.kind = ValRepr::Lds;
            rvr.lds = b.lds;
            rvr.elem_ty = rt.getElementType();
            rvr.shape.assign(rt.getShape().begin(), rt.getShape().end());
            val_map_[region_arg] = rvr;
          }
        } else {
          b.kind = LoopIterBinding::Scalar;
          b.scalar_var = fresh("lacc_");
          std::string ct = mlir_elem_ctype(region_arg.getType());
          bool ok = true;
          std::string ie = eval_elem(init_v, "0", "0", ok);
          if (!ok) return false;
          body_ << indent_ << ct << " " << b.scalar_var << " = static_cast<" << ct << ">(" << ie << ");\n";
          ValRepr rvr;
          rvr.kind = ValRepr::Scalar;
          rvr.elem_ty = region_arg.getType();
          rvr.scalar_expr = b.scalar_var;
          val_map_[region_arg] = rvr;
        }
        bindings.push_back(std::move(b));
      }

      outer_top = std::max(outer_top, pool_top_);
      outer_free = free_slots_;
      bool ok = true;
      std::string lb = eval_elem(fop.getLowerBound(), "0", "0", ok);
      std::string ub = eval_elem(fop.getUpperBound(), "0", "0", ok);
      std::string stp = eval_elem(fop.getStep(), "0", "0", ok);
      if (!ok) return false;
      auto wrap_rfl = [&](const std::string &expr) {
        return iv_ct == "int64_t"
                   ? ("_tenon_rfl_i64(static_cast<int64_t>(" + expr + "))")
                   : ("static_cast<" + iv_ct + ">(__builtin_amdgcn_readfirstlane(static_cast<int>(" + expr + ")))");
      };
      body_ << indent_ << "for (" << iv_ct << " " << iv.scalar_expr << " = " << wrap_rfl(lb) << "; "
            << iv.scalar_expr << " < " << wrap_rfl(ub) << "; "
            << iv.scalar_expr << " += " << wrap_rfl(stp) << ") {\n";
      just_synced_ = false;
      indent_ += "  ";
      ++loop_depth_;
      uint32_t body_top = pool_top_;
      auto body_free = free_slots_;
      if (!emit_block(fop.getRegion().front())) return false;
      if (auto yld = mlir::dyn_cast<scf::YieldOp>(fop.getRegion().front().getTerminator())) {
        bool wrote_lds = false;
        for (unsigned i = 0; i < yld.getNumOperands(); ++i) {
          Value yv = yld.getOperand(i);
          const auto &b = bindings[i];
          if (b.kind == LoopIterBinding::Scalar) {
            std::string ye = eval_elem(yv, "0", "0", ok);
            if (!ok) return false;
            body_ << indent_ << b.scalar_var << " = static_cast<" << mlir_elem_ctype(yv.getType()) << ">(" << ye << ");\n";
          } else if (b.kind == LoopIterBinding::RowFrag) {
            auto yit = val_map_.find(yv);
            if (yit == val_map_.end() || yit->second.kind != ValRepr::RowFrag) {
              error_ = "Expected RowFrag at scf.yield for 1D RowFrag accumulator";
              return false;
            }
            if (yit->second.row_frag.var != b.row_frag.var) {
              body_ << indent_ << "#pragma unroll\n"
                    << indent_ << "for (int _ti = 0; _ti < " << b.row_frag.grid.tm_w << "; ++_ti) "
                    << b.row_frag.var << "[_ti] = " << yit->second.row_frag.var << "[_ti];\n";
            }
          } else if (b.kind == LoopIterBinding::Lds1D) {
            std::string ye = eval_elem(yv, "_tid", "0", ok);
            if (!ok) return false;
            int64_t len = b.lds.shape[0];
            body_ << indent_ << "if (_tid < " << len << ") " << lds_write_lhs(b.lds, "_tid", "0") << " = " << ye << ";\n";
            wrote_lds = true;
            just_synced_ = false;
          } else {
            auto yit = val_map_.find(yv);
            if (yit == val_map_.end() || yit->second.kind != ValRepr::Frag) {
              error_ = "Expected FragTile at scf.yield for 2D accumulator";
              return false;
            }
            if (yit->second.frag.var != b.frag.var) {
              body_ << indent_ << "#pragma unroll\n"
                    << indent_ << "for (int _ti = 0; _ti < " << b.frag.grid.tm_w << "; ++_ti)\n"
                    << indent_ << "  #pragma unroll\n"
                    << indent_ << "  for (int _tj = 0; _tj < " << b.frag.grid.tn_w << "; ++_tj) "
                    << b.frag.var << "[_ti][_tj] = " << yit->second.frag.var << "[_ti][_tj];\n";
            }
          }
        }
        if (wrote_lds) emit_barrier();
      }
      --loop_depth_;
      pool_top_ = body_top;
      free_slots_ = body_free;
      indent_.resize(indent_.size() - 2);
      body_ << indent_ << "}\n";
      just_synced_ = false;
      for (unsigned i = 0; i < fop.getNumResults(); ++i)
        val_map_[fop.getResult(i)] = val_map_[fop.getRegionIterArgs()[i]];
      return true;
    }

    if (auto ifop = mlir::dyn_cast<scf::IfOp>(op)) {
      bool ok = true;
      std::string cond_e = eval_elem(ifop.getCondition(), "0", "0", ok);
      if (!ok) return false;
      SmallVector<std::string, 4> res_vars;
      for (unsigned i = 0; i < ifop.getNumResults(); ++i) {
        Type rt = ifop.getResult(i).getType();
        if (mlir::isa<RankedTensorType>(rt)) {
          error_ = "Tensor-returning scf.if not supported directly";
          return false;
        }
        std::string rv = fresh("ifr_");
        body_ << indent_ << mlir_elem_ctype(rt) << " " << rv << " = " << zero_lit(rt) << ";\n";
        res_vars.push_back(rv);
      }
      auto run_br = [&](Region &r) -> bool {
        uint32_t br_top = pool_top_;
        auto br_free = free_slots_;
        if (!emit_block(r.front())) return false;
        if (auto y = mlir::dyn_cast<scf::YieldOp>(r.front().getTerminator())) {
          for (unsigned i = 0; i < y.getNumOperands(); ++i) {
            std::string ye = eval_elem(y.getOperand(i), "0", "0", ok);
            if (!ok) return false;
            body_ << indent_ << res_vars[i] << " = " << ye << ";\n";
          }
        }
        pool_top_ = br_top;
        free_slots_ = br_free;
        return true;
      };
      body_ << indent_ << "if (__builtin_amdgcn_readfirstlane(static_cast<int>(" << cond_e << "))) {\n";
      just_synced_ = false;
      indent_ += "  ";
      if (!run_br(ifop.getThenRegion())) return false;
      indent_.resize(indent_.size() - 2);
      if (!ifop.getElseRegion().empty()) {
        body_ << indent_ << "} else {\n";
        just_synced_ = false;
        indent_ += "  ";
        if (!run_br(ifop.getElseRegion())) return false;
        indent_.resize(indent_.size() - 2);
      }
      body_ << indent_ << "}\n";
      just_synced_ = false;
      for (unsigned i = 0; i < ifop.getNumResults(); ++i) {
        ValRepr vr;
        vr.kind = ValRepr::Scalar;
        vr.elem_ty = ifop.getResult(i).getType();
        vr.scalar_expr = res_vars[i];
        val_map_[ifop.getResult(i)] = vr;
      }
      return true;
    }

    if (op->getNumResults() == 1) {
      Value res = op->getResult(0);
      auto rt = mlir::dyn_cast<RankedTensorType>(res.getType());
      if (!rt) {
        bool ok = true;
        SmallVector<std::string, 4> opnds;
        for (Value ov : op->getOperands()) {
          opnds.push_back(eval_elem(ov, "0", "0", ok));
          if (!ok) return false;
        }
        std::string expr = render_alu_math(op, opnds);
        if (expr.empty()) {
          error_ = std::string("Unsupported scalar op: ") + op->getName().getStringRef().str();
          return false;
        }
        ValRepr vr;
        vr.kind = ValRepr::Scalar;
        vr.elem_ty = res.getType();
        vr.scalar_expr = fresh("s_");
        body_ << indent_ << "const " << mlir_elem_ctype(vr.elem_ty) << " " << vr.scalar_expr << " = " << expr << ";\n";
        val_map_[res] = vr;
        return true;
      }

      // General register-resident 1D RowFrag pointwise evaluation (`0 B` LDS).
      if (rt.getRank() == 1 && row_frag_vals_.contains(res)) {
        WaveGrid rf_grid = choose_wave_grid(rt.getDimSize(0), 16, true, num_waves_);
        RowFragDesc rf;
        bool reuse_rf = false;
        for (Value ov : op->getOperands()) {
          if (auto oit = val_map_.find(ov); oit != val_map_.end() && oit->second.kind == ValRepr::RowFrag) {
            rf_grid = oit->second.row_frag.grid;
            if ((ov.hasOneUse() || is_dead_after(ov, op)) && !reuse_rf) {
              rf = oit->second.row_frag;
              reuse_rf = true;
            }
          }
        }
        if (!reuse_rf) {
          rf.var = fresh("rf_");
          rf.rows = rt.getDimSize(0);
          rf.grid = rf_grid;
          body_ << indent_ << "float " << rf.var << "[" << rf.grid.tm_w << "];\n";
        }
        if (rf.grid.wm_cnt < num_waves_)
          body_ << indent_ << "if (_w < " << rf.grid.wm_cnt << ") {\n";
        else
          body_ << indent_ << "{\n";
        body_ << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << rf.grid.tm_w << "; ++_ti) {\n"
              << indent_ << "    const int32_t _row = (_w * " << rf.grid.tm_w << " + _ti) * 16 + _lrc;\n";
        bool ok = true;
        std::string ti_s = "_ti";
        SmallVector<std::string, 4> opnds;
        for (Value ov : op->getOperands()) {
          opnds.push_back(eval_elem(ov, "_row", "0", ok, &ti_s));
          if (!ok) return false;
        }
        std::string expr = render_alu_math(op, opnds);
        if (expr.empty()) return false;
        body_ << indent_ << "    " << rf.var << "[_ti] = (_row < " << rf.rows << ") ? static_cast<float>(" << expr << ") : 0.0f;\n"
              << indent_ << "  }\n"
              << indent_ << "}\n";
        ValRepr vr;
        vr.kind = ValRepr::RowFrag;
        vr.row_frag = rf;
        vr.elem_ty = rt.getElementType();
        vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
        val_map_[res] = vr;
        return true;
      }

      // General register-resident 2D ColContig Frag pointwise/select evaluation (`0 B` LDS).
      if (rt.getRank() == 2 && frag_pointwise_vals_.contains(res)) {
        WaveGrid wg = choose_wave_grid(rt.getDimSize(0), rt.getDimSize(1), true, num_waves_);
        FragDesc dst;
        bool reuse_frag = false;
        for (Value ov : op->getOperands()) {
          if (auto oit = val_map_.find(ov);
              oit != val_map_.end() && oit->second.kind == ValRepr::Frag &&
              oit->second.frag.layout == FragLayout::ColContig) {
            wg = oit->second.frag.grid;
            if ((ov.hasOneUse() || is_dead_after(ov, op)) && !reuse_frag &&
                oit->second.frag.rows == rt.getDimSize(0) &&
                oit->second.frag.cols == rt.getDimSize(1)) {
              dst = oit->second.frag;
              reuse_frag = true;
            }
          }
        }
        if (!reuse_frag) {
          dst.var = fresh("frag_");
          dst.grid = wg;
          dst.rows = rt.getDimSize(0);
          dst.cols = rt.getDimSize(1);
          dst.layout = FragLayout::ColContig;
          body_ << indent_ << "f32x4 " << dst.var << "[" << wg.tm_w << "][" << wg.tn_w << "];\n";
        }
        const int64_t act_w = wg.wm_cnt * wg.wn_cnt;
        if (act_w < num_waves_)
          body_ << indent_ << "if (_w < " << act_w << ") {\n";
        else
          body_ << indent_ << "{\n";
        body_ << indent_ << "  const int32_t _wm = _w / " << wg.wn_cnt << ", _wn = _w % " << wg.wn_cnt << ";\n"
              << indent_ << "  #pragma unroll\n"
              << indent_ << "  for (int _ti = 0; _ti < " << wg.tm_w << "; ++_ti) {\n"
              << indent_ << "    const int32_t _row = " << frag_row_expr(dst, "_wm", "_ti") << ";\n"
              << indent_ << "    #pragma unroll\n"
              << indent_ << "    for (int _tj = 0; _tj < " << wg.tn_w << "; ++_tj) {\n"
              << indent_ << "      #pragma unroll\n"
              << indent_ << "      for (int _k = 0; _k < 4; ++_k) {\n"
              << indent_ << "        const int32_t _col = " << frag_col_expr(dst, "_wn", "_tj") << ";\n";
        bool ok = true;
        std::string ti_s = "_ti", tj_s = "_tj", k_s = "_k";
        SmallVector<std::string, 4> opnds;
        for (Value ov : op->getOperands()) {
          opnds.push_back(eval_elem(ov, "_row", "_col", ok, &ti_s, &tj_s, &k_s));
          if (!ok) return false;
        }
        std::string expr = render_alu_math(op, opnds);
        if (expr.empty()) return false;
        body_ << indent_ << "        " << dst.var << "[_ti][_tj][_k] = static_cast<float>(" << expr << ");\n"
              << indent_ << "      }\n"
              << indent_ << "    }\n"
              << indent_ << "  }\n"
              << indent_ << "}\n";
        ValRepr vr;
        vr.kind = ValRepr::Frag;
        vr.frag = dst;
        vr.elem_ty = rt.getElementType();
        vr.shape.assign(rt.getShape().begin(), rt.getShape().end());
        val_map_[res] = vr;
        return true;
      }

      // Check for `acc + dot(...)` pattern fused in-place into FragTile!
      if (auto addf = mlir::dyn_cast<arith::AddFOp>(op)) {
        Value matched_dot;
        if (loop_acc_in_place_add_dot_.count(addf.getRhs())) matched_dot = addf.getRhs();
        else if (loop_acc_in_place_add_dot_.count(addf.getLhs())) matched_dot = addf.getLhs();
        if (matched_dot && val_map_.count(matched_dot)) {
          val_map_[res] = val_map_[matched_dot];
          return true;
        }
      }

      // Fuse single-use `FragTile * scalar` (e.g. `scores = tl.dot(q, k.T) * sm_scale`) in-place!
      if (auto mulf = mlir::dyn_cast<arith::MulFOp>(op)) {
        auto try_frag_scale = [&](Value fv, Value sv) -> bool {
          auto fit = val_map_.find(fv);
          if (fit == val_map_.end() || fit->second.kind != ValRepr::Frag || !fv.hasOneUse())
            return false;
          if (!is_2d_scalar_invariant(sv)) return false;
          bool ok = true;
          std::string se = eval_elem(sv, "0", "0", ok);
          if (!ok) return false;
          const FragDesc &f = fit->second.frag;
          std::string sfv = fresh("_fsc_");
          body_ << indent_ << "const float " << sfv << " = static_cast<float>(" << se << ");\n"
                << indent_ << "if (_w < " << (f.grid.wm_cnt * f.grid.wn_cnt) << ") {\n"
                << indent_ << "  #pragma unroll\n"
                << indent_ << "  for (int _ti = 0; _ti < " << f.grid.tm_w << "; ++_ti)\n"
                << indent_ << "    #pragma unroll\n"
                << indent_ << "    for (int _tj = 0; _tj < " << f.grid.tn_w << "; ++_tj)\n"
                << indent_ << "      #pragma unroll\n"
                << indent_ << "      for (int _k = 0; _k < 4; ++_k) " << f.var << "[_ti][_tj][_k] *= " << sfv << ";\n"
                << indent_ << "}\n";
          val_map_[res] = fit->second;
          return true;
        };
        if (try_frag_scale(mulf.getLhs(), mulf.getRhs()) ||
            try_frag_scale(mulf.getRhs(), mulf.getLhs()))
          return true;
      }

      // Check for pointwise/cast wrapping a `FragTile` before `scf.yield` or `StoreOp` or next `DotOp`.
      // (Note: `MulF(FragTile, row_bcast)` has `FragTile` operand -> preserve FragTile lazily OR materialize if non-frag user.)
      Value scaled_fv, scale_1d;
      if (match_frag_row_scale(res, scaled_fv, scale_1d)) {
        // Leave it in val_map_ as Lazy ONLY if its user is DotOp or StoreOp!
        bool frag_user_ok = true;
        for (Operation *u : res.getUsers()) {
          if (!mlir::isa<thl::DotOp, thl::StoreOp, arith::TruncFOp>(u)) frag_user_ok = false;
        }
        if (frag_user_ok) return true;
      }

      // General 1D/2D tensor ALU op -> materialize operands if FragTile, then emit into LDS!
      if (rt.getRank() == 1) {
        bool ok = true;
        // Materialize any 1D operand not yet in LDS/Inline? Wait: eval_elem handles scalar/1D ALU inline!
        LdsSlot out_s = materialize_1d_to_lds(res, rt.getDimSize(0), ok);
        if (!ok) {
          error_ = std::string("Failed 1D op materialization: ") + op->getName().getStringRef().str();
          return false;
        }
        (void)out_s;
        return true;
      }
      if (rt.getRank() == 2) {
        // Ensure any operand that is a FragTile gets flushed to LDS first.
        for (Value ov : op->getOperands()) {
          auto oit = val_map_.find(ov);
          if (oit != val_map_.end() && oit->second.kind == ValRepr::Frag) {
            LdsSlot tmp;
            if (!materialize_to_lds(ov, tmp)) return false;
          }
        }
        LdsSlot out_s;
        if (!materialize_to_lds(res, out_s)) {
          error_ = std::string("Failed 2D op materialization: ") + op->getName().getStringRef().str();
          return false;
        }
        (void)out_s;
        return true;
      }
    }

    error_ = std::string("Unhandled op in HipTilePipelineTranslator: ") + op->getName().getStringRef().str();
    return false;
  }
};

} // namespace

std::optional<TranslateResult> try_translate_hip_tile_pipeline_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts) {
  if (auto r = try_emit_structured_attn_func(entry, spec, opts))
    return r;
  if (auto r = try_emit_structured_moe_func(entry, spec, opts))
    return r;
  if (auto r = try_emit_structured_conv_mhc_func(entry, spec, opts))
    return r;
  if (auto r = try_emit_structured_gemm_func(entry, spec, opts))
    return r;
  bool has_dot = false;
  entry.walk([&](thl::DotOp) { has_dot = true; });
  if (!has_dot) return std::nullopt;
  TilePipelineTranslator tr(entry, spec, opts);
  return tr.run();
}

} // namespace tenon::amd::detail
#endif
