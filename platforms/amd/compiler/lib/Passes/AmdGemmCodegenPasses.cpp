#include "tenon-amd/AmdExtractedPasses.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tenon::amd {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

// ---------------------------------------------------------------------------
// 1. Common Helpers & PassTelemetry v1 Serialization
// ---------------------------------------------------------------------------

int64_t align16_i64(int64_t v) { return ((v + 15) / 16) * 16; }

std::string to_lower_ascii(llvm::StringRef s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

std::string json_escape(llvm::StringRef s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
    case '\\': out += "\\\\"; break;
    case '"': out += "\\\""; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  return out;
}

std::optional<std::string> lookup_override(const CompileOptions &opts,
                                           llvm::StringRef prefix,
                                           llvm::StringRef key) {
  std::string qualified = (prefix + "." + key).str();
  auto it = opts.pass_overrides.find(qualified);
  if (it != opts.pass_overrides.end())
    return it->second;
  it = opts.pass_overrides.find(key.str());
  if (it != opts.pass_overrides.end())
    return it->second;
  return std::nullopt;
}

std::optional<int64_t> parse_override_i64(const CompileOptions &opts,
                                          llvm::StringRef prefix,
                                          llvm::StringRef key) {
  auto raw = lookup_override(opts, prefix, key);
  if (!raw.has_value() || raw->empty())
    return std::nullopt;
  char *endp = nullptr;
  long long parsed = std::strtoll(raw->c_str(), &endp, 0);
  if (endp != raw->c_str() && *endp == '\0')
    return static_cast<int64_t>(parsed);
  return std::nullopt;
}

bool has_override_true(const CompileOptions &opts, llvm::StringRef prefix,
                       llvm::StringRef key) {
  auto raw = lookup_override(opts, prefix, key);
  if (!raw.has_value())
    return false;
  std::string lo = to_lower_ascii(*raw);
  return lo == "1" || lo == "true" || lo == "yes" || lo == "on";
}

struct JsonKvField {
  std::string key;
  std::string rendered_val;
};

class PassEventBuilder {
public:
  explicit PassEventBuilder(llvm::StringRef pass_name)
      : pass_name_(pass_name.str()) {}

  void set_triggered(bool v) { triggered_ = v; }
  void set_ir_mutated(bool v) { ir_mutated_ = v; }
  void set_branch(llvm::StringRef b) { branch_ = b.str(); }
  void set_reason(llvm::StringRef r) { reason_ = r.str(); }

  void add_feature_i64(llvm::StringRef k, int64_t v) {
    features_.push_back({k.str(), std::to_string(v)});
  }
  void add_feature_bool(llvm::StringRef k, bool v) {
    features_.push_back({k.str(), v ? "true" : "false"});
  }
  void add_feature_str(llvm::StringRef k, llvm::StringRef v) {
    features_.push_back({k.str(), "\"" + json_escape(v) + "\""});
  }

  void add_delta_i64(llvm::StringRef k, int64_t v) {
    ir_delta_.push_back({k.str(), std::to_string(v)});
  }
  void add_delta_bool(llvm::StringRef k, bool v) {
    ir_delta_.push_back({k.str(), v ? "true" : "false"});
  }
  void add_delta_str(llvm::StringRef k, llvm::StringRef v) {
    ir_delta_.push_back({k.str(), "\"" + json_escape(v) + "\""});
  }

  std::string build_json() const {
    std::ostringstream oss;
    oss << "{\"pass\":\"" << json_escape(pass_name_) << "\","
        << "\"triggered\":" << (triggered_ ? "true" : "false") << ","
        << "\"ir_mutated\":" << (ir_mutated_ ? "true" : "false") << ","
        << "\"decision_branch\":\"" << json_escape(branch_) << "\","
        << "\"reason\":\"" << json_escape(reason_) << "\","
        << "\"features\":{";
    append_obj(oss, features_);
    oss << "},\"ir_delta\":{";
    append_obj(oss, ir_delta_);
    oss << "}}";
    return oss.str();
  }

private:
  static void append_obj(std::ostringstream &oss,
                         const std::vector<JsonKvField> &items) {
    for (size_t i = 0; i < items.size(); ++i) {
      if (i > 0)
        oss << ",";
      oss << "\"" << json_escape(items[i].key) << "\":"
          << items[i].rendered_val;
    }
  }

  std::string pass_name_;
  bool triggered_ = false;
  bool ir_mutated_ = false;
  std::string branch_ = "not_applicable";
  std::string reason_ = "not_dense_mfma_gemm";
  std::vector<JsonKvField> features_;
  std::vector<JsonKvField> ir_delta_;
};

void append_pass_event(func::FuncOp func, const PassEventBuilder &ev) {
  Builder b(func.getContext());
  SmallVector<Attribute, 16> entries;
  if (auto existing = func->getAttrOfType<ArrayAttr>("tenon.pass_events")) {
    for (Attribute attr : existing)
      entries.push_back(attr);
  }
  entries.push_back(b.getStringAttr(ev.build_json()));
  func->setAttr("tenon.pass_events", b.getArrayAttr(entries));
}

// ---------------------------------------------------------------------------
// 2. Pure MLIR Dense GEMM Structural Analysis (Zero lifted_op dependence)
// ---------------------------------------------------------------------------

bool is_fp8_elem_type(Type ty) {
  if (!ty)
    return false;
  if (mlir::isa<Float8E4M3FNUZType, Float8E4M3FNType>(ty))
    return true;
  std::string s;
  llvm::raw_string_ostream os(s);
  ty.print(os);
  os.flush();
  return s.find("f8E4M3") != std::string::npos;
}

std::string mlir_dtype_tag(Type ty) {
  if (ty.isBF16())
    return "bf16";
  if (ty.isF16())
    return "f16";
  if (ty.isF32())
    return "f32";
  if (is_fp8_elem_type(ty))
    return "fp8";
  return "other";
}

std::optional<int64_t> get_const_i64(Value v) {
  if (!v)
    return std::nullopt;
  if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
    return c.value();
  if (auto ci = v.getDefiningOp<arith::ConstantIndexOp>())
    return ci.value();
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(co.getValue()))
      return ia.getInt();
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue());
        da && da.isSplat()) {
      if (auto ia = mlir::dyn_cast<IntegerAttr>(da.getSplatValue<Attribute>()))
        return ia.getInt();
    }
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp,
                  thl::SplatOp, thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return get_const_i64(op->getOperand(0));
    }
  }
  return std::nullopt;
}

int64_t resolve_memref_arg_idx(func::FuncOp func, Value v, int depth = 8) {
  if (!v || depth < 0)
    return -1;
  if (auto ba = mlir::dyn_cast<BlockArgument>(v)) {
    if (ba.getOwner() == &func.getBody().front())
      return static_cast<int64_t>(ba.getArgNumber());
    return -1;
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<memref::CastOp, UnrealizedConversionCastOp>(op) &&
        op->getNumOperands() > 0) {
      return resolve_memref_arg_idx(func, op->getOperand(0), depth - 1);
    }
  }
  return -1;
}

bool peel_dot_operand(Value v, thl::LoadOp &out_load, int &out_swaps) {
  out_swaps = 0;
  for (int step = 0; step < 16 && v; ++step) {
    if (auto lo = v.getDefiningOp<thl::LoadOp>()) {
      out_load = lo;
      return true;
    }
    if (auto pm = v.getDefiningOp<thl::PermuteOp>()) {
      auto dims = pm.getDims();
      if (dims.size() != 2 || dims[0] != 1 || dims[1] != 0)
        return false;
      out_swaps ^= 1;
      v = pm.getInput();
      continue;
    }
    if (auto tr = v.getDefiningOp<arith::TruncFOp>()) {
      v = tr.getOperand();
      continue;
    }
    if (auto ex = v.getDefiningOp<arith::ExtFOp>()) {
      v = ex.getOperand();
      continue;
    }
    break;
  }
  return false;
}

bool contains_op_pred(Value root, llvm::function_ref<bool(Operation *)> pred,
                      int depth = 10) {
  if (!root || depth < 0)
    return false;
  if (auto *op = root.getDefiningOp()) {
    if (pred(op))
      return true;
    for (Value ov : op->getOperands()) {
      if (contains_op_pred(ov, pred, depth - 1))
        return true;
    }
  }
  return false;
}

// Check if the `target_axis` (0 = row, 1 = col) in a 2D offset tensor has
// unit multiplier (1) relative to its `tenon_hl.arange`.
// When `allow_dynamic_stride` is true, an opaque runtime scalar stride (e.g.
// `stride_ak` / `stride_bk`, checked at runtime in HIP) is treated as
// potentially unit-contiguous.
bool is_2d_axis_unit_contig(Value off_val, int target_axis,
                            bool allow_dynamic_stride = false) {
  if (!off_val)
    return false;
  SmallVector<Value, 16> wl{off_val};
  llvm::DenseSet<Value> seen;
  bool saw_axis_term = false;
  bool unit_stride = true;

  auto depends_on_axis_expand = [](Value v, int axis) -> bool {
    bool found = false;
    SmallVector<Value, 12> q{v};
    llvm::DenseSet<Value> vis;
    while (!q.empty()) {
      Value cur = q.pop_back_val();
      if (!vis.insert(cur).second)
        continue;
      if (auto *op = cur.getDefiningOp()) {
        if (auto ed = mlir::dyn_cast<thl::ExpandDimsOp>(op)) {
          int varying = (ed.getAxis() == 0) ? 1 : 0;
          if (varying == axis)
            found = true;
        }
        for (Value o : op->getOperands())
          q.push_back(o);
      }
    }
    return found;
  };

  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    if (auto add = cur.getDefiningOp<arith::AddIOp>()) {
      wl.push_back(add.getLhs());
      wl.push_back(add.getRhs());
      continue;
    }
    if (auto sub = cur.getDefiningOp<arith::SubIOp>()) {
      wl.push_back(sub.getLhs());
      wl.push_back(sub.getRhs());
      continue;
    }
    if (auto bc = cur.getDefiningOp<thl::BroadcastOp>()) {
      wl.push_back(bc.getInput());
      continue;
    }
    if (auto mul = cur.getDefiningOp<arith::MulIOp>()) {
      bool l_rng = contains_op_pred(
          mul.getLhs(), [](Operation *o) { return mlir::isa<thl::ArangeOp>(o); }, 8);
      bool r_rng = contains_op_pred(
          mul.getRhs(), [](Operation *o) { return mlir::isa<thl::ArangeOp>(o); }, 8);
      if (l_rng != r_rng) {
        Value rng_side = l_rng ? mul.getLhs() : mul.getRhs();
        Value st_side = l_rng ? mul.getRhs() : mul.getLhs();
        if (depends_on_axis_expand(rng_side, target_axis)) {
          saw_axis_term = true;
          auto c = get_const_i64(st_side);
          if (c) {
            if (*c != 1)
              unit_stride = false;
          } else if (!allow_dynamic_stride) {
            unit_stride = false;
          }
        }
        continue;
      }
    }
    if (contains_op_pred(
            cur, [](Operation *o) { return mlir::isa<thl::ArangeOp>(o); }, 8) &&
        depends_on_axis_expand(cur, target_axis)) {
      saw_axis_term = true;
    }
  }
  return saw_axis_term && unit_stride;
}

struct DenseGemmInfo {
  bool is_dense_gemm = false;
  std::string skip_reason = "not_dense_mfma_gemm";

  func::FuncOp func;
  scf::ForOp k_loop;
  thl::DotOp dot;
  thl::LoadOp ld_a;
  thl::LoadOp ld_b;
  Operation *store_op = nullptr; // thl::StoreOp or thl::AtomicAddOp

  std::string dtype = "f16";
  std::string out_dtype = "f16";
  int64_t elem_bytes = 2;
  bool is_fp8 = false;
  bool is_bf16 = false;

  int64_t orig_bm = 128;
  int64_t orig_bn = 128;
  int64_t orig_bk = 32;
  int64_t k_step = 32;

  bool auto_tile = false;
  bool has_tile_spec = false;
  bool grid_2d = false;
  bool trans_a = false;
  bool trans_b = false;
  bool a_k_contig = true;
  bool b_k_contig = true;

  // Shape estimates (0 if unknown symbolic)
  int64_t m_est = 0;
  int64_t n_est = 0;
  int64_t k_est = 0;
  std::string m_regime;
  std::string n_regime;
  std::string k_regime;

  // Arg indices
  int64_t ptr_a_arg = -1;
  int64_t ptr_b_arg = -1;
  int64_t ptr_c_arg = -1;
  int64_t ptr_bias_arg = -1;
  int64_t ptr_residual_arg = -1;
  int64_t ptr_scale_a_arg = -1;
  int64_t ptr_scale_b_arg = -1;

  int64_t a_align = 16;
  int64_t b_align = 16;
  int64_t c_align = 16;
  int64_t k_divisible_by = 1;

  // Epilogue analysis
  bool has_epilogue = false;
  bool has_ssa_epilogue = false;
  std::vector<std::string> epilogue_ops;
};

int64_t get_arg_align(func::FuncOp func, int64_t idx) {
  if (idx < 0 || idx >= static_cast<int64_t>(func.getNumArguments()))
    return 4;
  if (auto ia = func.getArgAttrOfType<IntegerAttr>(static_cast<unsigned>(idx),
                                                   "tenon.align")) {
    return std::max<int64_t>(1, ia.getInt());
  }
  return 16;
}

DenseGemmInfo analyze_dense_gemm(func::FuncOp func) {
  DenseGemmInfo info;
  info.func = func;
  if (!func || func.isDeclaration() || func.getBody().empty()) {
    info.skip_reason = "empty_or_decl";
    return info;
  }
  if (func->hasAttr("tenon.conv2d_schedule") ||
      func->hasAttr("amd.implicit_gemm_plan")) {
    info.skip_reason = "conv2d_implicit_gemm_excluded";
    return info;
  }

  bool has_disallowed_op = false;
  int64_t dot_count = 0;
  int64_t store_count = 0;
  int64_t outer_for_count = 0;
  thl::DotOp found_dot;
  Operation *found_store = nullptr;
  thl::EpilogueFuseOp found_epi_fuse;

  func.walk([&](Operation *op) {
    if (mlir::isa<thl::GroupedGemmOp, thl::GroupedOffsetsGuardOp,
                  thl::FlashAttentionOp, thl::ImplicitGemmConvOp,
                  thl::ImplicitConvMapOp, thl::RecurrenceStepOp,
                  thl::WelfordNormOp, thl::OnlineSoftmaxOp, thl::ReduceOp,
                  thl::StructurePruneOp, thl::TileMatmulOp,
                  thl::QuantDotOp>(op)) {
      has_disallowed_op = true;
    } else if (auto d = mlir::dyn_cast<thl::DotOp>(op)) {
      ++dot_count;
      found_dot = d;
    } else if (mlir::isa<thl::StoreOp, thl::AtomicAddOp>(op)) {
      ++store_count;
      found_store = op;
    } else if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) {
      found_epi_fuse = ef;
    } else if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op)) {
      if (pid.getAxis() >= 1)
        info.grid_2d = true;
    }
  });

  if (has_disallowed_op) {
    info.skip_reason = "non_dense_gemm_dialect_op";
    return info;
  }
  if (dot_count != 1 || !found_dot) {
    info.skip_reason = "dot_count_not_1";
    return info;
  }

  // Require the single DotOp to live directly inside a top-level scf::ForOp
  // with no enclosing scf::IfOp (cleanly separating dense GEMM from MoE).
  auto k_loop = mlir::dyn_cast<scf::ForOp>(found_dot->getParentOp());
  if (!k_loop || k_loop->getParentOp() != func.getOperation()) {
    info.skip_reason = "dot_not_in_top_level_k_loop";
    return info;
  }
  for (Operation &top_op : func.getBody().front().getOperations()) {
    if (mlir::isa<scf::ForOp>(top_op))
      ++outer_for_count;
  }
  if (outer_for_count != 1) {
    info.skip_reason = "multiple_top_level_loops";
    return info;
  }
  if (k_loop.getInitArgs().size() != 1 || k_loop.getNumResults() != 1) {
    info.skip_reason = "k_loop_iter_args_not_1";
    return info;
  }
  bool k_loop_has_div_rem = false;
  k_loop.walk([&](Operation *op) {
    if (mlir::isa<arith::DivSIOp, arith::FloorDivSIOp, arith::RemSIOp,
                  arith::DivUIOp, arith::RemUIOp>(op)) {
      k_loop_has_div_rem = true;
    }
  });
  if (k_loop_has_div_rem) {
    info.skip_reason = "non_affine_k_loop_div_rem";
    return info;
  }

  // Check element types: strictly f16 / bf16 / fp8 (leave f32 to KB translator).
  auto a_rt = mlir::dyn_cast<RankedTensorType>(found_dot.getLhs().getType());
  auto b_rt = mlir::dyn_cast<RankedTensorType>(found_dot.getRhs().getType());
  auto c_rt = mlir::dyn_cast<RankedTensorType>(found_dot.getResult().getType());
  if (!a_rt || !b_rt || !c_rt || a_rt.getRank() != 2 || b_rt.getRank() != 2) {
    info.skip_reason = "dot_not_rank2";
    return info;
  }
  Type a_et = a_rt.getElementType();
  Type b_et = b_rt.getElementType();
  if (a_et.isF32() || b_et.isF32()) {
    info.skip_reason = "fp32_gemm_left_to_kb";
    return info;
  }
  const std::string a_tag = mlir_dtype_tag(a_et);
  const std::string b_tag = mlir_dtype_tag(b_et);
  if ((a_tag != "f16" && a_tag != "bf16" && a_tag != "fp8") ||
      a_tag != b_tag) {
    info.skip_reason = "unsupported_dot_dtype";
    return info;
  }
  const int64_t orig_bm = a_rt.getDimSize(0);
  const int64_t orig_bk = a_rt.getDimSize(1);
  const int64_t orig_bn = b_rt.getDimSize(1);
  if (orig_bm < 16 || orig_bn < 16 || orig_bk < 16) {
    info.skip_reason = "tile_smaller_than_mfma16";
    return info;
  }

  int a_swaps = 0, b_swaps = 0;
  thl::LoadOp ld_a, ld_b;
  if (!peel_dot_operand(found_dot.getLhs(), ld_a, a_swaps) ||
      !peel_dot_operand(found_dot.getRhs(), ld_b, b_swaps)) {
    info.skip_reason = "dot_operands_not_traced_to_loads";
    return info;
  }
  int64_t a_arg = resolve_memref_arg_idx(func, ld_a.getBase());
  int64_t b_arg = resolve_memref_arg_idx(func, ld_b.getBase());
  if (a_arg < 0 || b_arg < 0) {
    info.skip_reason = "unresolved_ab_memrefs";
    return info;
  }
  if (store_count != 1 || !found_store ||
      found_store->getParentOp() != func.getOperation()) {
    info.skip_reason = "missing_single_postloop_store";
    return info;
  }
  Value store_base = isa<thl::StoreOp>(found_store)
                         ? cast<thl::StoreOp>(found_store).getBase()
                         : cast<thl::AtomicAddOp>(found_store).getBase();
  int64_t c_arg = resolve_memref_arg_idx(func, store_base);
  if (c_arg < 0) {
    info.skip_reason = "unresolved_c_memref";
    return info;
  }
  auto c_mr = mlir::dyn_cast<MemRefType>(func.getArgument(c_arg).getType());
  if (!c_mr) {
    info.skip_reason = "c_not_memref";
    return info;
  }
  std::string c_tag = mlir_dtype_tag(c_mr.getElementType());
  if (c_tag == "other") {
    info.skip_reason = "unsupported_c_dtype";
    return info;
  }

  info.is_dense_gemm = true;
  info.skip_reason.clear();
  info.k_loop = k_loop;
  info.dot = found_dot;
  info.ld_a = ld_a;
  info.ld_b = ld_b;
  info.store_op = found_store;
  info.dtype = a_tag;
  info.out_dtype = c_tag;
  info.is_fp8 = (a_tag == "fp8");
  info.is_bf16 = (a_tag == "bf16");
  info.elem_bytes = info.is_fp8 ? 1 : 2;
  info.orig_bm = orig_bm;
  info.orig_bn = orig_bn;
  info.orig_bk = orig_bk;
  info.k_step = get_const_i64(k_loop.getStep()).value_or(orig_bk);
  info.ptr_a_arg = a_arg;
  info.ptr_b_arg = b_arg;
  info.ptr_c_arg = c_arg;
  info.a_align = get_arg_align(func, a_arg);
  info.b_align = get_arg_align(func, b_arg);
  info.c_align = get_arg_align(func, c_arg);

  // Transpose & contiguity from IR structure
  info.trans_a = (a_swaps == 1);
  info.a_k_contig =
      is_2d_axis_unit_contig(ld_a.getOffset(), a_swaps == 1 ? 0 : 1, true);
  if (b_swaps == 1) {
    info.trans_b = true;
    info.b_k_contig = is_2d_axis_unit_contig(ld_b.getOffset(), 1, true);
  } else {
    // Check if B was loaded directly as [BK, BN] with K on axis 0 unit-contiguous
    bool k_axis0_contig = is_2d_axis_unit_contig(ld_b.getOffset(), 0, false);
    bool n_axis1_contig = is_2d_axis_unit_contig(ld_b.getOffset(), 1, false);
    if (k_axis0_contig && !n_axis1_contig) {
      info.trans_b = true;
      info.b_k_contig = true;
    } else {
      info.trans_b = false;
      info.b_k_contig = false;
    }
  }

  // Auto-tile & tile_spec hints
  info.auto_tile = func->hasAttr("tenon.auto_tile");
  info.has_tile_spec = func->hasAttr("tenon.mfma_layout");
  auto ce = func->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  if (ce) {
    if (auto ba = ce.getAs<BoolAttr>("AUTO_SCHEDULE"); ba && ba.getValue())
      info.auto_tile = true;
    for (const char *k : {"BM", "BN", "BK", "BLOCK_M", "BLOCK_N", "BLOCK_K"}) {
      if (auto ia = ce.getAs<IntegerAttr>(k); ia && ia.getInt() == 0)
        info.auto_tile = true;
    }
    if (!info.trans_b) {
      bool ce_tb = false;
      if (auto tb = ce.getAs<IntegerAttr>("TRANS_B"); tb && tb.getInt() != 0)
        ce_tb = true;
      else if (auto tbb = ce.getAs<BoolAttr>("TRANS_B"); tbb && tbb.getValue())
        ce_tb = true;
      if (ce_tb) {
        info.trans_b = true;
        info.b_k_contig = is_2d_axis_unit_contig(ld_b.getOffset(), 0, true);
      }
    }
    if (auto m_ce = ce.getAs<IntegerAttr>("M"))
      info.m_est = m_ce.getInt();
    if (auto n_ce = ce.getAs<IntegerAttr>("N"))
      info.n_est = n_ce.getInt();
    if (auto k_ce = ce.getAs<IntegerAttr>("K"))
      info.k_est = k_ce.getInt();
  }

  // Shape bucket / bounds estimation
  if (auto sb = func->getAttrOfType<DictionaryAttr>("tenon.shape_bucket")) {
    if (auto sa = sb.getAs<StringAttr>("m_regime"))
      info.m_regime = sa.getValue().str();
    if (auto sa = sb.getAs<StringAttr>("n_regime"))
      info.n_regime = sa.getValue().str();
    if (auto sa = sb.getAs<StringAttr>("k_regime"))
      info.k_regime = sa.getValue().str();
    if (auto ia = sb.getAs<IntegerAttr>("m_tiles128"); ia && info.m_est == 0)
      info.m_est = ia.getInt() * 128;
    if (auto ia = sb.getAs<IntegerAttr>("n_tiles128"); ia && info.n_est == 0)
      info.n_est = ia.getInt() * 128;
  }
  if (auto kc = get_const_i64(k_loop.getUpperBound()); kc && info.k_est == 0)
    info.k_est = *kc;
  if (auto ba = mlir::dyn_cast<BlockArgument>(k_loop.getUpperBound())) {
    if (ba.getOwner() == &func.getBody().front()) {
      if (auto dv = func.getArgAttrOfType<IntegerAttr>(ba.getArgNumber(),
                                                       "tenon.divisible_by"))
        info.k_divisible_by = std::max<int64_t>(1, dv.getInt());
    }
  }

  // Analyze SSA epilogue chain between k_loop result and store_op
  Value stored_val = isa<thl::StoreOp>(found_store)
                         ? cast<thl::StoreOp>(found_store).getValue()
                         : cast<thl::AtomicAddOp>(found_store).getValue();
  Value k_res = k_loop.getResult(0);
  auto peel_trivial = [&](Value v) -> Value {
    while (v) {
      if (auto tr = v.getDefiningOp<arith::TruncFOp>()) {
        v = tr.getOperand();
        continue;
      }
      if (auto ex = v.getDefiningOp<arith::ExtFOp>()) {
        v = ex.getOperand();
        continue;
      }
      if (auto ef = v.getDefiningOp<thl::EpilogueFuseOp>()) {
        v = ef.getAcc();
        continue;
      }
      break;
    }
    return v;
  };

  Value root = peel_trivial(stored_val);
  if (root != k_res) {
    info.has_epilogue = true;
    info.has_ssa_epilogue = true;
    // Walk backward from `root` stopping at `k_res` (and EpilogueFuseOp(k_res))
    SmallVector<Value, 32> wl{root};
    llvm::DenseSet<Value> visited;
    bool has_add = false, has_max = false, has_tanh = false, has_erf = false;
    bool has_exp = false, has_div = false, has_mul = false, has_cmp = false;
    int64_t scale_loads = 0;
    while (!wl.empty()) {
      Value cur = wl.pop_back_val();
      if (!visited.insert(cur).second)
        continue;
      if (cur == k_res)
        continue;
      Operation *op = cur.getDefiningOp();
      if (!op)
        continue;
      if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) {
        if (ef.getAcc() == k_res)
          continue;
      }
      if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
        int64_t arg_i = resolve_memref_arg_idx(func, lo.getBase());
        auto rt = mlir::dyn_cast<RankedTensorType>(lo.getResult().getType());
        if (!rt || rt.getRank() == 0) {
          if (scale_loads == 0)
            info.ptr_scale_a_arg = arg_i;
          else if (scale_loads == 1)
            info.ptr_scale_b_arg = arg_i;
          ++scale_loads;
        } else if (rt.getRank() == 2) {
          auto sh = rt.getShape();
          if (sh[0] == 1)
            info.ptr_bias_arg = arg_i;
          else
            info.ptr_residual_arg = arg_i;
        } else if (rt.getRank() == 1) {
          info.ptr_bias_arg = arg_i;
        }
        continue;
      }
      if (mlir::isa<arith::AddFOp>(op))
        has_add = true;
      else if (mlir::isa<arith::MulFOp>(op))
        has_mul = true;
      else if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(op))
        has_max = true;
      else if (mlir::isa<math::TanhOp>(op))
        has_tanh = true;
      else if (mlir::isa<math::ErfOp>(op))
        has_erf = true;
      else if (mlir::isa<math::ExpOp, math::Exp2Op>(op))
        has_exp = true;
      else if (mlir::isa<arith::DivFOp>(op))
        has_div = true;
      else if (mlir::isa<arith::CmpFOp>(op))
        has_cmp = true;
      for (Value ov : op->getOperands())
        wl.push_back(ov);
    }
    if (scale_loads > 0 && has_mul)
      info.epilogue_ops.push_back("scale_ab");
    if (info.ptr_bias_arg >= 0 && has_add)
      info.epilogue_ops.push_back("add_bias");
    if (info.ptr_residual_arg >= 0 && has_add)
      info.epilogue_ops.push_back("add_residual");
    if (has_tanh || has_erf)
      info.epilogue_ops.push_back("gelu");
    else if (has_exp && has_div)
      info.epilogue_ops.push_back(has_mul ? "silu" : "sigmoid");
    else if (has_max && !has_cmp)
      info.epilogue_ops.push_back("relu");
    else if (info.epilogue_ops.empty())
      info.epilogue_ops.push_back("custom_ssa");
  } else if (found_epi_fuse) {
    for (Attribute a : found_epi_fuse.getDagOps()) {
      if (auto sa = mlir::dyn_cast<StringAttr>(a)) {
        std::string s = sa.getValue().str();
        if (!s.empty() && s != "none")
          info.epilogue_ops.push_back(s);
      }
    }
    if (!info.epilogue_ops.empty()) {
      info.has_epilogue = true;
      for (const auto &s : info.epilogue_ops) {
        if ((s == "add_bias" || s == "bias") && info.ptr_bias_arg < 0) {
          for (unsigned i = 0; i < func.getNumArguments(); ++i) {
            if (mlir::isa<MemRefType>(func.getArgument(i).getType()) &&
                static_cast<int64_t>(i) != a_arg &&
                static_cast<int64_t>(i) != b_arg &&
                static_cast<int64_t>(i) != c_arg) {
              info.ptr_bias_arg = static_cast<int64_t>(i);
              break;
            }
          }
        }
      }
    }
  }

  return info;
}

// ---------------------------------------------------------------------------
// 3. Pass 1: AmdXcdSwizzlePass ("amd-xcd-swizzle")
// ---------------------------------------------------------------------------

struct AmdXcdSwizzlePass
    : public PassWrapper<AmdXcdSwizzlePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdXcdSwizzlePass)
  AmdXcdSwizzlePass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdXcdSwizzlePass(const AmdXcdSwizzlePass &) = default;
  StringRef getArgument() const final { return "amd-xcd-swizzle"; }
  StringRef getDescription() const final {
    return "Analyze 2D GEMM tile loops and attach CDNA3 XCD L2 cache swizzle schedule";
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    Builder b(mod.getContext());
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      PassEventBuilder ev("amd-xcd-swizzle");
      DenseGemmInfo info = analyze_dense_gemm(func);
      if (!info.is_dense_gemm) {
        ev.set_triggered(false);
        ev.set_ir_mutated(false);
        ev.set_branch("not_applicable");
        ev.set_reason(info.skip_reason);
        append_pass_event(func, ev);
        continue;
      }

      const bool disable_all = has_override_true(opts_, "gemm", "disable_all");
      const bool disable_xcd =
          disable_all || has_override_true(opts_, "gemm", "disable_xcd_swizzle");
      const bool disable_xor =
          disable_all || has_override_true(opts_, "gemm", "disable_xor");
      const bool xor_b128 =
          !disable_xor && has_override_true(opts_, "gemm", "xor_b128");

      const bool xcd_remap = (spec_.xcd_count > 1) && !disable_xcd;
      const std::string lds_swizzle =
          disable_xor ? "pad4" : (xor_b128 ? "xor8_b128" : "xor8");

      int64_t def_group_m = 8;
      if (info.m_est > 0 && info.n_est > 0) {
        int64_t est_tiles_128 =
            ((info.m_est + 127) / 128) * ((info.n_est + 127) / 128);
        if (spec_.arch == AmdArch::Gfx942 &&
            est_tiles_128 <= spec_.compute_units && info.m_est <= 2048 &&
            info.n_est <= 2048) {
          def_group_m = 1;
        }
      }
      int64_t group_m =
          parse_override_i64(opts_, "gemm", "group_m").value_or(def_group_m);
      group_m = std::max<int64_t>(1, group_m);

      SmallVector<NamedAttribute, 8> attrs;
      attrs.push_back(b.getNamedAttr("group_m", b.getI64IntegerAttr(group_m)));
      attrs.push_back(b.getNamedAttr("xcd_remap", b.getBoolAttr(xcd_remap)));
      attrs.push_back(
          b.getNamedAttr("xcd_count", b.getI64IntegerAttr(spec_.xcd_count)));
      attrs.push_back(
          b.getNamedAttr("lds_swizzle", b.getStringAttr(lds_swizzle)));
      attrs.push_back(b.getNamedAttr("grid_2d", b.getBoolAttr(info.grid_2d)));
      attrs.push_back(b.getNamedAttr("m_est", b.getI64IntegerAttr(info.m_est)));
      attrs.push_back(b.getNamedAttr("n_est", b.getI64IntegerAttr(info.n_est)));
      attrs.push_back(b.getNamedAttr("k_est", b.getI64IntegerAttr(info.k_est)));
      func->setAttr("amd.xcd_swizzle", b.getDictionaryAttr(attrs));

      std::string branch =
          xcd_remap
              ? ("xcd" + std::to_string(spec_.xcd_count) + "_" + lds_swizzle)
              : ("linear_" + lds_swizzle);
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(branch);
      ev.set_reason(
          "Analyzed 2D GEMM grid linearization and attached CDNA XCD L2 swizzle & LDS XOR8 schedule");
      ev.add_feature_i64("group_m", group_m);
      ev.add_feature_bool("xcd_remap", xcd_remap);
      ev.add_feature_i64("xcd_count", spec_.xcd_count);
      ev.add_feature_str("lds_swizzle", lds_swizzle);
      ev.add_feature_bool("grid_2d", info.grid_2d);
      ev.add_feature_i64("m_est", info.m_est);
      ev.add_feature_i64("n_est", info.n_est);
      ev.add_delta_str("attr", "amd.xcd_swizzle");
      append_pass_event(func, ev);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// 4. Pass 2: AmdMfmaRegisterPlanPass ("amd-mfma-register-plan")
// ---------------------------------------------------------------------------

struct AmdMfmaRegisterPlanPass
    : public PassWrapper<AmdMfmaRegisterPlanPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdMfmaRegisterPlanPass)
  AmdMfmaRegisterPlanPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdMfmaRegisterPlanPass(const AmdMfmaRegisterPlanPass &) = default;
  StringRef getArgument() const final { return "amd-mfma-register-plan"; }
  StringRef getDescription() const final {
    return "Select CDNA2/3 MFMA instruction geometry and tied-AGPR register budget";
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    Builder b(mod.getContext());
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      PassEventBuilder ev("amd-mfma-register-plan");
      DenseGemmInfo info = analyze_dense_gemm(func);
      if (!info.is_dense_gemm) {
        ev.set_triggered(false);
        ev.set_ir_mutated(false);
        ev.set_branch("not_applicable");
        ev.set_reason(info.skip_reason);
        append_pass_event(func, ev);
        continue;
      }
      if (info.is_fp8 && !spec_.has_fp8_mfma) {
        ev.set_triggered(false);
        ev.set_ir_mutated(false);
        ev.set_branch("unsupported_fp8");
        ev.set_reason("target lacks native FP8 MFMA");
        append_pass_event(func, ev);
        continue;
      }

      const bool disable_all = has_override_true(opts_, "gemm", "disable_all");
      const bool disable_pipe =
          disable_all || has_override_true(opts_, "gemm", "disable_pipeline");
      const bool disable_xor =
          disable_all || has_override_true(opts_, "gemm", "disable_xor");
      const bool disable_cdna3_wide =
          disable_all || disable_pipe || disable_xor ||
          has_override_true(opts_, "gemm", "disable_cdna3_wide");

      // Only non-scale epilogues prevent pure no-epilogue wide path unless
      // handled cleanly; FP8 scale_ab is native to fp8_gfx942.
      bool has_non_scale_epi = false;
      for (const std::string &e : info.epilogue_ops) {
        if (e != "scale_ab")
          has_non_scale_epi = true;
      }

      auto is_small_m = (info.m_regime == "small" || info.m_regime == "le_192" ||
                         info.m_regime == "le_256");
      auto is_small_n = (info.n_regime == "small");
      auto is_med_m =
          (info.m_regime == "medium" || info.m_regime == "mid" ||
           info.m_regime == "le_768");
      auto is_med_n =
          (info.n_regime == "medium" || info.n_regime == "ge_1024");
      auto is_large_m =
          (info.m_regime == "large" || info.m_regime == "ge_2048");
      auto is_large_n =
          (info.n_regime == "large" || info.n_regime == "ge_2048" ||
           info.n_regime == "ge_4096");

      int64_t bm = info.orig_bm;
      int64_t bn = info.orig_bn;
      int64_t bk = info.orig_bk;
      int64_t wm = 2, wn = 2;
      bool cdna3_selected = false;

      if (info.auto_tile) {
        // MI300X CDNA3 macro-tile analytical occupancy/reuse model
        if (spec_.arch == AmdArch::Gfx942 && !has_non_scale_epi &&
            (info.is_fp8 || info.trans_b) && info.m_est > 0 && info.n_est > 0 &&
            !is_small_m && !is_small_n) {
          const int64_t bk_wide = info.is_fp8 ? 128 : 64;
          if (!info.is_fp8 && info.m_est <= 1024 && info.n_est <= 1024) {
            bm = 64;
            bn = 64;
            bk = 64;
            wm = 2;
            wn = 2;
            cdna3_selected = true;
          } else {
            struct Cand {
              int64_t bm, bn, wm, wn, occ;
            };
            constexpr Cand kCands[] = {
                {256, 224, 2, 2, 1},
                {256, 256, 2, 2, 1},
                {256, 192, 4, 1, 1},
                {128, 128, 2, 2, 2},
            };
            const int64_t cu_cnt = std::max<int64_t>(1, spec_.compute_units);
            constexpr double kAiRef = (256.0 * 224.0) / (256.0 + 224.0);
            double best_cost = 1e30;
            for (const auto &c : kCands) {
              const int64_t lds1 = (c.bm + c.bn) * bk_wide * info.elem_bytes;
              if (lds1 > spec_.hard_lds_bytes)
                continue;
              const int64_t tm_w = (c.bm / c.wm) / spec_.mfma_m;
              const int64_t tn_w = (c.bn / c.wn) / spec_.mfma_n;
              if (tm_w * tn_w * 4 > spec_.max_vgprs_per_thread)
                continue;
              const int64_t occ =
                  (lds1 <= spec_.occupancy_cliff_bytes) ? c.occ : 1;
              const int64_t tm = (info.m_est + c.bm - 1) / c.bm;
              const int64_t tn = (info.n_est + c.bn - 1) / c.bn;
              const int64_t tiles = tm * tn;
              const int64_t slots = cu_cnt * occ;
              const int64_t full_waves = tiles / slots;
              const int64_t rem = tiles % slots;
              const int64_t last_wgs =
                  (rem == 0) ? 0 : ((occ == 2 && rem > cu_cnt) ? 2 : 1);
              const double ai = double(c.bm * c.bn) / double(c.bm + c.bn);
              const double eff = std::min(1.0, std::pow(ai / kAiRef, 0.30));
              const double single_cost = double(c.bm * c.bn) / eff;
              const double full_cost =
                  (occ == 1) ? single_cost : (2.0 * single_cost / 1.04);
              const double last_cost =
                  (last_wgs == 0) ? 0.0
                                  : ((last_wgs == 1) ? single_cost : full_cost);
              const double reg_tie =
                  1.0 + 1e-4 * (double(c.bm * c.bn) / 65536.0);
              const double cost =
                  (double(full_waves) * full_cost + last_cost) * reg_tie;
              if (cost < best_cost) {
                best_cost = cost;
                bm = c.bm;
                bn = c.bn;
                bk = bk_wide;
                wm = c.wm;
                wn = c.wn;
                cdna3_selected = true;
              }
            }
          }
        }
        if (!cdna3_selected) {
          if (info.is_fp8) {
            bm = (is_large_m && is_large_n) ? 256 : 128;
            bn = (is_large_m && is_large_n) ? 224 : 128;
            bk = 128;
          } else if (is_small_m && is_small_n) {
            bm = 32;
            bn = 32;
            bk = 64;
          } else if (is_small_m) {
            bm = 32;
            bn = 64;
            bk = 64;
          } else if (is_small_n) {
            bm = 64;
            bn = 32;
            bk = 64;
          } else if (is_med_m && is_med_n) {
            bm = 64;
            bn = 64;
            bk = (spec_.arch == AmdArch::Gfx942 && info.trans_b &&
                  (info.k_regime == "medium" || info.k_regime == "large" ||
                   info.k_regime == "ge_1024" || info.k_regime == "ge_8192"))
                     ? 128
                     : 64;
          } else {
            bm = 128;
            bn = 128;
            bk = 64;
          }
        }
      } else {
        // Non-auto-tile (e.g. general_gemm_2d_kernel): preserve caller's BM/BN
        // so launched grid matches, while upgrading BK to 64 if tile_spec present.
        if (info.has_tile_spec && !info.is_fp8 && bm >= 64 && bn >= 64 &&
            bk < 64) {
          bk = 64;
        }
      }

      if (auto ov = parse_override_i64(opts_, "gemm", "bm"))
        bm = std::max<int64_t>(16, align16_i64(*ov));
      if (auto ov = parse_override_i64(opts_, "gemm", "bn"))
        bn = std::max<int64_t>(16, align16_i64(*ov));
      if (auto ov = parse_override_i64(opts_, "gemm", "bk"))
        bk = std::max<int64_t>(16, align16_i64(*ov));

      const int64_t mfma_m = spec_.mfma_m;
      const int64_t mfma_n = spec_.mfma_n;
      const int64_t mfma_k = info.is_fp8 ? spec_.mfma_fp8_k : spec_.mfma_k;

      if (!cdna3_selected) {
        if (bm == 256 && bn == 224 && spec_.arch == AmdArch::Gfx942) {
          wm = 2;
          wn = 2;
        } else if (bm >= 256 && bn >= 256) {
          wm = (spec_.arch == AmdArch::Gfx942 && !info.is_fp8) ? 4 : 2;
          wn = (spec_.arch == AmdArch::Gfx942 && !info.is_fp8) ? 2 : 4;
        } else if (bm * bn >= 256 * 128) {
          wm = (bm >= bn) ? 4 : 2;
          wn = (bm >= bn) ? 2 : 4;
        } else {
          wm = (bm >= 2 * mfma_m) ? 2 : 1;
          wn = (bn >= 2 * mfma_n) ? 2 : 1;
        }
      }
      if (auto nw = parse_override_i64(opts_, "gemm", "num_waves")) {
        if (*nw == 4 && bm >= 2 * mfma_m && bn >= 2 * mfma_n) {
          wm = 2;
          wn = 2;
        } else if (*nw == 2 && bm >= 2 * mfma_m) {
          wm = 2;
          wn = 1;
        }
      }
      if (auto wm_ov = parse_override_i64(opts_, "gemm", "waves_m"),
          wn_ov = parse_override_i64(opts_, "gemm", "waves_n");
          wm_ov && wn_ov && *wm_ov > 0 && *wn_ov > 0) {
        if (bm >= *wm_ov * mfma_m && bn >= *wn_ov * mfma_n &&
            ((bm / mfma_m) % *wm_ov) == 0 && ((bn / mfma_n) % *wn_ov) == 0) {
          wm = *wm_ov;
          wn = *wn_ov;
        }
      }

      const int64_t waves = wm * wn;
      const int64_t block_x = waves * spec_.wave_size;
      const int64_t split_k = std::clamp<int64_t>(
          parse_override_i64(opts_, "gemm", "split_k").value_or(1), 1, 16);

      auto valid_4w_tied = [&](int64_t bk_req) -> bool {
        if (spec_.arch != AmdArch::Gfx942 || bk != bk_req || waves != 4 ||
            block_x != 256 || split_k != 1)
          return false;
        if ((bm % 32) != 0 || (bn % 32) != 0)
          return false;
        if ((bm + bn) * bk * info.elem_bytes > spec_.hard_lds_bytes)
          return false;
        if ((bm % (wm * 16)) != 0 || (bn % (wn * 16)) != 0)
          return false;
        int64_t tm_w = (bm / wm) / 16;
        int64_t tn_w = (bn / wn) / 16;
        return tm_w >= 2 && tn_w >= 2 && (tm_w * tn_w) >= 8 &&
               (tm_w * tn_w) <= 64;
      };

      std::string variant = "mfma_lds_general";
      if (info.is_fp8 && spec_.arch == AmdArch::Gfx942 && info.trans_b) {
        variant = "fp8_gfx942";
      } else if (!info.is_fp8 && info.out_dtype != "f32" && !has_non_scale_epi &&
                 !disable_cdna3_wide && info.trans_b && valid_4w_tied(64)) {
        variant = "cdna3_wide";
      } else if (!info.is_fp8 && !disable_pipe && !disable_xor &&
                 info.trans_b && split_k == 1 && waves == 4 &&
                 ((bm == 128 && bn == 128 && bk == 64) ||
                  (bm == 64 && bn == 64 &&
                   (bk == 64 ||
                    (spec_.arch == AmdArch::Gfx942 && bk == 128))))) {
        variant = "kp2_buf_xor8";
      }

      const bool use_agpr = (variant == "cdna3_wide" || variant == "fp8_gfx942") &&
                            spec_.arch == AmdArch::Gfx942;

      int64_t stages_est = 1;
      if (variant == "mfma_lds_general" && !disable_pipe) {
        int64_t lds_1 = (bm + bn) * (bk + (disable_xor ? 0 : 4)) * info.elem_bytes;
        if (opts_.pass_overrides.count("stages")) {
          stages_est = std::clamp<int64_t>(
              parse_override_i64(opts_, "gemm", "stages").value_or(2), 1, 4);
        } else if ((bm <= 64 && bn <= 64 && bk >= 64) ||
                   lds_1 * 2 > spec_.occupancy_cliff_bytes) {
          stages_est = (lds_1 <= spec_.occupancy_cliff_bytes) ? 1 : 2;
        } else {
          stages_est = 2;
        }
        while (stages_est > 1 &&
               (bm + bn) * (bk + 4) * info.elem_bytes * stages_est >
                   spec_.hard_lds_bytes) {
          --stages_est;
        }
      }
      const int64_t pad_est =
          (variant == "mfma_lds_general" && disable_xor && !disable_all) ? 4 : 0;
      const int64_t lds_bytes =
          stages_est * (bm + bn) * (bk + pad_est) * info.elem_bytes;
      const bool within_cliff = (lds_bytes <= spec_.occupancy_cliff_bytes);

      const std::string mfma_instr =
          info.is_fp8 ? "v_mfma_f32_16x16x32_fp8_fp8"
                      : (info.is_bf16 ? "v_mfma_f32_16x16x16bf16_1k"
                                      : "v_mfma_f32_16x16x16f16");

      SmallVector<NamedAttribute, 18> attrs;
      attrs.push_back(b.getNamedAttr("variant", b.getStringAttr(variant)));
      attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(info.dtype)));
      attrs.push_back(
          b.getNamedAttr("out_dtype", b.getStringAttr(info.out_dtype)));
      attrs.push_back(b.getNamedAttr("use_agpr", b.getBoolAttr(use_agpr)));
      attrs.push_back(
          b.getNamedAttr("mfma_instr", b.getStringAttr(mfma_instr)));
      attrs.push_back(b.getNamedAttr("mfma_m", b.getI64IntegerAttr(mfma_m)));
      attrs.push_back(b.getNamedAttr("mfma_n", b.getI64IntegerAttr(mfma_n)));
      attrs.push_back(b.getNamedAttr("mfma_k", b.getI64IntegerAttr(mfma_k)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("bm", b.getI64IntegerAttr(bm)));
      attrs.push_back(b.getNamedAttr("bn", b.getI64IntegerAttr(bn)));
      attrs.push_back(b.getNamedAttr("bk", b.getI64IntegerAttr(bk)));
      attrs.push_back(b.getNamedAttr("waves", b.getI64IntegerAttr(waves)));
      attrs.push_back(b.getNamedAttr("waves_m", b.getI64IntegerAttr(wm)));
      attrs.push_back(b.getNamedAttr("waves_n", b.getI64IntegerAttr(wn)));
      attrs.push_back(
          b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
      attrs.push_back(
          b.getNamedAttr("within_cliff", b.getBoolAttr(within_cliff)));
      attrs.push_back(
          b.getNamedAttr("auto_tile", b.getBoolAttr(info.auto_tile)));
      attrs.push_back(
          b.getNamedAttr("orig_bm", b.getI64IntegerAttr(info.orig_bm)));
      attrs.push_back(
          b.getNamedAttr("orig_bn", b.getI64IntegerAttr(info.orig_bn)));
      attrs.push_back(
          b.getNamedAttr("orig_bk", b.getI64IntegerAttr(info.orig_bk)));
      func->setAttr("amd.mfma_reg_plan", b.getDictionaryAttr(attrs));

      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(variant + (use_agpr ? "_agpr" : "_vgpr"));
      ev.set_reason(
          "Planned CDNA MFMA tile geometry, register budget, and tied-AGPR usage");
      ev.add_feature_str("variant", variant);
      ev.add_feature_str("dtype", info.dtype);
      ev.add_feature_bool("use_agpr", use_agpr);
      ev.add_feature_str("mfma_instr", mfma_instr);
      ev.add_feature_i64("bm", bm);
      ev.add_feature_i64("bn", bn);
      ev.add_feature_i64("bk", bk);
      ev.add_feature_i64("block_x", block_x);
      ev.add_feature_i64("lds_bytes", lds_bytes);
      ev.add_feature_bool("within_cliff", within_cliff);
      ev.add_delta_str("attr", "amd.mfma_reg_plan");
      append_pass_event(func, ev);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// 5. Pass 3: AmdKLoopSoftwarePipelinePass ("amd-kloop-software-pipeline")
// ---------------------------------------------------------------------------

struct AmdKLoopSoftwarePipelinePass
    : public PassWrapper<AmdKLoopSoftwarePipelinePass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdKLoopSoftwarePipelinePass)
  AmdKLoopSoftwarePipelinePass(const AmdTargetSpec &spec,
                               const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdKLoopSoftwarePipelinePass(const AmdKLoopSoftwarePipelinePass &) = default;
  StringRef getArgument() const final { return "amd-kloop-software-pipeline"; }
  StringRef getDescription() const final {
    return "Schedule GEMM K-loop buffer_load prefetch, XOR8 LDS swizzle, and barriers";
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    Builder b(mod.getContext());
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      PassEventBuilder ev("amd-kloop-software-pipeline");
      DenseGemmInfo info = analyze_dense_gemm(func);
      auto reg_plan = func->getAttrOfType<DictionaryAttr>("amd.mfma_reg_plan");
      if (!info.is_dense_gemm || !reg_plan) {
        ev.set_triggered(false);
        ev.set_ir_mutated(false);
        ev.set_branch("not_applicable");
        ev.set_reason(info.skip_reason);
        append_pass_event(func, ev);
        continue;
      }

      auto get_i64 = [&](StringRef k, int64_t def) -> int64_t {
        if (auto ia = reg_plan.getAs<IntegerAttr>(k))
          return ia.getInt();
        return def;
      };
      auto get_str = [&](StringRef k, StringRef def) -> std::string {
        if (auto sa = reg_plan.getAs<StringAttr>(k))
          return sa.getValue().str();
        return def.str();
      };

      const std::string variant = get_str("variant", "mfma_lds_general");
      const int64_t bm = get_i64("bm", 128);
      const int64_t bn = get_i64("bn", 128);
      const int64_t bk = get_i64("bk", 64);
      const int64_t wm = get_i64("waves_m", 2);
      const int64_t wn = get_i64("waves_n", 2);
      const int64_t mfma_m = get_i64("mfma_m", 16);
      const int64_t mfma_n = get_i64("mfma_n", 16);

      const bool disable_all = has_override_true(opts_, "gemm", "disable_all");
      const bool disable_pipe =
          disable_all || has_override_true(opts_, "gemm", "disable_pipeline");
      const bool disable_sched =
          disable_all || has_override_true(opts_, "gemm", "disable_sched_barrier");
      const bool disable_vec4 =
          disable_all || has_override_true(opts_, "gemm", "disable_vec4");
      const bool disable_reg_db =
          disable_pipe || has_override_true(opts_, "gemm", "disable_reg_db");
      const bool disable_specialize =
          disable_all || has_override_true(opts_, "gemm", "disable_specialize");

      int64_t stages = 1;
      if (variant == "mfma_lds_general") {
        if (disable_pipe) {
          stages = 1;
        } else if (opts_.pass_overrides.count("stages")) {
          stages = std::clamp<int64_t>(
              parse_override_i64(opts_, "gemm", "stages").value_or(2), 1, 4);
        } else {
          int64_t lds1 = (bm + bn) * bk * info.elem_bytes;
          stages = ((bm <= 64 && bn <= 64 && bk >= 64) ||
                    lds1 * 2 > spec_.occupancy_cliff_bytes)
                       ? ((lds1 <= spec_.occupancy_cliff_bytes) ? 1 : 2)
                       : 2;
        }
        while (stages > 1 &&
               stages * (bm + bn) * (bk + 4) * info.elem_bytes >
                   spec_.hard_lds_bytes) {
          --stages;
        }
      }

      int64_t prefetch_vec = info.is_fp8 ? 16 : 4;
      if (disable_vec4) {
        prefetch_vec = 1;
      } else if (info.is_fp8) {
        prefetch_vec = ((bk % 16) == 0) ? 16 : 4;
      } else if ((bk % 8) == 0) {
        prefetch_vec = std::clamp<int64_t>(
            parse_override_i64(opts_, "gemm", "vec_load").value_or(8), 1, 8);
        if (prefetch_vec != 1 && prefetch_vec != 4 && prefetch_vec != 8)
          prefetch_vec = 8;
      }
      const int64_t vec_store =
          (disable_vec4 ||
           has_override_true(opts_, "gemm", "disable_vec_store"))
              ? 1
              : 4;

      const int64_t split_k = std::clamp<int64_t>(
          parse_override_i64(opts_, "gemm", "split_k").value_or(1), 1, 16);
      const bool fast_k_loop =
          !disable_specialize && info.a_k_contig && info.b_k_contig &&
          ((info.k_est <= 0) || (info.k_est >= bk && (info.k_est % bk) == 0) ||
           ((info.k_divisible_by % bk) == 0));

      int64_t est_grid_tiles = 0;
      if (info.m_est > 0 && info.n_est > 0)
        est_grid_tiles = ((info.m_est + bm - 1) / bm) * ((info.n_est + bn - 1) / bn);
      const bool single_wave_medium =
          (spec_.arch == AmdArch::Gfx942) && !disable_all &&
          est_grid_tiles > 0 && est_grid_tiles <= spec_.compute_units &&
          bm <= 128 && bn <= 128 && (bm * bn) >= 8192;
      const bool use_stagger_k =
          (spec_.arch == AmdArch::Gfx942) && !disable_all &&
          !has_override_true(opts_, "gemm", "disable_stagger_k") &&
          (single_wave_medium ||
           has_override_true(opts_, "gemm", "force_stagger_k"));

      const int64_t tm_tiles = std::max<int64_t>(1, (bm / wm) / mfma_m);
      const int64_t tn_tiles = std::max<int64_t>(1, (bn / wn) / mfma_n);
      const int64_t def_sched_rounds =
          (bk <= 64 && (tm_tiles * tn_tiles) >= 16) ? 4 : 1;
      const int64_t sched_rounds = disable_sched
          ? 0
          : std::clamp<int64_t>(
                parse_override_i64(opts_, "gemm", "sched_rounds")
                    .value_or(def_sched_rounds),
                1, 4);

      SmallVector<Attribute, 4> epi_attrs;
      for (const std::string &e : info.epilogue_ops)
        epi_attrs.push_back(b.getStringAttr(e));

      SmallVector<NamedAttribute, 8> ptr_roles;
      ptr_roles.push_back(
          b.getNamedAttr("a", b.getI64IntegerAttr(info.ptr_a_arg)));
      ptr_roles.push_back(
          b.getNamedAttr("b", b.getI64IntegerAttr(info.ptr_b_arg)));
      ptr_roles.push_back(
          b.getNamedAttr("c", b.getI64IntegerAttr(info.ptr_c_arg)));
      if (info.ptr_bias_arg >= 0)
        ptr_roles.push_back(
            b.getNamedAttr("bias", b.getI64IntegerAttr(info.ptr_bias_arg)));
      if (info.ptr_residual_arg >= 0)
        ptr_roles.push_back(b.getNamedAttr(
            "residual", b.getI64IntegerAttr(info.ptr_residual_arg)));
      if (info.ptr_scale_a_arg >= 0)
        ptr_roles.push_back(b.getNamedAttr(
            "scale_a", b.getI64IntegerAttr(info.ptr_scale_a_arg)));
      if (info.ptr_scale_b_arg >= 0)
        ptr_roles.push_back(b.getNamedAttr(
            "scale_b", b.getI64IntegerAttr(info.ptr_scale_b_arg)));

      SmallVector<NamedAttribute, 18> attrs;
      attrs.push_back(b.getNamedAttr("stages", b.getI64IntegerAttr(stages)));
      attrs.push_back(
          b.getNamedAttr("fast_k_loop", b.getBoolAttr(fast_k_loop)));
      attrs.push_back(b.getNamedAttr("split_k", b.getI64IntegerAttr(split_k)));
      attrs.push_back(
          b.getNamedAttr("prefetch_vec", b.getI64IntegerAttr(prefetch_vec)));
      attrs.push_back(
          b.getNamedAttr("vec_store", b.getI64IntegerAttr(vec_store)));
      attrs.push_back(b.getNamedAttr("trans_a", b.getBoolAttr(info.trans_a)));
      attrs.push_back(b.getNamedAttr("trans_b", b.getBoolAttr(info.trans_b)));
      attrs.push_back(
          b.getNamedAttr("a_k_contig", b.getBoolAttr(info.a_k_contig)));
      attrs.push_back(
          b.getNamedAttr("b_k_contig", b.getBoolAttr(info.b_k_contig)));
      attrs.push_back(
          b.getNamedAttr("use_pipeline", b.getBoolAttr(!disable_pipe)));
      attrs.push_back(
          b.getNamedAttr("use_reg_double_buf", b.getBoolAttr(!disable_reg_db)));
      attrs.push_back(
          b.getNamedAttr("use_sched_barrier", b.getBoolAttr(!disable_sched)));
      attrs.push_back(
          b.getNamedAttr("sched_rounds", b.getI64IntegerAttr(sched_rounds)));
      attrs.push_back(
          b.getNamedAttr("use_stagger_k", b.getBoolAttr(use_stagger_k)));
      attrs.push_back(
          b.getNamedAttr("has_epilogue", b.getBoolAttr(info.has_epilogue)));
      attrs.push_back(b.getNamedAttr("has_ssa_epilogue",
                                     b.getBoolAttr(info.has_ssa_epilogue)));
      attrs.push_back(
          b.getNamedAttr("epilogue_ops", b.getArrayAttr(epi_attrs)));
      attrs.push_back(
          b.getNamedAttr("ptr_roles", b.getDictionaryAttr(ptr_roles)));
      func->setAttr("amd.kloop_pipeline", b.getDictionaryAttr(attrs));

      std::string branch = variant + "_s" + std::to_string(stages) + "_v" +
                           std::to_string(prefetch_vec);
      if (info.has_epilogue)
        branch += "_epi";
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(branch);
      ev.set_reason(
          "Scheduled GEMM K-loop prefetch, LDS XOR8 pipeline, barriers, and SSA epilogue");
      ev.add_feature_i64("stages", stages);
      ev.add_feature_i64("prefetch_vec", prefetch_vec);
      ev.add_feature_bool("fast_k_loop", fast_k_loop);
      ev.add_feature_bool("trans_b", info.trans_b);
      ev.add_feature_bool("use_stagger_k", use_stagger_k);
      ev.add_feature_bool("has_epilogue", info.has_epilogue);
      ev.add_feature_i64("split_k", split_k);
      ev.add_delta_str("attr", "amd.kloop_pipeline");
      append_pass_event(func, ev);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

} // namespace

std::unique_ptr<mlir::Pass>
createAmdXcdSwizzlePass(const AmdTargetSpec &spec, const CompileOptions &opts) {
  return std::make_unique<AmdXcdSwizzlePass>(spec, opts);
}

std::unique_ptr<mlir::Pass>
createAmdMfmaRegisterPlanPass(const AmdTargetSpec &spec,
                              const CompileOptions &opts) {
  return std::make_unique<AmdMfmaRegisterPlanPass>(spec, opts);
}

std::unique_ptr<mlir::Pass>
createAmdKLoopSoftwarePipelinePass(const AmdTargetSpec &spec,
                                   const CompileOptions &opts) {
  return std::make_unique<AmdKLoopSoftwarePipelinePass>(spec, opts);
}

} // namespace tenon::amd
#endif
