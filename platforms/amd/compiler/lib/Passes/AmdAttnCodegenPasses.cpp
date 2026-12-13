#include "tenon-amd/AmdExtractedPasses.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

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

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenon::amd {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

// ---------------------------------------------------------------------------
// 1. Common Pass Telemetry & Override Utilities (matches AmdKbSchedulePass)
// ---------------------------------------------------------------------------

int64_t align16_i64(int64_t v) { return ((v + 15) / 16) * 16; }

int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
  return std::max(lo, std::min(v, hi));
}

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

std::string format_double_json(double v) {
  if (!std::isfinite(v))
    return "0.0";
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4) << v;
  return oss.str();
}

std::optional<std::string> lookup_override(const CompileOptions &opts,
                                           llvm::StringRef key) {
  std::string qualified = ("attn." + key).str();
  auto it = opts.pass_overrides.find(qualified);
  if (it != opts.pass_overrides.end())
    return it->second;
  it = opts.pass_overrides.find(key.str());
  if (it != opts.pass_overrides.end())
    return it->second;
  return std::nullopt;
}

bool has_override_true(const CompileOptions &opts, llvm::StringRef key) {
  auto raw = lookup_override(opts, key);
  if (!raw.has_value())
    return false;
  std::string lo = to_lower_ascii(*raw);
  return lo == "1" || lo == "true" || lo == "yes" || lo == "on";
}

bool has_override_key(const CompileOptions &opts, llvm::StringRef key) {
  return lookup_override(opts, key).has_value();
}

int64_t override_int(const CompileOptions &opts, llvm::StringRef key,
                     int64_t def) {
  auto raw = lookup_override(opts, key);
  if (!raw.has_value() || raw->empty())
    return def;
  try {
    size_t idx = 0;
    long long parsed = std::stoll(*raw, &idx, 0);
    if (idx == raw->size())
      return static_cast<int64_t>(parsed);
  } catch (...) {
  }
  return def;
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
  void add_feature_f64(llvm::StringRef k, double v) {
    features_.push_back({k.str(), format_double_json(v)});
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
  std::string branch_ = "skip";
  std::string reason_ = "not_applicable";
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
// 2. Genuine MLIR Structural Analysis Utilities (zero lifted_op reading)
// ---------------------------------------------------------------------------

struct FuncParamInfo {
  int64_t index = -1;
  std::string name;
  bool is_memref = false;
  bool is_float = false;
  bool is_int = false;
  std::string dtype_str;
};

std::string mlir_type_str(Type ty) {
  std::string s;
  llvm::raw_string_ostream os(s);
  ty.print(os);
  os.flush();
  return s;
}

std::string elem_dtype_tag(Type ty) {
  if (ty.isBF16())
    return "bf16";
  if (ty.isF16())
    return "f16";
  if (ty.isF32())
    return "f32";
  if (ty.isF64())
    return "f64";
  if (auto it = mlir::dyn_cast<IntegerType>(ty))
    return "i" + std::to_string(it.getWidth());
  std::string s = mlir_type_str(ty);
  if (s.find("f8") != std::string::npos || s.find("E4M3") != std::string::npos ||
      s.find("E5M2") != std::string::npos) {
    return "fp8";
  }
  return s;
}

struct FuncContext {
  func::FuncOp func;
  std::vector<FuncParamInfo> params;
  DenseMap<Value, int64_t> arg_to_idx;
  std::unordered_map<std::string, int64_t> ce_ints;
  std::unordered_map<std::string, double> ce_floats;
  std::unordered_map<std::string, std::string> ce_strs;

  explicit FuncContext(func::FuncOp f) : func(f) {
    auto arg_names = f->getAttrOfType<ArrayAttr>("tenon.arg_names");
    for (unsigned i = 0; i < f.getNumArguments(); ++i) {
      BlockArgument arg = f.getArgument(i);
      FuncParamInfo pi;
      pi.index = i;
      if (auto pa = f.getArgAttrOfType<StringAttr>(i, "tenon.name")) {
        pi.name = pa.getValue().str();
      } else if (arg_names && i < arg_names.size()) {
        if (auto sa = mlir::dyn_cast<StringAttr>(arg_names[i]))
          pi.name = sa.getValue().str();
      }
      if (pi.name.empty())
        pi.name = "arg" + std::to_string(i);
      Type t = arg.getType();
      if (auto mr = mlir::dyn_cast<MemRefType>(t)) {
        pi.is_memref = true;
        pi.dtype_str = elem_dtype_tag(mr.getElementType());
      } else {
        pi.dtype_str = elem_dtype_tag(t);
        pi.is_float = (pi.dtype_str == "f32" || pi.dtype_str == "f16" ||
                       pi.dtype_str == "bf16" || pi.dtype_str == "f64");
        pi.is_int = (pi.dtype_str == "i32" || pi.dtype_str == "i64" ||
                     pi.dtype_str == "i16" || pi.dtype_str == "i1");
      }
      params.push_back(pi);
      arg_to_idx[arg] = i;
    }
    if (auto ce = f->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
      for (const NamedAttribute &na : ce) {
        std::string key = na.getName().str();
        if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue())) {
          ce_ints[key] = ia.getInt();
        } else if (auto ba = mlir::dyn_cast<BoolAttr>(na.getValue())) {
          ce_ints[key] = ba.getValue() ? 1 : 0;
        } else if (auto fa = mlir::dyn_cast<FloatAttr>(na.getValue())) {
          ce_floats[key] = fa.getValueAsDouble();
        } else if (auto sa = mlir::dyn_cast<StringAttr>(na.getValue())) {
          ce_strs[key] = sa.getValue().str();
        }
      }
    }
  }

  std::optional<int64_t> find_ce_int(std::initializer_list<const char *> keys) const {
    for (const char *k : keys) {
      auto it = ce_ints.find(k);
      if (it != ce_ints.end())
        return it->second;
    }
    return std::nullopt;
  }

  std::optional<double> find_ce_float(std::initializer_list<const char *> keys) const {
    for (const char *k : keys) {
      auto it = ce_floats.find(k);
      if (it != ce_floats.end())
        return it->second;
      auto iti = ce_ints.find(k);
      if (iti != ce_ints.end())
        return static_cast<double>(iti->second);
    }
    return std::nullopt;
  }

  int64_t resolve_arg_idx(Value v, int depth = 12) const {
    if (!v || depth < 0)
      return -1;
    auto it = arg_to_idx.find(v);
    if (it != arg_to_idx.end())
      return it->second;
    if (auto *op = v.getDefiningOp()) {
      if (mlir::isa<memref::CastOp, UnrealizedConversionCastOp, arith::ExtSIOp,
                    arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
                    arith::FPToSIOp, arith::SIToFPOp, arith::ExtFOp,
                    arith::TruncFOp, thl::SplatOp, thl::ExpandDimsOp,
                    thl::BroadcastOp>(op) &&
          op->getNumOperands() > 0) {
        return resolve_arg_idx(op->getOperand(0), depth - 1);
      }
    }
    return -1;
  }

  std::string arg_name(int64_t idx) const {
    if (idx >= 0 && static_cast<size_t>(idx) < params.size())
      return params[idx].name;
    return "";
  }
};

std::optional<int64_t> get_const_int(Value v) {
  if (!v)
    return std::nullopt;
  if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
    return c.value();
  if (auto ci = v.getDefiningOp<arith::ConstantIndexOp>())
    return ci.value();
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(co.getValue()))
      return ia.getInt();
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue()); da && da.isSplat()) {
      if (auto ia = mlir::dyn_cast<IntegerAttr>(da.getSplatValue<Attribute>()))
        return ia.getInt();
    }
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp,
                  thl::SplatOp, thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return get_const_int(op->getOperand(0));
    }
  }
  return std::nullopt;
}

std::optional<double> get_const_float(Value v) {
  if (!v)
    return std::nullopt;
  if (auto cf = v.getDefiningOp<arith::ConstantFloatOp>())
    return cf.value().convertToDouble();
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = mlir::dyn_cast<FloatAttr>(co.getValue()))
      return fa.getValueAsDouble();
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue()); da && da.isSplat()) {
      if (auto fa = mlir::dyn_cast<FloatAttr>(da.getSplatValue<Attribute>()))
        return fa.getValueAsDouble();
    }
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtFOp, arith::TruncFOp, thl::SplatOp,
                  thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return get_const_float(op->getOperand(0));
    }
  }
  return std::nullopt;
}

std::string expr_to_cpp(Value v, const FuncContext &fc, int depth = 8) {
  if (!v || depth < 0)
    return "";
  if (auto c = get_const_int(v))
    return std::to_string(*c);
  int64_t aidx = fc.resolve_arg_idx(v, 2);
  if (aidx >= 0)
    return fc.arg_name(aidx);
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                  arith::IndexCastOp, thl::SplatOp, thl::ExpandDimsOp,
                  thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return expr_to_cpp(op->getOperand(0), fc, depth - 1);
    }
    if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op))
      return "@pid" + std::to_string(pid.getAxis());
    if (auto np = mlir::dyn_cast<thl::NumProgramsOp>(op))
      return (np.getAxis() == 0) ? "gridDim.x" : (np.getAxis() == 1 ? "gridDim.y" : "gridDim.z");
    if (mlir::isa<thl::ArangeOp>(op))
      return "@rng";
    if (auto add = mlir::dyn_cast<arith::AddIOp>(op)) {
      std::string l = expr_to_cpp(add.getLhs(), fc, depth - 1);
      std::string r = expr_to_cpp(add.getRhs(), fc, depth - 1);
      if (!l.empty() && !r.empty())
        return "(" + l + " + " + r + ")";
    }
    if (auto sub = mlir::dyn_cast<arith::SubIOp>(op)) {
      std::string l = expr_to_cpp(sub.getLhs(), fc, depth - 1);
      std::string r = expr_to_cpp(sub.getRhs(), fc, depth - 1);
      if (!l.empty() && !r.empty())
        return "(" + l + " - " + r + ")";
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(op)) {
      std::string l = expr_to_cpp(mul.getLhs(), fc, depth - 1);
      std::string r = expr_to_cpp(mul.getRhs(), fc, depth - 1);
      if (!l.empty() && !r.empty())
        return "(" + l + " * " + r + ")";
    }
    if (auto div = mlir::dyn_cast<arith::DivSIOp>(op)) {
      std::string l = expr_to_cpp(div.getLhs(), fc, depth - 1);
      std::string r = expr_to_cpp(div.getRhs(), fc, depth - 1);
      if (!l.empty() && !r.empty())
        return "(" + l + " / " + r + ")";
    }
    if (auto rem = mlir::dyn_cast<arith::RemSIOp>(op)) {
      std::string l = expr_to_cpp(rem.getLhs(), fc, depth - 1);
      std::string r = expr_to_cpp(rem.getRhs(), fc, depth - 1);
      if (!l.empty() && !r.empty())
        return "(" + l + " % " + r + ")";
    }
  }
  return "";
}

bool contains_op_recursive(Value root, llvm::function_ref<bool(Operation *)> pred,
                           int depth = 12) {
  if (!root || depth < 0)
    return false;
  if (auto *op = root.getDefiningOp()) {
    if (pred(op))
      return true;
    for (Value operand : op->getOperands()) {
      if (contains_op_recursive(operand, pred, depth - 1))
        return true;
    }
  }
  return false;
}

bool depends_on_pid(Value v, int32_t axis, int depth = 10) {
  return contains_op_recursive(
      v,
      [axis](Operation *op) {
        if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op))
          return pid.getAxis() == axis;
        return false;
      },
      depth);
}

std::optional<thl::LoadOp> trace_load_op(Value v, int depth = 8) {
  if (!v || depth < 0)
    return std::nullopt;
  if (auto lo = v.getDefiningOp<thl::LoadOp>())
    return lo;
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<thl::PermuteOp, thl::ReshapeOp, thl::BroadcastOp,
                  thl::ExpandDimsOp, arith::ExtFOp, arith::TruncFOp,
                  arith::BitcastOp, arith::MulFOp, arith::AddFOp, arith::SubFOp,
                  arith::DivFOp>(op)) {
      for (Value operand : op->getOperands()) {
        if (auto r = trace_load_op(operand, depth - 1))
          return r;
      }
    }
  }
  return std::nullopt;
}

std::string find_cmp_bound_cpp(Value mask_or_val, const FuncContext &fc,
                               int32_t target_pid = -1,
                               bool want_loop_var = false) {
  if (!mask_or_val)
    return "";
  SmallVector<Value, 16> worklist{mask_or_val};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    auto *op = cur.getDefiningOp();
    if (!op)
      continue;
    if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(op)) {
      if (cmp.getPredicate() == arith::CmpIPredicate::slt ||
          cmp.getPredicate() == arith::CmpIPredicate::ult ||
          cmp.getPredicate() == arith::CmpIPredicate::sle) {
        Value lhs = cmp.getLhs();
        Value rhs = cmp.getRhs();
        bool lhs_ok = true;
        if (target_pid >= 0 && !depends_on_pid(lhs, target_pid, 8))
          lhs_ok = false;
        if (want_loop_var && depends_on_pid(lhs, 0, 8) &&
            depends_on_pid(lhs, 1, 8))
          lhs_ok = false;
        if (lhs_ok) {
          std::string r = expr_to_cpp(rhs, fc);
          if (!r.empty()) {
            if (cmp.getPredicate() == arith::CmpIPredicate::sle)
              r = "(" + r + " + 1)";
            return r;
          }
        }
      }
    }
    for (Value operand : op->getOperands())
      worklist.push_back(operand);
  }
  return "";
}

Value strip_shape_casts(Value v) {
  while (v) {
    if (auto *dop = v.getDefiningOp()) {
      if (mlir::isa<thl::BroadcastOp, thl::ExpandDimsOp, thl::SplatOp,
                    arith::ExtSIOp, arith::IndexCastOp>(dop) &&
          dop->getNumOperands() > 0) {
        v = dop->getOperand(0);
        continue;
      }
    }
    break;
  }
  return v;
}

bool is_auto_tile_func(func::FuncOp func, const FuncContext &fc) {
  if (auto at = func->getAttrOfType<BoolAttr>("tenon.auto_tile");
      at && at.getValue()) {
    return true;
  }
  if (auto as = fc.find_ce_int({"AUTO_SCHEDULE", "auto_schedule"});
      as && *as != 0) {
    return true;
  }
  for (const char *k : {"BM", "BN", "BLOCK_M", "BLOCK_N"}) {
    auto it = fc.ce_ints.find(k);
    if (it != fc.ce_ints.end() && it->second == 0)
      return true;
  }
  return false;
}

struct SparseChainInfo {
  bool causal = false;
  int64_t causal_offset = 0;
  bool has_window = false;
  std::string window_str;
  int64_t window_const = -1;
  bool has_softcap = false;
  std::string softcap_str;
  double softcap_val = 0.0;
  bool has_alibi = false;
  bool alibi_before_softcap = false;
  int64_t arg_alibi = -1;
  bool is_block_sparse = false;
  int64_t arg_indptr = -1;
  int64_t arg_indices = -1;
};

SparseChainInfo analyze_sparse_and_scoremod(
    func::FuncOp func, scf::ForOp attn_loop, const FuncContext &fc,
    int64_t q_idx, int64_t k_idx, int64_t v_idx, int64_t o_idx, int64_t lse_idx,
    int32_t m_pid_axis, const SmallVectorImpl<int64_t> &pre_i32_ptrs) {
  SparseChainInfo info;
  if (pre_i32_ptrs.size() == 1)
    info.arg_indptr = pre_i32_ptrs[0];

  func.walk([&](thl::StructurePruneOp sp) {
    if (sp.getKind() == "causal") {
      info.causal = true;
      info.causal_offset = sp.getDiagOffset();
    }
  });

  if (attn_loop) {
    attn_loop.walk([&](Operation *op) {
      if (auto th = mlir::dyn_cast<math::TanhOp>(op)) {
        info.has_softcap = true;
        Value tin = th.getOperand();
        if (auto df = tin.getDefiningOp<arith::DivFOp>()) {
          if (auto c = get_const_float(df.getRhs())) {
            std::ostringstream oss;
            oss << *c;
            info.softcap_str = oss.str();
            info.softcap_val = *c;
          } else if (int64_t ai = fc.resolve_arg_idx(df.getRhs()); ai >= 0) {
            info.softcap_str = fc.arg_name(ai);
            info.softcap_val = 1.0;
          }
        }
        if (info.softcap_str.empty()) {
          for (Operation *u : th.getResult().getUsers()) {
            if (auto mf = mlir::dyn_cast<arith::MulFOp>(u)) {
              Value other =
                  (mf.getLhs() == th.getResult()) ? mf.getRhs() : mf.getLhs();
              if (auto c = get_const_float(other)) {
                std::ostringstream oss;
                oss << *c;
                info.softcap_str = oss.str();
                info.softcap_val = *c;
              } else if (int64_t ai = fc.resolve_arg_idx(other); ai >= 0) {
                info.softcap_str = fc.arg_name(ai);
                info.softcap_val = 1.0;
              }
            }
          }
        }
      } else if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(op)) {
        auto pred = cmp.getPredicate();
        bool matched_swa = false;
        if (pred == arith::CmpIPredicate::sle ||
            pred == arith::CmpIPredicate::slt) {
          Value lhs_s = strip_shape_casts(cmp.getLhs());
          if (auto sub = lhs_s.getDefiningOp<arith::SubIOp>()) {
            bool sub_l = contains_op_recursive(sub.getLhs(), [](Operation *x) {
              return mlir::isa<thl::ArangeOp>(x);
            }, 6);
            bool sub_r = contains_op_recursive(sub.getRhs(), [](Operation *x) {
              return mlir::isa<thl::ArangeOp>(x);
            }, 6);
            if (sub_l && sub_r) {
              std::string b = expr_to_cpp(cmp.getRhs(), fc);
              if (!b.empty()) {
                info.has_window = true;
                info.window_str =
                    (pred == arith::CmpIPredicate::sle) ? ("(" + b + " + 1)") : b;
                if (auto ci = get_const_int(cmp.getRhs())) {
                  info.window_const =
                      (pred == arith::CmpIPredicate::sle) ? (*ci + 1) : *ci;
                }
                matched_swa = true;
              }
            }
          }
        } else if (pred == arith::CmpIPredicate::sgt ||
                   pred == arith::CmpIPredicate::sge) {
          Value rhs_s = strip_shape_casts(cmp.getRhs());
          if (auto sub = rhs_s.getDefiningOp<arith::SubIOp>()) {
            bool lhs_rng = contains_op_recursive(cmp.getLhs(), [](Operation *x) {
              return mlir::isa<thl::ArangeOp>(x);
            }, 6);
            bool sub_l = contains_op_recursive(sub.getLhs(), [](Operation *x) {
              return mlir::isa<thl::ArangeOp>(x);
            }, 6);
            bool sub_r = contains_op_recursive(sub.getRhs(), [](Operation *x) {
              return mlir::isa<thl::ArangeOp>(x);
            }, 6);
            if (lhs_rng && sub_l && !sub_r) {
              std::string b = expr_to_cpp(sub.getRhs(), fc);
              if (!b.empty()) {
                info.has_window = true;
                info.window_str =
                    (pred == arith::CmpIPredicate::sge) ? ("(" + b + " + 1)") : b;
                if (auto ci = get_const_int(sub.getRhs())) {
                  info.window_const =
                      (pred == arith::CmpIPredicate::sge) ? (*ci + 1) : *ci;
                }
                matched_swa = true;
              }
            }
          }
        }
        if (!matched_swa) {
          bool l_rng = contains_op_recursive(cmp.getLhs(), [](Operation *x) {
            return mlir::isa<thl::ArangeOp>(x);
          }, 6);
          bool r_rng = contains_op_recursive(cmp.getRhs(), [](Operation *x) {
            return mlir::isa<thl::ArangeOp>(x);
          }, 6);
          if (l_rng && r_rng &&
              (pred == arith::CmpIPredicate::sge ||
               pred == arith::CmpIPredicate::sgt ||
               pred == arith::CmpIPredicate::sle ||
               pred == arith::CmpIPredicate::slt)) {
            info.causal = true;
          }
        }
      } else if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
        int64_t idx = fc.resolve_arg_idx(lo.getBase());
        if (idx >= 0 && idx != q_idx && idx != k_idx && idx != v_idx &&
            idx != o_idx && idx != lse_idx) {
          if (fc.params[idx].dtype_str == "i32" ||
              fc.params[idx].dtype_str == "i64") {
            if (info.arg_indptr < 0)
              info.arg_indptr = idx;
            else if (info.arg_indices < 0 && idx != info.arg_indptr)
              info.arg_indices = idx;
          }
        }
      }
    });
  }

  info.is_block_sparse = (info.arg_indptr >= 0 && info.arg_indices >= 0);

  if (info.softcap_str.empty() && info.has_softcap) {
    if (auto sc_ce = fc.find_ce_float({"SOFTCAP", "softcap"})) {
      std::ostringstream oss;
      oss << *sc_ce;
      info.softcap_str = oss.str();
      info.softcap_val = *sc_ce;
    }
  }
  if (!info.has_window) {
    if (auto wce = fc.find_ce_int({"WIN", "WINDOW", "WINDOW_SIZE", "WINDOW_LEFT"})) {
      if (*wce > 0) {
        info.has_window = true;
        info.window_str = std::to_string(*wce);
        info.window_const = *wce;
      }
    }
  }

  if (attn_loop) {
    func.walk([&](thl::LoadOp lo) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx >= 0 && idx != q_idx && idx != k_idx && idx != v_idx &&
          idx != o_idx && idx != lse_idx && idx != info.arg_indptr &&
          idx != info.arg_indices && fc.params[idx].dtype_str == "f32") {
        bool used_in_loop = false;
        SmallVector<Operation *, 16> work(lo.getResult().getUsers().begin(),
                                          lo.getResult().getUsers().end());
        DenseSet<Operation *> vis;
        while (!work.empty()) {
          Operation *u = work.pop_back_val();
          if (!vis.insert(u).second)
            continue;
          if (attn_loop->isAncestor(u) ||
              u->getParentOfType<scf::ForOp>() == attn_loop) {
            used_in_loop = true;
            break;
          }
          if (mlir::isa<thl::ExpandDimsOp, thl::BroadcastOp, arith::ExtFOp,
                        arith::MulFOp>(u)) {
            for (Operation *uu : u->getUsers())
              work.push_back(uu);
          }
        }
        if (used_in_loop) {
          info.arg_alibi = idx;
          info.has_alibi = true;
        }
      }
    });
  }

  if (info.has_alibi && info.has_softcap && info.arg_alibi >= 0 && attn_loop) {
    attn_loop.walk([&](math::TanhOp th) {
      if (contains_op_recursive(
              th.getOperand(),
              [&](Operation *x) {
                if (auto lo = mlir::dyn_cast<thl::LoadOp>(x))
                  return fc.resolve_arg_idx(lo.getBase()) == info.arg_alibi;
                return false;
              },
              10)) {
        info.alibi_before_softcap = true;
      }
    });
  }

  if (!info.causal) {
    if (auto c_ce = fc.find_ce_int({"CAUSAL", "IS_CAUSAL"}))
      info.causal = (*c_ce != 0);
  }
  if (!info.causal && attn_loop &&
      depends_on_pid(attn_loop.getUpperBound(), m_pid_axis, 8)) {
    info.causal = true;
  }

  return info;
}

// ---------------------------------------------------------------------------
// Pass 1: AmdOnlineAttnLiftPass ("amd-online-attn-lift")
// ---------------------------------------------------------------------------

bool try_lift_flash_attention_op(func::FuncOp func, const FuncContext &fc,
                                 int64_t dot_count, int64_t reduce_count) {
  thl::FlashAttentionOp fa_op;
  func.walk([&](thl::FlashAttentionOp op) {
    if (!fa_op)
      fa_op = op;
  });
  if (!fa_op)
    return false;

  std::string mode = fa_op.getMode().str();
  bool causal = fa_op.getCausal();
  int64_t causal_offset = fa_op.getCausalOffset();
  int64_t window_size = fa_op.getWindowSize();
  double softcap = fa_op.getSoftcap().convertToDouble();
  int64_t kv_group = std::max<int64_t>(1, fa_op.getKvGroupSize());
  bool has_alibi = fa_op.getHasAlibi();
  double scale = fa_op.getScale().convertToDouble();

  SmallVector<int64_t, 8> ptr_args;
  SmallVector<int64_t, 8> int_args;
  std::string dtype = "f16";
  for (const auto &p : fc.params) {
    if (p.is_memref) {
      ptr_args.push_back(p.index);
      if (p.dtype_str == "bf16" || p.dtype_str == "f16")
        dtype = p.dtype_str;
    } else if (p.is_int) {
      int_args.push_back(p.index);
    }
  }

  int64_t d_head = fc.find_ce_int({"D", "HEAD_DIM", "D_HEAD", "BLOCK_DMODEL"}).value_or(128);
  int64_t bm = fc.find_ce_int({"BM", "BLOCK_M"}).value_or(64);
  int64_t bn = fc.find_ce_int({"BN", "BLOCK_N"}).value_or(64);
  bool auto_tile = is_auto_tile_func(func, fc);
  bool is_bsparse = (mode == "block_sparse");

  std::string kind = "flash_attn";
  if (mode == "decode_combine")
    kind = "gqa_decode_combine";
  else if (mode == "gqa_decode" || mode == "paged_decode")
    kind = "gqa_decode";
  else if (is_bsparse || window_size > 0 || softcap > 0.0 || has_alibi)
    kind = "sparse_attn";

  OpBuilder b(func.getContext());
  SmallVector<NamedAttribute, 24> attrs;
  attrs.push_back(b.getNamedAttr("kind", b.getStringAttr(kind)));
  attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(dtype)));
  attrs.push_back(b.getNamedAttr("head_dim", b.getI64IntegerAttr(d_head)));
  attrs.push_back(b.getNamedAttr("block_m", b.getI64IntegerAttr(bm)));
  attrs.push_back(b.getNamedAttr("block_n", b.getI64IntegerAttr(bn)));
  attrs.push_back(b.getNamedAttr("auto_tile", b.getBoolAttr(auto_tile)));
  attrs.push_back(b.getNamedAttr("grid_2d", b.getBoolAttr(kind != "gqa_decode_combine")));
  attrs.push_back(b.getNamedAttr("grid_mode", b.getStringAttr("m_bh")));
  attrs.push_back(b.getNamedAttr("causal", b.getBoolAttr(causal)));
  attrs.push_back(b.getNamedAttr("causal_offset", b.getI64IntegerAttr(causal_offset)));
  attrs.push_back(b.getNamedAttr("has_window", b.getBoolAttr(window_size > 0)));
  attrs.push_back(b.getNamedAttr("window_const", b.getI64IntegerAttr(window_size)));
  attrs.push_back(b.getNamedAttr("window_str", b.getStringAttr(window_size > 0 ? std::to_string(window_size) : "")));
  attrs.push_back(b.getNamedAttr("has_softcap", b.getBoolAttr(softcap > 0.0)));
  attrs.push_back(b.getNamedAttr("softcap_val", b.getF64FloatAttr(softcap)));
  {
    std::ostringstream sc_ss;
    sc_ss << softcap;
    attrs.push_back(b.getNamedAttr("softcap_str", b.getStringAttr(softcap > 0.0 ? sc_ss.str() : "")));
  }
  attrs.push_back(b.getNamedAttr("has_alibi", b.getBoolAttr(has_alibi)));
  attrs.push_back(b.getNamedAttr("alibi_before_softcap", b.getBoolAttr(false)));
  attrs.push_back(b.getNamedAttr("is_block_sparse", b.getBoolAttr(is_bsparse)));
  {
    std::ostringstream s_ss;
    s_ss << scale;
    attrs.push_back(b.getNamedAttr("scale_str", b.getStringAttr(s_ss.str())));
  }
  attrs.push_back(b.getNamedAttr("kv_group_str", b.getStringAttr(std::to_string(kv_group))));
  attrs.push_back(b.getNamedAttr("kv_group_const", b.getI64IntegerAttr(kv_group)));
  attrs.push_back(b.getNamedAttr("arg_q", b.getI64IntegerAttr(ptr_args.size() > 0 ? ptr_args[0] : -1)));
  attrs.push_back(b.getNamedAttr("arg_k", b.getI64IntegerAttr(ptr_args.size() > 1 ? ptr_args[1] : -1)));
  attrs.push_back(b.getNamedAttr("arg_v", b.getI64IntegerAttr(ptr_args.size() > 2 ? ptr_args[2] : -1)));
  attrs.push_back(b.getNamedAttr("arg_o", b.getI64IntegerAttr(ptr_args.size() > 3 ? ptr_args[3] : -1)));
  attrs.push_back(b.getNamedAttr("arg_alibi", b.getI64IntegerAttr(has_alibi && ptr_args.size() > 4 ? ptr_args[4] : -1)));
  attrs.push_back(b.getNamedAttr("arg_indptr", b.getI64IntegerAttr(is_bsparse && ptr_args.size() > 4 ? ptr_args[4] : -1)));
  attrs.push_back(b.getNamedAttr("arg_indices", b.getI64IntegerAttr(is_bsparse && ptr_args.size() > 5 ? ptr_args[5] : -1)));
  attrs.push_back(b.getNamedAttr("arg_po", b.getI64IntegerAttr(ptr_args.size() > 0 ? ptr_args[0] : -1)));
  attrs.push_back(b.getNamedAttr("arg_plse", b.getI64IntegerAttr(ptr_args.size() > 1 ? ptr_args[1] : -1)));
  attrs.push_back(b.getNamedAttr("arg_out", b.getI64IntegerAttr(ptr_args.size() > 2 ? ptr_args[2] : -1)));
  func->setAttr("amd.online_attn_plan", b.getDictionaryAttr(attrs));

  PassEventBuilder ev("amd-online-attn-lift");
  ev.set_triggered(true);
  ev.set_ir_mutated(true);
  ev.set_branch(kind + "_hl_op_" + dtype + "_d" + std::to_string(d_head));
  ev.set_reason("lifted tenon_hl.flash_attention op into amd.online_attn_plan");
  ev.add_feature_str("kind", kind);
  ev.add_feature_str("dtype", dtype);
  ev.add_feature_i64("head_dim", d_head);
  ev.add_feature_i64("dot_count", dot_count);
  ev.add_feature_i64("reduce_count", reduce_count);
  ev.add_delta_i64("online_attn_lifted", 1);
  append_pass_event(func, ev);
  return true;
}

bool try_lift_gqa_decode_combine(func::FuncOp func, const FuncContext &fc,
                                 int64_t dot_count, int64_t reduce_count,
                                 int64_t loop_count) {
  if (dot_count != 0 || reduce_count < 2 || loop_count != 0)
    return false;

  bool has_max = false, has_sum = false, has_exp = false;
  bool pid0_div_rem = false;
  SmallVector<thl::LoadOp, 4> loads;
  SmallVector<thl::StoreOp, 4> stores;
  func.walk([&](Operation *op) {
    if (auto ro = mlir::dyn_cast<thl::ReduceOp>(op)) {
      if (ro.getKind() == "max")
        has_max = true;
      if (ro.getKind() == "sum")
        has_sum = true;
    } else if (mlir::isa<math::ExpOp, math::Exp2Op>(op)) {
      has_exp = true;
    } else if (mlir::isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      if (depends_on_pid(op->getOperand(0), 0, 4))
        pid0_div_rem = true;
    } else if (auto l = mlir::dyn_cast<thl::LoadOp>(op)) {
      loads.push_back(l);
    } else if (auto s = mlir::dyn_cast<thl::StoreOp>(op)) {
      stores.push_back(s);
    }
  });
  // Reject FlashInfer _mla_splitkv_combine_kernel (pid // H_Q; pid % H_Q + 3D strides).
  if (!has_max || !has_sum || !has_exp || pid0_div_rem || loads.size() < 2 ||
      stores.size() != 1) {
    return false;
  }

  int64_t lse_ptr = -1, o_ptr = -1;
  int64_t out_ptr = fc.resolve_arg_idx(stores[0].getBase());
  if (out_ptr < 0)
    return false;
  const std::string &out_dt = fc.params[out_ptr].dtype_str;
  if (out_dt != "bf16" && out_dt != "f16")
    return false;

  int64_t d_head = fc.find_ce_int({"D", "D_HEAD", "HEAD_DIM"}).value_or(0);
  SmallVector<int64_t, 4> f32_ptrs;
  for (auto l : loads) {
    int64_t idx = fc.resolve_arg_idx(l.getBase());
    if (idx < 0)
      continue;
    if (fc.params[idx].dtype_str == "f32") {
      if (std::find(f32_ptrs.begin(), f32_ptrs.end(), idx) == f32_ptrs.end())
        f32_ptrs.push_back(idx);
      bool has_2d = false;
      if (auto rt = mlir::dyn_cast<RankedTensorType>(l.getResult().getType())) {
        has_2d = (rt.getRank() == 2);
        if (has_2d && d_head <= 0 && rt.getShape()[1] > 0)
          d_head = rt.getShape()[1];
      }
      if (has_2d && o_ptr < 0)
        o_ptr = idx;
      else if (!has_2d && lse_ptr < 0)
        lse_ptr = idx;
    } else if (o_ptr < 0) {
      o_ptr = idx;
    }
  }
  if (o_ptr < 0 && f32_ptrs.size() == 2) {
    o_ptr = f32_ptrs[0];
    lse_ptr = f32_ptrs[1];
  }
  if (lse_ptr < 0 || o_ptr < 0 || lse_ptr == o_ptr)
    return false;
  if (d_head <= 0)
    d_head = 128;

  SmallVector<std::string, 6> int_args;
  for (const auto &p : fc.params) {
    if (!p.is_memref && p.is_int)
      int_args.push_back(p.name);
  }
  std::string bh_s = (int_args.size() >= 1) ? int_args[0] : "gridDim.x";
  std::string nsp_s = (int_args.size() >= 2) ? int_args[1] : "1";
  std::string d_s = (int_args.size() >= 3) ? int_args[2] : std::to_string(d_head);

  OpBuilder b(func.getContext());
  SmallVector<NamedAttribute, 16> attrs;
  attrs.push_back(b.getNamedAttr("kind", b.getStringAttr("gqa_decode_combine")));
  attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(out_dt)));
  attrs.push_back(b.getNamedAttr("head_dim", b.getI64IntegerAttr(d_head)));
  attrs.push_back(b.getNamedAttr("arg_po", b.getI64IntegerAttr(o_ptr)));
  attrs.push_back(b.getNamedAttr("arg_plse", b.getI64IntegerAttr(lse_ptr)));
  attrs.push_back(b.getNamedAttr("arg_out", b.getI64IntegerAttr(out_ptr)));
  attrs.push_back(b.getNamedAttr("bh_expr", b.getStringAttr(bh_s)));
  attrs.push_back(b.getNamedAttr("num_splits_expr", b.getStringAttr(nsp_s)));
  attrs.push_back(b.getNamedAttr("d_expr", b.getStringAttr(d_s)));
  func->setAttr("amd.online_attn_plan", b.getDictionaryAttr(attrs));

  PassEventBuilder ev("amd-online-attn-lift");
  ev.set_triggered(true);
  ev.set_ir_mutated(true);
  ev.set_branch("gqa_decode_combine_" + out_dt + "_d" + std::to_string(d_head));
  ev.set_reason("lifted reduction-across-splits combine loop into amd.online_attn_plan");
  ev.add_feature_str("kind", "gqa_decode_combine");
  ev.add_feature_str("dtype", out_dt);
  ev.add_feature_i64("head_dim", d_head);
  ev.add_feature_i64("reduce_count", reduce_count);
  ev.add_delta_i64("online_attn_lifted", 1);
  append_pass_event(func, ev);
  return true;
}

bool try_lift_gqa_decode_s1(func::FuncOp func, const FuncContext &fc,
                            int64_t dot_count, int64_t reduce_count,
                            int64_t loop_count) {
  if (dot_count != 0 || reduce_count < 1 || loop_count != 1)
    return false;

  scf::ForOp k_loop;
  func.walk([&](scf::ForOp fop) {
    if (!k_loop)
      k_loop = fop;
  });
  if (!k_loop)
    return false;

  bool has_exp = false, has_max_in_loop = false, has_log_after = false;
  bool has_i32_memref = false, store_in_loop = false;
  SmallVector<int64_t, 4> half_ptrs, f32_out_ptrs;
  int64_t po_idx = -1, plse_idx = -1;
  int64_t non_f32_stores = 0;
  int64_t d_head = fc.find_ce_int({"D", "D_HEAD", "HEAD_DIM"}).value_or(0);

  func.walk([&](Operation *op) {
    if (mlir::isa<math::ExpOp, math::Exp2Op>(op) && k_loop->isAncestor(op))
      has_exp = true;
    if (k_loop->isAncestor(op)) {
      if (mlir::isa<arith::MaximumFOp>(op))
        has_max_in_loop = true;
      if (auto ro = mlir::dyn_cast<thl::ReduceOp>(op); ro && ro.getKind() == "max")
        has_max_in_loop = true;
    } else if (mlir::isa<math::LogOp, math::Log2Op>(op)) {
      has_log_after = true;
    }
    if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx >= 0) {
        const auto &dt = fc.params[idx].dtype_str;
        if (dt == "i32" || dt == "i64")
          has_i32_memref = true;
        if (dt == "bf16" || dt == "f16") {
          if (std::find(half_ptrs.begin(), half_ptrs.end(), idx) == half_ptrs.end())
            half_ptrs.push_back(idx);
          if (d_head <= 0) {
            if (auto rt = mlir::dyn_cast<RankedTensorType>(lo.getResult().getType())) {
              if (rt.getRank() == 1 && rt.getShape()[0] > 0)
                d_head = rt.getShape()[0];
            }
          }
        }
      }
    }
    if (auto so = mlir::dyn_cast<thl::StoreOp>(op)) {
      if (k_loop->isAncestor(op))
        store_in_loop = true;
      int64_t idx = fc.resolve_arg_idx(so.getBase());
      if (idx >= 0) {
        if (fc.params[idx].dtype_str == "f32") {
          if (std::find(f32_out_ptrs.begin(), f32_out_ptrs.end(), idx) ==
              f32_out_ptrs.end())
            f32_out_ptrs.push_back(idx);
          if (auto rt = mlir::dyn_cast<RankedTensorType>(so.getValue().getType());
              rt && rt.getRank() >= 1) {
            if (po_idx < 0)
              po_idx = idx;
          } else if (plse_idx < 0) {
            plse_idx = idx;
          }
        } else {
          ++non_f32_stores;
        }
      }
    }
  });

  if (!has_exp || !has_max_in_loop || !has_log_after || has_i32_memref ||
      store_in_loop || half_ptrs.size() != 3 || f32_out_ptrs.size() != 2 ||
      non_f32_stores != 0) {
    return false;
  }
  if (po_idx < 0)
    po_idx = f32_out_ptrs[0];
  if (plse_idx < 0)
    plse_idx = (f32_out_ptrs[0] == po_idx) ? f32_out_ptrs[1] : f32_out_ptrs[0];

  const std::string &dt = fc.params[half_ptrs[0]].dtype_str;
  if (fc.params[half_ptrs[1]].dtype_str != dt ||
      fc.params[half_ptrs[2]].dtype_str != dt) {
    return false;
  }
  if (d_head <= 0)
    d_head = 128;

  double scale = 1.0 / std::sqrt(static_cast<double>(d_head));
  std::string scale_str;
  if (auto s_ce = fc.find_ce_float({"SCALE", "SM_SCALE", "scale"})) {
    scale = *s_ce;
    std::ostringstream oss;
    oss << scale;
    scale_str = oss.str();
  } else {
    for (const auto &p : fc.params) {
      if (!p.is_memref && p.is_float) {
        scale_str = p.name;
        break;
      }
    }
    if (scale_str.empty()) {
      std::ostringstream oss;
      oss << scale;
      scale_str = oss.str();
    }
  }

  SmallVector<std::string, 8> int_args;
  for (const auto &p : fc.params) {
    if (!p.is_memref && p.is_int)
      int_args.push_back(p.name);
  }
  if (int_args.size() < 5)
    return false;

  OpBuilder b(func.getContext());
  SmallVector<NamedAttribute, 20> attrs;
  attrs.push_back(b.getNamedAttr("kind", b.getStringAttr("gqa_decode")));
  attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(dt)));
  attrs.push_back(b.getNamedAttr("head_dim", b.getI64IntegerAttr(d_head)));
  attrs.push_back(b.getNamedAttr("scale_val", b.getF64FloatAttr(scale)));
  attrs.push_back(b.getNamedAttr("scale_str", b.getStringAttr(scale_str)));
  attrs.push_back(b.getNamedAttr("arg_q", b.getI64IntegerAttr(half_ptrs[0])));
  attrs.push_back(b.getNamedAttr("arg_k", b.getI64IntegerAttr(half_ptrs[1])));
  attrs.push_back(b.getNamedAttr("arg_v", b.getI64IntegerAttr(half_ptrs[2])));
  attrs.push_back(b.getNamedAttr("arg_po", b.getI64IntegerAttr(po_idx)));
  attrs.push_back(b.getNamedAttr("arg_plse", b.getI64IntegerAttr(plse_idx)));
  attrs.push_back(b.getNamedAttr("b_cnt_expr", b.getStringAttr(int_args[0])));
  attrs.push_back(b.getNamedAttr("h_q_expr", b.getStringAttr(int_args[1])));
  attrs.push_back(b.getNamedAttr("h_kv_expr", b.getStringAttr(int_args[2])));
  attrs.push_back(b.getNamedAttr("lkv_expr", b.getStringAttr(int_args[3])));
  attrs.push_back(b.getNamedAttr("num_splits_expr", b.getStringAttr(int_args[4])));
  func->setAttr("amd.online_attn_plan", b.getDictionaryAttr(attrs));

  PassEventBuilder ev("amd-online-attn-lift");
  ev.set_triggered(true);
  ev.set_ir_mutated(true);
  ev.set_branch("gqa_decode_s1_" + dt + "_d" + std::to_string(d_head));
  ev.set_reason("lifted Split-K GQA decode online-softmax loop into amd.online_attn_plan");
  ev.add_feature_str("kind", "gqa_decode");
  ev.add_feature_str("dtype", dt);
  ev.add_feature_i64("head_dim", d_head);
  ev.add_feature_i64("reduce_count", reduce_count);
  ev.add_delta_i64("online_attn_lifted", 1);
  append_pass_event(func, ev);
  return true;
}

bool try_lift_2dot_online_attn(func::FuncOp func, const FuncContext &fc,
                               int64_t dot_count, int64_t reduce_count) {
  if (dot_count != 2)
    return false;

  scf::ForOp attn_loop;
  thl::DotOp dot1, dot2;
  bool has_max = false, has_sum = false, has_exp = false;
  func.walk([&](scf::ForOp fop) {
    if (attn_loop)
      return;
    SmallVector<thl::DotOp, 4> ldots;
    bool lmax = false, lsum = false, lexp = false;
    fop.walk([&](Operation *op) {
      if (auto d = mlir::dyn_cast<thl::DotOp>(op))
        ldots.push_back(d);
      else if (auto r = mlir::dyn_cast<thl::ReduceOp>(op)) {
        if (r.getKind() == "max")
          lmax = true;
        if (r.getKind() == "sum")
          lsum = true;
      } else if (mlir::isa<math::ExpOp, math::Exp2Op>(op)) {
        lexp = true;
      }
    });
    if (ldots.size() == 2 && lmax && lsum && lexp) {
      attn_loop = fop;
      dot1 = ldots[0];
      dot2 = ldots[1];
      has_max = lmax;
      has_sum = lsum;
      has_exp = lexp;
    }
  });
  if (!attn_loop || !has_max || !has_sum || !has_exp || !dot1 || !dot2)
    return false;

  auto q_load = trace_load_op(dot1.getLhs());
  auto k_load = trace_load_op(dot1.getRhs());
  auto v_load = trace_load_op(dot2.getRhs());
  if (!q_load || !k_load || !v_load)
    return false;

  int64_t q_idx = fc.resolve_arg_idx(q_load->getBase());
  int64_t k_idx = fc.resolve_arg_idx(k_load->getBase());
  int64_t v_idx = fc.resolve_arg_idx(v_load->getBase());
  if (q_idx < 0 || k_idx < 0 || v_idx < 0)
    return false;

  const std::string &q_dt = fc.params[q_idx].dtype_str;
  if (q_dt != "bf16" && q_dt != "f16")
    return false;
  if (fc.params[k_idx].dtype_str != q_dt || fc.params[v_idx].dtype_str != q_dt)
    return false;

  int64_t bm_tile = 64, bn_tile = 64, d_head = 128;
  if (auto qr = mlir::dyn_cast<RankedTensorType>(dot1.getLhs().getType()),
      or_t = mlir::dyn_cast<RankedTensorType>(dot2.getResult().getType());
      qr && or_t && qr.getRank() == 2 && or_t.getRank() == 2) {
    // Reject MLA (D_QK != D_VO) and small ragged/paged M tiles (< 32).
    if (qr.getShape()[0] < 32 || qr.getShape() != or_t.getShape())
      return false;
    bm_tile = qr.getShape()[0];
    d_head = qr.getShape()[1];
  }
  if (auto kr = mlir::dyn_cast<RankedTensorType>(dot1.getRhs().getType());
      kr && kr.getRank() == 2 && kr.getShape()[1] > 0) {
    bn_tile = kr.getShape()[1];
  }

  // Reject folded GQA (offs_m // KV_GROUP in q_load offset).
  if (contains_op_recursive(
          q_load->getOffset(),
          [](Operation *op) {
            return mlir::isa<arith::DivSIOp, arith::RemSIOp>(op) &&
                   contains_op_recursive(
                       op->getOperand(0),
                       [](Operation *x) { return mlir::isa<thl::ArangeOp>(x); },
                       4);
          },
          6)) {
    return false;
  }

  int64_t o_idx = -1, lse_idx = -1;
  func.walk([&](thl::StoreOp so) {
    if (attn_loop->isAncestor(so))
      return;
    int64_t idx = fc.resolve_arg_idx(so.getBase());
    if (idx >= 0) {
      if (fc.params[idx].dtype_str == "f32" && idx != q_idx && lse_idx < 0)
        lse_idx = idx;
      else if (o_idx < 0)
        o_idx = idx;
    }
  });
  if (o_idx < 0 || fc.params[o_idx].dtype_str != q_dt)
    return false;

  // Reject ragged indptr (>= 2 distinct i32/i64 memrefs outside attn_loop or
  // i32/i64 loads inside another scf.for) and paged KV (divsi/remsi on i32 in attn_loop).
  SmallVector<int64_t, 4> pre_i32_ptrs;
  bool bad_i32_idx = false;
  func.walk([&](thl::LoadOp lo) {
    int64_t idx = fc.resolve_arg_idx(lo.getBase());
    if (idx < 0)
      return;
    if (fc.params[idx].dtype_str != "i32" && fc.params[idx].dtype_str != "i64")
      return;
    if (attn_loop->isAncestor(lo)) {
      if (contains_op_recursive(
              lo.getOffset(),
              [](Operation *op) {
                return mlir::isa<arith::DivSIOp, arith::RemSIOp>(op);
              },
              8)) {
        bad_i32_idx = true;
      }
    } else {
      for (Operation *p = lo->getParentOp(); p && p != func.getOperation();
           p = p->getParentOp()) {
        if (mlir::isa<scf::ForOp>(p)) {
          bad_i32_idx = true;
          break;
        }
      }
      if (std::find(pre_i32_ptrs.begin(), pre_i32_ptrs.end(), idx) ==
          pre_i32_ptrs.end())
        pre_i32_ptrs.push_back(idx);
    }
  });
  if (bad_i32_idx || pre_i32_ptrs.size() >= 2)
    return false;

  bool has_pid0 = false, has_pid1 = false;
  func.walk([&](thl::ProgramIdOp pid) {
    if (pid.getAxis() == 0)
      has_pid0 = true;
    if (pid.getAxis() == 1)
      has_pid1 = true;
  });

  bool q_uses_pid0 = depends_on_pid(q_load->getOffset(), 0, 10);
  bool q_uses_pid1 = depends_on_pid(q_load->getOffset(), 1, 10);
  int32_t m_pid_axis = 0;
  if (!(q_uses_pid1 && !q_uses_pid0)) {
    Block *body = &func.getBody().front();
    for (Operation &op : *body) {
      if (auto add = mlir::dyn_cast<arith::AddIOp>(&op)) {
        auto rt = mlir::dyn_cast<RankedTensorType>(add.getResult().getType());
        if (!rt || rt.getRank() != 1)
          continue;
        bool has_arange = contains_op_recursive(
            add.getResult(), [](Operation *x) { return mlir::isa<thl::ArangeOp>(x); },
            4);
        if (has_arange) {
          if (depends_on_pid(add.getResult(), 1, 8) &&
              !depends_on_pid(add.getResult(), 0, 8)) {
            m_pid_axis = 1;
            break;
          } else if (depends_on_pid(add.getResult(), 0, 8) &&
                     !depends_on_pid(add.getResult(), 1, 8)) {
            m_pid_axis = 0;
            break;
          }
        }
      }
    }
  }
  int32_t bh_pid_axis = (m_pid_axis == 0) ? 1 : 0;
  std::string grid_mode = (m_pid_axis == 0) ? "m_bh" : "bh_m";

  SparseChainInfo sp = analyze_sparse_and_scoremod(
      func, attn_loop, fc, q_idx, k_idx, v_idx, o_idx, lse_idx, m_pid_axis,
      pre_i32_ptrs);

  // Extract scale from dot1 users (or scalar float arg / constexpr).
  bool loop_uses_exp2_only = true;
  attn_loop.walk([&](math::ExpOp) { loop_uses_exp2_only = false; });
  std::string scale_str;
  double scale_val = 1.0 / std::sqrt(static_cast<double>(d_head));

  auto trace_scale_arg = [&](Operation *seed) {
    SmallVector<Operation *, 16> work{seed};
    DenseSet<Operation *> vis;
    while (!work.empty()) {
      Operation *cur = work.pop_back_val();
      if (!vis.insert(cur).second)
        continue;
      for (Value opnd : cur->getOperands()) {
        int64_t ai = fc.resolve_arg_idx(opnd, 4);
        if (ai >= 0 && fc.params[ai].is_float &&
            fc.arg_name(ai) != sp.softcap_str) {
          scale_str = fc.arg_name(ai);
          return;
        }
        if (auto *dop = opnd.getDefiningOp()) {
          if (mlir::isa<arith::MulFOp, thl::SplatOp, thl::BroadcastOp,
                        arith::ExtFOp>(dop)) {
            work.push_back(dop);
          }
        }
      }
    }
  };
  for (Operation *u : dot1.getResult().getUsers()) {
    if (auto mf = mlir::dyn_cast<arith::MulFOp>(u)) {
      trace_scale_arg(mf);
      if (scale_str.empty()) {
        Value other =
            (mf.getLhs() == dot1.getResult()) ? mf.getRhs() : mf.getLhs();
        if (auto cf = get_const_float(other)) {
          double val = *cf;
          if (loop_uses_exp2_only)
            val /= 1.4426950408889634;
          if (val > 0.0) {
            scale_val = val;
            std::ostringstream oss;
            oss << val;
            scale_str = oss.str();
          }
        }
      }
    }
  }
  if (scale_str.empty()) {
    for (const auto &p : fc.params) {
      if (!p.is_memref && p.is_float && p.name != sp.softcap_str) {
        scale_str = p.name;
        break;
      }
    }
  }
  if (scale_str.empty()) {
    if (auto sf = fc.find_ce_float({"SM_SCALE", "sm_scale", "SCALE", "scale"})) {
      scale_val = *sf;
      std::ostringstream oss;
      oss << *sf;
      scale_str = oss.str();
    } else {
      std::ostringstream oss;
      oss << scale_val;
      scale_str = oss.str();
    }
  }

  if (auto d_ce = fc.find_ce_int({"HEAD_DIM", "D_HEAD", "BLOCK_DMODEL", "D"}))
    d_head = *d_ce;
  if (auto bm_ce = fc.find_ce_int({"BM", "BLOCK_M"}); bm_ce && *bm_ce > 0)
    bm_tile = *bm_ce;
  if (auto bn_ce = fc.find_ce_int({"BN", "BLOCK_N"}); bn_ce && *bn_ce > 0)
    bn_tile = *bn_ce;

  std::string lq_str = find_cmp_bound_cpp(q_load->getMask(), fc, m_pid_axis, false);
  if (lq_str.empty()) {
    if (auto lq_ce = fc.find_ce_int({"L_Q", "SEQ_LEN", "L", "N_CTX"}))
      lq_str = std::to_string(*lq_ce);
  }
  if (lq_str.empty()) {
    for (const auto &p : fc.params) {
      if (!p.is_memref && p.is_int) {
        lq_str = p.name;
        break;
      }
    }
  }

  std::string lkv_str =
      sp.is_block_sparse ? "" : expr_to_cpp(attn_loop.getUpperBound(), fc);
  if (lkv_str.empty() || lkv_str.find("@pid") != std::string::npos) {
    std::string km = find_cmp_bound_cpp(k_load->getMask(), fc, -1, true);
    if (!km.empty())
      lkv_str = km;
  }
  if (lkv_str.empty() || lkv_str.find("@pid") != std::string::npos)
    lkv_str = lq_str;

  std::string kv_group_str = "1";
  int64_t kv_group_const = 1;
  if (auto kvg = fc.find_ce_int({"KV_GROUP", "KV_GROUP_SIZE", "GQA_GROUP"})) {
    kv_group_const = std::max<int64_t>(1, *kvg);
    kv_group_str = std::to_string(kv_group_const);
  } else {
    func.walk([&](arith::DivSIOp d) {
      if (d.getLhs().getDefiningOp<arith::RemSIOp>() &&
          depends_on_pid(d.getLhs(), bh_pid_axis, 4)) {
        std::string r = expr_to_cpp(d.getRhs(), fc);
        if (!r.empty())
          kv_group_str = r;
        if (auto c = get_const_int(d.getRhs()); c && *c > 0)
          kv_group_const = *c;
      }
    });
  }

  std::string hq_str;
  if (auto hq_ce = fc.find_ce_int({"H_Q", "HEADS_Q", "NUM_HEADS"})) {
    hq_str = std::to_string(*hq_ce);
  } else {
    func.walk([&](arith::RemSIOp r) {
      if (depends_on_pid(r.getLhs(), bh_pid_axis, 4)) {
        std::string rhs = expr_to_cpp(r.getRhs(), fc);
        if (!rhs.empty())
          hq_str = rhs;
      }
    });
  }
  if (hq_str.empty())
    hq_str = "1";

  std::string bh_str = (m_pid_axis == 0) ? "gridDim.y" : "gridDim.x";
  if (!has_pid1 && !hq_str.empty())
    bh_str = hq_str;

  const bool is_sparse = sp.has_softcap || sp.has_alibi || sp.is_block_sparse ||
                         sp.has_window;
  const std::string kind = is_sparse ? "sparse_attn" : "flash_attn";
  const bool auto_tile = is_auto_tile_func(func, fc);

  OpBuilder b(func.getContext());
  SmallVector<NamedAttribute, 32> attrs;
  attrs.push_back(b.getNamedAttr("kind", b.getStringAttr(kind)));
  attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(q_dt)));
  attrs.push_back(b.getNamedAttr("head_dim", b.getI64IntegerAttr(d_head)));
  attrs.push_back(b.getNamedAttr("block_m", b.getI64IntegerAttr(bm_tile)));
  attrs.push_back(b.getNamedAttr("block_n", b.getI64IntegerAttr(bn_tile)));
  attrs.push_back(b.getNamedAttr("auto_tile", b.getBoolAttr(auto_tile)));
  attrs.push_back(b.getNamedAttr("grid_2d", b.getBoolAttr(has_pid1)));
  attrs.push_back(b.getNamedAttr("grid_mode", b.getStringAttr(grid_mode)));
  attrs.push_back(b.getNamedAttr("causal", b.getBoolAttr(sp.causal)));
  attrs.push_back(b.getNamedAttr("causal_offset", b.getI64IntegerAttr(sp.causal_offset)));
  attrs.push_back(b.getNamedAttr("has_window", b.getBoolAttr(sp.has_window)));
  attrs.push_back(b.getNamedAttr("window_const", b.getI64IntegerAttr(sp.window_const)));
  attrs.push_back(b.getNamedAttr("window_str", b.getStringAttr(sp.window_str)));
  attrs.push_back(b.getNamedAttr("has_softcap", b.getBoolAttr(sp.has_softcap)));
  attrs.push_back(b.getNamedAttr("softcap_val", b.getF64FloatAttr(sp.softcap_val)));
  attrs.push_back(b.getNamedAttr("softcap_str", b.getStringAttr(sp.softcap_str)));
  attrs.push_back(b.getNamedAttr("has_alibi", b.getBoolAttr(sp.has_alibi)));
  attrs.push_back(b.getNamedAttr("alibi_before_softcap", b.getBoolAttr(sp.alibi_before_softcap)));
  attrs.push_back(b.getNamedAttr("is_block_sparse", b.getBoolAttr(sp.is_block_sparse)));
  attrs.push_back(b.getNamedAttr("scale_val", b.getF64FloatAttr(scale_val)));
  attrs.push_back(b.getNamedAttr("scale_str", b.getStringAttr(scale_str)));
  attrs.push_back(b.getNamedAttr("lq_expr", b.getStringAttr(lq_str)));
  attrs.push_back(b.getNamedAttr("lkv_expr", b.getStringAttr(lkv_str)));
  attrs.push_back(b.getNamedAttr("bh_expr", b.getStringAttr(bh_str)));
  attrs.push_back(b.getNamedAttr("hq_expr", b.getStringAttr(hq_str)));
  attrs.push_back(b.getNamedAttr("kv_group_str", b.getStringAttr(kv_group_str)));
  attrs.push_back(b.getNamedAttr("kv_group_const", b.getI64IntegerAttr(kv_group_const)));
  attrs.push_back(b.getNamedAttr("arg_q", b.getI64IntegerAttr(q_idx)));
  attrs.push_back(b.getNamedAttr("arg_k", b.getI64IntegerAttr(k_idx)));
  attrs.push_back(b.getNamedAttr("arg_v", b.getI64IntegerAttr(v_idx)));
  attrs.push_back(b.getNamedAttr("arg_o", b.getI64IntegerAttr(o_idx)));
  attrs.push_back(b.getNamedAttr("arg_lse", b.getI64IntegerAttr(lse_idx)));
  attrs.push_back(b.getNamedAttr("arg_alibi", b.getI64IntegerAttr(sp.arg_alibi)));
  attrs.push_back(b.getNamedAttr("arg_indptr", b.getI64IntegerAttr(sp.arg_indptr)));
  attrs.push_back(b.getNamedAttr("arg_indices", b.getI64IntegerAttr(sp.arg_indices)));
  func->setAttr("amd.online_attn_plan", b.getDictionaryAttr(attrs));

  PassEventBuilder ev("amd-online-attn-lift");
  ev.set_triggered(true);
  ev.set_ir_mutated(true);
  ev.set_branch(kind + "_" + q_dt + "_d" + std::to_string(d_head));
  ev.set_reason("lifted 2-dot online softmax loop into amd.online_attn_plan");
  ev.add_feature_str("kind", kind);
  ev.add_feature_str("dtype", q_dt);
  ev.add_feature_i64("head_dim", d_head);
  ev.add_feature_i64("block_m", bm_tile);
  ev.add_feature_i64("block_n", bn_tile);
  ev.add_feature_bool("auto_tile", auto_tile);
  ev.add_feature_i64("dot_count", dot_count);
  ev.add_feature_i64("reduce_count", reduce_count);
  ev.add_delta_i64("online_attn_lifted", 1);
  append_pass_event(func, ev);
  return true;
}

struct AmdOnlineAttnLiftPass
    : public PassWrapper<AmdOnlineAttnLiftPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdOnlineAttnLiftPass)
  AmdOnlineAttnLiftPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdOnlineAttnLiftPass(const AmdOnlineAttnLiftPass &) = default;

  StringRef getArgument() const final { return "amd-online-attn-lift"; }
  StringRef getDescription() const final {
    return "Lift 2-dot online softmax loops and Split-K GQA decode patterns in MLIR";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect,
                    tensor::TensorDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    (void)spec_;
    (void)opts_;
    ModuleOp mod = getOperation();
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      int64_t dot_count = 0, reduce_count = 0, loop_count = 0;
      func.walk([&](Operation *op) {
        if (mlir::isa<thl::DotOp>(op))
          ++dot_count;
        else if (mlir::isa<thl::ReduceOp>(op))
          ++reduce_count;
        else if (mlir::isa<scf::ForOp>(op))
          ++loop_count;
      });

      FuncContext fc(func);
      if (try_lift_flash_attention_op(func, fc, dot_count, reduce_count))
        continue;
      if (try_lift_gqa_decode_combine(func, fc, dot_count, reduce_count, loop_count))
        continue;
      if (try_lift_gqa_decode_s1(func, fc, dot_count, reduce_count, loop_count))
        continue;
      try_lift_2dot_online_attn(func, fc, dot_count, reduce_count);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 2: AmdMfmaDualityPass ("amd-mfma-duality")
// ---------------------------------------------------------------------------

struct AmdMfmaDualityPass
    : public PassWrapper<AmdMfmaDualityPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdMfmaDualityPass)
  AmdMfmaDualityPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdMfmaDualityPass(const AmdMfmaDualityPass &) = default;

  StringRef getArgument() const final { return "amd-mfma-duality"; }
  StringRef getDescription() const final {
    return "Plan zero-transpose 32x32x8 MFMA P*V register duality within 32 KiB LDS";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      auto plan = func->getAttrOfType<DictionaryAttr>("amd.online_attn_plan");
      if (!plan)
        continue;
      auto kind_attr = plan.getAs<StringAttr>("kind");
      if (!kind_attr)
        continue;
      std::string kind = kind_attr.getValue().str();
      if (kind != "flash_attn" && kind != "sparse_attn")
        continue;

      const int64_t d = plan.getAs<IntegerAttr>("head_dim")
                            ? plan.getAs<IntegerAttr>("head_dim").getInt()
                            : 128;
      const int64_t block_m_ir = plan.getAs<IntegerAttr>("block_m")
                                     ? plan.getAs<IntegerAttr>("block_m").getInt()
                                     : 64;
      const int64_t block_n_ir = plan.getAs<IntegerAttr>("block_n")
                                     ? plan.getAs<IntegerAttr>("block_n").getInt()
                                     : 64;
      const bool auto_tile = plan.getAs<BoolAttr>("auto_tile") &&
                             plan.getAs<BoolAttr>("auto_tile").getValue();
      const bool is_bsparse = plan.getAs<BoolAttr>("is_block_sparse") &&
                              plan.getAs<BoolAttr>("is_block_sparse").getValue();
      const std::string dtype = plan.getAs<StringAttr>("dtype")
                                    ? plan.getAs<StringAttr>("dtype").getValue().str()
                                    : "f16";

      const bool disable_all = has_override_true(opts_, "disable_all");
      const bool disable_duality =
          disable_all || has_override_true(opts_, "disable_duality");
      const bool disable_fast_exp2 =
          disable_all || has_override_true(opts_, "disable_fast_exp2");
      const bool disable_pipeline =
          disable_all || has_override_true(opts_, "disable_pipeline");
      const bool disable_reg_db =
          disable_pipeline || has_override_true(opts_, "disable_reg_db");
      const bool disable_sched_barrier =
          disable_all || has_override_true(opts_, "disable_sched_barrier");
      const bool disable_xor =
          disable_all || has_override_true(opts_, "disable_xor");
      const bool disable_vec4 =
          disable_all || has_override_true(opts_, "disable_vec4");

      const bool can_duality =
          !disable_duality && d >= spec_.mfma_m && (d % spec_.mfma_m) == 0;
      const bool use_fast_exp2 = !disable_fast_exp2;
      const bool use_pipeline = !disable_pipeline;
      const bool use_reg_double_buf = !disable_reg_db;
      const bool use_sched_barrier = !disable_sched_barrier;

      const bool default_mfma32 =
          (kind == "flash_attn") && can_duality && use_pipeline &&
          !disable_all && !disable_xor && !disable_vec4 &&
          !has_override_true(opts_, "mfma_16x16") &&
          !(!auto_tile && block_m_ir > 0 && block_m_ir < 64) &&
          (d >= 128) && ((d % 32) == 0);
      const bool req_mfma32 =
          can_duality &&
          (default_mfma32 || has_override_true(opts_, "mfma_32x32")) &&
          (d % 32) == 0 && d >= 32;

      const int64_t mfma_m = req_mfma32 ? spec_.mfma32_m : spec_.mfma_m;
      const int64_t mfma_n = req_mfma32 ? spec_.mfma32_n : spec_.mfma_n;
      const int64_t mfma_k = req_mfma32 ? spec_.mfma32_k : spec_.mfma_k;
      const int64_t q_step = mfma_m;

      const bool promote_8wave_ds =
          (spec_.arch == AmdArch::Gfx942) && (kind == "flash_attn") &&
          req_mfma32 && (d == 128) && auto_tile && !is_bsparse &&
          !disable_pipeline && !disable_xor &&
          !has_override_true(opts_, "disable_8wave");
      const int64_t waves_per_eu =
          clamp_i64(override_int(opts_, "waves_per_eu", promote_8wave_ds ? 1 : 2), 1, 4);
      const bool honor_attn_tile = !auto_tile && block_m_ir >= q_step;
      int64_t def_bm = (d <= 64 && !is_bsparse)
                           ? 128
                           : (promote_8wave_ds
                                  ? 256
                                  : ((req_mfma32 && kind == "flash_attn") ? 128 : 64));
      int64_t def_bn = (d >= 128 && !is_bsparse && !req_mfma32) ? 32 : 64;
      if (honor_attn_tile) {
        def_bm = block_m_ir;
        if (is_bsparse && block_n_ir >= 16)
          def_bn = block_n_ir;
      }

      int64_t bm = std::max<int64_t>(q_step, align16_i64(override_int(opts_, "bm", def_bm)));
      int64_t bn = std::max<int64_t>(q_step, align16_i64(override_int(opts_, "bn", def_bn)));
      if ((bm % q_step) != 0)
        bm = ((bm + q_step - 1) / q_step) * q_step;
      if ((bn % q_step) != 0)
        bn = ((bn + q_step - 1) / q_step) * q_step;

      int64_t num_waves =
          clamp_i64(override_int(opts_, "num_waves", bm / q_step), 1, 8);
      if ((bm % (num_waves * q_step)) != 0)
        num_waves = std::max<int64_t>(1, bm / q_step);
      const int64_t block_x = num_waves * spec_.wave_size;

      int64_t stages = 1;
      int64_t pad_elems = 4;
      std::string swizzle_mode = "pad4";
      int64_t lds_bytes = 0;
      int64_t vec_load_elems = 4;
      int64_t vec_store_elems = 1;
      int64_t sched_rounds = 0;

      if (can_duality) {
        const bool d_pow2 = d >= 32 && (d & (d - 1)) == 0;
        const bool bn_pow2 = bn >= 32 && (bn & (bn - 1)) == 0;
        const bool use_xor = !disable_xor && d_pow2 && bn_pow2;
        pad_elems = disable_all ? 0 : (use_xor ? 0 : 4);
        swizzle_mode = use_xor ? "xor8" : (disable_all ? "none" : "pad4");
        auto calc_lds = [&](int64_t bn_v, int64_t stg) -> int64_t {
          int64_t k_elems = bn_v * (d + pad_elems);
          int64_t vt_elems = d * (bn_v + pad_elems);
          return stg * (k_elems + vt_elems) * 2;
        };
        const int64_t lds_budget = (num_waves >= 8)
                                       ? spec_.hard_lds_bytes
                                       : spec_.occupancy_cliff_bytes;
        if (!use_pipeline) {
          stages = 1;
        } else if (has_override_key(opts_, "stages")) {
          stages = clamp_i64(override_int(opts_, "stages", 1), 1, 2);
        } else if ((num_waves >= 8 ||
                    (spec_.arch == AmdArch::Gfx942 && kind == "flash_attn")) &&
                   calc_lds(bn, 2) <= lds_budget) {
          stages = 2;
        }
        // Strictly clamp static LDS <= 32 KiB (or 64 KiB for 8-wave CTAs that already saturate 8 waves/CU).
        while (stages > 1 && calc_lds(bn, stages) > lds_budget)
          --stages;
        if (calc_lds(bn, stages) > lds_budget) {
          bn = 32;
          if (!use_xor && !disable_all)
            pad_elems = 4;
        }
        lds_bytes = calc_lds(bn, stages);
        vec_load_elems = (!disable_vec4 && (d % 8) == 0 && (bn % 8) == 0)
                             ? 8
                             : (disable_vec4 ? 1 : 4);
        vec_store_elems = (!disable_vec4 && (d % 4) == 0) ? 4 : 1;
        sched_rounds = use_sched_barrier
                           ? clamp_i64(override_int(opts_, "sched_rounds", 1), 1, 4)
                           : 0;
      } else {
        stages = 1;
        pad_elems = disable_all ? 0 : 4;
        swizzle_mode = disable_all ? "none" : "pad4";
        auto calc_legacy_lds = [&](int64_t bm_v, int64_t bn_v) -> int64_t {
          int64_t kv_stride = d + pad_elems;
          int64_t k_bytes = bn_v * kv_stride * 2;
          int64_t v_bytes = bn_v * kv_stride * 2;
          int64_t p_bytes = bm_v * (bn_v + pad_elems) * 2;
          return std::max(k_bytes, p_bytes) + v_bytes;
        };
        lds_bytes = calc_legacy_lds(bm, bn);
        if (lds_bytes > spec_.occupancy_cliff_bytes) {
          bn = 32;
          lds_bytes = calc_legacy_lds(bm, bn);
        }
        if (lds_bytes > spec_.occupancy_cliff_bytes && bm > 64) {
          bm = 64;
          num_waves = std::max<int64_t>(1, bm / q_step);
          lds_bytes = calc_legacy_lds(bm, bn);
        }
        vec_load_elems = disable_vec4 ? 1 : 4;
        vec_store_elems = 1;
      }

      const bool within_cliff = (lds_bytes <= spec_.occupancy_cliff_bytes);
      const std::string duality_mode =
          req_mfma32 ? ("duality_zero_transpose_32x32_d" + std::to_string(d))
                     : (can_duality ? ("duality_zero_transpose_d" + std::to_string(d))
                                    : ("legacy_q_vgpr_shfl_d" + std::to_string(d)));
      const std::string atom_id = std::string(
          req_mfma32 ? (dtype == "bf16" ? spec_.mfma32_bf16_atom : spec_.mfma32_f16_atom)
                     : (dtype == "bf16" ? spec_.mfma_bf16_atom : spec_.mfma_f16_atom));
      const std::string mfma_intrinsic = std::string(
          req_mfma32 ? (dtype == "bf16" ? spec_.mfma32_bf16_intrinsic : spec_.mfma32_f16_intrinsic)
                     : (dtype == "bf16" ? spec_.mfma_bf16_intrinsic : spec_.mfma_f16_intrinsic));

      OpBuilder b(func.getContext());
      SmallVector<NamedAttribute, 24> attrs;
      attrs.push_back(b.getNamedAttr("use_attn_duality", b.getBoolAttr(can_duality)));
      attrs.push_back(b.getNamedAttr("duality_mode", b.getStringAttr(duality_mode)));
      attrs.push_back(b.getNamedAttr("mfma_m", b.getI64IntegerAttr(mfma_m)));
      attrs.push_back(b.getNamedAttr("mfma_n", b.getI64IntegerAttr(mfma_n)));
      attrs.push_back(b.getNamedAttr("mfma_k", b.getI64IntegerAttr(mfma_k)));
      attrs.push_back(b.getNamedAttr("atom_id", b.getStringAttr(atom_id)));
      attrs.push_back(b.getNamedAttr("mfma_intrinsic", b.getStringAttr(mfma_intrinsic)));
      attrs.push_back(b.getNamedAttr("bm", b.getI64IntegerAttr(bm)));
      attrs.push_back(b.getNamedAttr("bn", b.getI64IntegerAttr(bn)));
      attrs.push_back(b.getNamedAttr("num_waves", b.getI64IntegerAttr(num_waves)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("stages", b.getI64IntegerAttr(stages)));
      attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
      attrs.push_back(b.getNamedAttr("pad_elems", b.getI64IntegerAttr(pad_elems)));
      attrs.push_back(b.getNamedAttr("swizzle_mode", b.getStringAttr(swizzle_mode)));
      attrs.push_back(b.getNamedAttr("use_fast_exp2", b.getBoolAttr(use_fast_exp2)));
      attrs.push_back(b.getNamedAttr("use_pipeline", b.getBoolAttr(use_pipeline)));
      attrs.push_back(b.getNamedAttr("use_reg_double_buf", b.getBoolAttr(use_reg_double_buf)));
      attrs.push_back(b.getNamedAttr("use_sched_barrier", b.getBoolAttr(use_sched_barrier)));
      attrs.push_back(b.getNamedAttr("vec_load_elems", b.getI64IntegerAttr(vec_load_elems)));
      attrs.push_back(b.getNamedAttr("vec_store_elems", b.getI64IntegerAttr(vec_store_elems)));
      attrs.push_back(b.getNamedAttr("sched_rounds", b.getI64IntegerAttr(sched_rounds)));
      attrs.push_back(b.getNamedAttr("waves_per_eu", b.getI64IntegerAttr(waves_per_eu)));
      attrs.push_back(b.getNamedAttr("within_occupancy_cliff", b.getBoolAttr(within_cliff)));
      func->setAttr("amd.mfma_duality", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-mfma-duality");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(duality_mode);
      ev.set_reason(can_duality
                        ? "planned zero-transpose MFMA P*V register duality within 32 KiB LDS"
                        : "duality disabled via override; using wave64 Q-in-VGPR path");
      ev.add_feature_bool("use_attn_duality", can_duality);
      ev.add_feature_i64("mfma_m", mfma_m);
      ev.add_feature_i64("bm", bm);
      ev.add_feature_i64("bn", bn);
      ev.add_feature_i64("stages", stages);
      ev.add_feature_i64("lds_bytes", lds_bytes);
      ev.add_feature_str("swizzle", swizzle_mode);
      ev.add_feature_bool("within_occupancy_cliff", within_cliff);
      ev.add_delta_i64("bm", bm);
      ev.add_delta_i64("bn", bn);
      ev.add_delta_i64("lds_bytes", lds_bytes);
      append_pass_event(func, ev);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 3: AmdSparseLoopPrunePass ("amd-sparse-loop-prune")
// ---------------------------------------------------------------------------

struct AmdSparseLoopPrunePass
    : public PassWrapper<AmdSparseLoopPrunePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdSparseLoopPrunePass)
  AmdSparseLoopPrunePass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdSparseLoopPrunePass(const AmdSparseLoopPrunePass &) = default;

  StringRef getArgument() const final { return "amd-sparse-loop-prune"; }
  StringRef getDescription() const final {
    return "Extract causal/SWA/block-CSR loop bounds and score-mod SSA chains";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    (void)spec_;
    ModuleOp mod = getOperation();
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      auto plan = func->getAttrOfType<DictionaryAttr>("amd.online_attn_plan");
      if (!plan)
        continue;
      auto kind_attr = plan.getAs<StringAttr>("kind");
      if (!kind_attr)
        continue;
      std::string kind = kind_attr.getValue().str();
      if (kind != "flash_attn" && kind != "sparse_attn")
        continue;

      const bool disable_all = has_override_true(opts_, "disable_all");
      const bool use_interior_unmasked =
          !disable_all && !has_override_true(opts_, "disable_unmasked");

      const bool causal =
          plan.getAs<BoolAttr>("causal") && plan.getAs<BoolAttr>("causal").getValue();
      const int64_t causal_offset =
          plan.getAs<IntegerAttr>("causal_offset")
              ? plan.getAs<IntegerAttr>("causal_offset").getInt()
              : 0;
      const bool has_window = plan.getAs<BoolAttr>("has_window") &&
                              plan.getAs<BoolAttr>("has_window").getValue();
      const int64_t window_const =
          plan.getAs<IntegerAttr>("window_const")
              ? plan.getAs<IntegerAttr>("window_const").getInt()
              : -1;
      const std::string window_str =
          plan.getAs<StringAttr>("window_str")
              ? plan.getAs<StringAttr>("window_str").getValue().str()
              : "";
      const bool has_softcap = plan.getAs<BoolAttr>("has_softcap") &&
                               plan.getAs<BoolAttr>("has_softcap").getValue();
      const double softcap_val =
          plan.getAs<FloatAttr>("softcap_val")
              ? plan.getAs<FloatAttr>("softcap_val").getValueAsDouble()
              : 0.0;
      const std::string softcap_str =
          plan.getAs<StringAttr>("softcap_str")
              ? plan.getAs<StringAttr>("softcap_str").getValue().str()
              : "";
      const bool has_alibi = plan.getAs<BoolAttr>("has_alibi") &&
                             plan.getAs<BoolAttr>("has_alibi").getValue();
      const bool alibi_before_softcap =
          plan.getAs<BoolAttr>("alibi_before_softcap") &&
          plan.getAs<BoolAttr>("alibi_before_softcap").getValue();
      const bool is_block_sparse =
          plan.getAs<BoolAttr>("is_block_sparse") &&
          plan.getAs<BoolAttr>("is_block_sparse").getValue();

      std::string prune_kind = "dense_full";
      std::string k_bounds = "k0 in [0, Lkv)";
      if (is_block_sparse) {
        prune_kind = "block_csr";
        k_bounds = "bi in [indptr[row_id], indptr[row_id + 1])";
      } else if (has_window && (has_alibi || has_softcap)) {
        prune_kind = "compositional_3in1";
        k_bounds = "k0 in [max(0, q0 - WIN + 1), min(Lkv, q0 + BM))";
      } else if (has_window) {
        prune_kind = "swa_causal";
        k_bounds = "k0 in [max(0, q0 - WIN + 1), min(Lkv, q0 + BM))";
      } else if (has_alibi || has_softcap) {
        prune_kind = causal ? "scoremod_causal" : "scoremod_full";
        k_bounds = causal ? "k0 in [0, min(Lkv, q0 + BM))" : "k0 in [0, Lkv)";
      } else if (causal) {
        prune_kind = "causal";
        k_bounds = "k0 in [0, min(Lkv, q0 + BM))";
      }

      // Mutate scf.for KV loop with verified structural pruning metadata.
      OpBuilder b(func.getContext());
      bool loop_annotated = false;
      func.walk([&](scf::ForOp fop) {
        int64_t loop_dots = 0;
        fop.walk([&](thl::DotOp) { ++loop_dots; });
        if (loop_dots == 2) {
          fop->setAttr("tenon.sparse_pruned", b.getStringAttr(prune_kind));
          fop->setAttr("tenon.interior_unmasked",
                       b.getBoolAttr(use_interior_unmasked));
          loop_annotated = true;
        }
      });

      SmallVector<NamedAttribute, 16> attrs;
      attrs.push_back(b.getNamedAttr("prune_kind", b.getStringAttr(prune_kind)));
      attrs.push_back(b.getNamedAttr("k_bounds", b.getStringAttr(k_bounds)));
      attrs.push_back(b.getNamedAttr("use_interior_unmasked",
                                     b.getBoolAttr(use_interior_unmasked)));
      attrs.push_back(b.getNamedAttr("causal", b.getBoolAttr(causal)));
      attrs.push_back(b.getNamedAttr("causal_offset", b.getI64IntegerAttr(causal_offset)));
      attrs.push_back(b.getNamedAttr("has_window", b.getBoolAttr(has_window)));
      attrs.push_back(b.getNamedAttr("window_const", b.getI64IntegerAttr(window_const)));
      attrs.push_back(b.getNamedAttr("window_str", b.getStringAttr(window_str)));
      attrs.push_back(b.getNamedAttr("has_softcap", b.getBoolAttr(has_softcap)));
      attrs.push_back(b.getNamedAttr("softcap_val", b.getF64FloatAttr(softcap_val)));
      attrs.push_back(b.getNamedAttr("softcap_str", b.getStringAttr(softcap_str)));
      attrs.push_back(b.getNamedAttr("has_alibi", b.getBoolAttr(has_alibi)));
      attrs.push_back(b.getNamedAttr("alibi_before_softcap",
                                     b.getBoolAttr(alibi_before_softcap)));
      attrs.push_back(b.getNamedAttr("is_block_sparse", b.getBoolAttr(is_block_sparse)));
      func->setAttr("amd.sparse_prune_plan", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-sparse-loop-prune");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(prune_kind);
      ev.set_reason("pruned KV loop bounds and extracted score-mod SSA chain");
      ev.add_feature_str("prune_kind", prune_kind);
      ev.add_feature_bool("causal", causal);
      ev.add_feature_bool("has_window", has_window);
      ev.add_feature_bool("has_softcap", has_softcap);
      ev.add_feature_bool("has_alibi", has_alibi);
      ev.add_feature_bool("is_block_sparse", is_block_sparse);
      ev.add_feature_bool("use_interior_unmasked", use_interior_unmasked);
      ev.add_delta_bool("loop_annotated", loop_annotated);
      append_pass_event(func, ev);
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 4: AmdGqaXcdCoschedulePass ("amd-gqa-xcd-coschedule")
// ---------------------------------------------------------------------------

struct AmdGqaXcdCoschedulePass
    : public PassWrapper<AmdGqaXcdCoschedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdGqaXcdCoschedulePass)
  AmdGqaXcdCoschedulePass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdGqaXcdCoschedulePass(const AmdGqaXcdCoschedulePass &) = default;

  StringRef getArgument() const final { return "amd-gqa-xcd-coschedule"; }
  StringRef getDescription() const final {
    return "Co-locate GQA Q/KV head groups per MI300X XCD to maximize L2 hits";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    for (func::FuncOp func : mod.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      auto plan = func->getAttrOfType<DictionaryAttr>("amd.online_attn_plan");
      if (!plan)
        continue;
      auto kind_attr = plan.getAs<StringAttr>("kind");
      if (!kind_attr)
        continue;
      std::string kind = kind_attr.getValue().str();

      const bool disable_all = has_override_true(opts_, "disable_all");
      const bool disable_vec4 =
          disable_all || has_override_true(opts_, "disable_vec4");
      const bool disable_fast_exp2 =
          disable_all || has_override_true(opts_, "disable_fast_exp2");
      const bool disable_gqa_group =
          disable_all || has_override_true(opts_, "disable_gqa_group");
      const bool disable_xcd_swizzle =
          disable_all || has_override_true(opts_, "disable_xcd_swizzle");

      const int64_t d = plan.getAs<IntegerAttr>("head_dim")
                            ? plan.getAs<IntegerAttr>("head_dim").getInt()
                            : 128;
      OpBuilder b(func.getContext());

      if (kind == "flash_attn" || kind == "sparse_attn") {
        const std::string grid_mode =
            plan.getAs<StringAttr>("grid_mode")
                ? plan.getAs<StringAttr>("grid_mode").getValue().str()
                : "m_bh";
        const int64_t kv_group_const =
            plan.getAs<IntegerAttr>("kv_group_const")
                ? plan.getAs<IntegerAttr>("kv_group_const").getInt()
                : 1;
        const bool is_gfx942 = (spec_.arch == AmdArch::Gfx942);
        const bool use_xcd_swizzle =
            is_gfx942 && !disable_xcd_swizzle && (grid_mode == "m_bh");

        SmallVector<NamedAttribute, 8> attrs;
        attrs.push_back(b.getNamedAttr("use_xcd_swizzle", b.getBoolAttr(use_xcd_swizzle)));
        attrs.push_back(b.getNamedAttr("xcd_count", b.getI64IntegerAttr(spec_.xcd_count)));
        attrs.push_back(b.getNamedAttr("kv_group_const", b.getI64IntegerAttr(kv_group_const)));
        attrs.push_back(b.getNamedAttr("use_gqa_group_coschedule", b.getBoolAttr(false)));
        func->setAttr("amd.gqa_coschedule", b.getDictionaryAttr(attrs));

        PassEventBuilder ev("amd-gqa-xcd-coschedule");
        ev.set_triggered(true);
        ev.set_ir_mutated(true);
        ev.set_branch(use_xcd_swizzle ? "xcd8_gqa_kv_group_colocated"
                                      : "linear_bh_grid");
        ev.set_reason(use_xcd_swizzle
                          ? "co-located GQA Q/KV head groups across 8 CDNA3 XCDs for L2 reuse"
                          : "standard 2D grid without XCD remapping");
        ev.add_feature_bool("use_xcd_swizzle", use_xcd_swizzle);
        ev.add_feature_i64("xcd_count", spec_.xcd_count);
        ev.add_feature_i64("kv_group_const", kv_group_const);
        ev.add_delta_bool("use_xcd_swizzle", use_xcd_swizzle);
        append_pass_event(func, ev);
      } else if (kind == "gqa_decode") {
        const bool use_gqa_group = !disable_gqa_group;
        const bool use_fast_exp2 = !disable_fast_exp2;
        const int64_t req_vec = override_int(opts_, "gqa_vec", 8);
        const int64_t vec_e =
            (!disable_vec4 && (d % 8) == 0 && (req_vec == 4 || req_vec == 8))
                ? req_vec
                : ((!disable_vec4 && (d % 4) == 0) ? 4 : 1);
        const int64_t sub_raw =
            (vec_e > 1 && (d % vec_e) == 0) ? (d / vec_e) : spec_.wave_size;
        const bool sub_pow2 =
            (sub_raw > 0) && ((sub_raw & (sub_raw - 1)) == 0) &&
            (sub_raw <= spec_.wave_size);
        const int64_t vec_load_elems = (!disable_vec4 && sub_pow2) ? vec_e : 1;
        const int64_t gqa_sub_t =
            (!disable_vec4 && sub_pow2) ? sub_raw : spec_.wave_size;

        const int64_t def_waves =
            (use_gqa_group && vec_load_elems >= 4) ? 1 : 4;
        int64_t num_waves =
            clamp_i64(override_int(opts_, "num_waves", def_waves), 1, 4);
        const int64_t head_slots = use_gqa_group ? 8 : 1;
        int64_t lds_bytes =
            (num_waves > 1 && !(use_gqa_group && num_waves == 2))
                ? (num_waves * head_slots * d * 4 + num_waves * head_slots * 8)
                : 0;
        while (lds_bytes > spec_.occupancy_cliff_bytes && num_waves > 1) {
          --num_waves;
          lds_bytes =
              (num_waves > 1 && !(use_gqa_group && num_waves == 2))
                  ? (num_waves * head_slots * d * 4 + num_waves * head_slots * 8)
                  : 0;
        }
        const int64_t block_x = num_waves * spec_.wave_size;
        const int64_t def_wpeu =
            (use_gqa_group && vec_load_elems == 4) ? 4 : 2;
        const int64_t waves_per_eu =
            clamp_i64(override_int(opts_, "waves_per_eu", def_wpeu), 1, 4);

        SmallVector<NamedAttribute, 12> attrs;
        attrs.push_back(b.getNamedAttr("use_gqa_group_coschedule",
                                       b.getBoolAttr(use_gqa_group)));
        attrs.push_back(b.getNamedAttr("use_fast_exp2", b.getBoolAttr(use_fast_exp2)));
        attrs.push_back(b.getNamedAttr("vec_load_elems", b.getI64IntegerAttr(vec_load_elems)));
        attrs.push_back(b.getNamedAttr("gqa_sub_t", b.getI64IntegerAttr(gqa_sub_t)));
        attrs.push_back(b.getNamedAttr("num_waves", b.getI64IntegerAttr(num_waves)));
        attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
        attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
        attrs.push_back(b.getNamedAttr("waves_per_eu", b.getI64IntegerAttr(waves_per_eu)));
        attrs.push_back(b.getNamedAttr("use_xcd_swizzle", b.getBoolAttr(false)));
        func->setAttr("amd.gqa_coschedule", b.getDictionaryAttr(attrs));

        PassEventBuilder ev("amd-gqa-xcd-coschedule");
        ev.set_triggered(true);
        ev.set_ir_mutated(true);
        ev.set_branch(use_gqa_group ? "gqa_kv_shared_uint4"
                                    : "gqa_unshared_kv_loop");
        ev.set_reason(use_gqa_group
                          ? "co-scheduled G query heads per KV-head WG for 1x coalesced KV read"
                          : "gqa-group co-schedule disabled; reading KV per query head");
        ev.add_feature_bool("use_gqa_group_coschedule", use_gqa_group);
        ev.add_feature_i64("vec_load", vec_load_elems);
        ev.add_feature_i64("gqa_sub_t", gqa_sub_t);
        ev.add_feature_i64("num_waves", num_waves);
        ev.add_feature_i64("lds_bytes", lds_bytes);
        ev.add_delta_i64("block_x", block_x);
        append_pass_event(func, ev);
      } else if (kind == "gqa_decode_combine") {
        const bool use_fast_exp2 = !disable_fast_exp2;
        const bool fast_comb =
            !disable_vec4 && (d % 4) == 0 && d <= 128;
        const int64_t num_waves =
            fast_comb ? clamp_i64(override_int(opts_, "comb_waves", 1), 1, 4) : 1;
        const int64_t block_x = num_waves * spec_.wave_size;
        const int64_t vec_load_elems =
            fast_comb ? 4 : ((!disable_vec4 && (d % 2) == 0) ? 2 : 1);
        const int64_t lds_bytes = (num_waves > 1) ? (64 * 4 + 8 * 32 * 16) : 0;

        SmallVector<NamedAttribute, 10> attrs;
        attrs.push_back(b.getNamedAttr("use_gqa_group_coschedule", b.getBoolAttr(true)));
        attrs.push_back(b.getNamedAttr("use_fast_exp2", b.getBoolAttr(use_fast_exp2)));
        attrs.push_back(b.getNamedAttr("vec_load_elems", b.getI64IntegerAttr(vec_load_elems)));
        attrs.push_back(b.getNamedAttr("num_waves", b.getI64IntegerAttr(num_waves)));
        attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
        attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
        attrs.push_back(b.getNamedAttr("waves_per_eu", b.getI64IntegerAttr(2)));
        attrs.push_back(b.getNamedAttr("use_xcd_swizzle", b.getBoolAttr(false)));
        func->setAttr("amd.gqa_coschedule", b.getDictionaryAttr(attrs));

        PassEventBuilder ev("amd-gqa-xcd-coschedule");
        ev.set_triggered(true);
        ev.set_ir_mutated(true);
        ev.set_branch("gqa_combine_vec_wave64");
        ev.set_reason("scheduled vectorized wave64 split-K LSE reduction combine");
        ev.add_feature_i64("vec_load", vec_load_elems);
        ev.add_feature_i64("num_waves", num_waves);
        ev.add_feature_i64("lds_bytes", lds_bytes);
        ev.add_delta_i64("block_x", block_x);
        append_pass_event(func, ev);
      }
    }
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

} // namespace

std::unique_ptr<mlir::Pass> createAmdOnlineAttnLiftPass(const AmdTargetSpec &spec,
                                                        const CompileOptions &opts) {
  return std::make_unique<AmdOnlineAttnLiftPass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdMfmaDualityPass(const AmdTargetSpec &spec,
                                                    const CompileOptions &opts) {
  return std::make_unique<AmdMfmaDualityPass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdSparseLoopPrunePass(const AmdTargetSpec &spec,
                                                         const CompileOptions &opts) {
  return std::make_unique<AmdSparseLoopPrunePass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdGqaXcdCoschedulePass(const AmdTargetSpec &spec,
                                                          const CompileOptions &opts) {
  return std::make_unique<AmdGqaXcdCoschedulePass>(spec, opts);
}

} // namespace tenon::amd
#endif
