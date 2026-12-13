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

#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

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
// Shared JSON Telemetry & MLIR Inspection Helpers
// ---------------------------------------------------------------------------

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
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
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
  void add_delta_f64(llvm::StringRef k, double v) {
    ir_delta_.push_back({k.str(), format_double_json(v)});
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
  try {
    size_t idx = 0;
    long long parsed = std::stoll(*raw, &idx, 0);
    if (idx == raw->size())
      return static_cast<int64_t>(parsed);
  } catch (...) {
  }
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

std::string mlir_type_str(Type ty) {
  std::string s;
  llvm::raw_string_ostream os(s);
  ty.print(os);
  os.flush();
  return s;
}

bool is_fp8_elem_type(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  else if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  if (mlir::isa<Float8E4M3FNUZType, Float8E4M3FNType, Float8E5M2FNUZType,
                Float8E5M2Type>(ty))
    return true;
  std::string s = mlir_type_str(ty);
  return s.find("f8") != std::string::npos || s.find("E4M3") != std::string::npos ||
         s.find("E5M2") != std::string::npos;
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
  if (is_fp8_elem_type(ty))
    return "fp8";
  return mlir_type_str(ty);
}

struct FuncParamInfo {
  int64_t index = -1;
  std::string name;
  bool is_memref = false;
  bool is_float = false;
  bool is_int = false;
  std::string dtype_str;
};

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
        if (auto ia = mlir::dyn_cast<IntegerAttr>(na.getValue()))
          ce_ints[key] = ia.getInt();
        else if (auto ba = mlir::dyn_cast<BoolAttr>(na.getValue()))
          ce_ints[key] = ba.getValue() ? 1 : 0;
        else if (auto fa = mlir::dyn_cast<FloatAttr>(na.getValue()))
          ce_floats[key] = fa.getValueAsDouble();
        else if (auto sa = mlir::dyn_cast<StringAttr>(na.getValue()))
          ce_strs[key] = sa.getValue().str();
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
      if (mlir::isa<memref::CastOp, UnrealizedConversionCastOp,
                    arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                    arith::IndexCastOp, arith::FPToSIOp, arith::SIToFPOp,
                    arith::ExtFOp, arith::TruncFOp, thl::SplatOp,
                    thl::ExpandDimsOp, thl::BroadcastOp>(op)) {
        if (op->getNumOperands() > 0)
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
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue())) {
      if (da.isSplat()) {
        if (auto ia = mlir::dyn_cast<IntegerAttr>(da.getSplatValue<Attribute>()))
          return ia.getInt();
      }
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
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue())) {
      if (da.isSplat()) {
        if (auto fa = mlir::dyn_cast<FloatAttr>(da.getSplatValue<Attribute>()))
          return fa.getValueAsDouble();
      }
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

bool is_transposed_dot_operand(Value v, int depth = 4) {
  if (!v || depth < 0)
    return false;
  if (v.getDefiningOp<thl::PermuteOp>())
    return true;
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtFOp, arith::TruncFOp, arith::MulFOp, arith::AddFOp,
                  arith::DivFOp>(op) &&
        op->getNumOperands() > 0) {
      return is_transposed_dot_operand(op->getOperand(0), depth - 1);
    }
  }
  return false;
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
  }
  return "";
}

bool is_clean_dim_str(const std::string &s) {
  return !s.empty() && s.find('/') == std::string::npos &&
         s.find('+') == std::string::npos && s.find('-') == std::string::npos &&
         s.find('*') == std::string::npos &&
         s.find("@pid") == std::string::npos && s.find("@rng") == std::string::npos;
}

std::string find_cmp_bound_cpp(Value mask_or_val, const FuncContext &fc) {
  if (!mask_or_val)
    return "";
  SmallVector<Value, 16> worklist{mask_or_val};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    Operation *op = cur.getDefiningOp();
    if (!op)
      continue;
    if (auto cmp = mlir::dyn_cast<arith::CmpIOp>(op)) {
      if (cmp.getPredicate() == arith::CmpIPredicate::slt ||
          cmp.getPredicate() == arith::CmpIPredicate::ult ||
          cmp.getPredicate() == arith::CmpIPredicate::sle) {
        std::string r = expr_to_cpp(cmp.getRhs(), fc);
        if (is_clean_dim_str(r))
          return r;
      }
    }
    for (Value operand : op->getOperands())
      worklist.push_back(operand);
  }
  return "";
}

void extract_arange_multipliers(Value idx_val, const FuncContext &fc,
                                std::string &row_stride,
                                std::string &col_stride) {
  auto has_expand_axis = [](Value v, int axis) -> bool {
    bool found = false;
    SmallVector<Value, 16> q{v};
    DenseSet<Value> seen;
    while (!q.empty()) {
      Value c = q.pop_back_val();
      if (!seen.insert(c).second)
        continue;
      if (auto *op = c.getDefiningOp()) {
        if (auto ed = mlir::dyn_cast<thl::ExpandDimsOp>(op)) {
          if (ed.getAxis() == axis)
            found = true;
        }
        for (Value o : op->getOperands())
          q.push_back(o);
      }
    }
    return found;
  };
  SmallVector<Value, 32> q{idx_val};
  DenseSet<Value> seen;
  while (!q.empty()) {
    Value cur = q.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    Operation *op = cur.getDefiningOp();
    if (!op)
      continue;
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(op)) {
      bool l_rng = contains_op_recursive(
          mul.getLhs(), [](Operation *x) { return mlir::isa<thl::ArangeOp>(x); },
          6);
      bool r_rng = contains_op_recursive(
          mul.getRhs(), [](Operation *x) { return mlir::isa<thl::ArangeOp>(x); },
          6);
      if (l_rng != r_rng) {
        Value side_rng = l_rng ? mul.getLhs() : mul.getRhs();
        Value side_stride = l_rng ? mul.getRhs() : mul.getLhs();
        std::string s = expr_to_cpp(side_stride, fc);
        if (!s.empty()) {
          if (has_expand_axis(side_rng, 1))
            row_stride = s;
          else if (has_expand_axis(side_rng, 0))
            col_stride = s;
          else if (col_stride.empty())
            col_stride = s;
        }
        continue;
      }
    }
    for (Value o : op->getOperands())
      q.push_back(o);
  }
}

int64_t find_arg_idx_by_name(const FuncContext &fc, llvm::StringRef name) {
  if (name.empty())
    return -1;
  for (const auto &p : fc.params) {
    if (p.name == name)
      return p.index;
  }
  return -1;
}

struct KLoopInfo {
  scf::ForOp k_loop;
  SmallVector<thl::DotOp, 4> dots;
  bool valid = false;
};

KLoopInfo find_moe_k_loop(func::FuncOp func) {
  KLoopInfo info;
  int64_t total_dots = 0;
  func.walk([&](thl::DotOp) { ++total_dots; });
  if (total_dots < 1 || total_dots > 2)
    return info;

  func.walk([&](scf::ForOp fop) {
    if (info.k_loop)
      return;
    SmallVector<thl::DotOp, 4> ld;
    bool has_bad = false;
    fop.walk([&](Operation *op) {
      if (auto d = mlir::dyn_cast<thl::DotOp>(op))
        ld.push_back(d);
      if (mlir::isa<math::ExpOp, math::Exp2Op, thl::ReduceOp>(op))
        has_bad = true;
    });
    if (!ld.empty() && !has_bad) {
      info.k_loop = fop;
      info.dots = std::move(ld);
      info.valid = true;
    }
  });
  return info;
}

bool value_depends_on_load_from(Value root, int64_t arg_idx, const FuncContext &fc,
                                int depth = 8) {
  if (arg_idx < 0)
    return false;
  return contains_op_recursive(
      root,
      [&](Operation *op) {
        if (auto lo = mlir::dyn_cast<thl::LoadOp>(op))
          return fc.resolve_arg_idx(lo.getBase()) == arg_idx;
        return false;
      },
      depth);
}

// ---------------------------------------------------------------------------
// Pass 1: AmdRaggedExpertSchedulePass (amd-ragged-expert-schedule)
// ---------------------------------------------------------------------------

struct AmdRaggedExpertSchedulePass
    : public PassWrapper<AmdRaggedExpertSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdRaggedExpertSchedulePass)
  AmdRaggedExpertSchedulePass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdRaggedExpertSchedulePass(const AmdRaggedExpertSchedulePass &) = default;

  StringRef getArgument() const final { return "amd-ragged-expert-schedule"; }
  StringRef getDescription() const final {
    return "Analyze persistent ragged expert offset loops and schedule CDNA grouped MoE tiles";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect,
                    tensor::TensorDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    mod.walk([&](func::FuncOp func) { analyze_and_schedule(func); });
  }

private:
  void analyze_and_schedule(func::FuncOp func) {
    FuncContext fc(func);
    thl::GroupedGemmOp gg_op;
    func.walk([&](thl::GroupedGemmOp op) {
      if (!gg_op)
        gg_op = op;
    });

    int64_t x_idx = -1, w_idx = -1, w3_idx = -1, offs_idx = -1, out_idx = -1;
    int64_t sorted_tok_idx = -1, in_sc_idx = -1, w_sc_idx = -1, mid_sc_idx = -1,
            sorted_w_idx = -1;
    int64_t e_idx_arg = -1, n_idx_arg = -1, k_idx_arg = -1,
            seq_idx_arg = -1, total_pids_arg = -1;
    int64_t stride_xm_arg = -1, stride_xk_arg = -1, stride_we_arg = -1,
            stride_wn_arg = -1, stride_wk_arg = -1, stride_ym_arg = -1,
            stride_yn_arg = -1;
    int64_t e_const = -1, n_const = -1, k_const = -1, seq_const = -1;
    bool fused_swiglu = false;
    bool trans_b = true;
    bool block_scale = false;
    bool pid_n_major = false;
    bool has_pid1 = false;
    bool has_expert_loop = false;
    bool has_guard = false;
    std::string dtype = "f16";
    std::string out_dtype = "f16";
    std::string branch = "ragged_expert_loop";

    func.walk([&](thl::ProgramIdOp pid) {
      if (pid.getAxis() >= 1)
        has_pid1 = true;
    });

    if (gg_op) {
      branch = "tenon_hl_grouped_gemm";
      auto ins = gg_op.getInputs();
      if (ins.size() < 7)
        return;
      x_idx = fc.resolve_arg_idx(ins[0]);
      w_idx = fc.resolve_arg_idx(ins[1]);
      offs_idx = fc.resolve_arg_idx(ins[2]);
      out_idx = fc.resolve_arg_idx(ins[3]);
      trans_b = gg_op.getTransposeB();
      if (auto fs = gg_op->getAttrOfType<BoolAttr>("fused_swiglu"))
        fused_swiglu = fs.getValue();
      else if (auto fs_ce = fc.find_ce_int({"FUSED_SWIGLU", "fused_swiglu"}))
        fused_swiglu = (*fs_ce != 0);
      if (x_idx >= 0)
        dtype = fc.params[x_idx].dtype_str;
      if (out_idx >= 0)
        out_dtype = fc.params[out_idx].dtype_str;
      e_idx_arg = fc.resolve_arg_idx(ins[4]);
      n_idx_arg = fc.resolve_arg_idx(ins[5]);
      k_idx_arg = fc.resolve_arg_idx(ins[6]);
      if (auto ec = get_const_int(ins[4]))
        e_const = *ec;
      if (auto nc = get_const_int(ins[5]))
        n_const = *nc;
      if (auto kc = get_const_int(ins[6]))
        k_const = *kc;
    } else {
      KLoopInfo kl = find_moe_k_loop(func);
      if (!kl.valid)
        return;

      auto x_load = trace_load_op(kl.dots[0].getLhs());
      auto w_load = trace_load_op(kl.dots[0].getRhs());
      if (!x_load || !w_load)
        return;
      x_idx = fc.resolve_arg_idx(x_load->getBase());
      w_idx = fc.resolve_arg_idx(w_load->getBase());
      if (x_idx < 0 || w_idx < 0)
        return;
      dtype = fc.params[x_idx].dtype_str;
      if (dtype != "f16" && dtype != "bf16" && dtype != "fp8")
        return;

      // Locate expert search loop (non-K scf.for loading i32/i64 offsets)
      scf::ForOp e_loop;
      func.walk([&](scf::ForOp fop) {
        if (fop == kl.k_loop || e_loop)
          return;
        fop.walk([&](thl::LoadOp lo) {
          if (e_loop)
            return;
          int64_t idx = fc.resolve_arg_idx(lo.getBase());
          if (idx >= 0 && (fc.params[idx].dtype_str == "i32" ||
                           fc.params[idx].dtype_str == "i64")) {
            e_loop = fop;
            offs_idx = idx;
            has_expert_loop = true;
          }
        });
      });

      // Count scalar offset loads outside K-loop & check GroupedOffsetsGuardOp.
      // offsets_ptr loads scalar segment bounds (i32/i64), whereas sorted_tok_ids_ptr
      // loads a 1D vector of token IDs (RankedTensorType).
      int64_t offs_load_count = 0;
      func.walk([&](Operation *op) {
        if (mlir::isa<thl::GroupedOffsetsGuardOp>(op))
          has_guard = true;
        if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
          if (kl.k_loop->isAncestor(op))
            return;
          if (mlir::isa<RankedTensorType>(lo.getResult().getType()))
            return;
          int64_t idx = fc.resolve_arg_idx(lo.getBase());
          if (idx >= 0 && (fc.params[idx].dtype_str == "i32" ||
                           fc.params[idx].dtype_str == "i64")) {
            if (offs_idx < 0)
              offs_idx = idx;
            if (idx == offs_idx)
              ++offs_load_count;
          }
        }
      });
      if (offs_idx < 0 && !has_guard)
        return;

      // Verify ragged expert dispatch driven by program_id(0)
      bool has_pid0_dispatch = false;
      func.walk([&](Operation *op) {
        if (mlir::isa<arith::CmpIOp, arith::SubIOp>(op)) {
          for (Value operand : op->getOperands()) {
            if (depends_on_pid(operand, 0, 8))
              has_pid0_dispatch = true;
          }
        }
      });
      bool is_ragged =
          (has_guard || has_expert_loop || offs_load_count >= 2) && has_pid0_dispatch;
      if (!is_ragged)
        return;
      if (!has_expert_loop && offs_load_count >= 2)
        branch = "unrolled_static_expert_offsets";

      // Check tile dispatch ordering (pid_n = local_pid // m_tiles vs pid_m = local_pid // num_n_tiles)
      func.walk([&](arith::DivSIOp div) {
        if (kl.k_loop->isAncestor(div))
          return;
        if (value_depends_on_load_from(div.getRhs(), offs_idx, fc, 6))
          pid_n_major = true;
      });

      // Output store (prefer non-f32 main output tensor over auxiliary f32 mid_scale)
      int64_t first_f32_store = -1;
      thl::StoreOp out_store, f32_store;
      func.walk([&](thl::StoreOp so) {
        int64_t idx = fc.resolve_arg_idx(so.getBase());
        if (idx < 0)
          return;
        if (fc.params[idx].dtype_str == "f32") {
          if (first_f32_store < 0) {
            first_f32_store = idx;
            f32_store = so;
          }
        } else {
          out_idx = idx;
          out_store = so;
        }
      });
      if (out_idx < 0) {
        out_idx = first_f32_store;
        out_store = f32_store;
      }
      if (out_idx < 0)
        return;
      out_dtype = fc.params[out_idx].dtype_str;

      // 2nd DotOp (SwiGLU w_up)
      if (kl.dots.size() >= 2) {
        fused_swiglu = true;
        if (auto w3_load = trace_load_op(kl.dots[1].getRhs())) {
          int64_t idx = fc.resolve_arg_idx(w3_load->getBase());
          if (idx >= 0 && idx != w_idx)
            w3_idx = idx;
        }
      } else {
        func.walk([&](Operation *op) {
          if (mlir::isa<math::ExpOp, math::Exp2Op>(op) && !kl.k_loop->isAncestor(op))
            fused_swiglu = true;
        });
      }

      // FP8 sorted_tok_ids, in_sc, w_sc, mid_sc, sorted_w
      bool has_k_loop_f32_scale = false;
      if (dtype == "fp8") {
        func.walk([&](thl::LoadOp lo) {
          if (kl.k_loop->isAncestor(lo))
            return;
          int64_t idx = fc.resolve_arg_idx(lo.getBase());
          if (idx >= 0 && idx != offs_idx &&
              (fc.params[idx].dtype_str == "i32" ||
               fc.params[idx].dtype_str == "i64")) {
            if (sorted_tok_idx < 0 &&
                value_depends_on_load_from(x_load->getOffset(), idx, fc, 6)) {
              sorted_tok_idx = idx;
            }
          }
        });
        if (sorted_tok_idx < 0) {
          func.walk([&](thl::LoadOp lo) {
            if (kl.k_loop->isAncestor(lo))
              return;
            int64_t idx = fc.resolve_arg_idx(lo.getBase());
            if (idx >= 0 && idx != offs_idx &&
                (fc.params[idx].dtype_str == "i32" ||
                 fc.params[idx].dtype_str == "i64")) {
              sorted_tok_idx = idx;
            }
          });
        }
        kl.k_loop.walk([&](thl::LoadOp lo) {
          int64_t idx = fc.resolve_arg_idx(lo.getBase());
          if (idx < 0 || idx == x_idx || idx == w_idx || idx == w3_idx)
            return;
          if (fc.params[idx].dtype_str == "f32") {
            has_k_loop_f32_scale = true;
            if (mlir::isa<RankedTensorType>(lo.getResult().getType())) {
              if (in_sc_idx < 0)
                in_sc_idx = idx;
            } else {
              if (w_sc_idx < 0)
                w_sc_idx = idx;
            }
          }
        });
        if (!has_k_loop_f32_scale) {
          func.walk([&](thl::LoadOp lo) {
            if (kl.k_loop->isAncestor(lo))
              return;
            int64_t idx = fc.resolve_arg_idx(lo.getBase());
            if (idx >= 0 && idx != x_idx && idx != w_idx && idx != w3_idx &&
                idx != out_idx && fc.params[idx].dtype_str == "f32") {
              if (in_sc_idx < 0)
                in_sc_idx = idx;
              else if (w_sc_idx < 0 && idx != in_sc_idx)
                w_sc_idx = idx;
            }
          });
        }
        func.walk([&](thl::StoreOp so) {
          int64_t idx = fc.resolve_arg_idx(so.getBase());
          if (idx >= 0 && idx != out_idx && fc.params[idx].dtype_str == "f32")
            mid_sc_idx = idx;
        });
        // Optional per-token routing weight in S2 epilogue
        func.walk([&](thl::LoadOp lo) {
          if (kl.k_loop->isAncestor(lo))
            return;
          int64_t idx = fc.resolve_arg_idx(lo.getBase());
          if (idx >= 0 && idx != in_sc_idx && idx != w_sc_idx &&
              idx != mid_sc_idx && fc.params[idx].dtype_str == "f32") {
            sorted_w_idx = idx;
          }
        });
      }
      bool ce_bs = false;
      if (auto v = fc.find_ce_int({"BLOCK_SCALE", "block_scale"}))
        ce_bs = (*v != 0);
      block_scale = (dtype == "fp8") && (has_k_loop_f32_scale || ce_bs);

      // Transpose B check
      trans_b = is_transposed_dot_operand(kl.dots[0].getRhs());
      std::string wr_s, wc_s;
      extract_arange_multipliers(w_load->getOffset(), fc, wr_s, wc_s);
      if (!trans_b && (wr_s.empty() || wr_s == "1") && !wc_s.empty() &&
          wc_s != "1") {
        trans_b = true;
      }

      // Extract stride expressions if present (e.g. general_moe_grouped_gemm_kernel)
      std::string xr_s, xc_s, yr_s, yc_s;
      extract_arange_multipliers(x_load->getOffset(), fc, xr_s, xc_s);
      if (out_store)
        extract_arange_multipliers(out_store.getOffset(), fc, yr_s, yc_s);

      // Extract E, N, K structurally
      std::string e_str, n_str, k_str;
      if (auto ec = fc.find_ce_int({"E", "NUM_EXPERTS", "EXPERTS"})) {
        e_const = *ec;
      } else if (e_loop) {
        std::string eu = expr_to_cpp(e_loop.getUpperBound(), fc);
        if (is_clean_dim_str(eu))
          e_str = eu;
      }
      if (e_const < 0 && e_str.empty() && offs_load_count >= 4)
        e_const = offs_load_count / 2;

      if (auto kc = fc.find_ce_int({"K", "K_IN"})) {
        k_const = *kc;
      } else {
        std::string ku = expr_to_cpp(kl.k_loop.getUpperBound(), fc);
        if (is_clean_dim_str(ku))
          k_str = ku;
        if (k_str.empty())
          k_str = find_cmp_bound_cpp(x_load->getMask(), fc);
        if (k_str.empty() && is_clean_dim_str(xr_s) && xr_s != "1") {
          int64_t xri = find_arg_idx_by_name(fc, xr_s);
          if (xri >= 0 && fc.params[xri].name.find("stride") == std::string::npos)
            k_str = xr_s;
        }
      }

      if (auto nc = fc.find_ce_int({"N", "N_OUT"})) {
        n_const = *nc;
      } else {
        if (out_store) {
          n_str = find_cmp_bound_cpp(out_store.getMask(), fc);
          if (n_str.empty() && is_clean_dim_str(yr_s) && yr_s != "1") {
            int64_t yri = find_arg_idx_by_name(fc, yr_s);
            if (yri >= 0 && fc.params[yri].name.find("stride") == std::string::npos)
              n_str = yr_s;
          }
        }
      }

      // Resolve scalar int arg indices
      SmallVector<int64_t, 12> int_args;
      for (const auto &p : fc.params) {
        if (!p.is_memref && p.is_int)
          int_args.push_back(p.index);
      }
      auto pick_unused_int = [&](std::initializer_list<int64_t> used) -> int64_t {
        for (int64_t idx : int_args) {
          bool hit = false;
          for (int64_t u : used) {
            if (u == idx)
              hit = true;
          }
          if (!hit)
            return idx;
        }
        return -1;
      };

      e_idx_arg = find_arg_idx_by_name(fc, e_str);
      n_idx_arg = find_arg_idx_by_name(fc, n_str);
      k_idx_arg = find_arg_idx_by_name(fc, k_str);

      // Check if explicit stride args exist (matching xr_s/wr_s/wc_s/yr_s)
      auto check_stride = [&](const std::string &s) -> int64_t {
        int64_t idx = find_arg_idx_by_name(fc, s);
        if (idx >= 0 && idx != e_idx_arg && idx != n_idx_arg && idx != k_idx_arg &&
            fc.params[idx].name.find("stride") != std::string::npos) {
          return idx;
        }
        return -1;
      };
      stride_xm_arg = check_stride(xr_s);
      stride_xk_arg = check_stride(xc_s);
      stride_wn_arg = check_stride(wr_s);
      stride_wk_arg = check_stride(wc_s);
      stride_ym_arg = check_stride(yr_s);
      stride_yn_arg = check_stride(yc_s);
      for (int64_t idx : int_args) {
        if (fc.params[idx].name == "stride_we")
          stride_we_arg = idx;
        if (stride_xm_arg < 0 && fc.params[idx].name == "stride_xm")
          stride_xm_arg = idx;
        if (stride_xk_arg < 0 && fc.params[idx].name == "stride_xk")
          stride_xk_arg = idx;
        if (stride_wn_arg < 0 && fc.params[idx].name == "stride_wn")
          stride_wn_arg = idx;
        if (stride_wk_arg < 0 && fc.params[idx].name == "stride_wk")
          stride_wk_arg = idx;
        if (stride_ym_arg < 0 && fc.params[idx].name == "stride_ym")
          stride_ym_arg = idx;
        if (stride_yn_arg < 0 && fc.params[idx].name == "stride_yn")
          stride_yn_arg = idx;
      }

      if (e_const < 0 && e_idx_arg < 0)
        e_idx_arg = pick_unused_int({n_idx_arg, k_idx_arg, stride_xm_arg,
                                     stride_xk_arg, stride_we_arg, stride_wn_arg,
                                     stride_wk_arg, stride_ym_arg, stride_yn_arg});
      if (n_const < 0 && n_idx_arg < 0)
        n_idx_arg = pick_unused_int({e_idx_arg, k_idx_arg, stride_xm_arg,
                                     stride_xk_arg, stride_we_arg, stride_wn_arg,
                                     stride_wk_arg, stride_ym_arg, stride_yn_arg});
      if (k_const < 0 && k_idx_arg < 0)
        k_idx_arg = pick_unused_int({e_idx_arg, n_idx_arg, stride_xm_arg,
                                     stride_xk_arg, stride_we_arg, stride_wn_arg,
                                     stride_wk_arg, stride_ym_arg, stride_yn_arg});

      if (block_scale && sorted_tok_idx >= 0) {
        if (auto sl = fc.find_ce_int({"SEQ_LEN", "TOTAL_TOKENS"}))
          seq_const = *sl;
        else
          seq_idx_arg = pick_unused_int({e_idx_arg, n_idx_arg, k_idx_arg});
      }
      for (int64_t idx : int_args) {
        if (fc.params[idx].name == "total_pids")
          total_pids_arg = idx;
      }
      if (total_pids_arg < 0 && block_scale) {
        total_pids_arg = pick_unused_int(
            {e_idx_arg, n_idx_arg, k_idx_arg, seq_idx_arg});
      }
    }

    // Check FP8 target capability
    const bool is_fp8 = (dtype == "fp8");
    const bool is_gfx942 = (spec_.arch == AmdArch::Gfx942);
    const bool disable_all = has_override_true(opts_, "gemm", "disable_all");
    const bool disable_xor =
        disable_all || has_override_true(opts_, "gemm", "disable_xor");
    const bool disable_vec4 =
        disable_all || has_override_true(opts_, "gemm", "disable_vec4");
    const bool disable_pipe =
        disable_all || has_override_true(opts_, "gemm", "disable_pipeline");
    const bool disable_sched =
        disable_all || has_override_true(opts_, "gemm", "disable_sched_barrier");
    const bool disable_spec =
        disable_all || has_override_true(opts_, "gemm", "disable_specialize");

    int64_t caller_bm = fc.find_ce_int({"BM", "BLOCK_M", "bm", "block_m"}).value_or(0);
    int64_t caller_bn = fc.find_ce_int({"BN", "BLOCK_N", "bn", "block_n"}).value_or(0);
    int64_t caller_bk = fc.find_ce_int({"BK", "BLOCK_K", "bk", "block_k"}).value_or(0);

    std::string tok_regime = "large";
    std::string n_regime = "large";
    if (auto sb = func->getAttrOfType<DictionaryAttr>("tenon.shape_bucket")) {
      if (auto tr = sb.getAs<StringAttr>("tok_regime"))
        tok_regime = tr.getValue().str();
      if (auto nr = sb.getAs<StringAttr>("n_regime"))
        n_regime = nr.getValue().str();
    }
    const bool tiny_moe =
        (tok_regime == "small") && (n_regime == "small" || n_regime == "le_256");

    int64_t bm = 128, bn = 128, bk = 64;
    int64_t waves_m = 2, waves_n = 2;
    int64_t stages = 1;
    bool use_kp2 = false;

    if (is_fp8) {
      bk = 128;
      stages = 1;
      if (block_scale) {
        if (fused_swiglu) {
          bm = 128;
          bn = 128;
          waves_m = 4;
          waves_n = 2;
        } else {
          bm = (caller_bm == 128) ? 128 : 64;
          bn = 128;
          waves_m = bm / 32;
          waves_n = 2;
        }
      } else {
        bm = 128;
        bn = (fused_swiglu && caller_bn > 0 && caller_bn < 128) ? 64 : 128;
        waves_m = (bn == 64) ? 4 : 2;
        waves_n = (bn == 64) ? 1 : 2;
      }
    } else if (fused_swiglu) {
      bm = 128;
      bn = 64;
      bk = 64;
      waves_m = 2;
      waves_n = 2;
      stages = 1;
      use_kp2 = !disable_pipe && !disable_sched && !disable_spec && !disable_xor &&
                !disable_vec4 && trans_b;
    } else {
      if (caller_bn > 0 && caller_bn < 128) {
        bm = tiny_moe ? 64 : 128;
        bn = 64;
        bk = 64;
        waves_m = 2;
        waves_n = 2;
        stages = 1;
        use_kp2 = false;
      } else {
        bm = tiny_moe ? 64 : 128;
        bn = 128;
        bk = 64;
        waves_m = 2;
        waves_n = 2;
        stages = 1;
        use_kp2 = !disable_pipe && !disable_sched && !disable_spec && !disable_xor &&
                  !disable_vec4 && trans_b;
      }
    }

    if (auto ov_bm = parse_override_i64(opts_, "gemm", "bm"))
      bm = std::max<int64_t>(16, ((*ov_bm + 15) / 16) * 16);
    if (auto ov_bn = parse_override_i64(opts_, "gemm", "bn"))
      bn = std::max<int64_t>(16, ((*ov_bn + 15) / 16) * 16);
    if (auto ov_bk = parse_override_i64(opts_, "gemm", "bk"))
      bk = std::max<int64_t>(16, ((*ov_bk + 15) / 16) * 16);
    if (auto ov_st = parse_override_i64(opts_, "gemm", "stages"))
      stages = std::clamp<int64_t>(*ov_st, 1, 4);

    if (is_fp8) {
      use_kp2 = false;
    } else if (!((bm == 128 || bm == 64) && bk == 64 && stages == 1 &&
                 waves_m == 2 && waves_n == 2 &&
                 ((!fused_swiglu && bn == 128) || (fused_swiglu && bm == 128 && bn == 64)))) {
      use_kp2 = false;
    }

    const int64_t block_x = waves_m * waves_n * spec_.wave_size;
    const int64_t elem_bytes = is_fp8 ? 1 : 2;
    const int64_t b_mult = fused_swiglu ? 2 : 1;
    const std::string swizzle_mode =
        disable_xor ? "pad4" : "xor8";
    const int64_t pad_elems = disable_xor ? (disable_all ? 0 : 4) : 0;
    const int64_t lds_bytes =
        is_fp8
            ? (block_scale && !fused_swiglu
                   ? ((bm == 128) ? 34816 : 24576)
                   : ((bm + b_mult * bn) * bk))
            : stages * ((bm * (bk + pad_elems) + b_mult * bn * (bk + pad_elems)) * elem_bytes);

    const bool use_xcd_swizzle =
        is_gfx942 && !disable_all &&
        !has_override_true(opts_, "gemm", "disable_xcd_swizzle");
    const bool use_stagger_k =
        is_gfx942 && !disable_all &&
        !has_override_true(opts_, "gemm", "disable_stagger_k");
    const int64_t xcd_group_m =
        parse_override_i64(opts_, "gemm", "group_m").value_or(1);

    Builder b(func.getContext());
    SmallVector<NamedAttribute, 32> plan;
    auto add_i64 = [&](const char *k, int64_t v) {
      plan.push_back(b.getNamedAttr(k, b.getI64IntegerAttr(v)));
    };
    auto add_bool = [&](const char *k, bool v) {
      plan.push_back(b.getNamedAttr(k, b.getBoolAttr(v)));
    };
    auto add_str = [&](const char *k, llvm::StringRef v) {
      plan.push_back(b.getNamedAttr(k, b.getStringAttr(v)));
    };

    add_str("dtype", dtype);
    add_str("out_dtype", out_dtype);
    add_str("dispatch_branch", branch);
    add_bool("fused_swiglu", fused_swiglu);
    add_bool("trans_b", trans_b);
    add_bool("block_scale", block_scale);
    add_bool("pid_n_major", pid_n_major);
    add_bool("grid_2d", has_pid1);
    add_bool("use_kp2", use_kp2);
    add_bool("use_xcd_swizzle", use_xcd_swizzle);
    add_bool("use_stagger_k", use_stagger_k);
    add_i64("xcd_group_m", xcd_group_m);
    add_i64("bm", bm);
    add_i64("bn", bn);
    add_i64("bk", bk);
    add_i64("caller_bm", caller_bm);
    add_i64("caller_bn", caller_bn);
    add_i64("caller_bk", caller_bk);
    add_i64("waves_m", waves_m);
    add_i64("waves_n", waves_n);
    add_i64("block_x", block_x);
    add_i64("stages", stages);
    add_i64("pad_elems", pad_elems);
    add_str("swizzle_mode", swizzle_mode);
    add_i64("lds_bytes", lds_bytes);
    add_i64("vec_load", is_fp8 ? 16 : (disable_vec4 ? 1 : 8));
    add_i64("vec_store", disable_vec4 ? 1 : 4);

    add_i64("x_arg", x_idx);
    add_i64("w_arg", w_idx);
    add_i64("w3_arg", w3_idx);
    add_i64("offsets_arg", offs_idx);
    add_i64("out_arg", out_idx);
    add_i64("sorted_tok_arg", sorted_tok_idx);
    add_i64("in_sc_arg", in_sc_idx);
    add_i64("w_sc_arg", w_sc_idx);
    add_i64("mid_sc_arg", mid_sc_idx);
    add_i64("sorted_w_arg", sorted_w_idx);
    add_i64("e_arg", e_idx_arg);
    add_i64("n_arg", n_idx_arg);
    add_i64("k_arg", k_idx_arg);
    add_i64("seq_arg", seq_idx_arg);
    add_i64("total_pids_arg", total_pids_arg);
    add_i64("e_const", e_const);
    add_i64("n_const", n_const);
    add_i64("k_const", k_const);
    add_i64("seq_const", seq_const);
    add_i64("stride_xm_arg", stride_xm_arg);
    add_i64("stride_xk_arg", stride_xk_arg);
    add_i64("stride_we_arg", stride_we_arg);
    add_i64("stride_wn_arg", stride_wn_arg);
    add_i64("stride_wk_arg", stride_wk_arg);
    add_i64("stride_ym_arg", stride_ym_arg);
    add_i64("stride_yn_arg", stride_yn_arg);

    func->setAttr("amd.ragged_moe_plan", b.getDictionaryAttr(plan));
    func->setAttr("tenon.sram_bytes", b.getI64IntegerAttr(lds_bytes));

    PassEventBuilder ev("amd-ragged-expert-schedule");
    ev.set_triggered(true);
    ev.set_ir_mutated(true);
    ev.set_branch(is_fp8 ? (block_scale ? "fp8_blockscale_ragged" : "fp8_2stage_ragged")
                         : (use_kp2 ? "kp2_ragged_mfma" : "lds_ragged_mfma"));
    ev.set_reason("scheduled_persistent_ragged_expert_dispatch");
    ev.add_feature_str("dtype", dtype);
    ev.add_feature_bool("has_expert_loop", has_expert_loop);
    ev.add_feature_bool("fused_swiglu", fused_swiglu);
    ev.add_feature_bool("block_scale", block_scale);
    ev.add_feature_bool("trans_b", trans_b);
    ev.add_delta_i64("bm", bm);
    ev.add_delta_i64("bn", bn);
    ev.add_delta_i64("bk", bk);
    ev.add_delta_i64("block_x", block_x);
    ev.add_delta_i64("lds_bytes", lds_bytes);
    ev.add_delta_bool("use_kp2", use_kp2);
    ev.add_delta_bool("use_xcd_swizzle", use_xcd_swizzle);
    append_pass_event(func, ev);
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 2: AmdDualDotSwiGLUFusionPass (amd-dual-dot-swiglu-fusion)
// ---------------------------------------------------------------------------

struct AmdDualDotSwiGLUFusionPass
    : public PassWrapper<AmdDualDotSwiGLUFusionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdDualDotSwiGLUFusionPass)
  AmdDualDotSwiGLUFusionPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdDualDotSwiGLUFusionPass(const AmdDualDotSwiGLUFusionPass &) = default;

  StringRef getArgument() const final { return "amd-dual-dot-swiglu-fusion"; }
  StringRef getDescription() const final {
    return "Fuse shared-activation dual-dot SwiGLU epilogues in grouped MoE kernels";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    mod.walk([&](func::FuncOp func) { analyze_and_fuse(func); });
  }

private:
  void analyze_and_fuse(func::FuncOp func) {
    FuncContext fc(func);
    thl::GroupedGemmOp gg_op;
    func.walk([&](thl::GroupedGemmOp op) {
      auto fs = op->getAttrOfType<BoolAttr>("fused_swiglu");
      if (!gg_op && fs && fs.getValue())
        gg_op = op;
    });

    bool triggered = false;
    bool shared_a = false;
    bool has_silu_epilogue = false;
    bool has_inv_out_scale = false;
    double inv_out_scale_val = 1.0;

    if (gg_op) {
      triggered = true;
      shared_a = true;
      has_silu_epilogue = true;
    } else {
      KLoopInfo kl = find_moe_k_loop(func);
      if (!kl.valid || kl.dots.size() != 2)
        return;

      thl::DotOp d0 = kl.dots[0];
      thl::DotOp d1 = kl.dots[1];
      if (d0.getLhs() == d1.getLhs()) {
        shared_a = true;
      } else {
        auto l0 = trace_load_op(d0.getLhs());
        auto l1 = trace_load_op(d1.getLhs());
        if (l0 && l1 && fc.resolve_arg_idx(l0->getBase()) == fc.resolve_arg_idx(l1->getBase()))
          shared_a = true;
      }
      if (!shared_a)
        return;

      bool has_exp = false, has_div = false, has_mul = false;
      func.walk([&](Operation *op) {
        if (kl.k_loop->isAncestor(op))
          return;
        if (mlir::isa<math::ExpOp, math::Exp2Op>(op))
          has_exp = true;
        else if (mlir::isa<arith::DivFOp>(op))
          has_div = true;
        else if (mlir::isa<arith::MulFOp>(op))
          has_mul = true;
      });
      has_silu_epilogue = has_exp && has_div && has_mul;
      if (!has_silu_epilogue)
        return;
      triggered = true;

      if (auto inv = fc.find_ce_float({"INV_OUT_SCALE", "inv_out_scale"})) {
        has_inv_out_scale = true;
        inv_out_scale_val = *inv;
      }
    }

    if (!triggered)
      return;

    Builder b(func.getContext());
    SmallVector<NamedAttribute, 8> attrs;
    attrs.push_back(b.getNamedAttr("fused_swiglu", b.getBoolAttr(true)));
    attrs.push_back(b.getNamedAttr("shared_a_staging", b.getBoolAttr(shared_a)));
    attrs.push_back(b.getNamedAttr("silu_gate_fused", b.getBoolAttr(has_silu_epilogue)));
    attrs.push_back(b.getNamedAttr("has_inv_out_scale", b.getBoolAttr(has_inv_out_scale)));
    attrs.push_back(b.getNamedAttr("inv_out_scale", b.getF64FloatAttr(inv_out_scale_val)));
    func->setAttr("amd.dual_dot_swiglu", b.getDictionaryAttr(attrs));

    PassEventBuilder ev("amd-dual-dot-swiglu-fusion");
    ev.set_triggered(true);
    ev.set_ir_mutated(true);
    ev.set_branch("shared_a_dual_dot_swiglu");
    ev.set_reason("fused_gate_up_mfma_with_register_silu_epilogue");
    ev.add_feature_bool("shared_a", shared_a);
    ev.add_feature_bool("has_silu_epilogue", has_silu_epilogue);
    ev.add_feature_bool("has_inv_out_scale", has_inv_out_scale);
    ev.add_delta_bool("dual_dot_fused", true);
    ev.add_delta_f64("inv_out_scale", inv_out_scale_val);
    append_pass_event(func, ev);
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 3: AmdBlockScaleDequantPass (amd-block-scale-dequant)
// ---------------------------------------------------------------------------

struct AmdBlockScaleDequantPass
    : public PassWrapper<AmdBlockScaleDequantPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdBlockScaleDequantPass)
  AmdBlockScaleDequantPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdBlockScaleDequantPass(const AmdBlockScaleDequantPass &) = default;

  StringRef getArgument() const final { return "amd-block-scale-dequant"; }
  StringRef getDescription() const final {
    return "Analyze per-K-block FP8 scale loads and dynamic row-absmax requantization";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    mod.walk([&](func::FuncOp func) { analyze_fp8_scales(func); });
  }

private:
  void analyze_fp8_scales(func::FuncOp func) {
    FuncContext fc(func);
    KLoopInfo kl = find_moe_k_loop(func);
    if (!kl.valid)
      return;

    auto x_load = trace_load_op(kl.dots[0].getLhs());
    auto w_load = trace_load_op(kl.dots[0].getRhs());
    if (!x_load || !w_load)
      return;

    int64_t x_idx = fc.resolve_arg_idx(x_load->getBase());
    int64_t w_idx = fc.resolve_arg_idx(w_load->getBase());
    if (x_idx < 0 || w_idx < 0)
      return;
    if (fc.params[x_idx].dtype_str != "fp8" && fc.params[w_idx].dtype_str != "fp8")
      return;

    // 1. Inspect K-loop for per-K-block f32 scale loads multiplying DotOp outputs
    bool has_k_loop_scales = false;
    int64_t in_sc_idx = -1, w_sc_idx = -1;
    int64_t w3_idx = -1;
    if (kl.dots.size() >= 2) {
      if (auto w3l = trace_load_op(kl.dots[1].getRhs())) {
        int64_t idx = fc.resolve_arg_idx(w3l->getBase());
        if (idx >= 0 && idx != w_idx)
          w3_idx = idx;
      }
    }

    kl.k_loop.walk([&](thl::LoadOp lo) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx < 0 || idx == x_idx || idx == w_idx || idx == w3_idx)
        return;
      if (fc.params[idx].dtype_str == "f32") {
        has_k_loop_scales = true;
        if (mlir::isa<RankedTensorType>(lo.getResult().getType())) {
          if (in_sc_idx < 0)
            in_sc_idx = idx;
        } else {
          if (w_sc_idx < 0)
            w_sc_idx = idx;
        }
      }
    });

    // 2. Check per-tensor/per-expert scales outside K-loop if no K-block scales
    bool has_outer_scales = false;
    int64_t out_idx = -1, mid_sc_idx = -1;
    func.walk([&](thl::StoreOp so) {
      int64_t idx = fc.resolve_arg_idx(so.getBase());
      if (idx < 0)
        return;
      if (fc.params[idx].dtype_str == "f32") {
        if (mid_sc_idx < 0)
          mid_sc_idx = idx;
      } else {
        out_idx = idx;
      }
    });
    if (out_idx < 0)
      out_idx = mid_sc_idx;

    if (!has_k_loop_scales) {
      func.walk([&](thl::LoadOp lo) {
        if (kl.k_loop->isAncestor(lo))
          return;
        int64_t idx = fc.resolve_arg_idx(lo.getBase());
        if (idx >= 0 && idx != x_idx && idx != w_idx && idx != w3_idx &&
            idx != out_idx && fc.params[idx].dtype_str == "f32") {
          has_outer_scales = true;
          if (in_sc_idx < 0)
            in_sc_idx = idx;
          else if (w_sc_idx < 0 && idx != in_sc_idx)
            w_sc_idx = idx;
        }
      });
    }

    // 3. Check epilogue dynamic row-absmax requantization (abs + reduce(max) + / 240.0 + mid_sc store)
    bool has_abs = false, has_max_reduce = false, has_quant_240 = false;
    double quant_max = 240.0;
    func.walk([&](Operation *op) {
      if (kl.k_loop->isAncestor(op))
        return;
      if (mlir::isa<math::AbsFOp>(op))
        has_abs = true;
      else if (auto red = mlir::dyn_cast<thl::ReduceOp>(op)) {
        if (red.getKind() == "max")
          has_max_reduce = true;
      } else if (auto div = mlir::dyn_cast<arith::DivFOp>(op)) {
        if (auto cv = get_const_float(div.getRhs())) {
          if (std::abs(*cv - 240.0) < 1.0) {
            has_quant_240 = true;
            quant_max = *cv;
          }
        }
      }
    });
    const bool has_dynamic_row_quant =
        has_abs && has_max_reduce && has_quant_240 && (mid_sc_idx >= 0) && (mid_sc_idx != out_idx);

    if (!has_k_loop_scales && !has_outer_scales && !has_dynamic_row_quant)
      return;

    int64_t block_k_scale = 128;
    if (auto lt = mlir::dyn_cast<RankedTensorType>(kl.dots[0].getLhs().getType())) {
      if (lt.getRank() >= 2 && lt.getDimSize(1) > 0)
        block_k_scale = lt.getDimSize(1);
    }

    Builder b(func.getContext());
    SmallVector<NamedAttribute, 12> attrs;
    attrs.push_back(b.getNamedAttr("is_fp8", b.getBoolAttr(true)));
    attrs.push_back(b.getNamedAttr("block_scale", b.getBoolAttr(has_k_loop_scales)));
    attrs.push_back(b.getNamedAttr("per_tensor_scale", b.getBoolAttr(!has_k_loop_scales && has_outer_scales)));
    attrs.push_back(b.getNamedAttr("has_dynamic_row_absmax_quant", b.getBoolAttr(has_dynamic_row_quant)));
    attrs.push_back(b.getNamedAttr("block_k_scale", b.getI64IntegerAttr(block_k_scale)));
    attrs.push_back(b.getNamedAttr("quant_max", b.getF64FloatAttr(quant_max)));
    attrs.push_back(b.getNamedAttr("in_sc_arg", b.getI64IntegerAttr(in_sc_idx)));
    attrs.push_back(b.getNamedAttr("w_sc_arg", b.getI64IntegerAttr(w_sc_idx)));
    attrs.push_back(b.getNamedAttr("mid_sc_arg", b.getI64IntegerAttr(has_dynamic_row_quant ? mid_sc_idx : -1)));
    func->setAttr("amd.fp8_blockscale_plan", b.getDictionaryAttr(attrs));

    PassEventBuilder ev("amd-block-scale-dequant");
    ev.set_triggered(true);
    ev.set_ir_mutated(true);
    ev.set_branch(has_k_loop_scales
                      ? (has_dynamic_row_quant ? "block128_k_dequant_row_absmax_requant"
                                               : "block128_k_dequant")
                      : "per_tensor_expert_fp8_scale");
    ev.set_reason("lifted_fp8_scale_dequant_and_dynamic_quant");
    ev.add_feature_bool("has_k_loop_scales", has_k_loop_scales);
    ev.add_feature_bool("has_dynamic_row_quant", has_dynamic_row_quant);
    ev.add_feature_i64("block_k_scale", block_k_scale);
    ev.add_delta_bool("block_scale", has_k_loop_scales);
    ev.add_delta_f64("quant_max", quant_max);
    append_pass_event(func, ev);
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

} // namespace

std::unique_ptr<mlir::Pass> createAmdRaggedExpertSchedulePass(const AmdTargetSpec &spec,
                                                             const CompileOptions &opts) {
  return std::make_unique<AmdRaggedExpertSchedulePass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdDualDotSwiGLUFusionPass(const AmdTargetSpec &spec,
                                                             const CompileOptions &opts) {
  return std::make_unique<AmdDualDotSwiGLUFusionPass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdBlockScaleDequantPass(const AmdTargetSpec &spec,
                                                           const CompileOptions &opts) {
  return std::make_unique<AmdBlockScaleDequantPass>(spec, opts);
}

} // namespace tenon::amd
#endif
