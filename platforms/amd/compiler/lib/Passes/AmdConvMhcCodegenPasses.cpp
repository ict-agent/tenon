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

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenon::amd {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

// ---------------------------------------------------------------------------
// Shared MLIR Inspection, Override & PassTelemetry v1 Helpers
// ---------------------------------------------------------------------------

int64_t ceil_div_i64(int64_t a, int64_t b) {
  return (b <= 0) ? a : (a + b - 1) / b;
}

int64_t align16_i64(int64_t v) { return ((v + 15) / 16) * 16; }

int64_t round_up_wave64(int64_t threads, int64_t wave_size) {
  const int64_t w = wave_size > 0 ? wave_size : 64;
  return std::max<int64_t>(w, ceil_div_i64(std::max<int64_t>(1, threads), w) * w);
}

std::string to_lower_ascii(llvm::StringRef s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s)
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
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
  if (!std::isfinite(v)) return "0.0";
  std::ostringstream oss;
  oss << std::scientific << std::setprecision(6) << v;
  return oss.str();
}

std::optional<std::string> lookup_override(const CompileOptions &opts,
                                           llvm::StringRef prefix,
                                           llvm::StringRef key) {
  std::string q = (prefix + "." + key).str();
  auto it = opts.pass_overrides.find(q);
  if (it != opts.pass_overrides.end()) return it->second;
  it = opts.pass_overrides.find(key.str());
  if (it != opts.pass_overrides.end()) return it->second;
  return std::nullopt;
}

std::optional<int64_t> parse_override_i64(const CompileOptions &opts,
                                          llvm::StringRef prefix,
                                          llvm::StringRef key) {
  auto raw = lookup_override(opts, prefix, key);
  if (!raw.has_value() || raw->empty()) return std::nullopt;
  try {
    size_t idx = 0;
    long long parsed = std::stoll(*raw, &idx, 0);
    if (idx == raw->size()) return static_cast<int64_t>(parsed);
  } catch (...) {
  }
  return std::nullopt;
}

bool has_override_true(const CompileOptions &opts, llvm::StringRef key) {
  auto raw = lookup_override(opts, "", key);
  if (!raw.has_value()) return false;
  std::string lo = to_lower_ascii(*raw);
  return lo == "1" || lo == "true" || lo == "yes" || lo == "on";
}

int64_t override_int(const CompileOptions &opts, llvm::StringRef prefix,
                     llvm::StringRef key, int64_t def) {
  return parse_override_i64(opts, prefix, key).value_or(def);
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
      if (i > 0) oss << ",";
      oss << "\"" << json_escape(items[i].key) << "\":" << items[i].rendered_val;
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

std::string elem_dtype_tag(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty)) ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) ty = rt.getElementType();
  if (ty.isBF16()) return "bf16";
  if (ty.isF16()) return "f16";
  if (ty.isF32()) return "f32";
  if (ty.isF64()) return "f64";
  if (auto it = mlir::dyn_cast<IntegerType>(ty))
    return "i" + std::to_string(it.getWidth());
  return "other";
}

struct FuncIrContext {
  func::FuncOp func;
  llvm::DenseMap<Value, int64_t> arg_to_idx;
  std::vector<std::string> arg_names;
  std::vector<bool> arg_is_ptr;
  std::vector<std::string> arg_dtypes;
  std::unordered_map<std::string, int64_t> ce_ints;
  std::unordered_map<std::string, double> ce_floats;
  std::unordered_map<std::string, std::string> ce_strs;

  explicit FuncIrContext(func::FuncOp f) : func(f) {
    auto names_attr = f->getAttrOfType<ArrayAttr>("tenon.arg_names");
    for (unsigned i = 0; i < f.getNumArguments(); ++i) {
      BlockArgument arg = f.getArgument(i);
      std::string nm;
      if (auto a = f.getArgAttrOfType<StringAttr>(i, "tenon.name"))
        nm = a.getValue().str();
      else if (names_attr && i < names_attr.size()) {
        if (auto s = mlir::dyn_cast<StringAttr>(names_attr[i]))
          nm = s.getValue().str();
      }
      if (nm.empty()) nm = "arg" + std::to_string(i);
      Type ty = arg.getType();
      arg_names.push_back(nm);
      arg_is_ptr.push_back(mlir::isa<MemRefType, UnrankedMemRefType>(ty));
      arg_dtypes.push_back(elem_dtype_tag(ty));
      arg_to_idx[arg] = static_cast<int64_t>(i);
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
      if (it != ce_ints.end()) return it->second;
      std::string lk = to_lower_ascii(k);
      for (const auto &kv : ce_ints) {
        if (to_lower_ascii(kv.first) == lk) return kv.second;
      }
    }
    return std::nullopt;
  }

  std::optional<double> find_ce_float(std::initializer_list<const char *> keys) const {
    for (const char *k : keys) {
      auto it = ce_floats.find(k);
      if (it != ce_floats.end()) return it->second;
      auto iti = ce_ints.find(k);
      if (iti != ce_ints.end()) return static_cast<double>(iti->second);
      std::string lk = to_lower_ascii(k);
      for (const auto &kv : ce_floats) {
        if (to_lower_ascii(kv.first) == lk) return kv.second;
      }
    }
    return std::nullopt;
  }

  std::optional<std::string> find_ce_str(std::initializer_list<const char *> keys) const {
    for (const char *k : keys) {
      auto it = ce_strs.find(k);
      if (it != ce_strs.end()) return it->second;
    }
    return std::nullopt;
  }

  int64_t find_scalar_arg_idx(std::initializer_list<const char *> names) const {
    for (const char *n : names) {
      std::string ln = to_lower_ascii(n);
      for (size_t i = 0; i < arg_names.size(); ++i) {
        if (!arg_is_ptr[i] && to_lower_ascii(arg_names[i]) == ln)
          return static_cast<int64_t>(i);
      }
    }
    return -1;
  }

  int64_t resolve_arg_idx(Value v, int depth = 12) const {
    if (!v || depth < 0) return -1;
    auto it = arg_to_idx.find(v);
    if (it != arg_to_idx.end()) return it->second;
    if (auto *op = v.getDefiningOp()) {
      if (mlir::isa<memref::CastOp, UnrealizedConversionCastOp,
                    arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                    arith::IndexCastOp, arith::FPToSIOp, arith::SIToFPOp,
                    arith::ExtFOp, arith::TruncFOp, thl::SplatOp,
                    thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
          op->getNumOperands() > 0) {
        return resolve_arg_idx(op->getOperand(0), depth - 1);
      }
    }
    return -1;
  }
};

std::optional<int64_t> eval_const_int(Value v, int depth = 8) {
  if (!v || depth < 0) return std::nullopt;
  if (auto c = v.getDefiningOp<arith::ConstantIntOp>()) return c.value();
  if (auto ci = v.getDefiningOp<arith::ConstantIndexOp>()) return ci.value();
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(co.getValue())) return ia.getInt();
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue())) {
      if (da.isSplat()) {
        if (auto ia = mlir::dyn_cast<IntegerAttr>(da.getSplatValue<Attribute>()))
          return ia.getInt();
      }
    }
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                  arith::IndexCastOp, thl::SplatOp, thl::ExpandDimsOp,
                  thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return eval_const_int(op->getOperand(0), depth - 1);
    }
    if (auto sub = mlir::dyn_cast<arith::SubIOp>(op)) {
      auto l = eval_const_int(sub.getLhs(), depth - 1);
      auto r = eval_const_int(sub.getRhs(), depth - 1);
      if (l && r) return *l - *r;
    }
    if (auto add = mlir::dyn_cast<arith::AddIOp>(op)) {
      auto l = eval_const_int(add.getLhs(), depth - 1);
      auto r = eval_const_int(add.getRhs(), depth - 1);
      if (l && r) return *l + *r;
    }
    if (auto mul = mlir::dyn_cast<arith::MulIOp>(op)) {
      auto l = eval_const_int(mul.getLhs(), depth - 1);
      auto r = eval_const_int(mul.getRhs(), depth - 1);
      if (l && r) return *l * *r;
    }
  }
  return std::nullopt;
}

std::optional<double> eval_const_float(Value v, int depth = 6) {
  if (!v || depth < 0) return std::nullopt;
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
      return eval_const_float(op->getOperand(0), depth - 1);
    }
  }
  return std::nullopt;
}

std::optional<thl::LoadOp> trace_load_op(Value v, int depth = 10) {
  if (!v || depth < 0) return std::nullopt;
  if (auto lo = v.getDefiningOp<thl::LoadOp>()) return lo;
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<thl::PermuteOp, thl::ReshapeOp, thl::BroadcastOp,
                  thl::ExpandDimsOp, arith::ExtFOp, arith::TruncFOp,
                  arith::BitcastOp, arith::MulFOp, arith::AddFOp,
                  arith::SubFOp, arith::DivFOp>(op)) {
      for (Value o : op->getOperands()) {
        if (auto r = trace_load_op(o, depth - 1)) return r;
      }
    }
  }
  return std::nullopt;
}

bool depends_on_arange(Value root) {
  SmallVector<Value, 16> q{root};
  llvm::DenseSet<Value> vis;
  while (!q.empty()) {
    Value cur = q.pop_back_val();
    if (!vis.insert(cur).second) continue;
    if (auto *op = cur.getDefiningOp()) {
      if (mlir::isa<thl::ArangeOp>(op)) return true;
      for (Value o : op->getOperands()) q.push_back(o);
    }
  }
  return false;
}

bool value_feeds_op(Value root, llvm::function_ref<bool(Operation *)> pred,
                    int max_hops = 10) {
  SmallVector<std::pair<Value, int>, 16> q{{root, 0}};
  llvm::DenseSet<Value> vis;
  while (!q.empty()) {
    auto [cur, d] = q.pop_back_val();
    if (!vis.insert(cur).second || d > max_hops) continue;
    for (Operation *u : cur.getUsers()) {
      if (pred(u)) return true;
      for (Value r : u->getResults()) q.push_back({r, d + 1});
    }
  }
  return false;
}

int64_t tensor_numel(Type ty) {
  if (auto rt = mlir::dyn_cast<RankedTensorType>(ty)) {
    int64_t n = 1;
    for (int64_t d : rt.getShape()) n *= std::max<int64_t>(1, d);
    return n;
  }
  return 1;
}

// ---------------------------------------------------------------------------
// Pass 1: AmdImplicitGemmGatherHoistPass (amd-implicit-gemm-gather-hoist)
// ---------------------------------------------------------------------------

struct ConvAnalysis {
  bool matched = false;
  bool from_hl_op = false;
  bool is_w_by_x = false;
  bool has_bias = false;
  bool has_relu = false;
  bool grid_2d = false;
  bool is_1x1_gemm = false;
  std::string dtype = "f16";
  std::string bias_dtype = "f16";
  std::string layout = "nhwc";

  int64_t x_arg = -1;
  int64_t w_arg = -1;
  int64_t out_arg = -1;
  int64_t bias_arg = -1;

  int64_t n_arg = -1, n_val = -1;
  int64_t hi_arg = -1, hi_val = -1;
  int64_t wi_arg = -1, wi_val = -1;
  int64_t ci_arg = -1, ci_val = -1;
  int64_t ho_arg = -1, ho_val = -1;
  int64_t wo_arg = -1, wo_val = -1;
  int64_t co_arg = -1, co_val = -1;
  int64_t npix_arg = -1, npix_val = -1;

  int64_t kh = 3, kw = 3;
  int64_t sh = 1, sw = 1;
  int64_t ph = 1, pw = 1;
  int64_t dh = 1, dw = 1;
};

void bind_dim_field(const FuncIrContext &fc,
                    std::initializer_list<const char *> keys,
                    int64_t &out_arg, int64_t &out_val, int64_t def_val = -1) {
  out_arg = fc.find_scalar_arg_idx(keys);
  if (auto cv = fc.find_ce_int(keys)) {
    out_val = *cv;
  } else {
    out_val = def_val;
  }
}

ConvAnalysis analyze_conv_func(func::FuncOp func) {
  ConvAnalysis ca;
  FuncIrContext fc(func);

  // Check for high-level ImplicitGemmConvOp (only handle f16/bf16; keep FP32 for KB Conv).
  thl::ImplicitGemmConvOp hl_conv;
  thl::EpilogueFuseOp hl_epi;
  int64_t dot_count = 0, reduce_count = 0, loop_count = 0;
  bool has_exp_tanh_rsqrt = false;
  bool has_relu_op = false;
  bool has_pid1 = false;

  func.walk([&](Operation *op) {
    if (auto ic = mlir::dyn_cast<thl::ImplicitGemmConvOp>(op)) hl_conv = ic;
    else if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) hl_epi = ef;
    else if (mlir::isa<thl::DotOp>(op)) ++dot_count;
    else if (mlir::isa<thl::ReduceOp>(op)) ++reduce_count;
    else if (mlir::isa<scf::ForOp>(op)) ++loop_count;
    else if (mlir::isa<math::ExpOp, math::Exp2Op, math::TanhOp, math::RsqrtOp>(op))
      has_exp_tanh_rsqrt = true;
    else if (mlir::isa<arith::MaximumFOp>(op)) has_relu_op = true;
    else if (auto pid = mlir::dyn_cast<thl::ProgramIdOp>(op)) {
      if (pid.getAxis() >= 1) has_pid1 = true;
    }
  });

  auto resolve_conv_dims = [&]() {
    bind_dim_field(fc, {"N", "N_BATCH"}, ca.n_arg, ca.n_val);
    bind_dim_field(fc, {"Hi", "H_IN", "H_in", "H"}, ca.hi_arg, ca.hi_val);
    bind_dim_field(fc, {"Wi", "W_IN", "W_in", "W"}, ca.wi_arg, ca.wi_val);
    bind_dim_field(fc, {"Ci", "C_IN", "C_in", "CI", "C"}, ca.ci_arg, ca.ci_val);
    bind_dim_field(fc, {"Ho", "H_OUT", "H_out", "HO"}, ca.ho_arg, ca.ho_val);
    bind_dim_field(fc, {"Wo", "W_OUT", "W_out", "WO"}, ca.wo_arg, ca.wo_val);
    bind_dim_field(fc, {"Co", "C_OUT", "C_out", "CO", "K_OUT"}, ca.co_arg, ca.co_val);
    bind_dim_field(fc, {"N_PIXELS", "M_PIX", "M_GEMM"}, ca.npix_arg, ca.npix_val);
  };

  if (hl_conv) {
    if (hl_conv.getNdim() != 2 || hl_conv.getTransposed() ||
        hl_conv.getGroups() != 1 || hl_conv.getIsDepthwise())
      return ca;
    if (hl_conv.getInputs().empty()) return ca;
    std::string dt = elem_dtype_tag(hl_conv.getInputs().front().getType());
    if (dt != "f16" && dt != "bf16") return ca; // Leave FP32 for KB Conv!

    ca.from_hl_op = true;
    ca.dtype = dt;
    ca.layout = to_lower_ascii(hl_conv.getLayout());
    auto ks = hl_conv.getKernelSize();
    auto st = hl_conv.getStride();
    auto pd = hl_conv.getPadding();
    auto dl = hl_conv.getDilation();
    if (ks.size() >= 2) { ca.kh = ks[0]; ca.kw = ks[1]; }
    if (st.size() >= 2) { ca.sh = st[0]; ca.sw = st[1]; }
    if (pd.size() >= 2) { ca.ph = pd[0]; ca.pw = pd[1]; }
    if (dl.size() >= 2) { ca.dh = dl[0]; ca.dw = dl[1]; }
    ca.has_bias = hl_conv.getHasBias();
    ca.grid_2d = has_pid1;

    SmallVector<int64_t, 4> ptr_args;
    for (Value inp : hl_conv.getInputs()) {
      int64_t idx = fc.resolve_arg_idx(inp);
      if (idx >= 0 && fc.arg_is_ptr[idx]) ptr_args.push_back(idx);
    }
    if (ptr_args.size() < 3) return ca;
    ca.x_arg = ptr_args[0];
    ca.w_arg = ptr_args[1];
    if (ca.has_bias && ptr_args.size() >= 4) {
      ca.bias_arg = ptr_args[2];
      ca.out_arg = ptr_args[3];
      ca.bias_dtype = fc.arg_dtypes[ca.bias_arg];
    } else {
      ca.has_bias = false;
      ca.out_arg = ptr_args[2];
    }
    if (hl_epi) {
      for (Attribute a : hl_epi.getDagOps()) {
        if (auto s = mlir::dyn_cast<StringAttr>(a); s && to_lower_ascii(s.getValue()) == "relu")
          ca.has_relu = true;
      }
    }
    if (auto hr = fc.find_ce_int({"HAS_RELU", "has_relu", "fuse_relu"}))
      ca.has_relu = (*hr != 0);
    if (auto ep = fc.find_ce_str({"EPILOGUE", "epilogue"}); ep && to_lower_ascii(*ep) == "relu")
      ca.has_relu = true;
    resolve_conv_dims();
    ca.is_1x1_gemm = (ca.kh == 1 && ca.kw == 1 && ca.sh == 1 && ca.sw == 1 &&
                      ca.ph == 0 && ca.pw == 0 && ca.dh == 1 && ca.dw == 1);
    ca.matched = true;
    return ca;
  }

  // Genuine MLIR spatial Implicit-GEMM loop detection.
  if (dot_count != 1 || loop_count < 1 || reduce_count > 0 || has_exp_tanh_rsqrt)
    return ca;

  scf::ForOp k_loop;
  thl::DotOp dot;
  func.walk([&](scf::ForOp fop) {
    fop.walk([&](thl::DotOp d) {
      if (!k_loop) {
        k_loop = fop;
        dot = d;
      }
    });
  });
  if (!k_loop || !dot) return ca;

  auto lhs_load = trace_load_op(dot.getLhs());
  auto rhs_load = trace_load_op(dot.getRhs());
  if (!lhs_load || !rhs_load) return ca;

  int64_t l_idx = fc.resolve_arg_idx(lhs_load->getBase());
  int64_t r_idx = fc.resolve_arg_idx(rhs_load->getBase());
  if (l_idx < 0 || r_idx < 0) return ca;

  const std::string &dt = fc.arg_dtypes[l_idx];
  if (dt != "f16" && dt != "bf16") return ca;

  int64_t div_rem_count = 0;
  bool has_conv_map = false;
  func.walk([&](Operation *op) {
    if (mlir::isa<thl::ImplicitConvMapOp>(op)) has_conv_map = true;
    if (mlir::isa<arith::DivSIOp, arith::RemSIOp>(op) &&
        depends_on_arange(op->getOperand(0)))
      ++div_rem_count;
  });
  if (!has_conv_map && div_rem_count < 3) return ca;

  auto count_spatial_ops = [&](Value v) {
    int64_t c = 0;
    SmallVector<Value, 32> q{v};
    llvm::DenseSet<Value> vis;
    while (!q.empty()) {
      Value cur = q.pop_back_val();
      if (!vis.insert(cur).second) continue;
      if (auto *op = cur.getDefiningOp()) {
        if (mlir::isa<thl::ImplicitConvMapOp>(op) ||
            (mlir::isa<arith::DivSIOp, arith::RemSIOp>(op) &&
             depends_on_arange(op->getOperand(0))))
          ++c;
        for (Value o : op->getOperands()) q.push_back(o);
      }
    }
    return c;
  };
  int64_t lhs_divs = count_spatial_ops(lhs_load->getOffset()) +
                     (lhs_load->getMask() ? count_spatial_ops(lhs_load->getMask()) : 0);
  int64_t rhs_divs = count_spatial_ops(rhs_load->getOffset()) +
                     (rhs_load->getMask() ? count_spatial_ops(rhs_load->getMask()) : 0);
  if (std::max(lhs_divs, rhs_divs) < 2 && !has_conv_map) return ca;

  ca.is_w_by_x = (rhs_divs > lhs_divs);
  ca.x_arg = ca.is_w_by_x ? r_idx : l_idx;
  ca.w_arg = ca.is_w_by_x ? l_idx : r_idx;
  auto x_load = ca.is_w_by_x ? *rhs_load : *lhs_load;
  ca.dtype = dt;
  ca.grid_2d = has_pid1;

  for (Operation &op : func.getBody().front().getOperations()) {
    if (auto lo = mlir::dyn_cast<thl::LoadOp>(&op)) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx >= 0 && idx != ca.x_arg && idx != ca.w_arg) ca.bias_arg = idx;
    } else if (auto so = mlir::dyn_cast<thl::StoreOp>(&op)) {
      ca.out_arg = fc.resolve_arg_idx(so.getBase());
    }
  }
  if (ca.out_arg < 0) return ca;

  ca.has_bias = (ca.bias_arg >= 0);
  if (auto hb = fc.find_ce_int({"HAS_BIAS", "has_bias"}))
    ca.has_bias = (*hb != 0) && (ca.bias_arg >= 0);
  if (ca.has_bias && ca.bias_arg >= 0)
    ca.bias_dtype = fc.arg_dtypes[ca.bias_arg];
  else
    ca.bias_dtype = ca.dtype;

  ca.has_relu = has_relu_op;
  if (auto hr = fc.find_ce_int({"HAS_RELU", "has_relu"}))
    ca.has_relu = (*hr != 0);

  resolve_conv_dims();
  ca.kh = fc.find_ce_int({"K_H", "KH", "kh", "R"}).value_or(3);
  ca.kw = fc.find_ce_int({"K_W", "KW", "kw", "S"}).value_or(3);
  ca.sh = fc.find_ce_int({"S_H", "SH", "stride_h"}).value_or(1);
  ca.sw = fc.find_ce_int({"S_W", "SW", "stride_w"}).value_or(1);
  ca.ph = fc.find_ce_int({"P_H", "PH", "pad_h"}).value_or(0);
  ca.pw = fc.find_ce_int({"P_W", "PW", "pad_w"}).value_or(0);
  ca.dh = fc.find_ce_int({"D_H", "DH", "dilation_h"}).value_or(1);
  ca.dw = fc.find_ce_int({"D_W", "DW", "dilation_w"}).value_or(1);

  // Detect NCHW vs NHWC structurally via MulIOp stride inspection on x_load offset.
  // In NCHW: (n * Ci*Hi*Wi + ci * Hi*Wi + hi * Wi + wi) multiplies spatial by Wi / Hi*Wi,
  // whereas NHWC multiplies spatial+batch by Ci and keeps ci at unit stride.
  ca.layout = "nhwc";
  if (ca.is_w_by_x) {
    bool saw_wi_mul = false, saw_ci_mul = false;
    int64_t hwi_val = (ca.hi_val > 0 && ca.wi_val > 0) ? (ca.hi_val * ca.wi_val) : 0;
    SmallVector<Value, 32> oq{x_load.getOffset()};
    llvm::DenseSet<Value> ovis;
    while (!oq.empty()) {
      Value cur = oq.pop_back_val();
      if (!ovis.insert(cur).second) continue;
      if (auto *op = cur.getDefiningOp()) {
        if (auto mul = mlir::dyn_cast<arith::MulIOp>(op)) {
          for (Value side : {mul.getLhs(), mul.getRhs()}) {
            if (auto c = eval_const_int(side)) {
              if ((ca.wi_val > 1 && *c == ca.wi_val) || (hwi_val > 1 && *c == hwi_val))
                saw_wi_mul = true;
              if (ca.ci_val > 1 && *c == ca.ci_val) saw_ci_mul = true;
            }
            int64_t sidx = fc.resolve_arg_idx(side, 2);
            if (sidx >= 0) {
              if (sidx == ca.wi_arg) saw_wi_mul = true;
              if (sidx == ca.ci_arg) saw_ci_mul = true;
            }
          }
        }
        for (Value o : op->getOperands()) oq.push_back(o);
      }
    }
    if (saw_wi_mul && (!saw_ci_mul || hwi_val > 1))
      ca.layout = "nchw";
  }

  ca.is_1x1_gemm = (ca.kh == 1 && ca.kw == 1 && ca.sh == 1 && ca.sw == 1 &&
                    ca.ph == 0 && ca.pw == 0 && ca.dh == 1 && ca.dw == 1);
  ca.matched = true;
  return ca;
}

struct AmdImplicitGemmGatherHoistPass
    : public PassWrapper<AmdImplicitGemmGatherHoistPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdImplicitGemmGatherHoistPass)
  AmdImplicitGemmGatherHoistPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdImplicitGemmGatherHoistPass(const AmdImplicitGemmGatherHoistPass &) = default;

  StringRef getArgument() const final { return "amd-implicit-gemm-gather-hoist"; }
  StringRef getDescription() const final {
    return "Hoist Conv2D NHWC/NCHW implicit-GEMM spatial LUT offsets out of K-loop";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const bool disable_all = has_override_true(opts_, "disable_all");
    const bool disable_hoist = disable_all || has_override_true(opts_, "disable_conv_hoist");
    const bool disable_pipe = disable_all || has_override_true(opts_, "disable_pipeline");
    const bool disable_sb = disable_all || has_override_true(opts_, "disable_sched_barrier");
    const bool disable_xor = disable_all || has_override_true(opts_, "disable_xor");
    const bool disable_vec4 = disable_all || has_override_true(opts_, "disable_vec4");
    const bool is_gfx942 = (spec_.arch == AmdArch::Gfx942);

    mod.walk([&](func::FuncOp func) {
      ConvAnalysis ca = analyze_conv_func(func);
      if (!ca.matched) return;

      FuncIrContext fc(func);
      const bool auto_sched = fc.find_ce_int({"AUTO_SCHEDULE"}).value_or(0) != 0;
      const int64_t ce_bm = fc.find_ce_int({"BM", "BLOCK_M"}).value_or(128);
      const int64_t ce_bn = fc.find_ce_int({"BN", "BLOCK_N"}).value_or(128);

      const bool is_nchw = (ca.layout == "nchw");
      int64_t def_bm = (!auto_sched && ce_bm >= 64) ? ce_bm : 128;
      int64_t def_bn = (!auto_sched && ce_bn >= 64)
          ? ce_bn
          : ((ca.kh * ca.kw >= 25 && !is_nchw) ? 64 : 128);
      const bool use_bk64 = (is_nchw || (ca.kh * ca.kw < 25 && !disable_xor && !disable_vec4));
      int64_t def_bk = use_bk64 ? 64 : 32;

      int64_t bm = std::max<int64_t>(16, align16_i64(override_int(opts_, "conv", "bm", def_bm)));
      int64_t bn = std::max<int64_t>(16, align16_i64(override_int(opts_, "conv", "bn", def_bn)));
      int64_t bk = std::max<int64_t>(16, align16_i64(override_int(opts_, "conv", "bk", def_bk)));

      int64_t waves_m = (bm >= 2 * spec_.mfma_m) ? 2 : 1;
      int64_t waves_n = (bn >= 2 * spec_.mfma_n) ? 2 : 1;
      int64_t nw_ov = override_int(opts_, "conv", "num_waves", 0);
      if (nw_ov == 4 && bm >= 2 * spec_.mfma_m && bn >= 2 * spec_.mfma_n) {
        waves_m = 2; waves_n = 2;
      } else if (nw_ov == 8 && bm >= 4 * spec_.mfma_m && bn >= 2 * spec_.mfma_n) {
        waves_m = 4; waves_n = 2;
      }
      int64_t num_waves = waves_m * waves_n;
      int64_t block_x = num_waves * spec_.wave_size;

      bool use_xor = ((bk & (bk - 1)) == 0) && bk >= 16 && !disable_xor;
      int64_t pad_elems = disable_all ? 0 : (use_xor ? 0 : 4);
      auto calc_lds = [&](int64_t stg) -> int64_t {
        return stg * (bm + bn) * (bk + pad_elems) * 2;
      };
      int64_t stages = 1;
      if (!disable_pipe && opts_.pass_overrides.count("stages")) {
        stages = std::clamp<int64_t>(override_int(opts_, "conv", "stages", 1), 1, 4);
      }
      while (stages > 1 && calc_lds(stages) > spec_.hard_lds_bytes) --stages;
      if (calc_lds(stages) > spec_.hard_lds_bytes) {
        bm = std::min<int64_t>(bm, 64);
        bn = std::min<int64_t>(bn, 64);
        bk = 32;
        stages = 2;
        waves_m = (bm >= 2 * spec_.mfma_m) ? 2 : 1;
        waves_n = (bn >= 2 * spec_.mfma_n) ? 2 : 1;
        num_waves = waves_m * waves_n;
        block_x = num_waves * spec_.wave_size;
      }
      use_xor = ((bk & (bk - 1)) == 0) && bk >= 16 && !disable_xor;
      pad_elems = disable_all ? 0 : (use_xor ? 0 : 4);
      const int64_t lds_bytes = calc_lds(stages);

      const bool def_b128 = !disable_vec4 && (bm >= 128 && bn >= 128 && bk >= 32);
      const bool b128_req = opts_.pass_overrides.count("xor_b128")
          ? has_override_true(opts_, "xor_b128")
          : def_b128;
      const bool use_xor_b128 = use_xor && b128_req && (bk >= 32);
      const std::string swizzle_mode =
          use_xor_b128 ? "xor8_b128" : (use_xor ? "xor8" : (disable_all ? "none" : "pad4"));

      int64_t vec_load = disable_vec4 ? 1 : (((bk % 8) == 0) ? 8 : 4);
      if (!disable_vec4 && opts_.pass_overrides.count("vec_load")) {
        vec_load = std::clamp<int64_t>(override_int(opts_, "conv", "vec_load", vec_load), 1, 8);
      }
      const int64_t vec_store = (disable_vec4 || has_override_true(opts_, "disable_vec_store")) ? 1 : 4;
      const bool use_pipeline = !disable_pipe;
      const bool use_conv_hoist = !disable_hoist;
      const bool use_reg_double_buf =
          !(bm >= 128 && bn >= 128 && bk >= 64 && !ca.is_1x1_gemm && !has_override_true(opts_, "force_reg_db"));
      const int64_t tm_tiles = std::max<int64_t>(1, (bm / waves_m) / spec_.mfma_m);
      const int64_t tn_tiles = std::max<int64_t>(1, (bn / waves_n) / spec_.mfma_n);
      const int64_t def_rounds = (use_pipeline && (ca.is_1x1_gemm || ca.kh * ca.kw >= 25))
          ? 4
          : ((use_pipeline && bk <= 32 && (tm_tiles * tn_tiles) >= 16) ? 2 : 1);
      const int64_t sched_rounds = !disable_sb
          ? std::clamp<int64_t>(override_int(opts_, "conv", "sched_rounds", def_rounds), 1, 4)
          : 0;
      const int64_t xcd_group_m = override_int(opts_, "conv", "group_m", is_gfx942 ? 6 : 8);
      const bool use_xcd_swizzle = is_gfx942 && !disable_all && !has_override_true(opts_, "disable_xcd_swizzle");

      Builder b(func.getContext());
      SmallVector<NamedAttribute, 36> attrs;
      attrs.push_back(b.getNamedAttr("layout", b.getStringAttr(ca.layout)));
      attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(ca.dtype)));
      attrs.push_back(b.getNamedAttr("bias_dtype", b.getStringAttr(ca.bias_dtype)));
      attrs.push_back(b.getNamedAttr("is_w_by_x", b.getBoolAttr(ca.is_w_by_x)));
      attrs.push_back(b.getNamedAttr("has_bias", b.getBoolAttr(ca.has_bias)));
      attrs.push_back(b.getNamedAttr("has_relu", b.getBoolAttr(ca.has_relu)));
      attrs.push_back(b.getNamedAttr("grid_2d", b.getBoolAttr(ca.grid_2d)));
      attrs.push_back(b.getNamedAttr("is_1x1_gemm", b.getBoolAttr(ca.is_1x1_gemm)));

      attrs.push_back(b.getNamedAttr("x_arg", b.getI64IntegerAttr(ca.x_arg)));
      attrs.push_back(b.getNamedAttr("w_arg", b.getI64IntegerAttr(ca.w_arg)));
      attrs.push_back(b.getNamedAttr("out_arg", b.getI64IntegerAttr(ca.out_arg)));
      attrs.push_back(b.getNamedAttr("bias_arg", b.getI64IntegerAttr(ca.bias_arg)));

      attrs.push_back(b.getNamedAttr("n_arg", b.getI64IntegerAttr(ca.n_arg)));
      attrs.push_back(b.getNamedAttr("n_val", b.getI64IntegerAttr(ca.n_val)));
      attrs.push_back(b.getNamedAttr("hi_arg", b.getI64IntegerAttr(ca.hi_arg)));
      attrs.push_back(b.getNamedAttr("hi_val", b.getI64IntegerAttr(ca.hi_val)));
      attrs.push_back(b.getNamedAttr("wi_arg", b.getI64IntegerAttr(ca.wi_arg)));
      attrs.push_back(b.getNamedAttr("wi_val", b.getI64IntegerAttr(ca.wi_val)));
      attrs.push_back(b.getNamedAttr("ci_arg", b.getI64IntegerAttr(ca.ci_arg)));
      attrs.push_back(b.getNamedAttr("ci_val", b.getI64IntegerAttr(ca.ci_val)));
      attrs.push_back(b.getNamedAttr("ho_arg", b.getI64IntegerAttr(ca.ho_arg)));
      attrs.push_back(b.getNamedAttr("ho_val", b.getI64IntegerAttr(ca.ho_val)));
      attrs.push_back(b.getNamedAttr("wo_arg", b.getI64IntegerAttr(ca.wo_arg)));
      attrs.push_back(b.getNamedAttr("wo_val", b.getI64IntegerAttr(ca.wo_val)));
      attrs.push_back(b.getNamedAttr("co_arg", b.getI64IntegerAttr(ca.co_arg)));
      attrs.push_back(b.getNamedAttr("co_val", b.getI64IntegerAttr(ca.co_val)));
      attrs.push_back(b.getNamedAttr("npix_arg", b.getI64IntegerAttr(ca.npix_arg)));
      attrs.push_back(b.getNamedAttr("npix_val", b.getI64IntegerAttr(ca.npix_val)));

      attrs.push_back(b.getNamedAttr("kh", b.getI64IntegerAttr(ca.kh)));
      attrs.push_back(b.getNamedAttr("kw", b.getI64IntegerAttr(ca.kw)));
      attrs.push_back(b.getNamedAttr("sh", b.getI64IntegerAttr(ca.sh)));
      attrs.push_back(b.getNamedAttr("sw", b.getI64IntegerAttr(ca.sw)));
      attrs.push_back(b.getNamedAttr("ph", b.getI64IntegerAttr(ca.ph)));
      attrs.push_back(b.getNamedAttr("pw", b.getI64IntegerAttr(ca.pw)));
      attrs.push_back(b.getNamedAttr("dh", b.getI64IntegerAttr(ca.dh)));
      attrs.push_back(b.getNamedAttr("dw", b.getI64IntegerAttr(ca.dw)));

      attrs.push_back(b.getNamedAttr("bm", b.getI64IntegerAttr(bm)));
      attrs.push_back(b.getNamedAttr("bn", b.getI64IntegerAttr(bn)));
      attrs.push_back(b.getNamedAttr("bk", b.getI64IntegerAttr(bk)));
      attrs.push_back(b.getNamedAttr("waves_m", b.getI64IntegerAttr(waves_m)));
      attrs.push_back(b.getNamedAttr("waves_n", b.getI64IntegerAttr(waves_n)));
      attrs.push_back(b.getNamedAttr("num_waves", b.getI64IntegerAttr(num_waves)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("stages", b.getI64IntegerAttr(stages)));
      attrs.push_back(b.getNamedAttr("pad_elems", b.getI64IntegerAttr(pad_elems)));
      attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
      attrs.push_back(b.getNamedAttr("swizzle_mode", b.getStringAttr(swizzle_mode)));
      attrs.push_back(b.getNamedAttr("vec_load", b.getI64IntegerAttr(vec_load)));
      attrs.push_back(b.getNamedAttr("vec_store", b.getI64IntegerAttr(vec_store)));
      attrs.push_back(b.getNamedAttr("use_pipeline", b.getBoolAttr(use_pipeline)));
      attrs.push_back(b.getNamedAttr("use_conv_hoist", b.getBoolAttr(use_conv_hoist)));
      attrs.push_back(b.getNamedAttr("use_reg_double_buf", b.getBoolAttr(use_reg_double_buf)));
      attrs.push_back(b.getNamedAttr("use_sched_barrier", b.getBoolAttr(!disable_sb)));
      attrs.push_back(b.getNamedAttr("sched_rounds", b.getI64IntegerAttr(sched_rounds)));
      attrs.push_back(b.getNamedAttr("xcd_group_m", b.getI64IntegerAttr(xcd_group_m)));
      attrs.push_back(b.getNamedAttr("use_xcd_swizzle", b.getBoolAttr(use_xcd_swizzle)));

      func->setAttr("amd.implicit_gemm_plan", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-implicit-gemm-gather-hoist");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(is_nchw ? "nchw_implicit_gemm_kp2"
                            : (ca.is_1x1_gemm ? "nhwc_1x1_gemm_kp2" : "nhwc_spatial_gather_hoist"));
      ev.set_reason("hoisted_conv2d_spatial_coordinates_and_planned_cliff_safe_mfma_tile");
      ev.add_feature_str("layout", ca.layout);
      ev.add_feature_str("dtype", ca.dtype);
      ev.add_feature_str("bias_dtype", ca.bias_dtype);
      ev.add_feature_bool("has_bias", ca.has_bias);
      ev.add_feature_bool("has_relu", ca.has_relu);
      ev.add_feature_bool("is_1x1_gemm", ca.is_1x1_gemm);
      ev.add_feature_i64("kh", ca.kh);
      ev.add_feature_i64("kw", ca.kw);
      ev.add_delta_i64("bm", bm);
      ev.add_delta_i64("bn", bn);
      ev.add_delta_i64("bk", bk);
      ev.add_delta_i64("stages", stages);
      ev.add_delta_i64("lds_bytes", lds_bytes);
      ev.add_delta_bool("use_conv_hoist", use_conv_hoist);
      ev.add_delta_str("swizzle_mode", swizzle_mode);
      append_pass_event(func, ev);

      PassEventBuilder sched_ev("tenon-amd-conv-schedule");
      sched_ev.set_triggered(true);
      sched_ev.set_ir_mutated(true);
      sched_ev.set_branch(std::string(spec_.arch_name) + "_" + ca.layout + "_implicit_gemm_" + swizzle_mode);
      sched_ev.set_reason("scheduled wave64 MFMA implicit-GEMM conv2d under 32KiB cliff");
      sched_ev.add_feature_i64("bm", bm);
      sched_ev.add_feature_i64("bn", bn);
      sched_ev.add_feature_i64("bk", bk);
      sched_ev.add_feature_i64("waves_m", waves_m);
      sched_ev.add_feature_i64("waves_n", waves_n);
      sched_ev.add_feature_i64("stages", stages);
      sched_ev.add_feature_i64("lds_bytes", lds_bytes);
      sched_ev.add_feature_i64("vec_load", vec_load);
      sched_ev.add_feature_i64("vec_store", vec_store);
      sched_ev.add_feature_bool("use_conv_hoist", use_conv_hoist);
      sched_ev.add_feature_bool("conv_is_1x1_gemm", ca.is_1x1_gemm);
      sched_ev.add_delta_i64("bm", bm);
      sched_ev.add_delta_i64("bn", bn);
      append_pass_event(func, sched_ev);
    });
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 2: AmdSmallMatrixRegResidentPass (amd-small-matrix-reg-resident)
// ---------------------------------------------------------------------------

struct SinkhornAnalysis {
  bool matched = false;
  bool is_bwd = false;
  std::string mode = "deepseek";
  std::string dtype = "f32";
  int64_t n = 4;
  int64_t iters = 20;
  double eps = 1e-6;
  int64_t x_arg = -1;
  int64_t dy_arg = -1;
  int64_t out_arg = -1;
  int64_t nmats_arg = -1;
  int64_t nmats_val = -1;
};

int64_t infer_loop_trip_count(scf::ForOp fop) {
  auto lb = eval_const_int(fop.getLowerBound());
  auto ub = eval_const_int(fop.getUpperBound());
  auto st = eval_const_int(fop.getStep());
  if (lb && ub && st && *st > 0)
    return std::max<int64_t>(0, (*ub - *lb + *st - 1) / *st);
  return -1;
}

SinkhornAnalysis analyze_sinkhorn_func(func::FuncOp func) {
  SinkhornAnalysis sa;
  FuncIrContext fc(func);

  int64_t dot_count = 0, reduce_count = 0;
  bool has_rsqrt = false;
  SmallVector<int64_t, 8> ld_ptrs, st_ptrs;
  thl::RecurrenceStepOp rec_op;

  func.walk([&](Operation *op) {
    if (mlir::isa<thl::DotOp, thl::TileMatmulOp, thl::ImplicitGemmConvOp>(op)) ++dot_count;
    if (mlir::isa<thl::ReduceOp>(op)) ++reduce_count;
    if (mlir::isa<math::RsqrtOp>(op)) has_rsqrt = true;
    if (auto ro = mlir::dyn_cast<thl::RecurrenceStepOp>(op)) rec_op = ro;
    if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx >= 0 && std::find(ld_ptrs.begin(), ld_ptrs.end(), idx) == ld_ptrs.end())
        ld_ptrs.push_back(idx);
    }
    if (auto so = mlir::dyn_cast<thl::StoreOp>(op)) {
      int64_t idx = fc.resolve_arg_idx(so.getBase());
      if (idx >= 0 && std::find(st_ptrs.begin(), st_ptrs.end(), idx) == st_ptrs.end())
        st_ptrs.push_back(idx);
    }
  });

  // Skip GEMM/Conv kernels and fused multi-stream mHC PreBigFuse (handled by Pass 3).
  if (dot_count > 0 || (has_rsqrt && ld_ptrs.size() >= 5 && st_ptrs.size() >= 3))
    return sa;
  if (ld_ptrs.empty() || st_ptrs.empty()) return sa;

  // Pattern A: TenonHL RecurrenceStepOp("sinkhorn_birkhoff")
  if (rec_op && rec_op.getKind() == "sinkhorn_birkhoff") {
    if (auto rt = mlir::dyn_cast<RankedTensorType>(rec_op.getResult().getType())) {
      if (rt.getRank() >= 2)
        sa.n = rt.getShape().back();
    }
    sa.is_bwd = (ld_ptrs.size() >= 2);
    sa.x_arg = ld_ptrs[0];
    if (sa.is_bwd) sa.dy_arg = ld_ptrs[1];
    sa.out_arg = st_ptrs[0];
    sa.dtype = fc.arg_dtypes[sa.x_arg];
    sa.iters = std::max<int64_t>(1, rec_op.getNumIters());
    sa.eps = rec_op.getEpsClamp().convertToDouble();
    sa.mode = fc.find_ce_str({"MODE", "mode"}).value_or("deepseek");
    if (auto ds = fc.find_ce_int({"DEEPSEEK_SOFTMAX"}))
      sa.mode = (*ds != 0) ? "deepseek" : "exp";
    sa.nmats_arg = fc.find_scalar_arg_idx({"n_mats", "B", "TOTAL_MATS", "num_mats"});
    if (sa.nmats_arg < 0) {
      for (size_t i = 0; i < fc.arg_is_ptr.size(); ++i) {
        if (!fc.arg_is_ptr[i]) { sa.nmats_arg = static_cast<int64_t>(i); break; }
      }
    }
    sa.nmats_val = fc.find_ce_int({"B", "TOTAL_MATS"}).value_or(-1);
    sa.matched = (sa.n >= 2 && sa.n <= 16);
    return sa;
  }

  // Pattern B & C: Genuine scf::ForOp iterative Sinkhorn normalization
  for (Operation &op : func.getBody().front().getOperations()) {
    auto fop = mlir::dyn_cast<scf::ForOp>(&op);
    if (!fop) continue;

    int64_t red_sum = 0, div_cnt = 0;
    std::set<int64_t> red_axes;
    int64_t inferred_n = 0;
    double inferred_eps = -1.0;

    fop.walk([&](Operation *inner) {
      if (auto ro = mlir::dyn_cast<thl::ReduceOp>(inner)) {
        if (ro.getKind() == "sum") {
          ++red_sum;
          red_axes.insert(ro.getAxis());
          if (auto rt = mlir::dyn_cast<RankedTensorType>(ro.getInput().getType())) {
            if (rt.getRank() >= 2)
              inferred_n = rt.getShape().back();
          }
        }
      } else if (mlir::isa<arith::DivFOp>(inner)) {
        ++div_cnt;
      } else if (auto cst = mlir::dyn_cast<arith::ConstantOp>(inner)) {
        if (auto v = eval_const_float(cst.getResult())) {
          if (*v > 0.0 && *v < 0.01 && inferred_eps < 0.0)
            inferred_eps = *v;
        }
      }
    });

    int64_t exp_before = 0;
    bool has_pre_div = false;
    bool has_pre_sum = false;
    func.walk([&](Operation *x) {
      if (fop->isAncestor(x)) return;
      if (mlir::isa<math::ExpOp, math::Exp2Op>(x)) ++exp_before;
      if (mlir::isa<arith::DivFOp>(x)) has_pre_div = true;
      if (auto ro = mlir::dyn_cast<thl::ReduceOp>(x)) {
        if (ro.getKind() == "sum") has_pre_sum = true;
      }
      if (auto cst = mlir::dyn_cast<arith::ConstantOp>(x)) {
        if (auto v = eval_const_float(cst.getResult())) {
          if (*v > 0.0 && *v < 0.01 && inferred_eps < 0.0)
            inferred_eps = *v;
        }
      }
    });

    const bool rolled_sinkhorn = (red_sum >= 2 && red_axes.size() >= 2 && div_cnt >= 2);
    const bool unrolled_4x4 = (fop.getNumRegionIterArgs() == 16 && div_cnt >= 8 && exp_before >= 16);
    if (!((rolled_sinkhorn || unrolled_4x4) && exp_before >= 1)) continue;

    sa.is_bwd = (ld_ptrs.size() >= 2) || (fop.getNumRegionIterArgs() >= 2 && red_sum >= 4);
    sa.x_arg = ld_ptrs[0];
    if (sa.is_bwd && ld_ptrs.size() >= 2) sa.dy_arg = ld_ptrs[1];
    sa.out_arg = st_ptrs[0];
    sa.dtype = fc.arg_dtypes[sa.x_arg];

    if (unrolled_4x4) inferred_n = 4;
    if (inferred_n <= 0)
      inferred_n = fc.find_ce_int({"N", "MAT_N", "N_STREAMS", "M_DIM"}).value_or(4);
    sa.n = inferred_n;
    if (sa.n < 2 || sa.n > 16) continue;

    const bool pre_loop_step = (has_pre_div || has_pre_sum);
    sa.mode = pre_loop_step ? "deepseek" : "exp";
    if (auto ds = fc.find_ce_int({"DEEPSEEK_SOFTMAX"}))
      sa.mode = (*ds != 0) ? "deepseek" : "exp";

    int64_t trip = infer_loop_trip_count(fop);
    if (trip > 0) {
      sa.iters = trip + (pre_loop_step ? 1 : 0);
    } else if (auto it_ce = fc.find_ce_int({"ITERS", "NUM_ITERS", "NK"})) {
      sa.iters = *it_ce;
    } else {
      sa.iters = 20;
    }

    sa.eps = (inferred_eps > 0.0) ? inferred_eps
                                  : fc.find_ce_float({"EPS", "eps"}).value_or(1e-6);
    sa.nmats_arg = fc.find_scalar_arg_idx({"n_mats", "B", "TOTAL_MATS", "num_mats"});
    if (sa.nmats_arg < 0) {
      for (size_t i = 0; i < fc.arg_is_ptr.size(); ++i) {
        if (!fc.arg_is_ptr[i]) { sa.nmats_arg = static_cast<int64_t>(i); break; }
      }
    }
    sa.nmats_val = fc.find_ce_int({"B", "TOTAL_MATS"}).value_or(-1);
    sa.matched = true;
    return sa;
  }

  return sa;
}

struct AmdSmallMatrixRegResidentPass
    : public PassWrapper<AmdSmallMatrixRegResidentPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdSmallMatrixRegResidentPass)
  AmdSmallMatrixRegResidentPass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdSmallMatrixRegResidentPass(const AmdSmallMatrixRegResidentPass &) = default;

  StringRef getArgument() const final { return "amd-small-matrix-reg-resident"; }
  StringRef getDescription() const final {
    return "Promote 4x4 small-matrix Sinkhorn iterative normalization to VGPR registers";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const bool disable_vec4 = has_override_true(opts_, "disable_all") ||
                              has_override_true(opts_, "disable_vec4");

    mod.walk([&](func::FuncOp func) {
      SinkhornAnalysis sa = analyze_sinkhorn_func(func);
      if (!sa.matched) return;

      const bool fast_f4 = !disable_vec4 && (sa.n == 4) && (!sa.is_bwd || sa.iters <= 24);
      const int64_t tpm = fast_f4 ? 4 : ((sa.n <= 4) ? 16 : 64);
      int64_t def_bx = fast_f4 ? 256 : 256;
      const int64_t block_x = std::clamp<int64_t>(
          round_up_wave64(override_int(opts_, "mhc", "block_x", def_bx), spec_.wave_size),
          spec_.wave_size, 1024);
      const int64_t mats_per_wg = std::max<int64_t>(1, block_x / tpm);

      Builder b(func.getContext());
      SmallVector<NamedAttribute, 16> attrs;
      attrs.push_back(b.getNamedAttr("is_bwd", b.getBoolAttr(sa.is_bwd)));
      attrs.push_back(b.getNamedAttr("mode", b.getStringAttr(sa.mode)));
      attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(sa.dtype)));
      attrs.push_back(b.getNamedAttr("n", b.getI64IntegerAttr(sa.n)));
      attrs.push_back(b.getNamedAttr("iters", b.getI64IntegerAttr(sa.iters)));
      attrs.push_back(b.getNamedAttr("eps", b.getF64FloatAttr(sa.eps)));
      attrs.push_back(b.getNamedAttr("x_arg", b.getI64IntegerAttr(sa.x_arg)));
      attrs.push_back(b.getNamedAttr("dy_arg", b.getI64IntegerAttr(sa.dy_arg)));
      attrs.push_back(b.getNamedAttr("out_arg", b.getI64IntegerAttr(sa.out_arg)));
      attrs.push_back(b.getNamedAttr("nmats_arg", b.getI64IntegerAttr(sa.nmats_arg)));
      attrs.push_back(b.getNamedAttr("nmats_val", b.getI64IntegerAttr(sa.nmats_val)));
      attrs.push_back(b.getNamedAttr("fast_f4", b.getBoolAttr(fast_f4)));
      attrs.push_back(b.getNamedAttr("threads_per_mat", b.getI64IntegerAttr(tpm)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("mats_per_wg", b.getI64IntegerAttr(mats_per_wg)));
      func->setAttr("amd.reg_resident_4x4", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-small-matrix-reg-resident");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(fast_f4 ? (sa.is_bwd ? "dpp_quad_checkpointed_bwd_0lds" : "dpp_quad_reg_resident_fwd_0lds")
                            : "wave64_shfl_reg_0lds");
      ev.set_reason("promoted_4x4_sinkhorn_loop_to_vgpr_dpp_quad_swizzle");
      ev.add_feature_bool("is_bwd", sa.is_bwd);
      ev.add_feature_str("mode", sa.mode);
      ev.add_feature_i64("n", sa.n);
      ev.add_feature_i64("iters", sa.iters);
      ev.add_feature_f64("eps", sa.eps);
      ev.add_delta_i64("threads_per_mat", tpm);
      ev.add_delta_i64("block_x", block_x);
      ev.add_delta_i64("mats_per_wg", mats_per_wg);
      ev.add_delta_i64("lds_bytes", 0);
      append_pass_event(func, ev);

      PassEventBuilder sched_ev("tenon-amd-mhc-schedule");
      sched_ev.set_triggered(true);
      sched_ev.set_ir_mutated(true);
      sched_ev.set_branch(std::string(spec_.arch_name) + "_mhc_reg_tpm" + std::to_string(tpm));
      sched_ev.set_reason("scheduled wave64 register-shuffle mHC Sinkhorn kernel");
      sched_ev.add_feature_i64("block_x", block_x);
      sched_ev.add_feature_i64("threads_per_mat", tpm);
      sched_ev.add_feature_i64("mats_per_wg", mats_per_wg);
      sched_ev.add_feature_i64("lds_bytes", 0);
      sched_ev.add_delta_i64("mats_per_wg", mats_per_wg);
      append_pass_event(func, sched_ev);
    });
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// Pass 3: AmdVectorStreamFusePass (amd-vector-stream-fuse)
// ---------------------------------------------------------------------------

struct StreamFuseAnalysis {
  bool matched = false;
  std::string kind; // "mhc_post", "mhc_pre_apply_mix", "mhc_pre_big_fuse"
  std::string dtype = "f16";
  int64_t mhc_n = 4;
  int64_t iters = 20;
  int64_t n_splits = 16;
  double eps = 1e-6;
  double rms_eps = 1e-6;
  double pre_eps = 1e-4;
  double post_mult = 2.0;

  int64_t n_tok_arg = -1, n_tok_val = -1;
  int64_t hidden_arg = -1, hidden_val = -1;

  // mhc_post / mhc_pre_apply_mix
  int64_t x_arg = -1;
  int64_t res_arg = -1;
  int64_t pmix_arg = -1;
  int64_t cmix_arg = -1;
  int64_t out_arg = -1;

  // mhc_pre_big_fuse
  int64_t mul_arg = -1;
  int64_t sqr_arg = -1;
  int64_t scale_arg = -1;
  int64_t base_arg = -1;
  int64_t post_arg = -1;
  int64_t comb_arg = -1;
  int64_t lin_arg = -1;
};

StreamFuseAnalysis analyze_stream_fuse_func(func::FuncOp func) {
  StreamFuseAnalysis sf;
  FuncIrContext fc(func);
  if (func->hasAttr("amd.reg_resident_4x4")) return sf;

  int64_t dot_count = 0, reduce_count = 0;
  bool has_rsqrt = false, has_exp = false;
  struct PtrStats {
    int64_t load_count = 0;
    int64_t store_count = 0;
    int64_t max_load_rank = 0;
    int64_t max_load_numel = 0;
    int64_t min_load_numel = 1LL << 30;
    int64_t max_store_numel = 0;
    bool load_in_for = false;
    bool store_in_for = false;
    bool feeds_rsqrt = false;
    bool feeds_sum = false;
    bool feeds_select = false;
  };
  std::unordered_map<int64_t, PtrStats> stats;
  SmallVector<int64_t, 8> ld_ptrs, st_ptrs;

  func.walk([&](Operation *op) {
    if (mlir::isa<thl::DotOp, thl::TileMatmulOp, thl::ImplicitGemmConvOp>(op)) ++dot_count;
    if (mlir::isa<thl::ReduceOp>(op)) ++reduce_count;
    if (mlir::isa<math::RsqrtOp>(op)) has_rsqrt = true;
    if (mlir::isa<math::ExpOp, math::Exp2Op>(op)) has_exp = true;
    if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
      int64_t idx = fc.resolve_arg_idx(lo.getBase());
      if (idx >= 0) {
        if (std::find(ld_ptrs.begin(), ld_ptrs.end(), idx) == ld_ptrs.end())
          ld_ptrs.push_back(idx);
        PtrStats &ps = stats[idx];
        ++ps.load_count;
        int64_t rk = 0;
        if (auto rt = mlir::dyn_cast<RankedTensorType>(lo.getResult().getType()))
          rk = rt.getRank();
        int64_t ne = tensor_numel(lo.getResult().getType());
        ps.max_load_rank = std::max(ps.max_load_rank, rk);
        ps.max_load_numel = std::max(ps.max_load_numel, ne);
        ps.min_load_numel = std::min(ps.min_load_numel, ne);
        if (mlir::isa<scf::ForOp>(lo->getParentOp())) ps.load_in_for = true;
        if (value_feeds_op(lo.getResult(), [](Operation *u) { return mlir::isa<math::RsqrtOp>(u); }, 8))
          ps.feeds_rsqrt = true;
        if (value_feeds_op(lo.getResult(), [](Operation *u) {
              if (auto ro = mlir::dyn_cast<thl::ReduceOp>(u)) return ro.getKind() == "sum";
              return false;
            }, 6))
          ps.feeds_sum = true;
        if (value_feeds_op(lo.getResult(), [](Operation *u) { return mlir::isa<arith::SelectOp>(u); }, 4))
          ps.feeds_select = true;
      }
    }
    if (auto so = mlir::dyn_cast<thl::StoreOp>(op)) {
      int64_t idx = fc.resolve_arg_idx(so.getBase());
      if (idx >= 0) {
        if (std::find(st_ptrs.begin(), st_ptrs.end(), idx) == st_ptrs.end())
          st_ptrs.push_back(idx);
        PtrStats &ps = stats[idx];
        ++ps.store_count;
        ps.max_store_numel = std::max(ps.max_store_numel, tensor_numel(so.getValue().getType()));
        if (mlir::isa<scf::ForOp>(so->getParentOp())) ps.store_in_for = true;
      }
    }
  });

  if (dot_count > 0) return sf;

  // Bind scalar n_tok and hidden dimensions (positionally or by name).
  SmallVector<int64_t, 4> int_args;
  for (size_t i = 0; i < fc.arg_is_ptr.size(); ++i) {
    if (!fc.arg_is_ptr[i] && (fc.arg_dtypes[i] == "i32" || fc.arg_dtypes[i] == "i64"))
      int_args.push_back(static_cast<int64_t>(i));
  }
  sf.n_tok_arg = fc.find_scalar_arg_idx({"n_tok", "T_sz", "t_sz", "tokens"});
  sf.hidden_arg = fc.find_scalar_arg_idx({"hidden", "H_sz", "h_sz", "dim"});
  if (sf.n_tok_arg < 0 && int_args.size() >= 1) sf.n_tok_arg = int_args[0];
  if (sf.hidden_arg < 0 && int_args.size() >= 2) sf.hidden_arg = int_args[1];
  sf.n_tok_val = fc.find_ce_int({"N_TOK", "T_SZ"}).value_or(-1);
  sf.hidden_val = fc.find_ce_int({"HIDDEN", "H_SZ"}).value_or(-1);

  // Sub-pattern A: mhc_pre_big_fuse
  if (has_rsqrt && has_exp && reduce_count >= 1 && ld_ptrs.size() >= 5 && st_ptrs.size() >= 3) {
    sf.kind = "mhc_pre_big_fuse";
    for (int64_t idx : ld_ptrs) {
      const PtrStats &ps = stats[idx];
      if (ps.feeds_rsqrt && sf.sqr_arg < 0) {
        sf.sqr_arg = idx;
        if (ps.max_load_numel >= 2) sf.n_splits = ps.max_load_numel;
      } else if (ps.load_in_for || fc.arg_dtypes[idx] == "f16" || fc.arg_dtypes[idx] == "bf16") {
        sf.res_arg = idx;
      } else if (ps.feeds_sum && ps.max_load_rank >= 2) {
        sf.mul_arg = idx;
      } else if (ps.feeds_select || ps.min_load_numel == 1) {
        sf.scale_arg = idx;
      } else {
        sf.base_arg = idx;
      }
    }
    for (int64_t idx : st_ptrs) {
      const PtrStats &ps = stats[idx];
      if (ps.store_in_for || fc.arg_dtypes[idx] == "f16" || fc.arg_dtypes[idx] == "bf16") {
        sf.lin_arg = idx;
      } else if (ps.max_store_numel == 16) {
        sf.comb_arg = idx;
      } else if (ps.max_store_numel == 4) {
        sf.post_arg = idx;
      }
    }
    // Fallback if any slot remained unassigned due to alternative lowering shapes
    if (sf.sqr_arg < 0 && ld_ptrs.size() >= 2) sf.sqr_arg = ld_ptrs[1];
    if (sf.mul_arg < 0 && ld_ptrs.size() >= 1) sf.mul_arg = ld_ptrs[0];
    if (sf.scale_arg < 0 && ld_ptrs.size() >= 3) sf.scale_arg = ld_ptrs[2];
    if (sf.base_arg < 0 && ld_ptrs.size() >= 4) sf.base_arg = ld_ptrs[3];
    if (sf.res_arg < 0 && ld_ptrs.size() >= 5) sf.res_arg = ld_ptrs[4];
    if (sf.post_arg < 0 && st_ptrs.size() >= 1) sf.post_arg = st_ptrs[0];
    if (sf.comb_arg < 0 && st_ptrs.size() >= 2) sf.comb_arg = st_ptrs[1];
    if (sf.lin_arg < 0 && st_ptrs.size() >= 3) sf.lin_arg = st_ptrs[2];

    sf.dtype = (sf.res_arg >= 0) ? fc.arg_dtypes[sf.res_arg] : "f16";
    if (sf.dtype != "bf16") sf.dtype = "f16";
    sf.mhc_n = fc.find_ce_int({"MHC", "N", "N_STREAMS"}).value_or(4);
    if (auto ns = fc.find_ce_int({"N_SPLITS"})) sf.n_splits = *ns;

    // Infer Sinkhorn loop trip count inside pre_big_fuse
    int64_t sk_iters = -1;
    for (Operation &op : func.getBody().front().getOperations()) {
      if (auto fop = mlir::dyn_cast<scf::ForOp>(&op)) {
        if (fop.getNumRegionIterArgs() >= 1) {
          int64_t trip = infer_loop_trip_count(fop);
          if (trip > 0) sk_iters = trip + 1; // pre-loop step + 1..ITERS
        }
      }
    }
    sf.iters = (sk_iters > 0) ? sk_iters
                              : fc.find_ce_int({"ITERS", "NUM_ITERS"}).value_or(20);
    sf.eps = fc.find_ce_float({"SK_EPS", "EPS", "eps"}).value_or(1e-6);
    sf.rms_eps = fc.find_ce_float({"RMS_EPS"}).value_or(1e-6);
    sf.pre_eps = fc.find_ce_float({"PRE_EPS"}).value_or(1e-4);
    sf.post_mult = fc.find_ce_float({"POST_MULT"}).value_or(2.0);
    sf.matched = true;
    return sf;
  }

  // Sub-pattern B: mhc_post (4 input ptrs: x, res, pmix, cmix; 1 output ptr: out)
  if (!has_rsqrt && !has_exp && ld_ptrs.size() == 4 && st_ptrs.size() == 1) {
    sf.out_arg = st_ptrs[0];
    int64_t mhc_n = fc.find_ce_int({"MHC", "N", "N_STREAMS"}).value_or(4);

    // Partition the 4 input pointers into hidden-stream pointers (vector BH loads)
    // vs small mixing pointers (<= MHC*MHC loads).
    SmallVector<int64_t, 4> vec_ptrs, small_ptrs;
    for (int64_t idx : ld_ptrs) {
      const PtrStats &ps = stats[idx];
      if (ps.max_load_numel >= 32)
        vec_ptrs.push_back(idx);
      else
        small_ptrs.push_back(idx);
    }
    if (vec_ptrs.size() == 2 && small_ptrs.size() == 2) {
      // res_ptr either loads a rank-2 tensor (MHC x BH) or issues MHC (4) separate vector loads
      if (stats[vec_ptrs[0]].max_load_rank >= 2 ||
          stats[vec_ptrs[0]].load_count > stats[vec_ptrs[1]].load_count) {
        sf.res_arg = vec_ptrs[0];
        sf.x_arg = vec_ptrs[1];
      } else {
        sf.res_arg = vec_ptrs[1];
        sf.x_arg = vec_ptrs[0];
      }
      // cmix_ptr either loads a rank-2 tensor (MHC x MHC) or issues MHC*MHC (16) scalar loads
      if (stats[small_ptrs[0]].max_load_rank >= 2 ||
          stats[small_ptrs[0]].max_load_numel > stats[small_ptrs[1]].max_load_numel ||
          stats[small_ptrs[0]].load_count > stats[small_ptrs[1]].load_count) {
        sf.cmix_arg = small_ptrs[0];
        sf.pmix_arg = small_ptrs[1];
      } else {
        sf.cmix_arg = small_ptrs[1];
        sf.pmix_arg = small_ptrs[0];
      }
      const std::string &rdt = fc.arg_dtypes[sf.res_arg];
      const std::string &odt = fc.arg_dtypes[sf.out_arg];
      if ((rdt == "f16" || rdt == "bf16") && odt == rdt) {
        sf.kind = "mhc_post";
        sf.mhc_n = mhc_n;
        sf.dtype = rdt;
        sf.matched = true;
        return sf;
      }
    }
  }

  // Sub-pattern C: mhc_pre_apply_mix (2 input ptrs: res, mix; 1 output ptr: out)
  if (!has_rsqrt && !has_exp && ld_ptrs.size() == 2 && st_ptrs.size() == 1) {
    int64_t p0 = ld_ptrs[0], p1 = ld_ptrs[1];
    if ((stats[p0].max_load_numel >= 32 && stats[p1].max_load_numel <= 16) ||
        (stats[p1].max_load_numel >= 32 && stats[p0].max_load_numel <= 16)) {
      int64_t res_arg = (stats[p0].max_load_numel >= 32) ? p0 : p1;
      int64_t pmix_arg = (res_arg == p0) ? p1 : p0;
      int64_t out_arg = st_ptrs[0];
      const std::string &rdt = fc.arg_dtypes[res_arg];
      const std::string &odt = fc.arg_dtypes[out_arg];
      if ((rdt == "f16" || rdt == "bf16") && odt == rdt &&
          (stats[pmix_arg].load_count >= 2 ||
           stats[pmix_arg].max_load_numel >= 2)) {
        sf.kind = "mhc_pre_apply_mix";
        sf.res_arg = res_arg;
        sf.pmix_arg = pmix_arg;
        sf.out_arg = out_arg;
        sf.mhc_n = fc.find_ce_int({"MHC", "N", "N_STREAMS"}).value_or(
            std::max<int64_t>(4, stats[sf.pmix_arg].load_count));
        sf.dtype = rdt;
        sf.matched = true;
        return sf;
      }
    }
  }

  return sf;
}

struct AmdVectorStreamFusePass
    : public PassWrapper<AmdVectorStreamFusePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdVectorStreamFusePass)
  AmdVectorStreamFusePass(const AmdTargetSpec &spec, const CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdVectorStreamFusePass(const AmdVectorStreamFusePass &) = default;

  StringRef getArgument() const final { return "amd-vector-stream-fuse"; }
  StringRef getDescription() const final {
    return "Coalesce multi-branch mHC HBM3 streams to 128-bit float4 vector ops";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const bool disable_vec4 = has_override_true(opts_, "disable_all") ||
                              has_override_true(opts_, "disable_vec4");

    mod.walk([&](func::FuncOp func) {
      StreamFuseAnalysis sf = analyze_stream_fuse_func(func);
      if (!sf.matched) return;

      const int64_t req_v = override_int(opts_, "mhc", "vec_load", 4);
      const int64_t vec_load = disable_vec4 ? 1 : ((req_v == 8) ? 8 : 4);
      const int64_t vec_store = vec_load;
      const int64_t def_bx = (sf.kind == "mhc_pre_big_fuse") ? (disable_vec4 ? 256 : 64) : 128;
      const int64_t block_x = std::clamp<int64_t>(
          round_up_wave64(override_int(opts_, "mhc", "block_x", def_bx), spec_.wave_size),
          spec_.wave_size, 1024);
      const int64_t elems_per_wg = block_x * vec_load;
      const int64_t num_waves = std::max<int64_t>(1, block_x / spec_.wave_size);
      const int64_t lds_bytes =
          (sf.kind == "mhc_pre_big_fuse" && num_waves > 1) ? (sf.mhc_n * 4) : 0;

      Builder b(func.getContext());
      SmallVector<NamedAttribute, 28> attrs;
      attrs.push_back(b.getNamedAttr("kind", b.getStringAttr(sf.kind)));
      attrs.push_back(b.getNamedAttr("dtype", b.getStringAttr(sf.dtype)));
      attrs.push_back(b.getNamedAttr("mhc_n", b.getI64IntegerAttr(sf.mhc_n)));
      attrs.push_back(b.getNamedAttr("iters", b.getI64IntegerAttr(sf.iters)));
      attrs.push_back(b.getNamedAttr("n_splits", b.getI64IntegerAttr(sf.n_splits)));
      attrs.push_back(b.getNamedAttr("eps", b.getF64FloatAttr(sf.eps)));
      attrs.push_back(b.getNamedAttr("rms_eps", b.getF64FloatAttr(sf.rms_eps)));
      attrs.push_back(b.getNamedAttr("pre_eps", b.getF64FloatAttr(sf.pre_eps)));
      attrs.push_back(b.getNamedAttr("post_mult", b.getF64FloatAttr(sf.post_mult)));
      attrs.push_back(b.getNamedAttr("n_tok_arg", b.getI64IntegerAttr(sf.n_tok_arg)));
      attrs.push_back(b.getNamedAttr("n_tok_val", b.getI64IntegerAttr(sf.n_tok_val)));
      attrs.push_back(b.getNamedAttr("hidden_arg", b.getI64IntegerAttr(sf.hidden_arg)));
      attrs.push_back(b.getNamedAttr("hidden_val", b.getI64IntegerAttr(sf.hidden_val)));

      attrs.push_back(b.getNamedAttr("x_arg", b.getI64IntegerAttr(sf.x_arg)));
      attrs.push_back(b.getNamedAttr("res_arg", b.getI64IntegerAttr(sf.res_arg)));
      attrs.push_back(b.getNamedAttr("pmix_arg", b.getI64IntegerAttr(sf.pmix_arg)));
      attrs.push_back(b.getNamedAttr("cmix_arg", b.getI64IntegerAttr(sf.cmix_arg)));
      attrs.push_back(b.getNamedAttr("out_arg", b.getI64IntegerAttr(sf.out_arg)));

      attrs.push_back(b.getNamedAttr("mul_arg", b.getI64IntegerAttr(sf.mul_arg)));
      attrs.push_back(b.getNamedAttr("sqr_arg", b.getI64IntegerAttr(sf.sqr_arg)));
      attrs.push_back(b.getNamedAttr("scale_arg", b.getI64IntegerAttr(sf.scale_arg)));
      attrs.push_back(b.getNamedAttr("base_arg", b.getI64IntegerAttr(sf.base_arg)));
      attrs.push_back(b.getNamedAttr("post_arg", b.getI64IntegerAttr(sf.post_arg)));
      attrs.push_back(b.getNamedAttr("comb_arg", b.getI64IntegerAttr(sf.comb_arg)));
      attrs.push_back(b.getNamedAttr("lin_arg", b.getI64IntegerAttr(sf.lin_arg)));

      attrs.push_back(b.getNamedAttr("vec_load", b.getI64IntegerAttr(vec_load)));
      attrs.push_back(b.getNamedAttr("vec_store", b.getI64IntegerAttr(vec_store)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("num_waves", b.getI64IntegerAttr(num_waves)));
      attrs.push_back(b.getNamedAttr("elems_per_wg", b.getI64IntegerAttr(elems_per_wg)));
      attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
      func->setAttr("amd.vec_stream_plan", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-vector-stream-fuse");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(sf.kind + "_vec" + std::to_string(vec_load) + "_w" + std::to_string(num_waves));
      ev.set_reason("coalesced_multi_branch_mhc_hbm3_streams_to_128b_vector_ops");
      ev.add_feature_str("kind", sf.kind);
      ev.add_feature_str("dtype", sf.dtype);
      ev.add_feature_i64("mhc_n", sf.mhc_n);
      ev.add_feature_i64("n_splits", sf.n_splits);
      ev.add_delta_i64("vec_load", vec_load);
      ev.add_delta_i64("block_x", block_x);
      ev.add_delta_i64("elems_per_wg", elems_per_wg);
      ev.add_delta_i64("lds_bytes", lds_bytes);
      append_pass_event(func, ev);

      PassEventBuilder sched_ev("tenon-amd-mhc-schedule");
      sched_ev.set_triggered(true);
      sched_ev.set_ir_mutated(true);
      sched_ev.set_branch(std::string(spec_.arch_name) + "_mhc_vec" + std::to_string(vec_load) + "_w" + std::to_string(num_waves));
      sched_ev.set_reason("scheduled wave64 vectorized mHC stream kernel");
      sched_ev.add_feature_i64("block_x", block_x);
      sched_ev.add_feature_i64("vec_load", vec_load);
      sched_ev.add_feature_i64("vec_store", vec_store);
      sched_ev.add_feature_i64("elems_per_wg", elems_per_wg);
      sched_ev.add_feature_i64("lds_bytes", lds_bytes);
      sched_ev.add_delta_i64("elems_per_wg", elems_per_wg);
      append_pass_event(func, sched_ev);
    });
  }

  AmdTargetSpec spec_;
  CompileOptions opts_;
};

} // namespace

std::unique_ptr<mlir::Pass> createAmdImplicitGemmGatherHoistPass(const AmdTargetSpec &spec,
                                                                 const CompileOptions &opts) {
  return std::make_unique<AmdImplicitGemmGatherHoistPass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdSmallMatrixRegResidentPass(const AmdTargetSpec &spec,
                                                                const CompileOptions &opts) {
  return std::make_unique<AmdSmallMatrixRegResidentPass>(spec, opts);
}

std::unique_ptr<mlir::Pass> createAmdVectorStreamFusePass(const AmdTargetSpec &spec,
                                                          const CompileOptions &opts) {
  return std::make_unique<AmdVectorStreamFusePass>(spec, opts);
}

} // namespace tenon::amd
#endif
