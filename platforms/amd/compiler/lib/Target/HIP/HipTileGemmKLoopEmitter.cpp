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
#include "llvm/Support/raw_ostream.h"

#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tenon::amd::detail {
namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;

// ---------------------------------------------------------------------------
// 1. Helpers: Type Mapping, Attr Readers, and Symbolic Stride/Bound Analysis
// ---------------------------------------------------------------------------

std::string low_ascii(llvm::StringRef s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

bool is_fp8_ty(Type ty) {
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

ScalarDType to_scalar_dt(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  if (ty.isF32())
    return ScalarDType::F32;
  if (ty.isF16())
    return ScalarDType::F16;
  if (ty.isBF16())
    return ScalarDType::BF16;
  if (is_fp8_ty(ty))
    return ScalarDType::FP8E4M3;
  if (ty.isInteger(64))
    return ScalarDType::I64;
  if (ty.isInteger(32))
    return ty.isUnsignedInteger() ? ScalarDType::U32 : ScalarDType::I32;
  if (ty.isInteger(16))
    return ScalarDType::I16;
  if (ty.isInteger(8))
    return ScalarDType::I8;
  if (ty.isInteger(1))
    return ScalarDType::Bool;
  return ScalarDType::F32;
}

int64_t dict_i64(DictionaryAttr d, llvm::StringRef k, int64_t def) {
  if (d) {
    if (auto ia = d.getAs<IntegerAttr>(k))
      return ia.getInt();
  }
  return def;
}

bool dict_bool(DictionaryAttr d, llvm::StringRef k, bool def) {
  if (d) {
    if (auto ba = d.getAs<BoolAttr>(k))
      return ba.getValue();
  }
  return def;
}

std::string dict_str(DictionaryAttr d, llvm::StringRef k,
                     const std::string &def) {
  if (d) {
    if (auto sa = d.getAs<StringAttr>(k))
      return sa.getValue().str();
  }
  return def;
}

int64_t opt_i64_val(const CompileOptions &opts, const char *k, int64_t def) {
  auto it = opts.pass_overrides.find(k);
  if (it == opts.pass_overrides.end()) {
    std::string q = std::string("gemm.") + k;
    it = opts.pass_overrides.find(q);
  }
  if (it == opts.pass_overrides.end())
    return def;
  char *endp = nullptr;
  long long v = std::strtoll(it->second.c_str(), &endp, 10);
  return (endp != it->second.c_str() && *endp == '\0') ? static_cast<int64_t>(v)
                                                       : def;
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

std::optional<double> get_const_f64(Value v) {
  if (!v)
    return std::nullopt;
  if (auto cf = v.getDefiningOp<arith::ConstantFloatOp>())
    return cf.value().convertToDouble();
  if (auto co = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = mlir::dyn_cast<FloatAttr>(co.getValue()))
      return fa.getValueAsDouble();
    if (auto da = mlir::dyn_cast<DenseElementsAttr>(co.getValue());
        da && da.isSplat()) {
      if (auto fa = mlir::dyn_cast<FloatAttr>(da.getSplatValue<Attribute>()))
        return fa.getValueAsDouble();
    }
  }
  if (auto *op = v.getDefiningOp()) {
    if (mlir::isa<arith::ExtFOp, arith::TruncFOp, thl::SplatOp,
                  thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      return get_const_f64(op->getOperand(0));
    }
  }
  return std::nullopt;
}

struct FuncArgMap {
  std::vector<ParamIR> params;
  llvm::DenseMap<Value, int64_t> arg_to_param_idx;
  llvm::DenseMap<int64_t, std::string> raw_arg_to_name;

  explicit FuncArgMap(func::FuncOp entry) {
    auto arg_names = entry->getAttrOfType<ArrayAttr>("tenon.arg_names");
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.constexpr");
          ce && ce.getValue())
        continue;
      if (auto ce = entry.getArgAttrOfType<BoolAttr>(i, "tenon.is_constexpr");
          ce && ce.getValue())
        continue;
      ParamIR p;
      p.arg_index = static_cast<int32_t>(params.size());
      if (auto nm = entry.getArgAttrOfType<StringAttr>(i, "tenon.name")) {
        p.name = nm.getValue().str();
      } else if (arg_names && i < arg_names.size()) {
        if (auto sa = mlir::dyn_cast<StringAttr>(arg_names[i]))
          p.name = sa.getValue().str();
      }
      if (p.name.empty())
        p.name = "arg" + std::to_string(i);
      Type ty = entry.getArgument(i).getType();
      p.is_pointer = mlir::isa<MemRefType, UnrankedMemRefType>(ty);
      p.dtype = to_scalar_dt(ty);
      if (auto al = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.align"))
        p.alignment = static_cast<int32_t>(al.getInt());
      else
        p.alignment = p.is_pointer ? 16 : 4;
      if (auto dv = entry.getArgAttrOfType<IntegerAttr>(i, "tenon.divisible_by"))
        p.divisibility = static_cast<int32_t>(dv.getInt());
      if (auto idx32 = entry.getArgAttrOfType<BoolAttr>(i, "tenon.idx32"))
        p.idx32 = idx32.getValue();
      arg_to_param_idx[entry.getArgument(i)] = p.arg_index;
      raw_arg_to_name[static_cast<int64_t>(i)] = p.name;
      params.push_back(std::move(p));
    }
  }

  int64_t resolve_arg(Value v, int depth = 8) const {
    if (!v || depth < 0)
      return -1;
    auto it = arg_to_param_idx.find(v);
    if (it != arg_to_param_idx.end())
      return it->second;
    if (auto *op = v.getDefiningOp()) {
      if (mlir::isa<memref::CastOp, UnrealizedConversionCastOp, arith::ExtSIOp,
                    arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp>(op) &&
          op->getNumOperands() > 0) {
        return resolve_arg(op->getOperand(0), depth - 1);
      }
    }
    return -1;
  }

  std::string name_of(int64_t raw_or_param_idx) const {
    auto it = raw_arg_to_name.find(raw_or_param_idx);
    if (it != raw_arg_to_name.end())
      return it->second;
    if (raw_or_param_idx >= 0 &&
        static_cast<size_t>(raw_or_param_idx) < params.size())
      return params[raw_or_param_idx].name;
    return "";
  }
};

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

std::string scalar_i64_expr_cpp(Value v, const FuncArgMap &am, int depth = 8) {
  if (!v || depth < 0)
    return "";
  if (auto c = get_const_i64(v))
    return std::to_string(*c);
  int64_t idx = am.resolve_arg(v, 3);
  if (idx >= 0)
    return am.params[idx].name;
  Operation *op = v.getDefiningOp();
  if (!op)
    return "";
  if (mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                arith::IndexCastOp, thl::SplatOp, thl::ExpandDimsOp,
                thl::BroadcastOp>(op) &&
      op->getNumOperands() > 0) {
    return scalar_i64_expr_cpp(op->getOperand(0), am, depth - 1);
  }
  if (auto add = mlir::dyn_cast<arith::AddIOp>(op)) {
    std::string l = scalar_i64_expr_cpp(add.getLhs(), am, depth - 1);
    std::string r = scalar_i64_expr_cpp(add.getRhs(), am, depth - 1);
    if (!l.empty() && !r.empty())
      return "(" + l + " + " + r + ")";
  }
  if (auto sub = mlir::dyn_cast<arith::SubIOp>(op)) {
    std::string l = scalar_i64_expr_cpp(sub.getLhs(), am, depth - 1);
    std::string r = scalar_i64_expr_cpp(sub.getRhs(), am, depth - 1);
    if (!l.empty() && !r.empty())
      return "(" + l + " - " + r + ")";
  }
  if (auto mul = mlir::dyn_cast<arith::MulIOp>(op)) {
    std::string l = scalar_i64_expr_cpp(mul.getLhs(), am, depth - 1);
    std::string r = scalar_i64_expr_cpp(mul.getRhs(), am, depth - 1);
    if (!l.empty() && !r.empty())
      return "(" + l + " * " + r + ")";
  }
  if (auto div = mlir::dyn_cast<arith::DivSIOp>(op)) {
    std::string l = scalar_i64_expr_cpp(div.getLhs(), am, depth - 1);
    std::string r = scalar_i64_expr_cpp(div.getRhs(), am, depth - 1);
    if (!l.empty() && !r.empty())
      return "(" + l + " / " + r + ")";
  }
  return "";
}

std::string extract_stride_cpp(Value off_val, int target_axis,
                               const FuncArgMap &am) {
  if (!off_val)
    return "";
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

  SmallVector<Value, 16> wl{off_val};
  llvm::DenseSet<Value> seen;
  bool saw_axis = false;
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
          std::string s = scalar_i64_expr_cpp(st_side, am);
          if (!s.empty())
            return s;
        }
        continue;
      }
    }
    if (contains_op_pred(
            cur, [](Operation *o) { return mlir::isa<thl::ArangeOp>(o); }, 8) &&
        depends_on_axis_expand(cur, target_axis)) {
      saw_axis = true;
    }
  }
  return saw_axis ? "1" : "";
}

std::string find_dim_from_mask(Value mask, int target_axis,
                               const FuncArgMap &am,
                               Value iv_to_avoid = Value()) {
  if (!mask)
    return "";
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

  SmallVector<Value, 16> wl{mask};
  llvm::DenseSet<Value> vis;
  while (!wl.empty()) {
    Value cur = wl.pop_back_val();
    if (!vis.insert(cur).second)
      continue;
    if (auto cmp = cur.getDefiningOp<arith::CmpIOp>()) {
      if (cmp.getPredicate() == arith::CmpIPredicate::slt ||
          cmp.getPredicate() == arith::CmpIPredicate::ult) {
        Value lhs = cmp.getLhs();
        if (depends_on_axis_expand(lhs, target_axis)) {
          if (iv_to_avoid && contains_op_pred(lhs, [&](Operation *o) {
                for (Value ov : o->getOperands()) {
                  if (ov == iv_to_avoid)
                    return true;
                }
                return false;
              })) {
            continue;
          }
          std::string rhs_s = scalar_i64_expr_cpp(cmp.getRhs(), am);
          if (!rhs_s.empty())
            return rhs_s;
        }
      }
      continue;
    }
    if (Operation *op = cur.getDefiningOp()) {
      for (Value ov : op->getOperands())
        wl.push_back(ov);
    }
  }
  return "";
}

bool peel_dot_op(Value v, thl::LoadOp &out_ld, int &swaps) {
  swaps = 0;
  for (int i = 0; i < 16 && v; ++i) {
    if (auto lo = v.getDefiningOp<thl::LoadOp>()) {
      out_ld = lo;
      return true;
    }
    if (auto pm = v.getDefiningOp<thl::PermuteOp>()) {
      swaps ^= 1;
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

// ---------------------------------------------------------------------------
// 2. Structural SSA Epilogue Emitter
// ---------------------------------------------------------------------------

struct SsaEpiloguePlan {
  bool has_epilogue = false;
  bool has_ssa_chain = false;
  bool is_pure_scale_ab = false;

  std::vector<std::string> scalar_preloads; // "const float _es0 = ...;"
  std::string scale_ab_expr;                // If is_pure_scale_ab, e.g. "(_es0 * _es1)"
  std::vector<std::string> body_stmts;      // Given float `v`, `c_row`, `c_col`, computes final `v`
  std::string bias_ptr;                     // Optional 1D bias pointer for hoisted loads
  std::vector<std::string> dag_ops;         // Fallback declarative ops
};

std::string emit_memref_to_f32_read(const std::string &ptr, ScalarDType dt,
                                    const std::string &idx_expr) {
  if (dt == ScalarDType::BF16)
    return "bf16_to_f32(" + ptr + "[" + idx_expr + "])";
  if (dt == ScalarDType::FP8E4M3)
    return "__builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(" + ptr + "[" +
           idx_expr + "]), 0)";
  return "static_cast<float>(" + ptr + "[" + idx_expr + "])";
}

SsaEpiloguePlan build_ssa_epilogue_plan(
    func::FuncOp entry, const FuncArgMap &am, scf::ForOp k_loop,
    Operation *store_op, const std::vector<std::string> &dag_ops_attr,
    const std::string &bias_ptr_hint, const std::string &res_scm,
    const std::string &res_scn, const std::string &m_expr,
    const std::string &n_expr) {
  SsaEpiloguePlan plan;
  plan.dag_ops = dag_ops_attr;

  Value stored_val = isa<thl::StoreOp>(store_op)
                         ? cast<thl::StoreOp>(store_op).getValue()
                         : cast<thl::AtomicAddOp>(store_op).getValue();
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

  if (root == k_res) {
    // Declarative EpilogueFuseOp fallback (e.g. case01 _t1_gemm_bias_relu)
    if (!dag_ops_attr.empty()) {
      plan.has_epilogue = true;
      plan.has_ssa_chain = false;
      plan.bias_ptr = bias_ptr_hint;
      for (const std::string &op : dag_ops_attr) {
        if ((op == "add_bias" || op == "bias") && !bias_ptr_hint.empty()) {
          ScalarDType bdt = ScalarDType::F16;
          for (const auto &p : am.params) {
            if (p.name == bias_ptr_hint) {
              bdt = p.dtype;
              break;
            }
          }
          plan.body_stmts.push_back(
              "v += ((c_col < " + n_expr + ") ? " +
              emit_memref_to_f32_read(bias_ptr_hint, bdt, "c_col") +
              " : 0.0f);");
        } else if (op == "relu") {
          plan.body_stmts.push_back("v = fmaxf(v, 0.0f);");
        } else if (op == "silu" || op == "swish") {
          plan.body_stmts.push_back("v = v / (1.0f + expf(-v));");
        } else if (op == "gelu") {
          plan.body_stmts.push_back(
              "v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));");
        } else if (op == "sigmoid") {
          plan.body_stmts.push_back("v = 1.0f / (1.0f + expf(-v));");
        } else if (op == "tanh") {
          plan.body_stmts.push_back("v = tanhf(v);");
        }
      }
    }
    return plan;
  }

  plan.has_epilogue = true;
  plan.has_ssa_chain = true;

  // Post-order topological collection of the SSA epilogue DAG rooted at `root`,
  // stopping at `k_res` (and `EpilogueFuseOp(k_res)`), `thl::LoadOp`, and constants.
  std::vector<Value> topo;
  llvm::DenseSet<Value> visited;
  auto dfs = [&](auto &self, Value cur) -> void {
    if (!cur || visited.count(cur))
      return;
    visited.insert(cur);
    if (cur == k_res) {
      topo.push_back(cur);
      return;
    }
    Operation *op = cur.getDefiningOp();
    if (!op)
      return;
    if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) {
      if (ef.getAcc() == k_res) {
        topo.push_back(cur);
        return;
      }
    }
    if (!mlir::isa<thl::LoadOp>(op) && !op->hasTrait<OpTrait::ConstantLike>()) {
      for (Value ov : op->getOperands())
        self(self, ov);
    }
    topo.push_back(cur);
  };
  dfs(dfs, root);

  llvm::DenseMap<Value, std::string> val_expr;
  int scalar_idx = 0;
  int tmp_idx = 0;
  bool only_scalar_mul = true;
  std::vector<std::string> scalar_var_names;

  for (Value cur : topo) {
    if (cur == k_res) {
      val_expr[cur] = "v";
      continue;
    }
    Operation *op = cur.getDefiningOp();
    if (!op)
      continue;
    if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) {
      if (ef.getAcc() == k_res) {
        val_expr[cur] = "v";
        continue;
      }
    }
    if (auto c = get_const_f64(cur)) {
      val_expr[cur] = hip_float_lit(*c);
      continue;
    }
    if (auto ci = get_const_i64(cur)) {
      val_expr[cur] = hip_float_lit(static_cast<double>(*ci));
      continue;
    }
    if (auto lo = mlir::dyn_cast<thl::LoadOp>(op)) {
      int64_t aidx = am.resolve_arg(lo.getBase());
      std::string pname = (aidx >= 0) ? am.params[aidx].name : "nullptr";
      ScalarDType dt = (aidx >= 0) ? am.params[aidx].dtype : ScalarDType::F32;
      auto rt = mlir::dyn_cast<RankedTensorType>(lo.getResult().getType());
      if (!rt || rt.getRank() == 0) {
        std::string sv = "_epi_s" + std::to_string(scalar_idx++);
        plan.scalar_preloads.push_back(
            "const float " + sv + " = " +
            emit_memref_to_f32_read(pname, dt, "0") + ";");
        scalar_var_names.push_back(sv);
        val_expr[cur] = sv;
      } else if (rt.getRank() == 1 ||
                 (rt.getRank() == 2 && rt.getDimSize(0) == 1)) {
        only_scalar_mul = false;
        if (plan.bias_ptr.empty())
          plan.bias_ptr = pname;
        std::string tmp = "_ev" + std::to_string(tmp_idx++);
        plan.body_stmts.push_back(
            "float " + tmp + " = (c_col < " + n_expr + ") ? " +
            emit_memref_to_f32_read(pname, dt, "c_col") + " : 0.0f;");
        val_expr[cur] = tmp;
      } else {
        only_scalar_mul = false;
        std::string tmp = "_ev" + std::to_string(tmp_idx++);
        std::string idx_e =
            "int64_t(c_row) * " + res_scm + " + int64_t(c_col) * " + res_scn;
        plan.body_stmts.push_back(
            "float " + tmp + " = (c_row < " + m_expr + " && c_col < " + n_expr +
            ") ? " + emit_memref_to_f32_read(pname, dt, idx_e) + " : 0.0f;");
        val_expr[cur] = tmp;
      }
      continue;
    }
    if (mlir::isa<arith::ExtFOp, arith::TruncFOp, thl::SplatOp,
                  thl::ExpandDimsOp, thl::BroadcastOp>(op) &&
        op->getNumOperands() > 0) {
      auto it = val_expr.find(op->getOperand(0));
      val_expr[cur] = (it != val_expr.end()) ? it->second : "0.0f";
      continue;
    }

    auto get_op = [&](unsigned idx) -> std::string {
      if (idx >= op->getNumOperands())
        return "0.0f";
      auto it = val_expr.find(op->getOperand(idx));
      return (it != val_expr.end()) ? it->second : "0.0f";
    };

    std::string rhs;
    if (mlir::isa<arith::AddFOp>(op)) {
      only_scalar_mul = false;
      rhs = "(" + get_op(0) + " + " + get_op(1) + ")";
    } else if (mlir::isa<arith::SubFOp>(op)) {
      only_scalar_mul = false;
      rhs = "(" + get_op(0) + " - " + get_op(1) + ")";
    } else if (mlir::isa<arith::MulFOp>(op)) {
      rhs = "(" + get_op(0) + " * " + get_op(1) + ")";
    } else if (mlir::isa<arith::DivFOp>(op)) {
      only_scalar_mul = false;
      rhs = "(" + get_op(0) + " / " + get_op(1) + ")";
    } else if (mlir::isa<arith::NegFOp>(op)) {
      only_scalar_mul = false;
      rhs = "(-" + get_op(0) + ")";
    } else if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
      only_scalar_mul = false;
      rhs = "fmaxf(" + get_op(0) + ", " + get_op(1) + ")";
    } else if (mlir::isa<arith::MinimumFOp, arith::MinNumFOp>(op)) {
      only_scalar_mul = false;
      rhs = "fminf(" + get_op(0) + ", " + get_op(1) + ")";
    } else if (mlir::isa<math::ExpOp>(op)) {
      only_scalar_mul = false;
      rhs = "expf(" + get_op(0) + ")";
    } else if (mlir::isa<math::Exp2Op>(op)) {
      only_scalar_mul = false;
      rhs = "exp2f(" + get_op(0) + ")";
    } else if (mlir::isa<math::LogOp>(op)) {
      only_scalar_mul = false;
      rhs = "logf(" + get_op(0) + ")";
    } else if (mlir::isa<math::Log1pOp>(op)) {
      only_scalar_mul = false;
      rhs = "log1pf(" + get_op(0) + ")";
    } else if (mlir::isa<math::TanhOp>(op)) {
      only_scalar_mul = false;
      rhs = "tanhf(" + get_op(0) + ")";
    } else if (mlir::isa<math::ErfOp>(op)) {
      only_scalar_mul = false;
      rhs = "erff(" + get_op(0) + ")";
    } else if (mlir::isa<math::SqrtOp>(op)) {
      only_scalar_mul = false;
      rhs = "sqrtf(" + get_op(0) + ")";
    } else if (mlir::isa<math::RsqrtOp>(op)) {
      only_scalar_mul = false;
      rhs = "rsqrtf(" + get_op(0) + ")";
    } else if (mlir::isa<math::AbsFOp>(op)) {
      only_scalar_mul = false;
      rhs = "fabsf(" + get_op(0) + ")";
    } else if (mlir::isa<math::PowFOp>(op)) {
      only_scalar_mul = false;
      rhs = "powf(" + get_op(0) + ", " + get_op(1) + ")";
    } else if (auto cmp = mlir::dyn_cast<arith::CmpFOp>(op)) {
      only_scalar_mul = false;
      const char *cop = "==";
      switch (cmp.getPredicate()) {
      case arith::CmpFPredicate::OGT:
      case arith::CmpFPredicate::UGT: cop = ">"; break;
      case arith::CmpFPredicate::OGE:
      case arith::CmpFPredicate::UGE: cop = ">="; break;
      case arith::CmpFPredicate::OLT:
      case arith::CmpFPredicate::ULT: cop = "<"; break;
      case arith::CmpFPredicate::OLE:
      case arith::CmpFPredicate::ULE: cop = "<="; break;
      case arith::CmpFPredicate::ONE:
      case arith::CmpFPredicate::UNE: cop = "!="; break;
      default: cop = "=="; break;
      }
      std::string bv = "_eb" + std::to_string(tmp_idx++);
      plan.body_stmts.push_back("bool " + bv + " = (" + get_op(0) + " " + cop +
                                " " + get_op(1) + ");");
      val_expr[cur] = bv;
      continue;
    } else if (mlir::isa<arith::SelectOp>(op)) {
      only_scalar_mul = false;
      rhs = "(" + get_op(0) + " ? " + get_op(1) + " : " + get_op(2) + ")";
    } else {
      only_scalar_mul = false;
      rhs = get_op(0);
    }

    if (cur == root) {
      plan.body_stmts.push_back("v = " + rhs + ";");
      val_expr[cur] = "v";
    } else {
      std::string tv = "_ev" + std::to_string(tmp_idx++);
      plan.body_stmts.push_back("float " + tv + " = " + rhs + ";");
      val_expr[cur] = tv;
    }
  }

  if (only_scalar_mul && scalar_var_names.size() == 2) {
    plan.is_pure_scale_ab = true;
    plan.scale_ab_expr =
        "(" + scalar_var_names[0] + " * " + scalar_var_names[1] + ")";
  } else if (only_scalar_mul && scalar_var_names.size() == 1) {
    plan.is_pure_scale_ab = true;
    plan.scale_ab_expr = scalar_var_names[0];
  }
  return plan;
}

// ---------------------------------------------------------------------------
// 3. Common Helpers for HIP Kernel Emission
// ---------------------------------------------------------------------------

void emit_fp8_helpers(std::ostringstream &os, ScalarDType out_dt) {
  const bool out_fp8 = (out_dt == ScalarDType::FP8E4M3);
  const bool out_bf16 = (out_dt == ScalarDType::BF16);
  os << "using i64x2 = long __attribute__((ext_vector_type(2)));\n"
     << "__device__ __forceinline__ float tenon_fp8_fnuz_to_f32(uint8_t b) {\n"
     << "  return __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(b), 0);\n"
     << "}\n"
     << "__device__ __forceinline__ int tenon_fp8_swz128(int row, int col_b) {\n"
     << "  return row * 128 + ((col_b ^ (row & 7)) << 4);\n"
     << "}\n"
     << "__device__ __forceinline__ void tenon_fp8_store_coal("
     << "f32x4 v, float sc, " << (out_fp8 ? "uint8_t" : "uint16_t")
     << "* __restrict__ C, int row, int row_lim, int col0, int stride, int N) {\n"
     << "  if (row >= row_lim) return;\n"
     << "  if (col0 + 3 < N) {\n";
  if (out_fp8) {
    os << "    float x0 = fminf(fmaxf(v[0] * sc, -240.0f), 240.0f), x1 = fminf(fmaxf(v[1] * sc, -240.0f), 240.0f);\n"
       << "    float x2 = fminf(fmaxf(v[2] * sc, -240.0f), 240.0f), x3 = fminf(fmaxf(v[3] * sc, -240.0f), 240.0f);\n"
       << "    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
       << "    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
       << "    *reinterpret_cast<uint32_t*>(&C[int64_t(row) * stride + col0]) = lo | (hi << 16);\n"
       << "  } else {\n"
       << "    float x0 = fminf(fmaxf(v[0] * sc, -240.0f), 240.0f), x1 = fminf(fmaxf(v[1] * sc, -240.0f), 240.0f);\n"
       << "    float x2 = fminf(fmaxf(v[2] * sc, -240.0f), 240.0f), x3 = fminf(fmaxf(v[3] * sc, -240.0f), 240.0f);\n"
       << "    uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0, false)) & 0xFFFFu;\n"
       << "    uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, 0, false)) & 0xFFFFu;\n"
       << "    uint8_t bs[4] = {uint8_t(lo), uint8_t(lo >> 8), uint8_t(hi), uint8_t(hi >> 8)};\n"
       << "    for (int k = 0; k < 4; ++k) if (col0 + k < N) C[int64_t(row) * stride + col0 + k] = bs[k];\n";
  } else {
    auto conv_i = [&](int idx) -> std::string {
      std::string expr = "v[" + std::to_string(idx) + "] * sc";
      return out_bf16
          ? ("f32_to_bf16(" + expr + ")")
          : ("([](float x){ _Float16 h = _Float16(x); return *reinterpret_cast<const uint16_t*>(&h); }(" +
             expr + "))");
    };
    os << "    uint16_t h0 = " << conv_i(0) << ", h1 = " << conv_i(1)
       << ", h2 = " << conv_i(2) << ", h3 = " << conv_i(3) << ";\n"
       << "    *reinterpret_cast<uint2*>(&C[int64_t(row) * stride + col0]) = "
          "uint2{uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16)};\n"
       << "  } else {\n"
       << "    for (int k = 0; k < 4; ++k) if (col0 + k < N) {\n"
       << "      float xv = v[k] * sc;\n"
       << "      C[int64_t(row) * stride + col0 + k] = "
       << (out_bf16
               ? "f32_to_bf16(xv)"
               : "([](float x){ _Float16 h = _Float16(x); return *reinterpret_cast<const uint16_t*>(&h); }(xv))")
       << ";\n    }\n";
  }
  os << "  }\n}\n";
}

void emit_atomic_add_c(std::ostringstream &os, bool is_bf16,
                       const std::string &ctype) {
  os << "__device__ __forceinline__ void atomic_add_c(" << ctype
     << "* addr, float val) {\n"
     << "  uintptr_t uaddr = reinterpret_cast<uintptr_t>(addr);\n"
     << "  unsigned int* base = reinterpret_cast<unsigned int*>(uaddr & ~uintptr_t(3));\n"
     << "  bool hi = (uaddr & 2u) != 0;\n"
     << "  unsigned int old_w = *base, assumed;\n"
     << "  do {\n"
     << "    assumed = old_w;\n"
     << "    uint16_t h0 = uint16_t(hi ? (assumed >> 16) : (assumed & 0xffffu));\n";
  if (is_bf16) {
    os << "    uint16_t h1 = f32_to_bf16(bf16_to_f32(h0) + val);\n";
  } else {
    os << "    _Float16 f0 = *reinterpret_cast<const _Float16*>(&h0);\n"
       << "    _Float16 f1 = _Float16(float(f0) + val);\n"
       << "    uint16_t h1 = *reinterpret_cast<const uint16_t*>(&f1);\n";
  }
  os << "    unsigned int next_w = hi ? ((assumed & 0x0000ffffu) | (uint32_t(h1) << 16))\n"
     << "                             : ((assumed & 0xffff0000u) | uint32_t(h1));\n"
     << "    old_w = atomicCAS(base, assumed, next_w);\n"
     << "  } while (old_w != assumed);\n"
     << "}\n\n";
}

struct TiedWindowSpec {
  int64_t tm = 8, tn = 7, a_steps = 8, b_steps = 7, rps = 32, raw_aux = 1;
  bool is_fp8 = false, is_bf16 = true;
  const char *kt_var = "k_total";
  const char *swz_fn = "tenon_kp2_lds_off";
  const char *store_fn = "store_lds";
  const char *c_lane_var = "lc0";
};

void emit_cdna3_tied_agpr_window(std::ostringstream &os,
                                 const TiedWindowSpec &sp) {
  const int64_t mf = sp.tm * sp.tn;
  const int64_t tot = 4 * mf;
  const int64_t n_dsr = sp.tm + sp.tn;
  const int64_t n_mid = sp.a_steps + sp.b_steps;
  const int64_t t_b1 = (mf <= 16)
      ? mf
      : std::min<int64_t>(2 * mf - 8, std::max<int64_t>(n_dsr * 2 + 6, tot / 6));
  const int64_t t_p3 = (mf <= 16)
      ? mf
      : std::min<int64_t>(2 * mf - 8, std::max<int64_t>(n_dsr * 3 + 8, tot / 4));
  const int64_t wg_gap = (mf >= 48) ? 2 : 1;
  const int64_t t_b2 = tot - t_p3;
  const int64_t mid_win = t_b2 - t_b1;
  const int64_t drain_b1 = std::min<int64_t>(6, std::max<int64_t>(2, t_b1 / 5));
  const int64_t drain_b2 = std::min<int64_t>(8, std::max<int64_t>(4, mid_win / 8));
  const int64_t drain_p3 = std::min<int64_t>(8, std::max<int64_t>(2, t_p3 / 5));
  const int64_t wg_span = std::max<int64_t>(n_mid * (wg_gap + 1), mid_win - drain_b2);
  const int64_t r1_span = std::max<int64_t>(n_dsr, t_b1 - drain_b1);
  const int64_t r0_span = std::max<int64_t>(n_dsr, t_p3 - drain_p3);

  std::vector<std::vector<int64_t>> w_at(tot), g_at(tot), r1_at(tot), r0_at(tot);
  for (int64_t i = 0; i < n_mid; ++i) {
    int64_t wm_i = std::min<int64_t>(t_b2 - 1, t_b1 + (i * wg_span) / n_mid);
    int64_t gm_i = std::min<int64_t>(t_b2 - 1, wm_i + wg_gap);
    w_at[wm_i].push_back(i);
    g_at[gm_i].push_back(i);
  }
  for (int64_t i = 0; i < n_dsr; ++i) {
    r1_at[std::min<int64_t>(t_b1 - 1, (i * r1_span) / n_dsr)].push_back(i);
    r0_at[std::min<int64_t>(tot - 1, t_b2 + (i * r0_span) / n_dsr)].push_back(i);
  }

  const char *mfma_asm = sp.is_fp8
      ? "v_mfma_f32_16x16x32_fp8_fp8"
      : (sp.is_bf16 ? "v_mfma_f32_16x16x16bf16_1k" : "v_mfma_f32_16x16x16f16");
  const std::string v8_t = sp.is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = sp.is_bf16 ? "i16x4" : "f16x4";

  os << "    i32x4 da0[" << sp.tm << "], da1[" << sp.tm << "], db0[" << sp.tn
     << "], db1[" << sp.tn << "];\n";
  if (sp.is_fp8) {
    os << "    auto mfma_glob = [&](int gm) __attribute__((always_inline)) {\n"
       << "      const i32x4* da = (gm < " << (2 * mf) << ") ? da0 : da1;\n"
       << "      const i32x4* db = (gm < " << (2 * mf) << ") ? db0 : db1;\n"
       << "      int loc = (gm < " << (2 * mf) << ") ? gm : (gm - " << (2 * mf) << ");\n"
       << "      int h = (loc >= " << mf << ") ? 1 : 0;\n"
       << "      int rem = loc - h * " << mf << ";\n"
       << "      int mi = rem / " << sp.tn << ", ni = rem - mi * " << sp.tn << ";\n"
       << "      i64x2 av = __builtin_bit_cast(i64x2, da[mi]);\n"
       << "      i64x2 bv = __builtin_bit_cast(i64x2, db[ni]);\n"
       << "      asm volatile(\"" << mfma_asm << " %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(h ? bv[1] : bv[0]), \"v\"(h ? av[1] : av[0]));\n"
       << "    };\n";
  } else {
    os << "    auto mfma_glob = [&](int gm) __attribute__((always_inline)) {\n"
       << "      const i32x4* da = (gm < " << (2 * mf) << ") ? da0 : da1;\n"
       << "      const i32x4* db = (gm < " << (2 * mf) << ") ? db0 : db1;\n"
       << "      int loc = (gm < " << (2 * mf) << ") ? gm : (gm - " << (2 * mf) << ");\n"
       << "      int h = (loc >= " << mf << ") ? 1 : 0;\n"
       << "      int rem = loc - h * " << mf << ";\n"
       << "      int mi = rem / " << sp.tn << ", ni = rem - mi * " << sp.tn << ";\n"
       << "      " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
       << "      " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
       << "      " << v4_t << " a_v = h ? " << v4_t << "{av[4], av[5], av[6], av[7]} : " << v4_t << "{av[0], av[1], av[2], av[3]};\n"
       << "      " << v4_t << " b_v = h ? " << v4_t << "{bv[4], bv[5], bv[6], bv[7]} : " << v4_t << "{bv[0], bv[1], bv[2], bv[3]};\n"
       << "      asm volatile(\"" << mfma_asm << " %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(b_v), \"v\"(a_v));\n"
       << "    };\n";
  }
  os << "    auto rd_one = [&](int idx, int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + " << sp.c_lane_var << ";\n"
     << "      if (idx < " << sp.tm << ") da[idx] = *reinterpret_cast<const i32x4*>(&lds_a[" << sp.swz_fn << "(wm * " << (sp.tm * 16) << " + idx * 16 + lmn, c)]);\n"
     << "      else { int ni = idx - " << sp.tm << "; db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[" << sp.swz_fn << "(wn * " << (sp.tn * 16) << " + ni * 16 + lmn, c)]); }\n"
     << "    };\n"
     << "    auto st_one = [&](int idx) __attribute__((always_inline)) {\n"
     << "      if (idx < " << sp.a_steps << ") *reinterpret_cast<i32x4*>(&lds_a[" << sp.swz_fn << "(ld_r0 + idx * " << sp.rps << ", ld_c)]) = ra[idx];\n"
     << "      else { int bi = idx - " << sp.a_steps << "; *reinterpret_cast<i32x4*>(&lds_b[" << sp.swz_fn << "(ld_r0 + bi * " << sp.rps << ", ld_c)]) = rb[bi]; }\n"
     << "    };\n"
     << "    auto ld_one = [&](int idx, int32_t soff0) __attribute__((always_inline)) {\n"
     << "      if (idx < " << sp.a_steps << ") ra[idx] = tenon_raw_buf_load(rsrc_a, a_voff0, soff0 + idx * s_step, " << sp.raw_aux << ");\n"
     << "      else { int bi = idx - " << sp.a_steps << "; rb[bi] = tenon_raw_buf_load(rsrc_b, b_voff0, soff0 + bi * s_step, " << sp.raw_aux << "); }\n"
     << "    };\n"
     << "    load_g(k_stag); " << sp.store_fn << "(); __syncthreads();\n"
     << "    rd_half(0, da0, db0); load_g(k_stag + 1);\n"
     << "    int k_idx = 0;\n"
     << "    for (; k_idx < " << sp.kt_var << " - 2; ++k_idx) {\n"
     << "      int kr = k_stag + k_idx + 2; if (kr >= " << sp.kt_var << ") kr -= " << sp.kt_var << ";\n"
     << "      int32_t soff0 = kr * 128;\n";
  for (int64_t m = 0; m < tot; ++m) {
    if (m == t_b1 || m == t_b2)
      os << "      __syncthreads();\n";
    for (int64_t idx : r1_at[m])
      os << "      rd_one(" << idx << ", 1, da1, db1);\n";
    for (int64_t idx : w_at[m])
      os << "      st_one(" << idx << ");\n";
    for (int64_t idx : g_at[m])
      os << "      ld_one(" << idx << ", soff0);\n";
    for (int64_t idx : r0_at[m])
      os << "      rd_one(" << idx << ", 0, da0, db0);\n";
    os << "      mfma_glob(" << m << ");\n";
  }
  os << "    }\n"
     << "    for (; k_idx < " << sp.kt_var << " - 1; ++k_idx) {\n"
     << "      rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0); __syncthreads(); " << sp.store_fn << "();\n"
     << "      if (k_idx + 2 < " << sp.kt_var << ") load_g(k_stag + k_idx + 2);\n"
     << "      __syncthreads(); rd_half(0, da0, db0); mfma_h0(da1, db1); mfma_h1(da1, db1);\n"
     << "    }\n"
     << "    rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0); mfma_h0(da1, db1); mfma_h1(da1, db1);\n"
     << "    __builtin_amdgcn_sched_barrier(0); asm volatile(\"s_nop 6\" ::: \"memory\"); __builtin_amdgcn_sched_barrier(0);\n";
}

void emit_ssa_epi_block(std::ostringstream &os, const SsaEpiloguePlan &epi,
                        const std::string &indent) {
  for (const std::string &st : epi.body_stmts)
    os << indent << st << "\n";
}

// ---------------------------------------------------------------------------
// 4. Structured Variant Emitters (FP8, CDNA3-Wide, KP2-XOR8, General LDS-MFMA)
// ---------------------------------------------------------------------------

struct GemmLowerCtx {
  func::FuncOp entry;
  const AmdTargetSpec &spec;
  const CompileOptions &opts;
  AmdModuleIR mod;
  std::string variant;
  std::string pA, pB, pC;
  std::string sM, sN, sK;
  std::string sam, sak, sbk, sbn, scm, scn;
  bool is_fp8 = false;
  bool is_bf16 = false;
  ScalarDType out_dt = ScalarDType::F16;
  int64_t group_m = 8;
  bool xcd_remap = true;
  std::string lds_swizzle = "xor8";
  bool use_stagger_k = false;
  SsaEpiloguePlan epi;
};

TranslateResult emit_fp8_gfx942_structured(const GemmLowerCtx &ctx) {
  const auto &sc = ctx.mod.schedule;
  const int64_t bm = sc.bm, bn = sc.bn, wm_n = sc.waves_m, wn_n = sc.waves_n;
  const int64_t block_x = wm_n * wn_n * 64;
  const int64_t tm = (bm / wm_n) / 16, tn = (bn / wn_n) / 16;
  const int64_t rps = block_x / 8, a_steps = bm / rps, b_steps = bn / rps;
  const int64_t min_occ = ((bm + bn) * 128 <= ctx.spec.occupancy_cliff_bytes) ? 2 : 1;
  const bool use_lds_epi =
      (bm == 128 && bn == 128 && ctx.out_dt == ScalarDType::BF16 &&
       (!ctx.epi.has_epilogue || ctx.epi.is_pure_scale_ab));
  const int64_t raw_aux = opt_i64_val(ctx.opts, "aux", 1);
  const int64_t out_elem_bytes = (ctx.out_dt == ScalarDType::FP8E4M3) ? 1 : 2;
  const std::string out_ct = hip_scalar_ctype(ctx.out_dt);

  std::ostringstream os;
  os << hip_kernel_preamble(ctx.mod, ctx.spec);
  emit_fp8_helpers(os, ctx.out_dt);
  os << "extern \"C\" __global__ __launch_bounds__(" << block_x << ", "
     << min_occ << ") void " << ctx.mod.kernel_name << "("
     << hip_param_decl(ctx.mod) << ") {\n"
     << "  constexpr int BM = " << bm << ", BN = " << bn << ", BK = 128;\n"
     << "  constexpr int WM_N = " << wm_n << ", WN_N = " << wn_n
     << ", TM = " << tm << ", TN = " << tn << ";\n"
     << "  constexpr int RPS = " << rps << ", A_STEPS = " << a_steps
     << ", B_STEPS = " << b_steps << ";\n"
     << "  __shared__ alignas(16) uint8_t lds_a[BM * 128];\n"
     << "  __shared__ alignas(16) uint8_t lds_b[BN * 128];\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid / WN_N, wn = wid % WN_N;\n"
     << "  const int M_v = " << ctx.sM << ", N_v = " << ctx.sN
     << ", K_v = " << ctx.sK << ";\n"
     << "  const int num_pid_m = (M_v + BM - 1) / BM, num_pid_n = (N_v + BN - 1) / BN;\n"
     << "  const int total_tiles = num_pid_m * num_pid_n;\n"
     << "  const int raw_pid = (gridDim.y > 1) ? (int(blockIdx.x) * int(gridDim.y) + int(blockIdx.y)) : int(blockIdx.x);\n"
     << "  const int pid = "
     << (ctx.xcd_remap ? "tenon_xcd_remap(raw_pid, total_tiles)" : "raw_pid")
     << ";\n"
     << "  if (pid >= total_tiles || K_v <= 0) return;\n"
     << "  int pid_m, pid_n;\n"
     << "  if (num_pid_n <= 4) { pid_m = pid / num_pid_n; pid_n = pid - pid_m * num_pid_n; }\n"
     << "  else {\n"
     << "    constexpr int GROUP_M = " << ctx.group_m << ";\n"
     << "    const int gid = pid / (GROUP_M * num_pid_n), fm = gid * GROUP_M;\n"
     << "    const int rem = pid - gid * GROUP_M * num_pid_n;\n"
     << "    const int gsm = (num_pid_m - fm < GROUP_M) ? (num_pid_m - fm) : GROUP_M;\n"
     << "    pid_m = fm + (rem % gsm); pid_n = rem / gsm;\n"
     << "  }\n"
     << "  const int bm = pid_m * BM, bn = pid_n * BN;\n";
  for (const std::string &sp : ctx.epi.scalar_preloads)
    os << "  " << sp << "\n";
  os << "  float sc_ab = "
     << (ctx.epi.is_pure_scale_ab ? ctx.epi.scale_ab_expr : "1.0f") << ";\n"
     << "  const int lmn = lane & 15, grp4 = lane >> 4;\n"
     << "  const bool fast_fp8 = (K_v >= 256) && ((K_v & 127) == 0) && ((N_v & 3) == 0)"
     << " && (((reinterpret_cast<uintptr_t>(" << ctx.pA << ") | reinterpret_cast<uintptr_t>(" << ctx.pB << ")) & 15) == 0)"
     << " && ((reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 7) == 0)"
     << (use_lds_epi ? (" && ((N_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(" + ctx.pC + ") & 15) == 0)") : "")
     << " && (int64_t(M_v + BM) * K_v < (1LL << 31)) && (int64_t(N_v + BN) * K_v < (1LL << 31))"
     << " && (int64_t(M_v) * N_v * " << out_elem_bytes << " < (1LL << 31));\n"
     << "  if (fast_fp8) {\n"
     << "    f32x4 acc[TM][TN];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3, num_kt = K_v >> 7;\n"
     << "    const int k_stag = "
     << (ctx.use_stagger_k ? "((num_kt > 1 && !(M_v <= 4096 && N_v <= 4096)) ? (((raw_pid & 7) * 8) % num_kt) : 0)" : "0")
     << ";\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(" << ctx.pA << ", static_cast<uint32_t>(int64_t(M_v) * K_v));\n"
     << "    const u32x4 rsrc_b = tenon_make_rsrc(" << ctx.pB << ", static_cast<uint32_t>(int64_t(N_v) * K_v));\n"
     << "    const int32_t a_voff0 = (bm + ld_r0) * K_v + (ld_c << 4);\n"
     << "    const int32_t b_voff0 = (bn + ld_r0) * K_v + (ld_c << 4);\n"
     << "    const int32_t s_step = RPS * K_v;\n"
     << "    i32x4 ra[A_STEPS], rb[B_STEPS];\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int kr = (kt >= num_kt) ? (kt - num_kt) : kt;\n"
     << "      int32_t soff0 = kr * 128;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < A_STEPS; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, a_voff0, soff0 + i * s_step, " << raw_aux << ");\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < B_STEPS; ++i) rb[i] = tenon_raw_buf_load(rsrc_b, b_voff0, soff0 + i * s_step, " << raw_aux << ");\n"
     << "    };\n"
     << "    auto store_l = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < A_STEPS; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_fp8_swz128(ld_r0 + i * RPS, ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < B_STEPS; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_fp8_swz128(ld_r0 + i * RPS, ld_c)]) = rb[i];\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + grp4;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_fp8_swz128(wm * (TM * 16) + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < TN; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_fp8_swz128(wn * (TN * 16) + ni * 16 + lmn, c)]);\n"
     << "    };\n"
     << "    auto mfma_h0 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a0 = av[0];\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < TN; ++ni) { i64x2 bv = __builtin_bit_cast(i64x2, db[ni]); asm volatile(\"v_mfma_f32_16x16x32_fp8_fp8 %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(bv[0]), \"v\"(a0)); }\n"
     << "      }\n"
     << "    };\n"
     << "    auto mfma_h1 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < TM; ++mi) {\n"
     << "        i64x2 av = __builtin_bit_cast(i64x2, da[mi]); long a1 = av[1];\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < TN; ++ni) { i64x2 bv = __builtin_bit_cast(i64x2, db[ni]); asm volatile(\"v_mfma_f32_16x16x32_fp8_fp8 %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(bv[1]), \"v\"(a1)); }\n"
     << "      }\n"
     << "    };\n";
  TiedWindowSpec lsp;
  lsp.tm = tm; lsp.tn = tn; lsp.a_steps = a_steps; lsp.b_steps = b_steps;
  lsp.rps = rps; lsp.raw_aux = raw_aux; lsp.is_fp8 = true;
  lsp.is_bf16 = (ctx.out_dt == ScalarDType::BF16);
  lsp.kt_var = "num_kt"; lsp.swz_fn = "tenon_fp8_swz128";
  lsp.store_fn = "store_l"; lsp.c_lane_var = "grp4";
  emit_cdna3_tied_agpr_window(os, lsp);

  if (use_lds_epi) {
    os << "    const u32x4 rsrc_c = tenon_make_rsrc(" << ctx.pC << ", static_cast<uint32_t>(int64_t(M_v) * N_v * 2));\n"
       << "    __syncthreads();\n"
       << "    uint16_t* lh = reinterpret_cast<uint16_t*>((wm == 0) ? lds_a : lds_b);\n"
       << "    #pragma unroll\n"
       << "    for (int mi = 0; mi < 4; ++mi) {\n"
       << "      int rl = mi * 16 + lmn;\n"
       << "      #pragma unroll\n"
       << "      for (int ni = 0; ni < 4; ++ni) {\n"
       << "        int cl = wn * 64 + ni * 16 + grp4 * 4;\n"
       << "        uint2 pv{uint32_t(f32_to_bf16(acc[mi][ni][0] * sc_ab)) | (uint32_t(f32_to_bf16(acc[mi][ni][1] * sc_ab)) << 16),\n"
       << "                 uint32_t(f32_to_bf16(acc[mi][ni][2] * sc_ab)) | (uint32_t(f32_to_bf16(acc[mi][ni][3] * sc_ab)) << 16)};\n"
       << "        *reinterpret_cast<int64_t*>(&lh[rl * 128 + (cl ^ ((rl & 7) << 3))]) = __builtin_bit_cast(int64_t, pv);\n"
       << "      }\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "    int tr = tid >> 4, tc = (tid & 15) * 8, gcol = bn + tc;\n"
       << "    uint16_t* la16 = reinterpret_cast<uint16_t*>(lds_a);\n"
       << "    uint16_t* lb16 = reinterpret_cast<uint16_t*>(lds_b);\n"
       << "    bool cok = (gcol + 7 < N_v);\n"
       << "    #pragma unroll\n"
       << "    for (int s = 0; s < 4; ++s) {\n"
       << "      int rl = tr + s * 16, sw = tc ^ ((rl & 7) << 3), gr0 = bm + rl, gr1 = gr0 + 64;\n"
       << "      tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&la16[rl * 128 + sw]), rsrc_c, (cok && gr0 < M_v) ? ((int64_t(gr0) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
       << "      tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lb16[rl * 128 + sw]), rsrc_c, (cok && gr1 < M_v) ? ((int64_t(gr1) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
       << "    }\n";
  } else if (ctx.out_dt == ScalarDType::BF16 &&
             (!ctx.epi.has_epilogue || ctx.epi.is_pure_scale_ab)) {
    os << "    const u32x4 rsrc_c = tenon_make_rsrc(" << ctx.pC << ", static_cast<uint32_t>(int64_t(M_v) * N_v * 2));\n"
       << "    #pragma unroll\n"
       << "    for (int mi = 0; mi < TM; ++mi) {\n"
       << "      int r = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
       << "      if (r < M_v) {\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni) {\n"
       << "          int col = bn + wn * (TN * 16) + ni * 16 + grp4 * 4;\n"
       << "          uint2 pv{uint32_t(f32_to_bf16(acc[mi][ni][0] * sc_ab)) | (uint32_t(f32_to_bf16(acc[mi][ni][1] * sc_ab)) << 16),\n"
       << "                   uint32_t(f32_to_bf16(acc[mi][ni][2] * sc_ab)) | (uint32_t(f32_to_bf16(acc[mi][ni][3] * sc_ab)) << 16)};\n"
       << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(&pv), rsrc_c, (col + 3 < N_v) ? ((int64_t(r) * N_v + col) * 2) : int32_t(0x80000000), 0, 2);\n"
       << "        }\n"
       << "      }\n"
       << "    }\n";
  } else if (!ctx.epi.has_epilogue || ctx.epi.is_pure_scale_ab) {
    os << "    #pragma unroll\n"
       << "    for (int i = 0; i < TM; ++i)\n"
       << "      #pragma unroll\n"
       << "      for (int j = 0; j < TN; ++j)\n"
       << "        tenon_fp8_store_coal(acc[i][j], sc_ab, reinterpret_cast<"
       << ((ctx.out_dt == ScalarDType::FP8E4M3) ? "uint8_t" : "uint16_t")
       << "*>(" << ctx.pC << "), bm + wm * (TM * 16) + i * 16 + lmn, M_v, bn + wn * (TN * 16) + j * 16 + grp4 * 4, N_v, N_v);\n";
  } else {
    os << "    for (int mi = 0; mi < TM; ++mi) {\n"
       << "      int c_row = bm + wm * (TM * 16) + mi * 16 + lmn;\n"
       << "      if (c_row < M_v) {\n"
       << "        for (int ni = 0; ni < TN; ++ni) {\n"
       << "          int c_col0 = bn + wn * (TN * 16) + ni * 16 + grp4 * 4;\n"
       << "          for (int k = 0; k < 4; ++k) {\n"
       << "            int c_col = c_col0 + k;\n"
       << "            if (c_col < N_v) {\n"
       << "              float v = acc[mi][ni][k];\n";
    emit_ssa_epi_block(os, ctx.epi, "              ");
    os << "              " << ctx.pC << "[int64_t(c_row) * N_v + c_col] = "
       << (ctx.out_dt == ScalarDType::BF16 ? "f32_to_bf16(v)" : (out_ct + "(v)"))
       << ";\n            }\n          }\n        }\n      }\n    }\n";
  }
  os << "    return;\n  }\n";

  // Low-register fallback for odd N, short/unaligned K, or unaligned ptrs
  os << "  for (int i = 0; i < TM; ++i) {\n"
     << "    for (int j = 0; j < TN; ++j) {\n"
     << "      int c_row = bm + wm * (TM * 16) + i * 16 + lmn;\n"
     << "      int c_col0 = bn + wn * (TN * 16) + j * 16 + grp4 * 4;\n"
     << "      if (c_row < M_v) {\n"
     << "        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
     << "        for (int kk = 0; kk < K_v; ++kk) {\n"
     << "          float av = tenon_fp8_fnuz_to_f32(" << ctx.pA << "[int64_t(c_row) * K_v + kk]);\n"
     << "          if (c_col0 + 0 < N_v) s0 += av * tenon_fp8_fnuz_to_f32(" << ctx.pB << "[int64_t(c_col0 + 0) * K_v + kk]);\n"
     << "          if (c_col0 + 1 < N_v) s1 += av * tenon_fp8_fnuz_to_f32(" << ctx.pB << "[int64_t(c_col0 + 1) * K_v + kk]);\n"
     << "          if (c_col0 + 2 < N_v) s2 += av * tenon_fp8_fnuz_to_f32(" << ctx.pB << "[int64_t(c_col0 + 2) * K_v + kk]);\n"
     << "          if (c_col0 + 3 < N_v) s3 += av * tenon_fp8_fnuz_to_f32(" << ctx.pB << "[int64_t(c_col0 + 3) * K_v + kk]);\n"
     << "        }\n"
     << "        float sv[4] = {s0, s1, s2, s3};\n"
     << "        for (int k = 0; k < 4; ++k) if (c_col0 + k < N_v) {\n"
     << "          int c_col = c_col0 + k;\n"
     << "          float v = sv[k];\n";
  if (ctx.epi.has_epilogue)
    emit_ssa_epi_block(os, ctx.epi, "          ");
  if (ctx.out_dt == ScalarDType::FP8E4M3) {
    os << "          float xc = fminf(fmaxf(v, -240.0f), 240.0f);\n"
       << "          uint32_t pk = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(xc, xc, 0, false));\n"
       << "          " << ctx.pC << "[int64_t(c_row) * N_v + c_col] = uint8_t(pk & 0xFFu);\n";
  } else {
    os << "          " << ctx.pC << "[int64_t(c_row) * N_v + c_col] = "
       << (ctx.out_dt == ScalarDType::BF16 ? "f32_to_bf16(v)" : (out_ct + "(v)"))
       << ";\n";
  }
  os << "        }\n      }\n    }\n  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_fp8_mfma_16x16x32_kp2";
  tr.launch_spec = build_launch_spec(ctx.mod, ctx.spec, tr.backend_path);
  return tr;
}

TranslateResult emit_cdna3_wide_structured(const GemmLowerCtx &ctx) {
  const auto &sc = ctx.mod.schedule;
  const bool is_bf16 = ctx.is_bf16;
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const char *mfma_asm =
      is_bf16 ? "v_mfma_f32_16x16x16bf16_1k" : "v_mfma_f32_16x16x16f16";

  const int64_t bm = sc.bm, bn = sc.bn;
  const int64_t wm_cnt = sc.waves_m, wn_cnt = sc.waves_n;
  const int64_t threads = wm_cnt * wn_cnt * 64;
  const int64_t tm = (bm / wm_cnt) / 16, tn = (bn / wn_cnt) / 16;
  const int64_t rps = threads / 8, it_a = bm / rps, it_b = bn / rps;
  const int64_t min_occ =
      ((bm + bn) * 64 * 2 <= ctx.spec.occupancy_cliff_bytes) ? 2 : 1;
  const int64_t raw_aux =
      opt_i64_val(ctx.opts, "aux", ctx.use_stagger_k ? 0 : 1);

  std::ostringstream os;
  os << hip_kernel_preamble(ctx.mod, ctx.spec);
  os << "extern \"C\" __global__ __launch_bounds__(" << threads << ", "
     << min_occ << ") void " << ctx.mod.kernel_name << "("
     << hip_param_decl(ctx.mod) << ") {\n"
     << "  constexpr int BM = " << bm << ", BN = " << bn << ", BK = 64;\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[BM * BK];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_b[BN * BK];\n"
     << "  const int64_t M_v = " << ctx.sM << ", N_v = " << ctx.sN
     << ", K_v = " << ctx.sK << ";\n"
     << "  const int64_t sam_v = " << ctx.sam << ", sak_v = " << ctx.sak
     << ", sbk_v = " << ctx.sbk << ", sbn_v = " << ctx.sbn
     << ", scm_v = " << ctx.scm << ", scn_v = " << ctx.scn << ";\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid / " << wn_cnt << ", wn = wid % " << wn_cnt << ";\n"
     << "  const int num_pid_m = (M_v + BM - 1) / BM, num_pid_n = (N_v + BN - 1) / BN;\n"
     << "  const int raw_pid = (gridDim.y > 1) ? (int(blockIdx.x) * int(gridDim.y) + int(blockIdx.y)) : int(blockIdx.x);\n"
     << "  const int pid = "
     << (ctx.xcd_remap ? "tenon_xcd_remap(raw_pid, num_pid_m * num_pid_n)"
                       : "raw_pid")
     << ";\n"
     << "  constexpr int GROUP_M = " << ctx.group_m << ";\n"
     << "  const int num_pid_in_group = GROUP_M * num_pid_n, group_id = pid / num_pid_in_group, first_pid_m = group_id * GROUP_M;\n"
     << "  const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);\n"
     << "  const int pid_m = first_pid_m + (pid % group_size_m), pid_n = (pid % num_pid_in_group) / group_size_m;\n"
     << "  if (pid_m >= num_pid_m || pid_n >= num_pid_n || K_v <= 0) return;\n"
     << "  const int bm_base = pid_m * BM, bn_base = pid_n * BN;\n"
     << "  const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "  const bool fast_wide = (sak_v == 1 && sbk_v == 1 && sam_v == K_v && sbn_v == K_v && scm_v == N_v && scn_v == 1 && K_v >= 128 && (K_v & 63) == 0 && (N_v & 3) == 0"
     << " && ((reinterpret_cast<uintptr_t>(" << ctx.pA << ") | reinterpret_cast<uintptr_t>(" << ctx.pB << ")) & 15) == 0"
     << " && (reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 7) == 0"
     << " && (int64_t(M_v + " << bm << ") * K_v * 2 < (1LL << 31)) && (int64_t(N_v + " << bn << ") * K_v * 2 < (1LL << 31)) && (int64_t(M_v) * N_v * 2 < (1LL << 31)));\n"
     << "  if (fast_wide) {\n"
     << "    f32x4 acc[" << tm << "][" << tn << "];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < " << tm << "; ++i) for (int j = 0; j < " << tn << "; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "    const int ld_c = tid & 7, ld_r0 = tid >> 3, k_total = int(K_v / 64);\n"
     << "    const int k_stag = " << (ctx.use_stagger_k ? "((pid_n & 31) * 2) % k_total" : "0") << ";\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(" << ctx.pA << ", static_cast<uint32_t>(int64_t(M_v) * K_v * 2));\n"
     << "    const u32x4 rsrc_b = tenon_make_rsrc(" << ctx.pB << ", static_cast<uint32_t>(int64_t(N_v) * K_v * 2));\n"
     << "    const int32_t a_voff0 = ((bm_base + ld_r0) * int(K_v) + ld_c * 8) * 2;\n"
     << "    const int32_t b_voff0 = ((bn_base + ld_r0) * int(K_v) + ld_c * 8) * 2;\n"
     << "    const int32_t s_step = " << rps << " * int(K_v) * 2;\n"
     << "    i32x4 ra[" << it_a << "], rb[" << it_b << "];\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int kr = kt; if (kr >= k_total) kr -= k_total;\n"
     << "      int32_t soff0 = kr * 128;\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_a << "; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, a_voff0, soff0 + i * s_step, " << raw_aux << ");\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_b << "; ++i) rb[i] = tenon_raw_buf_load(rsrc_b, b_voff0, soff0 + i * s_step, " << raw_aux << ");\n"
     << "    };\n"
     << "    auto store_lds = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_a << "; ++i) *reinterpret_cast<i32x4*>(&lds_a[tenon_kp2_lds_off(ld_r0 + i * " << rps << ", ld_c)]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_b << "; ++i) *reinterpret_cast<i32x4*>(&lds_b[tenon_kp2_lds_off(ld_r0 + i * " << rps << ", ld_c)]) = rb[i];\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << tm << "; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[tenon_kp2_lds_off(wm * " << (tm * 16) << " + mi * 16 + lmn, c)]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < " << tn << "; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[tenon_kp2_lds_off(wn * " << (tn * 16) << " + ni * 16 + lmn, c)]);\n"
     << "    };\n"
     << "    auto mfma_h0 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << tm << "; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a0 = {av[0], av[1], av[2], av[3]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < " << tn << "; ++ni) {\n"
     << "          " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
     << "          " << v4_t << " b0 = {bv[0], bv[1], bv[2], bv[3]};\n"
     << "          asm volatile(\"" << mfma_asm << " %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(b0), \"v\"(a0));\n"
     << "        }\n"
     << "      }\n"
     << "    };\n"
     << "    auto mfma_h1 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << tm << "; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]);\n"
     << "        " << v4_t << " a1 = {av[4], av[5], av[6], av[7]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < " << tn << "; ++ni) {\n"
     << "          " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]);\n"
     << "          " << v4_t << " b1 = {bv[4], bv[5], bv[6], bv[7]};\n"
     << "          asm volatile(\"" << mfma_asm << " %0, %1, %2, %0\" : \"+a\"(acc[mi][ni]) : \"v\"(b1), \"v\"(a1));\n"
     << "        }\n"
     << "      }\n"
     << "    };\n";
  TiedWindowSpec lsp;
  lsp.tm = tm; lsp.tn = tn; lsp.a_steps = it_a; lsp.b_steps = it_b;
  lsp.rps = rps; lsp.raw_aux = raw_aux; lsp.is_fp8 = false; lsp.is_bf16 = is_bf16;
  lsp.kt_var = "k_total"; lsp.swz_fn = "tenon_kp2_lds_off";
  lsp.store_fn = "store_lds"; lsp.c_lane_var = "lc0";
  emit_cdna3_tied_agpr_window(os, lsp);

  os << "    const u32x4 rsrc_c = tenon_make_rsrc(" << ctx.pC << ", static_cast<uint32_t>(int64_t(M_v) * N_v * 2));\n";
  if (wm_cnt == 2 && wn_cnt == 2 && (bm % 32) == 0 && (bn % 8) == 0 &&
      (32 * (bn + 8) <= std::min(bm, bn) * 64) &&
      opt_i64_val(ctx.opts, "skip_lds_epilogue", 0) == 0) {
    if (bm == 128 && bn == 128) {
      os << "    if (((N_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 15) == 0)) {\n"
         << "      __syncthreads();\n"
         << "      " << ctype << "* lh = (wm == 0) ? lds_a : lds_b;\n"
         << "      #pragma unroll\n"
         << "      for (int mi = 0; mi < 4; ++mi) {\n"
         << "        int rl = mi * 16 + lmn;\n"
         << "        #pragma unroll\n"
         << "        for (int ni = 0; ni < 4; ++ni) {\n"
         << "          int cl = wn * 64 + ni * 16 + lc0 * 4;\n"
         << (is_bf16
             ? "          uint2 pv{tenon_pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]), tenon_pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3])};\n          *reinterpret_cast<int64_t*>(&lh[rl * 128 + (cl ^ ((rl & 7) << 3))]) = __builtin_bit_cast(int64_t, pv);\n"
             : "          f16x4 ov{_Float16(acc[mi][ni][0]), _Float16(acc[mi][ni][1]), _Float16(acc[mi][ni][2]), _Float16(acc[mi][ni][3])};\n          *reinterpret_cast<int64_t*>(&lh[rl * 128 + (cl ^ ((rl & 7) << 3))]) = __builtin_bit_cast(int64_t, ov);\n")
         << "        }\n"
         << "      }\n"
         << "      __syncthreads();\n"
         << "      int tr = tid >> 4, tc = (tid & 15) * 8, gcol = bn_base + tc;\n"
         << "      bool cok = (gcol + 7 < N_v);\n"
         << "      #pragma unroll\n"
         << "      for (int s = 0; s < 4; ++s) {\n"
         << "        int rl = tr + s * 16, sw = tc ^ ((rl & 7) << 3), gr0 = bm_base + rl, gr1 = gr0 + 64;\n"
         << "        tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_a[rl * 128 + sw]), rsrc_c, (cok && gr0 < M_v) ? ((int64_t(gr0) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "        tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_b[rl * 128 + sw]), rsrc_c, (cok && gr1 < M_v) ? ((int64_t(gr1) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "      }\n"
         << "      return;\n"
         << "    }\n";
    } else {
      const int64_t n_vecs = bn / 8;
      const int64_t lds_ep_ld = bn + 8;
      const int64_t mi_per_strip = 2;
      const int64_t n_strips = tm / mi_per_strip;
      const int64_t wn_cols = tn * 16;
      os << "    if (((N_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 15) == 0)) {\n"
         << "      " << ctype << "* lh = (wm == 0) ? lds_a : lds_b;\n"
         << "      constexpr int LDS_EP_LD = " << lds_ep_ld << ", N_VECS = " << n_vecs << ", TOT_V = 32 * N_VECS;\n"
         << "      #pragma unroll\n"
         << "      for (int st = 0; st < " << n_strips << "; ++st) {\n"
         << "        __syncthreads();\n"
         << "        #pragma unroll\n"
         << "        for (int mi_s = 0; mi_s < 2; ++mi_s) {\n"
         << "          int mi = st * 2 + mi_s, rl = mi_s * 16 + lmn;\n"
         << "          #pragma unroll\n"
         << "          for (int ni = 0; ni < " << tn << "; ++ni) {\n"
         << "            int cl = wn * " << wn_cols << " + ni * 16 + lc0 * 4;\n"
         << (is_bf16
             ? "            uint2 pv{tenon_pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]), tenon_pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3])};\n            *reinterpret_cast<int64_t*>(&lh[rl * LDS_EP_LD + cl]) = __builtin_bit_cast(int64_t, pv);\n"
             : "            f16x4 ov{_Float16(acc[mi][ni][0]), _Float16(acc[mi][ni][1]), _Float16(acc[mi][ni][2]), _Float16(acc[mi][ni][3])};\n            *reinterpret_cast<int64_t*>(&lh[rl * LDS_EP_LD + cl]) = __builtin_bit_cast(int64_t, ov);\n")
         << "          }\n"
         << "        }\n"
         << "        __syncthreads();\n"
         << "        for (int e_i = tid; e_i < TOT_V; e_i += 256) {\n"
         << "          int rl = e_i / N_VECS, tc = (e_i % N_VECS) * 8, gcol = bn_base + tc;\n"
         << "          int gr0 = bm_base + st * 32 + rl, gr1 = gr0 + " << (bm / 2) << ";\n"
         << "          bool cok = (gcol + 7 < N_v);\n"
         << "          tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_a[rl * LDS_EP_LD + tc]), rsrc_c, (cok && gr0 < M_v) ? ((int64_t(gr0) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "          tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_b[rl * LDS_EP_LD + tc]), rsrc_c, (cok && gr1 < M_v) ? ((int64_t(gr1) * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "        }\n"
         << "      }\n"
         << "      return;\n"
         << "    }\n";
    }
  }
  os << "    #pragma unroll\n"
     << "    for (int mi = 0; mi < " << tm << "; ++mi) {\n"
     << "      int c_row = bm_base + wm * " << (tm * 16) << " + mi * 16 + lmn;\n"
     << "      if (c_row < M_v) {\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < " << tn << "; ++ni) {\n"
     << "          int c_col = bn_base + wn * " << (tn * 16) << " + ni * 16 + lc0 * 4;\n"
     << (is_bf16
         ? "          uint2 pv{uint32_t(f32_to_bf16(acc[mi][ni][0])) | (uint32_t(f32_to_bf16(acc[mi][ni][1])) << 16), uint32_t(f32_to_bf16(acc[mi][ni][2])) | (uint32_t(f32_to_bf16(acc[mi][ni][3])) << 16)};\n          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(&pv), rsrc_c, (c_col + 3 < N_v) ? ((int64_t(c_row) * N_v + c_col) * 2) : int32_t(0x80000000), 0, 2);\n"
         : "          f16x4 ov{_Float16(acc[mi][ni][0]), _Float16(acc[mi][ni][1]), _Float16(acc[mi][ni][2]), _Float16(acc[mi][ni][3])};\n          tenon_raw_buf_store_x2(__builtin_bit_cast(int64_t, ov), rsrc_c, (c_col + 3 < N_v) ? ((int64_t(c_row) * N_v + c_col) * 2) : int32_t(0x80000000), 0, 2);\n")
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    return;\n  }\n";

  // Low-register fallback for odd N, short/unaligned K, or unaligned ptrs
  os << "  for (int mi = 0; mi < " << tm << "; ++mi) {\n"
     << "    for (int ni = 0; ni < " << tn << "; ++ni) {\n"
     << "      int c_row = bm_base + wm * " << (tm * 16) << " + mi * 16 + lmn;\n"
     << "      int c_col0 = bn_base + wn * " << (tn * 16) << " + ni * 16 + lc0 * 4;\n"
     << "      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
     << "      if (c_row < M_v) {\n"
     << "        for (int kk = 0; kk < K_v; ++kk) {\n"
     << "          float a_v = " << (is_bf16 ? ("bf16_to_f32(" + ctx.pA + "[int64_t(c_row) * sam_v + int64_t(kk) * sak_v])") : ("float(" + ctx.pA + "[int64_t(c_row) * sam_v + int64_t(kk) * sak_v])")) << ";\n"
     << "          if (c_col0 + 0 < N_v) s0 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 0) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 0) * sbn_v])")) << ";\n"
     << "          if (c_col0 + 1 < N_v) s1 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 1) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 1) * sbn_v])")) << ";\n"
     << "          if (c_col0 + 2 < N_v) s2 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 2) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 2) * sbn_v])")) << ";\n"
     << "          if (c_col0 + 3 < N_v) s3 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 3) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col0 + 3) * sbn_v])")) << ";\n"
     << "        }\n"
     << "        if (c_col0 + 0 < N_v) " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col0 + 0) * scn_v] = " << (is_bf16 ? "f32_to_bf16(s0)" : (ctype + "(s0)")) << ";\n"
     << "        if (c_col0 + 1 < N_v) " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col0 + 1) * scn_v] = " << (is_bf16 ? "f32_to_bf16(s1)" : (ctype + "(s1)")) << ";\n"
     << "        if (c_col0 + 2 < N_v) " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col0 + 2) * scn_v] = " << (is_bf16 ? "f32_to_bf16(s2)" : (ctype + "(s2)")) << ";\n"
     << "        if (c_col0 + 3 < N_v) " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col0 + 3) * scn_v] = " << (is_bf16 ? "f32_to_bf16(s3)" : (ctype + "(s3)")) << ";\n"
     << "      }\n"
     << "    }\n"
     << "  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_mfma_16x16x16_kp2_cdna3_wide";
  tr.launch_spec = build_launch_spec(ctx.mod, ctx.spec, tr.backend_path);
  return tr;
}

TranslateResult emit_kp2_buf_xor8_structured(const GemmLowerCtx &ctx) {
  const auto &sc = ctx.mod.schedule;
  const bool is_bf16 = ctx.is_bf16;
  const bool out_f32 = (ctx.out_dt == ScalarDType::F32);
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string v8_t = is_bf16 ? "i16x8" : "f16x8";
  const std::string v4_t = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
      : "__builtin_amdgcn_mfma_f32_16x16x16f16";

  const int64_t bm = (sc.bm == 64 && sc.bn == 64) ? 64 : 128;
  const int64_t bn = (sc.bm == 64 && sc.bn == 64) ? 64 : 128;
  const int64_t bk = (bm == 64 && sc.bk == 128) ? 128 : 64;
  const int64_t t_mn = bm / 32;
  const int64_t rps = (bk == 128) ? 16 : 32;
  const int64_t it_ab = (bm * bk) / 2048;
  const int64_t min_occ = (bm == 64 && bk == 64) ? 4 : 2;
  auto kp2_off = [&](const std::string &r_e, const std::string &c_e) {
    if (bk == 128)
      return "(" + r_e + ") * 128 + (((" + c_e + ") ^ ((" + r_e + ") & 7)) << 3)";
    return "tenon_kp2_lds_off(" + r_e + ", " + c_e + ")";
  };
  const int64_t def_aux =
      (ctx.spec.arch == AmdArch::Gfx942 && !ctx.use_stagger_k) ? 1 : 0;
  const int64_t raw_aux = opt_i64_val(ctx.opts, "aux", def_aux);

  std::ostringstream os;
  os << hip_kernel_preamble(ctx.mod, ctx.spec);
  os << "extern \"C\" __global__ __launch_bounds__(256, " << min_occ
     << ") void " << ctx.mod.kernel_name << "(" << hip_param_decl(ctx.mod)
     << ") {\n"
     << "  constexpr int BM = " << bm << ", BN = " << bn << ", BK = " << bk << ";\n"
     << "  __shared__ alignas(16) " << ctype << " lds_a[" << (bm * bk) << "];\n"
     << "  __shared__ alignas(16) " << ctype << " lds_b[" << (bn * bk) << "];\n"
     << "  const int64_t M_v = " << ctx.sM << ", N_v = " << ctx.sN
     << ", K_v = " << ctx.sK << ";\n"
     << "  const int64_t sam_v = " << ctx.sam << ", sak_v = " << ctx.sak
     << ", sbk_v = " << ctx.sbk << ", sbn_v = " << ctx.sbn
     << ", scm_v = " << ctx.scm << ", scn_v = " << ctx.scn << ";\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid >> 1, wn = wid & 1;\n"
     << "  const int num_pid_m = (M_v + BM - 1) / BM, num_pid_n = (N_v + BN - 1) / BN;\n"
     << "  const int raw_pid = (gridDim.y > 1) ? (int(blockIdx.x) * int(gridDim.y) + int(blockIdx.y)) : int(blockIdx.x);\n"
     << "  const int pid = "
     << (ctx.xcd_remap ? "tenon_xcd_remap(raw_pid, num_pid_m * num_pid_n)"
                       : "raw_pid")
     << ";\n"
     << "  constexpr int GROUP_M = " << ctx.group_m << ";\n"
     << "  const int num_pid_in_group = GROUP_M * num_pid_n, group_id = pid / num_pid_in_group, first_pid_m = group_id * GROUP_M;\n"
     << "  const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);\n"
     << "  const int pid_m = first_pid_m + (pid % group_size_m), pid_n = (pid % num_pid_in_group) / group_size_m;\n"
     << "  if (pid_m >= num_pid_m || pid_n >= num_pid_n || K_v <= 0) return;\n"
     << "  const int bm_base = pid_m * BM, bn_base = pid_n * BN;\n";
  for (const std::string &sp : ctx.epi.scalar_preloads)
    os << "  " << sp << "\n";
  os << "  const bool fast_kp2 = (sak_v == 1 && sbk_v == 1 && sam_v == K_v && sbn_v == K_v && "
     << (out_f32 ? "scm_v >= N_v" : "scm_v == N_v") << " && scn_v == 1 && K_v >= "
     << (bk * 2) << " && (K_v & " << (bk - 1) << ") == 0 && "
     << (out_f32 ? "true" : "(N_v & 3) == 0")
     << " && ((reinterpret_cast<uintptr_t>(" << ctx.pA << ") | reinterpret_cast<uintptr_t>(" << ctx.pB << ")) & 15) == 0"
     << " && (reinterpret_cast<uintptr_t>(" << ctx.pC << ") & " << (out_f32 ? "3" : "7") << ") == 0"
     << " && (int64_t(M_v + " << bm << ") * K_v * 2 < (1LL << 31)) && (int64_t(N_v + " << bn << ") * K_v * 2 < (1LL << 31))"
     << (out_f32 ? "" : " && (int64_t(M_v) * N_v * 2 < (1LL << 31))") << ");\n"
     << "  if (fast_kp2) {\n"
     << "    f32x4 acc[" << t_mn << "][" << t_mn << "];\n"
     << "    #pragma unroll\n"
     << "    for (int i = 0; i < " << t_mn << "; ++i) for (int j = 0; j < " << t_mn << "; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "    const int ld_c = tid & " << (bk / 8 - 1) << ", ld_r0 = tid >> " << (bk == 128 ? 4 : 3) << ";\n"
     << "    const u32x4 rsrc_a = tenon_make_rsrc(" << ctx.pA << ", static_cast<uint32_t>(int64_t(M_v) * K_v * 2));\n"
     << "    const u32x4 rsrc_b = tenon_make_rsrc(" << ctx.pB << ", static_cast<uint32_t>(int64_t(N_v) * K_v * 2));\n"
     << "    const int32_t a_voff0 = ((bm_base + ld_r0) * int(K_v) + ld_c * 8) * 2;\n"
     << "    const int32_t b_voff0 = ((bn_base + ld_r0) * int(K_v) + ld_c * 8) * 2;\n"
     << "    const int32_t step_v = " << rps << " * int(K_v) * 2;\n"
     << "    const int lmn = lane & 15, lc0 = lane >> 4;\n"
     << "    const int k_total = int(K_v / " << bk << ");\n"
     << "    const int k_stagger = " << (ctx.use_stagger_k ? "((pid_n & 31) * 2) % k_total" : "0") << ";\n"
     << "    i32x4 ra[" << it_ab << "], rb[" << it_ab << "], da0[" << t_mn << "], da1[" << t_mn << "], db0[" << t_mn << "], db1[" << t_mn << "];\n"
     << "    auto load_g = [&](int kt) __attribute__((always_inline)) {\n"
     << "      int kr = kt; if (kr >= k_total) kr -= k_total;\n"
     << "      int32_t soff = kr * " << (bk * 2) << ";\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_ab << "; ++i) ra[i] = tenon_raw_buf_load(rsrc_a, (bm_base + ld_r0 + i * " << rps << " < M_v) ? (a_voff0 + i * step_v) : int32_t(0x80000000), soff, " << raw_aux << ");\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_ab << "; ++i) rb[i] = tenon_raw_buf_load(rsrc_b, (bn_base + ld_r0 + i * " << rps << " < N_v) ? (b_voff0 + i * step_v) : int32_t(0x80000000), soff, " << raw_aux << ");\n"
     << "    };\n"
     << "    auto store_lds = [&]() __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_ab << "; ++i) *reinterpret_cast<i32x4*>(&lds_a[" << kp2_off("ld_r0 + i * " + std::to_string(rps), "ld_c") << "]) = ra[i];\n"
     << "      #pragma unroll\n"
     << "      for (int i = 0; i < " << it_ab << "; ++i) *reinterpret_cast<i32x4*>(&lds_b[" << kp2_off("ld_r0 + i * " + std::to_string(rps), "ld_c") << "]) = rb[i];\n"
     << "    };\n"
     << "    auto rd_half = [&](int half, i32x4* da, i32x4* db) __attribute__((always_inline)) {\n"
     << "      int c = half * 4 + lc0;\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << t_mn << "; ++mi) da[mi] = *reinterpret_cast<const i32x4*>(&lds_a[" << kp2_off("wm * " + std::to_string(t_mn * 16) + " + mi * 16 + lmn", "c") << "]);\n"
     << "      #pragma unroll\n"
     << "      for (int ni = 0; ni < " << t_mn << "; ++ni) db[ni] = *reinterpret_cast<const i32x4*>(&lds_b[" << kp2_off("wn * " + std::to_string(t_mn * 16) + " + ni * 16 + lmn", "c") << "]);\n"
     << "    };\n"
     << "    auto mfma_h0 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]); " << v4_t << " a0 = {av[0], av[1], av[2], av[3]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < " << t_mn << "; ++ni) { " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]); " << v4_t << " b0 = {bv[0], bv[1], bv[2], bv[3]}; acc[mi][ni] = " << mfma_fn << "(b0, a0, acc[mi][ni], 0, 0, 0); }\n"
     << "      }\n"
     << "    };\n"
     << "    auto mfma_h1 = [&](const i32x4* da, const i32x4* db) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
     << "        " << v8_t << " av = __builtin_bit_cast(" << v8_t << ", da[mi]); " << v4_t << " a1 = {av[4], av[5], av[6], av[7]};\n"
     << "        #pragma unroll\n"
     << "        for (int ni = 0; ni < " << t_mn << "; ++ni) { " << v8_t << " bv = __builtin_bit_cast(" << v8_t << ", db[ni]); " << v4_t << " b1 = {bv[4], bv[5], bv[6], bv[7]}; acc[mi][ni] = " << mfma_fn << "(b1, a1, acc[mi][ni], 0, 0, 0); }\n"
     << "      }\n"
     << "    };\n"
     << "    auto sched_bb1 = [&]() __attribute__((always_inline)) {\n      #pragma unroll\n      for (int i = 0; i < " << (2 * t_mn) << "; ++i) { __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, " << t_mn << ", 0); }\n    };\n"
     << "    auto sched_bb2 = [&]() __attribute__((always_inline)) {\n      #pragma unroll\n      for (int i = 0; i < " << (2 * it_ab) << "; ++i) { __builtin_amdgcn_sched_group_barrier(0x200, 1, 0); " << ((t_mn == 4) ? "__builtin_amdgcn_sched_group_barrier(0x008, 1, 0); " : "") << "__builtin_amdgcn_sched_group_barrier(0x020, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); }\n    };\n"
     << "    auto sched_bb3 = [&]() __attribute__((always_inline)) {\n      #pragma unroll\n      for (int i = 0; i < " << (2 * t_mn) << "; ++i) { __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); __builtin_amdgcn_sched_group_barrier(0x008, " << std::max<int64_t>(1, t_mn / 2) << ", 0); }\n    };\n"
     << "    load_g(k_stagger); store_lds(); __syncthreads();\n"
     << "    rd_half(0, da0, db0); load_g(k_stagger + 1);\n"
     << "    int k_idx = 0;\n";
  if (bk == 128) {
    os << "    for (; k_idx < k_total - 2; ++k_idx) {\n"
       << "      rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "      rd_half(2, da0, db0); mfma_h0(da1, db1); mfma_h1(da1, db1);\n"
       << "      rd_half(3, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0); sched_bb1();\n"
       << "      __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 2); mfma_h0(da1, db1);\n"
       << "      __syncthreads(); rd_half(0, da0, db0); mfma_h1(da1, db1);\n"
       << "    }\n"
       << "    rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    rd_half(2, da0, db0); mfma_h0(da1, db1); mfma_h1(da1, db1);\n"
       << "    rd_half(3, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    __syncthreads(); store_lds(); mfma_h0(da1, db1);\n"
       << "    __syncthreads(); rd_half(0, da0, db0); mfma_h1(da1, db1);\n"
       << "    rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    rd_half(2, da0, db0); mfma_h0(da1, db1); mfma_h1(da1, db1);\n"
       << "    rd_half(3, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    mfma_h0(da1, db1); mfma_h1(da1, db1);\n";
  } else {
    os << "    for (; k_idx < k_total - 2; ++k_idx) {\n"
       << "      rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0); sched_bb1();\n"
       << "      __syncthreads(); store_lds(); load_g(k_stagger + k_idx + 2); mfma_h0(da1, db1); sched_bb2();\n"
       << "      __syncthreads(); rd_half(0, da0, db0); mfma_h1(da1, db1); sched_bb3();\n"
       << "    }\n"
       << "    rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    __syncthreads(); store_lds(); mfma_h0(da1, db1);\n"
       << "    __syncthreads(); rd_half(0, da0, db0); mfma_h1(da1, db1);\n"
       << "    rd_half(1, da1, db1); mfma_h0(da0, db0); mfma_h1(da0, db0);\n"
       << "    mfma_h0(da1, db1); mfma_h1(da1, db1);\n";
  }

  const char *epi_unroll = "#pragma unroll";
  if (out_f32) {
    os << "    const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
       << "    " << epi_unroll << "\n"
       << "    for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
       << "      int c_row = bm_base + wm * " << (t_mn * 16) << " + mi * 16 + m_off;\n"
       << "      if (c_row < M_v) {\n"
       << "        " << epi_unroll << "\n"
       << "        for (int ni = 0; ni < " << t_mn << "; ++ni) {\n"
       << "          int c_col_base = bn_base + wn * " << (t_mn * 16) << " + ni * 16 + n_grp;\n"
       << "          float ov[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            float v = acc[mi][ni][i];\n";
    if (ctx.epi.has_epilogue) {
      os << "            int c_col = c_col_base + i;\n";
      emit_ssa_epi_block(os, ctx.epi, "            ");
    }
    os << "            ov[i] = v;\n"
       << "          }\n"
       << "          float* dst = reinterpret_cast<float*>(&" << ctx.pC << "[int64_t(c_row) * scm_v + c_col_base]);\n"
       << "          if (c_col_base + 3 < N_v && ((reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {\n"
       << "            *reinterpret_cast<f32x4*>(dst) = f32x4{ov[0], ov[1], ov[2], ov[3]};\n"
       << "          } else {\n"
       << "            for (int i = 0; i < 4; ++i) if (c_col_base + i < N_v) dst[i] = ov[i];\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "    return;\n"
       << "  }\n";
  } else {
    os << "    const u32x4 rsrc_c = tenon_make_rsrc(" << ctx.pC << ", static_cast<uint32_t>(int64_t(M_v) * N_v * 2));\n"
       << "    const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
       << "    if (((N_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 15) == 0)) {\n"
       << "      __syncthreads();\n"
       << "      " << ctype << "* lds_half = " << ((bm == 64) ? "lds_b" : "((wm == 0) ? lds_a : lds_b)") << ";\n"
       << "      " << epi_unroll << "\n"
       << "      for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
       << "        int r_l = " << ((bm == 64) ? "wm * 32 + " : "") << "mi * 16 + m_off;\n"
       << "        int c_row = bm_base + " << ((bm == 64) ? "" : "wm * 64 + ") << "r_l;\n"
       << "        " << epi_unroll << "\n"
       << "        for (int ni = 0; ni < " << t_mn << "; ++ni) {\n"
       << "          int col_l = wn * " << (t_mn * 16) << " + ni * 16 + n_grp;\n"
       << "          int c_col_base = bn_base + col_l;\n";
    if (is_bf16) {
      if (!ctx.epi.has_epilogue) {
        os << "          uint2 pv{tenon_pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]), tenon_pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3])};\n"
           << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * " << bn << " + (col_l ^ ((r_l & 7) << 3))]) = __builtin_bit_cast(int64_t, pv);\n";
      } else {
        os << "          float fv[4];\n"
           << "          #pragma unroll\n"
           << "          for (int i = 0; i < 4; ++i) {\n"
           << "            float v = acc[mi][ni][i];\n"
           << "            int c_col = c_col_base + i;\n";
        emit_ssa_epi_block(os, ctx.epi, "            ");
        os << "            fv[i] = v;\n"
           << "          }\n"
           << "          uint2 pv{tenon_pack_bf16x2(fv[0], fv[1]), tenon_pack_bf16x2(fv[2], fv[3])};\n"
           << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * " << bn << " + (col_l ^ ((r_l & 7) << 3))]) = __builtin_bit_cast(int64_t, pv);\n";
      }
    } else {
      os << "          f16x4 ov;\n"
         << "          #pragma unroll\n"
         << "          for (int i = 0; i < 4; ++i) {\n"
         << "            float v = acc[mi][ni][i];\n";
      if (ctx.epi.has_epilogue) {
        os << "            int c_col = c_col_base + i;\n";
        emit_ssa_epi_block(os, ctx.epi, "            ");
      }
      os << "            ov[i] = _Float16(v);\n"
         << "          }\n"
         << "          *reinterpret_cast<int64_t*>(&lds_half[r_l * " << bn << " + (col_l ^ ((r_l & 7) << 3))]) = __builtin_bit_cast(int64_t, ov);\n";
    }
    os << "        }\n      }\n      __syncthreads();\n";
    if (bm == 64) {
      os << "      const int tr = tid >> 3, tc = (tid & 7) * 8, gcol = bn_base + tc;\n"
         << "      const bool cok = (gcol + 7 < N_v);\n"
         << "      #pragma unroll\n"
         << "      for (int st = 0; st < 2; ++st) {\n"
         << "        int r_l = tr + st * 32, swz = tc ^ ((r_l & 7) << 3), gr0 = bm_base + r_l;\n"
         << "        i32x4 va = *reinterpret_cast<const i32x4*>(&lds_b[r_l * 64 + swz]);\n"
         << "        tenon_raw_buf_store_x4(va, rsrc_c, (cok && gr0 < M_v) ? ((gr0 * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "      }\n";
    } else {
      os << "      const int tr = tid >> 4, tc = (tid & 15) * 8, gcol = bn_base + tc;\n"
         << "      const bool cok = (gcol + 7 < N_v);\n"
         << "      #pragma unroll\n"
         << "      for (int st = 0; st < 4; ++st) {\n"
         << "        int r_l = tr + st * 16, swz = tc ^ ((r_l & 7) << 3), gr0 = bm_base + r_l, gr1 = gr0 + 64;\n"
         << "        tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_a[r_l * 128 + swz]), rsrc_c, (cok && gr0 < M_v) ? ((gr0 * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "        tenon_raw_buf_store_x4(*reinterpret_cast<const i32x4*>(&lds_b[r_l * 128 + swz]), rsrc_c, (cok && gr1 < M_v) ? ((gr1 * N_v + gcol) * 2) : int32_t(0x80000000), 0, 2);\n"
         << "      }\n";
    }
    os << "    } else {\n"
       << "      " << epi_unroll << "\n"
       << "      for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
       << "        int c_row = bm_base + wm * " << (t_mn * 16) << " + mi * 16 + m_off;\n"
       << "        int32_t row_off = (c_row < M_v) ? (c_row * int(N_v) * 2) : int32_t(0x80000000);\n"
       << "        " << epi_unroll << "\n"
       << "        for (int ni = 0; ni < " << t_mn << "; ++ni) {\n"
       << "          int c_col_base = bn_base + wn * " << (t_mn * 16) << " + ni * 16 + n_grp;\n"
       << "          int32_t voff = (c_col_base + 3 < N_v) ? (row_off + c_col_base * 2) : int32_t(0x80000000);\n";
    if (is_bf16) {
      os << "          uint16_t ov[4];\n"
         << "          for (int i = 0; i < 4; ++i) {\n"
         << "            float v = acc[mi][ni][i];\n";
      if (ctx.epi.has_epilogue) {
        os << "            int c_col = c_col_base + i;\n";
        emit_ssa_epi_block(os, ctx.epi, "            ");
      }
      os << "            ov[i] = f32_to_bf16(v);\n"
         << "          }\n"
         << "          tenon_raw_buf_store_x2(*reinterpret_cast<const int64_t*>(ov), rsrc_c, voff, 0, 2);\n";
    } else {
      os << "          f16x4 ov;\n"
         << "          for (int i = 0; i < 4; ++i) {\n"
         << "            float v = acc[mi][ni][i];\n";
      if (ctx.epi.has_epilogue) {
        os << "            int c_col = c_col_base + i;\n";
        emit_ssa_epi_block(os, ctx.epi, "            ");
      }
      os << "            ov[i] = _Float16(v);\n"
         << "          }\n"
         << "          tenon_raw_buf_store_x2(__builtin_bit_cast(int64_t, ov), rsrc_c, voff, 0, 2);\n";
    }
    os << "        }\n      }\n    }\n    return;\n  }\n";
  }

  // Low-register fallback for odd N, short/unaligned K, or unaligned ptrs
  os << "  const int m_off = lane & 15, n_grp = (lane >> 4) * 4;\n"
     << "  for (int mi = 0; mi < " << t_mn << "; ++mi) {\n"
     << "    for (int ni = 0; ni < " << t_mn << "; ++ni) {\n"
     << "      int c_row = bm_base + wm * " << (t_mn * 16) << " + mi * 16 + m_off;\n"
     << "      int c_col_b = bn_base + wn * " << (t_mn * 16) << " + ni * 16 + n_grp;\n"
     << "      if (c_row < M_v) {\n"
     << "        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
     << "        for (int kk = 0; kk < K_v; ++kk) {\n"
     << "          float a_v = " << (is_bf16 ? ("bf16_to_f32(" + ctx.pA + "[int64_t(c_row) * sam_v + int64_t(kk) * sak_v])") : ("float(" + ctx.pA + "[int64_t(c_row) * sam_v + int64_t(kk) * sak_v])")) << ";\n"
     << "          if (c_col_b + 0 < N_v) s0 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 0) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 0) * sbn_v])")) << ";\n"
     << "          if (c_col_b + 1 < N_v) s1 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 1) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 1) * sbn_v])")) << ";\n"
     << "          if (c_col_b + 2 < N_v) s2 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 2) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 2) * sbn_v])")) << ";\n"
     << "          if (c_col_b + 3 < N_v) s3 += a_v * " << (is_bf16 ? ("bf16_to_f32(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 3) * sbn_v])") : ("float(" + ctx.pB + "[int64_t(kk) * sbk_v + int64_t(c_col_b + 3) * sbn_v])")) << ";\n"
     << "        }\n"
     << "        float sv[4] = {s0, s1, s2, s3};\n"
     << "        for (int i = 0; i < 4; ++i) {\n"
     << "          int c_col = c_col_b + i;\n"
     << "          if (c_col < N_v) {\n"
     << "            float v = sv[i];\n";
  if (ctx.epi.has_epilogue)
    emit_ssa_epi_block(os, ctx.epi, "            ");
  os << "            " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col) * scn_v] = "
     << (out_f32 ? "v" : (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)"))) << ";\n"
     << "          }\n        }\n      }\n    }\n  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_mfma_16x16x16_kp2_buf_" + ctx.lds_swizzle;
  tr.launch_spec = build_launch_spec(ctx.mod, ctx.spec, tr.backend_path);
  return tr;
}

TranslateResult emit_general_mfma_structured(const GemmLowerCtx &ctx) {
  const auto &sc = ctx.mod.schedule;
  const bool is_bf16 = ctx.is_bf16;
  const bool out_f32 = (ctx.out_dt == ScalarDType::F32);
  const std::string ctype = is_bf16 ? "uint16_t" : "_Float16";
  const std::string in_vec = is_bf16 ? "i16x4" : "f16x4";
  const std::string mfma_fn = is_bf16
      ? "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
      : "__builtin_amdgcn_mfma_f32_16x16x16f16";
  const int64_t vec_l = sc.vec_load_elems;
  const std::string vreg_t =
      (vec_l == 8) ? "uint4" : ((vec_l == 4) ? "uint2" : ctype);
  const int swz_mode =
      (sc.swizzle_mode == "xor8_b128") ? 2 : ((sc.swizzle_mode == "xor8") ? 1 : 0);
  const int64_t tm = std::max<int64_t>(1, (sc.bm / sc.waves_m) / sc.mfma_m);
  const int64_t tn = std::max<int64_t>(1, (sc.bn / sc.waves_n) / sc.mfma_n);
  const int64_t tk = std::max<int64_t>(1, sc.bk / sc.mfma_k);

  std::ostringstream os;
  os << hip_kernel_preamble(ctx.mod, ctx.spec);
  if (sc.split_k > 1)
    emit_atomic_add_c(os, is_bf16, ctype);

  os << "extern \"C\" __global__ __launch_bounds__(" << sc.block_x << ") void "
     << ctx.mod.kernel_name << "(" << hip_param_decl(ctx.mod) << ") {\n"
     << "  constexpr int BM = " << sc.bm << ", BN = " << sc.bn << ", BK = " << sc.bk << ";\n"
     << "  constexpr int MFMA_M = " << sc.mfma_m << ", MFMA_N = " << sc.mfma_n << ", MFMA_K = " << sc.mfma_k << ";\n"
     << "  constexpr int STAGES = " << sc.stages << ";\n"
     << "  constexpr int WAVES_M = " << sc.waves_m << ", WAVES_N = " << sc.waves_n << ";\n"
     << "  constexpr int TM = " << tm << ", TN = " << tn << ", TK = " << tk << ";\n"
     << "  constexpr int LDS_LD = BK + " << sc.pad_elems << ";\n"
     << "  constexpr int VEC_L = " << vec_l << ";\n"
     << "  constexpr int A_ITERS = (BM * BK + " << sc.block_x << " * VEC_L - 1) / (" << sc.block_x << " * VEC_L);\n"
     << "  constexpr int B_ITERS = (BN * BK + " << sc.block_x << " * VEC_L - 1) / (" << sc.block_x << " * VEC_L);\n"
     << "  __shared__ " << ctype << " lds_A[STAGES][BM * LDS_LD];\n"
     << "  __shared__ " << ctype << " lds_B[STAGES][BN * LDS_LD];\n"
     << "  const int64_t M_v = " << ctx.sM << ", N_v = " << ctx.sN << ", K_v = " << ctx.sK << ";\n"
     << "  const int64_t sam_v = " << ctx.sam << ", sak_v = " << ctx.sak
     << ", sbk_v = " << ctx.sbk << ", sbn_v = " << ctx.sbn
     << ", scm_v = " << ctx.scm << ", scn_v = " << ctx.scn << ";\n"
     << "  const int tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;\n"
     << "  const int wm = wid / WAVES_N, wn = wid % WAVES_N;\n"
     << "  const int num_pid_m = (M_v + BM - 1) / BM, num_pid_n = (N_v + BN - 1) / BN;\n"
     << "  const int raw_pid = (gridDim.y > 1) ? (int(blockIdx.x) * int(gridDim.y) + int(blockIdx.y)) : int(blockIdx.x);\n"
     << "  const int pid = "
     << (ctx.xcd_remap ? "tenon_xcd_remap(raw_pid, num_pid_m * num_pid_n)"
                       : "raw_pid")
     << ";\n"
     << "  constexpr int GROUP_M = " << ctx.group_m << ";\n"
     << "  const int num_pid_in_group = GROUP_M * num_pid_n, group_id = pid / num_pid_in_group, first_pid_m = group_id * GROUP_M;\n"
     << "  const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);\n"
     << "  const int pid_m = first_pid_m + (pid % group_size_m), pid_n = (pid % num_pid_in_group) / group_size_m;\n"
     << "  if (pid_m >= num_pid_m || pid_n >= num_pid_n || K_v <= 0) return;\n"
     << "  const int m0 = pid_m * BM, n0 = pid_n * BN;\n";
  for (const std::string &sp : ctx.epi.scalar_preloads)
    os << "  " << sp << "\n";

  if (sc.split_k > 1) {
    os << "  const int k_per_split = (((K_v + " << sc.split_k << " - 1) / " << sc.split_k << ") + BK - 1) / BK * BK;\n"
       << "  const int k_beg = blockIdx.z * k_per_split, k_end = min(int(K_v), k_beg + k_per_split);\n"
       << "  if (k_beg >= k_end) return;\n";
  } else {
    os << "  const int k_beg = 0, k_end = int(K_v);\n";
  }

  os << "  f32x4 acc_g[TM][TN];\n"
     << "  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc_g[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     << "  auto lds_idx = [&](int r, int c) __attribute__((always_inline)) -> int {\n"
     << "    if constexpr (" << swz_mode << " == 2) return lds_swz_b128_idx(r, c, BK);\n"
     << "    else if constexpr (" << swz_mode << " == 1) return lds_swz_idx(r, c, BK);\n"
     << "    else return r * LDS_LD + c;\n"
     << "  };\n";

  auto emit_store_lds = [&](const char *fn, const char *lds_name,
                            const char *rows_m, const char *iters_m,
                            const char *ok_arr) {
    os << "  auto " << fn << " = [&](int stg, const " << vreg_t << " reg["
       << iters_m << "], const bool " << ok_arr << "[" << iters_m
       << "], bool mask_rows, int k_lim) __attribute__((always_inline)) {\n"
       << "    #pragma unroll\n"
       << "    for (int u = 0; u < " << iters_m << "; ++u) {\n"
       << "      int idx = tid * VEC_L + u * (" << sc.block_x << " * VEC_L);\n"
       << "      int r = idx / BK, c = idx % BK;\n"
       << "      bool ok = (!mask_rows || " << ok_arr << "[u]) && (k_lim == 0x7fffffff || c < k_lim);\n"
       << "      uint32_t m = ok ? 0xffffffffu : 0u;\n";
    if (vec_l == 8)
      os << "      uint4 rv{reg[u].x & m, reg[u].y & m, reg[u].z & m, reg[u].w & m};\n";
    else if (vec_l == 4)
      os << "      uint2 rv{reg[u].x & m, reg[u].y & m};\n";
    else
      os << "      " << ctype << " rv = ok ? reg[u] : " << ctype << "(0);\n";
    os << "      if (((" << rows_m << " * BK) % (" << sc.block_x << " * VEC_L) == 0) || (idx < " << rows_m << " * BK)) {\n";
    if (vec_l == 8) {
      if (swz_mode == 2) {
        os << "        *reinterpret_cast<uint4*>(&" << lds_name << "[stg][lds_idx(r, c)]) = rv;\n";
      } else {
        os << "        *reinterpret_cast<uint2*>(&" << lds_name << "[stg][lds_idx(r, c)]) = uint2{rv.x, rv.y};\n"
           << "        *reinterpret_cast<uint2*>(&" << lds_name << "[stg][lds_idx(r, c + 4)]) = uint2{rv.z, rv.w};\n";
      }
    } else if (vec_l == 4) {
      os << "        *reinterpret_cast<uint2*>(&" << lds_name << "[stg][lds_idx(r, c)]) = rv;\n";
    } else {
      os << "        " << lds_name << "[stg][lds_idx(r, c)] = rv;\n";
    }
    os << "      }\n    }\n  };\n";
  };
  emit_store_lds("store_a_lds", "lds_A", "BM", "A_ITERS", "rok");
  emit_store_lds("store_b_lds", "lds_B", "BN", "B_ITERS", "rok");

  os << "  const int lane_rc = lane & 15, lane_k = (lane >> 4) * 4;\n"
     << "  auto compute_kk = [&](int cur_stg, bool has_prefetch) __attribute__((always_inline)) {\n";
  if (sc.use_reg_double_buf) {
    os << "    " << in_vec << " fa[2][TM], fb[2][TN];\n"
       << "    auto load_frag = [&](int buf, int kk) __attribute__((always_inline)) {\n"
       << "      const int k_off = kk * MFMA_K + lane_k;\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi)\n"
       << "        fa[buf][mi] = *reinterpret_cast<const " << in_vec << "*>(&lds_A[cur_stg][lds_idx(wm * (TM * MFMA_M) + mi * MFMA_M + lane_rc, k_off)]);\n"
       << "      #pragma unroll\n"
       << "      for (int ni = 0; ni < TN; ++ni)\n"
       << "        fb[buf][ni] = *reinterpret_cast<const " << in_vec << "*>(&lds_B[cur_stg][lds_idx(wn * (TN * MFMA_N) + ni * MFMA_N + lane_rc, k_off)]);\n"
       << "    };\n"
       << "    load_frag(0, 0);\n"
       << "    #pragma unroll\n"
       << "    for (int kk = 0; kk < TK; ++kk) {\n"
       << "      const int cur = kk & 1;\n"
       << "      if (kk + 1 < TK) load_frag(cur ^ 1, kk + 1);\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi)\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni)\n"
       << "          acc_g[mi][ni] = " << mfma_fn << "(fa[cur][mi], fb[cur][ni], acc_g[mi][ni], 0, 0, 0);\n";
    if (sc.use_sched_barrier && sc.sched_rounds >= 4) {
      os << "      if (has_prefetch && kk == 0) __builtin_amdgcn_sched_group_barrier(0x0020, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);\n"
         << "      if (kk + 1 < TK) __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);\n"
         << "      if (has_prefetch) __builtin_amdgcn_sched_group_barrier(0x0020, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);\n"
         << "      if (kk + 1 < TK) __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);\n";
    } else if (sc.use_sched_barrier) {
      os << "      if (has_prefetch && kk == 0) __builtin_amdgcn_sched_group_barrier(0x0020, 1, 0);\n"
         << "      __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0);\n"
         << "      if (kk + 1 < TK) __builtin_amdgcn_sched_group_barrier(0x0100, 1, 0);\n"
         << "      if (has_prefetch) __builtin_amdgcn_sched_group_barrier(0x0020, 1, 0);\n";
    }
    os << "      (void)has_prefetch;\n    }\n";
  } else {
    os << "    (void)has_prefetch;\n"
       << "    #pragma unroll\n"
       << "    for (int kk = 0; kk < TK; ++kk) {\n"
       << "      " << in_vec << " fa[TM], fb[TN];\n"
       << "      const int k_off = kk * MFMA_K + lane_k;\n"
       << "      for (int mi = 0; mi < TM; ++mi)\n"
       << "        fa[mi] = *reinterpret_cast<const " << in_vec << "*>(&lds_A[cur_stg][lds_idx(wm * (TM * MFMA_M) + mi * MFMA_M + lane_rc, k_off)]);\n"
       << "      for (int ni = 0; ni < TN; ++ni)\n"
       << "        fb[ni] = *reinterpret_cast<const " << in_vec << "*>(&lds_B[cur_stg][lds_idx(wn * (TN * MFMA_N) + ni * MFMA_N + lane_rc, k_off)]);\n"
       << "      for (int mi = 0; mi < TM; ++mi)\n"
       << "        for (int ni = 0; ni < TN; ++ni)\n"
       << "          acc_g[mi][ni] = " << mfma_fn << "(fa[mi], fb[ni], acc_g[mi][ni], 0, 0, 0);\n"
       << "    }\n";
  }
  os << "  };\n";

  const int64_t align_mask = (vec_l == 8) ? 15 : ((vec_l == 4) ? 7 : 0);
  const int64_t k_mask = vec_l - 1;
  const int align_bytes = (vec_l == 8) ? 16 : ((vec_l == 4) ? 8 : 2);
  os << "  const bool fast_nt = ("
     << (sc.specialized_nt_k4 && vec_l >= 4 ? "true" : "false")
     << " && sak_v == 1 && sbk_v == 1 && (K_v & " << k_mask
     << ") == 0 && (sam_v & " << k_mask << ") == 0 && (sbn_v & " << k_mask
     << ") == 0 && ((reinterpret_cast<uintptr_t>(" << ctx.pA
     << ") | reinterpret_cast<uintptr_t>(" << ctx.pB << ")) & " << align_mask
     << ") == 0);\n"
     << "  if (fast_nt) {\n"
     << "    const bool full_mn = (m0 + BM <= M_v) && (n0 + BN <= N_v);\n"
     << "    const " << ctype << "* _t_ap[A_ITERS]; const " << ctype << "* _t_bp[B_ITERS];\n"
     << "    bool _t_arok[A_ITERS], _t_brok[B_ITERS];\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < A_ITERS; ++u) {\n"
     << "      int idx = tid * VEC_L + u * (" << sc.block_x << " * VEC_L), r = idx / BK, c = idx % BK, gr = m0 + r;\n"
     << "      _t_arok[u] = ((BM * BK) % (" << sc.block_x << " * VEC_L) == 0 || idx < BM * BK) && gr < M_v;\n"
     << "      _t_ap[u] = _t_arok[u] ? (" << ctx.pA << " + int64_t(gr) * sam_v + c) : " << ctx.pA << ";\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (int u = 0; u < B_ITERS; ++u) {\n"
     << "      int idx = tid * VEC_L + u * (" << sc.block_x << " * VEC_L), r = idx / BK, c = idx % BK, gn = n0 + r;\n"
     << "      _t_brok[u] = ((BN * BK) % (" << sc.block_x << " * VEC_L) == 0 || idx < BN * BK) && gn < N_v;\n"
     << "      _t_bp[u] = _t_brok[u] ? (" << ctx.pB << " + int64_t(gn) * sbn_v + c) : " << ctx.pB << ";\n"
     << "    }\n"
     << "    auto load_full = [&](int k_off, " << vreg_t << " a_reg[A_ITERS], " << vreg_t << " b_reg[B_ITERS]) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int u = 0; u < A_ITERS; ++u) a_reg[u] = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(_t_ap[u] + k_off, " << align_bytes << "));\n"
     << "      #pragma unroll\n"
     << "      for (int u = 0; u < B_ITERS; ++u) b_reg[u] = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(_t_bp[u] + k_off, " << align_bytes << "));\n"
     << "    };\n"
     << "    auto load_tail = [&](int k_off, " << vreg_t << " a_reg[A_ITERS], " << vreg_t << " b_reg[B_ITERS]) __attribute__((always_inline)) {\n"
     << "      #pragma unroll\n"
     << "      for (int u = 0; u < A_ITERS; ++u) {\n"
     << "        int c = (tid * VEC_L + u * (" << sc.block_x << " * VEC_L)) % BK;\n"
     << "        bool ok = _t_arok[u] && (k_off + c < k_end);\n"
     << "        a_reg[u] = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(ok ? (_t_ap[u] + k_off) : " << ctx.pA << ", " << align_bytes << "));\n"
     << "      }\n"
     << "      #pragma unroll\n"
     << "      for (int u = 0; u < B_ITERS; ++u) {\n"
     << "        int c = (tid * VEC_L + u * (" << sc.block_x << " * VEC_L)) % BK;\n"
     << "        bool ok = _t_brok[u] && (k_off + c < k_end);\n"
     << "        b_reg[u] = *reinterpret_cast<const " << vreg_t << "*>(__builtin_assume_aligned(ok ? (_t_bp[u] + k_off) : " << ctx.pB << ", " << align_bytes << "));\n"
     << "      }\n"
     << "    };\n"
     << "    " << vreg_t << " a_nxt[A_ITERS], b_nxt[B_ITERS];\n";

  auto emit_k_body = [&](bool mask_rows) {
    const char *mr = mask_rows ? "true" : "false";
    if (sc.use_pipeline) {
      os << "      const int k_span = k_end - k_beg, k_full_end = k_beg + (k_span / BK) * BK;\n"
         << "      if (k_beg < k_full_end) {\n"
         << "        load_full(k_beg, a_nxt, b_nxt);\n"
         << "        store_a_lds(0, a_nxt, _t_arok, " << mr << ", 0x7fffffff);\n"
         << "        store_b_lds(0, b_nxt, _t_brok, " << mr << ", 0x7fffffff);\n"
         << "      } else {\n"
         << "        load_tail(k_beg, a_nxt, b_nxt);\n"
         << "        store_a_lds(0, a_nxt, _t_arok, " << mr << ", k_span);\n"
         << "        store_b_lds(0, b_nxt, _t_brok, " << mr << ", k_span);\n"
         << "      }\n"
         << "      __syncthreads();\n"
         << "      int stg = 0;\n"
         << "      for (int k0 = k_beg; k0 + 2 * BK <= k_end; k0 += BK) {\n"
         << "        load_full(k0 + BK, a_nxt, b_nxt);\n"
         << "        compute_kk(stg, true);\n"
         << "        if constexpr (STAGES == 1) __syncthreads();\n"
         << "        int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
         << "        store_a_lds(nstg, a_nxt, _t_arok, " << mr << ", 0x7fffffff);\n"
         << "        store_b_lds(nstg, b_nxt, _t_brok, " << mr << ", 0x7fffffff);\n"
         << "        __syncthreads(); stg = nstg;\n"
         << "      }\n"
         << "      if (k_full_end > k_beg && k_full_end < k_end) {\n"
         << "        load_tail(k_full_end, a_nxt, b_nxt);\n"
         << "        compute_kk(stg, true);\n"
         << "        if constexpr (STAGES == 1) __syncthreads();\n"
         << "        int nstg = (STAGES > 1) ? (stg ^ 1) : 0;\n"
         << "        store_a_lds(nstg, a_nxt, _t_arok, " << mr << ", k_end - k_full_end);\n"
         << "        store_b_lds(nstg, b_nxt, _t_brok, " << mr << ", k_end - k_full_end);\n"
         << "        __syncthreads(); stg = nstg;\n"
         << "      }\n"
         << "      compute_kk(stg, false);\n";
    } else {
      os << "      for (int k0 = k_beg; k0 < k_end; k0 += BK) {\n"
         << "        int krem = k_end - k0;\n"
         << "        if (krem >= BK) {\n"
         << "          load_full(k0, a_nxt, b_nxt);\n"
         << "          store_a_lds(0, a_nxt, _t_arok, " << mr << ", 0x7fffffff);\n"
         << "          store_b_lds(0, b_nxt, _t_brok, " << mr << ", 0x7fffffff);\n"
         << "        } else {\n"
         << "          load_tail(k0, a_nxt, b_nxt);\n"
         << "          store_a_lds(0, a_nxt, _t_arok, " << mr << ", krem);\n"
         << "          store_b_lds(0, b_nxt, _t_brok, " << mr << ", krem);\n"
         << "        }\n"
         << "        __syncthreads(); compute_kk(0, false); __syncthreads();\n"
         << "      }\n";
    }
  };
  os << "    if (full_mn) {\n"; emit_k_body(false);
  os << "    } else {\n"; emit_k_body(true);
  os << "    }\n  } else {\n"
     << "    for (int k0 = k_beg; k0 < k_end; k0 += BK) {\n"
     << "      #pragma nounroll\n"
     << "      for (int idx = tid; idx < BM * BK; idx += " << sc.block_x << ") {\n"
     << "        int r = idx / BK, c = idx % BK, gr = m0 + r, gc = k0 + c;\n"
     << "        lds_A[0][lds_idx(r, c)] = (gr < M_v && gc < k_end) ? " << ctx.pA << "[int64_t(gr) * sam_v + int64_t(gc) * sak_v] : " << ctype << "(0);\n"
     << "      }\n"
     << "      #pragma nounroll\n"
     << "      for (int idx = tid; idx < BN * BK; idx += " << sc.block_x << ") {\n"
     << "        int r = idx / BK, c = idx % BK, gn = n0 + r, gk = k0 + c;\n"
     << "        lds_B[0][lds_idx(r, c)] = (gn < N_v && gk < k_end) ? " << ctx.pB << "[int64_t(gk) * sbk_v + int64_t(gn) * sbn_v] : " << ctype << "(0);\n"
     << "      }\n"
     << "      __syncthreads(); compute_kk(0, false); __syncthreads();\n"
     << "    }\n  }\n";

  // Epilogue & store
  os << "  {\n"
     << "    const int c_row_base = m0 + wm * (TM * MFMA_M) + (4 * (lane >> 4));\n"
     << "    const int c_col_base = n0 + wn * (TN * MFMA_N) + (lane & 15);\n";
  if (sc.split_k > 1) {
    os << "    for (int mi = 0; mi < TM; ++mi)\n"
       << "      for (int ni = 0; ni < TN; ++ni) {\n"
       << "        const int c_col = c_col_base + ni * MFMA_N;\n"
       << "        if (c_col < N_v) for (int i = 0; i < 4; ++i) {\n"
       << "          const int c_row = c_row_base + mi * MFMA_M + i;\n"
       << "          if (c_row < M_v) atomic_add_c(&" << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col) * scn_v], acc_g[mi][ni][i]);\n"
       << "        }\n      }\n";
  } else {
    os << "    const bool fast_c = (" << ((!out_f32 && sc.vec_store_elems >= 4) ? "true" : "false")
       << " && scn_v == 1 && (N_v & 3) == 0 && (scm_v & 3) == 0 && (reinterpret_cast<uintptr_t>(" << ctx.pC << ") & 7) == 0);\n"
       << "    if (fast_c) {\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) {\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni) {\n"
       << "          const int c_col = c_col_base + ni * MFMA_N, col4 = c_col & ~3;\n"
       << "          uint16_t h[4];\n"
       << "          #pragma unroll\n"
       << "          for (int i = 0; i < 4; ++i) {\n"
       << "            const int c_row = c_row_base + mi * MFMA_M + i;\n"
       << "            float v = acc_g[mi][ni][i];\n";
    if (ctx.epi.has_epilogue)
      emit_ssa_epi_block(os, ctx.epi, "            ");
    os << (is_bf16 ? "            h[i] = f32_to_bf16(v);\n"
                   : "            _Float16 fv = _Float16(v); h[i] = *reinterpret_cast<const uint16_t*>(&fv);\n")
       << "          }\n"
       << "          uint2 v2 = shfl_transpose_4x4_u16(h[0], h[1], h[2], h[3], lane);\n"
       << "          const int out_r = c_row_base + mi * MFMA_M + (lane & 3);\n"
       << "          if (out_r < M_v && col4 + 3 < N_v)\n"
       << "            *reinterpret_cast<uint2*>(&" << ctx.pC << "[int64_t(out_r) * scm_v + col4]) = v2;\n"
       << "        }\n      }\n    } else {\n"
       << "      #pragma unroll\n"
       << "      for (int mi = 0; mi < TM; ++mi) {\n"
       << "        #pragma unroll\n"
       << "        for (int ni = 0; ni < TN; ++ni) {\n"
       << "          const int c_col = c_col_base + ni * MFMA_N;\n"
       << "          if (c_col < N_v) {\n"
       << "            #pragma unroll\n"
       << "            for (int i = 0; i < 4; ++i) {\n"
       << "              const int c_row = c_row_base + mi * MFMA_M + i;\n"
       << "              if (c_row < M_v) {\n"
       << "                float v = acc_g[mi][ni][i];\n";
    if (ctx.epi.has_epilogue)
      emit_ssa_epi_block(os, ctx.epi, "                ");
    os << "                " << ctx.pC << "[int64_t(c_row) * scm_v + int64_t(c_col) * scn_v] = "
       << (out_f32 ? "v" : (is_bf16 ? "f32_to_bf16(v)" : (ctype + "(v)"))) << ";\n"
       << "              }\n            }\n          }\n        }\n      }\n    }\n";
  }
  os << "  }\n}\n";

  TranslateResult tr;
  tr.ok = true;
  tr.hip_source = os.str();
  tr.backend_path = "hip_mfma_" + std::to_string(sc.mfma_m) + "x" +
                    std::to_string(sc.mfma_n) + "x" + std::to_string(sc.mfma_k) +
                    "_" + sc.swizzle_mode;
  tr.launch_spec = build_launch_spec(ctx.mod, ctx.spec, tr.backend_path);
  return tr;
}

} // namespace

// ---------------------------------------------------------------------------
// 5. Public Entry Point Called by HipTilePipelineTranslator
// ---------------------------------------------------------------------------

std::optional<TranslateResult> try_emit_structured_gemm_func(
    mlir::func::FuncOp entry, const AmdTargetSpec &spec,
    const CompileOptions &opts) {
  auto xcd_attr = entry->getAttrOfType<DictionaryAttr>("amd.xcd_swizzle");
  auto reg_attr = entry->getAttrOfType<DictionaryAttr>("amd.mfma_reg_plan");
  auto kloop_attr = entry->getAttrOfType<DictionaryAttr>("amd.kloop_pipeline");
  if (!xcd_attr || !reg_attr || !kloop_attr)
    return std::nullopt;

  scf::ForOp k_loop;
  thl::DotOp dot;
  Operation *store_op = nullptr;
  entry.walk([&](Operation *op) {
    if (auto d = mlir::dyn_cast<thl::DotOp>(op))
      dot = d;
    else if (mlir::isa<thl::StoreOp, thl::AtomicAddOp>(op))
      store_op = op;
  });
  if (!dot || !store_op)
    return std::nullopt;
  k_loop = mlir::dyn_cast<scf::ForOp>(dot->getParentOp());
  if (!k_loop)
    return std::nullopt;

  int a_swaps = 0, b_swaps = 0;
  thl::LoadOp ld_a, ld_b;
  if (!peel_dot_op(dot.getLhs(), ld_a, a_swaps) ||
      !peel_dot_op(dot.getRhs(), ld_b, b_swaps))
    return std::nullopt;

  FuncArgMap am(entry);
  GemmLowerCtx ctx{entry, spec, opts, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, false, false, ScalarDType::F16, 8, true, "xor8", false, {}};
  ctx.mod.kernel_name = entry.getName().str();
  ctx.mod.op_kind = HighLevelOpKind::Gemm;
  ctx.mod.mlir_bridge_active = true;
  ctx.mod.params = am.params;

  ctx.variant = dict_str(reg_attr, "variant", "mfma_lds_general");
  std::string dt_s = dict_str(reg_attr, "dtype", "f16");
  ctx.is_fp8 = (dt_s == "fp8");
  ctx.is_bf16 = (dt_s == "bf16");
  ctx.group_m = std::max<int64_t>(1, dict_i64(xcd_attr, "group_m", 8));
  ctx.xcd_remap = dict_bool(xcd_attr, "xcd_remap", spec.xcd_count > 1);
  ctx.lds_swizzle = dict_str(xcd_attr, "lds_swizzle", "xor8");
  ctx.use_stagger_k = dict_bool(kloop_attr, "use_stagger_k", false);

  auto ptr_roles = kloop_attr.getAs<DictionaryAttr>("ptr_roles");
  int64_t a_idx = dict_i64(ptr_roles, "a", am.resolve_arg(ld_a.getBase()));
  int64_t b_idx = dict_i64(ptr_roles, "b", am.resolve_arg(ld_b.getBase()));
  Value st_base = isa<thl::StoreOp>(store_op)
                      ? cast<thl::StoreOp>(store_op).getBase()
                      : cast<thl::AtomicAddOp>(store_op).getBase();
  int64_t c_idx = dict_i64(ptr_roles, "c", am.resolve_arg(st_base));
  int64_t bias_idx = dict_i64(ptr_roles, "bias", -1);
  if (a_idx < 0 || b_idx < 0 || c_idx < 0)
    return std::nullopt;

  ctx.pA = am.name_of(a_idx);
  ctx.pB = am.name_of(b_idx);
  ctx.pC = am.name_of(c_idx);
  ctx.out_dt = am.params[c_idx].dtype;
  std::string bias_ptr_hint = (bias_idx >= 0) ? am.name_of(bias_idx) : "";

  const bool trans_a = dict_bool(kloop_attr, "trans_a", false);
  const bool trans_b = dict_bool(kloop_attr, "trans_b", false);

  // Extract strides structurally from LoadOp / StoreOp offset SSA trees
  if (trans_a) {
    ctx.sak = extract_stride_cpp(ld_a.getOffset(), 0, am);
    ctx.sam = extract_stride_cpp(ld_a.getOffset(), 1, am);
  } else {
    ctx.sam = extract_stride_cpp(ld_a.getOffset(), 0, am);
    ctx.sak = extract_stride_cpp(ld_a.getOffset(), 1, am);
  }
  if (b_swaps == 1) {
    ctx.sbn = extract_stride_cpp(ld_b.getOffset(), 0, am);
    ctx.sbk = extract_stride_cpp(ld_b.getOffset(), 1, am);
  } else if (trans_b) {
    ctx.sbk = extract_stride_cpp(ld_b.getOffset(), 0, am);
    ctx.sbn = extract_stride_cpp(ld_b.getOffset(), 1, am);
  } else {
    ctx.sbk = extract_stride_cpp(ld_b.getOffset(), 0, am);
    ctx.sbn = extract_stride_cpp(ld_b.getOffset(), 1, am);
  }
  Value st_off = isa<thl::StoreOp>(store_op)
                     ? cast<thl::StoreOp>(store_op).getOffset()
                     : cast<thl::AtomicAddOp>(store_op).getOffset();
  ctx.scm = extract_stride_cpp(st_off, 0, am);
  ctx.scn = extract_stride_cpp(st_off, 1, am);

  // Extract M, N, K structurally from K-loop bound, masks, constexprs, or scalar args
  ctx.sK = scalar_i64_expr_cpp(k_loop.getUpperBound(), am);
  ctx.sM = find_dim_from_mask(ld_a.getMask(), 0, am, k_loop.getInductionVar());
  if (ctx.sM.empty() && isa<thl::StoreOp>(store_op))
    ctx.sM = find_dim_from_mask(cast<thl::StoreOp>(store_op).getMask(), 0, am);
  ctx.sN = find_dim_from_mask(ld_b.getMask(), b_swaps == 1 ? 0 : 1, am,
                              k_loop.getInductionVar());
  if (ctx.sN.empty() && isa<thl::StoreOp>(store_op))
    ctx.sN = find_dim_from_mask(cast<thl::StoreOp>(store_op).getMask(), 1, am);

  auto ce = entry->getAttrOfType<DictionaryAttr>("tenon.constexprs");
  if (ctx.sM.empty() && ce) {
    if (auto ia = ce.getAs<IntegerAttr>("M"))
      ctx.sM = std::to_string(ia.getInt());
  }
  if (ctx.sN.empty() && ce) {
    if (auto ia = ce.getAs<IntegerAttr>("N"))
      ctx.sN = std::to_string(ia.getInt());
  }
  if (ctx.sK.empty() && ce) {
    if (auto ia = ce.getAs<IntegerAttr>("K"))
      ctx.sK = std::to_string(ia.getInt());
  }

  // Fallback for unmasked kernels (e.g. ALIGNED_MNK=1): match scalar integer args
  std::vector<std::string> int_args;
  for (const auto &p : am.params) {
    if (!p.is_pointer &&
        (p.dtype == ScalarDType::I32 || p.dtype == ScalarDType::I64 ||
         p.dtype == ScalarDType::U32)) {
      int_args.push_back(p.name);
    }
  }
  auto find_int_by_name = [&](std::initializer_list<const char *> cands) -> std::string {
    for (const char *c : cands) {
      for (const auto &s : int_args) {
        if (low_ascii(s) == c)
          return s;
      }
    }
    return "";
  };
  if (ctx.sM.empty())
    ctx.sM = find_int_by_name({"m", "m_size"});
  if (ctx.sN.empty())
    ctx.sN = find_int_by_name({"n", "n_size"});
  if (ctx.sK.empty())
    ctx.sK = find_int_by_name({"k", "k_size"});
  if (ctx.sM.empty() && !int_args.empty())
    ctx.sM = int_args[0];
  if (ctx.sN.empty() && int_args.size() > 1)
    ctx.sN = int_args[1];
  if (ctx.sK.empty() && int_args.size() > 2)
    ctx.sK = int_args[2];

  if (ctx.sam.empty()) ctx.sam = ctx.sK;
  if (ctx.sak.empty()) ctx.sak = "1";
  if (ctx.sbk.empty()) ctx.sbk = trans_b ? "1" : ctx.sN;
  if (ctx.sbn.empty()) ctx.sbn = trans_b ? ctx.sK : "1";
  if (ctx.scm.empty()) ctx.scm = ctx.sN;
  if (ctx.scn.empty()) ctx.scn = "1";

  // Populate AmdScheduleIR from pass-attached attributes
  auto &sc = ctx.mod.schedule;
  sc.arch = std::string(spec.arch_name);
  sc.op_kind = "gemm";
  sc.dtype = ctx.is_fp8 ? "fp8_f32" : (ctx.is_bf16 ? "bf16_f32" : "f16_f32");
  sc.bm = dict_i64(reg_attr, "bm", 128);
  sc.bn = dict_i64(reg_attr, "bn", 128);
  sc.bk = dict_i64(reg_attr, "bk", 64);
  sc.waves_m = dict_i64(reg_attr, "waves_m", 2);
  sc.waves_n = dict_i64(reg_attr, "waves_n", 2);
  sc.num_waves = sc.waves_m * sc.waves_n;
  sc.block_x = dict_i64(reg_attr, "block_x", sc.num_waves * spec.wave_size);
  sc.mfma_m = dict_i64(reg_attr, "mfma_m", 16);
  sc.mfma_n = dict_i64(reg_attr, "mfma_n", 16);
  sc.mfma_k = dict_i64(reg_attr, "mfma_k", ctx.is_fp8 ? 32 : 16);
  sc.lds_bytes = dict_i64(reg_attr, "lds_bytes", 16384);
  sc.within_occupancy_cliff = dict_bool(reg_attr, "within_cliff", true);
  sc.stages = dict_i64(kloop_attr, "stages", 1);
  sc.split_k = dict_i64(kloop_attr, "split_k", 1);
  sc.vec_load_elems = dict_i64(kloop_attr, "prefetch_vec", 8);
  sc.vec_store_elems = dict_i64(kloop_attr, "vec_store", 4);
  sc.vec_width = (sc.vec_load_elems <= 1) ? 1 : 4;
  sc.swizzle_mode = ctx.lds_swizzle;
  sc.pad_elems = (ctx.lds_swizzle == "pad4") ? 4 : 0;
  sc.xcd_group_m = ctx.group_m;
  sc.use_xcd_swizzle = ctx.xcd_remap;
  sc.use_stagger_k = ctx.use_stagger_k;
  sc.use_pipeline = dict_bool(kloop_attr, "use_pipeline", true);
  sc.use_reg_double_buf = dict_bool(kloop_attr, "use_reg_double_buf", true);
  sc.use_sched_barrier = dict_bool(kloop_attr, "use_sched_barrier", true);
  sc.sched_rounds = dict_i64(kloop_attr, "sched_rounds", 1);
  sc.specialized_nt_k4 = dict_bool(kloop_attr, "fast_k_loop", true);

  std::vector<std::string> dag_ops_attr;
  if (auto arr = kloop_attr.getAs<ArrayAttr>("epilogue_ops")) {
    for (Attribute a : arr) {
      if (auto sa = mlir::dyn_cast<StringAttr>(a))
        dag_ops_attr.push_back(sa.getValue().str());
    }
  }
  ctx.epi = build_ssa_epilogue_plan(entry, am, k_loop, store_op, dag_ops_attr,
                                    bias_ptr_hint, ctx.scm, ctx.scn, ctx.sM,
                                    ctx.sN);

  if (ctx.variant == "fp8_gfx942")
    return emit_fp8_gfx942_structured(ctx);
  if (ctx.variant == "cdna3_wide")
    return emit_cdna3_wide_structured(ctx);
  if (ctx.variant == "kp2_buf_xor8")
    return emit_kp2_buf_xor8_structured(ctx);
  return emit_general_mfma_structured(ctx);
}

} // namespace tenon::amd::detail
#endif
