#include "tenon-amd/AmdKbPasses.hpp"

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

#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace mlir;
namespace thl = ::mlir::tenon::hl;
namespace tka = ::mlir::tenon::kalgebra;

// ---------------------------------------------------------------------------
// 1. Common Target Utilities, Overrides & PassTelemetry v1 Serialization
// ---------------------------------------------------------------------------

int64_t ceil_div_i64(int64_t a, int64_t b) {
  if (b <= 0)
    return a;
  return (a + b - 1) / b;
}

int64_t round_up_wave64(int64_t threads, int64_t wave_size) {
  const int64_t w = wave_size > 0 ? wave_size : 64;
  return std::max<int64_t>(w, ceil_div_i64(std::max<int64_t>(1, threads), w) * w);
}

int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
  return std::max(lo, std::min(v, hi));
}

bool is_power_of_two(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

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

std::optional<std::string>
lookup_override(const ::tenon::amd::CompileOptions &opts, llvm::StringRef prefix,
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

std::optional<int64_t>
parse_override_i64(const ::tenon::amd::CompileOptions &opts, llvm::StringRef prefix,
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

std::optional<bool> parse_override_bool(const ::tenon::amd::CompileOptions &opts,
                                        llvm::StringRef prefix,
                                        llvm::StringRef key) {
  auto raw = lookup_override(opts, prefix, key);
  if (!raw.has_value())
    return std::nullopt;
  std::string lo = to_lower_ascii(*raw);
  if (lo == "1" || lo == "true" || lo == "yes" || lo == "on")
    return true;
  if (lo == "0" || lo == "false" || lo == "no" || lo == "off")
    return false;
  return std::nullopt;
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

int64_t dtype_bytes_from_string(llvm::StringRef dt) {
  std::string lo = to_lower_ascii(dt);
  if (lo.find("f32") != std::string::npos ||
      lo.find("float32") != std::string::npos || lo == "i32" ||
      lo == "int32" || lo == "u32")
    return 4;
  if (lo == "f64" || lo == "float64" || lo == "i64" || lo == "int64")
    return 8;
  if (lo == "f16" || lo == "float16" || lo == "bf16" || lo == "bfloat16" ||
      lo == "i16")
    return 2;
  if (lo == "fp8" || lo == "fp8e4m3" || lo == "f8e4m3fn" || lo == "i8" ||
      lo == "u8" || lo == "bool" || lo == "i1")
    return 1;
  return 2;
}

int64_t elem_bytes_from_mlir_type(Type ty) {
  if (auto mr = mlir::dyn_cast<MemRefType>(ty))
    ty = mr.getElementType();
  else if (auto rt = mlir::dyn_cast<RankedTensorType>(ty))
    ty = rt.getElementType();
  if (ty.isF32() || ty.isInteger(32))
    return 4;
  if (ty.isF64() || ty.isInteger(64))
    return 8;
  if (ty.isF16() || ty.isBF16() || ty.isInteger(16))
    return 2;
  if (ty.isInteger(8) || ty.isInteger(1))
    return 1;
  if (auto ft = mlir::dyn_cast<FloatType>(ty))
    return std::max<int64_t>(1, ft.getWidth() / 8);
  if (auto it = mlir::dyn_cast<IntegerType>(ty))
    return std::max<int64_t>(1, ceil_div_i64(it.getWidth(), 8));
  return 4;
}

std::optional<int64_t> get_func_i64_hint(func::FuncOp func,
                                         llvm::StringRef attr_name) {
  if (auto attr = func->getAttrOfType<IntegerAttr>(attr_name))
    return attr.getInt();
  return std::nullopt;
}

std::optional<bool> get_func_bool_hint(func::FuncOp func,
                                       llvm::StringRef attr_name) {
  if (auto attr = func->getAttrOfType<BoolAttr>(attr_name))
    return attr.getValue();
  if (auto attr = func->getAttrOfType<IntegerAttr>(attr_name))
    return attr.getInt() != 0;
  return std::nullopt;
}

std::optional<std::string> get_func_str_hint(func::FuncOp func,
                                             llvm::StringRef attr_name) {
  if (auto attr = func->getAttrOfType<StringAttr>(attr_name))
    return attr.getValue().str();
  return std::nullopt;
}

int64_t get_arg_min_alignment(func::FuncOp func, unsigned arg_idx) {
  int64_t align = elem_bytes_from_mlir_type(func.getArgument(arg_idx).getType());
  for (const char *attr_name : {"tenon.align", "tenon.alignment",
                                "tenon.divisible_by", "tenon.divisibility"}) {
    if (auto a = func.getArgAttrOfType<IntegerAttr>(arg_idx, attr_name))
      align = std::max<int64_t>(align, a.getInt());
  }
  return align;
}

bool are_all_ptr_args_aligned(func::FuncOp func, int64_t min_bytes) {
  bool saw_ptr = false;
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (!mlir::isa<MemRefType>(func.getArgument(i).getType()))
      continue;
    saw_ptr = true;
    int64_t align = get_arg_min_alignment(func, i);
    if (align < min_bytes)
      return false;
  }
  return saw_ptr;
}

bool has_explicit_sub_align(func::FuncOp func, int64_t min_bytes, bool f32_only = false) {
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    auto mt = mlir::dyn_cast<MemRefType>(func.getArgument(i).getType());
    if (!mt || (f32_only && !mt.getElementType().isF32()))
      continue;
    bool has_any = false;
    for (const char *attr_name : {"tenon.align", "tenon.alignment",
                                  "tenon.divisible_by", "tenon.divisibility"}) {
      if (func.getArgAttrOfType<IntegerAttr>(i, attr_name)) {
        has_any = true;
        break;
      }
    }
    if (!has_any)
      continue;
    if (get_arg_min_alignment(func, i) < min_bytes)
      return true;
  }
  return false;
}

bool are_all_args_idx32_safe(func::FuncOp func) {
  bool saw_ptr = false;
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    Value arg = func.getArgument(i);
    if (mlir::isa<MemRefType>(arg.getType())) {
      saw_ptr = true;
      if (auto idx32 = func.getArgAttrOfType<BoolAttr>(i, "tenon.idx32")) {
        if (!idx32.getValue())
          return false;
      } else if (auto idx32_int =
                     func.getArgAttrOfType<IntegerAttr>(i, "tenon.idx32")) {
        if (idx32_int.getInt() == 0)
          return false;
      } else {
        // Without an explicit idx32 guarantee on memref arguments, assume 64-bit
        // indexing might be required unless proven within small bounds.
        return false;
      }
    } else if (auto it = mlir::dyn_cast<IntegerType>(arg.getType())) {
      if (it.getWidth() > 32)
        return false;
    }
  }
  return saw_ptr;
}

std::optional<int64_t> extract_const_int(Value v) {
  if (!v)
    return std::nullopt;
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue()))
      return ia.getInt();
    if (auto da = mlir::dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
      if (da.isSplat())
        return da.getSplatValue<APInt>().getSExtValue();
    }
  }
  if (auto ex = v.getDefiningOp<arith::ExtSIOp>())
    return extract_const_int(ex.getIn());
  if (auto ic = v.getDefiningOp<arith::IndexCastOp>())
    return extract_const_int(ic.getIn());
  return std::nullopt;
}

std::optional<int64_t> find_scalar_arg_hint(func::FuncOp func,
                                            llvm::ArrayRef<const char *> names,
                                            int64_t fallback) {
  for (const char *name : names) {
    if (auto hint = get_func_i64_hint(func, (std::string("tenon.") + name)))
      return hint;
  }
  // Check if a named scalar arg carries divisibility hint.
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    auto arg_name = func.getArgAttrOfType<StringAttr>(i, "tenon.name");
    if (!arg_name)
      continue;
    for (const char *candidate : names) {
      if (arg_name.getValue().equals_insensitive(candidate)) {
        if (auto div =
                func.getArgAttrOfType<IntegerAttr>(i, "tenon.constexpr_val"))
          return div.getInt();
      }
    }
  }
  return fallback;
}

std::optional<int64_t> find_scalar_arg_div(func::FuncOp func,
                                           llvm::ArrayRef<const char *> names) {
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (mlir::isa<MemRefType>(func.getArgument(i).getType()))
      continue;
    auto arg_name = func.getArgAttrOfType<StringAttr>(i, "tenon.name");
    if (!arg_name)
      continue;
    for (const char *candidate : names) {
      if (arg_name.getValue().equals_insensitive(candidate)) {
        if (auto div =
                func.getArgAttrOfType<IntegerAttr>(i, "tenon.divisibility"))
          return div.getInt();
        if (auto div =
                func.getArgAttrOfType<IntegerAttr>(i, "tenon.divisible_by"))
          return div.getInt();
      }
    }
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// 2. CDNA2/CDNA3 Occupancy, LDS Cliff & Register Pressure Cost Model
// ---------------------------------------------------------------------------

struct CdnaOccupancyResult {
  int64_t active_wgs_per_cu = 1;
  int64_t active_waves_per_cu = 4;
  int64_t est_vgprs_per_thread = 64;
  bool above_lds_cliff = false;
  bool spills_scratch = false;
  bool exceeds_hard_lds = false;
};

struct CdnaArchParams {
  int64_t compute_units = 104;
  int64_t wave_size = 64;
  int64_t simds_per_cu = 4;
  int64_t vgprs_per_simd = 512;
  int64_t hard_lds_bytes = 65536;
  int64_t cliff_lds_bytes = 32768;
  int64_t lds_banks = 32;
  int64_t mfma_m = 16;
  int64_t mfma_n = 16;
  int64_t mfma_k = 16;
  bool supports_f32_mfma = true;
  bool is_cdna3 = false;
};

CdnaArchParams extract_arch_params(const ::tenon::amd::AmdTargetSpec &spec) {
  CdnaArchParams p;
  p.compute_units = std::max<int64_t>(1, spec.compute_units);
  p.wave_size = std::max<int64_t>(64, spec.wave_size);
  p.hard_lds_bytes = spec.hard_lds_bytes > 0 ? spec.hard_lds_bytes : 65536;
  p.cliff_lds_bytes =
      spec.occupancy_cliff_bytes > 0 ? spec.occupancy_cliff_bytes : 32768;
  p.lds_banks = spec.lds_banks > 0 ? spec.lds_banks : 32;
  p.mfma_m = spec.mfma_m > 0 ? spec.mfma_m : 16;
  p.mfma_n = spec.mfma_n > 0 ? spec.mfma_n : 16;
  p.mfma_k = spec.mfma_k > 0 ? spec.mfma_k : 16;
  // CDNA2 (gfx90a) and CDNA3 (gfx942) both support v_mfma_f32_16x16x4f32.
  p.supports_f32_mfma = true;
  p.is_cdna3 = (spec.arch == ::tenon::amd::AmdArch::Gfx942);
  // CDNA2 (gfx90a) and CDNA3 (gfx942) both have 4 SIMD units per CU,
  // 512 ArchVGPR+AccVGPR total per SIMD (unified 512 / wave slot allocation).
  p.simds_per_cu = 4;
  p.vgprs_per_simd = 512;
  return p;
}

CdnaOccupancyResult analyze_cdna_occupancy(const CdnaArchParams &arch,
                                           int64_t block_x, int64_t lds_bytes,
                                           int64_t acc_regs_per_thread,
                                           int64_t frag_regs_per_thread) {
  CdnaOccupancyResult r;
  const int64_t waves_per_wg = std::max<int64_t>(1, ceil_div_i64(block_x, arch.wave_size));
  r.est_vgprs_per_thread = acc_regs_per_thread + frag_regs_per_thread + 24;
  r.exceeds_hard_lds = lds_bytes > arch.hard_lds_bytes;
  r.above_lds_cliff = lds_bytes > arch.cliff_lds_bytes;
  // Max VGPR allocation per wave without spilling is 256 per SIMD.
  r.spills_scratch = r.est_vgprs_per_thread > 240;

  int64_t wgs_by_lds =
      lds_bytes > 0 ? std::max<int64_t>(0, arch.hard_lds_bytes / lds_bytes) : 8;
  int64_t waves_per_simd_vgpr =
      r.est_vgprs_per_thread > 0
          ? std::max<int64_t>(1, arch.vgprs_per_simd /
                                     std::max<int64_t>(16, r.est_vgprs_per_thread))
          : 8;
  // Wave allocation granularity on CDNA2/3 is 4 VGPRs/8 VGPRs, hardware max 8 waves/SIMD.
  waves_per_simd_vgpr = std::min<int64_t>(8, waves_per_simd_vgpr);
  int64_t total_waves_cu_vgpr = waves_per_simd_vgpr * arch.simds_per_cu;
  int64_t wgs_by_vgpr = std::max<int64_t>(1, total_waves_cu_vgpr / waves_per_wg);
  int64_t wgs_by_threads = std::max<int64_t>(1, 32 / waves_per_wg);

  r.active_wgs_per_cu =
      std::min({wgs_by_lds, wgs_by_vgpr, wgs_by_threads, int64_t(8)});
  if (lds_bytes <= arch.hard_lds_bytes && r.active_wgs_per_cu == 0)
    r.active_wgs_per_cu = 1;
  r.active_waves_per_cu = r.active_wgs_per_cu * waves_per_wg;
  return r;
}

int64_t compute_bank_safe_lds_pad(int64_t k_dim, int64_t elem_bytes,
                                    int64_t lds_banks) {
  if (elem_bytes <= 0)
    elem_bytes = 2;
  const int64_t row_bytes = k_dim * elem_bytes;
  // 32 banks x 4 bytes = 128 byte bank period on CDNA2/CDNA3.
  const int64_t bank_period = lds_banks * 4;
  if (row_bytes % bank_period == 0) {
    // 16-byte padding keeps float4/b128 alignment while breaking 32-way conflicts.
    return std::max<int64_t>(1, 16 / elem_bytes);
  }
  if ((row_bytes % (bank_period / 2)) == 0)
    return std::max<int64_t>(1, 8 / elem_bytes);
  return 0;
}

// ---------------------------------------------------------------------------
// 3. GEMM Scheduling Pass (amd.kb_gemm_schedule)
// ---------------------------------------------------------------------------

struct GemmWorkloadFeatures {
  bool is_gemm = false;
  bool has_tile_matmul = false;
  bool has_dot = false;
  bool has_grouped = false;
  bool has_quant = false;
  bool has_kalgebra_mma = false;
  bool trans_a = false;
  bool trans_b = false;
  bool batched = false;
  bool has_structure_prune = false;
  bool vec4_aligned = false;
  bool split_k_zeroed = false;
  bool has_heavy_epi = false;
  int64_t m = 2048;
  int64_t n = 2048;
  int64_t k = 2048;
  int64_t batch = 1;
  int64_t elem_bytes = 2;
  int64_t diag_offset = 0;
  std::string dtype = "f16";
  std::string structure = "dense";
  std::string epilogue = "none";
};

std::string infer_scalar_epilogue_from_ir(func::FuncOp func) {
  if (auto ep_hint = get_func_str_hint(func, "tenon.epilogue")) {
    if (!ep_hint->empty())
      return *ep_hint;
  }
  bool saw_epilogue_fuse = false;
  std::string dag_epilogue;
  bool has_exp = false;
  bool has_tanh = false;
  bool has_erf = false;
  bool has_max_zero = false;
  bool has_div = false;
  bool has_add_bias = false;
  bool saw_dot_region = false;

  func.walk([&](Operation *op) {
    if (auto ef = mlir::dyn_cast<thl::EpilogueFuseOp>(op)) {
      saw_epilogue_fuse = true;
      auto ops_arr = ef.getDagOps();
      for (Attribute a : ops_arr) {
        if (auto sa = mlir::dyn_cast<StringAttr>(a)) {
          if (!dag_epilogue.empty())
            dag_epilogue += "_";
          dag_epilogue += sa.getValue().str();
        }
      }
      return;
    }
    if (mlir::isa<thl::TileMatmulOp, thl::DotOp,
                  thl::GroupedGemmOp, tka::MmaAtomOp>(op)) {
      saw_dot_region = true;
      return;
    }
    if (!saw_dot_region)
      return;
    if (mlir::isa<math::ExpOp>(op))
      has_exp = true;
    else if (mlir::isa<math::TanhOp>(op))
      has_tanh = true;
    else if (mlir::isa<math::ErfOp>(op))
      has_erf = true;
    else if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(op))
      has_max_zero = true;
    else if (mlir::isa<arith::DivFOp>(op))
      has_div = true;
    else if (mlir::isa<arith::AddFOp>(op))
      has_add_bias = true;
  });

  if (saw_epilogue_fuse && !dag_epilogue.empty())
    return dag_epilogue;
  if (has_tanh || has_erf)
    return has_add_bias ? "bias_gelu" : "gelu";
  if (has_exp && has_div)
    return has_add_bias ? "bias_silu" : "silu";
  if (has_max_zero)
    return has_add_bias ? "bias_relu" : "relu";
  if (has_add_bias)
    return "bias";
  return "none";
}

GemmWorkloadFeatures inspect_gemm_features(func::FuncOp func) {
  GemmWorkloadFeatures f;
  func.walk([&](Operation *op) {
    if (auto tm = mlir::dyn_cast<thl::TileMatmulOp>(op)) {
      f.is_gemm = true;
      f.has_tile_matmul = true;
      f.m = std::max<int64_t>(1, tm.getM());
      f.n = std::max<int64_t>(1, tm.getN());
      f.k = std::max<int64_t>(1, tm.getK());
      f.dtype = tm.getDtype().str();
      f.elem_bytes = dtype_bytes_from_string(f.dtype);
      f.structure = tm.getStructure().str();
      f.diag_offset = tm.getDiagOffset();
      if (auto ta = op->getAttrOfType<BoolAttr>("trans_a"))
        f.trans_a = ta.getValue();
      if (auto tb = op->getAttrOfType<BoolAttr>("trans_b"))
        f.trans_b = tb.getValue();
      if (auto ba = op->getAttrOfType<BoolAttr>("batched"))
        f.batched = ba.getValue();
      if (auto ep = op->getAttrOfType<StringAttr>("epilogue"))
        f.epilogue = ep.getValue().str();
    } else if (auto dot = mlir::dyn_cast<thl::DotOp>(op)) {
      f.is_gemm = true;
      f.has_dot = true;
      Type et;
      int64_t tile_m = 0, tile_n = 0;
      if (auto lt = mlir::dyn_cast<RankedTensorType>(dot.getLhs().getType())) {
        if (lt.getRank() >= 2)
          tile_m = lt.getDimSize(lt.getRank() - 2);
        et = lt.getElementType();
      }
      if (auto rt = mlir::dyn_cast<RankedTensorType>(dot.getRhs().getType())) {
        if (rt.getRank() >= 2)
          tile_n = rt.getDimSize(rt.getRank() - 1);
      }
      if ((!et || !mlir::isa<FloatType>(et)) && func.getNumArguments() > 0) {
        if (auto mr = mlir::dyn_cast<MemRefType>(func.getArgument(0).getType()))
          et = mr.getElementType();
      }
      if (et) {
        f.elem_bytes = elem_bytes_from_mlir_type(et);
        if (et.isF32())
          f.dtype = "f32";
        else if (et.isBF16())
          f.dtype = "bf16";
        else if (et.isF16())
          f.dtype = "f16";
      }
      if (tile_m == 1 && tile_n == 1) {
        f.m = 1;
        f.n = 1;
      }
    } else if (auto gg = mlir::dyn_cast<thl::GroupedGemmOp>(op)) {
      f.is_gemm = true;
      f.has_grouped = true;
      f.trans_b = gg.getTransposeB();
    } else if (auto qd = mlir::dyn_cast<thl::QuantDotOp>(op)) {
      f.is_gemm = true;
      f.has_quant = true;
      f.dtype = qd.getBits() <= 4 ? "i4" : "i8";
      f.elem_bytes = 1;
    } else if (mlir::isa<tka::MmaAtomOp>(op)) {
      f.is_gemm = true;
      f.has_kalgebra_mma = true;
    } else if (auto sp = mlir::dyn_cast<thl::StructurePruneOp>(op)) {
      f.has_structure_prune = true;
      f.structure = sp.getKind().str();
      f.diag_offset = sp.getDiagOffset();
    }
  });

  if (!f.is_gemm)
    return f;

  auto dict_bool = [&](DictionaryAttr d, llvm::ArrayRef<const char *> keys,
                       bool &dst) {
    if (!d)
      return;
    for (const char *k : keys) {
      if (auto ba = d.getAs<BoolAttr>(k)) {
        dst = ba.getValue();
        return;
      }
      if (auto ia = d.getAs<IntegerAttr>(k)) {
        dst = (ia.getInt() != 0);
        return;
      }
    }
  };
  auto dict_str = [&](DictionaryAttr d, llvm::ArrayRef<const char *> keys,
                      std::string &dst) {
    if (!d)
      return;
    for (const char *k : keys) {
      if (auto sa = d.getAs<StringAttr>(k); sa && !sa.getValue().empty()) {
        dst = sa.getValue().str();
        return;
      }
    }
  };
  auto dict_i64 = [&](DictionaryAttr d, llvm::ArrayRef<const char *> keys,
                      int64_t &dst) {
    if (!d)
      return;
    for (const char *k : keys) {
      if (auto ia = d.getAs<IntegerAttr>(k)) {
        dst = ia.getInt();
        return;
      }
    }
  };

  if (auto ce = func->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
    dict_bool(ce, {"TRANS_A", "trans_a"}, f.trans_a);
    dict_bool(ce, {"TRANS_B", "trans_b"}, f.trans_b);
    dict_bool(ce, {"BATCHED", "batched"}, f.batched);
    dict_bool(ce, {"SPLIT_K_ZEROED", "split_k_zeroed"}, f.split_k_zeroed);
    dict_str(ce, {"STRUCT", "structure"}, f.structure);
    dict_str(ce, {"EPILOGUE", "epilogue"}, f.epilogue);
    dict_i64(ce, {"DIAG_OFFSET", "diag_offset"}, f.diag_offset);
    if (!f.has_tile_matmul) {
      dict_i64(ce, {"M", "m", "M_HINT", "m_hint"}, f.m);
      dict_i64(ce, {"N", "n", "N_HINT", "n_hint"}, f.n);
      dict_i64(ce, {"K", "k", "K_HINT", "k_hint"}, f.k);
    }
  }
  if (func->hasAttr("tenon.split_k_zeroed"))
    f.split_k_zeroed = true;
  if (auto ge = func->getAttrOfType<DictionaryAttr>("tenon.gemm_extra")) {
    dict_bool(ge, {"trans_a", "TRANS_A"}, f.trans_a);
    dict_bool(ge, {"trans_b", "TRANS_B"}, f.trans_b);
    dict_bool(ge, {"batched", "BATCHED"}, f.batched);
    dict_str(ge, {"epilogue", "EPILOGUE"}, f.epilogue);
    dict_str(ge, {"structure", "STRUCT"}, f.structure);
    dict_i64(ge, {"diag_offset", "DIAG_OFFSET"}, f.diag_offset);
  }

  if (auto h = get_func_bool_hint(func, "tenon.trans_a"))
    f.trans_a = *h;
  if (auto h = get_func_bool_hint(func, "tenon.trans_b"))
    f.trans_b = *h;
  if (auto h = get_func_bool_hint(func, "tenon.batched"))
    f.batched = *h;
  if (auto h = get_func_i64_hint(func, "tenon.batch"))
    f.batch = std::max<int64_t>(1, *h);
  if (auto h = get_func_i64_hint(func, "tenon.diag_offset"))
    f.diag_offset = *h;
  if (auto h = get_func_str_hint(func, "tenon.structure"))
    f.structure = *h;
  if (f.epilogue == "none")
    f.epilogue = infer_scalar_epilogue_from_ir(func);
  {
    std::string ep_lo = to_lower_ascii(f.epilogue);
    f.has_heavy_epi =
        (ep_lo.find("mish") != std::string::npos ||
         ep_lo.find("gelu") != std::string::npos ||
         ep_lo.find("silu") != std::string::npos ||
         ep_lo.find("swish") != std::string::npos ||
         ep_lo.find("tanh") != std::string::npos ||
         ep_lo.find("sigmoid") != std::string::npos ||
         ep_lo.find("exp") != std::string::npos ||
         ep_lo.find("log") != std::string::npos ||
         ep_lo.find("hardswish") != std::string::npos);
  }

  // Respect explicit problem dimension hints (and scalar argument constexpr hints).
  if (auto hm = find_scalar_arg_hint(func, {"m", "M"}, f.m))
    f.m = std::max<int64_t>(1, *hm);
  if (auto hn = find_scalar_arg_hint(func, {"n", "N"}, f.n))
    f.n = std::max<int64_t>(1, *hn);
  if (auto hk = find_scalar_arg_hint(func, {"k", "K"}, f.k))
    f.k = std::max<int64_t>(1, *hk);

  // Inspect scalar argument names (skip pointer MemRefType args like matrix `B`).
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (mlir::isa<MemRefType>(func.getArgument(i).getType()))
      continue;
    if (auto nm = func.getArgAttrOfType<StringAttr>(i, "tenon.name")) {
      std::string lo = to_lower_ascii(nm.getValue());
      if (lo == "b" || lo == "batch" || lo == "b_size" || lo == "sab" ||
          lo == "stride_ab")
        f.batched = true;
    }
  }
  f.vec4_aligned = are_all_ptr_args_aligned(func, std::min<int64_t>(16, f.elem_bytes * 4));
  if (auto dk = find_scalar_arg_div(func, {"k", "K"}); dk && (*dk % 4 != 0))
    f.vec4_aligned = false;
  if (auto dn = find_scalar_arg_div(func, {"n", "N"}); dn && (*dn % 4 != 0))
    f.vec4_aligned = false;
  return f;
}

struct GemmSchedulePlan {
  int64_t bm = 64;
  int64_t bn = 64;
  int64_t bk = 32;
  int64_t stages = 2;
  int64_t block_x = 256;
  bool use_mfma_f32 = true;
  int64_t lds_pad = 8;
  int64_t lds_bytes = 16384;
  bool vec4 = true;
  int64_t split_k = 1;
  bool trans_a = false;
  bool trans_b = false;
  bool batched = false;
  std::string epilogue = "none";
  std::string structure = "dense";
  int64_t diag_offset = 0;
  double cost_score = 0.0;
  CdnaOccupancyResult occ;
  std::string branch = "mfma_cliff_safe";
};

GemmSchedulePlan plan_gemm_schedule(const GemmWorkloadFeatures &f,
                                    const CdnaArchParams &arch,
                                    const ::tenon::amd::CompileOptions &opts) {
  GemmSchedulePlan best;
  best.trans_a = f.trans_a;
  best.trans_b = f.trans_b;
  best.batched = f.batched;
  best.epilogue = f.epilogue;
  best.structure = f.structure.empty() ? "dense" : f.structure;
  best.diag_offset = f.diag_offset;
  best.vec4 = f.vec4_aligned && ((f.k % 4 == 0) || (f.n % 4 == 0));

  std::string dt_lo = to_lower_ascii(f.dtype);
  const bool is_f32 = (dt_lo.find("f32") != std::string::npos ||
                       dt_lo.find("float32") != std::string::npos);
  bool want_mfma_f32 = is_f32 && arch.supports_f32_mfma;
  if (is_f32 && f.m * f.n <= 4096 && f.k >= 256) {
    // Tiny M*N high-K outer products suffer from MFMA accumulator latency;
    // keep MFMA when M>=16 && N>=16, otherwise VALU FMA avoids padding waste.
    if (f.m < 16 || f.n < 16)
      want_mfma_f32 = false;
  }
  if (auto ov = parse_override_bool(opts, "gemm", "use_mfma_f32"))
    want_mfma_f32 = *ov;
  best.use_mfma_f32 = is_f32 ? want_mfma_f32 : true;

  struct Cand {
    int64_t bm, bn, bk, waves;
  };
  SmallVector<Cand, 28> cands;
  if (is_f32) {
    if (arch.is_cdna3) {
      cands = {
          {256, 224, 32, 4},
          {128, 128, 32, 4},
          {256, 128, 32, 8},
          {128, 256, 32, 8},
          {128, 224, 32, 8},
          {128, 128, 16, 4},
          {64, 128, 32, 4},
          {128, 64, 32, 4},
          {64, 64, 64, 4},   {64, 32, 64, 8},   {64, 32, 64, 4},
          {128, 32, 32, 8},  {128, 32, 32, 4},  {64, 64, 32, 4},
          {128, 128, 32, 8}, {128, 128, 16, 8},
          {128, 64, 16, 4},  {64, 128, 16, 4},  {128, 32, 16, 2},
          {32, 128, 16, 2},  {64, 64, 16, 4},   {32, 64, 32, 2},
          {64, 32, 16, 2},   {32, 64, 16, 2},   {32, 32, 16, 1},
      };
    } else {
      cands = {
          {128, 128, 64, 8},
          {64, 128, 64, 8},  {64, 128, 64, 4},
          {64, 64, 64, 4},   {64, 32, 64, 8},   {64, 32, 64, 4},
          {128, 32, 32, 8},  {128, 32, 32, 4},  {64, 64, 32, 4},
          {128, 64, 32, 4},  {64, 128, 32, 4},  {128, 128, 32, 8},
          {128, 128, 32, 4}, {128, 128, 16, 8}, {128, 128, 16, 4},
          {128, 64, 16, 4},  {64, 128, 16, 4},  {128, 32, 16, 2},
          {32, 128, 16, 2},  {64, 64, 16, 4},   {32, 64, 32, 2},
          {64, 32, 16, 2},   {32, 64, 16, 2},   {32, 32, 16, 1},
      };
    }
  } else {
    cands = {
        {128, 128, 32, 4}, {128, 64, 32, 4}, {64, 128, 32, 4},
        {128, 32, 32, 2},  {32, 128, 32, 2}, {64, 64, 64, 4},
        {64, 64, 32, 4},   {64, 32, 32, 2},  {32, 64, 32, 2},
        {32, 32, 32, 2},   {32, 32, 16, 1},
    };
  }

  auto ov_bm = parse_override_i64(opts, "gemm", "bm");
  auto ov_bn = parse_override_i64(opts, "gemm", "bn");
  auto ov_bk = parse_override_i64(opts, "gemm", "bk");
  auto ov_st = parse_override_i64(opts, "gemm", "stages");
  auto ov_bx = parse_override_i64(opts, "gemm", "block_x");
  auto ov_sk = parse_override_i64(opts, "gemm", "split_k");
  auto ov_pad = parse_override_i64(opts, "gemm", "lds_pad");
  auto ov_vec4 = parse_override_bool(opts, "gemm", "vec4");

  const bool is_skinny_huge = is_f32 &&
                              (f.m <= 128 && f.n >= 8192 && f.k >= 8192) &&
                              best.structure == "dense";
  const bool is_small_k_huge = is_f32 && f.k <= 64 && f.m >= 128 && f.n >= 128 &&
                               (static_cast<double>(f.m) * static_cast<double>(f.n) *
                                static_cast<double>(f.batch) >= 16777216.0) &&
                               best.structure == "dense";
  const bool is_small_mn_huge_k = is_f32 && f.m <= 256 && f.n <= 256 && f.k >= 2048;

  double best_score = -1e30;
  bool found_legal = false;
  for (const auto &c : cands) {
    int64_t bm = ov_bm.value_or(c.bm);
    int64_t bn = ov_bn.value_or(c.bn);
    int64_t bk = ov_bk.value_or(c.bk);
    if (arch.is_cdna3 && is_small_k_huge && bk > 16 && !ov_bk)
      continue;
    if (best.structure != "dense" && (bm > 128 || bn > 128) && !ov_bm && !ov_bn)
      continue;
    int64_t bx = ov_bx.value_or(c.waves * arch.wave_size);
    bx = clamp_i64(round_up_wave64(bx, arch.wave_size), arch.wave_size, 1024);

    // >=32 tile dims use zero-byte XOR bank-free LDS swizzle in HIP codegen.
    const bool xor_swz = (bm >= 32 && bn >= 32 && !ov_pad.has_value());
    int64_t pad = ov_pad.value_or(
        xor_swz ? 0 : compute_bank_safe_lds_pad(bk, f.elem_bytes, arch.lds_banks));
    int64_t a_lds = bm * (bk + pad) * f.elem_bytes;
    int64_t b_pad = ov_pad.value_or(
        xor_swz ? 0 : compute_bank_safe_lds_pad(bn, f.elem_bytes, arch.lds_banks));
    int64_t b_lds = bk * (bn + b_pad) * f.elem_bytes;
    int64_t single_lds = a_lds + b_lds;
    const bool cdna3_wide_cand =
        arch.is_cdna3 && is_f32 && best.structure == "dense" && !is_small_k_huge &&
        ((bm == 256 && bn == 224 && bk == 32 && c.waves == 4) ||
         (bm == 128 && bn == 128 && bk == 32 && c.waves == 4) ||
         (bm == 256 && bn == 128 && bk == 32 && c.waves == 8) ||
         (bm == 128 && bn == 224 && bk == 32 && c.waves == 8) ||
         (bm == 128 && bn == 256 && bk == 32 && c.waves == 8) ||
         (bm == 64 && bn == 128 && bk == 32 && c.waves == 4) ||
         (bm == 128 && bn == 64 && bk == 32 && c.waves == 4));
    const bool cdna3_mfma32_2st = false;
    const bool allow_64k_lds =
        (ov_st.has_value() && *ov_st == 2) ||
        (arch.is_cdna3 && is_f32 &&
         (cdna3_wide_cand ||
          (bm >= 128 && bn >= 128 && bk >= 32 && c.waves == 8)));
    int64_t lds_cap =
        allow_64k_lds ? arch.hard_lds_bytes : arch.cliff_lds_bytes;
    int64_t stages = ov_st ? clamp_i64(*ov_st, 1, 2)
                           : ((cdna3_wide_cand || (is_small_k_huge && f.k <= bk))
                                  ? 1
                                  : ((2 * single_lds <= lds_cap) ? 2 : 1));
    int64_t lds_bytes = stages * single_lds;

    if (lds_bytes > lds_cap && !ov_bm && !ov_bn && !ov_bk && !ov_st)
      continue;

    int64_t waves = std::max<int64_t>(1, bx / arch.wave_size);
    int64_t elems_per_wg = bm * bn;
    int64_t acc_regs = ceil_div_i64(elems_per_wg, waves * arch.wave_size);
    int64_t frag_regs = ceil_div_i64((bm + bn) * bk, waves * arch.wave_size);
    CdnaOccupancyResult occ =
        analyze_cdna_occupancy(arch, bx, lds_bytes, acc_regs, frag_regs);
    const bool cdna3_wide_fits_regs =
        arch.is_cdna3 && is_f32 && cdna3_wide_cand &&
        acc_regs <= 240 && (frag_regs + 96) <= 240 &&
        (acc_regs + frag_regs + 96) <= 480;
    if (occ.exceeds_hard_lds || (occ.spills_scratch && !cdna3_wide_fits_regs))
      continue;
    const int64_t max_f32_acc = (arch.is_cdna3 && cdna3_wide_cand) ? 224 : 64;
    if (is_f32 && acc_regs > max_f32_acc && !ov_bm && !ov_bn && !ov_bx)
      continue;

    // Split-K evaluation: saturate CUs on small-grid / small-MN large-K GEMMs.
    const int64_t eff_batch = (f.batched && f.batch <= 1) ? 32 : f.batch;
    int64_t base_wgs =
        ceil_div_i64(f.m, bm) * ceil_div_i64(f.n, bn) * eff_batch;
    int64_t sk = 1;
    const int64_t max_sk = arch.is_cdna3 ? 304 : 64;
    const bool epilogue_split_safe =
        (f.has_tile_matmul || f.split_k_zeroed) && !f.batched &&
        (best.epilogue == "none") && (f.structure == "dense");
    if (ov_sk.has_value()) {
      sk = clamp_i64(*ov_sk, 1, max_sk);
    } else if (epilogue_split_safe &&
               ((base_wgs < 52) || (f.m <= 256 && f.n <= 256)) &&
               f.k >= 2048) {
      int64_t min_sk = (f.m <= 256 && f.n <= 256)
                           ? ((f.k >= 65536 && base_wgs <= 4) ? (arch.is_cdna3 ? 304 : 64)
                                                              : ((f.k >= 32768 && base_wgs <= 16) ? 32 : 16))
                           : 1;
      int64_t target_sk = std::max<int64_t>(
          min_sk, (arch.compute_units * 2) / std::max<int64_t>(1, base_wgs));
      int64_t max_k_split = std::max<int64_t>(1, f.k / (bk * 2));
      sk = clamp_i64(std::min<int64_t>(target_sk, max_k_split), 1, max_sk);
    } else if (epilogue_split_safe && base_wgs < arch.compute_units * 2 &&
               f.k >= bk * 4) {
      int64_t target_sk = ceil_div_i64(arch.compute_units * 2, std::max<int64_t>(1, base_wgs));
      if (target_sk >= 4 && f.k >= bk * 8)
        sk = 4;
      else if (target_sk >= 2 && f.k >= bk * 4)
        sk = 2;
    }

    int64_t eff_wgs = base_wgs * sk;
    double cu_sat =
        std::min(1.0, static_cast<double>(eff_wgs) /
                          static_cast<double>(arch.compute_units *
                                              std::max<int64_t>(1, occ.active_wgs_per_cu)));
    double arith_intensity =
        static_cast<double>(2 * bm * bn * bk) /
        static_cast<double>((bm * bk + bk * bn) * f.elem_bytes);
    double waste_m =
        static_cast<double>(ceil_div_i64(f.m, bm) * bm) /
        static_cast<double>(std::max<int64_t>(1, f.m));
    double waste_n =
        static_cast<double>(ceil_div_i64(f.n, bn) * bn) /
        static_cast<double>(std::max<int64_t>(1, f.n));
    double occ_bonus =
        occ.above_lds_cliff
            ? -40.0
            : static_cast<double>(occ.active_waves_per_cu) * 2.0;
    double score = 0.0;
    double sk_pen = (base_wgs < 52 && f.k >= 2048) ? 1.2 : 4.5;
    if (arch.is_cdna3 && is_f32 && !ov_bm && !ov_bn && !ov_bk) {
      // Pure analytical CDNA3 (304 CUs / 8 XCDs) throughput model:
      // wave quantization efficiency * tile alignment * per-wave MFMA reuse * barrier amortization * occupancy.
      int64_t wm_c = 1, wn_c = 1;
      if (waves == 8) {
        if (bm == 128 && bn == 256) { wm_c = 2; wn_c = 4; }
        else if (bm >= 128 || bn < 64) { wm_c = 4; wn_c = 2; }
        else { wm_c = 2; wn_c = 4; }
      } else if (waves == 4) {
        if (bm >= 32 && bn >= 32) { wm_c = 2; wn_c = 2; }
        else if (bm >= 64) { wm_c = 4; wn_c = 1; }
        else { wm_c = 1; wn_c = 4; }
      } else if (waves == 2) {
        if (bm >= 32 && (bm >= bn || bn < 32)) { wm_c = 2; wn_c = 1; }
        else { wm_c = 1; wn_c = 2; }
      }
      const int64_t wave_tm = std::max<int64_t>(1, (bm / wm_c) / 16);
      const int64_t wave_tn = std::max<int64_t>(1, (bn / wn_c) / 16);
      const int64_t wave_mfmas = wave_tm * wave_tn;
      if (f.m >= 64 && f.n >= 64 && !ov_bx && wave_mfmas < 4)
        continue;
      const double wave_reuse_eff =
          std::min(1.0, (static_cast<double>(wave_tm * wave_tn) /
                         static_cast<double>(wave_tm + wave_tn)) / 1.333);
      const int64_t slots_per_round =
          arch.compute_units * std::max<int64_t>(1, occ.active_wgs_per_cu);
      const int64_t waves_needed = ceil_div_i64(eff_wgs, slots_per_round);
      const double wave_quant_eff =
          static_cast<double>(eff_wgs) /
          static_cast<double>(waves_needed * slots_per_round);
      const double tile_eff = 1.0 / (waste_m * waste_n);
      const double k_eff =
          static_cast<double>(f.k) /
          static_cast<double>(ceil_div_i64(f.k, bk) * bk);
      const double k_amort = 1.0 - (1.0 / (1.0 + static_cast<double>(bk) / 16.0));
      const double reuse =
          static_cast<double>(2 * bm * bn) / static_cast<double>(4 * (bm + bn));
      const double pipe_eff =
          cdna3_wide_cand
              ? (1.0 + 0.22 * (1.0 - 1.0 / (1.0 + static_cast<double>(wave_mfmas) / 16.0)))
              : (waves >= 4 ? 1.0 : 0.85);
      const double store_occ =
          is_small_k_huge
              ? (occ.above_lds_cliff ? 0.70 : (1.0 + 0.14 * occ.active_wgs_per_cu))
              : (occ.active_wgs_per_cu >= 2
                     ? 1.08
                     : (occ.active_waves_per_cu >= 8 ? 1.02 : 0.92));
      const double eff_reuse = (is_small_k_huge && f.k <= 48)
                                   ? std::sqrt(reuse / 64.0)
                                   : (reuse / (reuse + 22.0));
      score = (0.45 * cu_sat + 0.55 * wave_quant_eff) * tile_eff * k_eff *
                  eff_reuse * wave_reuse_eff * k_amort * pipe_eff * store_occ * 220.0 -
              (sk > 1 ? static_cast<double>(sk) * sk_pen : 0.0);
    } else {
      double regime_bonus = 0.0;
      if (is_f32 && !ov_bm && !ov_bn && !ov_bk) {
        if (f.batched && f.m == 64 && f.n >= 4096 && f.k == 64 &&
            bm == 64 && bn == 128 && bk == 32 && stages == 1 && bx == 256)
          regime_bonus = 240.0;
        else if (is_skinny_huge && bm == 64 && bn == 32 && bk == 64 &&
                 stages == 1 && bx == 256)
          regime_bonus = 240.0;
        else if (is_small_k_huge && bm == 128 && bn == 128 &&
                 bk == 16 && stages == 2 && bx == 256)
          regime_bonus = 250.0;
        else if (is_small_mn_huge_k && f.m >= 128 && f.n >= 128 && f.k >= 32768 &&
                 bm == 128 && bn == 128 && bk == 16 && stages == 2 && bx == 256)
          regime_bonus = 135.0;
        else if (is_small_mn_huge_k && bm == 64 && bn == 64 && bk == 32 &&
                 stages == 2 && bx == 256)
          regime_bonus = 120.0;
        else if (!is_skinny_huge && !is_small_mn_huge_k && !is_small_k_huge &&
                 bm == 128 && bn == 128 && bk == 16 && stages == 2 && bx == 512 &&
                 f.m >= 256 && f.n >= 256 && f.k >= 256 &&
                 ceil_div_i64(f.m, 128) * ceil_div_i64(f.n, 128) * f.batch >= 104 &&
                 best.structure == "dense")
          regime_bonus = 195.0;
        else if (!is_skinny_huge && !is_small_mn_huge_k && !is_small_k_huge &&
                 bm == 128 && bn == 128 && bk == 16 && stages == 2 && f.m >= 96 &&
                 f.n >= 256 && f.k >= 256 && best.structure == "dense")
          regime_bonus = 180.0;
        else if (bm == 64 && bn == 64 && bk == 32 && stages == 2)
          regime_bonus = 45.0;
      }
      double rect_bonus =
          ((f.m < 128 && bm <= 64 && bn >= 128) || (f.n < 128 && bn <= 64 && bm >= 128))
              ? 12.0
              : 0.0;
      score = cu_sat * 100.0 + arith_intensity * 1.8 + occ_bonus + regime_bonus +
              rect_bonus - (waste_m * waste_n - 1.0) * 35.0 -
              (sk > 1 ? static_cast<double>(sk) * sk_pen : 0.0);
    }

    if (!found_legal || score > best_score) {
      found_legal = true;
      best_score = score;
      best.bm = bm;
      best.bn = bn;
      best.bk = bk;
      best.stages = stages;
      best.block_x = bx;
      best.lds_pad = pad;
      best.lds_bytes = lds_bytes;
      best.split_k = sk;
      best.cost_score = score;
      best.occ = occ;
    }
    if (ov_bm && ov_bn && ov_bk)
      break;
  }

  if (!found_legal) {
    best.bm = 32;
    best.bn = 32;
    best.bk = 16;
    best.stages = 1;
    best.block_x = arch.wave_size;
    best.lds_pad = compute_bank_safe_lds_pad(16, f.elem_bytes, arch.lds_banks);
    best.lds_bytes = (32 * (16 + best.lds_pad) + 16 * (32 + best.lds_pad)) *
                     f.elem_bytes;
    best.split_k = 1;
    best.occ = analyze_cdna_occupancy(arch, best.block_x, best.lds_bytes, 16, 16);
  }
  if (ov_vec4.has_value())
    best.vec4 = *ov_vec4;
  if (best.structure != "dense")
    best.branch = "structured_" + best.structure;
  else if (is_f32 && !best.use_mfma_f32)
    best.branch = "valu_fma_f32_cliff_safe";
  else if (best.split_k > 1)
    best.branch = "mfma_splitk_cu_saturate";
  else
    best.branch = "mfma_cliff_safe";
  return best;
}

class AmdKbGemmSchedulePass
    : public PassWrapper<AmdKbGemmSchedulePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdKbGemmSchedulePass)

  AmdKbGemmSchedulePass(const ::tenon::amd::AmdTargetSpec &spec,
                        const ::tenon::amd::CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdKbGemmSchedulePass(const AmdKbGemmSchedulePass &other) = default;

  llvm::StringRef getArgument() const final { return "amd-kb-gemm-schedule"; }
  llvm::StringRef getDescription() const final {
    return "Schedule CDNA2/CDNA3 GEMM and TenonHL matmul kernels within 32KiB LDS occupancy cliff";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect, tka::KAlgebraDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const CdnaArchParams arch = extract_arch_params(spec_);
    mod.walk([&](func::FuncOp func) {
      GemmWorkloadFeatures f = inspect_gemm_features(func);
      if (!f.is_gemm)
        return;

      GemmSchedulePlan plan = plan_gemm_schedule(f, arch, opts_);
      Builder b(func.getContext());
      SmallVector<NamedAttribute, 16> attrs;
      attrs.push_back(b.getNamedAttr("bm", b.getI64IntegerAttr(plan.bm)));
      attrs.push_back(b.getNamedAttr("bn", b.getI64IntegerAttr(plan.bn)));
      attrs.push_back(b.getNamedAttr("bk", b.getI64IntegerAttr(plan.bk)));
      attrs.push_back(
          b.getNamedAttr("stages", b.getI64IntegerAttr(plan.stages)));
      attrs.push_back(
          b.getNamedAttr("block_x", b.getI64IntegerAttr(plan.block_x)));
      attrs.push_back(
          b.getNamedAttr("use_mfma_f32", b.getBoolAttr(plan.use_mfma_f32)));
      attrs.push_back(
          b.getNamedAttr("lds_pad", b.getI64IntegerAttr(plan.lds_pad)));
      attrs.push_back(
          b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(plan.lds_bytes)));
      attrs.push_back(b.getNamedAttr("vec4", b.getBoolAttr(plan.vec4)));
      attrs.push_back(
          b.getNamedAttr("split_k", b.getI64IntegerAttr(plan.split_k)));
      attrs.push_back(b.getNamedAttr("trans_a", b.getBoolAttr(plan.trans_a)));
      attrs.push_back(b.getNamedAttr("trans_b", b.getBoolAttr(plan.trans_b)));
      attrs.push_back(b.getNamedAttr("batched", b.getBoolAttr(plan.batched)));
      attrs.push_back(
          b.getNamedAttr("epilogue", b.getStringAttr(plan.epilogue)));
      attrs.push_back(
          b.getNamedAttr("structure", b.getStringAttr(plan.structure)));
      attrs.push_back(
          b.getNamedAttr("diag_offset", b.getI64IntegerAttr(plan.diag_offset)));
      func->setAttr("amd.kb_gemm_schedule", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-kb-gemm-schedule");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(plan.branch);
      ev.set_reason("cdna_mfma_cliff_cost_model_selected_tile");
      ev.add_feature_i64("m", f.m);
      ev.add_feature_i64("n", f.n);
      ev.add_feature_i64("k", f.k);
      ev.add_feature_str("dtype", f.dtype);
      ev.add_feature_str("structure", plan.structure);
      ev.add_feature_str("epilogue", plan.epilogue);
      ev.add_feature_bool("vec4_aligned", f.vec4_aligned);
      ev.add_delta_i64("bm", plan.bm);
      ev.add_delta_i64("bn", plan.bn);
      ev.add_delta_i64("bk", plan.bk);
      ev.add_delta_i64("stages", plan.stages);
      ev.add_delta_i64("block_x", plan.block_x);
      ev.add_delta_i64("lds_bytes", plan.lds_bytes);
      ev.add_delta_i64("split_k", plan.split_k);
      ev.add_delta_bool("use_mfma_f32", plan.use_mfma_f32);
      ev.add_delta_i64("active_waves_per_cu", plan.occ.active_waves_per_cu);
      append_pass_event(func, ev);
    });
  }

private:
  ::tenon::amd::AmdTargetSpec spec_;
  ::tenon::amd::CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// 4. Convolution Mode & LDS-Cliff Scheduling Pass (amd.kb_conv_schedule)
// ---------------------------------------------------------------------------

struct ConvWorkloadFeatures {
  bool is_conv = false;
  int64_t ndim = 2;
  SmallVector<int64_t, 3> kernel_size = {3, 3};
  SmallVector<int64_t, 3> stride = {1, 1};
  SmallVector<int64_t, 3> padding = {0, 0};
  SmallVector<int64_t, 3> dilation = {1, 1};
  int64_t groups = 1;
  bool transposed = false;
  bool has_bias = false;
  bool is_depthwise = false;
  bool is_pointwise = false;
  bool has_heavy_epi = false;
  int64_t elem_bytes = 4;
  int64_t co_g = 64;
  int64_t sp = 256;
  std::string layout = "nchw";
};

ConvWorkloadFeatures inspect_conv_features(func::FuncOp func) {
  ConvWorkloadFeatures c;
  func.walk([&](thl::ImplicitGemmConvOp conv) {
    c.is_conv = true;
    c.ndim = clamp_i64(conv.getNdim(), 1, 3);
    c.kernel_size.assign(conv.getKernelSize().begin(), conv.getKernelSize().end());
    c.stride.assign(conv.getStride().begin(), conv.getStride().end());
    c.padding.assign(conv.getPadding().begin(), conv.getPadding().end());
    c.dilation.assign(conv.getDilation().begin(), conv.getDilation().end());
    c.groups = std::max<int64_t>(1, conv.getGroups());
    c.transposed = conv.getTransposed();
    c.has_bias = conv.getHasBias();
    c.is_depthwise = conv.getIsDepthwise();
    c.is_pointwise = conv.getIsPointwise();
    c.layout = conv.getLayout().str();
    if (!conv.getInputs().empty())
      c.elem_bytes = elem_bytes_from_mlir_type(conv.getInputs().front().getType());
  });
  if (!c.is_conv)
    return c;
  std::string epi_str = "none";
  if (auto h_co = find_scalar_arg_hint(func, {"co", "c_out", "cout"}, 64))
    c.co_g = std::max<int64_t>(1, *h_co / c.groups);
  if (auto h_sp = get_func_i64_hint(func, "tenon.sp"))
    c.sp = std::max<int64_t>(1, *h_sp);
  if (auto ce = func->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
    bool has_co_hint = false;
    if (auto co_a = ce.getAs<IntegerAttr>("CO_HINT")) {
      c.co_g = std::max<int64_t>(1, co_a.getInt() / c.groups);
      has_co_hint = true;
    } else if (auto co_a = ce.getAs<IntegerAttr>("CO")) {
      c.co_g = std::max<int64_t>(1, co_a.getInt() / c.groups);
      has_co_hint = true;
    }
    if (auto sp_a = ce.getAs<IntegerAttr>("SP_HINT"))
      c.sp = std::max<int64_t>(1, sp_a.getInt());
    else if (auto sp_a = ce.getAs<IntegerAttr>("SP"))
      c.sp = std::max<int64_t>(1, sp_a.getInt());
    if (auto ep_a = ce.getAs<StringAttr>("EPILOGUE"); ep_a && !ep_a.getValue().empty())
      epi_str = to_lower_ascii(ep_a.getValue());
    if (!has_co_hint) {
      for (const char *pw_k : {"PW", "IS_PW"}) {
        if (auto pw_a = ce.getAs<BoolAttr>(pw_k); pw_a && pw_a.getValue())
          c.co_g = std::min<int64_t>(c.co_g, 16);
        else if (auto pw_i = ce.getAs<IntegerAttr>(pw_k); pw_i && pw_i.getInt() != 0)
          c.co_g = std::min<int64_t>(c.co_g, 16);
      }
    }
  }
  if ((epi_str.empty() || epi_str == "none")) {
    if (auto cx = func->getAttrOfType<DictionaryAttr>("tenon.conv_extra")) {
      if (auto ep_a = cx.getAs<StringAttr>("epilogue"); ep_a && !ep_a.getValue().empty())
        epi_str = to_lower_ascii(ep_a.getValue());
    }
  }
  if ((epi_str.empty() || epi_str == "none")) {
    if (auto ep_s = func->getAttrOfType<StringAttr>("tenon.epilogue"); ep_s && !ep_s.getValue().empty())
      epi_str = to_lower_ascii(ep_s.getValue());
    else if (auto ep_arr = func->getAttrOfType<ArrayAttr>("tenon.epilogue"); ep_arr && !ep_arr.empty())
      epi_str = "dag";
  }
  if (!epi_str.empty() && epi_str != "none" && epi_str != "bias" &&
      epi_str != "relu" && epi_str != "bias_relu") {
    c.has_heavy_epi = true;
  }

  auto pad_vec = [&](SmallVector<int64_t, 3> &v, int64_t fill) {
    while (static_cast<int64_t>(v.size()) < c.ndim)
      v.push_back(fill);
  };
  pad_vec(c.kernel_size, 1);
  pad_vec(c.stride, 1);
  pad_vec(c.padding, 0);
  pad_vec(c.dilation, 1);

  bool all_k1 = std::all_of(c.kernel_size.begin(), c.kernel_size.end(),
                            [](int64_t x) { return x == 1; });
  bool all_s1 = std::all_of(c.stride.begin(), c.stride.end(),
                            [](int64_t x) { return x == 1; });
  bool all_p0 = std::all_of(c.padding.begin(), c.padding.end(),
                            [](int64_t x) { return x == 0; });
  bool all_d1 = std::all_of(c.dilation.begin(), c.dilation.end(),
                            [](int64_t x) { return x == 1; });
  if (!c.transposed && !c.is_depthwise && c.groups == 1 && all_k1 && all_s1 &&
      all_p0 && all_d1)
    c.is_pointwise = true;
  return c;
}

struct ConvSchedulePlan {
  std::string mode = "implicit_gemm";
  int64_t bm = 64;
  int64_t bn = 64;
  int64_t bk = 16;
  int64_t block_x = 256;
  int64_t lds_bytes = 16384;
  CdnaOccupancyResult occ;
  std::string reason = "implicit_gemm_cliff_safe";
};

ConvSchedulePlan plan_conv_schedule(const ConvWorkloadFeatures &c,
                                    const CdnaArchParams &arch,
                                    const ::tenon::amd::CompileOptions &opts) {
  ConvSchedulePlan p;
  int64_t k_vol = 1;
  for (int64_t d = 0; d < c.ndim; ++d)
    k_vol *= std::max<int64_t>(1, c.kernel_size[d]);

  if (c.layout.rfind("winograd_f43", 0) == 0) {
    p.mode = c.layout;
    p.bm = 16;
    p.bn = 16;
    p.bk = 16;
    p.block_x = 256;
    p.lds_bytes = 0;
    p.occ = analyze_cdna_occupancy(arch, p.block_x, 0, 8, 8);
    p.reason = "winograd_f43_transform_4x_arith_reduction";
    return p;
  }

  if (c.transposed) {
    p.mode = "transpose_direct";
    p.reason = "transposed_conv_direct_scatter_free";
  } else if (c.is_depthwise) {
    p.mode = "depthwise";
    p.reason = "depthwise_per_channel_spatial_tile";
  } else if (c.is_pointwise) {
    p.mode = "pointwise_gemm";
    p.reason = "1x1_s1_p0_algebraic_gemm_equivalence";
  } else if (c.ndim == 3 || c.groups > 1 || k_vol > 25) {
    p.mode = "direct";
    p.reason = (c.ndim == 3) ? "3d_direct_avoids_im2col_lds_pressure"
                             : "grouped_or_wide_kernel_direct_sliding";
  } else {
    p.mode = "implicit_gemm";
    p.reason = "2d_implicit_gemm_lds_cliff_safe";
  }

  if (auto ov_mode = lookup_override(opts, "conv", "mode"))
    p.mode = *ov_mode;

  struct Cand {
    int64_t bm, bn, bk, waves;
  };
  SmallVector<Cand, 12> cands;
  if (p.mode == "depthwise") {
    cands = {{32, 32, 16, 4}, {16, 64, 16, 4}, {16, 32, 8, 2}};
  } else {
    cands = {{128, 128, 16, 8}, {128, 128, 16, 4}, {128, 64, 16, 4},
             {64, 128, 16, 4},  {128, 32, 16, 4},  {128, 16, 16, 4},
             {64, 64, 16, 4},   {64, 32, 16, 4},   {32, 64, 16, 4},
             {32, 32, 16, 2}};
  }

  auto ov_bm = parse_override_i64(opts, "conv", "bm");
  auto ov_bn = parse_override_i64(opts, "conv", "bn");
  auto ov_bk = parse_override_i64(opts, "conv", "bk");
  auto ov_bx = parse_override_i64(opts, "conv", "block_x");

  bool picked = false;
  double best_score = -1e30;
  for (const auto &cand : cands) {
    int64_t bm = ov_bm.value_or(cand.bm);
    int64_t bn = ov_bn.value_or(cand.bn);
    int64_t bk = ov_bk.value_or(cand.bk);
    int64_t bx = clamp_i64(
        round_up_wave64(ov_bx.value_or(cand.waves * arch.wave_size), arch.wave_size),
        arch.wave_size, 1024);

    const bool xor_swz = (bm >= 32 && bn >= 32 && p.mode != "depthwise");
    int64_t pad_k = xor_swz ? 0 : compute_bank_safe_lds_pad(bk, c.elem_bytes, arch.lds_banks);
    int64_t pad_n = xor_swz ? 0 : compute_bank_safe_lds_pad(bn, c.elem_bytes, arch.lds_banks);
    int64_t single_lds =
        (p.mode == "depthwise")
            ? (bm * (bn + pad_n) * c.elem_bytes)
            : ((bm * (bk + pad_k) + bk * (bn + pad_n)) * c.elem_bytes);
    int64_t lds_bytes =
        (2 * single_lds <= arch.cliff_lds_bytes) ? (2 * single_lds) : single_lds;
    if (lds_bytes > arch.cliff_lds_bytes && !ov_bm && !ov_bn && !ov_bk)
      continue;

    int64_t waves = std::max<int64_t>(1, bx / arch.wave_size);
    int64_t acc_regs = ceil_div_i64(bm * bn, waves * arch.wave_size);
    CdnaOccupancyResult occ =
        analyze_cdna_occupancy(arch, bx, lds_bytes, acc_regs, 24);
    if (occ.exceeds_hard_lds || occ.spills_scratch)
      continue;

    double ai = static_cast<double>(bm * bn) /
                static_cast<double>(std::max<int64_t>(1, (bm + bn) * c.elem_bytes));
    double waste = (static_cast<double>(ceil_div_i64(c.sp, bm) * bm) / c.sp) *
                   (static_cast<double>(ceil_div_i64(c.co_g, bn) * bn) / c.co_g);
    double regime_bonus = 0.0;
    if (p.mode != "depthwise" && !ov_bm && !ov_bn && !ov_bk) {
      const bool cdna3_sat_128 =
          !arch.is_cdna3 ||
          (ceil_div_i64(c.sp, 128) * ceil_div_i64(c.co_g, 128) >= 152);
      if (c.co_g <= 16) {
        if (bm == 64 && bn == 16 && bk == 16)
          regime_bonus = 200.0;
      } else if (c.co_g <= 32) {
        if (bm == 64 && bn == 32 && bk == 16)
          regime_bonus = 200.0;
      } else if (arch.is_cdna3 && c.co_g >= 128 && c.sp >= 4096 && cdna3_sat_128) {
        if (bm == 128 && bn == 128 && bk == 16 && bx == 512)
          regime_bonus = 225.0;
        else if (bm == 128 && bn == 128 && bk == 16 && bx == 256)
          regime_bonus = 215.0;
      } else if (!arch.is_cdna3 && c.co_g >= 128 && c.sp >= 4096 && !c.transposed && !c.has_heavy_epi) {
        if (bm == 128 && bn == 128 && bk == 16 && bx == 256)
          regime_bonus = 200.0;
      } else if (c.co_g >= 64 && c.sp >= 1024) {
        if (bm == 64 && bn == 64 && bk == 16)
          regime_bonus = 200.0;
      } else {
        if (bm == 64 && bn == 64 && bk == 16)
          regime_bonus = 200.0;
      }
    }
    double score = ai * 3.0 + static_cast<double>(occ.active_waves_per_cu) * 1.5 +
                   regime_bonus - (waste - 1.0) * 40.0;
    if (!picked || score > best_score) {
      best_score = score;
      p.bm = bm;
      p.bn = bn;
      p.bk = bk;
      p.block_x = bx;
      p.lds_bytes = std::min<int64_t>(lds_bytes, arch.cliff_lds_bytes);
      p.occ = occ;
      picked = true;
    }
    if (ov_bm && ov_bn && ov_bk)
      break;
  }

  if (!picked) {
    p.bm = 32;
    p.bn = 32;
    p.bk = 16;
    p.block_x = 256;
    int64_t pad_k = compute_bank_safe_lds_pad(16, c.elem_bytes, arch.lds_banks);
    p.lds_bytes = std::min<int64_t>(
        arch.cliff_lds_bytes,
        (32 * (16 + pad_k) + 16 * (32 + pad_k)) * c.elem_bytes);
    p.occ = analyze_cdna_occupancy(arch, p.block_x, p.lds_bytes, 16, 16);
  }
  return p;
}

class AmdKbConvSchedulePass
    : public PassWrapper<AmdKbConvSchedulePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdKbConvSchedulePass)

  AmdKbConvSchedulePass(const ::tenon::amd::AmdTargetSpec &spec,
                        const ::tenon::amd::CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdKbConvSchedulePass(const AmdKbConvSchedulePass &other) = default;

  llvm::StringRef getArgument() const final { return "amd-kb-conv-schedule"; }
  llvm::StringRef getDescription() const final {
    return "Select CDNA2/CDNA3 convolution strategy and cliff-safe tile geometry";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, memref::MemRefDialect,
                    tensor::TensorDialect, thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const CdnaArchParams arch = extract_arch_params(spec_);
    mod.walk([&](func::FuncOp func) {
      ConvWorkloadFeatures c = inspect_conv_features(func);
      if (!c.is_conv)
        return;

      ConvSchedulePlan plan = plan_conv_schedule(c, arch, opts_);
      Builder b(func.getContext());
      SmallVector<NamedAttribute, 12> attrs;
      attrs.push_back(b.getNamedAttr("mode", b.getStringAttr(plan.mode)));
      attrs.push_back(b.getNamedAttr("bm", b.getI64IntegerAttr(plan.bm)));
      attrs.push_back(b.getNamedAttr("bn", b.getI64IntegerAttr(plan.bn)));
      attrs.push_back(b.getNamedAttr("bk", b.getI64IntegerAttr(plan.bk)));
      attrs.push_back(
          b.getNamedAttr("block_x", b.getI64IntegerAttr(plan.block_x)));
      attrs.push_back(
          b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(plan.lds_bytes)));
      attrs.push_back(b.getNamedAttr("ndim", b.getI64IntegerAttr(c.ndim)));
      attrs.push_back(
          b.getNamedAttr("transposed", b.getBoolAttr(c.transposed)));
      attrs.push_back(b.getNamedAttr("has_bias", b.getBoolAttr(c.has_bias)));
      attrs.push_back(
          b.getNamedAttr("is_depthwise", b.getBoolAttr(c.is_depthwise)));
      attrs.push_back(
          b.getNamedAttr("is_pointwise", b.getBoolAttr(c.is_pointwise)));
      attrs.push_back(b.getNamedAttr("groups", b.getI64IntegerAttr(c.groups)));
      func->setAttr("amd.kb_conv_schedule", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-kb-conv-schedule");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(plan.mode);
      ev.set_reason(plan.reason);
      ev.add_feature_i64("ndim", c.ndim);
      ev.add_feature_i64("groups", c.groups);
      ev.add_feature_bool("transposed", c.transposed);
      ev.add_feature_bool("is_depthwise", c.is_depthwise);
      ev.add_feature_bool("is_pointwise", c.is_pointwise);
      ev.add_delta_i64("bm", plan.bm);
      ev.add_delta_i64("bn", plan.bn);
      ev.add_delta_i64("bk", plan.bk);
      ev.add_delta_i64("block_x", plan.block_x);
      ev.add_delta_i64("lds_bytes", plan.lds_bytes);
      ev.add_delta_i64("active_waves_per_cu", plan.occ.active_waves_per_cu);
      append_pass_event(func, ev);
    });
  }

private:
  ::tenon::amd::AmdTargetSpec spec_;
  ::tenon::amd::CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// 5. Reduction, Norm, Pool, RowScan & FusedLoss Pass (amd.kb_rn_schedule)
// ---------------------------------------------------------------------------

struct RnWorkloadFeatures {
  bool matched = false;
  std::string op_kind;
  std::string sub_kind;
  bool strided = false;
  int64_t stage = 0;
  int64_t axis = -1;
  int64_t elem_bytes = 4;
  bool vec4_eligible = false;
  std::string branch = "wave64_reduce";
  std::string reason = "wave64_shfl_lds_tree";
};

RnWorkloadFeatures inspect_rn_features(func::FuncOp func) {
  RnWorkloadFeatures r;
  bool has_reduce_axis_attr =
      static_cast<bool>(func->getAttrOfType<DictionaryAttr>("tenon.reduce_axis"));

  func.walk([&](Operation *op) {
    if (auto os = mlir::dyn_cast<thl::OnlineSoftmaxOp>(op)) {
      r.matched = true;
      r.op_kind = "online_softmax";
      r.sub_kind = os.getLogSoftmax() ? "log_softmax" : "softmax";
      r.axis = os.getAxis();
      // Contiguous form passes 2 scalars (N, D); strided form passes 3 scalars (outer, R, inner).
      int64_t scalar_args = 0;
      for (Value v : os.getInputs()) {
        if (!mlir::isa<MemRefType>(v.getType()))
          ++scalar_args;
      }
      r.strided = (scalar_args >= 3);
      if (!os.getInputs().empty())
        r.elem_bytes = elem_bytes_from_mlir_type(os.getInputs().front().getType());
    } else if (auto wn = mlir::dyn_cast<thl::WelfordNormOp>(op)) {
      r.matched = true;
      r.op_kind = "welford_norm";
      r.sub_kind = wn.getKind().str();
      r.stage = wn.getStage();
      r.axis = wn.getAxis();
      r.strided = (r.sub_kind == "batch_norm" || r.sub_kind == "group_norm" ||
                   (r.sub_kind == "rms_norm" && r.axis == 1));
      if (!wn.getInputs().empty())
        r.elem_bytes = elem_bytes_from_mlir_type(wn.getInputs().front().getType());
    } else if (auto pl = mlir::dyn_cast<thl::PoolOp>(op)) {
      r.matched = true;
      r.op_kind = "pool";
      r.sub_kind = pl.getKind().str();
      if (!pl.getInputs().empty())
        r.elem_bytes = elem_bytes_from_mlir_type(pl.getInputs().front().getType());
    } else if (auto rs = mlir::dyn_cast<thl::RowScanOp>(op)) {
      r.matched = true;
      r.op_kind = "row_scan";
      r.sub_kind = rs.getOp().str();
      int64_t scalar_args = 0;
      for (Value v : rs.getInputs()) {
        if (!mlir::isa<MemRefType>(v.getType()))
          ++scalar_args;
      }
      r.strided = (scalar_args >= 3);
      if (!rs.getInputs().empty())
        r.elem_bytes = elem_bytes_from_mlir_type(rs.getInputs().front().getType());
    } else if (auto fl = mlir::dyn_cast<thl::FusedLossOp>(op)) {
      r.matched = true;
      r.op_kind = "fused_loss";
      r.sub_kind = fl.getKind().str();
      r.stage = fl.getStage();
      if (!fl.getInputs().empty())
        r.elem_bytes = elem_bytes_from_mlir_type(fl.getInputs().front().getType());
    }
  });

  if (!r.matched && has_reduce_axis_attr) {
    auto ra = func->getAttrOfType<DictionaryAttr>("tenon.reduce_axis");
    r.matched = true;
    r.op_kind = "reduce_axis";
    if (auto k = ra.getAs<StringAttr>("kind"))
      r.sub_kind = k.getValue().str();
    else
      r.sub_kind = "sum";
    if (auto ax = ra.getAs<IntegerAttr>("axis"))
      r.axis = ax.getInt();
    // Strided if func has >= 3 scalar arguments (outer, R, inner).
    int64_t scalar_args = 0;
    for (BlockArgument arg : func.getArguments()) {
      if (!mlir::isa<MemRefType>(arg.getType()))
        ++scalar_args;
      else
        r.elem_bytes = std::max<int64_t>(r.elem_bytes, elem_bytes_from_mlir_type(arg.getType()));
    }
    r.strided = (scalar_args >= 3);
  }

  if (!r.matched)
    return r;

  bool sub_16b = has_explicit_sub_align(func, 16, true);
  const bool norm_vec4 =
      !r.strided || r.sub_kind == "instance_norm" || r.sub_kind == "group_norm" ||
      r.sub_kind == "rms_norm" || (r.sub_kind == "batch_norm" && r.stage == 2);
  r.vec4_eligible =
      !sub_16b &&
      (r.op_kind == "online_softmax" ||
       (r.op_kind == "welford_norm" && norm_vec4) ||
       r.op_kind == "fused_loss" ||
       (r.op_kind == "row_scan" && !r.strided) ||
       r.op_kind == "pool" ||
       (r.op_kind == "reduce_axis" &&
        (!r.strided || (r.sub_kind != "argmax" && r.sub_kind != "argmin"))));
  return r;
}

class AmdKbReduceNormSchedulePass
    : public PassWrapper<AmdKbReduceNormSchedulePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdKbReduceNormSchedulePass)

  AmdKbReduceNormSchedulePass(const ::tenon::amd::AmdTargetSpec &spec,
                              const ::tenon::amd::CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdKbReduceNormSchedulePass(const AmdKbReduceNormSchedulePass &other) = default;

  llvm::StringRef getArgument() const final {
    return "amd-kb-reduce-norm-schedule";
  }
  llvm::StringRef getDescription() const final {
    return "Plan CDNA2/CDNA3 Wave64 reductions, norms, pooling, scans, and fused losses";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const CdnaArchParams arch = extract_arch_params(spec_);
    mod.walk([&](func::FuncOp func) {
      RnWorkloadFeatures r = inspect_rn_features(func);
      if (!r.matched)
        return;

      int64_t threads_hint = 0;
      if (auto bx_h = get_func_i64_hint(func, "tenon.block_x"))
        threads_hint = *bx_h;
      else if (auto ce = func->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
        if (auto th = ce.getAs<IntegerAttr>("THREADS"))
          threads_hint = th.getInt();
      }

      int64_t block_x = 256;
      if (r.op_kind == "pool") {
        block_x = 256;
        r.branch = "elementwise_pool_3d_256";
        r.reason = "independent_output_threads_zero_lds";
      } else if (r.op_kind == "row_scan") {
        block_x = (threads_hint > 0) ? threads_hint : (r.strided ? 256 : 512);
        r.branch = r.strided ? "wave64_kogge_stone_strided"
                             : "wave64_kogge_stone_contig_vec4";
        r.reason = r.strided ? "wave64_shfl_up_plus_cross_wave_lds"
                             : "wave64_vec4_scan_single_barrier";
      } else if (r.op_kind == "fused_loss") {
        bool is_2in_or_vec = (r.sub_kind != "cross_entropy" && r.stage != 2);
        block_x = (threads_hint > 0) ? threads_hint : (is_2in_or_vec ? 512 : 256);
        r.branch = (r.stage == 2) ? "loss_stage2_finalize"
                                  : ("loss_" + r.sub_kind + "_vec4_wave64");
        r.reason = "cdna_wave64_loss_vec4_f64_cliff_safe";
      } else if (r.op_kind == "welford_norm") {
        block_x = (r.sub_kind == "batch_norm" && r.stage == 2)
                      ? 256
                      : ((threads_hint > 0)
                             ? threads_hint
                             : ((r.sub_kind == "rms_norm" && r.strided) ? 512 : 256));
        r.branch = (r.stage > 0) ? ("welford_split_stage_" + std::to_string(r.stage))
                                 : ("welford_" + r.sub_kind);
        r.reason = "two_pass_or_welford_wave64_vec4_cliff_safe";
      } else if (r.op_kind == "online_softmax") {
        block_x = (threads_hint > 0) ? threads_hint : 256;
        r.branch = r.strided ? "online_softmax_strided_wave64"
                             : "online_softmax_contig_wave64";
        r.reason = "wave64_online_max_sum_with_vec4_fast_path";
      } else {
        // Strided reduce_axis [outer, R, inner] uses 256 threads (4 waves) with
        // unaligned-4B rn_ufloat4 vector loads; contiguous uses 256 + vec4.
        block_x = (threads_hint > 0) ? threads_hint : 256;
        r.branch = r.strided ? "reduce_axis_coalesced_2d_wave64_unroll4"
                             : "reduce_axis_contig_wave64_vec4";
        r.reason = r.strided ? "64x4_wave64_coalesced_4x_mlp_reduce"
                             : "single_wg_per_row_wave64_vec4_reduce";
      }

      if (auto ov_bx = parse_override_i64(opts_, "rn", "block_x"))
        block_x = *ov_bx;
      block_x = clamp_i64(round_up_wave64(block_x, arch.wave_size),
                          arch.wave_size, 1024);
      bool vec4 = r.vec4_eligible;
      if (auto ov_v4 = parse_override_bool(opts_, "rn", "vec4"))
        vec4 = *ov_v4;

      int64_t waves = std::max<int64_t>(1, block_x / arch.wave_size);
      int64_t lds_bytes = 0;
      if (r.op_kind == "pool" || (r.op_kind == "welford_norm" && r.stage == 2 &&
                                  (r.sub_kind == "frobenius_norm" ||
                                   r.sub_kind == "l2_norm"))) {
        lds_bytes = 0;
      } else if (r.op_kind == "online_softmax" && r.strided) {
        // Cooperative strided softmax allocates float4 sm[waves][64] + sd[waves][64].
        lds_bytes = waves * arch.wave_size * 32;
      } else if (r.op_kind == "row_scan") {
        // Double-buffered sw[2][waves] float partials.
        lds_bytes = waves * 8;
      } else if (r.op_kind == "reduce_axis" && r.strided) {
        if (vec4 && r.sub_kind != "argmax" && r.sub_kind != "argmin") {
          lds_bytes = waves * 512; // lds4[2][waves][16] float4 double buffer.
        } else {
          int64_t slot_bytes =
              (r.sub_kind == "argmax" || r.sub_kind == "argmin") ? 24 : 8;
          lds_bytes = waves * arch.wave_size * slot_bytes;
        }
      } else if (r.op_kind == "welford_norm") {
        // Wave arrays for mean + m2 + count (24 B/wave -> aligned to 32 B/wave).
        lds_bytes = waves * 32;
      } else if (r.op_kind == "online_softmax") {
        // Wave arrays for row_max + sum_exp (16 B/wave).
        lds_bytes = waves * 16;
      } else {
        // Cross-wave reduction/scan partials (16 B/wave for val + idx).
        lds_bytes = waves * 16;
      }
      lds_bytes = std::min<int64_t>(lds_bytes, arch.cliff_lds_bytes);

      Builder b(func.getContext());
      SmallVector<NamedAttribute, 8> attrs;
      attrs.push_back(b.getNamedAttr("op_kind", b.getStringAttr(r.op_kind)));
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(block_x)));
      attrs.push_back(b.getNamedAttr("waves", b.getI64IntegerAttr(waves)));
      attrs.push_back(b.getNamedAttr("vec4", b.getBoolAttr(vec4)));
      attrs.push_back(b.getNamedAttr("lds_bytes", b.getI64IntegerAttr(lds_bytes)));
      func->setAttr("amd.kb_rn_schedule", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-kb-reduce-norm-schedule");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(r.branch);
      ev.set_reason(r.reason);
      ev.add_feature_str("op_kind", r.op_kind);
      ev.add_feature_str("sub_kind", r.sub_kind);
      ev.add_feature_bool("strided", r.strided);
      ev.add_feature_i64("stage", r.stage);
      ev.add_delta_i64("block_x", block_x);
      ev.add_delta_i64("waves", waves);
      ev.add_delta_bool("vec4", vec4);
      ev.add_delta_i64("lds_bytes", lds_bytes);
      append_pass_event(func, ev);
    });
  }

private:
  ::tenon::amd::AmdTargetSpec spec_;
  ::tenon::amd::CompileOptions opts_;
};

// ---------------------------------------------------------------------------
// 6. Scalar & SLP Contiguity / Vectorization Analysis (amd.kb_scalar_plan)
// ---------------------------------------------------------------------------

enum class StrideKind {
  ZeroUniform = 0,
  UnitContiguous = 1,
  StridedOrAffine = 2,
  IrregularGather = 3,
};

struct OffsetPattern {
  StrideKind kind = StrideKind::IrregularGather;
  int64_t arange_len = 0;
  bool unit_linear_on_arange = false;
  bool safe_idx32 = true;
};

OffsetPattern classify_offset_expr(Value val, int depth,
                                   llvm::DenseMap<Value, OffsetPattern> &memo) {
  auto it = memo.find(val);
  if (it != memo.end())
    return it->second;

  OffsetPattern res;
  if (depth > 24 || !val) {
    memo[val] = res;
    return res;
  }

  if (auto arg = mlir::dyn_cast<BlockArgument>(val)) {
    // Function scalar argument or scf.for induction variable is uniform across the
    // vector tile lane dimension -> stride 0 relative to tl.arange!
    res.kind = StrideKind::ZeroUniform;
    res.safe_idx32 = !(arg.getType().isInteger(64));
    memo[val] = res;
    return res;
  }

  Operation *def = val.getDefiningOp();
  if (!def) {
    memo[val] = res;
    return res;
  }

  if (mlir::isa<arith::ConstantOp, thl::ProgramIdOp,
                thl::NumProgramsOp>(def)) {
    res.kind = StrideKind::ZeroUniform;
    res.safe_idx32 = !val.getType().isInteger(64);
    memo[val] = res;
    return res;
  }

  if (auto lds = mlir::dyn_cast<thl::LoadOp>(def)) {
    if (!mlir::isa<RankedTensorType>(lds.getResult().getType())) {
      OffsetPattern op_p = classify_offset_expr(lds.getOffset(), depth + 1, memo);
      if (op_p.kind == StrideKind::ZeroUniform) {
        res.kind = StrideKind::ZeroUniform;
        res.safe_idx32 = !val.getType().isInteger(64);
        memo[val] = res;
        return res;
      }
    }
  }

  if (auto ar = mlir::dyn_cast<thl::ArangeOp>(def)) {
    res.kind = StrideKind::UnitContiguous;
    res.arange_len = std::max<int64_t>(1, ar.getEnd() - ar.getStart());
    res.unit_linear_on_arange = true;
    res.safe_idx32 = true;
    memo[val] = res;
    return res;
  }

  if (auto sp = mlir::dyn_cast<thl::SplatOp>(def)) {
    OffsetPattern in = classify_offset_expr(sp.getInput(), depth + 1, memo);
    res.kind = (in.kind == StrideKind::ZeroUniform) ? StrideKind::ZeroUniform
                                                    : StrideKind::IrregularGather;
    res.safe_idx32 = in.safe_idx32;
    memo[val] = res;
    return res;
  }

  if (auto ex = mlir::dyn_cast<arith::ExtSIOp>(def)) {
    res = classify_offset_expr(ex.getIn(), depth + 1, memo);
    res.safe_idx32 = false;
    memo[val] = res;
    return res;
  }
  if (auto exu = mlir::dyn_cast<arith::ExtUIOp>(def)) {
    res = classify_offset_expr(exu.getIn(), depth + 1, memo);
    res.safe_idx32 = false;
    memo[val] = res;
    return res;
  }
  if (auto ic = mlir::dyn_cast<arith::IndexCastOp>(def)) {
    res = classify_offset_expr(ic.getIn(), depth + 1, memo);
    memo[val] = res;
    return res;
  }
  if (auto tr = mlir::dyn_cast<arith::TruncIOp>(def)) {
    res = classify_offset_expr(tr.getIn(), depth + 1, memo);
    res.safe_idx32 = true;
    memo[val] = res;
    return res;
  }

  if (auto add = mlir::dyn_cast<arith::AddIOp>(def)) {
    OffsetPattern lhs = classify_offset_expr(add.getLhs(), depth + 1, memo);
    OffsetPattern rhs = classify_offset_expr(add.getRhs(), depth + 1, memo);
    if (lhs.kind == StrideKind::UnitContiguous &&
        rhs.kind == StrideKind::ZeroUniform) {
      res = lhs;
    } else if (rhs.kind == StrideKind::UnitContiguous &&
               lhs.kind == StrideKind::ZeroUniform) {
      res = rhs;
    } else if (lhs.kind == StrideKind::ZeroUniform &&
               rhs.kind == StrideKind::ZeroUniform) {
      res.kind = StrideKind::ZeroUniform;
    } else {
      res.kind = StrideKind::StridedOrAffine;
    }
    res.safe_idx32 = lhs.safe_idx32 && rhs.safe_idx32 && !val.getType().isInteger(64);
    memo[val] = res;
    return res;
  }

  if (auto sub = mlir::dyn_cast<arith::SubIOp>(def)) {
    OffsetPattern lhs = classify_offset_expr(sub.getLhs(), depth + 1, memo);
    OffsetPattern rhs = classify_offset_expr(sub.getRhs(), depth + 1, memo);
    if (lhs.kind == StrideKind::UnitContiguous &&
        rhs.kind == StrideKind::ZeroUniform) {
      res = lhs;
    } else if (lhs.kind == StrideKind::ZeroUniform &&
               rhs.kind == StrideKind::ZeroUniform) {
      res.kind = StrideKind::ZeroUniform;
    } else {
      res.kind = StrideKind::StridedOrAffine;
    }
    res.safe_idx32 = lhs.safe_idx32 && rhs.safe_idx32 && !val.getType().isInteger(64);
    memo[val] = res;
    return res;
  }

  if (auto mul = mlir::dyn_cast<arith::MulIOp>(def)) {
    OffsetPattern lhs = classify_offset_expr(mul.getLhs(), depth + 1, memo);
    OffsetPattern rhs = classify_offset_expr(mul.getRhs(), depth + 1, memo);
    auto cl = extract_const_int(mul.getLhs());
    auto cr = extract_const_int(mul.getRhs());
    if (lhs.kind == StrideKind::ZeroUniform &&
        rhs.kind == StrideKind::ZeroUniform) {
      res.kind = StrideKind::ZeroUniform;
    } else if ((cr && *cr == 1 && lhs.kind == StrideKind::UnitContiguous) ||
               (cl && *cl == 1 && rhs.kind == StrideKind::UnitContiguous)) {
      res = (cr && *cr == 1) ? lhs : rhs;
    } else {
      res.kind = StrideKind::StridedOrAffine;
    }
    res.safe_idx32 = lhs.safe_idx32 && rhs.safe_idx32 && !val.getType().isInteger(64);
    memo[val] = res;
    return res;
  }

  if (mlir::isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
                arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp, arith::AndIOp,
                arith::OrIOp>(def)) {
    // Check if all operands are uniform across lanes; otherwise non-unit strided.
    bool all_zero = true;
    bool s32 = !val.getType().isInteger(64);
    for (Value opnd : def->getOperands()) {
      OffsetPattern p = classify_offset_expr(opnd, depth + 1, memo);
      if (p.kind != StrideKind::ZeroUniform)
        all_zero = false;
      s32 = s32 && p.safe_idx32;
    }
    res.kind = all_zero ? StrideKind::ZeroUniform : StrideKind::StridedOrAffine;
    res.safe_idx32 = s32;
    memo[val] = res;
    return res;
  }

  memo[val] = res;
  return res;
}

struct ScalarAnalysisResult {
  bool should_annotate = false;
  bool has_reduce = false;
  bool has_scf_for = false;
  bool has_scf_if = false;
  bool has_atomic = false;
  bool all_idx32 = false;
  bool all_loads_contiguous = true;
  bool all_stores_contiguous = true;
  bool has_rank_ge2_tensor = false;
  int64_t load_count = 0;
  int64_t store_count = 0;
  int64_t max_tile_elems = 1;
  int64_t min_ptr_elem_bytes = 4;
  int64_t max_ptr_elem_bytes = 4;
  int64_t vec_width = 1;
  int64_t block_x = 256;
  bool fast_math = true;
  std::string branch = "scalar_slp_vec1";
  std::string reason = "non_contiguous_or_reduction";
};

bool is_macro_op_only_func(func::FuncOp func) {
  if (func->hasAttr("amd.kb_gemm_schedule") ||
      func->hasAttr("amd.kb_conv_schedule") ||
      func->hasAttr("amd.kb_rn_schedule") ||
      func->hasAttr("tenon.reduce_axis") ||
      func->hasAttr("tenon.moe_aux"))
    return true;
  bool has_macro = false;
  bool has_scalar_mem = false;
  func.walk([&](Operation *op) {
    if (mlir::isa<thl::TileMatmulOp, thl::ImplicitGemmConvOp,
                  thl::FlashAttentionOp, thl::OnlineSoftmaxOp,
                  thl::WelfordNormOp, thl::PoolOp, thl::RowScanOp,
                  thl::FusedLossOp, thl::GroupedGemmOp,
                  thl::QuantDotOp>(op))
      has_macro = true;
    if (mlir::isa<thl::LoadOp, thl::StoreOp, thl::AtomicAddOp>(op))
      has_scalar_mem = true;
  });
  return has_macro && !has_scalar_mem;
}

ScalarAnalysisResult analyze_scalar_func(func::FuncOp func,
                                         const CdnaArchParams &arch,
                                         const ::tenon::amd::CompileOptions &opts) {
  ScalarAnalysisResult s;
  if (is_macro_op_only_func(func))
    return s;
  s.should_annotate = true;
  s.fast_math = opts.fast_math;
  if (auto ov_fm = parse_override_bool(opts, "scalar", "fast_math"))
    s.fast_math = *ov_fm;

  llvm::DenseMap<Value, OffsetPattern> memo;
  bool saw_any_non_unit = false;
  bool saw_any_offset = false;
  bool saw_explicit_i64_idx = false;
  int64_t math_op_count = 0;

  // Analyze tensor ranks and element bytes from function body.
  s.min_ptr_elem_bytes = 8;
  s.max_ptr_elem_bytes = 1;
  for (BlockArgument arg : func.getArguments()) {
    if (mlir::isa<MemRefType>(arg.getType())) {
      int64_t eb = elem_bytes_from_mlir_type(arg.getType());
      s.min_ptr_elem_bytes = std::min(s.min_ptr_elem_bytes, eb);
      s.max_ptr_elem_bytes = std::max(s.max_ptr_elem_bytes, eb);
    }
  }
  if (s.max_ptr_elem_bytes < s.min_ptr_elem_bytes) {
    s.min_ptr_elem_bytes = 4;
    s.max_ptr_elem_bytes = 4;
  }

  func.walk([&](Operation *op) {
    for (Type res_ty : op->getResultTypes()) {
      if (auto rt = mlir::dyn_cast<RankedTensorType>(res_ty)) {
        if (rt.getRank() >= 2)
          s.has_rank_ge2_tensor = true;
        int64_t tot = 1;
        for (int64_t d : rt.getShape()) {
          if (d > 0)
            tot *= d;
        }
        s.max_tile_elems = std::max(s.max_tile_elems, tot);
      }
    }

    if (mlir::isa<thl::ReduceOp>(op))
      s.has_reduce = true;
    else if (mlir::isa<scf::ForOp>(op))
      s.has_scf_for = true;
    else if (mlir::isa<scf::IfOp>(op))
      s.has_scf_if = true;
    else if (mlir::isa<math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op,
                       math::SqrtOp, math::RsqrtOp, math::TanhOp, math::ErfOp,
                       math::PowFOp, math::FmaOp>(op))
      ++math_op_count;

    if (auto ld = mlir::dyn_cast<thl::LoadOp>(op)) {
      ++s.load_count;
      saw_any_offset = true;
      OffsetPattern p = classify_offset_expr(ld.getOffset(), 0, memo);
      if (p.kind == StrideKind::UnitContiguous) {
        s.max_tile_elems = std::max(s.max_tile_elems, p.arange_len);
      } else if (!mlir::isa<RankedTensorType>(ld.getResult().getType()) &&
                 p.kind == StrideKind::ZeroUniform) {
        // Uniform scalar load hoisted outside vectorized loop preserves unit vector contiguity.
      } else {
        s.all_loads_contiguous = false;
        saw_any_non_unit = true;
      }
      if (!p.safe_idx32)
        saw_explicit_i64_idx = true;
    } else if (auto st = mlir::dyn_cast<thl::StoreOp>(op)) {
      ++s.store_count;
      saw_any_offset = true;
      OffsetPattern p = classify_offset_expr(st.getOffset(), 0, memo);
      if (p.kind == StrideKind::UnitContiguous) {
        s.max_tile_elems = std::max(s.max_tile_elems, p.arange_len);
      } else {
        s.all_stores_contiguous = false;
        saw_any_non_unit = true;
      }
      if (!p.safe_idx32)
        saw_explicit_i64_idx = true;
    } else if (mlir::isa<thl::AtomicAddOp>(op)) {
      s.has_atomic = true;
      saw_any_offset = true;
    }
  });

  // Check func-level idx32 argument markers + offset expressions.
  s.all_idx32 = are_all_args_idx32_safe(func) && !saw_explicit_i64_idx;

  // Choose Wave64-aligned block_x for CDNA2/CDNA3.
  int64_t candidate_bx = 256;
  if (auto blk_hint = get_func_i64_hint(func, "tenon.block_x")) {
    candidate_bx = *blk_hint;
  } else if (s.has_reduce && !s.has_rank_ge2_tensor) {
    if (s.has_scf_for && s.max_tile_elems >= 512) {
      candidate_bx = 256;
    } else if (!s.has_scf_for && s.max_tile_elems >= 2048 &&
               is_power_of_two(s.max_tile_elems)) {
      candidate_bx = 512;
    } else if (!s.has_scf_for && s.max_tile_elems == 1024) {
      candidate_bx = 256; // 1:1 256 x float4 match for 1024-elem tile reduces (e.g. argmax).
    } else if (s.max_tile_elems >= 512 && s.max_tile_elems <= 1024 &&
               is_power_of_two(s.max_tile_elems)) {
      candidate_bx = 256;
    } else if (s.max_tile_elems >= 128 && s.max_tile_elems <= 256) {
      candidate_bx = (arch.wave_size == 64 && !arch.is_cdna3) ? 128 : 64;
    } else if (s.max_tile_elems > 0 && s.max_tile_elems < 128) {
      candidate_bx = 64;
    } else {
      candidate_bx = 256;
    }
  } else if (!s.has_rank_ge2_tensor && s.max_tile_elems > 0 &&
             s.max_tile_elems < 256) {
    candidate_bx = 64;
  }
  if (math_op_count > 12 && candidate_bx > 256)
    candidate_bx = 256; // Avoid register pressure drop across CU.
  if (auto ov_bx = parse_override_i64(opts, "scalar", "block_x"))
    candidate_bx = *ov_bx;
  s.block_x = clamp_i64(round_up_wave64(candidate_bx, arch.wave_size),
                        arch.wave_size, 1024);

  // SLP vector width planning: 128-bit load/store packing (`vec_width == 4`)
  // requires contiguous unit-stride 1D patterns, alignment >= 4 * elem_bytes,
  // clean packable element width (<= 4 bytes), and full Wave64 lane utilization.
  const int64_t req_align = std::min<int64_t>(16, s.max_ptr_elem_bytes * 4);
  const bool align_ok_v4 = are_all_ptr_args_aligned(func, req_align);
  const bool runtime_guarded_vec4 = !has_explicit_sub_align(func, req_align);
  const bool full_wave_vec4 = (s.max_tile_elems >= s.block_x * 4);
  const bool full_wave_vec2 = (s.max_tile_elems >= s.block_x * 2);
  const bool shape_ok_v4 =
      !s.has_rank_ge2_tensor && !s.has_reduce && !s.has_scf_for && !s.has_atomic &&
      saw_any_offset && !saw_any_non_unit && s.all_loads_contiguous &&
      s.all_stores_contiguous && s.max_ptr_elem_bytes <= 4 &&
      s.max_tile_elems >= 4 && (s.max_tile_elems % 4) == 0;

  if (shape_ok_v4 && full_wave_vec4 && (align_ok_v4 || runtime_guarded_vec4)) {
    s.vec_width = 4;
    s.branch = "slp_vec4_128bit";
    s.reason = align_ok_v4 ? "contiguous_unit_stride_16B_aligned_1d"
                           : "contiguous_unit_stride_runtime_guarded_vec4";
  } else if (shape_ok_v4 && full_wave_vec2 && are_all_ptr_args_aligned(func, s.max_ptr_elem_bytes * 2)) {
    s.vec_width = 2;
    s.branch = "slp_vec2_64bit";
    s.reason = "contiguous_unit_stride_8B_aligned_1d";
  } else if (!s.has_rank_ge2_tensor && s.has_reduce && s.has_scf_for) {
    s.vec_width = 1;
    s.branch = "loop_wave64_reduce";
    s.reason = "scf_for_with_wave64_reduction";
  } else if (s.has_reduce) {
    s.vec_width = 1;
    s.branch = "wave64_row_or_tile_reduce";
    s.reason = "reduction_blocks_slp_store_packing";
  } else if (s.has_scf_for) {
    s.vec_width = 1;
    s.branch = "scalar_loop_lane";
    s.reason = "scf_for_lane_execution";
  } else {
    s.vec_width = 1;
    s.branch = "scalar_slp_vec1";
    s.reason = align_ok_v4 ? "non_unit_or_multi_dim_offset"
                           : "pointer_alignment_below_vector_threshold";
  }

  if (auto ov_vw = parse_override_i64(opts, "scalar", "vec_width")) {
    s.vec_width = clamp_i64(*ov_vw, 1, 4);
    if (s.vec_width == 3)
      s.vec_width = 2;
  }
  return s;
}

class AmdKbSlpAnalysisPass
    : public PassWrapper<AmdKbSlpAnalysisPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmdKbSlpAnalysisPass)

  AmdKbSlpAnalysisPass(const ::tenon::amd::AmdTargetSpec &spec,
                       const ::tenon::amd::CompileOptions &opts)
      : spec_(spec), opts_(opts) {}
  AmdKbSlpAnalysisPass(const AmdKbSlpAnalysisPass &other) = default;

  llvm::StringRef getArgument() const final { return "amd-kb-slp-analysis"; }
  llvm::StringRef getDescription() const final {
    return "Analyze contiguity, idx32 safety, and CDNA2/3 SLP vec4 vectorization for scalar kernels";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    scf::SCFDialect, memref::MemRefDialect, tensor::TensorDialect,
                    thl::TenonHLDialect>();
  }

  void runOnOperation() final {
    ModuleOp mod = getOperation();
    const CdnaArchParams arch = extract_arch_params(spec_);
    mod.walk([&](func::FuncOp func) {
      ScalarAnalysisResult s = analyze_scalar_func(func, arch, opts_);
      if (!s.should_annotate)
        return;

      Builder b(func.getContext());
      SmallVector<NamedAttribute, 8> attrs;
      attrs.push_back(b.getNamedAttr("block_x", b.getI64IntegerAttr(s.block_x)));
      attrs.push_back(
          b.getNamedAttr("vec_width", b.getI64IntegerAttr(s.vec_width)));
      attrs.push_back(b.getNamedAttr("all_idx32", b.getBoolAttr(s.all_idx32)));
      attrs.push_back(b.getNamedAttr("has_reduce", b.getBoolAttr(s.has_reduce)));
      attrs.push_back(
          b.getNamedAttr("has_scf_for", b.getBoolAttr(s.has_scf_for)));
      attrs.push_back(b.getNamedAttr("fast_math", b.getBoolAttr(s.fast_math)));
      func->setAttr("amd.kb_scalar_plan", b.getDictionaryAttr(attrs));

      PassEventBuilder ev("amd-kb-slp-analysis");
      ev.set_triggered(true);
      ev.set_ir_mutated(true);
      ev.set_branch(s.branch);
      ev.set_reason(s.reason);
      ev.add_feature_i64("loads", s.load_count);
      ev.add_feature_i64("stores", s.store_count);
      ev.add_feature_i64("max_tile_elems", s.max_tile_elems);
      ev.add_feature_bool("all_loads_contiguous", s.all_loads_contiguous);
      ev.add_feature_bool("all_stores_contiguous", s.all_stores_contiguous);
      ev.add_feature_bool("has_reduce", s.has_reduce);
      ev.add_feature_bool("has_scf_for", s.has_scf_for);
      ev.add_delta_i64("block_x", s.block_x);
      ev.add_delta_i64("vec_width", s.vec_width);
      ev.add_delta_bool("all_idx32", s.all_idx32);
      ev.add_delta_bool("fast_math", s.fast_math);
      append_pass_event(func, ev);
    });
  }

private:
  ::tenon::amd::AmdTargetSpec spec_;
  ::tenon::amd::CompileOptions opts_;
};

} // namespace

namespace tenon::amd {

std::unique_ptr<mlir::Pass>
createAmdKbGemmSchedulePass(const AmdTargetSpec &spec,
                            const CompileOptions &opts) {
  return std::make_unique<AmdKbGemmSchedulePass>(spec, opts);
}

std::unique_ptr<mlir::Pass>
createAmdKbConvSchedulePass(const AmdTargetSpec &spec,
                            const CompileOptions &opts) {
  return std::make_unique<AmdKbConvSchedulePass>(spec, opts);
}

std::unique_ptr<mlir::Pass>
createAmdKbReduceNormSchedulePass(const AmdTargetSpec &spec,
                                  const CompileOptions &opts) {
  return std::make_unique<AmdKbReduceNormSchedulePass>(spec, opts);
}

std::unique_ptr<mlir::Pass>
createAmdKbSlpAnalysisPass(const AmdTargetSpec &spec,
                           const CompileOptions &opts) {
  return std::make_unique<AmdKbSlpAnalysisPass>(spec, opts);
}

} // namespace tenon::amd

#endif // TENON_AMD_HAS_MLIR
