#pragma once
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/StringRef.h"
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace tenon::ascend950 {
struct EmitterResult {
  bool ok = false;
  std::string asc_source, meta_json, op_family = "unknown", backend_path = "unknown";
  std::string decision_branch = "unknown", reason, features_json = "{}", error;
};

class AscCodeBuilder {
public:
  void line(const std::string &s = "") {
    if (!s.empty()) { for (int i = 0; i < indent_; ++i) os_ << "  "; os_ << s; }
    os_ << "\n";
  }
  void open(const std::string &header) { line(header + " {"); ++indent_; }
  void close(const std::string &suffix = "") { if (indent_ > 0) --indent_; line("}" + suffix); }
  std::string str() const { return os_.str(); }
private:
  std::ostringstream os_;
  int indent_ = 0;
};

inline int64_t alignUpBytes(int64_t v, int64_t a) { return ((v + a - 1) / a) * a; }
inline int64_t alignDownBytes(int64_t v, int64_t a) { return (v / a) * a; }

inline std::string sanitizeIdent(llvm::StringRef raw) {
  std::string out; out.reserve(raw.size() + 2);
  for (char c : raw) out += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  return (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) ? ("k_" + out) : out;
}

inline std::string fmtFloat(double v) {
  std::ostringstream os; os << std::setprecision(9) << v; std::string s = os.str();
  if (s.find_first_of(".eE") == std::string::npos) s += ".0";
  return s + "f";
}

inline std::string mlirElemToAscType(mlir::Type t) {
  if (auto sh = mlir::dyn_cast<mlir::ShapedType>(t)) t = sh.getElementType();
  if (mlir::isa<mlir::Float8E4M3FNType>(t)) return "fp8_e4m3fn_t";
  if (mlir::isa<mlir::Float8E5M2Type>(t)) return "fp8_e5m2_t";
  return t.isF32()?"float":t.isF16()?"half":t.isBF16()?"bfloat16_t":t.isUnsignedInteger(8)?"uint8_t":t.isInteger(8)?"int8_t":t.isInteger(16)?"int16_t":t.isInteger(32)?"int32_t":t.isInteger(64)?"int64_t":"float";
}
inline int64_t mlirElemBytes(mlir::Type t) {
  if (auto sh = mlir::dyn_cast<mlir::ShapedType>(t)) t = sh.getElementType();
  if (mlir::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type>(t)) return 1;
  return (t.isF16() || t.isBF16() || t.isInteger(16)) ? 2 : (t.isInteger(8) || t.isInteger(1)) ? 1 : (t.isF64() || t.isInteger(64)) ? 8 : 4;
}

inline std::string l2LoadModeToEnum(int64_t c) {
  return c==1?"asc_load_l2_cache_mode::NORMAL_LAST_VICTIM":c==2?"asc_load_l2_cache_mode::NORMAL_PERSISTENT":c==4?"asc_load_l2_cache_mode::NOTALLOC_KEEP":c==5?"asc_load_l2_cache_mode::NOTALLOC_CLEAN":c==6?"asc_load_l2_cache_mode::NOTALLOC_DROP":"asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM";
}
inline std::string l2StoreModeToEnum(int64_t c) {
  return c==1?"asc_store_l2_cache_mode::NORMAL_LAST_VICTIM":c==2?"asc_store_l2_cache_mode::NORMAL_PERSISTENT":(c==4||c==5)?"asc_store_l2_cache_mode::NOTALLOC_CLEAN":c==12?"asc_store_l2_cache_mode::WT_SHARE_FIRST_VICTIM":"asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM";
}

// Safe PK_B32 BF16/FP16 <-> FP32 register-vector helpers for __simd_vf__ (Law 7).
inline void emitBf16SimdHelpers(AscCodeBuilder &cb) {
  cb.line("__simd_callee__ inline vector_float phylon_load_bf16(__ubuf__ bfloat16_t* src, vector_bool mask) { vector_bfloat16_t raw = asc_loadalign_unpack(src); return asc_bfloat162float(raw, mask, ASC_POSITION_EVEN); }");
  cb.line("__simd_callee__ inline void phylon_store_bf16(__ubuf__ bfloat16_t* dst, vector_float src, vector_bool mask) { vector_bfloat16_t vbf = asc_float2bfloat16_rn(src, mask, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(vbf), mask); }");
}

inline void emitF16SimdHelpers(AscCodeBuilder &cb) {
  cb.line("__simd_callee__ inline vector_float phylon_load_f16(__ubuf__ half* src, vector_bool mask) { vector_half raw = asc_loadalign_unpack(src); return asc_half2float(raw, mask, ASC_POSITION_EVEN); }");
  cb.line("__simd_callee__ inline void phylon_store_f16(__ubuf__ half* dst, vector_float src, vector_bool mask) { vector_half vh = asc_float2half_rn(src, mask, ASC_POSITION_EVEN); asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst), reinterpret_cast<vector_uint32_t>(vh), mask); }");
}
} // namespace tenon::ascend950
