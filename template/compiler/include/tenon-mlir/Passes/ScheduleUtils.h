#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>

namespace mlir::tenon {

inline std::optional<int64_t> lookupConstexprInt(func::FuncOp fn, StringRef name) {
  if (auto d = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
    if (auto a = d.get(name)) {
      if (auto b = mlir::dyn_cast<BoolAttr>(a)) return b.getValue() ? 1 : 0;
      if (auto ia = mlir::dyn_cast<IntegerAttr>(a)) return ia.getInt();
    }
  }
  if (auto ia = fn->getAttrOfType<IntegerAttr>(("tenon." + name).str())) return ia.getInt();
  return std::nullopt;
}

inline std::optional<double> lookupConstexprDouble(func::FuncOp fn, StringRef name) {
  if (auto d = fn->getAttrOfType<DictionaryAttr>("tenon.constexprs")) {
    if (auto a = d.get(name)) {
      if (auto fa = mlir::dyn_cast<FloatAttr>(a)) return fa.getValueAsDouble();
      if (auto ia = mlir::dyn_cast<IntegerAttr>(a)) return static_cast<double>(ia.getInt());
    }
  }
  return std::nullopt;
}

inline int64_t resolvePosConstexpr(func::FuncOp fn, std::initializer_list<StringRef> names, int64_t fallback) {
  for (StringRef name : names)
    if (!name.empty())
      if (auto v = lookupConstexprInt(fn, name); v && *v > 0) return *v;
  return fallback;
}

inline std::optional<int64_t> resolveConstInt(Value v) {
  for (int d = 0; d < 8 && v; ++d) {
    if (auto arg = mlir::dyn_cast<BlockArgument>(v)) {
      if (Block *owner = arg.getOwner()) {
        if (auto fn = mlir::dyn_cast_or_null<func::FuncOp>(owner->getParentOp());
            fn && owner == &fn.front()) {
          if (auto attr = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "tenon.const_val"))
            return attr.getInt();
        }
      }
      return std::nullopt;
    }
    Operation *op = v.getDefiningOp();
    if (!op) return std::nullopt;
    if (auto cst = mlir::dyn_cast<arith::ConstantOp>(op))
      if (auto ia = mlir::dyn_cast<IntegerAttr>(cst.getValue())) return ia.getInt();
    if (!mlir::isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp>(op)) return std::nullopt;
    v = op->getOperand(0);
  }
  return std::nullopt;
}

inline int64_t dimAt(ArrayRef<int64_t> arr, int64_t idx, int64_t fallback) {
  if (arr.empty())
    return fallback;
  if (arr.size() == 1)
    return arr[0];
  return (idx >= 0 && static_cast<size_t>(idx) < arr.size()) ? arr[idx] : fallback;
}

inline int64_t fitDivisor(int64_t threads, int64_t block) {
  int64_t r = std::max<int64_t>(1, std::min(threads, block));
  while (r > 1 && (block % r) != 0) --r;
  return r;
}

inline bool factorSgGrid(int64_t bm, int64_t bn, int64_t numSg, int64_t maxThreads,
                         int64_t &sgMOut, int64_t &sgNOut, int64_t &tmOut, int64_t &tnOut,
                         int64_t maxFragsCap = 1024) {
  if (bm < 8 || (bm % 8) || bn < 8 || (bn % 8) || numSg <= 0 || numSg * 32 > maxThreads) return false;
  int64_t m8 = bm / 8, n8 = bn / 8;
  for (int64_t tier : {int64_t(16), int64_t(32), int64_t(1024)}) {
    int64_t maxFrags = std::min(tier, maxFragsCap), bestScore = std::numeric_limits<int64_t>::max();
    bool found = false;
    for (int64_t gm = 1; gm <= numSg; ++gm) {
      if (numSg % gm) continue;
      int64_t gn = numSg / gm;
      if ((m8 % gm) || (n8 % gn)) continue;
      int64_t tm = m8 / gm, tn = n8 / gn;
      if (tm * tn > maxFrags) continue;
      int64_t score = (tm + tn) * 16 + std::abs(tm - tn) * 2 + (tm >= tn ? 0 : 1);
      if (score < bestScore) { bestScore = score; sgMOut = gm; sgNOut = gn; tmOut = tm; tnOut = tn; found = true; }
    }
    if (found) return true;
    if (tier >= maxFragsCap) break;
  }
  return false;
}

} // namespace mlir::tenon
