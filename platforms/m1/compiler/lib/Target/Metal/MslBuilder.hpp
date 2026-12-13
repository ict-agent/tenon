#pragma once

#include "tenon-m1/TenonM1Pipeline.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace tenon::m1::detail {

struct BuiltinUsage {
  bool gid = false;
  bool npg = false;
  bool tid = false;
  bool tid3 = false;
  bool lane = false;
  bool sgid = false;
};

class MslBuilder {
public:
  void indent() { indentLevel_ += 1; }
  void dedent() {
    if (indentLevel_ > 0)
      indentLevel_ -= 1;
  }

  void line(const std::string &text) {
    for (int i = 0; i < indentLevel_; ++i)
      body_ << "  ";
    body_ << text << "\n";
  }

  void raw(const std::string &text) { body_ << text; }
  void blank() { body_ << "\n"; }

  void requireAtomicF32() { needAtomicF32_ = true; }
  void requireErf() { needErf_ = true; }
  void requireTanh() { needTanh_ = true; }
  void requireNanMinMax() { needNanMinMax_ = true; }
  void requireSimdNanMax() {
    needNanMinMax_ = true;
    needSimdNanMax_ = true;
  }
  void requireLseMerge() {
    needNanMinMax_ = true;
    needLseMerge_ = true;
  }
  void requireSimdgroupMatrix() { needSimdgroupMatrix_ = true; }
  void requireMma2F32() {
    needSimdgroupMatrix_ = true;
    needMma2F32_ = true;
  }
  void requireMma2F16() {
    needSimdgroupMatrix_ = true;
    needMma2F16_ = true;
  }
  void requireWelford() { needWelford_ = true; }
  void requireSumTg() { needSumTg_ = true; }
  void requireMaxTg() { needMaxTg_ = true; }

  std::string bodyStr() const { return body_.str(); }
  std::string finish() const;

private:
  std::ostringstream body_;
  int indentLevel_ = 0;
  bool needAtomicF32_ = false;
  bool needErf_ = false;
  bool needTanh_ = false;
  bool needNanMinMax_ = false;
  bool needSimdNanMax_ = false;
  bool needLseMerge_ = false;
  bool needSimdgroupMatrix_ = false;
  bool needMma2F32_ = false;
  bool needMma2F16_ = false;
  bool needWelford_ = false;
  bool needSumTg_ = false;
  bool needMaxTg_ = false;
};

struct SgmmTileConfig {
  uint32_t bm = 64;
  uint32_t bn = 64;
  uint32_t bk = 16;
  uint32_t numSg = 4;
  uint32_t tgThreads = 128;
  uint32_t sgM = 2;
  uint32_t sgN = 2;
  uint32_t tm = 4;
  uint32_t tn = 4;
  uint32_t padA = 4;
  uint32_t padB = 4;
  uint32_t aLd = 20;
  uint32_t bLd = 68;
  uint32_t sbElems = 0;
  uint32_t smemBytes = 0;
  bool bNativeT = false;
  bool isF16 = false;
};

struct EpilogueStep {
  std::string op;
  double param0 = 0.0;
  double param1 = 0.0;
  int64_t argIdx = -1;
};

ScalarDType mlirTypeToScalarDType(mlir::Type ty);
std::string scalarDTypeToMsl(ScalarDType dt);
std::string mlirElemTypeToMsl(mlir::Type ty);
std::string mlirVecTypeToMsl(mlir::Type elemTy, int64_t vecWidth);
std::string mlirUnsignedTypeToMsl(mlir::Type elemTy, int64_t vecWidth = 1);

std::string formatFloatLiteral(double value, bool isF16);
std::string formatExactFloatLiteral(double value);
std::string formatIntLiteral(int64_t value, mlir::Type ty);
std::string formatConstantAttr(mlir::Attribute attr, mlir::Type ty,
                               int64_t vecWidth = 1);

bool isMemRefArgWritable(mlir::BlockArgument arg);
int64_t getArgAlignment(mlir::func::FuncOp funcOp, unsigned argIdx);
int64_t getArgDivisibility(mlir::func::FuncOp funcOp, unsigned argIdx);
bool isArgIdx32Safe(mlir::func::FuncOp funcOp, unsigned argIdx);
std::optional<int64_t> getArgConstVal(mlir::func::FuncOp funcOp,
                                      unsigned argIdx);
std::optional<int64_t> lookupConstexprInt(mlir::func::FuncOp funcOp,
                                          llvm::StringRef name);
uint32_t resolvePosConstexpr(mlir::func::FuncOp funcOp,
                             std::initializer_list<llvm::StringRef> names,
                             uint32_t fallback);
std::optional<unsigned> resolvePtrArg(mlir::Value v);
std::optional<std::string>
resolveScalarLong(mlir::Value v, const std::vector<ParamSlot> &slots,
                  std::optional<int64_t> *constOut = nullptr);
std::string toLowerSnake(llvm::StringRef s);
std::vector<ParamSlot> buildParamSlots(mlir::func::FuncOp funcOp);
void emitKernelSignature(MslBuilder &b, const std::string &entryName,
                         const std::vector<ParamSlot> &slots,
                         const BuiltinUsage &builtins,
                         uint32_t maxThreadsPerTg = 0);

std::string reduceIdentityExpr(llvm::StringRef kind, mlir::Type elemTy);
std::string reduceCombineExpr(llvm::StringRef kind, const std::string &lhs,
                              const std::string &rhs);
std::string simdReduceCall(llvm::StringRef kind, const std::string &expr);

bool computeSgmmTileConfig(uint32_t bm, uint32_t bn, uint32_t bk,
                           uint32_t numSg, bool isF16, bool bNativeT,
                           uint32_t extraSramBytes, uint32_t maxSramBytes,
                           SgmmTileConfig &out, std::string &err,
                           uint32_t padOverride = UINT32_MAX);
void emitSgmmLaneCoords(MslBuilder &b, const SgmmTileConfig &cfg);
void emitSgmmMma2Compute(MslBuilder &b, const SgmmTileConfig &cfg,
                         const std::string &saName = "t_sa",
                         const std::string &sbName = "t_sb",
                         bool pipeKs = false);

std::string emitEpilogueDag(const std::vector<std::string> &dagOps,
                            const std::string &inputExpr, MslBuilder &b,
                            int64_t vecWidth = 1);
bool parseEpilogueAttr(mlir::func::FuncOp funcOp,
                       std::vector<EpilogueStep> &out);
void emitEpilogueDag(MslBuilder &b, const std::vector<EpilogueStep> &steps,
                     const std::string &valVar, const std::string &colExpr,
                     const std::string &elemIdxExpr,
                     const std::vector<ParamSlot> &slots);

std::string deviceVec4LoadExpr(const std::string &vecTy,
                               const std::string &packedVecTy,
                               const std::string &addrExpr, bool aligned16,
                               bool constFirst = false);
std::string deviceVec4LoadExpr(mlir::Type elemTy, const std::string &ptrExpr,
                               const std::string &idxExpr, bool aligned16,
                               bool constFirst = false);
std::string deviceVec4StoreExpr(mlir::Type elemTy, const std::string &ptrExpr,
                                const std::string &idxExpr,
                                const std::string &valExpr, bool aligned16);

} // namespace tenon::m1::detail
