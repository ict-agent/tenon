#include "tenon-ascend950/TenonAscend950Pipeline.hpp"
#include "tenon-ascend950/Ascend950Passes.h"
#include "tenon-ascend950/PassTelemetry.h"
#include "AscAttentionRingEmitter.hpp"
#include "AscCubeAndMixEmitter.hpp"
#include "AscConvEmitter.hpp"
#include "AscVectorEmitter.hpp"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <cstring>
#include <regex>

namespace tenon::ascend950 {
namespace {
std::string printModule(mlir::ModuleOp mod) {
  std::string out; llvm::raw_string_ostream os(out); mod.print(os); os.flush(); return out;
}
mlir::func::FuncOp findEntryFunc(mlir::ModuleOp mod) {
  mlir::func::FuncOp fb;
  for (auto fn : mod.getOps<mlir::func::FuncOp>()) {
    if (fn.empty()) continue;
    if (auto k = fn->getAttrOfType<mlir::BoolAttr>("tenon.kernel"); k && k.getValue()) return fn;
    if (!fb) fb = fn;
  }
  return fb;
}
CompileOptions parseOptionsJson(const char *json) {
  CompileOptions opts;
  if (!json || json[0] == '\0') return opts;
  std::string s(json); std::smatch m;
  if (std::regex_search(s, m, std::regex(R"RE("vector_mode"\s*:\s*"(auto|simd|simt)")RE"))) opts.vector_mode = m[1].str();
  if (std::regex_search(s, m, std::regex(R"RE("simt_threads"\s*:\s*(\d+))RE"))) opts.simt_threads = std::stoll(m[1].str());
  if (std::regex_search(s, m, std::regex(R"RE("forced_stages"\s*:\s*(\d+))RE"))) opts.forced_stages = std::stoll(m[1].str());
  if (std::regex_search(s, m, std::regex(R"RE("disable_nz_bridge"\s*:\s*(true|1))RE"))) opts.disable_nz_bridge = true;
  if (std::regex_search(s, m, std::regex(R"RE("forced_l1_stages"\s*:\s*(\d+))RE"))) opts.forced_l1_stages = std::stoll(m[1].str());
  if (std::regex_search(s, m, std::regex(R"RE("disable_bm_promote"\s*:\s*(true|1))RE"))) opts.disable_bm_promote = true;
  if (std::regex_search(s, m, std::regex(R"RE("disable_fixpipe_relu"\s*:\s*(true|1))RE"))) opts.disable_fixpipe_relu = true;
  if (std::regex_search(s, m, std::regex(R"RE("force_single_l0c"\s*:\s*(true|1))RE"))) opts.force_single_l0c = true;
  if (std::regex_search(s, m, std::regex(R"RE("disable_unit_flag"\s*:\s*(true|1))RE"))) opts.disable_unit_flag = true;
  if (std::regex_search(s, m, std::regex(R"RE("force_single_ub"\s*:\s*(true|1))RE"))) opts.force_single_ub = true;
  if (std::regex_search(s, m, std::regex(R"RE("epilogue_simt"\s*:\s*(true|1))RE"))) opts.epilogue_simt = true;
  if (std::regex_search(s, m, std::regex(R"RE("disable_bias_hoist"\s*:\s*(true|1))RE"))) opts.disable_bias_hoist = true;
  if (std::regex_search(s, m, std::regex(R"RE("disable_l2_swizzle"\s*:\s*(true|1))RE"))) opts.disable_l2_swizzle = true;
  if (std::regex_search(s, m, std::regex(R"RE("attn_depth1_serial"\s*:\s*(true|1))RE"))) opts.attn_depth1_serial = true;
  if (std::regex_search(s, m, std::regex(R"RE("attn_disable_unit_flag"\s*:\s*(true|1))RE"))) opts.attn_disable_unit_flag = true;
  if (std::regex_search(s, m, std::regex(R"RE("attn_disable_l1_prefetch"\s*:\s*(true|1))RE"))) opts.attn_disable_l1_prefetch = true;
  if (std::regex_search(s, m, std::regex(R"RE("attn_disable_fast_score_mod"\s*:\s*(true|1))RE"))) opts.attn_disable_fast_score_mod = true;
  return opts;
}
char *dupCString(const std::string &s) {
  char *buf = static_cast<char *>(std::malloc(s.size() + 1));
  if (buf) { std::memcpy(buf, s.data(), s.size()); buf[s.size()] = '\0'; }
  return buf;
}
} // namespace

CompileResult compile_mlir_to_asc(const std::string &mlir_text, const CompileOptions &opts) {
  CompileResult out;
  if (mlir_text.empty()) { out.error = "empty MLIR input"; return out; }

  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect, mlir::memref::MemRefDialect, mlir::tenon::hl::TenonHLDialect, mlir::tenon::kalgebra::KAlgebraDialect>();
  mlir::MLIRContext ctx(registry); ctx.loadAllAvailableDialects();

  std::string diagLog;
  mlir::ScopedDiagnosticHandler diagHandler(&ctx, [&](mlir::Diagnostic &d) {
    llvm::raw_string_ostream os(diagLog); d.print(os); os << "\n"; return mlir::success();
  });

  auto mod = mlir::parseSourceString<mlir::ModuleOp>(mlir_text, &ctx);
  if (!mod) { out.error = diagLog.empty() ? "failed to parse MLIR module" : diagLog; return out; }
  if (mlir::failed(mlir::verify(*mod))) { out.error = diagLog.empty() ? "MLIR module verification failed" : diagLog; return out; }

  bool hasAbl = opts.forced_l1_stages > 0 || opts.disable_bm_promote || opts.disable_fixpipe_relu ||
                opts.force_single_l0c || opts.disable_unit_flag || opts.force_single_ub ||
                opts.epilogue_simt || opts.disable_bias_hoist || opts.disable_l2_swizzle ||
                opts.attn_depth1_serial || opts.attn_disable_unit_flag ||
                opts.attn_disable_l1_prefetch || opts.attn_disable_fast_score_mod;
  if (hasAbl) {
    if (auto entryFn = findEntryFunc(*mod)) {
      mlir::OpBuilder ab(&ctx);
      entryFn->setAttr("ascend950.ablation_opts", ab.getDictionaryAttr({
          ab.getNamedAttr("forced_l1_stages", ab.getI64IntegerAttr(opts.forced_l1_stages)),
          ab.getNamedAttr("disable_bm_promote", ab.getBoolAttr(opts.disable_bm_promote)),
          ab.getNamedAttr("disable_fixpipe_relu", ab.getBoolAttr(opts.disable_fixpipe_relu)),
          ab.getNamedAttr("force_single_l0c", ab.getBoolAttr(opts.force_single_l0c)),
          ab.getNamedAttr("disable_unit_flag", ab.getBoolAttr(opts.disable_unit_flag)),
          ab.getNamedAttr("force_single_ub", ab.getBoolAttr(opts.force_single_ub)),
          ab.getNamedAttr("epilogue_simt", ab.getBoolAttr(opts.epilogue_simt)),
          ab.getNamedAttr("disable_bias_hoist", ab.getBoolAttr(opts.disable_bias_hoist)),
          ab.getNamedAttr("disable_l2_swizzle", ab.getBoolAttr(opts.disable_l2_swizzle)),
          ab.getNamedAttr("attn_depth1_serial", ab.getBoolAttr(opts.attn_depth1_serial)),
          ab.getNamedAttr("attn_disable_unit_flag", ab.getBoolAttr(opts.attn_disable_unit_flag)),
          ab.getNamedAttr("attn_disable_l1_prefetch", ab.getBoolAttr(opts.attn_disable_l1_prefetch)),
          ab.getNamedAttr("attn_disable_fast_score_mod", ab.getBoolAttr(opts.attn_disable_fast_score_mod)),
      }));
    }
  }

  PassTelemetryCollector telemetry;
  mlir::PassManager pm(&ctx);
  if (opts.enable_telemetry) pm.addInstrumentation(std::make_unique<Ascend950TelemetryInstrumentation>(telemetry));
  pm.addPass(mlir::tenon::ascend950::createAscend950SemanticLiftPass());
  pm.addPass(mlir::tenon::createStructurePruningPass());
  pm.addPass(mlir::tenon::createContiguityVec4Pass());
  pm.addPass(mlir::tenon::ascend950::createAscend950RegionPartitionPass());
  pm.addPass(mlir::tenon::ascend950::createAscend950L2TileAndSchedulePass());
  pm.addPass(mlir::tenon::ascend950::createAscend950UbCapacityPass(opts.vector_mode));
  pm.addPass(mlir::tenon::ascend950::createAscend950GeneralVectorLowerPass(opts.vector_mode));
  pm.addPass(mlir::tenon::ascend950::createAscend950GeneralCubeLowerPass());
  pm.addPass(mlir::tenon::ascend950::createAscend950LayoutLatticePass(opts.disable_nz_bridge));
  pm.addPass(mlir::tenon::ascend950::createAscend950ScheduleVerifierPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  if (mlir::failed(pm.run(*mod))) { out.error = diagLog.empty() ? "MLIR pass pipeline failed" : diagLog; out.telemetry_json = telemetry.toJson(); return out; }
  out.post_ir = printModule(*mod);

  auto entry = findEntryFunc(*mod);
  if (!entry) { out.error = "no non-empty func.func found in MLIR module"; return out; }

  auto sched = entry->getAttrOfType<mlir::DictionaryAttr>("ascend950.schedule");
  bool isCube = entry->hasAttr("ascend950.cube_plan") ||
                (sched && sched.getAs<mlir::StringAttr>("core_kind") && sched.getAs<mlir::StringAttr>("core_kind").getValue() == "cube");
  bool isAttnRing = entry->hasAttr("ascend950.layout_plan");

  auto t0 = std::chrono::steady_clock::now();
  auto dwConvPlan = (!isCube && !isAttnRing) ? entry->getAttrOfType<mlir::DictionaryAttr>("ascend950.conv_plan") : mlir::DictionaryAttr();
  EmitterResult emitted = isAttnRing ? emitAscAttentionRingKernel(entry)
                                     : (isCube ? emitAscCubeAndMixKernel(entry)
                                               : (dwConvPlan ? emitAscConvKernel(entry, entry->getAttrOfType<mlir::DictionaryAttr>("ascend950.region_plan"), entry->getAttrOfType<mlir::DictionaryAttr>("ascend950.cube_plan"), dwConvPlan)
                                                             : emitAscVectorKernel(entry)));
  auto emitUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
  if (!emitted.ok) { out.error = emitted.error; out.telemetry_json = telemetry.toJson(); return out; }

  PassEvent ev;
  ev.pass = isAttnRing ? "AscAttentionRingEmitter" : (isCube ? "AscCubeEmitter" : "AscVectorEmitter");
  ev.triggered = true; ev.decision_branch = emitted.decision_branch; ev.reason = emitted.reason;
  ev.features_json = emitted.features_json; ev.elapsed_us = emitUs;
  telemetry.addEvent(std::move(ev));
  telemetry.setHeader(entry.getSymName().str(), emitted.op_family, emitted.backend_path);

  out.ok = true; out.asc_source = std::move(emitted.asc_source); out.meta_json = std::move(emitted.meta_json);
  out.telemetry_json = telemetry.toJson();
  return out;
}
} // namespace tenon::ascend950

extern "C" {
int tenon_ascend950_compile_mlir(const char *mlir_text, const char *options_json, char **out_asc,
                                 char **out_meta_json, char **out_telemetry_json, char **out_err) {
  if (out_asc) *out_asc = nullptr;
  if (out_meta_json) *out_meta_json = nullptr;
  if (out_telemetry_json) *out_telemetry_json = nullptr;
  if (out_err) *out_err = nullptr;
  if (!mlir_text) { if (out_err) *out_err = tenon::ascend950::dupCString("null mlir_text"); return 1; }
  auto res = tenon::ascend950::compile_mlir_to_asc(mlir_text, tenon::ascend950::parseOptionsJson(options_json));
  if (out_telemetry_json && !res.telemetry_json.empty()) *out_telemetry_json = tenon::ascend950::dupCString(res.telemetry_json);
  if (!res.ok) { if (out_err) *out_err = tenon::ascend950::dupCString(res.error); return 2; }
  if (out_asc) *out_asc = tenon::ascend950::dupCString(res.asc_source);
  if (out_meta_json) *out_meta_json = tenon::ascend950::dupCString(res.meta_json);
  return 0;
}
void tenon_ascend950_free_str(char *ptr) { std::free(ptr); }
} // extern "C"
