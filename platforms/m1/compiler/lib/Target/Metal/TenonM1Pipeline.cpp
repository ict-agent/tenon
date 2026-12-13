#include "tenon-m1/TenonM1Pipeline.hpp"
#include "tenon-m1/M1Passes.h"
#include "MslKAlgebraAttnTranslator.hpp"
#include "MslOnlineAttnLifter.hpp"
#include "MslKAlgebraConvTranslator.hpp"
#include "MslKAlgebraGemmTranslator.hpp"
#include "MslReduceNormTranslator.hpp"
#include "MslScalarTranslator.hpp"
#include "MslTelemetry.hpp"

#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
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
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace tenon::m1 {

namespace {

using detail::BackendTelemetry;
using detail::JsonObj;
using detail::jsonEscape;

static std::string printModule(mlir::ModuleOp module) {
  std::string out;
  llvm::raw_string_ostream os(out);
  module.print(os);
  os.flush();
  return out;
}

static mlir::func::FuncOp findKernelEntry(mlir::ModuleOp module) {
  mlir::func::FuncOp fallback;
  for (auto funcOp : module.getOps<mlir::func::FuncOp>()) {
    if (funcOp.empty())
      continue;
    if (auto k = funcOp->getAttrOfType<mlir::BoolAttr>("tenon.kernel");
        k && k.getValue()) {
      return funcOp;
    }
    if (!fallback)
      fallback = funcOp;
  }
  return fallback;
}

static int64_t countOps(mlir::Operation *root) {
  int64_t n = 0;
  root->walk([&](mlir::Operation *) { ++n; });
  return n;
}

static size_t hashOpText(mlir::Operation *root) {
  std::string s;
  llvm::raw_string_ostream os(s);
  root->print(os);
  os.flush();
  return static_cast<size_t>(llvm::hash_value(llvm::StringRef(s)));
}

static std::string dictAttrToJson(mlir::DictionaryAttr dict) {
  if (!dict) return "{}";
  JsonObj j;
  for (mlir::NamedAttribute na : dict) {
    llvm::StringRef k = na.getName().strref();
    mlir::Attribute v = na.getValue();
    if (auto b = mlir::dyn_cast<mlir::BoolAttr>(v)) {
      j.boolean(k.str(), b.getValue());
    } else if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(v)) {
      j.i64(k.str(), i.getInt());
    } else if (auto f = mlir::dyn_cast<mlir::FloatAttr>(v)) {
      j.f64(k.str(), f.getValueAsDouble());
    } else if (auto s = mlir::dyn_cast<mlir::StringAttr>(v)) {
      j.str(k.str(), s.getValue().str());
    }
  }
  return j.finish();
}

struct PassEventRecord {
  std::string pass;
  bool triggered = false;
  bool ir_mutated = false;
  std::string decision_branch;
  std::string reason;
  std::string features_json = "{}";
  std::string ir_delta_json = "{}";
  int64_t elapsed_us = 0;
};

class TenonPassTelemetryInstrumentation : public mlir::PassInstrumentation {
public:
  explicit TenonPassTelemetryInstrumentation(std::vector<PassEventRecord> &events)
      : events_(events) {}

  void runBeforePass(mlir::Pass *pass, mlir::Operation *op) override {
    (void)pass;
    beforeOps_ = countOps(op);
    beforeHash_ = hashOpText(op);
    start_ = std::chrono::steady_clock::now();
  }

  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override {
    auto end = std::chrono::steady_clock::now();
    int64_t elapsedUs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start_).count();
    int64_t afterOps = countOps(op);
    size_t afterHash = hashOpText(op);
    bool mutated = (afterHash != beforeHash_);

    std::string passName = pass->getArgument().empty()
                               ? pass->getName().str()
                               : pass->getArgument().str();

    mlir::func::FuncOp entry;
    if (auto mod = mlir::dyn_cast<mlir::ModuleOp>(op)) {
      entry = findKernelEntry(mod);
    } else if (auto fn = mlir::dyn_cast<mlir::func::FuncOp>(op)) {
      entry = fn;
    }

    PassEventRecord rec;
    rec.pass = passName;
    rec.ir_mutated = mutated;
    rec.elapsed_us = elapsedUs;

    JsonObj delta;
    delta.i64("ops_before", beforeOps_)
         .i64("ops_after", afterOps)
         .i64("ops_delta", afterOps - beforeOps_);

    if (passName == "tenon-contiguity-vec4" && entry) {
      int64_t vw = 1;
      if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.vec_width"))
        vw = a.getInt();
      int64_t memOps = 0, vecOps = 0;
      entry.walk([&](mlir::Operation *o) {
        if (auto ld = mlir::dyn_cast<mlir::tenon::hl::LoadOp>(o)) {
          ++memOps;
          if (ld.getVecWidth() > 1) ++vecOps;
        } else if (auto st = mlir::dyn_cast<mlir::tenon::hl::StoreOp>(o)) {
          ++memOps;
          if (st.getVecWidth() > 1) ++vecOps;
        }
      });
      rec.triggered = (vw > 1 || vecOps > 0);
      if (memOps == 0) {
        rec.decision_branch = "no_tensor_mem_ops";
        rec.reason = "kernel has no tenon_hl.load/store ops";
      } else if (vw == 4) {
        rec.decision_branch = "vec4_aligned";
        rec.reason = "all tensor mem ops proved 16B aligned contiguous vec4";
      } else if (vw == 2) {
        rec.decision_branch = "vec2_aligned";
        rec.reason = "tensor mem ops proved 8B aligned contiguous vec2";
      } else {
        rec.decision_branch = "vec1_scalar";
        rec.reason = vecOps > 0 ? "partial_vec_clamped_to_1" : "no_aligned_contiguous_1d_vec";
      }
      JsonObj fj;
      fj.i64("vec_width", vw).i64("tensor_mem_ops", memOps).i64("vectorized_mem_ops", vecOps);
      rec.features_json = fj.finish();
      delta.i64("vec_width", vw);
    } else if (passName == "tenon-m1-matmul-schedule" && entry) {
      bool hasMatmul = false;
      bool isGrouped = false, isQuant = false;
      entry.walk([&](mlir::Operation *o) {
        if (mlir::isa<mlir::tenon::hl::DotOp>(o)) hasMatmul = true;
        if (mlir::isa<mlir::tenon::hl::GroupedGemmOp>(o)) { hasMatmul = true; isGrouped = true; }
        if (mlir::isa<mlir::tenon::hl::QuantDotOp>(o)) { hasMatmul = true; isQuant = true; }
      });
      auto sched = entry->getAttrOfType<mlir::DictionaryAttr>("kalgebra.schedule");
      rec.triggered = hasMatmul && static_cast<bool>(sched);
      if (rec.triggered) {
        int64_t stages = 1, sram = 0;
        if (auto a = sched.getAs<mlir::IntegerAttr>("stages")) stages = a.getInt();
        if (auto a = sched.getAs<mlir::IntegerAttr>("sram_bytes")) sram = a.getInt();
        if (isGrouped) rec.decision_branch = "grouped_gemm_sgmm";
        else if (isQuant) rec.decision_branch = "quant_dot_sgmm";
        else rec.decision_branch = (stages >= 2) ? "dot_sgmm_db" : "dot_sgmm_sb";
        rec.reason = "kalgebra.schedule attached for matmul op";
        rec.features_json = dictAttrToJson(sched);
        delta.i64("stages", stages).i64("sram_bytes", sram);
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no dot/grouped_gemm/quant_dot op";
      }
    } else if (passName == "tenon-m1-conv-schedule" && entry) {
      bool hasConv = false;
      entry.walk([&](mlir::tenon::hl::ImplicitGemmConvOp) { hasConv = true; });
      auto sched = entry->getAttrOfType<mlir::DictionaryAttr>("kalgebra.schedule");
      rec.triggered = hasConv && static_cast<bool>(sched);
      if (rec.triggered) {
        std::string fam = "std";
        if (auto a = sched.getAs<mlir::StringAttr>("family")) fam = a.getValue().str();
        if (fam == "dw2d") {
          std::string var = "direct";
          if (auto a = sched.getAs<mlir::StringAttr>("variant")) var = a.getValue().str();
          rec.decision_branch = "conv_dw2d_" + var;
        } else if (fam == "wino4x3") {
          int64_t wm = 11;
          if (auto a = sched.getAs<mlir::IntegerAttr>("wino_mode")) wm = a.getInt();
          rec.decision_branch = "conv_wino4x3_m" + std::to_string(wm);
        } else if (fam == "wino2x3") {
          rec.decision_branch = "conv_wino2x3";
        } else if (fam == "ct") {
          bool fuseSw = false, halo = false, wBlk8 = false;
          if (auto a = sched.getAs<mlir::BoolAttr>("fuse_sw")) fuseSw = a.getValue();
          if (auto a = sched.getAs<mlir::BoolAttr>("halo")) halo = a.getValue();
          if (auto a = sched.getAs<mlir::BoolAttr>("w_blk8")) wBlk8 = a.getValue();
          rec.decision_branch = fuseSw ? "conv_ct_halo_fuse_sw"
                                       : (halo ? "conv_ct_halo"
                                               : (wBlk8 ? "conv_ct_wblk8" : "conv_ct_direct"));
        } else {
          bool pw = false;
          if (auto a = sched.getAs<mlir::BoolAttr>("is_pointwise")) pw = a.getValue();
          rec.decision_branch = pw ? "conv_std_pointwise" : "conv_std_implicit_gemm";
        }
        rec.reason = "kalgebra.schedule attached for implicit_gemm_conv";
        rec.features_json = dictAttrToJson(sched);
        if (auto a = sched.getAs<mlir::IntegerAttr>("sram_bytes"))
          delta.i64("sram_bytes", a.getInt());
        if (auto a = sched.getAs<mlir::IntegerAttr>("tg_threads"))
          delta.i64("tg_threads", a.getInt());
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no implicit_gemm_conv op";
      }
    } else if (passName == "tenon-m1-attn-schedule" && entry) {
      bool hasFa = false;
      entry.walk([&](mlir::tenon::hl::FlashAttentionOp) { hasFa = true; });
      auto sched = entry->getAttrOfType<mlir::DictionaryAttr>("kalgebra.schedule");
      rec.triggered = hasFa && static_cast<bool>(sched);
      if (rec.triggered) {
        std::string sc = "split_m_sgmm";
        if (auto a = sched.getAs<mlir::StringAttr>("schedule")) sc = a.getValue().str();
        rec.decision_branch = "attn_" + sc;
        rec.reason = "kalgebra.schedule attached for flash_attention";
        rec.features_json = dictAttrToJson(sched);
        if (auto a = sched.getAs<mlir::IntegerAttr>("sram_bytes"))
          delta.i64("sram_bytes", a.getInt());
        if (auto a = sched.getAs<mlir::IntegerAttr>("tg_threads"))
          delta.i64("tg_threads", a.getInt());
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no flash_attention op";
      }
    } else if (passName == "tenon-algebraic-norm-fold" && entry) {
      bool hasSm = false, hasWn = false;
      std::string wnKind;
      entry.walk([&](mlir::Operation *o) {
        if (mlir::isa<mlir::tenon::hl::OnlineSoftmaxOp>(o)) hasSm = true;
        if (auto wn = mlir::dyn_cast<mlir::tenon::hl::WelfordNormOp>(o)) {
          hasWn = true;
          wnKind = wn.getKind().str();
        }
      });
      rec.triggered = mutated || hasSm || hasWn;
      if (hasWn) {
        int64_t sb = 0, tg = 32;
        if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.sram_bytes")) sb = a.getInt();
        if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.tg_threads")) tg = a.getInt();
        rec.decision_branch = (wnKind == "rms_norm" && sb == 0)
                                  ? "rms_norm_0sram_avoid_cliff"
                                  : ("norm_" + wnKind + "_scheduled");
        rec.reason = "welford_norm scheduled against occupancy cliff";
        JsonObj fj;
        fj.str("kind", wnKind).i64("sram_bytes", sb).i64("tg_threads", tg);
        rec.features_json = fj.finish();
        delta.i64("sram_bytes", sb).i64("tg_threads", tg);
      } else if (hasSm) {
        rec.decision_branch = "online_softmax_scheduled";
        rec.reason = "online_softmax scheduled";
      } else if (mutated) {
        rec.decision_branch = "epilogue_identity_folded";
        rec.reason = "algebraic epilogue identities folded";
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no norm/softmax/foldable epilogue";
      }
    } else if (passName == "tenon-structure-pruning" && entry) {
      auto pv = entry->getAttrOfType<mlir::BoolAttr>("tenon.pruned_verified");
      rec.triggered = static_cast<bool>(pv && pv.getValue());
      if (rec.triggered) {
        std::string pk = "unknown";
        if (auto a = entry->getAttrOfType<mlir::StringAttr>("tenon.prune_kind"))
          pk = a.getValue().str();
        rec.decision_branch = "pruned_" + pk;
        if (auto a = entry->getAttrOfType<mlir::StringAttr>("tenon.prune_rule"))
          rec.reason = a.getValue().str();
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no tenon_hl.structure_prune op";
      }
    } else if (passName == "tenon-epilogue-cost-fusion" && entry) {
      auto fd = entry->getAttrOfType<mlir::StringAttr>("tenon.fusion_decision");
      rec.triggered = static_cast<bool>(fd);
      if (rec.triggered) {
        rec.decision_branch = fd.getValue().str();
        rec.reason = "epilogue SRAM cost evaluated";
        if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.effective_sram_bytes")) {
          JsonObj fj; fj.i64("effective_sram_bytes", a.getInt());
          rec.features_json = fj.finish();
          delta.i64("sram_bytes", a.getInt());
        }
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no tenon_hl.epilogue_fuse op";
      }
    } else if (passName == "tenon-occupancy-cliff-cost" && entry) {
      int64_t sb = 0;
      bool withinCliff = true;
      if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.sram_bytes")) sb = a.getInt();
      if (auto a = entry->getAttrOfType<mlir::BoolAttr>("tenon.within_occupancy_cliff"))
        withinCliff = a.getValue();
      rec.triggered = true;
      rec.decision_branch = (sb == 0) ? "zero_sram_full_occupancy"
                                      : (withinCliff ? "within_occupancy_cliff"
                                                     : "exceeds_occupancy_cliff_half_occ");
      rec.reason = "estimated static SRAM checked against M1 16KB cliff / 32KB limit";
      JsonObj fj;
      fj.i64("sram_bytes", sb).i64("occupancy_cliff_bytes", 16384).boolean("within_occupancy_cliff", withinCliff);
      rec.features_json = fj.finish();
      delta.i64("sram_bytes", sb);
    } else {
      rec.triggered = mutated;
      rec.decision_branch = mutated ? "ir_simplified" : "noop";
      rec.reason = mutated ? "upstream MLIR pass transformed IR" : "IR unchanged";
    }

    rec.ir_delta_json = delta.finish();
    events_.push_back(std::move(rec));
  }

private:
  std::vector<PassEventRecord> &events_;
  int64_t beforeOps_ = 0;
  size_t beforeHash_ = 0;
  std::chrono::steady_clock::time_point start_;
};

static std::string buildTelemetryJson(const std::string &target,
                                      const std::string &kernelName,
                                      const LaunchSpec &launchSpec,
                                      const std::string &mslSource,
                                      const std::vector<PassEventRecord> &events,
                                      const BackendTelemetry &backend) {
  int64_t mslLines = 0;
  for (char c : mslSource) {
    if (c == '\n') ++mslLines;
  }

  std::ostringstream arr;
  arr << '[';
  bool first = true;
  auto emitEvent = [&](const PassEventRecord &e) {
    if (!first) arr << ',';
    first = false;
    JsonObj ej;
    ej.str("pass", e.pass)
      .boolean("triggered", e.triggered)
      .boolean("ir_mutated", e.ir_mutated)
      .str("decision_branch", e.decision_branch)
      .str("reason", e.reason)
      .i64("elapsed_us", e.elapsed_us)
      .raw("features", e.features_json.empty() ? "{}" : e.features_json)
      .raw("ir_delta", e.ir_delta_json.empty() ? "{}" : e.ir_delta_json);
    arr << ej.finish();
  };
  for (const auto &e : events) emitEvent(e);

  // Append backend translator decision as final event.
  PassEventRecord be;
  be.pass = backend.translator.empty() ? "MslBackendTranslator" : backend.translator;
  be.triggered = true;
  be.ir_mutated = true;
  be.decision_branch = backend.decision_branch.empty() ? "unknown" : backend.decision_branch;
  be.reason = backend.reason;
  be.features_json = backend.features_json.empty() ? "{}" : backend.features_json;
  JsonObj bd;
  bd.u64("tg_x", launchSpec.tg_x)
    .u64("tg_y", launchSpec.tg_y)
    .u64("tg_z", launchSpec.tg_z)
    .u64("vec_width", launchSpec.vec_width)
    .i64("msl_lines", mslLines);
  be.ir_delta_json = bd.finish();
  emitEvent(be);
  arr << ']';

  JsonObj launch;
  launch.u64("tg_x", launchSpec.tg_x)
        .u64("tg_y", launchSpec.tg_y)
        .u64("tg_z", launchSpec.tg_z)
        .u64("threadgroup_mem_bytes", launchSpec.threadgroup_mem_bytes)
        .u64("vec_width", launchSpec.vec_width)
        .boolean("fast_math", launchSpec.fast_math);

  JsonObj root;
  root.i64("schema_version", 1)
      .str("target", target)
      .str("kernel_name", kernelName)
      .str("op_family", backend.op_family.empty() ? "unknown" : backend.op_family)
      .str("backend_path", backend.backend_path.empty() ? "unknown" : backend.backend_path)
      .raw("launch_spec", launch.finish())
      .raw("pass_events", arr.str());
  return root.finish();
}

} // namespace

CompiledMSL compile_mlir_to_msl(const std::string &mlir_text,
                                const CompileOptions &opts) {
  CompiledMSL result;

  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                  mlir::math::MathDialect, mlir::scf::SCFDialect,
                  mlir::memref::MemRefDialect, mlir::tensor::TensorDialect,
                  mlir::tenon::hl::TenonHLDialect,
                  mlir::tenon::kalgebra::KAlgebraDialect>();

  mlir::MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects(false);
  ctx.loadAllAvailableDialects();

  std::string diagBuf;
  llvm::raw_string_ostream diagStream(diagBuf);
  mlir::ScopedDiagnosticHandler diagHandler(
      &ctx, [&](mlir::Diagnostic &diag) -> mlir::LogicalResult {
        diag.print(diagStream);
        diagStream << "\n";
        for (const auto &note : diag.getNotes()) {
          diagStream << "  note: ";
          note.print(diagStream);
          diagStream << "\n";
        }
        diagStream.flush();
        return mlir::success();
      });

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_text, &ctx);
  if (!module) {
    result.error =
        diagBuf.empty() ? "failed to parse MLIR module" : diagBuf;
    return result;
  }

  result.pre_ir = printModule(*module);

  if (opts.verify_ir && mlir::failed(mlir::verify(*module))) {
    result.error =
        diagBuf.empty() ? "pre-pass MLIR verification failed" : diagBuf;
    return result;
  }

  // Optional diagnostic vec_width override for A/B optimal-pass probing.
  if (auto vwOv = detail::lookupPassOverride(opts.pass_overrides, "vec_width")) {
    if (auto entryPre = findKernelEntry(*module)) {
      int64_t vwVal = std::stoll(*vwOv);
      mlir::OpBuilder ob(&ctx);
      entryPre->setAttr("tenon.vec_width_hint", ob.getI64IntegerAttr(vwVal));
    }
  }

  std::string targetName = opts.target.empty() ? std::string("m1") : opts.target;
  std::vector<PassEventRecord> passEvents;

  mlir::PassManager pm(&ctx);
  pm.enableVerifier(opts.verify_ir);
  pm.addInstrumentation(std::make_unique<TenonPassTelemetryInstrumentation>(passEvents));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::tenon::createContiguityVec4Pass());
  pm.addPass(mlir::tenon::createM1MatmulSchedulePass(targetName));
  pm.addPass(mlir::tenon::createM1ConvSchedulePass(targetName));
  pm.addPass(mlir::tenon::createM1AttnSchedulePass(targetName));
  pm.addPass(mlir::tenon::createAlgebraicNormFoldPass(targetName));
  pm.addPass(mlir::tenon::createStructurePruningPass());
  pm.addPass(mlir::tenon::createEpilogueCostFusionPass(targetName));
  pm.addPass(mlir::tenon::createOccupancyCliffCostPass(targetName));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  if (mlir::failed(pm.run(*module))) {
    result.error = diagBuf.empty() ? "MLIR PassManager failed" : diagBuf;
    return result;
  }

  result.post_ir = printModule(*module);

  if (opts.verify_ir && mlir::failed(mlir::verify(*module))) {
    result.error =
        diagBuf.empty() ? "post-pass MLIR verification failed" : diagBuf;
    return result;
  }

  mlir::func::FuncOp entry = findKernelEntry(*module);
  if (!entry) {
    result.error = "no non-empty kernel func.func found in MLIR module";
    return result;
  }

  detail::TranslateResult tr;
  if (auto conv = detail::tryTranslateKAlgebraConvFunc(entry, opts)) {
    tr = std::move(*conv);
  } else if (auto attn = detail::tryTranslateKAlgebraAttnFunc(entry, opts)) {
    tr = std::move(*attn);
  } else if (auto lifted = detail::tryLiftOnlineAttentionFunc(entry, opts)) {
    tr = std::move(*lifted);
  } else if (auto gemm = detail::tryTranslateKAlgebraGemmFunc(entry, opts)) {
    tr = std::move(*gemm);
  } else if (auto fused = detail::tryTranslateReduceNormFunc(entry, opts)) {
    tr = std::move(*fused);
  } else {
    tr = detail::translateFuncToMsl(entry, opts);
  }
  if (!tr.ok) {
    result.error = tr.error;
    return result;
  }

  result.ok = true;
  result.msl_source = std::move(tr.msl_source);
  result.launch_spec = std::move(tr.launch_spec);
  result.telemetry_json = buildTelemetryJson(
      targetName, result.launch_spec.entry_name, result.launch_spec,
      result.msl_source, passEvents, tr.telemetry);
  return result;
}

} // namespace tenon::m1
