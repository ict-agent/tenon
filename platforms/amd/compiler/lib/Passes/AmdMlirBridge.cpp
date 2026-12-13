#include "tenon-amd/AmdPasses.hpp"
#include "tenon-amd/AmdKbPasses.hpp"
#include "tenon-amd/AmdExtractedPasses.hpp"

#ifdef TENON_AMD_HAS_MLIR
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraDialect.h"
#include "tenon-mlir/Dialects/KAlgebra/KAlgebraOps.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLDialect.h"
#include "tenon-mlir/Dialects/TenonHL/TenonHLOps.h"
#include "tenon-mlir/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>
#endif

namespace tenon::amd {

#ifdef TENON_AMD_HAS_MLIR
namespace {

static std::string json_esc(std::string_view sv) {
  std::string out;
  out.reserve(sv.size() + 8);
  for (char c : sv) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

static bool has_override_flag(const CompileOptions &opts, const char *key) {
  auto it = opts.pass_overrides.find(key);
  if (it == opts.pass_overrides.end())
    return false;
  return it->second == "1" || it->second == "true" || it->second == "on";
}

static int64_t override_int_val(const CompileOptions &opts, const char *key,
                                int64_t def) {
  auto it = opts.pass_overrides.find(key);
  if (it == opts.pass_overrides.end())
    return def;
  char *endp = nullptr;
  long long v = std::strtoll(it->second.c_str(), &endp, 10);
  return (endp != it->second.c_str() && v > 0) ? static_cast<int64_t>(v) : def;
}

static mlir::func::FuncOp find_kernel_entry(mlir::ModuleOp module) {
  mlir::func::FuncOp fallback;
  for (auto func_op : module.getOps<mlir::func::FuncOp>()) {
    if (func_op.empty())
      continue;
    if (auto k = func_op->getAttrOfType<mlir::BoolAttr>("tenon.kernel");
        k && k.getValue()) {
      return func_op;
    }
    if (func_op.isPrivate())
      continue;
    if (!fallback)
      fallback = func_op;
  }
  return fallback;
}

static int64_t count_ops(mlir::Operation *root) {
  int64_t n = 0;
  root->walk([&](mlir::Operation *) { ++n; });
  return n;
}

static size_t hash_op_text(mlir::Operation *root) {
  std::string s;
  llvm::raw_string_ostream os(s);
  root->print(os);
  os.flush();
  return static_cast<size_t>(llvm::hash_value(llvm::StringRef(s)));
}

class AmdMlirTelemetryInstrumentation : public mlir::PassInstrumentation {
 public:
  AmdMlirTelemetryInstrumentation(std::vector<PassEventRecord> &events,
                                  std::string arch_name)
      : events_(events), arch_name_(std::move(arch_name)) {}

  void runBeforePass(mlir::Pass * /*pass*/, mlir::Operation *op) override {
    before_ops_ = count_ops(op);
    before_hash_ = hash_op_text(op);
    before_kb_events_ = 0;
    if (auto entry = resolve_entry(op)) {
      if (auto arr = entry->getAttrOfType<mlir::ArrayAttr>("tenon.pass_events"))
        before_kb_events_ = arr.size();
    }
    start_ = std::chrono::steady_clock::now();
  }

  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override {
    const auto end = std::chrono::steady_clock::now();
    const int64_t elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start_)
            .count();
    const int64_t after_ops = count_ops(op);
    const size_t after_hash = hash_op_text(op);
    const bool mutated = (after_hash != before_hash_);

    mlir::func::FuncOp entry = resolve_entry(op);
    if (entry) {
      if (auto arr = entry->getAttrOfType<mlir::ArrayAttr>("tenon.pass_events");
          arr && arr.size() > before_kb_events_) {
        auto extract_str_val = [](const std::string &j, const std::string &k) -> std::string {
          std::string pat = "\"" + k + "\":\"";
          size_t p = j.find(pat);
          if (p == std::string::npos) return "";
          p += pat.size();
          size_t e = p;
          while (e < j.size() && !(j[e] == '"' && j[e - 1] != '\\')) ++e;
          return j.substr(p, e - p);
        };
        auto extract_bool_val = [](const std::string &j, const std::string &k, bool def) -> bool {
          std::string pat = "\"" + k + "\":";
          size_t p = j.find(pat);
          if (p == std::string::npos) return def;
          p += pat.size();
          if (j.compare(p, 4, "true") == 0) return true;
          if (j.compare(p, 5, "false") == 0) return false;
          return def;
        };
        auto extract_obj_val = [](const std::string &j, const std::string &k) -> std::string {
          std::string pat = "\"" + k + "\":{";
          size_t p = j.find(pat);
          if (p == std::string::npos) return "{}";
          size_t s = p + pat.size() - 1;
          int depth = 0;
          bool in_str = false;
          for (size_t i = s; i < j.size(); ++i) {
            char c = j[i];
            if (c == '"' && (i == 0 || j[i - 1] != '\\')) in_str = !in_str;
            if (!in_str) {
              if (c == '{') ++depth;
              else if (c == '}' && --depth == 0) return j.substr(s, i - s + 1);
            }
          }
          return "{}";
        };
        for (size_t i = before_kb_events_; i < arr.size(); ++i) {
          if (auto sa = mlir::dyn_cast<mlir::StringAttr>(arr[i])) {
            const std::string js = sa.getValue().str();
            PassEventRecord r;
            r.pass = extract_str_val(js, "pass");
            if (r.pass.empty()) r.pass = pass->getName().str();
            r.triggered = extract_bool_val(js, "triggered", mutated);
            r.ir_mutated = extract_bool_val(js, "ir_mutated", mutated);
            r.elapsed_us = elapsed_us;
            r.decision_branch = extract_str_val(js, "decision_branch");
            r.reason = extract_str_val(js, "reason");
            r.features_json = extract_obj_val(js, "features");
            r.ir_delta_json = extract_obj_val(js, "ir_delta");
            events_.push_back(std::move(r));
          }
        }
        return;
      }
    }
    std::string pass_name = pass->getArgument().empty()
                                ? pass->getName().str()
                                : pass->getArgument().str();

    PassEventRecord rec;
    rec.pass = pass_name;
    rec.triggered = mutated;
    rec.ir_mutated = mutated;
    rec.elapsed_us = elapsed_us;
    rec.decision_branch = mutated ? "ir_transformed" : "no_change";
    rec.reason = mutated ? "MLIR pass transformed module" : "IR unchanged";

    std::ostringstream delta;
    delta << "{\"ops_before\":" << before_ops_
          << ",\"ops_after\":" << after_ops
          << ",\"ops_delta\":" << (after_ops - before_ops_);

    if (pass_name == "tenon-structure-pruning" && entry) {
      auto pv = entry->getAttrOfType<mlir::BoolAttr>("tenon.pruned_verified");
      rec.triggered = static_cast<bool>(pv && pv.getValue());
      std::string pkind = "dense";
      if (auto pk = entry->getAttrOfType<mlir::StringAttr>("tenon.prune_kind"))
        pkind = pk.getValue().str();
      rec.decision_branch =
          rec.triggered ? ("structural_pruned_" + pkind) : "dense_full";
      rec.reason = rec.triggered
                       ? "structural sparsity/causal pruning verified"
                       : "dense workload";
      rec.features_json = "{\"prune_kind\":\"" + json_esc(pkind) + "\"}";
    } else if (pass_name == "tenon-epilogue-cost-fusion" && entry) {
      bool has_epi = entry->hasAttr("tenon.fusion_decision") ||
                     entry->hasAttr("tenon.epilogue_fused") || mutated;
      rec.triggered = has_epi;
      std::string dec = "no_epilogue_fusion";
      if (auto fd =
              entry->getAttrOfType<mlir::StringAttr>("tenon.fusion_decision")) {
        dec = fd.getValue().str();
      }
      rec.decision_branch = has_epi ? dec : "no_epilogue_fusion";
      rec.reason = has_epi
                       ? "epilogue DAG evaluated under CDNA 32KiB LDS cliff"
                       : "no fusable epilogue ops";
      rec.features_json = "{\"fusion_decision\":\"" + json_esc(dec) + "\"}";
    } else if (pass_name == "tenon-algebraic-norm-fold" && entry) {
      bool has_sm = false;
      bool has_wn = false;
      std::string wn_kind;
      entry.walk([&](mlir::Operation *o) {
        if (mlir::isa<mlir::tenon::hl::OnlineSoftmaxOp>(o))
          has_sm = true;
        if (auto wn = mlir::dyn_cast<mlir::tenon::hl::WelfordNormOp>(o)) {
          has_wn = true;
          wn_kind = wn.getKind().str();
        }
      });
      rec.triggered = mutated || has_sm || has_wn;
      if (has_wn) {
        rec.decision_branch = "norm_" + wn_kind + "_scheduled";
        rec.reason = "welford_norm scheduled for CDNA wave64 reduction";
        rec.features_json = "{\"kind\":\"" + json_esc(wn_kind) + "\"}";
      } else if (has_sm) {
        rec.decision_branch = "online_softmax_scheduled";
        rec.reason = "online_softmax scheduled for CDNA single-pass wave64";
      } else if (mutated) {
        rec.decision_branch = "epilogue_identity_folded";
        rec.reason = "algebraic epilogue identities folded";
      } else {
        rec.decision_branch = "not_applicable";
        rec.reason = "no norm/softmax/foldable epilogue";
      }
    } else if (pass_name == "tenon-lower-to-kalgebra" && entry) {
      int64_t mma_count = 0;
      int64_t reg_red_count = 0;
      entry.walk([&](mlir::Operation *o) {
        if (mlir::isa<mlir::tenon::kalgebra::MmaAtomOp>(o))
          ++mma_count;
        if (mlir::isa<mlir::tenon::kalgebra::RegReduceOp>(o))
          ++reg_red_count;
      });
      bool reflected = entry->hasAttr("kalgebra.structure_prune") ||
                       entry->hasAttr("kalgebra.epilogue") ||
                       entry->hasAttr("kalgebra.grouped_offsets_guard") ||
                       entry->hasAttr("kalgebra.implicit_conv");
      rec.triggered = (mma_count > 0 || reg_red_count > 0 || reflected);
      rec.decision_branch = (mma_count > 0)
                                ? "kalgebra_mma_atom_lowered"
                                : ((reg_red_count > 0)
                                       ? "kalgebra_reg_reduce_lowered"
                                       : (reflected ? "kalgebra_contracts_reflected"
                                                    : "kalgebra_target_bound"));
      rec.reason = rec.triggered
                       ? "TenonHL ops lowered and reflected to CDNA KAlgebra"
                       : "CDNA target metadata attached";
      std::ostringstream fj;
      fj << "{\"mma_atoms\":" << mma_count
         << ",\"reg_reduces\":" << reg_red_count
         << ",\"contracts_reflected\":" << (reflected ? "true" : "false") << "}";
      rec.features_json = fj.str();
    } else if (pass_name == "tenon-contiguity-vec4" && entry) {
      int64_t vw = 1;
      if (auto a = entry->getAttrOfType<mlir::IntegerAttr>("tenon.vec_width"))
        vw = a.getInt();
      int64_t mem_ops = 0;
      int64_t vec_ops = 0;
      entry.walk([&](mlir::Operation *o) {
        if (auto ld = mlir::dyn_cast<mlir::tenon::hl::LoadOp>(o)) {
          ++mem_ops;
          if (ld.getVecWidth() > 1)
            ++vec_ops;
        } else if (auto st = mlir::dyn_cast<mlir::tenon::hl::StoreOp>(o)) {
          ++mem_ops;
          if (st.getVecWidth() > 1)
            ++vec_ops;
        }
      });
      rec.triggered = (vw > 1 || vec_ops > 0);
      if (mem_ops == 0) {
        rec.decision_branch = "no_tensor_mem_ops";
        rec.reason = "structured op without raw tenon_hl.load/store";
      } else if (vw == 4) {
        rec.decision_branch = "vec4_aligned";
        rec.reason = "16B-aligned contiguous float4/vec4 vectorization enabled";
      } else if (vw == 2) {
        rec.decision_branch = "vec2_aligned";
        rec.reason = "8B-aligned contiguous vec2 vectorization enabled";
      } else {
        rec.decision_branch = "vec1_scalar";
        rec.reason = "scalar fallback (unaligned, non-contiguous, or bf16)";
      }
      std::ostringstream fj;
      fj << "{\"vec_width\":" << vw << ",\"tensor_mem_ops\":" << mem_ops
         << ",\"vectorized_mem_ops\":" << vec_ops << "}";
      rec.features_json = fj.str();
      delta << ",\"vec_width\":" << vw;
    } else if (pass_name == "tenon-kalgebra-pipeline" && entry) {
      int64_t pipe_syncs = 0;
      entry.walk([&](mlir::tenon::kalgebra::PipeSyncOp) { ++pipe_syncs; });
      int64_t stg = 0;
      if (auto sa =
              entry->getAttrOfType<mlir::IntegerAttr>("tenon.pipeline_stages"))
        stg = sa.getInt();
      rec.triggered = (pipe_syncs > 0 || stg > 0);
      rec.decision_branch =
          (pipe_syncs > 0) ? "kalgebra_pipe_sync_scheduled"
                           : "kalgebra_pipeline_annotated";
      rec.reason = (pipe_syncs > 0)
                       ? "KAlgebra MMA stages scheduled with s_waitcnt barriers"
                       : "CDNA s_waitcnt pipeline metadata attached";
      std::ostringstream fj;
      fj << "{\"stages\":" << stg << ",\"pipe_syncs\":" << pipe_syncs << "}";
      rec.features_json = fj.str();
    } else if (pass_name == "tenon-occupancy-cliff-cost" && entry) {
      int64_t lds_bytes = 0;
      if (auto sb = entry->getAttrOfType<mlir::IntegerAttr>("tenon.sram_bytes"))
        lds_bytes = std::max(lds_bytes, sb.getInt());
      rec.triggered = true;
      bool over_cliff = (lds_bytes > 32768);
      bool over_hard = (lds_bytes > 65536);
      rec.decision_branch = over_hard
                                ? "exceeds_64kb_hard_limit"
                                : (over_cliff
                                       ? "over_32kb_cliff_1wgp"
                                       : "within_32kb_cliff_2wgp");
      rec.reason = over_cliff
                       ? "LDS > 32 KiB cliff (reduced occupancy on CDNA CU)"
                       : "LDS <= 32 KiB (high-occupancy preserved on " +
                             arch_name_ + ")";
      std::ostringstream fj;
      fj << "{\"lds_bytes\":" << lds_bytes
         << ",\"occupancy_cliff_bytes\":32768"
         << ",\"hard_lds_limit_bytes\":65536}";
      rec.features_json = fj.str();
      delta << ",\"lds_bytes\":" << lds_bytes;
    }

    delta << "}";
    rec.ir_delta_json = delta.str();
    events_.push_back(std::move(rec));
  }

 private:
  static mlir::func::FuncOp resolve_entry(mlir::Operation *op) {
    if (auto mod = mlir::dyn_cast<mlir::ModuleOp>(op))
      return find_kernel_entry(mod);
    if (auto fn = mlir::dyn_cast<mlir::func::FuncOp>(op))
      return fn;
    return nullptr;
  }

  std::vector<PassEventRecord> &events_;
  std::string arch_name_;
  int64_t before_ops_ = 0;
  size_t before_hash_ = 0;
  size_t before_kb_events_ = 0;
  std::chrono::steady_clock::time_point start_;
};

} // namespace

bool run_amd_kb_mlir_and_translate(
    const std::string &mlir_text, const AmdTargetSpec &spec,
    const CompileOptions &opts, std::vector<PassEventRecord> &events,
    std::string &pre_ir, std::string &post_ir, bool &handled_by_kb,
    const std::function<bool(mlir::func::FuncOp, std::string &)> &translate_cb,
    std::string &error) {
  handled_by_kb = false;
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                  mlir::math::MathDialect, mlir::scf::SCFDialect,
                  mlir::memref::MemRefDialect, mlir::tensor::TensorDialect,
                  mlir::tenon::hl::TenonHLDialect,
                  mlir::tenon::kalgebra::KAlgebraDialect>();
  mlir::MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects(false);
  ctx.loadAllAvailableDialects();

  std::string diag_buf;
  llvm::raw_string_ostream diag_os(diag_buf);
  mlir::ScopedDiagnosticHandler dh(&ctx, [&](mlir::Diagnostic &d) {
    d.print(diag_os);
    diag_os << "\n";
    for (const auto &note : d.getNotes()) {
      diag_os << "  note: ";
      note.print(diag_os);
      diag_os << "\n";
    }
    diag_os.flush();
    return mlir::success();
  });

  auto module = mlir::parseSourceString<mlir::ModuleOp>(mlir_text, &ctx);
  if (!module) {
    error = diag_buf.empty() ? "MLIR parse failed" : diag_buf;
    return false;
  }
  if (opts.verify_ir && mlir::failed(mlir::verify(*module))) {
    error = diag_buf.empty() ? "pre-pass MLIR verify failed" : diag_buf;
    return false;
  }

  mlir::func::FuncOp entry = find_kernel_entry(*module);
  if (!entry) {
    error = "missing kernel entry in MLIR module";
    return false;
  }

  handled_by_kb = true;
  if (opts.dump_ir) {
    pre_ir.clear();
    llvm::raw_string_ostream os(pre_ir);
    module->print(os);
    os.flush();
  }
  if (has_override_flag(opts, "disable_vec4")) {
    mlir::OpBuilder b(&ctx);
    entry->setAttr("tenon.vec_width_hint", b.getI64IntegerAttr(1));
  }

  bool arg0_f32 = false;
  if (entry && entry.getNumArguments() > 0) {
    if (auto mr = mlir::dyn_cast<mlir::MemRefType>(entry.getArgument(0).getType()))
      arg0_f32 = mr.getElementType().isF32();
  }
  bool has_f32_tile_matmul = false;
  (*module).walk([&](mlir::Operation *op) {
    if (auto tm = mlir::dyn_cast<mlir::tenon::hl::TileMatmulOp>(op)) {
      if (tm.getDtype() == "f32_f32")
        has_f32_tile_matmul = true;
    } else if (mlir::isa<mlir::tenon::hl::DotOp>(op)) {
      if (arg0_f32)
        has_f32_tile_matmul = true;
    }
  });

  const std::string target = std::string(spec.arch_name);
  const bool has_fp8_dot = (mlir_text.find("f8E4M3") != std::string::npos);
  const std::string tname =
      (target == "gfx90a" || target == "amd_mi210" || target == "mi210")
          ? "amd_mi210"
          : ((target == "gfx942" || target == "amd") ? "amd" : target);

#if LLVM_VERSION_MAJOR >= 19
  auto opt_err_handler = [&](const llvm::Twine &msg) -> mlir::LogicalResult {
    diag_os << msg << "\n";
    diag_os.flush();
    return mlir::failure();
  };
#endif

  {
    mlir::PassManager pm(&ctx);
    pm.enableVerifier(opts.verify_ir);
    pm.addInstrumentation(
        std::make_unique<AmdMlirTelemetryInstrumentation>(events, target));
    pm.addPass(createAmdXcdSwizzlePass(spec, opts));
    pm.addPass(createAmdMfmaRegisterPlanPass(spec, opts));
    pm.addPass(createAmdKLoopSoftwarePipelinePass(spec, opts));
    pm.addPass(createAmdOnlineAttnLiftPass(spec, opts));
    pm.addPass(createAmdMfmaDualityPass(spec, opts));
    pm.addPass(createAmdSparseLoopPrunePass(spec, opts));
    pm.addPass(createAmdGqaXcdCoschedulePass(spec, opts));
    pm.addPass(createAmdRaggedExpertSchedulePass(spec, opts));
    pm.addPass(createAmdDualDotSwiGLUFusionPass(spec, opts));
    pm.addPass(createAmdBlockScaleDequantPass(spec, opts));
    pm.addPass(createAmdImplicitGemmGatherHoistPass(spec, opts));
    pm.addPass(createAmdSmallMatrixRegResidentPass(spec, opts));
    pm.addPass(createAmdVectorStreamFusePass(spec, opts));
    pm.addPass(createAmdKbGemmSchedulePass(spec, opts));
    pm.addPass(createAmdKbConvSchedulePass(spec, opts));
    pm.addPass(createAmdKbReduceNormSchedulePass(spec, opts));
    pm.addPass(mlir::tenon::createStructurePruningPass());
    pm.addPass(mlir::tenon::createEpilogueCostFusionPass(tname));
    pm.addPass(mlir::tenon::createAlgebraicNormFoldPass(tname));
    if (!has_f32_tile_matmul) {
      auto lower_k = mlir::tenon::createLowerToKAlgebraPass();
#if LLVM_VERSION_MAJOR >= 19
      if (mlir::failed(lower_k->initializeOptions("target=" + tname,
                                                  opt_err_handler))) {
#else
      if (mlir::failed(lower_k->initializeOptions("target=" + tname))) {
#endif
        error = "failed to initialize tenon-lower-to-kalgebra for " + tname;
        return false;
      }
      pm.addPass(std::move(lower_k));
    }
    const bool safe_to_dce =
        !has_f32_tile_matmul || (entry.getNumResults() > 0);
    if (safe_to_dce) {
      pm.addPass(mlir::createCanonicalizerPass());
      pm.addPass(mlir::createCSEPass());
      pm.addPass(mlir::createLoopInvariantCodeMotionPass());
    }
    pm.addPass(mlir::tenon::createContiguityVec4Pass());
    pm.addPass(createAmdKbSlpAnalysisPass(spec, opts));
    if (mlir::failed(pm.run(*module))) {
      error = diag_buf.empty() ? "MLIR KB phase-1 PassManager failed" : diag_buf;
      return false;
    }
  }

  {
    mlir::PassManager pm(&ctx);
    pm.enableVerifier(opts.verify_ir);
    pm.addInstrumentation(
        std::make_unique<AmdMlirTelemetryInstrumentation>(events, target));
    if (!has_f32_tile_matmul) {
      int64_t pipe_stages = has_fp8_dot
          ? 1
          : std::clamp<int64_t>(override_int_val(opts, "stages", 2), 1, 4);
      if (has_override_flag(opts, "disable_pipeline"))
        pipe_stages = 1;
      auto pipe_k = mlir::tenon::createKAlgebraPipelinePass();
      const std::string k_opts =
          "target=" + tname + " stages=" + std::to_string(pipe_stages);
#if LLVM_VERSION_MAJOR >= 19
      if (mlir::failed(pipe_k->initializeOptions(k_opts, opt_err_handler))) {
#else
      if (mlir::failed(pipe_k->initializeOptions(k_opts))) {
#endif
        error = "failed to initialize tenon-kalgebra-pipeline for " + tname;
        return false;
      }
      pm.addPass(std::move(pipe_k));
    }
    pm.addPass(mlir::tenon::createOccupancyCliffCostPass(tname, /*inferDotStaging=*/!has_fp8_dot));
    if (mlir::failed(pm.run(*module))) {
      error = diag_buf.empty() ? "MLIR KB phase-2 PassManager failed" : diag_buf;
      return false;
    }
  }

  if (opts.verify_ir && mlir::failed(mlir::verify(*module))) {
    error = diag_buf.empty() ? "post-pass KB MLIR verify failed" : diag_buf;
    return false;
  }

  if (opts.dump_ir) {
    post_ir.clear();
    llvm::raw_string_ostream os(post_ir);
    module->print(os);
    os.flush();
  }

  entry = find_kernel_entry(*module);
  if (!entry) {
    error = "missing kernel entry after KB MLIR passes";
    return false;
  }
  return translate_cb(entry, error);
}
#endif

} // namespace tenon::amd
