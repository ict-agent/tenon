#include "HipBuilder.hpp"
#include "HipKbGemmConvTranslator.hpp"
#include "HipMlirScalarTranslator.hpp"
#include "HipReduceNormTranslator.hpp"
#include "HipTilePipelineTranslator.hpp"
#include "tenon-amd/AmdKbPasses.hpp"
#include "tenon-amd/AmdPasses.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

namespace tenon::amd {

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
CompiledHIP compile_mlir_to_hip(const std::string &mlir_text,
                                const CompileOptions &opts) {
  CompiledHIP out;

  auto spec_opt = lookup_amd_target_spec(opts.target.empty() ? "gfx90a" : opts.target);
  if (!spec_opt) {
    out.error = "unknown AMD target '" + opts.target + "'; expected gfx90a or gfx942";
    return out;
  }
  const AmdTargetSpec spec = *spec_opt;

  std::vector<PassEventRecord> events;
#ifdef TENON_AMD_HAS_MLIR
  std::string post_ir;
  std::string pre_ir;
  std::string bridge_err;
  bool handled = false;
  detail::TranslateResult tr;
  auto cb = [&](mlir::func::FuncOp entry, std::string &cb_err) -> bool {
    if (auto kc = detail::try_translate_kb_gemm_conv_func(entry, spec, opts)) {
      tr = std::move(*kc);
    } else if (auto tp = detail::try_translate_hip_tile_pipeline_func(entry, spec, opts)) {
      tr = std::move(*tp);
    } else if (auto rn = detail::try_translate_reduce_norm_func(entry, spec, opts)) {
      tr = std::move(*rn);
    } else {
      tr = detail::translate_mlir_scalar_func(entry, spec, opts);
    }
    if (!tr.ok) {
      cb_err = tr.error;
      return false;
    }
    return true;
  };
  if (!run_amd_kb_mlir_and_translate(mlir_text, spec, opts, events, pre_ir,
                                     post_ir, handled, cb, bridge_err)) {
    out.error = bridge_err;
    return out;
  }
  if (!handled) {
    out.error = "Tenon AMD single-track MLIR pipeline declined module";
    return out;
  }
  out.ok = true;
  if (opts.dump_ir) {
    out.pre_ir = std::move(pre_ir);
    out.post_ir = std::move(post_ir);
  }
  out.hip_source = std::move(tr.hip_source);
  out.launch_spec = std::move(tr.launch_spec);
  AmdModuleIR meta_mod;
  meta_mod.mlir_bridge_active = true;
  meta_mod.schedule.block_x = out.launch_spec.block_x;
  meta_mod.schedule.lds_bytes = out.launch_spec.static_lds_bytes;
  meta_mod.schedule.within_occupancy_cliff =
      (out.launch_spec.static_lds_bytes <= spec.occupancy_cliff_bytes);
  meta_mod.schedule.stages = out.launch_spec.num_stages;
  out.telemetry_json = detail::build_telemetry_json(
      spec, meta_mod, out.launch_spec, out.hip_source, events, opts.pass_overrides);
  return out;
#else
  out.error = "Tenon AMD single-track compiler requires TENON_AMD_HAS_MLIR=1";
  return out;
#endif
}

} // namespace tenon::amd
