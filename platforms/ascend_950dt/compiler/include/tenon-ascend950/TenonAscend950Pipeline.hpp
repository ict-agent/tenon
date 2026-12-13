#pragma once
#include <cstdint>
#include <string>

#ifdef __cplusplus
namespace tenon::ascend950 {
struct CompileOptions {
  std::string vector_mode = "auto";
  int64_t simt_threads = 256, forced_stages = 0;
  bool disable_nz_bridge = false, enable_telemetry = true;
  // Optional ablation controls (all default off; zero effect on production compiles).
  int64_t forced_l1_stages = 0;
  bool disable_bm_promote = false;
  bool disable_fixpipe_relu = false;
  bool force_single_l0c = false;
  bool disable_unit_flag = false;
  bool force_single_ub = false;
  bool epilogue_simt = false;
  bool disable_bias_hoist = false;
  bool disable_l2_swizzle = false;
  bool attn_depth1_serial = false;
  bool attn_disable_unit_flag = false;
  bool attn_disable_l1_prefetch = false;
  bool attn_disable_fast_score_mod = false;
};

struct CompileResult {
  bool ok = false;
  std::string asc_source, meta_json, telemetry_json, post_ir, error;
};

__attribute__((visibility("default")))
CompileResult compile_mlir_to_asc(const std::string &mlir_text, const CompileOptions &opts = {});
} // namespace tenon::ascend950

extern "C" {
#endif
__attribute__((visibility("default")))
int tenon_ascend950_compile_mlir(const char *mlir_text, const char *options_json,
                                 char **out_asc, char **out_meta_json, char **out_telemetry_json, char **out_err);
__attribute__((visibility("default")))
void tenon_ascend950_free_str(char *ptr);
#ifdef __cplusplus
}
#endif
