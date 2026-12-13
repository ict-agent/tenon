#pragma once

#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenon::amd {

enum class HighLevelOpKind : uint8_t {
  Unknown = 0,
  Gemm,
  GroupedGemm,
  FlashAttention,
  SparseAttention,
  GqaDecode,
  GqaDecodeCombine,
  SinkhornMhc,
  SinkhornMhcBwd,
  MhcPost,
  MhcPreBigFuse,
  ImplicitGemmConv,
  WelfordNorm,
  OnlineSoftmax,
  ScalarElementwise,
};

struct ParamIR {
  std::string name;
  int32_t arg_index = -1;
  bool is_constexpr = false;
  bool is_pointer = false;
  ScalarDType dtype = ScalarDType::F32;
  int32_t alignment = 4;
  int32_t divisibility = 1;
  int64_t const_val = -1;
  bool idx32 = false;
  std::string constexpr_raw;
};

struct StructureContractIR {
  bool present = false;
  std::string kind = "dense";
  std::string mask_source = "input_structure";
  int64_t diag_offset = 0;
  bool is_unit_diagonal = false;
  bool pruned_verified = false;
  std::string prune_rule;
  std::string skip_region;
};

struct EpilogueContractIR {
  bool present = false;
  int64_t required_sram_bytes = 0;
  std::vector<std::string> dag_ops;
  std::vector<int32_t> dag_arg_idx;
  std::vector<double> dag_param0;
  std::string fusion_decision = "none";
  int64_t effective_sram_bytes = 0;
};

struct GemmAttrIR {
  bool trans_a = false;
  bool trans_b = false;
  bool fused_swiglu = false;
  std::string dtype = "f16_f32";
  std::string accum_dtype = "f32";
  int64_t bm = 128;
  int64_t bn = 128;
  int64_t bk = 32;
  int64_t split_k = 1;
};

struct AttnAttrIR {
  double scale = 1.0;
  bool causal = false;
  int64_t causal_offset = 0;
  int64_t window_size = -1;
  double softcap = 0.0;
  int64_t kv_group_size = 1;
  bool has_alibi = false;
  bool is_block_sparse = false;
  int64_t block_m = 64;
  int64_t block_n = 64;
  int64_t head_dim = 128;
  std::string dtype = "f16";
};

struct ConvAttrIR {
  int64_t ndim = 2;
  int64_t kh = 3;
  int64_t kw = 3;
  int64_t stride_h = 1;
  int64_t stride_w = 1;
  int64_t pad_h = 1;
  int64_t pad_w = 1;
  int64_t dilation_h = 1;
  int64_t dilation_w = 1;
  bool has_bias = false;
  bool has_relu = false;
  bool is_w_by_x = false;
  std::string layout = "nhwc";
  std::string dtype = "f16";
};

struct MhcAttrIR {
  int64_t n = 4;
  int64_t iters = 20;
  double eps = 1e-6;
  double rms_eps = 1e-6;
  double pre_eps = 1e-4;
  double post_mult = 2.0;
  int64_t n_splits = 16;
  std::string mode = "deepseek";
  std::string dtype = "f16";
};

struct AmdScheduleIR {
  std::string arch = "gfx90a";
  std::string op_kind = "gemm";
  std::string atom_id = "amd_cdna_mfma_f16_16x16x16";
  std::string dtype = "f16_f32";
  int64_t bm = 128;
  int64_t bn = 128;
  int64_t bk = 32;
  int64_t waves_m = 2;
  int64_t waves_n = 2;
  int64_t num_waves = 4;
  int64_t block_x = 256;
  int64_t stages = 2;
  int64_t lds_bytes = 0;
  int64_t pad_elems = 4;
  bool within_occupancy_cliff = true;
  std::string swizzle_mode = "xor8";
  int64_t xcd_group_m = 8;
  int64_t vec_width = 4;
  int64_t waitcnt_vm = 0;
  int64_t waitcnt_lgkm = 0;
  bool writeback_verified = false;
  bool lds_verified = false;
  int64_t mfma_m = 16;
  int64_t mfma_n = 16;
  int64_t mfma_k = 16;
  std::string mfma_intrinsic = "__builtin_amdgcn_mfma_f32_16x16x16f16";
  int64_t vec_load_elems = 4;
  int64_t vec_store_elems = 1;
  int64_t split_k = 1;
  bool use_pipeline = true;
  bool use_reg_double_buf = true;
  bool use_sched_barrier = true;
  bool specialized_nt_k4 = true;
  int64_t sched_rounds = 1;
  bool use_xcd_swizzle = false;
  bool use_stagger_k = false;
  bool use_attn_duality = true;
  bool use_fast_exp2 = true;
  bool use_interior_unmasked = true;
  bool use_gqa_group_coschedule = true;
  int64_t gqa_sub_t = 16;
  int64_t attn_waves_per_eu = 2;
  bool use_conv_hoist = true;
  bool conv_is_1x1_gemm = false;
  std::string mhc_mode_extra = "deepseek";
  int64_t mhc_threads_per_mat = 16;
  int64_t mhc_elems_per_wg = 256;
};

struct ShapeBucketIR {
  bool present = false;
  std::string m_regime;
  std::string n_regime;
  std::string k_regime;
  std::string mn_regime;
  std::string tok_regime;
  int64_t m_tiles128 = 0;
  int64_t n_tiles128 = 0;
};

struct ScalarOpIR {
  std::string result_ssa;
  std::string op_name;
  std::string dtype = "f32";
  int64_t numel = 1;
  int64_t vec_width = 1;
  bool is_tensor = false;
  std::vector<std::string> operands;
  std::string base_ptr;
  std::string offset_ssa;
  std::string mask_ssa;
  std::string other_ssa;
  std::string predicate;
  std::string literal;
  std::string reduce_kind;
  int64_t axis = 0;
  int64_t arange_start = 0;
  int64_t arange_end = 1;
  int32_t axis_id = 0;
};

struct ScalarIRGraph {
  bool analyzed = false;
  bool has_reduce = false;
  bool has_online_softmax = false;
  bool has_welford_norm = false;
  bool can_vec4_slp = false;
  int64_t block_size = 256;
  int64_t num_waves = 4;
  int64_t vec_width = 1;
  int64_t sram_bytes = 0;
  std::string norm_kind;
  double norm_eps = 1e-5;
  int64_t norm_axis = -1;
  bool log_softmax = false;
  std::vector<ScalarOpIR> ops;
};

struct LiftedBindingsIR {
  bool active = false;
  std::string op_kind;
  bool grid_2d = false;
  bool grid_1d = false;
  bool block_scale = false;
  bool trans_b = false;
  bool fused_swiglu = false;
  std::unordered_map<std::string, std::string> ptr_map;
  std::unordered_map<std::string, std::string> scalar_map;
};

struct AmdModuleIR {
  std::string kernel_name;
  std::string raw_mlir;
  HighLevelOpKind op_kind = HighLevelOpKind::Unknown;
  LiftedBindingsIR lifted;
  bool mlir_bridge_active = false;
  bool auto_tile = false;
  bool pruned_by_mlir_bridge = false;
  bool epilogue_fused_by_mlir_bridge = false;
  int64_t mlir_vec_width = 0;
  int64_t mlir_tg_threads = 0;
  int64_t mlir_sram_bytes = -1;
  ShapeBucketIR shape_bucket;
  std::vector<ParamIR> params;
  std::unordered_map<std::string, int64_t> constexpr_ints;
  std::unordered_map<std::string, double> constexpr_floats;
  std::unordered_map<std::string, std::string> constexpr_strs;
  StructureContractIR structure;
  EpilogueContractIR epilogue;
  GemmAttrIR gemm;
  AttnAttrIR attn;
  ConvAttrIR conv;
  MhcAttrIR mhc;
  AmdScheduleIR schedule;
  ScalarIRGraph scalar_graph;
  int64_t op_count = 0;
  int64_t loop_count = 0;
  std::vector<std::string> scalar_lines;
};

} // namespace tenon::amd
