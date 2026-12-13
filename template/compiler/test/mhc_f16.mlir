module {
  func.func @deepseek_mhc_sinkhorn_f16(
      %H_prev: tensor<32x32xf32>,
      %X: tensor<32x32xf16>,
      %W: tensor<32x32xf16>,
      %C: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %raw_logits = tenon_hl.tile_matmul(%X, %W, %C) {
      m = 32 : i64,
      n = 32 : i64,
      k = 32 : i64,
      dtype = "f16_f32",
      structure = "dense",
      diag_offset = 0 : i64
    } : (tensor<32x32xf16>, tensor<32x32xf16>, tensor<32x32xf32>) -> tensor<32x32xf32>

    %birkhoff = tenon_hl.recurrence_step(%H_prev, %raw_logits) {
      kind = "sinkhorn_birkhoff",
      eps_clamp = 1.0e-6 : f64,
      num_iters = 20 : i64
    } : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>

    %out = tenon_hl.epilogue_fuse(%birkhoff) {
      dag_ops = ["residual_mix", "rms_norm"],
      required_sram_bytes = 4096 : i64
    } : (tensor<32x32xf32>) -> tensor<32x32xf32>

    return %out : tensor<32x32xf32>
  }
}
