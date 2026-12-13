module {
  func.func @gemm_epilogue(
      %A: tensor<64x16xf16>,
      %B: tensor<16x64xf16>,
      %C: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %acc = tenon_hl.tile_matmul(%A, %B, %C) {
      m = 64 : i64,
      n = 64 : i64,
      k = 16 : i64,
      dtype = "f16_f32",
      structure = "dense",
      diag_offset = 0 : i64
    } : (tensor<64x16xf16>, tensor<16x64xf16>, tensor<64x64xf32>) -> tensor<64x64xf32>

    %out = tenon_hl.epilogue_fuse(%acc) {
      dag_ops = ["bias_add", "gelu", "cast_f16"],
      required_sram_bytes = 8192 : i64
    } : (tensor<64x64xf32>) -> tensor<64x64xf32>

    return %out : tensor<64x64xf32>
  }
}
