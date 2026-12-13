// Negative test: required_sram_bytes exceeds hard SRAM/LDS/UB limit on all targets.
module {
  func.func @bad_sram_overflow(%acc: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %out = tenon_hl.epilogue_fuse(%acc) {
      dag_ops = ["bias_add", "silu", "layer_norm"],
      required_sram_bytes = 262144 : i64
    } : (tensor<64x64xf32>) -> tensor<64x64xf32>
    return %out : tensor<64x64xf32>
  }
}
