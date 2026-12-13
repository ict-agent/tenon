module {
  func.func @implicit_gemm_conv2d(
      %linear_idx: index,
      %A_im2col: tensor<64x32xi8>,
      %W_filt: tensor<32x64xi8>,
      %C_acc: tensor<64x64xi32>) -> (tensor<64x64xi32>, index, index, i1) {
    %in_row, %in_col, %in_bounds = tenon_hl.implicit_conv_map(%linear_idx) {
      h = 56 : i64,
      w = 56 : i64,
      c = 64 : i64,
      kh = 3 : i64,
      kw = 3 : i64,
      stride_h = 1 : i64,
      stride_w = 1 : i64,
      pad_h = 1 : i64,
      pad_w = 1 : i64
    } : (index) -> (index, index, i1)

    %conv_acc = tenon_hl.tile_matmul(%A_im2col, %W_filt, %C_acc) {
      m = 64 : i64,
      n = 64 : i64,
      k = 32 : i64,
      dtype = "i8_i32",
      structure = "dense",
      diag_offset = 0 : i64
    } : (tensor<64x32xi8>, tensor<32x64xi8>, tensor<64x64xi32>) -> tensor<64x64xi32>

    %out = tenon_hl.epilogue_fuse(%conv_acc) {
      dag_ops = ["dequant_scale", "bias_add", "relu"],
      required_sram_bytes = 8192 : i64
    } : (tensor<64x64xi32>) -> tensor<64x64xi32>

    return %out, %in_row, %in_col, %in_bounds : tensor<64x64xi32>, index, index, i1
  }
}
