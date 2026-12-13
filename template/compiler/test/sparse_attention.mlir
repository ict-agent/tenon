module {
  func.func @block_sparse_attention(
      %Q: tensor<64x32xf16>,
      %K: tensor<32x64xf16>,
      %V: tensor<64x64xf16>,
      %S_init: tensor<64x64xf32>,
      %O_init: tensor<64x64xf32>,
      %row_tile: index,
      %k_tiles: index) -> tensor<64x64xf32> {
    %c1 = arith.constant 1 : index
    %k_lo, %k_hi = tenon_hl.structure_prune(%row_tile, %k_tiles) {
      kind = "block_sparse",
      diag_offset = 0 : i64,
      mask_source = "input_structure"
    } : (index, index) -> (index, index)

    %O_final = scf.for %k_idx = %k_lo to %k_hi step %c1
        iter_args(%O_acc = %O_init) -> (tensor<64x64xf32>) {
      %scores = tenon_hl.tile_matmul(%Q, %K, %S_init) {
        m = 64 : i64,
        n = 64 : i64,
        k = 32 : i64,
        dtype = "f16_f32",
        structure = "block_sparse",
        diag_offset = 0 : i64
      } : (tensor<64x32xf16>, tensor<32x64xf16>, tensor<64x64xf32>) -> tensor<64x64xf32>

      %probs = tenon_hl.recurrence_step(%O_acc, %scores) {
        kind = "online_softmax",
        eps_clamp = 1.0e-5 : f64,
        num_iters = 1 : i64
      } : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf16>

      %O_next = tenon_hl.tile_matmul(%probs, %V, %O_acc) {
        m = 64 : i64,
        n = 64 : i64,
        k = 64 : i64,
        dtype = "f16_f32",
        structure = "dense",
        diag_offset = 0 : i64
      } : (tensor<64x64xf16>, tensor<64x64xf16>, tensor<64x64xf32>) -> tensor<64x64xf32>

      scf.yield %O_next : tensor<64x64xf32>
    }

    return %O_final : tensor<64x64xf32>
  }
}
