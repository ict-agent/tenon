// Negative test: eps_clamp <= 0.0 MUST be rejected by tenon_hl.recurrence_step op verifier.
module {
  func.func @bad_zero_eps_recurrence(
      %prev: tensor<32x32xf32>,
      %tile: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %next = tenon_hl.recurrence_step(%prev, %tile) {
      kind = "sinkhorn_birkhoff",
      eps_clamp = 0.0 : f64,
      num_iters = 20 : i64
    } : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>
    return %next : tensor<32x32xf32>
  }
}
