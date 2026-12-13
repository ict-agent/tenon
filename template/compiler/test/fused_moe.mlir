module {
  func.func @fused_moe_swiglu(
      %offsets: memref<9xi32>,
      %X: tensor<64x32xbf16>,
      %W_gate: tensor<32x64xbf16>,
      %W_up: tensor<32x64xbf16>,
      %W_down: tensor<64x32xbf16>,
      %acc_init: tensor<64x64xf32>,
      %down_init: tensor<64x32xf32>) -> tensor<64x32xf32> {
    %valid = tenon_hl.grouped_offsets_guard(%offsets) {
      num_experts = 8 : i64,
      alignment = 16 : i64
    } : (memref<9xi32>) -> i1

    %res = scf.if %valid -> (tensor<64x32xf32>) {
      %gate = tenon_hl.tile_matmul(%X, %W_gate, %acc_init) {
        m = 64 : i64,
        n = 64 : i64,
        k = 32 : i64,
        dtype = "bf16_f32",
        structure = "dense",
        diag_offset = 0 : i64
      } : (tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<64x64xf32>) -> tensor<64x64xf32>

      %up = tenon_hl.tile_matmul(%X, %W_up, %gate) {
        m = 64 : i64,
        n = 64 : i64,
        k = 32 : i64,
        dtype = "bf16_f32",
        structure = "dense",
        diag_offset = 0 : i64
      } : (tensor<64x32xbf16>, tensor<32x64xbf16>, tensor<64x64xf32>) -> tensor<64x64xf32>

      // 24576 B fits SRAM on amd/hygon_dcu/ascend_910b3, triggers register_fallback_avoid_cliff on m1 (>16384 B cliff, <=32768 B hard limit).
      %act = tenon_hl.epilogue_fuse(%up) {
        dag_ops = ["silu", "mul_gate_up", "router_weight_scale"],
        required_sram_bytes = 24576 : i64
      } : (tensor<64x64xf32>) -> tensor<64x64xbf16>

      %down = tenon_hl.tile_matmul(%act, %W_down, %down_init) {
        m = 64 : i64,
        n = 32 : i64,
        k = 64 : i64,
        dtype = "bf16_f32",
        structure = "dense",
        diag_offset = 0 : i64
      } : (tensor<64x64xbf16>, tensor<64x32xbf16>, tensor<64x32xf32>) -> tensor<64x32xf32>

      scf.yield %down : tensor<64x32xf32>
    } else {
      scf.yield %down_init : tensor<64x32xf32>
    }

    return %res : tensor<64x32xf32>
  }
}
