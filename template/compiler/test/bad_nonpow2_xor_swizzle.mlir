// Negative test: xor8 GF(2) swizzle with non-power-of-2 ld_elems=24 breaks GF(2) linearity.
module {
  func.func @bad_nonpow2_xor_swizzle() -> index {
    %layout = kalgebra.layout_map {
      shape = array<i64: 64, 24>,
      stride = array<i64: 24, 1>,
      swizzle_bits = 3 : i64,
      space = "lds"
    } : index
    %swiz = kalgebra.swizzle(%layout) {
      mode = "xor8",
      banks = 32 : i64,
      ld_elems = 24 : i64,
      elem_bytes = 2 : i64
    } : (index) -> index
    return %swiz : index
  }
}
