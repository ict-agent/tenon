// Negative test: output_where mask_source MUST be rejected by --tenon-structure-pruning.
module {
  func.func @bad_output_where_prune(
      %row_tile: index,
      %k_tiles: index) -> (index, index) {
    %k_lo, %k_hi = tenon_hl.structure_prune(%row_tile, %k_tiles) {
      kind = "causal",
      diag_offset = 0 : i64,
      mask_source = "output_where"
    } : (index, index) -> (index, index)
    return %k_lo, %k_hi : index, index
  }
}
