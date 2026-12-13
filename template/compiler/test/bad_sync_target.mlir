module {
  func.func @bad_sync_target() {
    kalgebra.pipe_sync {
      arch = "m1",
      sync_kind = "asc_sync_intra_lock",
      src_pipe = 0 : i64,
      dst_pipe = 1 : i64,
      event_id = 0 : i64
    }
    return
  }
}
