# Check the shared IR in isolation. No device libraries are required.
function(lower_gemm target atom sync)
  execute_process(COMMAND "${OPT}" "${CMAKE_CURRENT_LIST_DIR}/gemm.mlir"
    "--tenon-lower-to-kalgebra=target=${target}"
    "--tenon-kalgebra-pipeline=target=${target} stages=2"
    RESULT_VARIABLE status OUTPUT_VARIABLE ir ERROR_VARIABLE diagnostic)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "${target} lowering failed: ${diagnostic}")
  endif()
  foreach(marker "kalgebra.mma_atom" "${atom}" "kalgebra.pipe_sync" "${sync}")
    string(FIND "${ir}" "${marker}" position)
    if(position EQUAL -1)
      message(FATAL_ERROR "Missing ${marker} on ${target}: ${ir}")
    endif()
  endforeach()
endfunction()

lower_gemm(m1 m1_sgmm_f16_8x8x8 tg_barrier)
lower_gemm(amd amd_cdna3_mfma_f16_16x16x16 s_waitcnt_barrier)
lower_gemm(ascend_950dt ascend950dt_cube_f16_16x16x16 asc_sync_intra_lock)

function(expect_rejection file detail)
  execute_process(COMMAND "${OPT}" "${CMAKE_CURRENT_LIST_DIR}/${file}"
    RESULT_VARIABLE status ERROR_VARIABLE diagnostic)
  if(status EQUAL 0 OR NOT diagnostic MATCHES "${detail}")
    message(FATAL_ERROR "Expected rejection of ${file} for '${detail}': ${diagnostic}")
  endif()
endfunction()

expect_rejection(bad_nonpow2_xor_swizzle.mlir "positive power of 2")
expect_rejection(bad_sync_target.mlir "unsupported sync_kind")
