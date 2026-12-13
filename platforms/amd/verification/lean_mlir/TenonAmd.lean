import TenonAmd.TargetSpec
import TenonAmd.StructurePruning
import TenonAmd.KAlgebraCdna
import TenonAmd.SoftmaxSinkhornSwiglu
import TenonAmd.PipelineSoundness
import TenonAmd.Dialect
import TenonAmd.OnlineSoftmaxField
import TenonAmd.StaggerAndMoe
import TenonAmd.SlotBPipeFifo
import TenonAmd.EvolvedPasses

#print axioms TenonAmd.withinCliff_implies_withinHardLds
#print axioms TenonAmd.gemm_default_schedule_lds_valid
#print axioms TenonAmd.causal_pruning_sound
#print axioms TenonAmd.swa_range_equiv
#print axioms TenonAmd.mfmaInput_left_inv
#print axioms TenonAmd.mfmaInput_right_inv
#print axioms TenonAmd.mfmaAccum_left_inv
#print axioms TenonAmd.mfmaAccum_right_inv
#print axioms TenonAmd.ldsSwizzleCol32_preserves_align4
#print axioms TenonAmd.ldsSwizzleCol32_bijective
#print axioms TenonAmd.ldsSwizzle_distinct_bank_groups_8rows
#print axioms TenonAmd.sinkhorn_vjp_scale_invariant_num
#print axioms TenonAmd.arbitrary_k_pipeline_sound
#print axioms TenonAmd.tvChain4_sound
#print axioms TenonAmd.online_softmax_two_tile_equiv
#print axioms TenonAmd.sinkhorn_denom_pos
#print axioms TenonAmd.swiglu_nonhomog_counterexample
#print axioms TenonAmd.staggerK_bijective
#print axioms TenonAmd.staggerK_gcd2_not_injective
#print axioms TenonAmd.gqa_hkv_lt
#print axioms TenonAmd.moe_slices_disjoint
#print axioms TenonAmd.output_where_2x2_unsound
#print axioms TenonAmd.slotB_parity_drain_passes_evenK16
#print axioms TenonAmd.slotB_parity_drain_fails_oddK5
#print axioms TenonAmd.slotB_isLast_fix_verified_allK
#print axioms TenonAmd.duality_accum_to_B_operand
#print axioms TenonAmd.duality_shfl_xor_preserves_query
#print axioms TenonAmd.duality_query_group_covers_keys
#print axioms TenonAmd.duality_algebraic_equiv
#print axioms TenonAmd.conv1x1_out_dim
#print axioms TenonAmd.conv1x1_nhwc_eq_gemm
#print axioms TenonAmd.ldsSwzB128Col32_preserves_align8
#print axioms TenonAmd.ldsSwzB128Col32_bijective
#print axioms TenonAmd.ldsSwzB128_32_collides_8rows
#print axioms TenonAmd.ldsSwzB128_32_4way_bank_conflict
#print axioms TenonAmd.ldsSwzXor8_32_16rows_conflict_free
#print axioms TenonAmd.ldsSwzB128Col64_preserves_align8
#print axioms TenonAmd.ldsSwzB128_64_distinct_8rows
#print axioms TenonAmd.b128_gating_bk32_iff
#print axioms TenonAmd.gqa_coschedule_bijection
#print axioms TenonAmd.gqa_coschedule_offset_equiv
#print axioms TenonAmd.dppReduce16_exact
