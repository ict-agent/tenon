//===- TenonHLDialect.td - Upper DSL Contract MLIR Dialect -*- tablegen -*-===//
//
// High-level operations shared by the platform frontends.
//
//===----------------------------------------------------------------------===//

#ifndef TENON_HL_DIALECT_TD
#define TENON_HL_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TenonHL_Dialect : Dialect {
  let name = "tenon_hl";
  let summary = "Tenon upper-level DSL contract dialect";
  let description = [{
    Captures high-level structural invariants supplied via Tenon's TLE/TIRx-style
    DSL extensions so middle-end MLIR passes can safely prune dead tiles, fuse
    online/Sinkhorn recurrences in registers/SRAM, and preserve epilogue DAGs.
  }];
  let cppNamespace = "::mlir::tenon::hl";
}

class TenonHL_Op<string mnemonic, list<Trait> traits = []> :
    Op<TenonHL_Dialect, mnemonic, traits>;

def TenonHL_TileMatmulOp : TenonHL_Op<"tile_matmul", [Pure]> {
  let summary = "Tile-level matrix multiply-accumulate with structural metadata";
  let arguments = (ins
    AnyTensor:$A,
    AnyTensor:$B,
    AnyTensor:$C,
    I64Attr:$m,
    I64Attr:$n,
    I64Attr:$k,
    StrAttr:$dtype,
    StrAttr:$structure,
    I64Attr:$diag_offset
  );
  let results = (outs AnyTensor:$D);
  let assemblyFormat = "`(` $A `,` $B `,` $C `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_StructurePruneOp : TenonHL_Op<"structure_prune"> {
  let summary = "Annotate tile-level reduction bounds under causal/triangular/block-sparse masks";
  let arguments = (ins
    Index:$rowTile,
    Index:$kTiles,
    StrAttr:$kind,
    I64Attr:$diag_offset,
    StrAttr:$mask_source
  );
  let results = (outs Index:$kLo, Index:$kHi);
  let assemblyFormat = "`(` $rowTile `,` $kTiles `)` attr-dict `:` functional-type(operands, results)";
}

def TenonHL_RecurrenceStepOp : TenonHL_Op<"recurrence_step", [Pure]> {
  let summary = "Online softmax, Sinkhorn-Knopp Birkhoff, or prefix scan recurrence step";
  let arguments = (ins
    AnyTensor:$prevState,
    AnyTensor:$tileInput,
    StrAttr:$kind,
    F64Attr:$eps_clamp,
    I64Attr:$num_iters
  );
  let results = (outs AnyTensor:$nextState);
  let assemblyFormat = "`(` $prevState `,` $tileInput `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_GroupedOffsetsGuardOp : TenonHL_Op<"grouped_offsets_guard"> {
  let summary = "Assert monotonic non-overlapping ragged expert offsets for FusedMoE";
  let arguments = (ins
    AnyMemRef:$offsets,
    I64Attr:$num_experts,
    I64Attr:$alignment
  );
  let results = (outs I1:$valid);
  let assemblyFormat = "`(` $offsets `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_EpilogueFuseOp : TenonHL_Op<"epilogue_fuse", [Pure]> {
  let summary = "Scoped post-accumulator epilogue DAG subject to target SRAM occupancy cliff";
  let arguments = (ins
    AnyTensor:$acc,
    StrArrayAttr:$dag_ops,
    I64Attr:$required_sram_bytes
  );
  let results = (outs AnyTensor:$out);
  let assemblyFormat = "`(` $acc `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_ImplicitConvMapOp : TenonHL_Op<"implicit_conv_map", [Pure]> {
  let summary = "Implicit GEMM Conv2D linear index to spatial coordinate and bounds map";
  let arguments = (ins
    Index:$linearIdx,
    I64Attr:$h,
    I64Attr:$w,
    I64Attr:$c,
    I64Attr:$kh,
    I64Attr:$kw,
    I64Attr:$stride_h,
    I64Attr:$stride_w,
    I64Attr:$pad_h,
    I64Attr:$pad_w
  );
  let results = (outs Index:$inRow, Index:$inCol, I1:$inBounds);
  let assemblyFormat = "`(` $linearIdx `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_ProgramIdOp : TenonHL_Op<"program_id", [Pure]> {
  let summary = "Query grid program (threadgroup) identifier along axis 0, 1, or 2";
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def TenonHL_NumProgramsOp : TenonHL_Op<"num_programs", [Pure]> {
  let summary = "Query number of grid programs (threadgroups) along axis 0, 1, or 2";
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def TenonHL_ArangeOp : TenonHL_Op<"arange", [Pure]> {
  let summary = "Construct a 1D contiguous integer range tensor [start, end)";
  let arguments = (ins
    I64Attr:$start,
    I64Attr:$end
  );
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def TenonHL_SplatOp : TenonHL_Op<"splat", [Pure]> {
  let summary = "Broadcast a scalar value to every element of a tensor";
  let arguments = (ins AnyType:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def TenonHL_ExpandDimsOp : TenonHL_Op<"expand_dims", [Pure]> {
  let summary = "Insert a unit-sized dimension at the specified axis";
  let arguments = (ins
    AnyTensor:$input,
    I64Attr:$axis
  );
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def TenonHL_BroadcastOp : TenonHL_Op<"broadcast", [Pure]> {
  let summary = "Broadcast a tensor along unit-sized dimensions to target shape";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def TenonHL_LoadOp : TenonHL_Op<"load", [AttrSizedOperandSegments, MemoryEffects<[MemRead]>]> {
  let summary = "Load scalar or tile elements from a base memref at computed offsets";
  let arguments = (ins
    AnyMemRef:$base,
    AnyType:$offset,
    Optional<AnyType>:$mask,
    Optional<AnyType>:$other,
    DefaultValuedAttr<I64Attr, "1">:$vec_width
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "$base `[` $offset `]` (`mask` $mask^)? (`other` $other^)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_StoreOp : TenonHL_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store scalar or tile elements to a base memref at computed offsets";
  let arguments = (ins
    AnyType:$value,
    AnyMemRef:$base,
    AnyType:$offset,
    Optional<AnyType>:$mask,
    DefaultValuedAttr<I64Attr, "1">:$vec_width
  );
  let results = (outs);
  let assemblyFormat = "$value `,` $base `[` $offset `]` (`mask` $mask^)? attr-dict `:` type($value) `,` type($base) `,` type($offset) (`,` type($mask)^)?";
  let hasVerifier = 1;
}

def TenonHL_AtomicAddOp : TenonHL_Op<"atomic_add", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Atomic fetch-and-add on a base memref at computed offsets";
  let arguments = (ins
    AnyMemRef:$base,
    AnyType:$offset,
    AnyType:$value,
    Optional<AnyType>:$mask
  );
  let results = (outs AnyType:$old_val);
  let assemblyFormat = "$base `[` $offset `]` `,` $value (`mask` $mask^)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_ReduceOp : TenonHL_Op<"reduce", [Pure]> {
  let summary = "Reduce a tensor along an axis using sum, max, min, prod, any, all, argmax, or argmin";
  let arguments = (ins
    AnyType:$input,
    StrAttr:$kind,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$keep_dims
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "`(` $input `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def TenonHL_DotOp : TenonHL_Op<"dot", [Pure]> {
  let summary = "Tile matrix multiply with optional accumulator";
  let arguments = (ins
    AnyTensor:$lhs,
    AnyTensor:$rhs,
    Optional<AnyTensor>:$acc
  );
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "`(` $lhs `,` $rhs (`,` $acc^)? `)` attr-dict `:` functional-type(operands, results)";
}

def TenonHL_OnlineSoftmaxOp : TenonHL_Op<"online_softmax", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused single-pass online softmax or log-softmax kernel op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$log_softmax
  );
  let results = (outs);
}

def TenonHL_WelfordNormOp : TenonHL_Op<"welford_norm", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused Welford, RMS, Frobenius, L1, or L2 normalization op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    StrAttr:$kind,
    DefaultValuedAttr<F64Attr, "1.0e-5">:$eps,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<I64Attr, "1">:$num_groups,
    DefaultValuedAttr<I64Attr, "0">:$stage,
    DefaultValuedAttr<BoolAttr, "false">:$has_weight,
    DefaultValuedAttr<BoolAttr, "false">:$has_bias
  );
  let results = (outs);
  let hasVerifier = 1;
}

def TenonHL_PoolOp : TenonHL_Op<"pool", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused 1D/2D/3D max or average pooling kernel op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    StrAttr:$kind,
    I64Attr:$ndim,
    DenseI64ArrayAttr:$kernel_size,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$padding,
    DenseI64ArrayAttr:$dilation,
    BoolAttr:$count_include_pad,
    BoolAttr:$ceil_mode
  );
  let results = (outs);
  let hasVerifier = 1;
}

def TenonHL_RowScanOp : TenonHL_Op<"row_scan", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused row-wise prefix sum or product scan op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    StrAttr:$op,
    BoolAttr:$exclusive,
    BoolAttr:$reverse,
    BoolAttr:$has_mask
  );
  let results = (outs);
  let hasVerifier = 1;
}

def TenonHL_ScanOp : TenonHL_Op<"scan", [Pure]> {
  let summary = "In-tile associative prefix scan along an axis";
  let arguments = (ins
    AnyType:$input,
    StrAttr:$kind,
    I64Attr:$axis,
    BoolAttr:$exclusive,
    BoolAttr:$reverse
  );
  let results = (outs AnyType:$result);
}

def TenonHL_ImplicitGemmConvOp : TenonHL_Op<"implicit_gemm_conv", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused 1D/2D/3D direct, depthwise, pointwise, or transposed implicit-GEMM convolution";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    I64Attr:$ndim,
    DenseI64ArrayAttr:$kernel_size,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$padding,
    DenseI64ArrayAttr:$dilation,
    DenseI64ArrayAttr:$output_padding,
    I64Attr:$groups,
    BoolAttr:$transposed,
    BoolAttr:$has_bias,
    BoolAttr:$is_depthwise,
    BoolAttr:$is_pointwise,
    StrAttr:$layout
  );
  let results = (outs);
}

def TenonHL_FusedLossOp : TenonHL_Op<"fused_loss", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused two-stage reduction loss kernel op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    StrAttr:$kind,
    DefaultValuedAttr<F64Attr, "1.0">:$margin,
    DefaultValuedAttr<F64Attr, "1.0">:$beta,
    DefaultValuedAttr<F64Attr, "1.0e-6">:$eps,
    DefaultValuedAttr<I64Attr, "1">:$stage
  );
  let results = (outs);
  let hasVerifier = 1;
}

def TenonHL_FlashAttentionOp : TenonHL_Op<"flash_attention", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused FlashAttention forward, backward, or paged decode op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    StrAttr:$mode,
    F64Attr:$scale,
    DefaultValuedAttr<BoolAttr, "false">:$causal,
    DefaultValuedAttr<I64Attr, "0">:$causal_offset,
    DefaultValuedAttr<I64Attr, "-1">:$window_size,
    DefaultValuedAttr<F64Attr, "0.0">:$softcap,
    DefaultValuedAttr<I64Attr, "1">:$kv_group_size,
    DefaultValuedAttr<BoolAttr, "false">:$return_lse,
    DefaultValuedAttr<BoolAttr, "false">:$has_alibi
  );
  let results = (outs);
}

def TenonHL_GroupedGemmOp : TenonHL_Op<"grouped_gemm", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused MoE grouped GEMM op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    DefaultValuedAttr<I64Attr, "64">:$bm,
    DefaultValuedAttr<I64Attr, "64">:$bn,
    DefaultValuedAttr<I64Attr, "16">:$bk,
    DefaultValuedAttr<I64Attr, "4">:$num_simdgroups,
    DefaultValuedAttr<BoolAttr, "true">:$transpose_b,
    DefaultValuedAttr<BoolAttr, "true">:$persistent,
    DefaultValuedAttr<I64Attr, "2">:$max_tgs_per_core
  );
  let results = (outs);
}

def TenonHL_QuantDotOp : TenonHL_Op<"quant_dot", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Fused quantized dequant-GEMM op";
  let arguments = (ins
    Variadic<AnyType>:$inputs,
    DefaultValuedAttr<I64Attr, "4">:$bits,
    DefaultValuedAttr<I64Attr, "128">:$group_size,
    DefaultValuedAttr<I64Attr, "64">:$bm,
    DefaultValuedAttr<I64Attr, "64">:$bn,
    DefaultValuedAttr<I64Attr, "32">:$bk,
    DefaultValuedAttr<I64Attr, "4">:$num_simdgroups,
    DefaultValuedAttr<BoolAttr, "false">:$symmetric
  );
  let results = (outs);
}

def TenonHL_PermuteOp : TenonHL_Op<"permute", [Pure]> {
  let summary = "Permute tensor dimensions";
  let arguments = (ins
    AnyTensor:$input,
    DenseI64ArrayAttr:$dims
  );
  let results = (outs AnyTensor:$result);
  let hasVerifier = 1;
}

def TenonHL_ReshapeOp : TenonHL_Op<"reshape", [Pure]> {
  let summary = "Reshape tensor to a compatible static shape";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let hasVerifier = 1;
}

def TenonHL_GatherOp : TenonHL_Op<"gather", [Pure]> {
  let summary = "Gather register tensor elements along a static axis";
  let arguments = (ins AnyTensor:$input, AnyTensor:$indices, I64Attr:$axis);
  let results = (outs AnyTensor:$result);
  let hasVerifier = 1;
}

def TenonHL_ConcatOp : TenonHL_Op<"concat", [Pure]> {
  let summary = "Concatenate two static ranked tensors along an axis";
  let arguments = (ins AnyTensor:$lhs, AnyTensor:$rhs, DefaultValuedAttr<I64Attr, "0">:$axis);
  let results = (outs AnyTensor:$result);
  let hasVerifier = 1;
}

#endif // TENON_HL_DIALECT_TD
