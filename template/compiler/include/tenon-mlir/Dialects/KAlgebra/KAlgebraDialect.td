//===- KAlgebraDialect.td - Bottom-Up CuTe ISA Algebra Dialect -*- tablegen -*-===//
//
// Layout, synchronization and arithmetic operations for tiled programs.
//
//===----------------------------------------------------------------------===//

#ifndef KALGEBRA_DIALECT_TD
#define KALGEBRA_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def KAlgebra_Dialect : Dialect {
  let name = "kalgebra";
  let summary = "Bottom-up CuTe-style instruction & async pipeline algebra dialect";
  let description = [{
    Abstracts target accelerator instructions (AMD CDNA MFMA, Hygon DCU MMAC,
    Huawei Ascend Cube/MTE/FFTS, Apple Metal SGMM) into hierarchical coordinate
    maps, GF(2) swizzles, typed compute/copy atoms, collective register
    reductions, and explicit multi-queue synchronization slots.
  }];
  let cppNamespace = "::mlir::tenon::kalgebra";
}

class KAlgebra_Op<string mnemonic, list<Trait> traits = []> :
    Op<KAlgebra_Dialect, mnemonic, traits>;

def KAlgebra_LayoutMapOp : KAlgebra_Op<"layout_map"> {
  let summary = "Construct a CuTe-style (Shape, Stride) layout descriptor in a memory space";
  let arguments = (ins
    DenseI64ArrayAttr:$shape,
    DenseI64ArrayAttr:$stride,
    I64Attr:$swizzle_bits,
    StrAttr:$space
  );
  let results = (outs Index:$handle);
  let assemblyFormat = "attr-dict `:` type($handle)";
  let hasVerifier = 1;
}

def KAlgebra_SwizzleOp : KAlgebra_Op<"swizzle"> {
  let summary = "Apply a bank-conflict-free GF(2) XOR or padded swizzle to a layout handle";
  let arguments = (ins
    Index:$layout,
    StrAttr:$mode,
    I64Attr:$banks,
    I64Attr:$ld_elems,
    I64Attr:$elem_bytes
  );
  let results = (outs Index:$swizzled);
  let assemblyFormat = "`(` $layout `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def KAlgebra_MmaAtomOp : KAlgebra_Op<"mma_atom"> {
  let summary = "Hardware-grounded matrix-multiply-accumulate leaf instruction atom";
  let arguments = (ins
    AnyTensor:$fragA,
    AnyTensor:$fragB,
    AnyTensor:$fragC,
    StrAttr:$arch,
    StrAttr:$atom_id,
    I64Attr:$tile_m,
    I64Attr:$tile_n,
    I64Attr:$tile_k,
    I64Attr:$stage
  );
  let results = (outs AnyTensor:$fragD);
  let assemblyFormat = "`(` $fragA `,` $fragB `,` $fragC `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def KAlgebra_AsyncCopyAtomOp
    : KAlgebra_Op<"async_copy_atom", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Queue-tagged asynchronous global-to-shared/UB copy instruction atom";
  let arguments = (ins
    AnyMemRef:$src,
    AnyMemRef:$dst,
    StrAttr:$arch,
    I64Attr:$src_pipe,
    I64Attr:$dst_pipe,
    I64Attr:$slot_mod,
    I64Attr:$bytes
  );
  let assemblyFormat = "`(` $src `,` $dst `)` attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}

def KAlgebra_PipeSyncOp
    : KAlgebra_Op<"pipe_sync", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Explicit pipe-pair event flag, waitcnt barrier, MMAC drain, or threadgroup barrier";
  let arguments = (ins
    StrAttr:$arch,
    StrAttr:$sync_kind,
    I64Attr:$src_pipe,
    I64Attr:$dst_pipe,
    I64Attr:$event_id
  );
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def KAlgebra_RegReduceOp : KAlgebra_Op<"reg_reduce"> {
  let summary = "Collective lane-level register reduction for online softmax / Sinkhorn / scan";
  let arguments = (ins
    AnyTensor:$input,
    StrAttr:$kind,
    I64Attr:$lanes,
    F64Attr:$eps_clamp,
    I64Attr:$num_iters
  );
  let results = (outs AnyTensor:$output);
  let assemblyFormat = "`(` $input `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

#endif // KALGEBRA_DIALECT_TD
