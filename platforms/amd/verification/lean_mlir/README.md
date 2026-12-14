# AMD compiler models in Lean 4

[简体中文](README.zh.md)

With the [pinned Lean toolchain](lean-toolchain) installed, run `lake build TenonAmd` in this directory. The library uses Lean core and has no dependency on upstream Lean-MLIR.

Start with [StructurePruning.lean](TenonAmd/StructurePruning.lean) for mask semantics, [KAlgebraCdna.lean](TenonAmd/KAlgebraCdna.lean) for MFMA and LDS layouts, or [SlotBPipeFifo.lean](TenonAmd/SlotBPipeFifo.lean) for buffer reuse.

The [theorem index](index.json) lists assumptions and links to related compiler code. The proofs apply to the Lean definitions. They do not check generated HIP or AMDGCN.
