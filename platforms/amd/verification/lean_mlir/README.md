English | [中文](README.zh.md)

# Tenon AMD compiler models in Lean 4

[TenonAmd.lean](TenonAmd.lean) imports ten local modules containing 62 public theorem declarations. They model index maps, arithmetic identities, scheduling conditions and abstract machines. The directory retains its historical name `lean_mlir`. This library uses Lean 4 core and local modules only. It has no dependency on upstream Lean-MLIR and does not parse MLIR, HIP or AMDGCN.

## Inspect a claim

[index.json](index.json) lists each declaration's statement, file, line, model assumptions and related compiler locations. Paths are relative to this directory. The `source_anchors` are reading aids. No proof establishes that the C++ implementation implements the Lean definitions. An empty anchor list means no direct correspondence is claimed.

| Question | Model and boundary |
|---|---|
| Can a causal or sliding-window mask restrict the iteration range? | [StructurePruning](TenonAmd/StructurePruning.lean) proves integer sum and index properties. [StaggerAndMoe](TenonAmd/StaggerAndMoe.lean) includes a 2 × 2 counterexample for an output mask. Compare `amd-sparse-loop-prune` in [the attention passes](../../compiler/lib/Passes/AmdAttnCodegenPasses.cpp). |
| Which layouts and schedules are covered? | [KAlgebraCdna](TenonAmd/KAlgebraCdna.lean) defines finite MFMA and LDS maps. [TargetSpec](TenonAmd/TargetSpec.lean) supplies explicit architecture constants. [EvolvedPasses](TenonAmd/EvolvedPasses.lean) models attention duality, 1 × 1 NHWC indexing, bank collisions, grouped head offsets and a 16-lane integer reduction. |
| What arithmetic is assumed? | [OnlineSoftmaxField](TenonAmd/OnlineSoftmaxField.lean) requires exact algebra and a positive exponential homomorphism. [SoftmaxSinkhornSwiglu](TenonAmd/SoftmaxSinkhornSwiglu.lean) uses integer identities. Neither gives a floating-point error bound. |
| Does the buffer model drain? | [PipelineSoundness](TenonAmd/PipelineSoundness.lean) treats an integer double-buffer accumulator. [SlotBPipeFifo](TenonAmd/SlotBPipeFifo.lean) gives a failing parity guard at K=5 and a final-iteration guard for positive K. Device memory ordering and generated wait instructions need separate checks. |
| Do four accepted translations preserve meaning? | [Dialect](TenonAmd/Dialect.lean) requires a soundness proof for each validator and acceptance at all four steps. The library leaves the instantiation for actual compiler passes open. |

## Evidence and local inspection

- [Historical build](evidence/build-25.log) reports successful Lake completion for an earlier revision with 25 axiom reports. The excerpt omits a host warning and subsequent diagnostics. Its executable target belonged to that earlier package.
- [Later axiom report](evidence/axioms-42.json) contains the 42 entries named by the current `#print axioms` directives. The other 20 public theorems have no separate entry. In the index, `null` means no report and `[]` means the report lists no axioms. Explicit hypotheses and typeclass laws still apply.
- [Provenance](index.json) records original blob IDs, raw and distributed SHA-256 digests, and each selection. The archival reports do not bind the released source hashes to a build. This export was inspected statically. No Lean compilation was performed.

With the [pinned toolchain](lean-toolchain) installed, run `lake build TenonAmd` here to check the library. [Lake](lakefile.toml) keeps warnings as errors. The old metadata CLI and its target are excluded. Its input consisted of supplied key–value settings, including a Boolean for contract hash agreement. Its output could not certify an actual IR chain.
