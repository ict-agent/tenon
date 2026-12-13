namespace TenonAmd

inductive AmdArch where
  | gfx90a
  | gfx942
  deriving DecidableEq, Repr

structure AmdTargetSpec where
  arch : AmdArch
  waveSize : Nat
  computeUnits : Nat
  xcdCount : Nat
  hardLdsBytes : Nat
  occupancyCliffBytes : Nat
  ldsBanks : Nat
  mfmaM : Nat
  mfmaN : Nat
  mfmaK : Nat
  supportsXcdSwizzle : Bool
  deriving Repr

def gfx90aSpec : AmdTargetSpec :=
  { arch := .gfx90a
    waveSize := 64
    computeUnits := 104
    xcdCount := 1
    hardLdsBytes := 65536
    occupancyCliffBytes := 32768
    ldsBanks := 32
    mfmaM := 16
    mfmaN := 16
    mfmaK := 16
    supportsXcdSwizzle := false }

def gfx942Spec : AmdTargetSpec :=
  { arch := .gfx942
    waveSize := 64
    computeUnits := 304
    xcdCount := 8
    hardLdsBytes := 65536
    occupancyCliffBytes := 32768
    ldsBanks := 32
    mfmaM := 16
    mfmaN := 16
    mfmaK := 16
    supportsXcdSwizzle := true }

def targetSpec : AmdArch → AmdTargetSpec
  | .gfx90a => gfx90aSpec
  | .gfx942 => gfx942Spec

def withinHardLds (spec : AmdTargetSpec) (bytes : Nat) : Prop :=
  bytes ≤ spec.hardLdsBytes

def withinCliff (spec : AmdTargetSpec) (bytes : Nat) : Prop :=
  bytes ≤ spec.occupancyCliffBytes

def scheduleLdsBytes (stages bm bn bk pad elemBytes : Nat) : Nat :=
  stages * (bm + bn) * (bk + pad) * elemBytes

def xcdGroupM (spec : AmdTargetSpec) : Nat :=
  if spec.supportsXcdSwizzle then 8 else 4

theorem cliff_le_hard_lds (arch : AmdArch) :
    (targetSpec arch).occupancyCliffBytes ≤ (targetSpec arch).hardLdsBytes := by
  cases arch <;> simp [targetSpec, gfx90aSpec, gfx942Spec]

theorem withinCliff_implies_withinHardLds (arch : AmdArch) (bytes : Nat)
    (h : withinCliff (targetSpec arch) bytes) :
    withinHardLds (targetSpec arch) bytes := by
  have hle := cliff_le_hard_lds arch
  exact Nat.le_trans h hle

theorem wave64_mfma_shape_invariant (arch : AmdArch) :
    (targetSpec arch).waveSize = 64 ∧
    (targetSpec arch).mfmaM = 16 ∧
    (targetSpec arch).mfmaN = 16 ∧
    (targetSpec arch).mfmaK = 16 ∧
    (targetSpec arch).ldsBanks = 32 := by
  cases arch <;> simp [targetSpec, gfx90aSpec, gfx942Spec]

theorem gemm_default_schedule_lds_valid (arch : AmdArch) :
    withinHardLds (targetSpec arch) (scheduleLdsBytes 2 128 128 32 0 2) ∧
    withinCliff (targetSpec arch) (scheduleLdsBytes 2 128 128 32 0 2) := by
  cases arch <;> simp [withinHardLds, withinCliff, scheduleLdsBytes, targetSpec, gfx90aSpec, gfx942Spec]

theorem grouped_moe_swiglu_lds_valid (arch : AmdArch) :
    withinHardLds (targetSpec arch) (2 * (64 + 128) * 32 * 2) := by
  cases arch <;> simp [withinHardLds, targetSpec, gfx90aSpec, gfx942Spec]

theorem epilogue_fallback_preserves_lds_budget (arch : AmdArch) (req baseBytes : Nat)
    (hBase : withinHardLds (targetSpec arch) baseBytes)
    (_hValid : req ≤ (targetSpec arch).hardLdsBytes) :
    let eff := if baseBytes + req ≤ (targetSpec arch).occupancyCliffBytes then req else 0
    withinHardLds (targetSpec arch) (baseBytes + eff) := by
  intro eff
  by_cases h : baseBytes + req ≤ (targetSpec arch).occupancyCliffBytes
  · have heff : eff = req := by simp [eff, h]
    rw [heff]
    exact Nat.le_trans h (cliff_le_hard_lds arch)
  · have heff : eff = 0 := by simp [eff, h]
    rw [heff, Nat.add_zero]
    exact hBase

theorem xcd_partition_divisible :
    gfx942Spec.xcdCount * 38 = gfx942Spec.computeUnits ∧
    gfx90aSpec.xcdCount * 104 = gfx90aSpec.computeUnits := by
  decide

end TenonAmd
