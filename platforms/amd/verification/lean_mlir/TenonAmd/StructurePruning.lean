namespace TenonAmd

inductive MaskSource where
  | inputStructure
  | outputWhere
  deriving DecidableEq, Repr

inductive SparsityKind where
  | causal (offset : Int)
  | slidingWindow (win : Nat)
  | blockSparse
  deriving DecidableEq, Repr

def canPruneKLoop : MaskSource → Bool
  | .inputStructure => true
  | .outputWhere => false

def isCausalValid (q k : Nat) : Bool :=
  decide (k ≤ q)

def isSwaValid (win q k : Nat) : Bool :=
  decide (k ≤ q) && decide (q < k + win)

def maskedRangeSum (n : Nat) (f : Nat → Int) (mask : Nat → Bool) : Int :=
  match n with
  | 0 => 0
  | k + 1 => maskedRangeSum k f mask + if mask k then f k else 0

def rangeSum (lo hi : Nat) (f : Nat → Int) : Int :=
  match hi with
  | 0 => 0
  | k + 1 =>
    if k < lo then 0 else rangeSum lo k f + f k

theorem rangeSum_prefix_eq_masked (q L : Nat) (f : Nat → Int) :
    maskedRangeSum L f (fun k => decide (k ≤ q)) =
    rangeSum 0 (min L (q + 1)) f := by
  induction L with
  | zero =>
    simp [maskedRangeSum, rangeSum]
  | succ k ih =>
    by_cases hk : k ≤ q
    · have hmin : min (k + 1) (q + 1) = min k (q + 1) + 1 := by omega
      have hk_lt : k < q + 1 := by omega
      have hmin_k : min k (q + 1) = k := by omega
      simp only [maskedRangeSum, decide_eq_true hk, ↓reduceIte, ih, hmin, hmin_k, rangeSum, Nat.not_lt_zero,
        ↓reduceIte]
    · have hmin : min (k + 1) (q + 1) = min k (q + 1) := by omega
      simp [maskedRangeSum, hk, ih, hmin]

theorem causal_pruning_sound (q L : Nat) (f : Nat → Int) :
    maskedRangeSum L f (isCausalValid q) = rangeSum 0 (min L (q + 1)) f := by
  unfold isCausalValid
  exact rangeSum_prefix_eq_masked q L f

theorem swa_range_equiv (win q L : Nat) (_hWin : win > 0) :
    let lo := if q + 1 ≥ win then q + 1 - win else 0
    ∀ k, k < L → (isSwaValid win q k = true ↔ (lo ≤ k ∧ k < min L (q + 1))) := by
  intro lo k hkL
  simp only [isSwaValid, Bool.and_eq_true, decide_eq_true_eq]
  by_cases hq : q + 1 ≥ win
  · have hlo : lo = q + 1 - win := by simp [lo, hq]
    rw [hlo]
    omega
  · have hlo : lo = 0 := by simp [lo, hq]
    rw [hlo]
    omega

theorem swa_masked_sum_split (win q L : Nat) (f : Nat → Int) (_hWin : win > 0) :
    ∀ k, k < L → min L (q + 1) ≤ k → (if isSwaValid win q k then f k else 0) = 0 := by
  intro k hkL hk
  simp only [isSwaValid, Bool.and_eq_true, decide_eq_true_eq]
  have hFalse : ¬ (k ≤ q ∧ q < k + win) := by omega
  simp [hFalse]

theorem block_sparse_inactive_zero (active : Nat → Bool) (f : Nat → Int) (k : Nat)
    (hInactive : active k = false) :
    (if active k then f k else 0) = 0 := by
  simp [hInactive]

theorem output_where_rejected :
    canPruneKLoop .outputWhere = false ∧ canPruneKLoop .inputStructure = true := by
  decide

end TenonAmd
