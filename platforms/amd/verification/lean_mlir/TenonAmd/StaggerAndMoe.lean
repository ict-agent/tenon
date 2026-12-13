namespace TenonAmd

/-- Stagger-K modular bijection theorem: coprime stride visits all `kTiles` without collision. -/
theorem staggerK_bijective {kTiles stride : Nat}
    (_hk : 0 < kTiles) (hcop : Nat.Coprime stride kTiles)
    (a b : Fin kTiles) (heq : (a.val * stride) % kTiles = (b.val * stride) % kTiles) :
    a = b := by
  suffices hval : a.val = b.val from Fin.ext hval
  have aux : ∀ x y : Nat, x ≤ y → y < kTiles →
      (x * stride) % kTiles = (y * stride) % kTiles → x = y := by
    intro x y hle hlt hxy
    have hx_dm := Nat.div_add_mod (x * stride) kTiles
    have hy_dm := Nat.div_add_mod (y * stride) kTiles
    have hle_mul : x * stride ≤ y * stride := Nat.mul_le_mul_right stride hle
    have hq_le : (x * stride) / kTiles ≤ (y * stride) / kTiles :=
      Nat.div_le_div_right hle_mul
    have hsub_eq : (y - x) * stride = kTiles * ((y * stride) / kTiles - (x * stride) / kTiles) := by
      rw [Nat.sub_mul, Nat.mul_sub_left_distrib]
      omega
    have hdvd : kTiles ∣ (y - x) * stride :=
      ⟨(y * stride) / kTiles - (x * stride) / kTiles, hsub_eq⟩
    have hdvd_diff : kTiles ∣ (y - x) := hcop.symm.dvd_of_dvd_mul_right hdvd
    rcases hdvd_diff with ⟨q, hq⟩
    cases q with
    | zero => omega
    | succ q' =>
      have : kTiles * (q' + 1) ≥ kTiles := Nat.le_mul_of_pos_right kTiles (Nat.succ_pos q')
      omega
  cases Nat.le_total a.val b.val with
  | inl hle => exact aux a.val b.val hle b.isLt heq
  | inr hge => exact (aux b.val a.val hge a.isLt heq.symm).symm

/-- Non-coprime Stagger-K stride (`gcd(2, 8) = 2`) collides indices `0` and `4`. -/
theorem staggerK_gcd2_not_injective :
    (0 * 2) % 8 = (4 * 2) % 8 ∧ (0 : Nat) ≠ 4 := by
  decide

/-- GQA KV head index stays strictly in bounds `< Hkv`. -/
theorem gqa_hkv_lt (hq Hq Hkv : Nat) (hkvPos : 0 < Hkv) (hdiv : Hkv ∣ Hq) (hhq : hq < Hq) :
    hq / (Hq / Hkv) < Hkv := by
  rcases hdiv with ⟨g, hg⟩
  have hgPos : 0 < g := by
    cases g with
    | zero => omega
    | succ _ => exact Nat.succ_pos _
  have hgrp : Hq / Hkv = g := by
    rw [hg, Nat.mul_div_cancel_left g hkvPos]
  rw [hgrp]
  rw [hg] at hhq
  exact (Nat.div_lt_iff_lt_mul hgPos).mpr (by simpa [Nat.mul_comm] using hhq)

/-- Monotonic MoE `offsets` guarantees pairwise disjoint token slices `[off e1, off(e1+1))`. -/
theorem moe_slices_disjoint (off : Nat → Nat)
    (hmono : ∀ i, off i ≤ off (i + 1))
    {e1 e2 x : Nat} (hlt : e1 < e2)
    (hx1 : off e1 ≤ x ∧ x < off (e1 + 1)) :
    ¬ (off e2 ≤ x ∧ x < off (e2 + 1)) := by
  have hstep : ∀ a b, a ≤ b → off a ≤ off b := by
    intro a b hab
    induction hab with
    | refl => exact Nat.le_refl _
    | step _ ih => exact Nat.le_trans ih (hmono _)
  have h12 : off (e1 + 1) ≤ off e2 := hstep (e1 + 1) e2 hlt
  omega

/-- Concrete `2x2` counterexample refuting K-loop pruning from `output_where` mask on dense GEMM. -/
theorem output_where_2x2_unsound :
    let a : Fin 2 → Fin 2 → Int := fun r c => if r.val == 0 || c.val == 1 then 1 else 0
    let b : Fin 2 → Fin 2 → Int := fun r c => if c.val == 0 || r.val == 1 then 1 else 0
    let denseC00 := a 0 0 * b 0 0 + a 0 1 * b 1 0
    let prunedC00 := a 0 0 * b 0 0
    denseC00 ≠ prunedC00 := by
  decide

end TenonAmd
