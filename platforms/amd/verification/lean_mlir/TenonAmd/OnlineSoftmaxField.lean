namespace TenonAmd

/-- Ordered algebraic structure equipped with a strictly positive exponential homomorphism. -/
class ExpOrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  lt : F → F → Prop
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg_cancel : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  mul_add : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel_of_pos : ∀ a, lt zero a → mul a (inv a) = one
  inv_pos_of_pos : ∀ a, lt zero a → lt zero (inv a)
  add_pos_of_pos : ∀ a b, lt zero a → lt zero b → lt zero (add a b)
  mul_pos : ∀ a b, lt zero a → lt zero b → lt zero (mul a b)
  expW : F → F
  expW_add : ∀ x y, expW (add x y) = mul (expW x) (expW y)
  expW_pos : ∀ x, lt zero (expW x)

section SoftmaxEquiv
variable {F : Type} [ExpOrderedField F]
open ExpOrderedField

def subF (a b : F) : F := add a (neg b)
def divF (a b : F) : F := mul a (inv b)

private theorem add_zero_f (a : F) : add a zero = a := by
  rw [add_comm, zero_add]

private theorem mul_one_f (a : F) : mul a one = a := by
  rw [mul_comm, one_mul]

private theorem neg_add_cancel_f (a : F) : add (neg a) a = zero := by
  rw [add_comm, add_neg_cancel]

private theorem sub_add_sub_f (a b c : F) : add (subF a b) (subF b c) = subF a c := by
  unfold subF
  rw [add_assoc, ← add_assoc (neg b) b (neg c), neg_add_cancel_f, zero_add]

private theorem expW_sub_chain (a b c : F) :
    mul (expW (subF b c)) (expW (subF a b)) = expW (subF a c) := by
  rw [mul_comm, ← expW_add, sub_add_sub_f]

private theorem mul_div_cancel_pos {s n d : F}
    (hs : lt zero s) (hd : lt zero d) :
    divF (mul s n) (mul s d) = divF n d := by
  unfold divF
  have hsd : lt zero (mul s d) := mul_pos s d hs hd
  have hinv_prod : mul (mul s d) (mul (inv s) (inv d)) = one := by
    calc mul (mul s d) (mul (inv s) (inv d))
        = mul (mul s (inv s)) (mul d (inv d)) := by
          rw [mul_assoc, ← mul_assoc d (inv s) (inv d), mul_comm d (inv s),
              mul_assoc (inv s) d (inv d), ← mul_assoc]
      _ = mul one one := by rw [mul_inv_cancel_of_pos s hs, mul_inv_cancel_of_pos d hd]
      _ = one := one_mul one
  have hinv_eq : inv (mul s d) = mul (inv s) (inv d) := by
    calc inv (mul s d)
        = mul (inv (mul s d)) one := (mul_one_f _).symm
      _ = mul (inv (mul s d)) (mul (mul s d) (mul (inv s) (inv d))) := by rw [hinv_prod]
      _ = mul (mul (mul s d) (inv (mul s d))) (mul (inv s) (inv d)) := by
          rw [← mul_assoc, mul_comm (inv (mul s d)) (mul s d)]
      _ = mul one (mul (inv s) (inv d)) := by rw [mul_inv_cancel_of_pos (mul s d) hsd]
      _ = mul (inv s) (inv d) := one_mul _
  rw [hinv_eq]
  calc mul (mul s n) (mul (inv s) (inv d))
      = mul (mul s (inv s)) (mul n (inv d)) := by
        rw [mul_assoc, ← mul_assoc n (inv s) (inv d), mul_comm n (inv s),
            mul_assoc (inv s) n (inv d), ← mul_assoc]
    _ = mul one (mul n (inv d)) := by rw [mul_inv_cancel_of_pos s hs]
    _ = mul n (inv d) := one_mul _

/-- Merging two softmax tiles stabilized at `m1` and `m2` via rescaling matches exact global softmax. -/
theorem online_softmax_two_tile_equiv
    (x1 x2 v1 v2 m1 m2 mNew : F) :
    let w1 := expW (subF x1 m1)
    let w2 := expW (subF x2 m2)
    let a1 := expW (subF m1 mNew)
    let a2 := expW (subF m2 mNew)
    let numOnline := add (mul a1 (mul w1 v1)) (mul a2 (mul w2 v2))
    let denOnline := add (mul a1 w1) (mul a2 w2)
    let numExact := add (mul (expW x1) v1) (mul (expW x2) v2)
    let denExact := add (expW x1) (expW x2)
    divF numOnline denOnline = divF numExact denExact := by
  intro w1 w2 a1 a2 numOnline denOnline numExact denExact
  have ha1w1 : mul a1 w1 = expW (subF x1 mNew) := expW_sub_chain x1 m1 mNew
  have ha2w2 : mul a2 w2 = expW (subF x2 mNew) := expW_sub_chain x2 m2 mNew
  have hw1sub : expW (subF x1 mNew) = mul (expW (neg mNew)) (expW x1) := by
    unfold subF; rw [expW_add, mul_comm]
  have hw2sub : expW (subF x2 mNew) = mul (expW (neg mNew)) (expW x2) := by
    unfold subF; rw [expW_add, mul_comm]
  have hnum : numOnline = mul (expW (neg mNew)) numExact := by
    dsimp only [numOnline, numExact]
    rw [← mul_assoc a1 w1 v1, ← mul_assoc a2 w2 v2, ha1w1, ha2w2, hw1sub, hw2sub,
        mul_assoc (expW (neg mNew)), mul_assoc (expW (neg mNew)), ← mul_add]
  have hden : denOnline = mul (expW (neg mNew)) denExact := by
    dsimp only [denOnline, denExact]
    rw [ha1w1, ha2w2, hw1sub, hw2sub, ← mul_add]
  rw [hnum, hden]
  exact mul_div_cancel_pos (expW_pos (neg mNew)) (add_pos_of_pos (expW x1) (expW x2) (expW_pos x1) (expW_pos x2))

end SoftmaxEquiv

/-- Sinkhorn denominator positivity invariant under `eps > 0`. -/
theorem sinkhorn_denom_pos (a0 a1 a2 a3 eps : Int)
    (h0 : 0 ≤ a0) (h1 : 0 ≤ a1) (h2 : 0 ≤ a2) (h3 : 0 ≤ a3) (heps : 0 < eps) :
    0 < a0 + a1 + a2 + a3 + eps := by
  omega

/-- Saturated nonlinear activation surrogate showing scalar router weight cannot cross nonlinearity. -/
def satGate (x : Int) : Int :=
  if x ≤ 0 then 0 else if 2 ≤ x then 2 else x

theorem swiglu_nonhomog_counterexample :
    3 * (satGate 1 * 1) ≠ satGate (3 * 1) * 1 := by
  decide

end TenonAmd
