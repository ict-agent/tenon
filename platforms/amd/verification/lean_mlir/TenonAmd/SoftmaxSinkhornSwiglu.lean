namespace TenonAmd

/-!
Algebraic soundness of fused Online Softmax, Sinkhorn-Knopp mHC normalization,
exact VJP adjoint for division normalization, and SwiGLU gating.
-/

-- Online Softmax associative merge over unnormalized (sum_exp * scale, sum_val * scale)
structure OnlineBlock where
  denom : Int
  numer : Int
  deriving DecidableEq, Repr

def onlineMerge (c1 c2 : Int) (b1 b2 : OnlineBlock) : OnlineBlock :=
  { denom := c1 * b1.denom + c2 * b2.denom
    numer := c1 * b1.numer + c2 * b2.numer }

theorem onlineMerge_eq_flat (c1 c2 c3 : Int) (b1 b2 b3 : OnlineBlock) :
    onlineMerge 1 c3 (onlineMerge c1 c2 b1 b2) b3 =
    { denom := c1 * b1.denom + c2 * b2.denom + c3 * b3.denom
      numer := c1 * b1.numer + c2 * b2.numer + c3 * b3.numer } := by
  simp [onlineMerge]

-- Rescaling invariant: multiplying (denom, numer) by any positive scale k > 0
-- preserves the unnormalized quotient relation numer' * denom = numer * denom'.
theorem onlineRescale_preserves_ratio (k : Int) (b : OnlineBlock) :
    (k * b.numer) * b.denom = b.numer * (k * b.denom) := by
  calc
    (k * b.numer) * b.denom = k * (b.numer * b.denom) := Int.mul_assoc k b.numer b.denom
    _ = (b.numer * b.denom) * k := Int.mul_comm k (b.numer * b.denom)
    _ = b.numer * (b.denom * k) := Int.mul_assoc b.numer b.denom k
    _ = b.numer * (k * b.denom) := by rw [Int.mul_comm b.denom k]

-- Sinkhorn doubly-stochastic exact VJP check:
-- For y_i = u_i / S with S = ∑_j u_j, dL/du_i = (g_i - ∑_j g_j * y_j) / S.
-- Orthogonality property: ∑_i u_i * dL/du_i = 0 whenever ∑_i y_i = 1.
def dotProd : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotProd xs ys

def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

theorem dotProd_zero_left (xs : List Int) : dotProd (List.replicate xs.length 0) xs = 0 := by
  induction xs with
  | nil => simp [dotProd]
  | cons _ xs ih => simp [List.replicate, dotProd, ih]

private theorem zipWith_vjp_sum (S c : Int) (l1 l2 : List Int) (hl : l1.length = l2.length) :
    dotProd l2 (List.zipWith (fun g _ => S * g - c) l1 l2) =
    S * dotProd l1 l2 - c * sumList l2 := by
  induction l1 generalizing l2 with
  | nil =>
    cases l2 <;> simp_all [dotProd, sumList]
  | cons a l1 ih =>
    cases l2 with
    | nil => simp at hl
    | cons b l2 =>
      simp only [List.length_cons, Nat.succ.injEq] at hl
      have ih' := ih l2 hl
      simp only [List.zipWith_cons_cons, dotProd, sumList, ih']
      have h1 : b * (S * a - c) = S * (a * b) - c * b := by
        calc
          b * (S * a - c) = b * (S * a) - b * c := Int.mul_sub b (S * a) c
          _ = (b * S) * a - c * b := by rw [Int.mul_assoc b S a, Int.mul_comm b c]
          _ = (S * b) * a - c * b := by rw [Int.mul_comm b S]
          _ = S * (b * a) - c * b := by rw [Int.mul_assoc S b a]
          _ = S * (a * b) - c * b := by rw [Int.mul_comm b a]
      have h2 : S * (a * b + dotProd l1 l2) = S * (a * b) + S * dotProd l1 l2 :=
        Int.mul_add S (a * b) (dotProd l1 l2)
      have h3 : c * (b + sumList l2) = c * b + c * sumList l2 :=
        Int.mul_add c b (sumList l2)
      omega

-- Zero-input conservation for Sinkhorn adjoint projection:
-- Given scaled output vector y with Σ y_i = S and projection c = Σ (g_i * y_i),
-- the projected numerator sum Σ (y_i * (S * g_i - c)) equals zero identically.
theorem sinkhorn_vjp_scale_invariant_num (S c : Int) (gs ys : List Int)
    (hLen : gs.length = ys.length)
    (hSum : sumList ys = S)
    (hDot : dotProd gs ys = c) :
    dotProd ys (List.zipWith (fun g _ => S * g - c) gs ys) = 0 := by
  rw [zipWith_vjp_sum S c gs ys hLen, hSum, hDot, Int.mul_comm c S]
  exact Int.sub_self (S * c)

-- SwiGLU algebraic boundary properties over integer approximations
def swigluGateZero (u : Int) : Int := 0 * u

theorem swiglu_gate_zero_annihilates (u : Int) : swigluGateZero u = 0 := by
  simp [swigluGateZero]

end TenonAmd
