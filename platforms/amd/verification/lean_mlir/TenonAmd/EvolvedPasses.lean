import TenonAmd.KAlgebraCdna

namespace TenonAmd

/-!
Layer-1 Formal Verification of Co-Evolved CDNA2/CDNA3 Passes:
1. `ZeroTransposeDuality` MFMA `16x16x16` lane bijection (`S^T = K @ Q^T` -> `P^T` -> `O^T = V^T @ P^T`).
2. `1x1` NHWC Conv2D algebraic lowering equivalence to contiguous `[N*Ho*Wo, Ci]` GEMM indexing.
3. `b128` LDS swizzle bank-conflict theorem (`xor8_b128` at `BK=32` vs `BK>=64` vs `xor8`).
4. GQA KV-group coscheduling indexing bijection and 16-lane DPP reduction (`0x0b1, 0x04e, 0x141, 0x140`) soundness.
-/

-- =========================================================================
-- 1. Zero-Transpose FlashAttention Duality (MFMA 16x16x16)
-- =========================================================================

/-- Exact duality bijection: `s_acc` / `P^T` accumulator coordinates `(row_k, col_q)`
    equal the swapped B-operand coordinates `(col_q, row_k)` required by `O^T = V^T @ P^T`
    with zero cross-lane `__shfl` or LDS transpose. -/
theorem duality_accum_to_B_operand (lane : Fin 64) (elem : Fin 4) :
    ((mfmaAccumCoord lane elem).2, (mfmaAccumCoord lane elem).1) =
      mfmaInputCoord lane elem := by
  rcases lane with ⟨l, hl⟩
  rcases elem with ⟨e, he⟩
  ext <;> simp only [mfmaAccumCoord, mfmaInputCoord]

private theorem xor16_mod16_and_lt64 (l : Nat) (hl : l < 64) :
    (l ^^^ 16) % 16 = l % 16 ∧ (l ^^^ 16) < 64 := by
  revert l hl
  decide

private theorem xor32_mod16_and_lt64 (l : Nat) (hl : l < 64) :
    (l ^^^ 32) % 16 = l % 16 ∧ (l ^^^ 32) < 64 := by
  revert l hl
  decide

/-- Wave64 softmax reduction `__shfl_xor(..., 16, 64)` and `__shfl_xor(..., 32, 64)`
    strictly preserve the query index `col_q = lane & 15` and stay within `[0, 64)`. -/
theorem duality_shfl_xor_preserves_query (lane : Fin 64) :
    ((lane.1 ^^^ 16) % 16 = lane.1 % 16 ∧ (lane.1 ^^^ 16) < 64) ∧
    ((lane.1 ^^^ 32) % 16 = lane.1 % 16 ∧ (lane.1 ^^^ 32) < 64) :=
  ⟨xor16_mod16_and_lt64 lane.1 lane.isLt, xor32_mod16_and_lt64 lane.1 lane.isLt⟩

/-- For every query row `q : Fin 16` and key index `k : Fin 16`, there is a unique
    pair `(lane, elem)` in the 4-thread group `{q, q+16, q+32, q+48}` holding `(k, q)`. -/
theorem duality_query_group_covers_keys (q k : Fin 16) :
    ∃ (g i : Fin 4),
      let lane : Fin 64 := ⟨g.1 * 16 + q.1, by omega⟩
      mfmaAccumCoord lane i = (k, q) ∧
      lane.1 % 16 = q.1 ∧
      ∀ (l' : Fin 64) (i' : Fin 4), mfmaAccumCoord l' i' = (k, q) → l' = lane ∧ i' = i := by
  have hq : q.1 < 16 := q.isLt
  have hk : k.1 < 16 := k.isLt
  refine ⟨⟨k.1 / 4, by omega⟩, ⟨k.1 % 4, Nat.mod_lt _ (by decide)⟩, ?_, ?_, ?_⟩
  · ext <;> simp only [mfmaAccumCoord] <;> omega
  · dsimp only
    omega
  · intro l' i' h'
    have hcoord :
        mfmaAccumCoord ⟨(k.1 / 4) * 16 + q.1, by omega⟩ ⟨k.1 % 4, Nat.mod_lt _ (by decide)⟩ =
          (k, q) := by
      ext <;> simp only [mfmaAccumCoord] <;> omega
    have h1 := congrArg mfmaAccumInv h'
    have h2 := congrArg mfmaAccumInv hcoord
    rw [mfmaAccum_left_inv (l', i')] at h1
    rw [mfmaAccum_left_inv (⟨(k.1 / 4) * 16 + q.1, by omega⟩, ⟨k.1 % 4, Nat.mod_lt _ (by decide)⟩)] at h2
    have heq : (l', i') = (⟨(k.1 / 4) * 16 + q.1, by omega⟩, ⟨k.1 % 4, Nat.mod_lt _ (by decide)⟩) :=
      h1.trans h2.symm
    exact ⟨congrArg Prod.fst heq, congrArg Prod.snd heq⟩

def sumNatRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumNatRange n f + f n

theorem sumNatRange_ext (n : Nat) (f g : Nat → Int)
    (h : ∀ i, i < n → f i = g i) : sumNatRange n f = sumNatRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumNatRange]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

/-- Algebraic equivalence of dualized attention:
    `S^T = K @ Q^T` and `O^T = V^T @ P^T` produce the exact transpose of `(Q @ K^T)` and `(P @ V)`. -/
theorem duality_algebraic_equiv (D Lkv : Nat)
    (Q K V : Nat → Nat → Int) (scoreFn : Int → Int) (q d : Nat) :
    let sT : Nat → Nat → Int := fun k q' => sumNatRange D (fun t => K k t * Q q' t)
    let sFwd : Nat → Nat → Int := fun q' k => sumNatRange D (fun t => Q q' t * K k t)
    let pT : Nat → Nat → Int := fun k q' => scoreFn (sT k q')
    let pFwd : Nat → Nat → Int := fun q' k => scoreFn (sFwd q' k)
    let oT := sumNatRange Lkv (fun k => V k d * pT k q)
    let oFwd := sumNatRange Lkv (fun k => pFwd q k * V k d)
    (∀ k, sT k q = sFwd q k) ∧ oT = oFwd := by
  have hs : ∀ k, sumNatRange D (fun t => K k t * Q q t) = sumNatRange D (fun t => Q q t * K k t) := by
    intro k
    exact sumNatRange_ext D _ _ (fun t _ => Int.mul_comm (K k t) (Q q t))
  refine ⟨hs, ?_⟩
  exact sumNatRange_ext Lkv _ _ (fun k _ => by dsimp only; rw [hs k, Int.mul_comm])

-- =========================================================================
-- 2. 1x1 NHWC Conv2D Algebraic Lowering Equivalence
-- =========================================================================

def convOutDim (inDim kSize stride pad : Nat) : Nat :=
  (inDim + 2 * pad - kSize) / stride + 1

theorem conv1x1_out_dim (inDim : Nat) (hPos : 0 < inDim) :
    convOutDim inDim 1 1 0 = inDim := by
  simp only [convOutDim]
  omega

def nhwcOffset (Hi Wi Ci n_i hi wi ci : Nat) : Nat :=
  ((n_i * Hi + hi) * Wi + wi) * Ci + ci

/-- For `KH = KW = 1, SH = SW = 1, PH = PW = 0`, NHWC implicit-GEMM spatial/channel
    decomposition is always in bounds (zero halo needed) and reduces identically
    to flat contiguous `[N * Ho * Wo, Ci]` GEMM indexing `gm * Ci + gk`. -/
theorem conv1x1_nhwc_eq_gemm (N Hi Wi Ci gm gk : Nat)
    (hHi : 0 < Hi) (hWi : 0 < Wi) (_hCi : 0 < Ci)
    (_hgm : gm < N * Hi * Wi) (hgk : gk < 1 * 1 * Ci) :
    let Ho := convOutDim Hi 1 1 0
    let Wo := convOutDim Wi 1 1 0
    let n_i := gm / (Ho * Wo)
    let rem := gm % (Ho * Wo)
    let ho := rem / Wo
    let wo := rem % Wo
    let k_sp := gk / Ci
    let ci := gk % Ci
    let kh := k_sp / 1
    let kw := k_sp % 1
    let hi_int : Int := Int.ofNat ho * 1 - 0 + Int.ofNat kh
    let wi_int : Int := Int.ofNat wo * 1 - 0 + Int.ofNat kw
    (hi_int = Int.ofNat ho ∧ ho < Hi) ∧
    (wi_int = Int.ofNat wo ∧ wo < Wi) ∧
    nhwcOffset Hi Wi Ci n_i ho wo ci = gm * Ci + gk := by
  have hHo : convOutDim Hi 1 1 0 = Hi := conv1x1_out_dim Hi hHi
  have hWo : convOutDim Wi 1 1 0 = Wi := conv1x1_out_dim Wi hWi
  have hgk' : gk < Ci := by omega
  have hksp : gk / Ci = 0 := Nat.div_eq_of_lt hgk'
  have hci : gk % Ci = gk := Nat.mod_eq_of_lt hgk'
  simp only [hHo, hWo, hksp, hci, Nat.zero_div, Nat.zero_mod, Int.mul_one, Int.sub_zero]
  have hHoWoPos : 0 < Hi * Wi := Nat.mul_pos hHi hWi
  have hrem : gm % (Hi * Wi) < Hi * Wi := Nat.mod_lt gm hHoWoPos
  have hho : (gm % (Hi * Wi)) / Wi < Hi :=
    (Nat.div_lt_iff_lt_mul hWi).mpr (by simpa [Nat.mul_comm] using hrem)
  have hwo : (gm % (Hi * Wi)) % Wi < Wi := Nat.mod_lt _ hWi
  refine ⟨⟨?_, hho⟩, ⟨?_, hwo⟩, ?_⟩
  · exact Int.add_zero _
  · exact Int.add_zero _
  simp only [nhwcOffset]
  have hdiv_hw : (gm % (Hi * Wi)) / Wi * Wi + (gm % (Hi * Wi)) % Wi = gm % (Hi * Wi) := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (gm % (Hi * Wi)) Wi
  have hdiv_top : (gm / (Hi * Wi)) * (Hi * Wi) + gm % (Hi * Wi) = gm := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod gm (Hi * Wi)
  have hhw : ((gm / (Hi * Wi)) * Hi + (gm % (Hi * Wi)) / Wi) * Wi + (gm % (Hi * Wi)) % Wi = gm := by
    rw [Nat.add_mul, Nat.add_assoc, hdiv_hw, Nat.mul_assoc, hdiv_top]
  rw [hhw]

-- =========================================================================
-- 3. `b128` Swizzle Conflict Condition (`xor8_b128` vs `xor8`)
-- =========================================================================

/-- Matches `lds_swz_b128_idx(row, col, 32)` in `HipBuilder.cpp`:
    `col ^ ((row & 3) << 3)`. -/
def ldsSwzB128Col32 (row col : BitVec 5) : BitVec 5 :=
  col ^^^ ((row &&& 3#5) <<< 3)

/-- Matches `lds_swz_b128_idx(row, col, 64)` in `HipBuilder.cpp`:
    `col ^ ((row & 7) << 3)`. -/
def ldsSwzB128Col64 (row col : BitVec 6) : BitVec 6 :=
  col ^^^ ((row &&& 7#6) <<< 3)

/-- 32-bank LDS index (4 bytes/bank, 2 fp16/bf16 elements/bank) at stride `BK = 32`. -/
def ldsBank32 (row : Fin 16) (colSwz : BitVec 5) : Fin 32 :=
  ⟨(row.1 * 16 + colSwz.toNat / 2) % 32, Nat.mod_lt _ (by decide)⟩

/-- 2-bank pair (`ds_read_b64` 8-byte slot) at stride `BK = 32`. -/
def ldsBankPair32 (row : Fin 16) (colSwz : BitVec 5) : Fin 16 :=
  ⟨(ldsBank32 row colSwz).1 / 2, by omega⟩

theorem ldsSwzB128Col32_preserves_align8 :
    ∀ row col : BitVec 5, (ldsSwzB128Col32 row col) &&& 7#5 = col &&& 7#5 := by
  decide

theorem ldsSwzB128Col32_bijective (row c1 c2 : BitVec 5)
    (h : ldsSwzB128Col32 row c1 = ldsSwzB128Col32 row c2) : c1 = c2 := by
  have h1 := congrArg (· ^^^ ((row &&& 3#5) <<< 3)) h
  simpa [ldsSwzB128Col32, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] using h1

/-- At `BK = 32`, `xor8_b128` collapses to 4 row offsets (`(row & 3) << 3`),
    so rows `0` and `4` (non-injective over 8 rows) receive the identical swizzled column. -/
theorem ldsSwzB128_32_collides_8rows :
    ∀ col : BitVec 5,
      ldsSwzB128Col32 0#5 col = ldsSwzB128Col32 4#5 col ∧ (0#5 : BitVec 5) ≠ 4#5 := by
  decide

/-- Over the 16 MFMA rows `0..15` at `BK = 32`, `ldsSwzB128Col32` causes an exact
    4-way bank conflict: rows `r, r+4, r+8, r+12` (for `r < 4`) map to the identical bank. -/
theorem ldsSwzB128_32_4way_bank_conflict :
    ∀ (r : Fin 4) (col : BitVec 5),
      let r0 : Fin 16 := ⟨r.1, by omega⟩
      let r1 : Fin 16 := ⟨r.1 + 4, by omega⟩
      let r2 : Fin 16 := ⟨r.1 + 8, by omega⟩
      let r3 : Fin 16 := ⟨r.1 + 12, by omega⟩
      ldsBank32 r0 (ldsSwzB128Col32 (BitVec.ofNat 5 r0.1) col) =
        ldsBank32 r1 (ldsSwzB128Col32 (BitVec.ofNat 5 r1.1) col) ∧
      ldsBank32 r0 (ldsSwzB128Col32 (BitVec.ofNat 5 r0.1) col) =
        ldsBank32 r2 (ldsSwzB128Col32 (BitVec.ofNat 5 r2.1) col) ∧
      ldsBank32 r0 (ldsSwzB128Col32 (BitVec.ofNat 5 r0.1) col) =
        ldsBank32 r3 (ldsSwzB128Col32 (BitVec.ofNat 5 r3.1) col) := by
  decide

/-- By contrast, `xor8` (`ldsSwizzleCol32`) maps all 16 MFMA rows `0..15` at `BK = 32`
    to 16 pairwise disjoint 2-bank (`ds_read_b64`) slots — zero read bank conflicts. -/
theorem ldsSwzXor8_32_16rows_conflict_free :
    ∀ (r1 r2 : Fin 16) (col : BitVec 5),
      r1 ≠ r2 →
      ldsBankPair32 r1 (ldsSwizzleCol32 (BitVec.ofNat 5 r1.1) col) ≠
        ldsBankPair32 r2 (ldsSwizzleCol32 (BitVec.ofNat 5 r2.1) col) := by
  decide

theorem ldsSwzB128Col64_preserves_align8 :
    ∀ row col : BitVec 6, (ldsSwzB128Col64 row col) &&& 7#6 = col &&& 7#6 := by
  decide

/-- At `BK = 64`, `(row & 7) << 3` takes 8 distinct 16-byte (`uint4`) slots across rows `0..7`,
    yielding conflict-free `ds_write_b128` across 8 rows. -/
theorem ldsSwzB128_64_distinct_8rows :
    ∀ (r1 r2 : Fin 8) (col : BitVec 6),
      r1 ≠ r2 →
      ldsSwzB128Col64 (BitVec.ofNat 6 r1.1) col ≠
        ldsSwzB128Col64 (BitVec.ofNat 6 r2.1) col := by
  decide

def validB128Swizzle (bm bn bk : Nat) : Bool :=
  (bk >= 64) || (bm >= 128 && bn >= 128 && bk >= 32)

/-- Pass gating justification: at `BK = 32`, `xor8_b128` is gated exclusively to
    large macro-tiles (`BM >= 128 ∧ BN >= 128`) where `ds_write` pressure dominates,
    while narrow tiles fall back to conflict-free `xor8`. -/
theorem b128_gating_bk32_iff (bm bn : Nat) :
    validB128Swizzle bm bn 32 = true ↔ bm ≥ 128 ∧ bn ≥ 128 := by
  simp [validB128Swizzle]

-- =========================================================================
-- 4. GQA KV-Group Coscheduling Equivalence & 16-Lane DPP Reduction
-- =========================================================================

def gqaKvOffset (b hkv Hkv Lkv D k d : Nat) : Nat :=
  (b * Hkv + hkv) * Lkv * D + k * D + d

def gqaQOffset (b hq Hq D d : Nat) : Nat :=
  (b * Hq + hq) * D + d

def gqaPartialOffset (b hq Hq numSplits sp : Nat) : Nat :=
  (b * Hq + hq) * numSplits + sp

/-- Bijection between coscheduled `(b, h_kv, g)` workgroups (`g < Hq / Hkv`)
    and `Hq` independent head launches `(b, hq)`. -/
theorem gqa_coschedule_bijection (Hkv G : Nat) (hG : 0 < G) :
    (∀ (hkv : Fin Hkv) (g : Fin G),
      let hq := hkv.1 * G + g.1
      hq < Hkv * G ∧ hq / G = hkv.1 ∧ hq % G = g.1) ∧
    (∀ (hq : Fin (Hkv * G)),
      (hq.1 / G) * G + (hq.1 % G) = hq.1 ∧ hq.1 / G < Hkv ∧ hq.1 % G < G) := by
  refine ⟨?_, ?_⟩
  · intro hkv g
    have h1 : hkv.1 * G + g.1 < Hkv * G := by
      have : hkv.1 + 1 ≤ Hkv := hkv.isLt
      calc
        hkv.1 * G + g.1 < hkv.1 * G + G := Nat.add_lt_add_left g.isLt _
        _ = (hkv.1 + 1) * G := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ Hkv * G := Nat.mul_le_mul_right G this
    have hdiv : (hkv.1 * G + g.1) / G = hkv.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt g.isLt,
        Nat.zero_add]
    have hmod : (hkv.1 * G + g.1) % G = g.1 := by
      rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt g.isLt]
    exact ⟨h1, hdiv, hmod⟩
  · intro hq
    have hre : (hq.1 / G) * G + hq.1 % G = hq.1 := by
      rw [Nat.mul_comm]
      exact Nat.div_add_mod hq.1 G
    have hqdiv : hq.1 / G < Hkv :=
      (Nat.div_lt_iff_lt_mul hG).mpr hq.isLt
    have hqmod : hq.1 % G < G := Nat.mod_lt hq.1 hG
    exact ⟨hre, hqdiv, hqmod⟩

/-- Coscheduling `g ∈ 0..(G-1)` under `(b, h_kv)` accesses the exact same `K/V` offset
    range and `Q`/`partial` offsets as `Hq` independent head launches. -/
theorem gqa_coschedule_offset_equiv (b hkv Hkv G Lkv D k d numSplits sp : Nat)
    (hHkv : 0 < Hkv) (hG : 0 < G) (hg : g < G) :
    let Hq := Hkv * G
    let hq := hkv * G + g
    Hq / Hkv = G ∧
    hq / (Hq / Hkv) = hkv ∧
    gqaKvOffset b (hq / (Hq / Hkv)) Hkv Lkv D k d = gqaKvOffset b hkv Hkv Lkv D k d ∧
    gqaQOffset b hq Hq D d = (b * Hq + (hkv * G + g)) * D + d ∧
    gqaPartialOffset b hq Hq numSplits sp = (b * Hq + (hkv * G + g)) * numSplits + sp := by
  have hGrp : (Hkv * G) / Hkv = G := Nat.mul_div_cancel_left G hHkv
  have hKv : (hkv * G + g) / G = hkv := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt hg, Nat.zero_add]
  refine ⟨hGrp, ?_, ?_, rfl, rfl⟩
  · rw [hGrp, hKv]
  · rw [hGrp, hKv]

-- Exact CDNA DPP-16 tree reduction (`0x0b1`, `0x04e`, `0x141`, `0x140`) for `SUB_T = 16`
def dppPartner0b1 (i : Fin 16) : Fin 16 := ⟨i.1 ^^^ 1, by revert i; decide⟩
def dppPartner04e (i : Fin 16) : Fin 16 := ⟨i.1 ^^^ 2, by revert i; decide⟩
def dppPartner141 (i : Fin 16) : Fin 16 :=
  ⟨if i.1 < 8 then 7 - i.1 else 23 - i.1, by split <;> omega⟩
def dppPartner140 (i : Fin 16) : Fin 16 := ⟨15 - i.1, by omega⟩

def dppStep (partner : Fin 16 → Fin 16) (x : Fin 16 → Int) (i : Fin 16) : Int :=
  x i + x (partner i)

def dppReduce16 (x : Fin 16 → Int) : Fin 16 → Int :=
  dppStep dppPartner140
    (dppStep dppPartner141
      (dppStep dppPartner04e
        (dppStep dppPartner0b1 x)))

def sum16 (x : Fin 16 → Int) : Int :=
  sumNatRange 16 (fun i => if h : i < 16 then x ⟨i, h⟩ else 0)

private def pairSum (x : Fin 16 → Int) (q : Fin 8) : Int :=
  x ⟨2 * q.1, by omega⟩ + x ⟨2 * q.1 + 1, by omega⟩

private def quadSum (x : Fin 16 → Int) (q : Fin 4) : Int :=
  pairSum x ⟨2 * q.1, by omega⟩ + pairSum x ⟨2 * q.1 + 1, by omega⟩

private def halfSum (x : Fin 16 → Int) (q : Fin 2) : Int :=
  quadSum x ⟨2 * q.1, by omega⟩ + quadSum x ⟨2 * q.1 + 1, by omega⟩

private theorem dpp0b1_pair_even (i : Fin 16) (h : i.1 % 2 = 0) :
    i = ⟨2 * (i.1 / 2), by omega⟩ ∧ dppPartner0b1 i = ⟨2 * (i.1 / 2) + 1, by omega⟩ := by
  revert i h; decide

private theorem dpp0b1_pair_odd (i : Fin 16) (h : i.1 % 2 ≠ 0) :
    i = ⟨2 * (i.1 / 2) + 1, by omega⟩ ∧ dppPartner0b1 i = ⟨2 * (i.1 / 2), by omega⟩ := by
  revert i h; decide

private theorem dpp04e_quad_lo (i : Fin 16) (h : (i.1 / 2) % 2 = 0) :
    (⟨i.1 / 2, by omega⟩ : Fin 8) = ⟨2 * (i.1 / 4), by omega⟩ ∧
    (⟨(dppPartner04e i).1 / 2, by omega⟩ : Fin 8) = ⟨2 * (i.1 / 4) + 1, by omega⟩ := by
  revert i h; decide

private theorem dpp04e_quad_hi (i : Fin 16) (h : (i.1 / 2) % 2 ≠ 0) :
    (⟨i.1 / 2, by omega⟩ : Fin 8) = ⟨2 * (i.1 / 4) + 1, by omega⟩ ∧
    (⟨(dppPartner04e i).1 / 2, by omega⟩ : Fin 8) = ⟨2 * (i.1 / 4), by omega⟩ := by
  revert i h; decide

private theorem dpp141_half_lo (i : Fin 16) (h : (i.1 / 4) % 2 = 0) :
    (⟨i.1 / 4, by omega⟩ : Fin 4) = ⟨2 * (i.1 / 8), by omega⟩ ∧
    (⟨(dppPartner141 i).1 / 4, by omega⟩ : Fin 4) = ⟨2 * (i.1 / 8) + 1, by omega⟩ := by
  revert i h; decide

private theorem dpp141_half_hi (i : Fin 16) (h : (i.1 / 4) % 2 ≠ 0) :
    (⟨i.1 / 4, by omega⟩ : Fin 4) = ⟨2 * (i.1 / 8) + 1, by omega⟩ ∧
    (⟨(dppPartner141 i).1 / 4, by omega⟩ : Fin 4) = ⟨2 * (i.1 / 8), by omega⟩ := by
  revert i h; decide

private theorem dpp140_full_lo (i : Fin 16) (h : i.1 / 8 = 0) :
    (⟨i.1 / 8, by omega⟩ : Fin 2) = 0 ∧
    (⟨(dppPartner140 i).1 / 8, by omega⟩ : Fin 2) = 1 := by
  revert i h; decide

private theorem dpp140_full_hi (i : Fin 16) (h : i.1 / 8 ≠ 0) :
    (⟨i.1 / 8, by omega⟩ : Fin 2) = 1 ∧
    (⟨(dppPartner140 i).1 / 8, by omega⟩ : Fin 2) = 0 := by
  revert i h; decide

private theorem dpp_stage1_eq (x : Fin 16 → Int) (i : Fin 16) :
    dppStep dppPartner0b1 x i = pairSum x ⟨i.1 / 2, by omega⟩ := by
  have hs : dppStep dppPartner0b1 x i = x i + x (dppPartner0b1 i) := rfl
  rw [hs]
  by_cases h : i.1 % 2 = 0
  · obtain ⟨hl, hr⟩ := dpp0b1_pair_even i h
    rw [congrArg x hl, congrArg x hr]; rfl
  · obtain ⟨hl, hr⟩ := dpp0b1_pair_odd i h
    rw [congrArg x hl, congrArg x hr, Int.add_comm]; rfl

private theorem dpp_stage2_eq (x : Fin 16 → Int) (i : Fin 16) :
    dppStep dppPartner04e (dppStep dppPartner0b1 x) i = quadSum x ⟨i.1 / 4, by omega⟩ := by
  have hs : dppStep dppPartner04e (dppStep dppPartner0b1 x) i =
      dppStep dppPartner0b1 x i + dppStep dppPartner0b1 x (dppPartner04e i) := rfl
  rw [hs, dpp_stage1_eq x i, dpp_stage1_eq x (dppPartner04e i)]
  by_cases h : (i.1 / 2) % 2 = 0
  · obtain ⟨hl, hr⟩ := dpp04e_quad_lo i h
    rw [congrArg (pairSum x) hl, congrArg (pairSum x) hr]; rfl
  · obtain ⟨hl, hr⟩ := dpp04e_quad_hi i h
    rw [congrArg (pairSum x) hl, congrArg (pairSum x) hr, Int.add_comm]; rfl

private theorem dpp_stage3_eq (x : Fin 16 → Int) (i : Fin 16) :
    dppStep dppPartner141 (dppStep dppPartner04e (dppStep dppPartner0b1 x)) i =
      halfSum x ⟨i.1 / 8, by omega⟩ := by
  have hs : dppStep dppPartner141 (dppStep dppPartner04e (dppStep dppPartner0b1 x)) i =
      dppStep dppPartner04e (dppStep dppPartner0b1 x) i +
      dppStep dppPartner04e (dppStep dppPartner0b1 x) (dppPartner141 i) := rfl
  rw [hs, dpp_stage2_eq x i, dpp_stage2_eq x (dppPartner141 i)]
  by_cases h : (i.1 / 4) % 2 = 0
  · obtain ⟨hl, hr⟩ := dpp141_half_lo i h
    rw [congrArg (quadSum x) hl, congrArg (quadSum x) hr]; rfl
  · obtain ⟨hl, hr⟩ := dpp141_half_hi i h
    rw [congrArg (quadSum x) hl, congrArg (quadSum x) hr, Int.add_comm]; rfl

/-- The 4-step CDNA DPP tree (`0x0b1 -> 0x04e -> 0x141 -> 0x140`) reduces any
    16-lane sub-group vector `x` to the exact sum `sum16 x` on every lane `0..15`. -/
theorem dppReduce16_exact (x : Fin 16 → Int) (i : Fin 16) :
    dppReduce16 x i = sum16 x := by
  have hsum : sum16 x = halfSum x 0 + halfSum x 1 := by
    have hl : halfSum x 0 = ((x 0 + x 1) + (x 2 + x 3)) + ((x 4 + x 5) + (x 6 + x 7)) := rfl
    have hr : halfSum x 1 = ((x 8 + x 9) + (x 10 + x 11)) + ((x 12 + x 13) + (x 14 + x 15)) := rfl
    have hs : sum16 x = 0 + x 0 + x 1 + x 2 + x 3 + x 4 + x 5 + x 6 + x 7 +
        x 8 + x 9 + x 10 + x 11 + x 12 + x 13 + x 14 + x 15 := rfl
    rw [hl, hr, hs]
    omega
  rw [hsum]
  have hs : dppReduce16 x i =
      dppStep dppPartner141 (dppStep dppPartner04e (dppStep dppPartner0b1 x)) i +
      dppStep dppPartner141 (dppStep dppPartner04e (dppStep dppPartner0b1 x)) (dppPartner140 i) := rfl
  rw [hs, dpp_stage3_eq x i, dpp_stage3_eq x (dppPartner140 i)]
  by_cases h : i.1 / 8 = 0
  · obtain ⟨hl, hr⟩ := dpp140_full_lo i h
    rw [congrArg (halfSum x) hl, congrArg (halfSum x) hr]
  · obtain ⟨hl, hr⟩ := dpp140_full_hi i h
    rw [congrArg (halfSum x) hl, congrArg (halfSum x) hr, Int.add_comm]

end TenonAmd
