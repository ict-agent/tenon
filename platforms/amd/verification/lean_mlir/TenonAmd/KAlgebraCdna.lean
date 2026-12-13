namespace TenonAmd

/-!
CDNA2/CDNA3 (`gfx90a` / `gfx942`) Wave64 MFMA `16x16x16` layout bijections
and 32-bank LDS XOR8 swizzle conflict-freedom / alignment proofs.
-/

def mfmaInputCoord (lane : Fin 64) (elem : Fin 4) : Fin 16 × Fin 16 :=
  (⟨lane.1 % 16, Nat.mod_lt _ (by decide)⟩,
   ⟨(lane.1 / 16) * 4 + elem.1, by omega⟩)

def mfmaInputInv (rc : Fin 16 × Fin 16) : Fin 64 × Fin 4 :=
  (⟨(rc.2.1 / 4) * 16 + rc.1.1, by omega⟩,
   ⟨rc.2.1 % 4, Nat.mod_lt _ (by decide)⟩)

theorem mfmaInput_left_inv (p : Fin 64 × Fin 4) :
    mfmaInputInv (mfmaInputCoord p.1 p.2) = p := by
  rcases p with ⟨⟨l, hl⟩, ⟨e, he⟩⟩
  ext <;> simp only [mfmaInputCoord, mfmaInputInv] <;> omega

theorem mfmaInput_right_inv (rc : Fin 16 × Fin 16) :
    mfmaInputCoord (mfmaInputInv rc).1 (mfmaInputInv rc).2 = rc := by
  rcases rc with ⟨⟨r, hr⟩, ⟨c, hc⟩⟩
  ext <;> simp only [mfmaInputCoord, mfmaInputInv] <;> omega

def mfmaAccumCoord (lane : Fin 64) (elem : Fin 4) : Fin 16 × Fin 16 :=
  (⟨(lane.1 / 16) * 4 + elem.1, by omega⟩,
   ⟨lane.1 % 16, Nat.mod_lt _ (by decide)⟩)

def mfmaAccumInv (rc : Fin 16 × Fin 16) : Fin 64 × Fin 4 :=
  (⟨(rc.1.1 / 4) * 16 + rc.2.1, by omega⟩,
   ⟨rc.1.1 % 4, Nat.mod_lt _ (by decide)⟩)

theorem mfmaAccum_left_inv (p : Fin 64 × Fin 4) :
    mfmaAccumInv (mfmaAccumCoord p.1 p.2) = p := by
  rcases p with ⟨⟨l, hl⟩, ⟨e, he⟩⟩
  ext <;> simp only [mfmaAccumCoord, mfmaAccumInv] <;> omega

theorem mfmaAccum_right_inv (rc : Fin 16 × Fin 16) :
    mfmaAccumCoord (mfmaAccumInv rc).1 (mfmaAccumInv rc).2 = rc := by
  rcases rc with ⟨⟨r, hr⟩, ⟨c, hc⟩⟩
  ext <;> simp only [mfmaAccumCoord, mfmaAccumInv] <;> omega

-- Matches `lds_swz_idx(row, col, 32)` in `HipBuilder.cpp`:
-- col_swz = col ^ (((row & 7) << 2) ^ ((row & 8) >> 1))
def ldsSwizzleMask (row : BitVec 5) : BitVec 5 :=
  ((row &&& 7#5) <<< 2) ^^^ ((row &&& 8#5) >>> 1)

def ldsSwizzleCol32 (row col : BitVec 5) : BitVec 5 :=
  col ^^^ ldsSwizzleMask row

theorem ldsSwizzleMask_low2_zero :
    ∀ row : BitVec 5, (ldsSwizzleMask row) &&& 3#5 = 0#5 := by
  decide

private theorem bitvec5_and_xor3 :
    ∀ a b : BitVec 5, (a ^^^ b) &&& 3#5 = (a &&& 3#5) ^^^ (b &&& 3#5) := by
  decide

theorem ldsSwizzleCol32_preserves_align4 (row col : BitVec 5) :
    (ldsSwizzleCol32 row col) &&& 3#5 = col &&& 3#5 := by
  rw [ldsSwizzleCol32, bitvec5_and_xor3, ldsSwizzleMask_low2_zero row, BitVec.xor_zero]

theorem ldsSwizzleCol32_bijective (row c1 c2 : BitVec 5)
    (h : ldsSwizzleCol32 row c1 = ldsSwizzleCol32 row c2) : c1 = c2 := by
  have h1 : (c1 ^^^ ldsSwizzleMask row) ^^^ ldsSwizzleMask row =
      (c2 ^^^ ldsSwizzleMask row) ^^^ ldsSwizzleMask row :=
    congrArg (· ^^^ ldsSwizzleMask row) h
  simpa [ldsSwizzleCol32, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] using h1

private theorem ldsSwizzleMask_inj8_fin :
    ∀ r1 r2 : Fin 8,
      ldsSwizzleMask (BitVec.ofNat 5 r1.1) = ldsSwizzleMask (BitVec.ofNat 5 r2.1) → r1 = r2 := by
  decide

-- Two distinct rows r1, r2 < 8 accessing the same aligned column block col
-- hit distinct 4-element (8-byte / 2-bank) LDS regions:
theorem ldsSwizzle_distinct_bank_groups_8rows (r1 r2 col : BitVec 5)
    (hr1 : r1.toNat < 8) (hr2 : r2.toNat < 8) (hne : r1 ≠ r2) :
    ldsSwizzleCol32 r1 col ≠ ldsSwizzleCol32 r2 col := by
  intro heq
  apply hne
  have hmask : ldsSwizzleMask r1 = ldsSwizzleMask r2 := by
    have h1 := congrArg (col ^^^ ·) heq
    simpa [ldsSwizzleCol32, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] using h1
  have hr1_eq : BitVec.ofNat 5 r1.toNat = r1 :=
    BitVec.eq_of_toNat_eq (by simp)
  have hr2_eq : BitVec.ofNat 5 r2.toNat = r2 :=
    BitVec.eq_of_toNat_eq (by simp)
  have hmask' : ldsSwizzleMask (BitVec.ofNat 5 r1.toNat) =
      ldsSwizzleMask (BitVec.ofNat 5 r2.toNat) := by
    simpa [hr1_eq, hr2_eq] using hmask
  have hfin := ldsSwizzleMask_inj8_fin ⟨r1.toNat, hr1⟩ ⟨r2.toNat, hr2⟩ hmask'
  have hnat : r1.toNat = r2.toNat := congrArg (fun z : Fin 8 => z.val) hfin
  exact BitVec.eq_of_toNat_eq hnat

end TenonAmd
