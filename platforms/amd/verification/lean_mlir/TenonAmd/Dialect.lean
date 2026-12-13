namespace TenonAmd

/-- Abstract dialect parameterized by its denotational semantic domain `Sem`. -/
structure Dialect (Sem : Type u) where
  Prog : Type
  denote : Prog → Sem

/-- Constructively verified pass lowering `D1.Prog → D2.Prog` under precondition `pre`. -/
structure VerifiedPass {Sem : Type u} (D1 D2 : Dialect Sem) where
  run : D1.Prog → D2.Prog
  pre : D1.Prog → Prop
  sound : ∀ p, pre p → D2.denote (run p) = D1.denote p

/-- Sequential composition of two verified passes preserves denotational semantics. -/
def VerifiedPass.comp {Sem : Type u} {D1 D2 D3 : Dialect Sem}
    (p12 : VerifiedPass D1 D2) (p23 : VerifiedPass D2 D3)
    (hCompat : ∀ p, p12.pre p → p23.pre (p12.run p)) : VerifiedPass D1 D3 where
  run := fun p => p23.run (p12.run p)
  pre := p12.pre
  sound := by
    intro p hp
    have h2 := p23.sound (p12.run p) (hCompat p hp)
    have h1 := p12.sound p hp
    exact Eq.trans h2 h1

/-- Translation-validation gate between two dialects over a shared semantic domain. -/
structure TVPass {Sem : Type u} (D1 D2 : Dialect Sem) where
  validate : D1.Prog → D2.Prog → Bool
  validate_sound : ∀ p1 p2, validate p1 p2 = true → D2.denote p2 = D1.denote p1

/-- Executable 4-pass translation-validation chain `D0 -> D1 -> D2 -> D3 -> D4`. -/
def checkTVChain4 {Sem : Type u} {D0 D1 D2 D3 D4 : Dialect Sem}
    (v1 : TVPass D0 D1) (v2 : TVPass D1 D2) (v3 : TVPass D2 D3) (v4 : TVPass D3 D4)
    (p0 : D0.Prog) (p1 : D1.Prog) (p2 : D2.Prog) (p3 : D3.Prog) (p4 : D4.Prog) : Bool :=
  v1.validate p0 p1 && v2.validate p1 p2 && v3.validate p2 p3 && v4.validate p3 p4

/-- Passing all 4 IR TV gates implies end-to-end equivalence `D4.denote p4 = D0.denote p0`. -/
theorem tvChain4_sound {Sem : Type u} {D0 D1 D2 D3 D4 : Dialect Sem}
    (v1 : TVPass D0 D1) (v2 : TVPass D1 D2) (v3 : TVPass D2 D3) (v4 : TVPass D3 D4)
    {p0 : D0.Prog} {p1 : D1.Prog} {p2 : D2.Prog} {p3 : D3.Prog} {p4 : D4.Prog}
    (h : checkTVChain4 v1 v2 v3 v4 p0 p1 p2 p3 p4 = true) :
    D4.denote p4 = D0.denote p0 := by
  simp only [checkTVChain4, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩
  have e1 := v1.validate_sound p0 p1 h1
  have e2 := v2.validate_sound p1 p2 h2
  have e3 := v3.validate_sound p2 p3 h3
  have e4 := v4.validate_sound p3 p4 h4
  exact e4.trans (e3.trans (e2.trans e1))

end TenonAmd
