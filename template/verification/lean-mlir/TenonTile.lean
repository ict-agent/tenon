-- SPDX-License-Identifier: MIT
import LeanMLIR.Framework.Basic

/-!
The dense f16_f32 fragment of LowerToKAlgebraPass.
The input and accumulator encodings are opaque. Both operations must use the
same update function and visit the K coordinates in the same order.
-/
namespace TenonTile

abbrev Input (rows cols : Nat) := Fin rows → Fin cols → BitVec 16
abbrev Acc (rows cols : Nat) := Fin rows → Fin cols → BitVec 32
abbrev Fma := BitVec 16 → BitVec 16 → BitVec 32 → BitVec 32

/-- Compose the updates in program order, then apply them to the initial value. -/
def composeSteps {α : Type} (step : α → BitVec 32 → BitVec 32)
    (xs : List α) : BitVec 32 → BitVec 32 :=
  xs.foldr (fun x (rest : BitVec 32 → BitVec 32) acc => rest (step x acc)) id

/-- A running accumulator executes the same sequence without reassociation. -/
theorem composeSteps_eq_foldl {α : Type} (step : α → BitVec 32 → BitVec 32)
    (xs : List α) (init : BitVec 32) :
    composeSteps step xs init = xs.foldl (fun acc x => step x acc) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih => exact ih (step x init)

def tileMatmul (m n k : Nat) (fma : Fma)
    (a : Input m k) (b : Input k n) (c : Acc m n) : Acc m n :=
  fun i j =>
    composeSteps (fun t : Fin k => fma (a i t) (b t j))
      (List.ofFn (fun t : Fin k => t)) (c i j)

def mmaAtom (m n k : Nat) (fma : Fma)
    (a : Input m k) (b : Input k n) (c : Acc m n) : Acc m n :=
  fun i j =>
    (List.ofFn (fun t : Fin k => t)).foldl
      (fun acc t => fma (a i t) (b t j) acc) (c i j)

theorem tile_eq_mma (m n k : Nat) (fma : Fma)
    (a : Input m k) (b : Input k n) (c : Acc m n) :
    tileMatmul m n k fma a b c = mmaAtom m n k fma a b c := by
  funext i j
  exact composeSteps_eq_foldl (fun t : Fin k => fma (a i t) (b t j))
    (List.ofFn (fun t : Fin k => t)) (c i j)

/-- Shapes are logical tensor extents, independent of the selected hardware atom. -/
inductive Ty (m n k : Nat) where
  | lhs
  | rhs
  | acc
  deriving DecidableEq

@[reducible]
instance (m n k : Nat) : TyDenote (Ty m n k) where
  toType
    | .lhs => Input m k
    | .rhs => Input k n
    | .acc => Acc m n

/-- A combined language lets both sides share one typed SSA context. -/
inductive Op where
  | tileMatmul (fma : Fma)
  | mmaAtom (fma : Fma)

abbrev IR (m n k : Nat) : Dialect where
  Op := TenonTile.Op
  Ty := TenonTile.Ty m n k

instance (m n k : Nat) : DialectSignature (IR m n k) where
  signature _ := ⟨[.lhs, .rhs, .acc], [], [.acc], .pure⟩

def pack (m n k : Nat) (v : Acc m n) :
    HVector (TyDenote.toType (β := Ty m n k)) [.acc] :=
  .cons v .nil

@[reducible]
instance (m n k : Nat) : DialectDenote (IR m n k) where
  denote
    | .tileMatmul fma, .cons a (.cons b (.cons c .nil)), _ =>
        pack m n k (tileMatmul m n k fma a b c)
    | .mmaAtom fma, .cons a (.cons b (.cons c .nil)), _ =>
        pack m n k (mmaAtom m n k fma a b c)

def instruction {m n k : Nat} {Γ : Ctxt (Ty m n k)} (op : Op)
    (a : Γ.Var .lhs) (b : Γ.Var .rhs) (c : Γ.Var .acc) :
    Expr (IR m n k) Γ .pure [.acc] :=
  Expr.mk (d := IR m n k) (op := op) (ty_eq := rfl) (eff_le := EffectKind.pure_le _)
    (args := .cons a (.cons b (.cons c .nil))) (regArgs := .nil)

/-- The two pure SSA expressions have identical denotations in every valuation. -/
theorem lowerToMma_correct (m n k : Nat) (fma : Fma)
    {Γ : Ctxt (Ty m n k)} (a : Γ.Var .lhs) (b : Γ.Var .rhs) (c : Γ.Var .acc)
    (v : Γ.Valuation) :
    (instruction (.tileMatmul fma) a b c).denoteOp v =
    (instruction (.mmaAtom fma) a b c).denoteOp v := by
  exact congrArg (pack m n k) (tile_eq_mma m n k fma
    (Ctxt.Valuation.eval v a) (Ctxt.Valuation.eval v b) (Ctxt.Valuation.eval v c))

/-- Public proposition specialized by the shape of the input MLIR operation. -/
def Equivalent (m n k : Nat) : Prop :=
  ∀ (fma : Fma) (Γ : Ctxt (Ty m n k))
    (a : Γ.Var .lhs) (b : Γ.Var .rhs) (c : Γ.Var .acc) (v : Γ.Valuation),
    (instruction (.tileMatmul fma) a b c).denoteOp v =
    (instruction (.mmaAtom fma) a b c).denoteOp v

theorem dense_rewrite (m n k : Nat) : Equivalent m n k := by
  intro fma Γ a b c v
  exact lowerToMma_correct m n k fma a b c v

end TenonTile
