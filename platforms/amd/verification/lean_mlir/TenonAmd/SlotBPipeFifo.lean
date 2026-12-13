namespace TenonAmd

/-- Finite VMEM FIFO automaton modeling double-buffered CDNA loop draining (`Slot B` odd-K hazard). -/
structure FifoPipeState where
  fifo : List Nat
  deriving DecidableEq, Repr, Inhabited

inductive PipeGuard where
  | isLast1
  | parityOdd
  deriving DecidableEq, Repr, Inhabited

def checkFifoStep (guard : PipeGuard) (k K : Nat) (s : FifoPipeState) : Except String FifoPipeState :=
  let slotCurr := k % 2
  let slotNext := (k + 1) % 2
  let fifoAfterIssue := s.fifo ++ [slotNext]
  let waitKeep := match guard with
    | .isLast1 => if k + 1 < K then 1 else 0
    | .parityOdd => if k % 2 == 1 then 0 else 1
  let drainCnt := fifoAfterIssue.length - min fifoAfterIssue.length waitKeep
  let fifoAfterWait := fifoAfterIssue.drop drainCnt
  if fifoAfterWait.contains slotCurr then
    .error "RAW_VMEM_HAZARD: in-flight slot consumed before s_waitcnt drain"
  else
    .ok { fifo := fifoAfterWait }

def runFifoLoopFrom (guard : PipeGuard) (K : Nat) : Nat → FifoPipeState → Except String FifoPipeState
  | 0, s => .ok s
  | n + 1, s =>
    let k := K - (n + 1)
    match checkFifoStep guard k K s with
    | .ok s' => runFifoLoopFrom guard K n s'
    | .error e => .error e

def evalLoopFifoPipe (guard : PipeGuard) (K : Nat) : Except String FifoPipeState :=
  let init : FifoPipeState := { fifo := if K > 0 then [0] else [] }
  match runFifoLoopFrom guard K K init with
  | .error e => .error e
  | .ok sEnd =>
    if sEnd.fifo.isEmpty then .ok sEnd
    else .error "NON_QUIESCENT_EXIT: buffer FIFO still non-empty at kernel/epilogue boundary"

def isFifoErr {α : Type} : Except String α → Bool
  | .error _ => true
  | .ok _ => false

def isFifoOk {α : Type} : Except String α → Bool
  | .ok _ => true
  | .error _ => false

/-- Buggy parity-drain passes even-K smoke tests (`L=1024, K=16`). -/
theorem slotB_parity_drain_passes_evenK16 :
    isFifoOk (evalLoopFifoPipe .parityOdd 16) = true := by
  decide

/-- Buggy parity-drain fails on odd-K tail (`L=320, K=5`), stranding `slot 1` in flight. -/
theorem slotB_parity_drain_fails_oddK5 :
    isFifoErr (evalLoopFifoPipe .parityOdd 5) = true := by
  decide

private theorem isLast1_fifo_step_true {k K : Nat} (hk : k + 1 < K) (slot : Nat)
    (heq : slot = k % 2) :
    checkFifoStep .isLast1 k K { fifo := [slot] } = Except.ok { fifo := [(k + 1) % 2] } := by
  unfold checkFifoStep
  subst heq
  simp [hk]
  omega

private theorem isLast1_fifo_step_last {k K : Nat} (hk : k + 1 = K) :
    checkFifoStep .isLast1 k K { fifo := [k % 2] } = Except.ok { fifo := [] } := by
  unfold checkFifoStep
  have hnot : ¬ (k + 1 < K) := by omega
  simp [hnot]

private theorem runFifoLoopFrom_isLast1 (K n idx : Nat) (hidx : idx + n = K) (hn : 0 < n) :
    runFifoLoopFrom .isLast1 K n { fifo := [idx % 2] } = Except.ok { fifo := [] } := by
  induction n generalizing idx with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      simp only [runFifoLoopFrom]
      have hidxk : K - 1 = idx := by omega
      have hlast : idx + 1 = K := by omega
      rw [hidxk, isLast1_fifo_step_last hlast]
    | succ m' =>
      simp only [runFifoLoopFrom]
      have hidxk : K - (m' + 1 + 1) = idx := by omega
      have hlt : idx + 1 < K := by omega
      rw [hidxk, isLast1_fifo_step_true hlt (idx % 2) rfl]
      exact ih (idx + 1) (by omega) (Nat.succ_pos m')

/-- Fixed `isLast 1` (`k + 1 < K`) drain proves hazard-free quiescent completion for ALL `K >= 1`. -/
theorem slotB_isLast_fix_verified_allK (K : Nat) (hK : 0 < K) :
    evalLoopFifoPipe .isLast1 K = Except.ok { fifo := [] } := by
  unfold evalLoopFifoPipe
  have h0 : 0 + K = K := Nat.zero_add K
  have hne : (if K > 0 then [0] else ([] : List Nat)) = [0] := by simp [hK]
  rw [hne]
  change (match runFifoLoopFrom .isLast1 K K { fifo := [0 % 2] } with
    | Except.error e => Except.error e
    | Except.ok sEnd => if sEnd.fifo.isEmpty then Except.ok sEnd else Except.error "NON_QUIESCENT_EXIT: buffer FIFO still non-empty at kernel/epilogue boundary") = Except.ok { fifo := [] }
  rw [runFifoLoopFrom_isLast1 K K 0 h0 hK]
  rfl

end TenonAmd
