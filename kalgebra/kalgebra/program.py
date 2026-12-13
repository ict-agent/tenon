"""Programs of atomic instructions, preserving routing and reset effects."""

from collections import Counter
from dataclasses import dataclass

from .atoms import (
    MmaAtom,
    ContractError,
    I8_MIN,
    I8_MAX,
    I32_MIN,
    I32_MAX,
    checked_integer,
    checked_float,
    is_float_policy,
    accumulator_result,
)
from .maps import IndexMap
from .representation import Representation


@dataclass(frozen=True)
class MmaInstance:
    atom: MmaAtom
    a_bind: IndexMap
    b_bind: IndexMap
    c_bind: IndexMap
    initialize: bool = True

    def __post_init__(self):
        for port, binding, label in ((self.atom.a, self.a_bind, "A"),
                                      (self.atom.b, self.b_bind, "B"),
                                      (self.atom.c, self.c_bind, "C")):
            if binding.source != port.slots:
                raise ContractError(f"{label} binding must start at the atom's port")
        if not isinstance(self.initialize, bool):
            raise ContractError("initialize must be a boolean")


@dataclass(frozen=True)
class MmaProgram:
    a: Representation
    b: Representation
    c: Representation
    instances: tuple
    name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "instances", tuple(self.instances))
        for rep, label in ((self.a, "A"), (self.b, "B"), (self.c, "C")):
            if len(rep.logical.shape) != 2:
                raise ContractError(f"program {label} requires a two-dimensional logical space")
        m, k = self.a.logical.shape
        bk, n = self.b.logical.shape
        if k != bk or self.c.logical.shape != (m, n):
            raise ContractError("program logical A[M,K], B[K,N], C[M,N] shapes disagree")
        if self.instances:
            has_float = any(is_float_policy(inst.atom.numeric_policy) for inst in self.instances)
            has_int = any(not is_float_policy(inst.atom.numeric_policy) for inst in self.instances)
            if has_float and has_int:
                raise ContractError("program cannot mix integer and floating-point MMA policies")
        for instance in self.instances:
            for binding, rep, access, label in (
                (instance.a_bind, self.a, instance.atom.a_access, "A"),
                (instance.b_bind, self.b, instance.atom.b_access, "B"),
                (instance.c_bind, self.c, instance.atom.c_access, "C"),
            ):
                if binding.target != rep.slots:
                    raise ContractError(f"{label} binding ends at the wrong program space")
                for local_slot in set(access.table_values()):
                    slot = binding(local_slot)
                    if slot is None or rep.owner(slot) is None:
                        raise ContractError(f"{label} binding uses a missing/padded program slot")

    @property
    def shape(self):
        m, k = self.a.logical.shape
        return m, self.b.logical.shape[1], k

    def _routed_steps(self, instance):
        atom = instance.atom
        # Materialize each declared finite map once. These remain native access
        # routes; no reconstruction of a canonical arithmetic loop occurs.
        a_bind, b_bind, c_bind = (instance.a_bind.table_values(),
                                 instance.b_bind.table_values(),
                                 instance.c_bind.table_values())
        for a, b, c in zip(atom.a_access.table_values(),
                           atom.b_access.table_values(),
                           atom.c_access.table_values()):
            yield a_bind[a], b_bind[b], c_bind[c]

    def execute(self, a_slots, b_slots, c_slots=None):
        """Run native access/binding maps and return physical accumulator slots."""
        a_slots, b_slots = list(a_slots), list(b_slots)
        if len(a_slots) != self.a.slots.size or len(b_slots) != self.b.slots.size:
            raise ContractError("input array lengths disagree with physical slot spaces")
        use_float = bool(self.instances) and is_float_policy(self.instances[0].atom.numeric_policy)
        if use_float:
            a_slots = [checked_float(x, "A float") for x in a_slots]
            b_slots = [checked_float(x, "B float") for x in b_slots]
        else:
            a_slots = [checked_integer(x, I8_MIN, I8_MAX, "A I8") for x in a_slots]
            b_slots = [checked_integer(x, I8_MIN, I8_MAX, "B I8") for x in b_slots]
        # decode checks consistency of replicated operands, separately from routes.
        self.a.decode(a_slots)
        self.b.decode(b_slots)
        zero = 0.0 if use_float else 0
        if c_slots is None:
            result = [zero] * self.c.slots.size
        else:
            result = list(c_slots)
            if len(result) != self.c.slots.size:
                raise ContractError("accumulator length disagrees with physical slot space")
            if use_float:
                result = [checked_float(x, "C float") for x in result]
            else:
                result = [checked_integer(x, I32_MIN, I32_MAX, "C I32") for x in result]
            self.c.decode(result)
        for instance in self.instances:
            steps = list(self._routed_steps(instance))
            outputs = {c for _, _, c in steps}
            if instance.initialize:
                for c in outputs:
                    result[c] = zero
            for a, b, c in steps:
                result[c] += a_slots[a] * b_slots[b]
            for c in outputs:
                result[c] = accumulator_result(result[c], instance.atom.numeric_policy)
        self.c.decode(result)
        return result

    def _symbolic_state(self):
        states = [Counter() for _ in range(self.c.slots.size)]
        live = [True] * self.c.slots.size
        a_owner, b_owner, c_owner = (self.a.owner.table_values(),
                                    self.b.owner.table_values(),
                                    self.c.owner.table_values())
        for instance in self.instances:
            steps = list(self._routed_steps(instance))
            if instance.initialize:
                for c in {c for _, _, c in steps}:
                    states[c].clear()
                    live[c] = False
            for a, b, c in steps:
                states[c][(a_owner[a], b_owner[b])] += 1
        # Logical replicas must denote the same expression, not extra products.
        logical = {}
        for slot in range(self.c.slots.size):
            owner = c_owner[slot]
            if owner is None:
                continue
            state = (states[slot], live[slot])
            if owner in logical and logical[owner] != state:
                raise ContractError(f"replicated C element {owner} has inconsistent symbolic values")
            logical[owner] = state
        if len(logical) != self.c.logical.size:
            raise ContractError("output representation does not cover the logical matrix")
        return logical

    def incidence(self):
        """Return surviving (C, A, B) products with multiplicity after resets."""
        result = Counter()
        for c, (state, _) in self._symbolic_state().items():
            for (a, b), count in state.items():
                result[(c, a, b)] += count
        return result

    def initial_live(self):
        """Logical output ordinals whose original accumulator term survives."""
        return {c for c, (_, live) in self._symbolic_state().items() if live}

    def validate_dense(self, *, accumulate=False):
        """Independently compare native products with logical dense matmul.

        This checks operands, reduction identity, output association, multiplicity
        and initialization. It deliberately does not infer correctness from a
        layout bijection or from equal instruction shape.
        """
        m, n, k = self.shape
        expected = Counter((row * n + col, row * k + red, red * n + col)
                           for row in range(m) for col in range(n) for red in range(k))
        actual = self.incidence()
        if actual != expected:
            missing, extra = expected - actual, actual - expected
            raise ContractError(
                f"dense incidence mismatch: missing {sum(missing.values())}, "
                f"extra {sum(extra.values())}; "
                f"first missing {next(iter(missing.items()), None)}, "
                f"first extra {next(iter(extra.items()), None)}"
            )
        expected_live = set(range(m * n)) if accumulate else set()
        actual_live = self.initial_live()
        if actual_live != expected_live:
            raise ContractError(
                f"initial accumulator mismatch: expected {len(expected_live)} live, "
                f"got {len(actual_live)}"
            )
        return True
