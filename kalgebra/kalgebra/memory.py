"""Explicit load/store routing contracts; no implicit layout conversion."""
from dataclasses import dataclass
from .maps import IndexMap
from .space import Space
from .expr import index
from .representation import Representation, derive_transfer


@dataclass(frozen=True)
class CopyAtom:
    name: str
    source: Representation
    destination: Representation
    gather: IndexMap
    element_bits: int = 8
    padding_value: int = 0
    kind: str = "copy"

    def __post_init__(self):
        if self.source.logical != self.destination.logical:
            raise ValueError("copy must preserve logical element identities")
        if self.gather.source != self.destination.slots or self.gather.target != self.source.slots:
            raise ValueError("gather must map destination slots to source slots")
        if type(self.element_bits) is not int or self.element_bits <= 0:
            raise ValueError("element width must be positive")
        for d in range(self.destination.slots.size):
            logical, s = self.destination.owner(d), self.gather(d)
            if logical is None:
                if s is not None:
                    raise ValueError("padding destinations must use explicit fill")
            elif s is None or self.source.owner(s) != logical:
                raise ValueError(f"copy owner equation fails at destination slot {d}")

    @classmethod
    def derive(cls, source, destination, *, name="derived-copy", element_bits=8, padding_value=0):
        return cls(name, source, destination, derive_transfer(source, destination), element_bits, padding_value)

    def execute(self, source_values):
        # Includes alias consistency and full logical coverage checks.
        self.source.decode(source_values)
        return [self.padding_value if s is None else source_values[s]
                for s in self.gather.table_values()]

    @property
    def payload_bits(self):
        return sum(i is not None for i in self.gather.table_values()) * self.element_bits


@dataclass(frozen=True)
class LoadAtom(CopyAtom):
    kind: str = "load"


@dataclass(frozen=True)
class StoreAtom(CopyAtom):
    kind: str = "store"


@dataclass(frozen=True)
class CopyInstruction:
    """A partial atomic read/write relation, separate from logical ownership.

    The finite iteration domain lists transferred elements. Repeated scalar or
    vector/block instructions are represented by explicit native read/write
    maps. Distinct iteration points must have distinct destinations. A routing
    contract alone does not claim the target ISA supports an arbitrary gather.
    """
    name: str
    source: Space
    destination: Space
    iteration: Space
    read: IndexMap
    write: IndexMap
    element_bits: int = 8

    def __post_init__(self):
        if (self.read.source != self.iteration or self.read.target != self.source
                or self.write.source != self.iteration or self.write.target != self.destination):
            raise ValueError("copy instruction has incompatible access-map types")
        reads, writes = self.read.table_values(), self.write.table_values()
        if None in reads or None in writes:
            raise ValueError("atomic read/write maps must explicitly enumerate valid transfers")
        if len(set(writes)) != len(writes):
            raise ValueError("copy instruction writes one slot more than once")
        if type(self.element_bits) is not int or self.element_bits <= 0:
            raise ValueError("element width must be a positive integer")

    def execute(self, source_values, destination_values=None):
        if len(source_values) != self.source.size:
            raise ValueError("source physical size mismatch")
        result = [None] * self.destination.size if destination_values is None else list(destination_values)
        if len(result) != self.destination.size:
            raise ValueError("destination physical size mismatch")
        for i in range(self.iteration.size):
            result[self.write(i)] = source_values[self.read(i)]
        return result


def lower_copy_plan(plan, source, destination, *, block_elements=1, element_bits=8):
    """Lower bounded block commands to explicit atomic element-access contracts.

    For the Ascend I8 Load2D example, block_elements=512 and element_bits=8.
    Alignment, memory-level eligibility and synchronization are additional ISA
    obligations, not consequences of the owner equation.
    """
    if type(block_elements) is not int or block_elements <= 0:
        raise ValueError("block size must be a positive integer")
    if (destination.size != len(plan.mapping) * block_elements
            or source.size < (max(plan.mapping, default=-1) + 1) * block_elements):
        raise ValueError("copy-plan spaces disagree with its block unit")
    # Validate the public plan before treating its commands as executable IR.
    written = set()
    result = []
    for number, command in enumerate(plan.commands):
        for d, s in command.pairs():
            if not 0 <= d < len(plan.mapping) or d in written or plan.mapping[d] != s:
                raise ValueError("copy plan overlaps or differs from its declared map")
            written.add(d)
        iteration = Space(f"copy-command-{number}.elements", (command.repeats, block_elements))
        repeat, element = index // block_elements, index % block_elements
        read = IndexMap(iteration, source,
                        (command.src_start + repeat * command.src_stride) * block_elements + element,
                        name="repeat source access")
        write = IndexMap(iteration, destination,
                         (command.dst_start + repeat * (command.dst_gap + 1)) * block_elements + element,
                         name="repeat destination access")
        result.append(CopyInstruction(f"repeat-copy-{number}", source, destination, iteration,
                                      read, write, element_bits))
    if len(written) != len(plan.mapping):
        raise ValueError("copy plan does not cover destination")
    return tuple(result)


@dataclass(frozen=True)
class Pipeline:
    """GM-like input representations -> native MMA program -> output representation."""
    program: object
    load_a: LoadAtom
    load_b: LoadAtom
    store_c: StoreAtom

    def __post_init__(self):
        if (self.load_a.destination != self.program.a or self.load_b.destination != self.program.b
                or self.store_c.source != self.program.c):
            raise ValueError("pipeline bindings mismatch")

    @classmethod
    def derive(cls, program, input_a, input_b, output_c):
        return cls(program,
                   LoadAtom.derive(input_a, program.a, name="load-A"),
                   LoadAtom.derive(input_b, program.b, name="load-B"),
                   StoreAtom.derive(program.c, output_c, name="store-C", element_bits=32))

    def execute(self, a, b, c=None):
        if c is not None:
            # The initial accumulator uses the same externally visible C representation.
            c = CopyAtom.derive(self.store_c.destination, self.program.c, element_bits=32).execute(c)
        native_c = self.program.execute(self.load_a.execute(a), self.load_b.execute(b), c)
        return self.store_c.execute(native_c)
