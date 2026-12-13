"""Physical ownership and transfers; replicas and padding are explicit."""
from dataclasses import dataclass
from .space import Space
from .maps import IndexMap, MapError
from .expr import index


class RepresentationError(ValueError): pass


@dataclass(frozen=True)
class Representation:
    logical: Space
    slots: Space
    owner: IndexMap

    def __post_init__(self):
        if self.owner.source != self.slots or self.owner.target != self.logical:
            raise RepresentationError("owner must map physical slots to logical identities")
        self.owner.validate()

    def encode(self, logical_values, padding=0):
        if len(logical_values) != self.logical.size:
            raise RepresentationError("logical value count mismatch")
        return [padding if v is None else logical_values[v] for v in self.owner.table_values()]

    def decode(self, slot_values):
        if len(slot_values) != self.slots.size:
            raise RepresentationError("physical value count mismatch")
        unset = object()
        values = [unset] * self.logical.size
        for slot, logical in enumerate(self.owner.table_values()):
            if logical is None: continue
            if values[logical] is not unset and values[logical] != slot_values[slot]:
                raise RepresentationError(f"replicas disagree for logical element {logical}")
            values[logical] = slot_values[slot]
        if any(v is unset for v in values):
            raise RepresentationError("representation does not cover every logical element")
        return values

    def reindex(self, frame):
        """frame: old slots -> new slots, a bijection. No data movement implied."""
        if frame.source != self.slots:
            raise RepresentationError("frame source must be the old physical space")
        return Representation(self.logical, frame.target, self.owner @ frame.inverse())


def from_address(logical_to_slot):
    return Representation(logical_to_slot.source, logical_to_slot.target, logical_to_slot.inverse())


def canonical_representation(logical, slot_name=None):
    slots = Space(slot_name or f"canonical:{logical.name}", logical.shape)
    return Representation(logical, slots, IndexMap(slots, logical, expr=index, name="canonical-owner"))


def derive_transfer(source, destination):
    if source.logical != destination.logical:
        raise RepresentationError("transfers need the same typed logical identities")
    preimages = source.owner.preimages()
    table = []
    for logical in destination.owner.table_values():
        if logical is None:
            table.append(None)
        elif not preimages[logical]:
            raise RepresentationError(f"missing source for logical element {logical}")
        else:
            table.append(preimages[logical][0])
    result = IndexMap(destination.slots, source.slots, table=tuple(table), name="derived-gather")
    return result.as_bit_affine() or result


def transfer_values(source, destination, source_values, padding=0):
    # Checking replicas/coverage makes a selected preimage semantically safe.
    source.decode(source_values)
    gather = derive_transfer(source, destination)
    return [padding if v is None else source_values[v] for v in gather.table_values()]
