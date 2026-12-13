"""Derive native atom bindings from numerical incidence, not syntax patterns.

This prototype handles exact dense GEMM product incidence with complete tiles.
It can recover the three axes after independent arbitrary permutations of A,
B and C identities. Coordinates are a *result* of factorization here, rather
than a required canonical chart of the input program.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .maps import IndexMap
from .space import Space
from .representation import Representation, derive_transfer
from .atoms import MmaAtom
from .program import MmaInstance, MmaProgram


class TensorizationError(ValueError):
    pass


@dataclass(frozen=True)
class GemmStructure:
    m: int
    n: int
    k: int
    a_ids: dict[tuple[int, int], int]
    b_ids: dict[tuple[int, int], int]
    c_ids: dict[tuple[int, int], int]

    @property
    def product_count(self):
        return self.m * self.n * self.k


def recover_gemm(program: MmaProgram) -> GemmStructure:
    """Recover a dense GEMM's axes from its effective product hypergraph.

    A values with the same C-neighborhood form an M row. B values with the
    same C-neighborhood form an N column. Connected components of the A--B
    product graph form K slices. The full Cartesian incidence is then checked;
    sharing similar neighborhoods alone is insufficient evidence.
    """
    incidence = program.incidence()
    if not incidence:
        raise TensorizationError("Cannot factor an empty product incidence")
    if any(count != 1 for count in incidence.values()):
        raise TensorizationError("Dense GEMM recovery requires each product exactly once")
    a_to_c, b_to_c = defaultdict(set), defaultdict(set)
    a_to_b, b_to_a = defaultdict(set), defaultdict(set)
    all_c = set()
    for c, a, b in incidence:
        a_to_c[a].add(c)
        b_to_c[b].add(c)
        a_to_b[a].add(b)
        b_to_a[b].add(a)
        all_c.add(c)
    if set(a_to_c) != set(range(program.a.logical.size)):
        raise TensorizationError("A incidence does not cover the declared logical domain")
    if set(b_to_c) != set(range(program.b.logical.size)):
        raise TensorizationError("B incidence does not cover the declared logical domain")
    if all_c != set(range(program.c.logical.size)):
        raise TensorizationError("C incidence does not cover the declared logical domain")

    def classes(neighborhoods):
        groups = defaultdict(list)
        for identity, neighbors in neighborhoods.items():
            groups[frozenset(neighbors)].append(identity)
        ordered = sorted((tuple(sorted(ids)) for ids in groups.values()))
        return ordered, {identity: group for group, ids in enumerate(ordered) for identity in ids}

    m_classes, a_m = classes(a_to_c)
    n_classes, b_n = classes(b_to_c)
    components = []
    unseen_a = set(a_to_b)
    while unseen_a:
        frontier_a, component_a, component_b = {min(unseen_a)}, set(), set()
        while frontier_a:
            a = frontier_a.pop()
            if a in component_a:
                continue
            component_a.add(a)
            for b in a_to_b[a]:
                if b not in component_b:
                    component_b.add(b)
                    frontier_a.update(b_to_a[b] - component_a)
        unseen_a.difference_update(component_a)
        components.append((tuple(sorted(component_a)), tuple(sorted(component_b))))
    components.sort()
    a_k = {a: k for k, (aa, _) in enumerate(components) for a in aa}
    b_k = {b: k for k, (_, bb) in enumerate(components) for b in bb}
    m, n, k = len(m_classes), len(n_classes), len(components)

    def insert_unique(table, key, identity, role):
        if key in table and table[key] != identity:
            raise TensorizationError(f"Non-Cartesian {role} incidence at recovered coordinate {key}")
        table[key] = identity

    a_ids, b_ids, c_ids = {}, {}, {}
    for a in a_to_c:
        insert_unique(a_ids, (a_m[a], a_k[a]), a, "A")
    for b in b_to_c:
        insert_unique(b_ids, (b_k[b], b_n[b]), b, "B")
    for c, a, b in incidence:
        if a_k[a] != b_k[b]:
            raise TensorizationError("A and B belong to different recovered K slices")
        insert_unique(c_ids, (a_m[a], b_n[b]), c, "C")
    if len(a_ids) != m * k or len(b_ids) != k * n or len(c_ids) != m * n:
        raise TensorizationError("Recovered axes do not form complete Cartesian domains")
    expected = Counter((c_ids[mi, ni], a_ids[mi, ki], b_ids[ki, ni])
                       for mi in range(m) for ni in range(n) for ki in range(k))
    if incidence != expected:
        raise TensorizationError("Product incidence is not a complete dense GEMM")
    return GemmStructure(m, n, k, a_ids, b_ids, c_ids)


@dataclass(frozen=True)
class TensorizationResult:
    program: MmaProgram
    source_structure: GemmStructure
    atom_structure: GemmStructure
    a_transfer: IndexMap
    b_transfer: IndexMap
    c_transfer: IndexMap
    checked_products: int
    accumulator_liveness_verified: bool
    numerical_domain: str = "Exact I8 products with every source and target instance result in signed I32"

    @property
    def target_program(self):
        return self.program


def _identity(space):
    return IndexMap.identity(space)


def _unit_program(atom):
    return MmaProgram(atom.a, atom.b, atom.c,
                      (MmaInstance(atom, _identity(atom.a.slots),
                                   _identity(atom.b.slots), _identity(atom.c.slots)),),
                      name=atom.name + ".contract")


def tile_to_atom(source: MmaProgram, target: MmaAtom, *,
                 target_a: Representation | None = None,
                 target_b: Representation | None = None,
                 target_c: Representation | None = None) -> TensorizationResult:
    """Retile a GEMM into a native atom, deriving all routing maps.

    Optional target port representations may choose arbitrary physical layouts.
    Without them, native fragments are concatenated, with A shared across N
    tiles and B shared across M tiles. v0 requires divisible shapes and a
    bijective output representation. Mixed output liveness within one native
    output tile needs masking or a separate initialization pass and is rejected.
    Incidence equality proves exact-integer arithmetic equivalence. Hardware
    overflow behavior is deliberately outside the contract: numerical execution
    rejects any instance result that does not fit I32, so callers must ensure
    both programs satisfy that precondition (especially with live initial C).
    """
    structure = recover_gemm(source)
    atom_structure = recover_gemm(_unit_program(target))
    if (atom_structure.m, atom_structure.n, atom_structure.k) != (target.m, target.n, target.k):
        raise TensorizationError("Target atom metadata disagrees with its native numerical wiring")
    if any(big % small for big, small in zip(
            (structure.m, structure.n, structure.k), (target.m, target.n, target.k))):
        raise TensorizationError("Source dimensions must be divisible by native atom dimensions in v0")
    mt, nt, kt = structure.m // target.m, structure.n // target.n, structure.k // target.k
    local_a = {identity: coords for coords, identity in atom_structure.a_ids.items()}
    local_b = {identity: coords for coords, identity in atom_structure.b_ids.items()}
    local_c = {identity: coords for coords, identity in atom_structure.c_ids.items()}

    def semantic_a(slot, mi, ki):
        identity = target.a.owner(slot)
        if identity is None:
            return None
        m0, k0 = local_a[identity]
        return structure.a_ids[mi * target.m + m0, ki * target.k + k0]

    def semantic_b(slot, ki, ni):
        identity = target.b.owner(slot)
        if identity is None:
            return None
        k0, n0 = local_b[identity]
        return structure.b_ids[ki * target.k + k0, ni * target.n + n0]

    def semantic_c(slot, mi, ni):
        identity = target.c.owner(slot)
        if identity is None:
            return None
        m0, n0 = local_c[identity]
        return structure.c_ids[mi * target.m + m0, ni * target.n + n0]

    def default_representation(role, logical, shape, owner_fn):
        slots = Space(f"{source.name or 'gemm'}.tensorized.{target.name}.{role}", shape)
        owner = IndexMap.from_function(slots, logical, lambda i: owner_fn(*slots.coords(i)),
                                       name=role + ".native_owner")
        owner = owner.as_bit_affine() or owner
        return Representation(logical, slots, owner)

    if target_a is None:
        target_a = default_representation("A", source.a.logical,
                                          (mt, kt, target.a.slots.size),
                                          lambda mi, ki, slot: semantic_a(slot, mi, ki))
    if target_b is None:
        target_b = default_representation("B", source.b.logical,
                                          (kt, nt, target.b.slots.size),
                                          lambda ki, ni, slot: semantic_b(slot, ki, ni))
    if target_c is None:
        target_c = default_representation("C", source.c.logical,
                                          (mt, nt, target.c.slots.size),
                                          lambda mi, ni, slot: semantic_c(slot, mi, ni))
    for role, original, supplied in (("A", source.a, target_a), ("B", source.b, target_b),
                                      ("C", source.c, target_c)):
        if supplied.logical != original.logical:
            raise TensorizationError(f"Target {role} representation uses a different logical type")

    def owners(rep):
        slots = defaultdict(list)
        padding = []
        for i, identity in enumerate(rep.owner.table_values()):
            if identity is None:
                padding.append(i)
            else:
                slots[identity].append(i)
        if set(slots) != set(range(rep.logical.size)):
            raise TensorizationError("Target representation must cover its full logical domain")
        return slots, padding

    a_slots, a_padding = owners(target_a)
    b_slots, b_padding = owners(target_b)
    c_slots, c_padding = owners(target_c)
    if any(len(slots) != 1 for slots in c_slots.values()):
        raise TensorizationError("v0 tensorization requires a bijective output owner map")

    def binding(local_rep, global_rep, locations, padding, semantic, name):
        def fn(slot):
            identity = semantic(slot)
            if identity is None:
                if not padding:
                    raise TensorizationError("Native padding requires an explicit target padding slot")
                return padding[0]
            return locations[identity][0]
        result = IndexMap.from_function(local_rep.slots, global_rep.slots, fn, name=name)
        return result.as_bit_affine() or result

    live = source.initial_live()
    instances = []
    for mi in range(mt):
        for ni in range(nt):
            tile_ids = {semantic_c(slot, mi, ni) for slot in range(target.c.slots.size)} - {None}
            tile_live = tile_ids & live
            if tile_live and tile_live != tile_ids:
                raise TensorizationError("A native output tile has mixed initial-accumulator liveness")
            cb = binding(target.c, target_c, c_slots, c_padding,
                         lambda slot: semantic_c(slot, mi, ni), "C.bind")
            for ki in range(kt):
                ab = binding(target.a, target_a, a_slots, a_padding,
                             lambda slot: semantic_a(slot, mi, ki), "A.bind")
                bb = binding(target.b, target_b, b_slots, b_padding,
                             lambda slot: semantic_b(slot, ki, ni), "B.bind")
                instances.append(MmaInstance(target, ab, bb, cb,
                                             initialize=(ki == 0 and not tile_live)))
    result = MmaProgram(target_a, target_b, target_c, tuple(instances),
                        name=(source.name or "gemm") + ".tensorized." + target.name)
    if result.incidence() != source.incidence():
        raise TensorizationError("Derived tensorization changed product incidence")
    if result.initial_live() != live:
        raise TensorizationError("Derived tensorization changed initial-accumulator liveness")
    return TensorizationResult(result, structure, atom_structure,
                               derive_transfer(source.a, target_a),
                               derive_transfer(source.b, target_b),
                               derive_transfer(source.c, target_c),
                               structure.product_count, True)


tensorize = tile_to_atom
