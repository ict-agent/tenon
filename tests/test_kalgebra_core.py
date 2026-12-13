"""Layout algebra checks for the standalone CPU reference library."""

import pytest
from kalgebra.layout import Layout, column_major, complement, composition, logical_product, row_major, zipped_divide
from kalgebra.space import Space


def test_cute_composition_preserves_row_major_and_indexmap_semantics():
    cases = [
        (row_major((8, 8)), Layout((4, 4), (16, 2))),
        (column_major((4, 8)), Layout((2, 4), (8, 2))),
        (column_major((4, 4)), Layout(8, 2)),
        (Layout((4, 8), (0, 1)), Layout(8, 2)),  # broadcast outer mode
        (Layout((2, 4, 4), (32, 8, 1)), Layout(((2, 2), 4), ((16, 4), 1))),
    ]
    for outer, inner in cases:
        comp = composition(outer, inner)
        comp_map = comp.as_map()
        outer_map = outer.as_map(source=Space("outer_dom", (outer.size,)))
        inner_map = inner.as_map(target=Space("outer_dom", (outer.size,)))
        composed_imap = outer_map @ inner_map
        for i in range(inner.size):
            assert comp(i) == outer(inner(i))
            assert comp_map(i) == composed_imap(i)

    # Nonlinear cross-mode carry must be rejected, never silently corrupted.
    with pytest.raises(ValueError):
        composition(Layout((4, 4), (10, 1)), Layout((2, 2), (3, 1)))
    # Domain overflow must be rejected.
    with pytest.raises(ValueError):
        composition(Layout(8, 1), Layout(8, 2))


def test_cute_complement_disjointness_and_bijective_coverage():
    for layout, cotarget in [
        (Layout(4, 1), 16),
        (Layout(4, 4), 16),
        (Layout((2, 2), (8, 2)), 32),
        (Layout(4, 2), 24),
        (Layout(1, 0), 16),
    ]:
        comp = complement(layout, cotarget)
        comp_map = comp.as_map()
        for i in range(comp.size):
            assert comp(i) == comp_map(i)
        combined = [comp(i) + layout(j) for i in range(comp.size) for j in range(layout.size)]
        assert len(combined) == len(set(combined)), "complement and layout must be disjoint"
        assert set(combined) == set(range(cotarget))

    # Non-injective overlapping strides rejected.
    with pytest.raises(ValueError):
        complement(Layout((4, 4), (2, 1)), 16)


def test_cute_logical_product_and_zipped_divide_duality():
    # Tiling a strided 4x4 block across a 2x2 tile grid recovers exact 8x8 row-major tiled layout.
    block = Layout((4, 4), (8, 1))
    tiler = row_major((2, 2))
    lp = logical_product(tiler, block)
    zd = zipped_divide(row_major((8, 8)), (4, 4))
    assert lp == zd
    assert lp.shape == ((2, 2), (4, 4))
    assert lp.stride == ((32, 4), (8, 1))

    lp_map = lp.as_map()
    zd_map = zd.as_map()
    assert lp_map.table_values() == zd_map.table_values()
    for tm in range(2):
        for tn in range(2):
            for em in range(4):
                for en in range(4):
                    expected = (tm * 4 + em) * 8 + (tn * 4 + en)
                    assert lp((tm, tn), (em, en)) == expected
                    assert zd((tm, tn), (em, en)) == expected

    # Column-major 8x16 divided into 4x8 tiles.
    cm = column_major((8, 16))
    zd_cm = zipped_divide(cm, (4, 8))
    for tm in range(2):
        for tn in range(2):
            for em in range(4):
                for en in range(8):
                    assert zd_cm((tm, tn), (em, en)) == cm(tm * 4 + em, tn * 8 + en)

    # Layout-based tiler in zipped_divide.
    zd_1d = zipped_divide(Layout(16, 1), Layout(4, 1))
    assert zd_1d == Layout((4, 4), (4, 1))
    assert zd_1d.as_map().table_values() == tuple(range(16))

